use std::{collections::BTreeMap, fs::File, io::Write, sync::Arc};

use half::bf16;
use tensa_metal::MetalContext;
use tensa_qwen4_backend::{
    Backend, CommandList, DeviceBuffer, Placement, PleHashParams, Qwen4Kernels, SafetensorsRepo,
};

use super::DiskPleTable;
use crate::engine::config::NgramLayout;

/// Writes a minimal valid `.safetensors` file from `(name, dtype, shape, raw_bytes)` entries.
fn write_safetensors(
    path: &std::path::Path,
    tensors: &[(&str, &str, Vec<usize>, Vec<u8>)],
) -> std::io::Result<()> {
    let mut header = BTreeMap::new();
    let mut cur = 0_usize;
    for (name, dtype, shape, data) in tensors {
        let end = cur + data.len();
        header.insert(
            (*name).to_owned(),
            serde_json::json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [cur, end],
            }),
        );
        cur = end;
    }
    let header_bytes = serde_json::to_vec(&header).expect("serialize header");
    let mut file = File::create(path)?;
    file.write_all(&(header_bytes.len() as u64).to_le_bytes())?;
    file.write_all(&header_bytes)?;
    for (_, _, _, data) in tensors {
        file.write_all(data)?;
    }
    file.flush()
}

#[test]
fn test_should_match_gpu_ple_hash_lookup_bit_for_bit_across_bits_and_shards() {
    let ctx = MetalContext::open().expect("open metal");
    let pipes = Qwen4Kernels::load(&ctx).expect("load kernels");
    let tmp_dir =
        std::env::temp_dir().join(format!("tensa_disk_ple_parity_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).expect("mkdir");

    // Small synthetic multi-head layout (4 heads: 2 bigram + 2 trigram) split across 2 shards
    // whose boundary intentionally cuts across the middle of head 1!
    let layout = NgramLayout {
        ngram_heads: 4,
        head_vocab_sizes: vec![17, 23, 19, 29],
        head_offsets: vec![0, 17, 40, 59],
        multipliers: vec![
            6364136223846793005_i64,
            1442695040888963407_i64,
            98765432101234567_i64,
        ],
    };
    let total_rows: usize = 88; // 17 + 23 + 19 + 29
    let split_row: usize = 25; // cuts inside head 1 (rows 17..40)!
    let head_dim: u32 = 128;
    let eos_id: i32 = 999;

    for (bits, group_size) in [(4_u32, 32_u32), (3_u32, 64_u32), (8_u32, 32_u32)] {
        let w_row_bytes = (head_dim as usize * bits as usize) / 8;
        let n_groups = (head_dim / group_size) as usize;
        let sb_row_bytes = n_groups * 2;

        let mut all_w = vec![0_u8; total_rows * w_row_bytes];
        let mut all_s = vec![0_u8; total_rows * sb_row_bytes];
        let mut all_b = vec![0_u8; total_rows * sb_row_bytes];
        for r in 0..total_rows {
            for c in 0..w_row_bytes {
                all_w[r * w_row_bytes + c] = ((r
                    .wrapping_mul(37)
                    .wrapping_add(c.wrapping_mul(13))
                    .wrapping_add(bits as usize))
                    & 0xFF) as u8;
            }
            for g in 0..n_groups {
                let sc = bf16::from_f32(0.015 * (1 + ((r + g) % 7)) as f32).to_bits();
                let bi = bf16::from_f32(-0.12 + 0.03 * ((r * 3 + g) % 5) as f32).to_bits();
                let off = r * sb_row_bytes + g * 2;
                all_s[off..off + 2].copy_from_slice(&sc.to_le_bytes());
                all_b[off..off + 2].copy_from_slice(&bi.to_le_bytes());
            }
        }

        let st_path = tmp_dir.join(format!("ple_b{bits}.safetensors"));
        let pfx0 = "ple.shards.0";
        let pfx1 = "ple.shards.1";
        write_safetensors(
            &st_path,
            &[
                (
                    "ple.shards.0.weight",
                    "U32",
                    vec![split_row, w_row_bytes / 4],
                    all_w[..split_row * w_row_bytes].to_vec(),
                ),
                (
                    "ple.shards.0.scales",
                    "BF16",
                    vec![split_row, n_groups],
                    all_s[..split_row * sb_row_bytes].to_vec(),
                ),
                (
                    "ple.shards.0.biases",
                    "BF16",
                    vec![split_row, n_groups],
                    all_b[..split_row * sb_row_bytes].to_vec(),
                ),
                (
                    "ple.shards.1.weight",
                    "U32",
                    vec![total_rows - split_row, w_row_bytes / 4],
                    all_w[split_row * w_row_bytes..].to_vec(),
                ),
                (
                    "ple.shards.1.scales",
                    "BF16",
                    vec![total_rows - split_row, n_groups],
                    all_s[split_row * sb_row_bytes..].to_vec(),
                ),
                (
                    "ple.shards.1.biases",
                    "BF16",
                    vec![total_rows - split_row, n_groups],
                    all_b[split_row * sb_row_bytes..].to_vec(),
                ),
            ],
        )
        .expect("write safetensors");

        let repo = Arc::new(SafetensorsRepo::open_file(&st_path).expect("open repo"));
        let disk = DiskPleTable::from_repo(
            &ctx,
            repo,
            &[pfx0.to_owned(), pfx1.to_owned()],
            &layout,
            head_dim,
            bits,
            group_size,
            3,
            2,
        )
        .expect("build DiskPleTable");

        // Upload concatenated GPU table for reference comparison.
        let mults_gpu = ctx.buffer_from_slice(&layout.multipliers).expect("mults");
        let sizes_gpu = ctx
            .buffer_from_slice(&layout.head_vocab_sizes)
            .expect("sizes");
        let offs_gpu = ctx.buffer_from_slice(&layout.head_offsets).expect("offs");
        let tw_gpu = ctx.buffer_from_slice(&all_w).expect("tw");
        let ts_gpu = ctx.buffer_from_slice(&all_s).expect("ts");
        let tb_gpu = ctx.buffer_from_slice(&all_b).expect("tb");

        // Test both S=1 (single-token decode) and S=7 (multi-threaded prefill with EOS clamp).
        for (prev_tail, token_ids) in [
            (vec![eos_id, 42_i32], vec![12345_i32]),
            (
                vec![77_i32, eos_id],
                vec![10, eos_id, 200, 300, 400, eos_id, 500],
            ),
        ] {
            let s = token_ids.len() as u32;
            let prev_gpu = ctx.buffer_from_slice(&prev_tail).expect("prev");
            let ids_gpu = ctx.buffer_from_slice(&token_ids).expect("ids");
            let out_elems = (s as usize) * layout.ngram_heads * (head_dim as usize);
            let emb_gpu = ctx
                .alloc_zeroed_buffer(out_elems * 2, Placement::Host)
                .expect("emb_gpu");
            let tail_gpu = ctx
                .alloc_zeroed_buffer(8, Placement::Host)
                .expect("tail_gpu");

            let mut batch = ctx.begin_batch().expect("batch");
            pipes
                .ple_hash_lookup(
                    &mut batch,
                    prev_gpu.view(),
                    ids_gpu.view(),
                    mults_gpu.view(),
                    sizes_gpu.view(),
                    offs_gpu.view(),
                    tw_gpu.view(),
                    ts_gpu.view(),
                    tb_gpu.view(),
                    emb_gpu.view(),
                    tail_gpu.view(),
                    PleHashParams {
                        s,
                        ngram_size: 3,
                        heads_per_ngram: 2,
                        num_heads: 4,
                        head_dim,
                        bits,
                        group_size,
                        _pad0: 0,
                        eos_token_id: i64::from(eos_id),
                        weight_scale: 1.0,
                        _pad1: 0,
                    },
                )
                .expect("encode ple_hash_lookup");
            batch.commit_and_wait().expect("wait gpu");

            let mut cpu_emb = vec![0_u16; out_elems];
            let mut cpu_tail = vec![0_i32; 2];
            disk.lookup_bf16(
                &prev_tail,
                &token_ids,
                i64::from(eos_id),
                1.0,
                &mut cpu_emb,
                &mut cpu_tail,
            )
            .expect("cpu disk lookup");

            let gpu_emb: Vec<u16> = emb_gpu.to_vec().expect("read gpu emb");
            let gpu_tail: Vec<i32> = tail_gpu.to_vec().expect("read gpu tail");
            assert_eq!(
                cpu_tail, gpu_tail,
                "PLE new_tail mismatch for bits={bits} s={s}"
            );
            assert_eq!(
                cpu_emb, gpu_emb,
                "PLE BF16 output must match GPU kernel bit-for-bit (bits={bits}, s={s})"
            );

            // Second lookup of identical tokens must hit HotPleRowCache 100% and match
            // bit-for-bit with zero NVMe misses!
            let (h_before, m_before) = disk.cache_stats();
            let mut cpu_emb2 = vec![0_u16; out_elems];
            let mut cpu_tail2 = vec![0_i32; 2];
            disk.lookup_bf16(
                &prev_tail,
                &token_ids,
                i64::from(eos_id),
                1.0,
                &mut cpu_emb2,
                &mut cpu_tail2,
            )
            .expect("warm cached lookup");
            let (h_after, m_after) = disk.cache_stats();
            assert_eq!(cpu_emb2, gpu_emb, "warm HotPleRowCache BF16 mismatch");
            assert_eq!(m_after, m_before, "warm lookup must incur 0 NVMe misses");
            assert_eq!(
                h_after - h_before,
                (s as u64) * (layout.ngram_heads as u64),
                "warm lookup must hit cache for every (token, head) row"
            );
        }
    }
    let _ = std::fs::remove_dir_all(&tmp_dir);
}
