use std::io::Write as _;
#[cfg(all(target_os = "macos", not(feature = "cuda")))]
use std::sync::Arc;

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
use half::{bf16, f16};
#[cfg(all(target_os = "macos", not(feature = "cuda")))]
use tensa_qwen4_backend::dequantize_iq4_nl_block;
use tensa_qwen4_backend::{GgmlType, GgufRepo};

use super::*;
#[cfg(all(target_os = "macos", not(feature = "cuda")))]
use crate::engine::{ModelLoadOptions, NgramLayout, Qwen4Model, disk_ple::DiskPleTable};

pub(super) enum TestKv<'a> {
    Str(&'a str),
    U32(u32),
    #[cfg(all(target_os = "macos", not(feature = "cuda")))]
    U64(u64),
    F32(f32),
}

pub(super) struct TestTensor<'a> {
    pub(super) name: &'a str,
    pub(super) gguf_dims: Vec<u64>,
    pub(super) ggml_type: GgmlType,
    pub(super) bytes: Vec<u8>,
}

pub(super) fn write_gguf_file(path: &Path, kvs: &[(&str, TestKv<'_>)], tensors: &[TestTensor<'_>]) {
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3_u32.to_le_bytes());
    hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for (k, v) in kvs {
        hdr.extend_from_slice(&(k.len() as u64).to_le_bytes());
        hdr.extend_from_slice(k.as_bytes());
        match v {
            TestKv::Str(s) => {
                hdr.extend_from_slice(&8_u32.to_le_bytes());
                hdr.extend_from_slice(&(s.len() as u64).to_le_bytes());
                hdr.extend_from_slice(s.as_bytes());
            }
            TestKv::U32(x) => {
                hdr.extend_from_slice(&4_u32.to_le_bytes());
                hdr.extend_from_slice(&x.to_le_bytes());
            }
            #[cfg(all(target_os = "macos", not(feature = "cuda")))]
            TestKv::U64(x) => {
                hdr.extend_from_slice(&10_u32.to_le_bytes());
                hdr.extend_from_slice(&x.to_le_bytes());
            }
            TestKv::F32(x) => {
                hdr.extend_from_slice(&6_u32.to_le_bytes());
                hdr.extend_from_slice(&x.to_le_bytes());
            }
        }
    }

    let align = 32_u64;
    let mut rel_off = 0_u64;
    let mut rel_offs = Vec::with_capacity(tensors.len());
    for t in tensors {
        rel_offs.push(rel_off);
        let next = rel_off + (t.bytes.len() as u64);
        rel_off = next.div_ceil(align) * align;
    }
    for (t, &off) in tensors.iter().zip(&rel_offs) {
        hdr.extend_from_slice(&(t.name.len() as u64).to_le_bytes());
        hdr.extend_from_slice(t.name.as_bytes());
        hdr.extend_from_slice(&(t.gguf_dims.len() as u32).to_le_bytes());
        for &d in &t.gguf_dims {
            hdr.extend_from_slice(&d.to_le_bytes());
        }
        hdr.extend_from_slice(&(t.ggml_type.as_u32()).to_le_bytes());
        hdr.extend_from_slice(&off.to_le_bytes());
    }
    let pad = (align as usize - (hdr.len() % align as usize)) % align as usize;
    hdr.resize(hdr.len() + pad, 0);

    let mut f = std::fs::File::create(path).expect("create test gguf");
    f.write_all(&hdr).expect("write header");
    for (t, &off) in tensors.iter().zip(&rel_offs) {
        f.write_all(&t.bytes).expect("write tensor");
        let end = off + t.bytes.len() as u64;
        let next = end.div_ceil(align) * align;
        let tpad = (next - end) as usize;
        if tpad > 0 {
            f.write_all(&vec![0_u8; tpad]).expect("write align pad");
        }
    }
    f.flush().expect("flush test gguf");
}

pub(super) fn make_f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
fn make_iq4_nl_row(seed: u32, cols: usize) -> Vec<u8> {
    let nb = cols / 32;
    let mut out = Vec::with_capacity(nb * 18);
    for b in 0..nb {
        let d = f16::from_f32(0.01 * ((seed + b as u32) % 7 + 1) as f32);
        out.extend_from_slice(&d.to_le_bytes());
        for j in 0..16_u8 {
            let lo = ((seed as u8).wrapping_add(j).wrapping_add(b as u8)) & 0x0F;
            let hi = ((seed as u8).wrapping_mul(3).wrapping_add(j)) & 0x0F;
            out.push(lo | (hi << 4));
        }
    }
    out
}

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
pub(super) fn make_q8_0_tensor(rows: usize, cols: usize, scale: f32, val: i8) -> Vec<u8> {
    let nb = rows * (cols / 32);
    let mut out = Vec::with_capacity(nb * 34);
    let d = f16::from_f32(scale).to_le_bytes();
    for _ in 0..nb {
        out.extend_from_slice(&d);
        out.extend_from_slice(&[val as u8; 32]);
    }
    out
}

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
fn make_q5_k_tensor(rows: usize, cols: usize, d_val: f32) -> Vec<u8> {
    let nb = rows * (cols / 256);
    let mut out = Vec::with_capacity(nb * 176);
    let d = f16::from_f32(d_val).to_le_bytes();
    let dmin = f16::from_f32(0.0).to_le_bytes();
    for b in 0..nb {
        out.extend_from_slice(&d);
        out.extend_from_slice(&dmin);
        // scales[12]: low 6 bits = 1 for first 4 groups
        let mut scales = [1_u8; 12];
        scales[4..8].fill(0);
        out.extend_from_slice(&scales);
        // qh[32]
        out.extend_from_slice(&[0_u8; 32]);
        // qs[128]
        let fill = ((b % 5) as u8 + 1) | (((b % 5) as u8 + 1) << 4);
        out.extend_from_slice(&[fill; 128]);
    }
    out
}

#[test]
fn test_should_parse_qwen4exp_config_and_discover_2shard_companions() {
    let dir = tempfile::tempdir().expect("tempdir");
    let s1 = dir.path().join("Qwen4-Test-00001-of-00002.gguf");
    let s2 = dir.path().join("Qwen4-Test-00002-of-00002.gguf");
    let mm = dir.path().join("mmproj-BF16.gguf");
    std::fs::create_dir_all(dir.path().join("MTP")).expect("mkdir MTP");
    let df = dir.path().join("MTP/dflash-BF16.gguf");

    let kvs = [
        ("general.architecture", TestKv::Str("qwen4exp")),
        ("qwen4exp.block_count", TestKv::U32(41)),
        ("qwen4exp.nextn_predict_layers", TestKv::U32(1)),
        ("qwen4exp.embedding_length", TestKv::U32(2048)),
        ("qwen4exp.attention.head_count", TestKv::U32(16)),
        ("qwen4exp.attention.head_count_kv", TestKv::U32(2)),
        ("qwen4exp.attention.key_length", TestKv::U32(256)),
        (
            "qwen4exp.attention.layer_norm_rms_epsilon",
            TestKv::F32(1e-6),
        ),
        ("qwen4exp.hyper_connection.count", TestKv::U32(4)),
        ("qwen4exp.hyper_connection.low_rank", TestKv::U32(256)),
        ("qwen4exp.expert_count", TestKv::U32(256)),
        ("qwen4exp.expert_used_count", TestKv::U32(8)),
        ("qwen4exp.expert_feed_forward_length", TestKv::U32(512)),
        (
            "qwen4exp.expert_shared_feed_forward_length",
            TestKv::U32(512),
        ),
        ("qwen4exp.ssm.group_count", TestKv::U32(16)),
        ("qwen4exp.ssm.time_step_rank", TestKv::U32(32)),
        ("qwen4exp.ssm.state_size", TestKv::U32(128)),
        ("qwen4exp.ssm.inner_size", TestKv::U32(4096)),
        ("qwen4exp.ssm.conv_kernel", TestKv::U32(4)),
        ("qwen4exp.full_attention_interval", TestKv::U32(4)),
        ("qwen4exp.rope.freq_base", TestKv::F32(10_000_000.0)),
        ("qwen4exp.rope.dimension_count", TestKv::U32(64)),
        ("qwen4exp.attention.indexer.head_count", TestKv::U32(4)),
        ("qwen4exp.attention.indexer.key_length", TestKv::U32(128)),
        ("qwen4exp.attention.indexer.top_k", TestKv::U32(2048)),
        ("qwen4exp.ple.ngram_size", TestKv::U32(3)),
        ("qwen4exp.ple.heads_per_ngram", TestKv::U32(8)),
        ("qwen4exp.ple.conv_kernel", TestKv::U32(4)),
        ("qwen4exp.ple.eos_token_id", TestKv::U32(248_044)),
        ("tokenizer.ggml.eos_token_id", TestKv::U32(248_046)),
    ];
    let t1 = [
        TestTensor {
            name: "token_embd.weight",
            gguf_dims: vec![64, 16],
            ggml_type: GgmlType::F32,
            bytes: make_f32_bytes(&vec![0.0; 64 * 16]),
        },
        TestTensor {
            name: "blk.1.ple_key.weight",
            gguf_dims: vec![64, 64],
            ggml_type: GgmlType::F32,
            bytes: make_f32_bytes(&vec![0.0; 64 * 64]),
        },
        TestTensor {
            name: "blk.40.nextn.eh_proj.weight",
            gguf_dims: vec![64, 64],
            ggml_type: GgmlType::F32,
            bytes: make_f32_bytes(&vec![0.0; 64 * 64]),
        },
    ];
    write_gguf_file(&s1, &kvs, &t1);
    write_gguf_file(&s2, &[], &[]);
    std::fs::write(&mm, b"GGUF").expect("mmproj stub");
    std::fs::write(&df, b"GGUF").expect("dflash stub");

    assert!(is_gguf_model_path(dir.path()));
    assert!(is_gguf_model_path(&s1));
    let comp = discover_gguf_files(dir.path()).expect("discover");
    assert_eq!(comp.main_shards.len(), 2);
    assert_eq!(comp.mmproj_path, Some(mm));
    assert_eq!(comp.dflash_path, Some(df));

    // Passing shard 1 directly must also auto-discover shard 2!
    let comp_from_file = discover_gguf_files(&s1).expect("discover from shard 1");
    assert_eq!(comp_from_file.main_shards.len(), 2);

    let repo = GgufRepo::open_files(&comp.main_shards).expect("open repo");
    let cfg = config_from_gguf(&repo).expect("config_from_gguf");
    let tc = &cfg.text_config;
    assert_eq!(tc.num_hidden_layers, 40);
    assert_eq!(tc.hidden_size, 2048);
    assert_eq!(tc.num_experts, 256);
    assert_eq!(tc.num_experts_per_tok, 8);
    assert_eq!(tc.ple_layer_ids, vec![2]);
    assert!(tc.is_full_attention(3));
    assert!(!tc.is_full_attention(0));
    assert_eq!(tc.rotary_dim(), 64);
    assert_eq!(cfg.all_eos_token_ids(), vec![248_046, 248_044]);
}

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
#[test]
fn test_should_lookup_gguf_iq4_nl_disk_ple_matching_dequantizer() {
    let Ok(ctx) = tensa_metal::MetalContext::new() else {
        return;
    };
    let dir = tempfile::tempdir().expect("tempdir");
    let shard = dir.path().join("ple_test.gguf");

    let layout = NgramLayout::build(64, 3, 2, 11, 1234, 0);
    let head_dim = 64_usize;
    let total_rows: usize = layout
        .head_vocab_sizes
        .iter()
        .map(|&s| usize::try_from(s).expect("positive"))
        .sum();

    let mut table_bytes = Vec::with_capacity(total_rows * (head_dim / 32) * 18);
    for r in 0..total_rows {
        table_bytes.extend_from_slice(&make_iq4_nl_row(r as u32 + 1, head_dim));
    }
    write_gguf_file(
        &shard,
        &[],
        &[TestTensor {
            name: "per_layer_token_embd.weight",
            gguf_dims: vec![head_dim as u64, total_rows as u64],
            ggml_type: GgmlType::Iq4Nl,
            bytes: table_bytes.clone(),
        }],
    );

    let repo = Arc::new(GgufRepo::open_file(&shard).expect("open ple gguf"));
    let disk = DiskPleTable::from_gguf_repo(
        &ctx,
        repo,
        "per_layer_token_embd.weight",
        &layout,
        head_dim as u32,
        3,
        2,
    )
    .expect("DiskPleTable::from_gguf_repo");

    let prev_tail = [3_i32, 7_i32];
    let token_ids = [11_i32, 23_i32];
    let mut out_bf16 = vec![0_u16; token_ids.len() * layout.ngram_heads * head_dim];
    let mut new_tail = [0_i32; 2];
    disk.lookup_bf16(&prev_tail, &token_ids, 2, 1.0, &mut out_bf16, &mut new_tail)
        .expect("lookup_bf16");
    assert_eq!(new_tail, [11, 23]);

    // Verify row (s=0, h=0) bit-exact against `dequantize_iq4_nl_block`.
    let mixed = i64::from(token_ids[0]).wrapping_mul(layout.multipliers[0])
        ^ i64::from(prev_tail[1]).wrapping_mul(layout.multipliers[1]);
    let row0 =
        usize::try_from(layout.head_offsets[0] + mixed.rem_euclid(layout.head_vocab_sizes[0]))
            .expect("row0");
    let row_bytes = (head_dim / 32) * 18;
    let raw_row = &table_bytes[row0 * row_bytes..(row0 + 1) * row_bytes];
    let mut expected = [0.0_f32; 64];
    let (chunks, _) = raw_row.as_chunks::<18>();
    let mut b0 = [0.0_f32; 32];
    let mut b1 = [0.0_f32; 32];
    dequantize_iq4_nl_block(&chunks[0], &mut b0);
    dequantize_iq4_nl_block(&chunks[1], &mut b1);
    expected[0..32].copy_from_slice(&b0);
    expected[32..64].copy_from_slice(&b1);
    for (i, &exp_f) in expected.iter().enumerate() {
        assert_eq!(out_bf16[i], bf16::from_f32(exp_f).to_bits());
    }
}

#[cfg(all(target_os = "macos", not(feature = "cuda")))]
#[test]
fn test_should_load_and_run_tiny_2shard_qwen4_gguf_forward_on_gpu() {
    let Ok(ctx) = tensa_metal::MetalContext::new() else {
        return;
    };
    let dir = tempfile::tempdir().expect("tempdir");
    let shard1 = dir.path().join("TinyQwen4-00001-of-00002.gguf");
    let shard2 = dir.path().join("TinyQwen4-00002-of-00002.gguf");

    // Tiny valid 3-layer Qwen4: Layer 0 = GDN, Layer 1 = GDN + PLE, Layer 2 = QSA;
    // D=256, HC=4, LR=64, E=32, top_k=8, I=256, V=64.
    let d = 256_usize;
    let hc = 4_usize;
    let hc_d = hc * d; // 1024
    let lr = 64_usize;
    let vocab = 64_usize;
    let num_experts = 32_usize;
    let top_k = 8_usize;
    let moe_inter = 256_usize;
    let sh_inter = 256_usize;
    // GDN: HK=2, HV=4, Dk=128, Dv=128 -> conv_dim = (4+4)*128 = 1024, z_dim = 512
    let gdn_hk = 2_usize;
    let gdn_hv = 4_usize;
    let gdn_dk = 128_usize;
    let gdn_dv = 128_usize;
    let gdn_conv = (2 * gdn_hk + gdn_hv) * gdn_dk; // 1024
    let gdn_z = gdn_hv * gdn_dv; // 512
    // QSA: HQ=4, HKV=2, Dh=64 -> q=256 (x2 gate = 512), k=128, v=128; idx: nh=2, hd=64 ->
    // iq=128, ik=64
    let qsa_hq = 4_usize;
    let qsa_hkv = 2_usize;
    let qsa_dh = 64_usize;
    let idx_nh = 2_usize;
    let idx_hd = 64_usize;
    // PLE: ngram=3, heads_per_ngram=2 -> 4 heads, head_dim = 256/4 = 64
    let ple_ngram = 3_usize;
    let ple_hpn = 2_usize;
    let ple_base = 11_u64;
    let ple_layout = NgramLayout::build(vocab, ple_ngram, ple_hpn, ple_base, 1234, 0);
    let ple_head_dim = d / ple_layout.ngram_heads; // 64
    let ple_rows: usize = ple_layout
        .head_vocab_sizes
        .iter()
        .map(|&s| usize::try_from(s).expect("pos"))
        .sum();

    let kvs = [
        ("general.architecture", TestKv::Str("qwen4exp")),
        ("qwen4exp.block_count", TestKv::U32(3)),
        ("qwen4exp.embedding_length", TestKv::U32(d as u32)),
        ("qwen4exp.attention.head_count", TestKv::U32(qsa_hq as u32)),
        (
            "qwen4exp.attention.head_count_kv",
            TestKv::U32(qsa_hkv as u32),
        ),
        ("qwen4exp.attention.key_length", TestKv::U32(qsa_dh as u32)),
        (
            "qwen4exp.attention.layer_norm_rms_epsilon",
            TestKv::F32(1e-6),
        ),
        ("qwen4exp.hyper_connection.count", TestKv::U32(hc as u32)),
        ("qwen4exp.hyper_connection.low_rank", TestKv::U32(lr as u32)),
        ("qwen4exp.expert_count", TestKv::U32(num_experts as u32)),
        ("qwen4exp.expert_used_count", TestKv::U32(top_k as u32)),
        (
            "qwen4exp.expert_feed_forward_length",
            TestKv::U32(moe_inter as u32),
        ),
        (
            "qwen4exp.expert_shared_feed_forward_length",
            TestKv::U32(sh_inter as u32),
        ),
        ("qwen4exp.ssm.group_count", TestKv::U32(gdn_hk as u32)),
        ("qwen4exp.ssm.time_step_rank", TestKv::U32(gdn_hv as u32)),
        ("qwen4exp.ssm.state_size", TestKv::U32(gdn_dk as u32)),
        ("qwen4exp.ssm.inner_size", TestKv::U32(gdn_z as u32)),
        ("qwen4exp.ssm.conv_kernel", TestKv::U32(4)),
        ("qwen4exp.full_attention_interval", TestKv::U32(3)),
        ("qwen4exp.rope.freq_base", TestKv::F32(10_000_000.0)),
        ("qwen4exp.rope.dimension_count", TestKv::U32(32)),
        (
            "qwen4exp.attention.indexer.head_count",
            TestKv::U32(idx_nh as u32),
        ),
        (
            "qwen4exp.attention.indexer.key_length",
            TestKv::U32(idx_hd as u32),
        ),
        ("qwen4exp.attention.indexer.top_k", TestKv::U32(64)),
        ("qwen4exp.ple.ngram_size", TestKv::U32(ple_ngram as u32)),
        ("qwen4exp.ple.heads_per_ngram", TestKv::U32(ple_hpn as u32)),
        ("qwen4exp.ple.ngram_vocab_size_base", TestKv::U64(ple_base)),
        ("qwen4exp.ple.conv_kernel", TestKv::U32(4)),
        ("tokenizer.ggml.eos_token_id", TestKv::U32(2)),
    ];

    let mut t1: Vec<TestTensor<'_>> = Vec::new();
    fn push_f32<'a>(dst: &mut Vec<TestTensor<'a>>, name: &'a str, dims: Vec<u64>, val: f32) {
        let n: usize = dims.iter().map(|&x| x as usize).product();
        dst.push(TestTensor {
            name,
            gguf_dims: dims,
            ggml_type: GgmlType::F32,
            bytes: make_f32_bytes(&vec![val; n]),
        });
    }
    fn push_q8<'a>(
        dst: &mut Vec<TestTensor<'a>>,
        name: &'a str,
        in_d: usize,
        out_d: usize,
        val: i8,
    ) {
        dst.push(TestTensor {
            name,
            gguf_dims: vec![in_d as u64, out_d as u64],
            ggml_type: GgmlType::Q8_0,
            bytes: make_q8_0_tensor(out_d, in_d, 0.01, val),
        });
    }

    let mut tok_emb = vec![0.0_f32; vocab * d];
    for r in 0..vocab {
        for c in 0..d {
            tok_emb[r * d + c] = 0.02 * (((r + c) % 11) as f32 - 5.0);
        }
    }
    t1.push(TestTensor {
        name: "token_embd.weight",
        gguf_dims: vec![d as u64, vocab as u64],
        ggml_type: GgmlType::F32,
        bytes: make_f32_bytes(&tok_emb),
    });
    let mut out_w = vec![0.0_f32; vocab * d];
    for r in 0..vocab {
        let scale = if r == 17 {
            0.5
        } else {
            0.01 * ((r % 5) as f32 - 2.0)
        };
        for c in 0..d {
            out_w[r * d + c] = scale;
        }
    }
    t1.push(TestTensor {
        name: "output.weight",
        gguf_dims: vec![d as u64, vocab as u64],
        ggml_type: GgmlType::F32,
        bytes: make_f32_bytes(&out_w),
    });
    push_f32(&mut t1, "output_hc_norm.weight", vec![hc_d as u64], 1.0);
    push_q8(&mut t1, "output_hc_down.weight", hc_d, lr, 1);
    push_q8(&mut t1, "output_hc_up.weight", lr, hc_d, 1);

    // Layer 0 (GDN + heterogeneous Q8_0 gate/up + Q5_K down MoE)
    push_f32(&mut t1, "blk.0.hc_attn_norm.weight", vec![hc_d as u64], 1.0);
    push_q8(
        &mut t1,
        "blk.0.hc_attn_down_inject.weight",
        hc_d,
        lr + hc,
        1,
    );
    push_q8(&mut t1, "blk.0.hc_attn_up.weight", lr, hc_d, 1);
    push_q8(
        &mut t1,
        "blk.0.attn_qkv_gate.weight",
        d,
        gdn_conv + gdn_z,
        1,
    );
    push_q8(&mut t1, "blk.0.ssm_beta_alpha.weight", d, 2 * gdn_hv, 1);
    push_f32(
        &mut t1,
        "blk.0.ssm_conv1d.weight",
        vec![4, gdn_conv as u64],
        0.25,
    );
    push_f32(&mut t1, "blk.0.ssm_a", vec![gdn_hv as u64], -1.5);
    push_f32(&mut t1, "blk.0.ssm_dt.bias", vec![gdn_hv as u64], -0.5);
    push_f32(&mut t1, "blk.0.ssm_norm.weight", vec![gdn_dv as u64], 1.0);
    push_q8(&mut t1, "blk.0.ssm_out.weight", gdn_z, d, 1);
    push_f32(&mut t1, "blk.0.hc_ffn_norm.weight", vec![hc_d as u64], 1.0);
    push_q8(&mut t1, "blk.0.hc_ffn_down_inject.weight", hc_d, lr + hc, 1);
    push_q8(&mut t1, "blk.0.hc_ffn_up.weight", lr, hc_d, 1);
    push_f32(
        &mut t1,
        "blk.0.ffn_gate_inp.weight",
        vec![d as u64, num_experts as u64],
        0.05,
    );
    t1.push(TestTensor {
        name: "blk.0.ffn_gate_exps.weight",
        gguf_dims: vec![d as u64, moe_inter as u64, num_experts as u64],
        ggml_type: GgmlType::Q8_0,
        bytes: make_q8_0_tensor(num_experts * moe_inter, d, 0.005, 1),
    });
    t1.push(TestTensor {
        name: "blk.0.ffn_up_exps.weight",
        gguf_dims: vec![d as u64, moe_inter as u64, num_experts as u64],
        ggml_type: GgmlType::Q8_0,
        bytes: make_q8_0_tensor(num_experts * moe_inter, d, 0.005, 1),
    });
    t1.push(TestTensor {
        name: "blk.0.ffn_down_exps.weight",
        gguf_dims: vec![moe_inter as u64, d as u64, num_experts as u64],
        ggml_type: GgmlType::Q5K,
        bytes: make_q5_k_tensor(num_experts * d, moe_inter, 0.005),
    });
    push_q8(&mut t1, "blk.0.ffn_gate_shexp.weight", d, sh_inter, 1);
    push_q8(&mut t1, "blk.0.ffn_up_shexp.weight", d, sh_inter, 1);
    push_q8(&mut t1, "blk.0.ffn_down_shexp.weight", sh_inter, d, 1);
    push_f32(
        &mut t1,
        "blk.0.ffn_gate_inp_shexp.weight",
        vec![d as u64],
        0.01,
    );

    // Layer 1 (PLE + GDN + Q5_K MoE)
    push_q8(&mut t1, "blk.1.ple_key.weight", d, hc_d, 1);
    push_q8(&mut t1, "blk.1.ple_value.weight", d, d, 1);
    push_f32(&mut t1, "blk.1.ple_norm_key.weight", vec![hc_d as u64], 1.0);
    push_f32(
        &mut t1,
        "blk.1.ple_norm_query.weight",
        vec![hc_d as u64],
        1.0,
    );
    push_f32(
        &mut t1,
        "blk.1.ple_norm_conv.weight",
        vec![hc_d as u64],
        1.0,
    );
    push_f32(
        &mut t1,
        "blk.1.ple_conv1d.weight",
        vec![4, hc_d as u64],
        0.25,
    );
    push_f32(&mut t1, "blk.1.hc_attn_norm.weight", vec![hc_d as u64], 1.0);
    push_q8(
        &mut t1,
        "blk.1.hc_attn_down_inject.weight",
        hc_d,
        lr + hc,
        1,
    );
    push_q8(&mut t1, "blk.1.hc_attn_up.weight", lr, hc_d, 1);
    push_q8(
        &mut t1,
        "blk.1.attn_qkv_gate.weight",
        d,
        gdn_conv + gdn_z,
        1,
    );
    push_q8(&mut t1, "blk.1.ssm_beta_alpha.weight", d, 2 * gdn_hv, 1);
    push_f32(
        &mut t1,
        "blk.1.ssm_conv1d.weight",
        vec![4, gdn_conv as u64],
        0.25,
    );
    push_f32(&mut t1, "blk.1.ssm_a", vec![gdn_hv as u64], -1.5);
    push_f32(&mut t1, "blk.1.ssm_dt.bias", vec![gdn_hv as u64], -0.5);
    push_f32(&mut t1, "blk.1.ssm_norm.weight", vec![gdn_dv as u64], 1.0);
    push_q8(&mut t1, "blk.1.ssm_out.weight", gdn_z, d, 1);
    push_f32(&mut t1, "blk.1.hc_ffn_norm.weight", vec![hc_d as u64], 1.0);
    push_q8(&mut t1, "blk.1.hc_ffn_down_inject.weight", hc_d, lr + hc, 1);
    push_q8(&mut t1, "blk.1.hc_ffn_up.weight", lr, hc_d, 1);
    push_f32(
        &mut t1,
        "blk.1.ffn_gate_inp.weight",
        vec![d as u64, num_experts as u64],
        0.05,
    );
    t1.push(TestTensor {
        name: "blk.1.ffn_gate_exps.weight",
        gguf_dims: vec![d as u64, moe_inter as u64, num_experts as u64],
        ggml_type: GgmlType::Q5K,
        bytes: make_q5_k_tensor(num_experts * moe_inter, d, 0.005),
    });
    t1.push(TestTensor {
        name: "blk.1.ffn_up_exps.weight",
        gguf_dims: vec![d as u64, moe_inter as u64, num_experts as u64],
        ggml_type: GgmlType::Q5K,
        bytes: make_q5_k_tensor(num_experts * moe_inter, d, 0.005),
    });
    t1.push(TestTensor {
        name: "blk.1.ffn_down_exps.weight",
        gguf_dims: vec![moe_inter as u64, d as u64, num_experts as u64],
        ggml_type: GgmlType::Q5K,
        bytes: make_q5_k_tensor(num_experts * d, moe_inter, 0.005),
    });
    push_q8(&mut t1, "blk.1.ffn_gate_shexp.weight", d, sh_inter, 1);
    push_q8(&mut t1, "blk.1.ffn_up_shexp.weight", d, sh_inter, 1);
    push_q8(&mut t1, "blk.1.ffn_down_shexp.weight", sh_inter, d, 1);
    push_f32(
        &mut t1,
        "blk.1.ffn_gate_inp_shexp.weight",
        vec![d as u64],
        0.01,
    );

    // Layer 2 (QSA + Q5_K MoE)
    push_f32(&mut t1, "blk.2.hc_attn_norm.weight", vec![hc_d as u64], 1.0);
    push_q8(
        &mut t1,
        "blk.2.hc_attn_down_inject.weight",
        hc_d,
        lr + hc,
        1,
    );
    push_q8(&mut t1, "blk.2.hc_attn_up.weight", lr, hc_d, 1);
    push_q8(&mut t1, "blk.2.attn_q.weight", d, 2 * qsa_hq * qsa_dh, 1);
    push_q8(&mut t1, "blk.2.attn_k.weight", d, qsa_hkv * qsa_dh, 1);
    push_q8(&mut t1, "blk.2.attn_v.weight", d, qsa_hkv * qsa_dh, 1);
    push_q8(
        &mut t1,
        "blk.2.indexer.q_proj.weight",
        d,
        idx_nh * idx_hd,
        1,
    );
    push_q8(&mut t1, "blk.2.indexer.k_proj.weight", d, idx_hd, 1);
    push_f32(
        &mut t1,
        "blk.2.attn_q_norm.weight",
        vec![qsa_dh as u64],
        1.0,
    );
    push_f32(
        &mut t1,
        "blk.2.attn_k_norm.weight",
        vec![qsa_dh as u64],
        1.0,
    );
    push_f32(
        &mut t1,
        "blk.2.indexer.q_norm.weight",
        vec![idx_hd as u64],
        1.0,
    );
    push_f32(
        &mut t1,
        "blk.2.indexer.k_norm.weight",
        vec![idx_hd as u64],
        1.0,
    );
    push_q8(&mut t1, "blk.2.attn_output.weight", qsa_hq * qsa_dh, d, 1);
    push_f32(&mut t1, "blk.2.hc_ffn_norm.weight", vec![hc_d as u64], 1.0);
    push_q8(&mut t1, "blk.2.hc_ffn_down_inject.weight", hc_d, lr + hc, 1);
    push_q8(&mut t1, "blk.2.hc_ffn_up.weight", lr, hc_d, 1);
    push_f32(
        &mut t1,
        "blk.2.ffn_gate_inp.weight",
        vec![d as u64, num_experts as u64],
        0.05,
    );
    t1.push(TestTensor {
        name: "blk.2.ffn_gate_exps.weight",
        gguf_dims: vec![d as u64, moe_inter as u64, num_experts as u64],
        ggml_type: GgmlType::Q5K,
        bytes: make_q5_k_tensor(num_experts * moe_inter, d, 0.005),
    });
    t1.push(TestTensor {
        name: "blk.2.ffn_up_exps.weight",
        gguf_dims: vec![d as u64, moe_inter as u64, num_experts as u64],
        ggml_type: GgmlType::Q5K,
        bytes: make_q5_k_tensor(num_experts * moe_inter, d, 0.005),
    });
    t1.push(TestTensor {
        name: "blk.2.ffn_down_exps.weight",
        gguf_dims: vec![moe_inter as u64, d as u64, num_experts as u64],
        ggml_type: GgmlType::Q5K,
        bytes: make_q5_k_tensor(num_experts * d, moe_inter, 0.005),
    });
    push_q8(&mut t1, "blk.2.ffn_gate_shexp.weight", d, sh_inter, 1);
    push_q8(&mut t1, "blk.2.ffn_up_shexp.weight", d, sh_inter, 1);
    push_q8(&mut t1, "blk.2.ffn_down_shexp.weight", sh_inter, d, 1);
    push_f32(
        &mut t1,
        "blk.2.ffn_gate_inp_shexp.weight",
        vec![d as u64],
        0.01,
    );

    write_gguf_file(&shard1, &kvs, &t1);

    // Shard 2: IQ4_NL `per_layer_token_embd.weight`
    let mut ple_bytes = Vec::with_capacity(ple_rows * (ple_head_dim / 32) * 18);
    for r in 0..ple_rows {
        ple_bytes.extend_from_slice(&make_iq4_nl_row(r as u32 + 1, ple_head_dim));
    }
    write_gguf_file(
        &shard2,
        &[],
        &[TestTensor {
            name: "per_layer_token_embd.weight",
            gguf_dims: vec![ple_head_dim as u64, ple_rows as u64],
            ggml_type: GgmlType::Iq4Nl,
            bytes: ple_bytes,
        }],
    );

    let opts = ModelLoadOptions {
        startup_page_in: false,
        ..ModelLoadOptions::default()
    };
    let model = Qwen4Model::from_dir_on(Arc::new(ctx), dir.path(), &opts)
        .expect("load tiny 2-shard Qwen4 GGUF model");
    let report = model
        .generate_greedy(&[5, 9, 13], 3, &[2])
        .expect("greedy generate on GGUF Qwen4");
    assert_eq!(report.token_ids.len(), 3);
    for &tok in &report.token_ids {
        assert!(
            (tok as usize) < vocab,
            "generated token {tok} >= vocab {vocab}"
        );
    }
}
