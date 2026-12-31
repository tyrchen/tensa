use std::path::Path;

use tensa_ops::CCE_IGNORE_INDEX;
use tokenizers::Tokenizer;

use super::*;
use crate::template::ChatTemplate;

#[test]
fn test_should_mask_prompt_and_supervise_completion_positions_accurately() {
    let ex = CausalExample::from_prompt_completion(&[10, 20, 30], &[40, 50, 2], 64)
        .expect("from_prompt_completion");
    assert_eq!(ex.input_ids, vec![10, 20, 30, 40, 50, 2]);
    // Position 2 (token 30) predicts 40; pos 3 predicts 50; pos 4 predicts 2; pos 5 ignored.
    assert_eq!(
        ex.targets,
        vec![
            CCE_IGNORE_INDEX,
            CCE_IGNORE_INDEX,
            40,
            50,
            2,
            CCE_IGNORE_INDEX
        ]
    );
    assert_eq!(ex.supervised_tokens(), 3);
}

#[test]
fn test_should_pack_variable_length_examples_within_token_budget() {
    let mk = |len: usize| CausalExample {
        input_ids: vec![1; len],
        targets: vec![1; len],
    };
    let examples = vec![mk(90), mk(60), mk(40), mk(35), mk(120)];
    let packs = pack_examples_by_token_budget(&[0, 1, 2, 3, 4], &examples, 100, 4);
    let mut flat: Vec<usize> = packs.iter().flatten().copied().collect();
    flat.sort_unstable();
    assert_eq!(flat, vec![0, 1, 2, 3, 4]);
    assert_eq!(packs.len(), 4);
    for p in &packs {
        let total: usize = p.iter().map(|&i| examples[i].seq_len()).sum();
        if p.len() > 1 {
            assert!(total <= 100, "packed bin exceeded budget: {total}");
        }
    }
}

#[test]
fn test_should_load_alpaca_sharegpt_csv_markdown_and_detect_dataset_kinds() {
    use tokenizers::{models::wordlevel::WordLevel, pre_tokenizers::whitespace::Whitespace};

    let vocab = [
        "<unk>",
        "hello",
        "world",
        "fix",
        "bug",
        "done",
        "answer",
        "42",
        "<|im_start|>",
        "<|im_end|>",
        "user",
        "assistant",
    ]
    .iter()
    .enumerate()
    .map(|(i, s)| ((*s).to_owned(), i as u32))
    .collect();
    let mut tok = Tokenizer::new(
        WordLevel::builder()
            .vocab(vocab)
            .unk_token("<unk>".to_owned())
            .build()
            .unwrap(),
    );
    tok.with_pre_tokenizer(Some(Whitespace {}));

    let dir = tempfile::tempdir().unwrap();

    // 1. Mixed JSONL (Alpaca + ShareGPT + plain text)
    let mixed = dir.path().join("mixed.jsonl");
    std::fs::write(
        &mixed,
        concat!(
            "{\"instruction\":\"fix\",\"input\":\"bug\",\"output\":\"done\"}\n",
            "{\"conversations\":[{\"from\":\"human\",\"value\":\"hello\"},{\"from\":\"gpt\",\"\
             value\":\"world\"}]}\n",
            "{\"text\":\"hello world fix bug done\"}\n"
        ),
    )
    .unwrap();
    assert_eq!(
        detect_dataset_kind(&mixed).unwrap(),
        DetectedDatasetKind::Sft
    );
    let exs = load_sft_jsonl(&mixed, &tok, None, 64).unwrap();
    assert_eq!(exs.len(), 3);

    // 2. CSV with quoted commas
    let csv = dir.path().join("pairs.csv");
    std::fs::write(&csv, "question,answer\n\"hello, world\",\"done\"\n").unwrap();
    assert_eq!(detect_dataset_kind(&csv).unwrap(), DetectedDatasetKind::Sft);
    let csv_exs = load_sft_jsonl(&csv, &tok, None, 64).unwrap();
    assert_eq!(csv_exs.len(), 1);

    // 3. Markdown folder
    let md_dir = dir.path().join("docs");
    std::fs::create_dir_all(&md_dir).unwrap();
    std::fs::write(md_dir.join("a.md"), "hello world fix bug done answer 42").unwrap();
    assert_eq!(
        detect_dataset_kind(&md_dir).unwrap(),
        DetectedDatasetKind::TextCorpus
    );
    let md_exs = load_sft_jsonl(&md_dir, &tok, None, 64).unwrap();
    assert_eq!(md_exs.len(), 1);

    // 4. DPO / GRPO / ASR detection
    let dpo = dir.path().join("dpo.jsonl");
    std::fs::write(
        &dpo,
        "{\"prompt\":\"p\",\"chosen\":\"a\",\"rejected\":\"b\"}\n",
    )
    .unwrap();
    assert_eq!(detect_dataset_kind(&dpo).unwrap(), DetectedDatasetKind::Dpo);

    let grpo = dir.path().join("grpo.jsonl");
    std::fs::write(&grpo, "{\"prompt\":\"2+2\",\"answer\":\"4\"}\n").unwrap();
    assert_eq!(
        detect_dataset_kind(&grpo).unwrap(),
        DetectedDatasetKind::Grpo
    );

    let asr = dir.path().join("asr.jsonl");
    std::fs::write(&asr, "{\"audio\":\"a.wav\",\"text\":\"hello\"}\n").unwrap();
    assert_eq!(detect_dataset_kind(&asr).unwrap(), DetectedDatasetKind::Asr);
}

#[test]
#[allow(clippy::disallowed_types)]
fn test_should_load_sft_dpo_grpo_from_native_parquet_and_sharded_dir() {
    use std::sync::Arc;

    use parquet::{
        data_type::ByteArray,
        file::{properties::WriterProperties, writer::SerializedFileWriter},
        schema::parser::parse_message_type,
    };
    use tokenizers::{models::wordlevel::WordLevel, pre_tokenizers::whitespace::Whitespace};

    let write_str_parquet = |path: &Path, cols: &[(&str, Vec<&str>)]| {
        let mut schema_str = String::from("message schema {\n");
        for (name, _) in cols {
            schema_str.push_str(&format!("  REQUIRED BINARY {name} (UTF8);\n"));
        }
        schema_str.push('}');
        let schema = Arc::new(parse_message_type(&schema_str).unwrap());
        let props = Arc::new(WriterProperties::builder().build());
        let file = std::fs::File::create(path).unwrap();
        let mut writer = SerializedFileWriter::new(file, schema, props).unwrap();
        let mut rg = writer.next_row_group().unwrap();
        for (_, values) in cols {
            let mut col = rg.next_column().unwrap().unwrap();
            let byte_arrays: Vec<ByteArray> = values.iter().map(|s| ByteArray::from(*s)).collect();
            col.typed::<parquet::data_type::ByteArrayType>()
                .write_batch(&byte_arrays, None, None)
                .unwrap();
            col.close().unwrap();
        }
        rg.close().unwrap();
        writer.close().unwrap();
    };

    let vocab = [
        "<unk>", "hello", "world", "fix", "bug", "done", "yes", "no", "42",
    ]
    .iter()
    .enumerate()
    .map(|(i, s)| ((*s).to_owned(), i as u32))
    .collect();
    let mut tok = Tokenizer::new(
        WordLevel::builder()
            .vocab(vocab)
            .unk_token("<unk>".to_owned())
            .build()
            .unwrap(),
    );
    tok.with_pre_tokenizer(Some(Whitespace {}));

    let dir = tempfile::tempdir().unwrap();

    // 1. Sharded Parquet directory for SFT + footer row count + tok cache roundtrip
    let sft_dir = dir.path().join("sft_shards");
    std::fs::create_dir_all(&sft_dir).unwrap();
    write_str_parquet(
        &sft_dir.join("train-00000.parquet"),
        &[
            ("prompt", vec!["hello", "fix"]),
            ("completion", vec!["world done", "bug done"]),
        ],
    );
    write_str_parquet(
        &sft_dir.join("train-00001.parquet"),
        &[
            ("prompt", vec!["hello world"]),
            ("completion", vec!["done 42"]),
        ],
    );
    assert_eq!(count_parquet_rows(&sft_dir).unwrap(), Some(3));
    assert_eq!(crate::plan::count_jsonl_examples(&sft_dir).unwrap(), 3);
    assert_eq!(
        detect_dataset_kind(&sft_dir).unwrap(),
        DetectedDatasetKind::Sft
    );
    let sft = load_sft_jsonl(&sft_dir, &tok, None, 64).unwrap();
    assert_eq!(sft.len(), 3);

    // Build mmap tok cache directly from Parquet shard dir
    let cache_dir = dir.path().join("tok_cache");
    let tpl = ChatTemplate::fallback_chatml();
    let (mapped, cache_path, hit1) = crate::tok_cache::load_or_build_tokenized_dataset(
        &sft_dir, &cache_dir, &tok, "t1", &tpl, "p1", None, 64,
    )
    .unwrap();
    assert!(!hit1);
    assert_eq!(mapped.len(), 3);
    assert_eq!(crate::plan::count_jsonl_examples(&cache_path).unwrap(), 3);
    // Load directly from `.tok.safetensors` through `load_sft_jsonl`
    let from_tok = load_sft_jsonl(&cache_path, &tok, None, 64).unwrap();
    assert_eq!(from_tok, sft);

    // 2. DPO Parquet
    let dpo_pq = dir.path().join("dpo.parquet");
    write_str_parquet(
        &dpo_pq,
        &[
            ("prompt", vec!["hello"]),
            ("chosen", vec!["world yes"]),
            ("rejected", vec!["bug no"]),
        ],
    );
    assert_eq!(
        detect_dataset_kind(&dpo_pq).unwrap(),
        DetectedDatasetKind::Dpo
    );
    let dpo = load_dpo_jsonl(&dpo_pq, &tok, None, 64).unwrap();
    assert_eq!(dpo.len(), 1);

    // 3. GRPO Parquet
    let grpo_pq = dir.path().join("grpo.parquet");
    write_str_parquet(
        &grpo_pq,
        &[("prompt", vec!["fix bug"]), ("answer", vec!["42"])],
    );
    assert_eq!(
        detect_dataset_kind(&grpo_pq).unwrap(),
        DetectedDatasetKind::Grpo
    );
    let grpo = load_grpo_jsonl(&grpo_pq, &tok, 64).unwrap();
    assert_eq!(grpo.len(), 1);
    assert_eq!(grpo[0].answer, "42");

    // 4. Fast head-streaming preview on Parquet (with duplicate detection) and `.tok.safetensors`
    let dup_pq = dir.path().join("dup.parquet");
    write_str_parquet(
        &dup_pq,
        &[
            ("prompt", vec!["hello", "hello", "fix bug"]),
            ("completion", vec!["world", "world", "done"]),
        ],
    );
    let prev = preview_dataset_samples(&dup_pq, 2).unwrap();
    assert_eq!(prev.total_rows, 3);
    assert_eq!(prev.duplicate_count, 1);
    assert_eq!(prev.samples.len(), 2);
    assert_eq!(prev.samples[0].0, "hello");
    assert_eq!(prev.samples[0].1, "world");

    let tok_prev = preview_dataset_samples(&cache_path, 2).unwrap();
    assert_eq!(tok_prev.total_rows, 3);
    assert_eq!(tok_prev.duplicate_count, 0);
    assert_eq!(tok_prev.samples.len(), 1);
}

#[test]
fn test_should_apply_chat_template_to_prompt_completion_when_instruct_template_present() {
    use tokenizers::{models::wordlevel::WordLevel, pre_tokenizers::whitespace::Whitespace};
    let vocab = [
        "<unk>",
        "hello",
        "world",
        "user",
        "assistant",
        "U:",
        "A:",
        "END",
    ]
    .iter()
    .enumerate()
    .map(|(i, s)| ((*s).to_owned(), i as u32))
    .collect();
    let mut tok = Tokenizer::new(
        WordLevel::builder()
            .vocab(vocab)
            .unk_token("<unk>".to_owned())
            .build()
            .unwrap(),
    );
    tok.with_pre_tokenizer(Some(Whitespace {}));

    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("pairs.jsonl");
    std::fs::write(&src, "{\"prompt\":\"hello\",\"completion\":\"world\"}\n").unwrap();

    let raw_ex = load_sft_dataset(&src, &tok, &ChatTemplate::fallback_chatml(), None, 64).unwrap();
    let tpl = ChatTemplate::from_source(
        "{% for m in messages %}{% if m.role == 'user' %}U: {{ m.content }} {% else %}A: {{ \
         m.content }} END{% endif %}{% endfor %}{% if add_generation_prompt %}A: {% endif %}",
        "",
        "",
    )
    .unwrap();
    let templated_ex = load_sft_dataset(&src, &tok, &tpl, None, 64).unwrap();

    // Instruct template adds role prefix/suffix tokens while keeping only the assistant tokens
    // supervised, matching `CausalLmInferenceEngine::encode_chat_prompt`.
    assert!(templated_ex[0].seq_len() > raw_ex[0].seq_len());
    assert!(templated_ex[0].supervised_tokens() >= 1);
}
