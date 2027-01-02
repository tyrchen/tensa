use super::*;

#[test]
fn test_should_silently_migrate_v1_yaml_to_v2_and_validate_native_v2() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let v1_path = tmp.path().join("legacy_v1.yaml");
    std::fs::write(
        &v1_path,
        "mode: dpo\nmodel: qwen3-1.7b\ndata: prefs.jsonl\nlr: 0.0001\nbeta: 0.2\noptim_8bit: \
         true\n",
    )?;
    let migrated = TrainRecipeV2::load_from_path(&v1_path)?;
    assert_eq!(migrated.schema_version, 2);
    assert_eq!(migrated.method, TrainMethodV2::Dpo);
    assert_eq!(migrated.optimizer.kind, "adamw_8bit");
    assert!((migrated.optimizer.lr - 1e-4).abs() < 1e-7);
    assert_eq!(migrated.losses.len(), 1);

    let v2_path = tmp.path().join("native_v2.json");
    let v2_json = serde_json::json!({
        "schemaVersion": 2,
        "method": "full_qat",
        "model": { "path": "qwen3-1.7b", "quant": "bf16" },
        "precision": {
            "dtype": "bf16",
            "qat": {
                "defaultScheme": { "scheme": "mlxAffine", "bits": 4, "groupSize": 64 },
                "warmupSteps": 10
            }
        },
        "losses": [
            { "kind": "sftCce", "weight": 1.0 },
            { "kind": "logZAnchor", "weight": 0.0005, "targetC": 0.0 },
            { "kind": "pairwiseMargin", "weight": 0.5, "margin": 0.5 }
        ],
        "optimizer": {
            "kind": "adamw_8bit",
            "lr": 1e-4,
            "paramGroups": [
                { "pattern": "*embed*", "lrScale": 0.1, "weightDecay": 0.0 }
            ]
        },
        "data": { "trainPath": "train.jsonl", "packTokens": 4096 },
        "train": { "out": "./out_qat", "epochs": 2, "batch": 8, "microBatch": 4, "exportQuantized": true }
    });
    std::fs::write(&v2_path, serde_json::to_vec_pretty(&v2_json)?)?;
    let loaded = TrainRecipeV2::load_from_path(&v2_path)?;
    assert_eq!(loaded.schema_version, 2);
    assert_eq!(loaded.method, TrainMethodV2::FullQat);
    assert_eq!(loaded.losses.len(), 3);
    assert!(loaded.train.export_quantized);

    // Verify canonical `target` field for `logZAnchor` parses cleanly alongside legacy
    // `targetC`.
    let distill_v2_path = tmp.path().join("distill_logz_v2.json");
    let distill_json = serde_json::json!({
        "schemaVersion": 2,
        "method": "distill",
        "model": { "path": "qwen3-0.6b", "quant": "bf16" },
        "teacher": { "source": "qwen3-1.7b", "topK": 32, "temperature": 2.0 },
        "losses": [
            { "kind": "chunkedTopkKd", "weight": 0.5, "temperature": 2.0, "topK": 32 },
            { "kind": "sftCce", "weight": 0.5 },
            { "kind": "logZAnchor", "target": 12.5, "weight": 0.1 }
        ],
        "data": { "trainPath": "train.jsonl" },
        "train": { "out": "./out_distill" }
    });
    std::fs::write(&distill_v2_path, serde_json::to_vec_pretty(&distill_json)?)?;
    let loaded_distill = TrainRecipeV2::load_from_path(&distill_v2_path)?;
    assert_eq!(loaded_distill.method, TrainMethodV2::Distill);
    assert!(loaded_distill.losses.iter().any(|l| matches!(
        l,
        LossTermSpecV2::LogZAnchor { target, weight }
            if (*target - 12.5).abs() < 1e-6 && (*weight - 0.1).abs() < 1e-6
    )));
    assert!(
        loaded_distill
            .teacher
            .as_ref()
            .is_some_and(|t| { t.quant.is_none() && t.group_size.is_none() })
    );
    Ok(())
}

#[test]
fn test_should_roundtrip_independent_teacher_quant_and_group_size_json_and_yaml() -> Result<()> {
    let tmp = tempfile::tempdir()?;

    // JSON round-trip: BF16 student + Q4 teacher with group_size 64
    let json_path = tmp.path().join("distill_q4_teacher.json");
    let recipe_json = serde_json::json!({
        "schemaVersion": 2,
        "method": "distill",
        "model": { "path": "qwen3-0.6b", "quant": "bf16", "groupSize": 64 },
        "teacher": {
            "source": "qwen3-1.7b",
            "quant": "q4",
            "groupSize": 32,
            "topK": 64,
            "temperature": 1.5
        },
        "data": { "trainPath": "train.jsonl" },
        "train": { "out": "./out_q4_kd" }
    });
    std::fs::write(&json_path, serde_json::to_vec_pretty(&recipe_json)?)?;
    let loaded = TrainRecipeV2::load_from_path(&json_path)?;
    assert_eq!(loaded.model.quant, "bf16");
    assert_eq!(loaded.model.group_size, 64);
    let teacher = loaded
        .teacher
        .as_ref()
        .ok_or_else(|| LmTrainError::Config("missing teacher".to_owned()))?;
    assert_eq!(teacher.quant.as_deref(), Some("q4"));
    assert_eq!(teacher.group_size, Some(32));

    let serialized = serde_json::to_string(&loaded)?;
    let reparsed: TrainRecipeV2 = serde_json::from_str(&serialized)?;
    assert_eq!(
        reparsed.teacher.as_ref().and_then(|t| t.quant.as_deref()),
        Some("q4")
    );
    assert_eq!(
        reparsed.teacher.as_ref().and_then(|t| t.group_size),
        Some(32)
    );

    // YAML round-trip: BF16 student + Q8 teacher
    let yaml_path = tmp.path().join("distill_q8_teacher.yaml");
    std::fs::write(
        &yaml_path,
        r#"schemaVersion: 2
method: distill
model:
  path: qwen3-0.6b
  quant: bf16
teacher:
  source: qwen3-1.7b
  quant: q8
  groupSize: 128
  topK: 32
  temperature: 2.0
data:
  trainPath: train.jsonl
train:
  out: ./out_q8_kd
"#,
    )?;
    let loaded_yaml = TrainRecipeV2::load_from_path(&yaml_path)?;
    let t_yaml = loaded_yaml
        .teacher
        .as_ref()
        .ok_or_else(|| LmTrainError::Config("missing yaml teacher".to_owned()))?;
    assert_eq!(t_yaml.quant.as_deref(), Some("q8"));
    assert_eq!(t_yaml.group_size, Some(128));

    // Omitting quant/groupSize omits them from JSON output
    let omitted_json = serde_json::json!({
        "schemaVersion": 2,
        "method": "distill",
        "model": { "path": "qwen3-0.6b", "quant": "bf16" },
        "teacher": { "source": "qwen3-1.7b" },
        "data": { "trainPath": "train.jsonl" },
        "train": { "out": "./out_inherit" }
    });
    let omitted: TrainRecipeV2 = serde_json::from_value(omitted_json)?;
    omitted.validate()?;
    let omitted_val = serde_json::to_value(&omitted)?;
    assert!(omitted_val["teacher"].get("quant").is_none());
    assert!(omitted_val["teacher"].get("groupSize").is_none());

    // Invalid teacher.quant / teacher.groupSize rejected by validate()
    let mut bad_q = loaded.clone();
    if let Some(ref mut t) = bad_q.teacher {
        t.quant = Some("int2_bogus".to_owned());
    }
    assert!(bad_q.validate().is_err());

    let mut bad_gs = loaded;
    if let Some(ref mut t) = bad_gs.teacher {
        t.group_size = Some(48);
    }
    assert!(bad_gs.validate().is_err());
    Ok(())
}
