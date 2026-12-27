//! Real Metal acceptance against an explicitly selected local checkpoint.
#![forbid(unsafe_code)]
#![cfg(all(target_os = "macos", not(feature = "cuda")))]

use std::{
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use base64::{Engine as _, engine::general_purpose::STANDARD};
use image::{ImageFormat, Rgb, RgbImage};
use serde_json::json;
use tensa_gemma4::{
    ChatContent, ChatMessage, ContentPart, DefaultBackend, Error, Gemma4ChatModel,
    GenerationOptions, LoadOptions, ResponseFormat, StreamDelta,
};

#[test]
#[ignore = "set GEMMA4_MODEL_DIR to a local Gemma 4 MLX checkpoint"]
#[allow(clippy::disallowed_methods)]
fn test_should_constrain_cold_cached_and_cancelled_generation()
-> Result<(), Box<dyn std::error::Error>> {
    let dir =
        PathBuf::from(std::env::var_os("GEMMA4_MODEL_DIR").ok_or("missing GEMMA4_MODEL_DIR")?);
    let load = LoadOptions::default();
    let model = Gemma4ChatModel::load(Arc::new(DefaultBackend::new()?), &dir, load)?;
    let messages = [ChatMessage {
        role: "user".into(),
        content: ChatContent::Text("Write a poem in a Markdown code block.".into()),
    }];
    let prepare = || model.prepare_chat(&messages, &[], false);
    let format = ResponseFormat::JsonSchema {
        name: "test".into(),
        description: None,
        strict: true,
        schema: json!({
            "type":"object","required":["answer"],"additionalProperties":false,
            "properties":{"answer":{"enum":["blue","green"]}}
        }),
    };
    let mut opts = GenerationOptions {
        max_tokens: 64,
        temperature: 0.0,
        ..GenerationOptions::default()
    }
    .with_response_format(format);
    for temperature in [0.0, 0.8] {
        opts.sampling.temperature = temperature;
        let mut deltas = Vec::new();
        let result = model.generate_formatted(
            prepare()?.with_controls(Arc::default(), Some(42)),
            &opts,
            |delta| {
                deltas.push(delta);
                Ok(())
            },
            |_| {},
        )?;
        assert_eq!(result.finish_reason, "stop");
        assert_eq!(result.cached_prefix_tokens > 0, temperature > 0.0);
        assert!(matches!(deltas.as_slice(),[StreamDelta::Text(s)] if *s==result.text));
        let value: serde_json::Value = serde_json::from_str(&result.text)?;
        assert!(value == json!({"answer":"blue"}) || value == json!({"answer":"green"}));
    }
    assert!(
        model.supports_images(),
        "requires a vision-enabled checkpoint"
    );
    {
        let mut png = std::io::Cursor::new(Vec::new());
        RgbImage::from_pixel(96, 96, Rgb([0, 0, 255])).write_to(&mut png, ImageFormat::Png)?;
        let image = [ChatMessage {
            role: "user".into(),
            content: ChatContent::Parts(vec![
                ContentPart::Image(STANDARD.encode(png.into_inner())),
                ContentPart::Text("What color?".into()),
            ]),
        }];
        let prompt = model.prepare_chat(&image, &[], false)?;
        assert_eq!(prompt.image_count(), 1);
        let result = model.generate_formatted(
            prompt.with_controls(Arc::default(), Some(42)),
            &opts,
            |_| Ok(()),
            |_| {},
        )?;
        let value: serde_json::Value = serde_json::from_str(&result.text)?;
        assert!(value == json!({"answer":"blue"}) || value == json!({"answer":"green"}));
    }
    opts.sampling.max_tokens = 1;
    let mut emitted = false;
    let truncated = model.generate_formatted(
        prepare()?,
        &opts,
        |_| {
            emitted = true;
            Ok(())
        },
        |_| {},
    );
    assert!(matches!(
        truncated,
        Err(Error::Length {
            generated_tokens: 1
        })
    ));
    let cancel = Arc::new(AtomicBool::new(false));
    let cancelled = model.generate_formatted(
        prepare()?.with_controls(cancel.clone(), None),
        &opts,
        |_| {
            emitted = true;
            Ok(())
        },
        |_| cancel.store(true, Ordering::Release),
    );
    assert!(matches!(cancelled, Err(Error::Cancelled)));
    assert!(!emitted);
    Ok(())
}
