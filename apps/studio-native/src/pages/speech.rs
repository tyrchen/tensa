//! The Speech page: the voice, its speed, pitch and tone on the left; the
//! text, the clip made and the clips kept on the right, as the web Studio
//! lays it out; the voice cloning and the recording studio a tab away.

use std::rc::Rc;

use nsh_base::{SliderValue, button, slider, theme};
use nsh_core::prelude::*;

use crate::{
    api::speech::{SavedVoice, TtsEngine, Voices},
    store::speech::{
        self, COSYVOICE3_STYLE_PRESETS, ReferenceAudio, SpeechState, Stage, TONE_PRESETS,
        VoiceChoice,
    },
    ui::{
        controls::{
            ghost_icon_button, ghost_row_button, primary_button, secondary_button, toggle_field,
        },
        form::{bound_area, bound_field},
        icons::{IconName, Tint, icon},
        palette,
        parts::{MONO, time_ago, waveform},
        playback::{fraction_of, is_playing, play_button, restart, seek_to, timecode_of},
        web,
        web::{chip, copy_button, icon_ghost, icon_square, inner_box, text_mono},
    },
};

/// The page: the voice studio, or the recording studio that trains a voice.
pub fn speech_page() -> impl IntoElement {
    speech::load();
    // `IndexTTS` and `CosyVoice3` speak in the first saved voice until another is chosen.
    effect(move || {
        speech::speech().with(|state| state.engine);
        speech::voices().with(|voices| (voices.indextts_voices.len(), voices.voices.len()));
        speech::set_default_index_voice();
        speech::set_default_cosyvoice_voice();
    });
    let stage = speech::stage();
    view()
        .flex_1()
        .flex_col()
        .min_h_0()
        .child(header())
        .child(
            view()
                .flex_row()
                .items_center()
                .justify_between()
                .gap_3()
                .px_5()
                .py_2()
                .border_b_1()
                .border_b_color(palette::border())
                .bg(move || AdaptiveColor::rgb(0x00F5_F3EC, 0x0016_1614).opacity(0.8))
                .child(
                    view()
                        .flex_row()
                        .items_center()
                        .gap_0p5()
                        .rounded(px(12.0))
                        .border_1()
                        .border_color(palette::border())
                        .bg(palette::card())
                        .p_0p5()
                        .child(stage_tab(
                            "Text to Speech",
                            IconName::AudioLines,
                            stage,
                            Stage::Speak,
                            None::<fn() -> usize>,
                        ))
                        .child(stage_tab(
                            "Voice Cloning",
                            IconName::Sparkles,
                            stage,
                            Stage::Clone,
                            Some(|| speech::voices().with(|voices| voices.voices.len())),
                        ))
                        .child(when(
                            move || {
                                speech::speech().with(|state| state.engine != TtsEngine::CosyVoice3)
                            },
                            move || {
                                stage_tab(
                                    "LoRA Recording Studio",
                                    IconName::Mic,
                                    stage,
                                    Stage::Record,
                                    None::<fn() -> usize>,
                                )
                            },
                        )),
                )
                .child(
                    text(move || {
                        SharedString::from(match speech::speech().with(|state| state.engine) {
                            TtsEngine::CosyVoice3 => "Dialects, styles & live playback",
                            TtsEngine::VoxCpm | TtsEngine::IndexTts => {
                                "Fast live playback · High-fidelity voices"
                            }
                        })
                    })
                    .text_xs()
                    .text_color(palette::text_muted()),
                ),
        )
        .child(when(
            move || stage.get() == Stage::Record,
            move || {
                view()
                    .flex_1()
                    .flex_col()
                    .min_h_0()
                    .p_5()
                    .child(crate::pages::recording::recording_studio())
            },
        ))
        .child(when(
            move || stage.get() == Stage::Clone,
            move || view().flex_1().min_h_0().p_5().child(cloning_view()),
        ))
        .child(when(
            move || stage.get() == Stage::Speak,
            move || speak_view(stage),
        ))
}

/// The Text to Speech view: `VoxCPM`'s (the voice column, then the text) or
/// `IndexTTS`'s, the web Studio's own layout for it.
fn speak_view(stage: Signal<Stage>) -> impl IntoElement {
    // Only the engine decides the layout: a view rebuilt on every keystroke
    // would take the keyboard from the text box.
    let engine = computed(move || speech::speech().with(|state| state.engine));
    dynamic(move || {
        if engine.get() == TtsEngine::IndexTts {
            indextts_view().into_element()
        } else {
            let show_cli = engine.get() != TtsEngine::CosyVoice3;
            view()
                .flex_1()
                .min_h_0()
                .flex_row()
                .child(voice_and_tone(stage))
                .child(
                    scroll().flex_1().min_w_0().child(
                        view()
                            .flex_col()
                            .gap_4()
                            .p_5()
                            .child(synthesize_card())
                            .child(output_audio(show_cli))
                            .child(clips()),
                    ),
                )
                .into_element()
        }
    })
}

/// How many bytes the director script may run to, as the web's.
const SCRIPT_MAX_BYTES: usize = 16_384;

/// The web Studio's `IndexTTS` workbench: the script, what it costs, its
/// result and its clips on the left; the voice, the pacing, the emotions and
/// the sampling on the right.
fn indextts_view() -> impl IntoElement {
    view()
        .flex_1()
        .min_h_0()
        .flex_row()
        .child(
            scroll().flex_1().min_w_0().child(
                view()
                    .flex_col()
                    .gap_4()
                    .p_5()
                    .child(script_card())
                    .child(audition_strip())
                    .child(output_audio(false))
                    .child(clips()),
            ),
        )
        .child(
            view()
                .w(px(360.0))
                .flex_shrink_0()
                .min_h_0()
                .border_l_1()
                .border_l_color(palette::border())
                .bg(move || AdaptiveColor::rgb(0x00F5_F3EC, 0x0018_1616).opacity(0.7))
                .child(
                    scroll().flex_1().child(
                        view()
                            .flex_col()
                            .gap_4()
                            .p_4()
                            .child(index_card(
                                "01 · Speaker Voice",
                                view()
                                    .flex_col()
                                    .gap_2()
                                    .child(speaker_voice_body())
                                    .child(zero_shot_reference()),
                            ))
                            .child(index_card("02 · Language & Pacing", language_pacing()))
                            .child(index_card("03 · 8-Class Emotion Mixer", emotion_mixer()))
                            .child(index_card(
                                "04 · Advanced Sampling",
                                advanced_sampling_card(),
                            )),
                    ),
                ),
        )
}

/// One of the right column's cards: the web's white card with its numbered
/// name.
fn index_card(name: &'static str, body: impl IntoElement) -> impl IntoElement {
    view()
        .flex_col()
        .gap_2()
        .p_3p5()
        .rounded(px(16.0))
        .border_1()
        .border_color(palette::border())
        .bg(palette::card())
        .child(
            view()
                .flex_row()
                .items_center()
                .justify_between()
                .child(
                    text(name)
                        .text_xs()
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(palette::text()),
                )
                // The web's refresh beside the first card's name: the
                // `.itts_voice` list is read again.
                .child(when(
                    move || name == "01 · Speaker Voice",
                    || {
                        ghost_icon_button(
                            IconName::Refresh,
                            "Refresh .itts_voice list",
                            speech::reload_voices,
                        )
                    },
                )),
        )
        .child(body)
}

/// The script: the web's Expressive Director Script card, with its byte
/// count, the inline control chips, the `DeepSeek` annotation and the cheatsheet.
fn script_card() -> impl IntoElement {
    let bytes = move || speech::speech().with(|state| state.text.len());
    view()
        .flex_col()
        .gap_3()
        .p_4()
        .rounded(px(16.0))
        .border_1()
        .border_color(palette::border())
        .bg(palette::card())
        .child(
            view()
                .flex_row()
                .items_start()
                .justify_between()
                .gap_2()
                .child(
                    view()
                        .flex_col()
                        .gap_0p5()
                        .child(
                            text("Expressive Director Script")
                                .text_size(px(16.0))
                                .font_family(crate::ui::parts::SERIF)
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(palette::text()),
                        )
                        .child(
                            text(
                                "Separate paragraphs with blank lines; embed inline [[emo=...]] / \
                                 [[speed=...]] / [[pause=...]] controls",
                            )
                            .text_size(px(11.0))
                            .text_color(palette::text_muted()),
                        ),
                )
                .child(
                    text(move || format!("{} / {SCRIPT_MAX_BYTES} B", bytes()))
                        .text_size(px(11.0))
                        .font_family(MONO)
                        .text_color(move || {
                            if bytes() > SCRIPT_MAX_BYTES {
                                palette::danger()
                            } else {
                                palette::text_subtle()
                            }
                        }),
                ),
        )
        .child(crate::ui::web::small_area(
            speech::speech,
            "Paste prose, poetry, or dialogue here…",
            150.0,
            false,
            |state| state.text.clone(),
            |state, value| state.text = value,
        ))
        .child(director_snippets())
        .child(
            view()
                .flex_row()
                .flex_wrap()
                .items_center()
                .gap_2()
                .child(web::border_button(
                    "Annotate the script",
                    Some(IconName::Sparkles),
                    speech::annotate,
                    || !speech::speech().with(SpeechState::can_annotate),
                ))
                .child(when(
                    move || speech::speech().with(|state| state.annotating),
                    || {
                        text("Annotating…")
                            .text_size(px(11.0))
                            .text_color(palette::text_muted())
                    },
                ))
                .child(when(
                    move || speech::speech().with(|state| state.text_before_annotate.is_some()),
                    || secondary_button("Restore Original", speech::restore_before_annotate),
                ))
                .child(view().flex_1().child(bound_field(
                    speech::speech,
                    "Optional DeepSeek API Key (or env)",
                    |state| state.deepseek_key.clone(),
                    |state, value| state.deepseek_key = value,
                ))),
        )
        .child(cheatsheet())
}

/// The web's checkbox: an orange tick in a square, and its words.
fn check_row(
    label: &'static str,
    on: impl Fn() -> bool + Copy + 'static,
    set: impl Fn(bool) + Copy + 'static,
) -> impl IntoElement {
    button()
        .on_press(move || set(!on()))
        .accessibility_label(label)
        .flex_row()
        .items_center()
        .gap_2()
        .child(
            view()
                .size(px(14.0))
                .items_center()
                .justify_center()
                .rounded(px(3.0))
                .border_1()
                .border_color(move || {
                    if on() {
                        palette::accent()
                    } else {
                        palette::border()
                    }
                })
                .bg(move || {
                    if on() {
                        palette::accent()
                    } else {
                        palette::card()
                    }
                })
                .child(when(on, || {
                    icon()
                        .name(IconName::Check)
                        .size(10.0)
                        .tint(move || Tint::from(palette::segment()))
                })),
        )
        .child(
            text(label)
                .text_xs()
                .font_weight(FontWeight::MEDIUM)
                .text_color(palette::text()),
        )
}

/// The action strip: stream and audition live, how far it is, mute the
/// preview, stop, synthesize.
fn audition_strip() -> impl IntoElement {
    view()
        .flex_row()
        .flex_wrap()
        .items_center()
        .justify_between()
        .gap_3()
        .px_4()
        .py_3()
        .rounded(px(16.0))
        .border_1()
        .border_color(palette::border())
        .bg(palette::card())
        .child(
            view()
                .flex_row()
                .flex_wrap()
                .items_center()
                .gap_3()
                .child(check_row(
                    "Stream & Audition Live",
                    || speech::speech().with(|state| state.stream),
                    |on| speech::update(move |state| state.stream = on),
                ))
                .child(when(
                    move || speech::speech().with(|state| state.status.is_some()),
                    move || {
                        text(move || {
                            speech::speech().with(|state| state.status.clone().unwrap_or_default())
                        })
                        .text_size(px(11.0))
                        .font_family(MONO)
                        .text_color(palette::text_muted())
                    },
                )),
        )
        .child(
            view()
                .flex_row()
                .items_center()
                .gap_2()
                .child(when(
                    move || speech::speech().with(|state| state.auditioning),
                    || {
                        web::border_button(
                            "Mute Preview",
                            Some(IconName::VolumeX),
                            speech::mute_preview,
                            || false,
                        )
                    },
                ))
                .child(when(
                    move || speech::speech().with(|state| state.busy),
                    || web::border_button("Stop", Some(IconName::Square), speech::stop, || false),
                ))
                .child(web::accent_button(
                    "Synthesize Speech",
                    Some(IconName::Sparkles),
                    || {
                        let _ = speech::generate();
                    },
                    || {
                        speech::speech().with(|state| {
                            state.busy
                                || state.text.trim().is_empty()
                                || state.text.len() > SCRIPT_MAX_BYTES
                        })
                    },
                )),
        )
        .child(when(
            move || speech::speech().with(|state| state.error.is_some()),
            move || {
                text(move || speech::speech().with(|state| state.error.clone().unwrap_or_default()))
                    .text_xs()
                    .w_full()
                    .text_color(palette::danger())
            },
        ))
}

/// 02 · Language & Pacing: the language, the speed, the paragraph pause, the
/// high-fidelity rate and the cross-segment continuity.
fn language_pacing() -> impl IntoElement {
    let speed = move || f64::from(speech::speech().with(|state| state.speed));
    let pause = move || {
        speech::speech().with(|state| {
            state
                .paragraph_pause_ms
                .trim()
                .parse::<f64>()
                .unwrap_or(0.0)
        })
    };
    view()
        .flex_col()
        .gap_2()
        .child(
            view()
                .flex_col()
                .gap_1()
                .items_start()
                .child(web::field_label("Language (7 supported)"))
                .child(web::small_choice(
                    move || {
                        let code = speech::speech().with(|state| state.language.clone());
                        Some(SharedString::from(if code.is_empty() {
                            "zh".to_owned()
                        } else {
                            code
                        }))
                    },
                    speech::INDEX_LANGUAGES
                        .iter()
                        .map(|(code, label)| {
                            (SharedString::from(*code), SharedString::from(*label))
                        })
                        .collect(),
                    "普通话 (zh)",
                    "Language",
                    |picked: &SharedString| {
                        let code = picked.to_string();
                        speech::update(move |state| state.language.clone_from(&code));
                    },
                )),
        )
        .child(knob_label("Default Speed", move || {
            format!("{:.1}×", speed())
        }))
        .child(knob_slider("Default Speed", speed, 0.5, 2.0, 0.1, |next| {
            #[allow(clippy::cast_possible_truncation)] // a speed within 0.5..=2.0
            speech::update(move |state| state.speed = next as f32);
        }))
        .child(knob_label("Paragraph Pause", move || {
            format!("{} ms", pause())
        }))
        .child(knob_slider(
            "Paragraph Pause",
            pause,
            0.0,
            2000.0,
            100.0,
            |next| speech::update(move |state| state.paragraph_pause_ms = format!("{next:.0}")),
        ))
        .child(check_row(
            "48 kHz Hi-Fi",
            || speech::speech().with(|state| state.hifi),
            |on| speech::update(move |state| state.hifi = on),
        ))
        .child(check_row(
            "Cross-segment continuity",
            || speech::speech().with(|state| state.continuity),
            |on| speech::update(move |state| state.continuity = on),
        ))
}

/// 03 · The eight emotions, how strongly they color the voice, and the clip
/// that carries the emotion instead.
fn emotion_mixer() -> impl IntoElement {
    let alpha =
        move || speech::speech().with(|state| state.emo_alpha.trim().parse::<f64>().unwrap_or(1.0));
    let emo_name = move || {
        speech::speech().with(|state| {
            state
                .emo_audio
                .as_ref()
                .map_or_else(String::new, ReferenceAudio::label)
        })
    };
    view()
        .flex_col()
        .gap_2()
        .child(emotion_sliders())
        .child(knob_label("Emotion Alpha", move || {
            format!("{:.2}", alpha())
        }))
        .child(knob_slider(
            "Emotion Alpha",
            alpha,
            0.0,
            2.0,
            0.05,
            |next| speech::update(move |state| state.emo_alpha = format!("{next:.2}")),
        ))
        .child(
            view()
                .flex_row()
                .flex_wrap()
                .items_center()
                .gap_2()
                .child(web::border_button(
                    "Emotion Ref Audio",
                    Some(IconName::Upload),
                    speech::pick_emo_audio,
                    || false,
                ))
                .child(when(
                    move || !emo_name().is_empty(),
                    move || {
                        text(move || format!("Emo Ref: {}", emo_name()))
                            .text_size(px(10.0))
                            .font_family(MONO)
                            .text_color(palette::ok())
                    },
                ))
                .child(when(
                    move || !emo_name().is_empty(),
                    move || {
                        button()
                            .on_press(speech::drop_emo_audio)
                            .accessibility_label("Clear the emotion reference")
                            .child(
                                text("Clear")
                                    .text_size(px(10.0))
                                    .text_color(palette::danger()),
                            )
                    },
                )),
        )
}

/// 04 · Advanced Sampling: the temperature, the top-k, the seed, and the
/// deterministic decoding.
fn advanced_sampling_card() -> impl IntoElement {
    let temperature = move || {
        speech::speech().with(|state| state.temperature.trim().parse::<f64>().unwrap_or(0.8))
    };
    view()
        .flex_col()
        .gap_2()
        .child(knob_label("Temperature", move || {
            format!("{:.2}", temperature())
        }))
        .child(knob_slider(
            "Temperature",
            temperature,
            0.05,
            2.0,
            0.05,
            |next| speech::update(move |state| state.temperature = format!("{next:.2}")),
        ))
        .child(bound_field(
            speech::speech,
            "Top-K",
            |state| state.top_k.clone(),
            |state, value| state.top_k = value,
        ))
        .child(
            view()
                .flex_col()
                .gap_1()
                .items_start()
                .child(web::field_label("Seed"))
                .child(web::small_field(
                    speech::speech,
                    "Random",
                    false,
                    |state| state.seed.clone(),
                    |state, value| state.seed = value,
                )),
        )
        .child(check_row(
            "Deterministic greedy decoding",
            || speech::speech().with(|state| state.greedy),
            |on| speech::update(move |state| state.greedy = on),
        ))
}

/// The page's head: the icon, the title, the line under it following the
/// engine, and the engine switch.
fn header() -> impl IntoElement {
    view()
        .flex_row()
        .items_center()
        .justify_between()
        .gap_3()
        .h(px(48.0))
        .flex_shrink_0()
        .px_5()
        .border_b_1()
        .border_b_color(palette::border())
        .bg(palette::card().opacity(0.85))
        .child(
            view()
                .flex_row()
                .items_center()
                .gap_3()
                .child(
                    view()
                        .size(px(32.0))
                        .items_center()
                        .justify_center()
                        .rounded(px(12.0))
                        .bg(palette::accent().opacity(0.15))
                        .child(
                            icon()
                                .name(IconName::AudioLines)
                                .size(16.0)
                                .tint(move || Tint::from(palette::accent())),
                        ),
                )
                .child(
                    view()
                        .flex_col()
                        .items_start()
                        .child(
                            text("Speech Studio")
                                .text_size(px(16.0))
                                .font_family(crate::ui::parts::SERIF)
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(palette::text()),
                        )
                        .child(
                            text(move || {
                                SharedString::from(
                                    match speech::speech().with(|state| state.engine) {
                                        TtsEngine::IndexTts => {
                                            "IndexTTS-2.5 · Director scripts & fine-grained \
                                             emotion control"
                                        }
                                        TtsEngine::CosyVoice3 => {
                                            "Fun-CosyVoice 3.0 · Expressive speech, dialects & \
                                             voice cloning"
                                        }
                                        TtsEngine::VoxCpm => {
                                            "VoxCPM2 · Natural voices, instant cloning & voice \
                                             training"
                                        }
                                    },
                                )
                            })
                            .text_size(px(11.0))
                            .text_color(palette::text_muted()),
                        ),
                ),
        )
        .child(engine_switch())
}

/// `VoxCPM2` or `IndexTTS-2.5`, as the web Studio's segmented switch: the
/// chosen engine on a white segment of the tan track.
fn engine_switch() -> impl IntoElement {
    view()
        .flex_row()
        .items_center()
        .gap_0p5()
        .rounded(px(12.0))
        .border_1()
        .border_color(palette::border())
        .bg(move || AdaptiveColor::rgb(0x00F5_F3EC, 0x0014_1413))
        .p_0p5()
        .children(TtsEngine::ALL.into_iter().map(|engine| {
            let on = move || speech::speech().with(|state| state.engine) == engine;
            button()
                .on_press(move || speech::update(move |state| state.engine = engine))
                .accessibility_label(engine.label())
                .flex_row()
                .items_center()
                .gap_1p5()
                .px_3()
                .py_1()
                .rounded(px(8.0))
                .style_when(on, |style| {
                    style.bg(AdaptiveColor::rgb(0x00FF_FFFF, 0x0026_2624))
                })
                .child(
                    icon()
                        .name(match engine {
                            TtsEngine::VoxCpm | TtsEngine::CosyVoice3 => IconName::AudioLines,
                            TtsEngine::IndexTts => IconName::Sparkles,
                        })
                        .size(14.0)
                        .tint(move || {
                            Tint::from(if on() {
                                palette::text()
                            } else {
                                palette::text_muted()
                            })
                        }),
                )
                .child(
                    text(engine.label())
                        .text_xs()
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(palette::text),
                )
                .child(
                    text(move || SharedString::from(format!("({})", engine.id())))
                        .text_size(px(10.0))
                        .font_family(MONO)
                        .text_color(palette::text_subtle),
                )
        }))
}

/// A stage of the page: pressed to show it; the one shown in the brand's
/// fill, as the web Studio's sub-navigation tabs.
fn stage_tab(
    label: &'static str,
    glyph: IconName,
    stage: Signal<Stage>,
    it: Stage,
    count: Option<impl Fn() -> usize + 'static>,
) -> impl IntoElement {
    let count = count.map(Rc::new);
    let counted = count.clone();
    button()
        .on_press(move || stage.set(it))
        .accessibility_label(label)
        .flex_row()
        .items_center()
        .gap_1p5()
        .px_3()
        .py_1()
        .rounded(px(8.0))
        .style_when(move || stage.get() == it, |s| s.bg(palette::accent()))
        .child(icon().name(glyph).size(14.0).tint(move || {
            Tint::from(if stage.get() == it {
                palette::segment()
            } else {
                palette::text_muted()
            })
        }))
        .child(
            text(label)
                .text_xs()
                .font_weight(FontWeight::MEDIUM)
                .text_color(move || {
                    if stage.get() == it {
                        palette::segment()
                    } else {
                        palette::text_muted()
                    }
                }),
        )
        // The count, as the web's "Voice Cloning (1)": whenever there is one.
        .child(when(
            move || counted.as_ref().is_some_and(|count| count() > 0),
            move || {
                let count = count.clone();
                text(move || {
                    let shown = count.clone().map_or(0, |count| count());
                    format!("({shown})")
                })
                .text_xs()
                .font_weight(FontWeight::MEDIUM)
                .text_color(move || {
                    if stage.get() == it {
                        palette::segment()
                    } else {
                        palette::text_muted()
                    }
                })
            },
        ))
}

// --- The voice, the speed, the pitch and the tone ------------------------------

/// The left column: the voice (cloned, or a design preset), then the speed,
/// the pitch and the tone, then the advanced settings.
fn voice_and_tone(stage: Signal<Stage>) -> impl IntoElement {
    view()
        .w(px(440.0))
        .flex_shrink_0()
        .flex_col()
        .min_h_0()
        .bg(move || AdaptiveColor::rgb(0x00F5_F3EC, 0x0018_1816).opacity(0.6))
        .border_r_1()
        .border_r_color(palette::border())
        .child(
            scroll().flex_1().child(
                view()
                    .flex_col()
                    .gap_4()
                    .p_4()
                    .child(choose_voice(stage))
                    .child(speed_pitch_tone())
                    .child(advanced_settings()),
            ),
        )
}

/// A small caps label, as the web Studio names its sections.
fn section_label(label: impl Fn() -> String + 'static) -> impl IntoElement {
    text(move || SharedString::from(label()))
        .text_size(px(11.0))
        .font_weight(FontWeight::SEMIBOLD)
        .text_color(move || theme().muted_foreground)
}

/// The Choose Voice section: for `VoxCPM` the cloned voices and then the
/// design presets; for `IndexTTS` the web Studio's "01 · Speaker Voice":
/// its `.itts_voice` profiles and the zero-shot reference `WAV`.
fn choose_voice(stage: Signal<Stage>) -> impl IntoElement {
    vox_choose_voice(stage)
}

/// The registered `.itts_voice` profiles as cards, or the web's word that
/// there are none (the card around them is named by the caller).
fn speaker_voice_body() -> impl IntoElement {
    dynamic(move || {
        let voices: Voices = speech::voices().get();
        if voices.indextts_voices.is_empty() {
            return text(
                "No `.itts_voice` profiles found. Upload a reference WAV below for zero-shot \
                 synthesis.",
            )
            .text_xs()
            .text_color(move || theme().muted_foreground)
            .into_element();
        }
        let chosen = speech::speech().with(|state| state.voice.clone());
        let cards: Vec<(String, String, String, bool)> = voices
            .indextts_voices
            .iter()
            .map(|voice| {
                (
                    format!("voice:{}", voice.id),
                    voice.id.clone(),
                    voice.duration_secs.map_or_else(
                        || "registered voice".to_owned(),
                        |secs| format!("{secs:.1}s reference"),
                    ),
                    chosen == VoiceChoice::Saved(voice.id.clone()),
                )
            })
            .collect();
        voice_card_grid(cards).into_element()
    })
}

/// The zero-shot reference `WAV`, as the web's: chosen, replaced, cleared,
/// and named while it stands in for a voice.
fn zero_shot_reference() -> impl IntoElement {
    let has = move || speech::speech().with(|state| state.ref_audio.is_some());
    view()
        .flex_col()
        .gap_1()
        .items_start()
        .pt_1()
        .child(
            view()
                .flex_row()
                .items_center()
                .gap_2()
                .child(
                    button()
                        .on_press(speech::pick_reference_audio)
                        .accessibility_label("Zero-shot Ref WAV")
                        .flex_row()
                        .items_center()
                        .gap_1()
                        .px_2p5()
                        .py_1()
                        .rounded(px(8.0))
                        .border_1()
                        .border_color(palette::border())
                        .bg(palette::card())
                        .child(
                            icon()
                                .name(IconName::Upload)
                                .size(12.0)
                                .tint(move || Tint::from(palette::text_body())),
                        )
                        .child(
                            text(move || {
                                if has() {
                                    "Replace Ref WAV"
                                } else {
                                    "Zero-shot Ref WAV"
                                }
                            })
                            .text_size(px(11.0))
                            .text_color(palette::text()),
                        ),
                )
                .child(when(has, || {
                    button()
                        .on_press(speech::drop_reference_audio)
                        .accessibility_label("Clear the reference WAV")
                        .child(
                            text("Clear")
                                .text_size(px(10.0))
                                .text_color(palette::danger()),
                        )
                })),
        )
        .child(when(has, move || {
            text(move || {
                format!(
                    "Using: {}",
                    speech::speech().with(|state| {
                        state
                            .ref_audio
                            .as_ref()
                            .map_or_else(String::new, ReferenceAudio::label)
                    })
                )
            })
            .text_size(px(10.0))
            .font_family(crate::ui::parts::MONO)
            .text_color(palette::ok())
        }))
}

/// The `VoxCPM` voice: the cloned voices, then the built-in design presets.
fn vox_choose_voice(stage: Signal<Stage>) -> impl IntoElement {
    view()
        .flex_col()
        .gap_2()
        .child(
            view()
                .flex_row()
                .items_center()
                .justify_between()
                .child(section_label(|| "1. Choose Voice".to_owned()))
                .child(
                    button()
                        .on_press(move || stage.set(Stage::Clone))
                        .accessibility_label("Clone a new voice")
                        .active(|s| s.opacity(0.6))
                        .child(
                            text("+ Clone new voice")
                                .text_size(px(11.0))
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(palette::accent()),
                        ),
                ),
        )
        .child(cloned_voices())
        .child(when(
            move || speech::speech().with(|state| state.engine != TtsEngine::CosyVoice3),
            design_presets,
        ))
        .child(when(
            move || speech::speech().with(|state| state.engine == TtsEngine::CosyVoice3),
            || {
                view()
                    .flex_col()
                    .gap_2()
                    .child(reference_audio())
                    .child(ghost_icon_button(
                        IconName::Refresh,
                        "Refresh the voices",
                        speech::reload_voices,
                    ))
            },
        ))
}

/// MY CLONED VOICES: each with a way to hear it, use it or drop it.
fn cloned_voices() -> impl IntoElement {
    view()
        .flex_col()
        .gap_1()
        .items_start()
        .child(section_label(|| "MY CLONED VOICES".to_owned()))
        .child(dynamic(move || {
            let voices = speech::voices().get();
            if voices.voices.is_empty() {
                return text(
                    "None yet: pick a reference clip under Text to Speech and save it as a voice.",
                )
                .text_xs()
                .text_color(move || theme().muted_foreground)
                .into_element();
            }
            let chosen = speech::speech().with(|state| state.voice.clone());
            let mut grid = view().flex_row().flex_wrap().gap_1p5().w_full();
            for voice in &voices.voices {
                let on = chosen == VoiceChoice::Saved(voice.name.clone());
                grid = grid.child(cloned_voice_card(voice, on));
            }
            grid.into_element()
        }))
}

/// A cloned voice as the web's card: the description (else the name), the
/// clone's kind with its reference's length, and ways to hear it or drop it.
fn cloned_voice_card(voice: &SavedVoice, on: bool) -> impl IntoElement {
    let name = voice.name.clone();
    // The web's card: the description, else the name; and the clone's kind,
    // with its reference's length.
    let shown = voice
        .description
        .clone()
        .filter(|description| !description.trim().is_empty())
        .unwrap_or_else(|| name.clone());
    let kind = format!(
        "{}{}",
        if voice.has_prompt_audio {
            "Hi-Fi Clone"
        } else {
            "Fast Clone"
        },
        voice
            .duration_secs
            .map_or_else(String::new, |secs| format!(" · {secs:.1}s"))
    );
    let pick = name.clone();
    let preview = Rc::new(name.clone());
    let label = format!("Voice {name}");
    let delete = name;
    button()
        .on_press(move || speech::pick_voice(&format!("voice:{pick}")))
        .accessibility_label(label)
        .w(px(205.0))
        .flex_row()
        .items_center()
        .gap_2()
        .p_2()
        .rounded(px(12.0))
        .border_1()
        .border_color(move || {
            if on {
                palette::accent()
            } else {
                palette::border()
            }
        })
        .style_when(on, |style| style.bg(palette::accent().opacity(0.12)))
        .style_when(move || !on, |style| style.bg(palette::card()))
        .child(
            icon()
                .name(IconName::WarmSpark)
                .size(14.0)
                .tint(move || Tint::from(palette::accent())),
        )
        .child(
            view()
                .flex_col()
                .gap_0p5()
                .items_start()
                .flex_1()
                .min_w_0()
                .child(
                    text(shown.clone())
                        .text_xs()
                        .font_weight(FontWeight::MEDIUM)
                        .number_of_lines(1)
                        .text_color(palette::text()),
                )
                .child(
                    text(kind.clone())
                        .text_size(px(10.0))
                        .text_color(palette::text_subtle()),
                ),
        )
        .child(when(voice.has_ref_audio, move || {
            let preview = preview.clone();
            ghost_row_button(IconName::Play, "Preview the voice", move || {
                speech::preview_voice(&preview);
            })
        }))
        .child(ghost_row_button(
            IconName::Trash,
            "Delete the voice",
            move || {
                speech::delete_voice(&delete);
            },
        ))
}

/// BUILT-IN VOICE DESIGN PRESETS as cards, two across; the default voice first.
fn design_presets() -> impl IntoElement {
    view()
        .flex_col()
        .gap_1()
        .items_start()
        .child(section_label(|| "BUILT-IN VOICE DESIGN PRESETS".to_owned()))
        .child(dynamic(move || {
            let voices: Voices = speech::voices().get();
            let chosen = speech::speech().with(|state| state.voice.clone());
            let mut cards: Vec<(String, String, String, bool)> = vec![(
                "default".to_owned(),
                "Default Natural".to_owned(),
                "Base VoxCPM2 voice".to_owned(),
                chosen == VoiceChoice::Default,
            )];
            for preset in &voices.presets {
                cards.push((
                    format!("preset:{}", preset.id),
                    preset.label.clone(),
                    preset
                        .label_zh
                        .clone()
                        .unwrap_or_else(|| preset.category.clone()),
                    chosen == VoiceChoice::Preset(preset.id.clone()),
                ));
            }
            voice_card_grid(cards)
        }))
        .child(ghost_icon_button(
            IconName::Refresh,
            "Refresh the voices",
            speech::reload_voices,
        ))
}

/// Voice cards two across: the value picked on press, its name, a line under,
/// and whether it is the one chosen.
#[allow(
    clippy::needless_pass_by_value,
    reason = "the cards are consumed into the rows, and a borrow would tie the view to it"
)]
fn voice_card_grid(cards: Vec<(String, String, String, bool)>) -> impl IntoElement {
    let mut rows = view().flex_col().gap_2().w_full();
    for pair in cards.chunks(2) {
        let mut row = view().flex_row().gap_2().w_full();
        for (value, label, sub, on) in pair {
            let value = value.clone();
            let label = label.clone();
            let sub = sub.clone();
            let on = *on;
            row = row.child(
                button()
                    .on_press(move || speech::pick_voice(&value))
                    .accessibility_label(format!("Voice {label}"))
                    .flex_col()
                    .items_start()
                    .gap_0p5()
                    .flex_1()
                    .p_3()
                    .rounded(move || theme().radius)
                    .border_1()
                    .border_color(move || if on { theme().primary } else { theme().border })
                    .style_when(on, |style| style.bg(theme().primary.opacity(0.08)))
                    .bg(move || theme().card)
                    .child(
                        text(label.clone())
                            .text_sm()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(move || theme().foreground),
                    )
                    .child(
                        text(sub.clone())
                            .text_xs()
                            .text_color(move || theme().muted_foreground),
                    ),
            );
        }
        rows = rows.child(row);
    }
    rows
}
/// Speed, Pitch & Tone (the web's step 2): the speed with its chips and
/// the pitch kept, the pitch shift with its chips, and the tone as chips.
fn speed_pitch_tone() -> impl IntoElement {
    view()
        .flex_col()
        .gap_3()
        .p_4()
        .rounded(move || theme().radius)
        .bg(move || theme().card)
        .border_1()
        .border_color(move || theme().border)
        .child(section_label(|| "2. Speed, Pitch & Tone".to_owned()))
        .child(speed_block())
        .child(pitch_block())
        .child(
            text("Tone / Speaking Style")
                .text_sm()
                .text_color(move || theme().foreground),
        )
        .child(tone_chips())
        .child(when(
            move || speech::speech().with(|state| state.engine) == TtsEngine::IndexTts,
            || {
                view()
                    .flex_col()
                    .gap_1()
                    .items_start()
                    .child(web::field_label("Language"))
                    .child(web::small_choice(
                        move || {
                            let code = speech::speech().with(|state| state.language.clone());
                            let code = if code.is_empty() {
                                "zh".to_owned()
                            } else {
                                code
                            };
                            Some(SharedString::from(code))
                        },
                        speech::INDEX_LANGUAGES
                            .iter()
                            .map(|(code, label)| {
                                (SharedString::from(*code), SharedString::from(*label))
                            })
                            .collect(),
                        "普通话 (zh)",
                        "Language",
                        |picked: &SharedString| {
                            let code = picked.to_string();
                            speech::update(move |state| state.language.clone_from(&code));
                        },
                    ))
            },
        ))
}

/// A knob's name with its value, as the web Studio shows a slider's.
fn knob_label(name: &'static str, value: impl Fn() -> String + 'static) -> impl IntoElement {
    view()
        .flex_row()
        .items_center()
        .justify_between()
        .child(text(name).text_sm().text_color(move || theme().foreground))
        .child(
            text(value)
                .text_sm()
                .font_family(MONO)
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(move || theme().foreground),
        )
}

/// The speed: the slider, the web's chips, and the pitch kept.
fn speed_block() -> impl IntoElement {
    view()
        .flex_col()
        .gap_2()
        .child(knob_label("Speed", move || {
            format!("{:.2}×", speech::speech().with(|state| state.speed))
        }))
        .child(knob_slider(
            "Speed",
            move || f64::from(speech::speech().with(|state| state.speed)),
            0.5,
            2.0,
            0.05,
            |value| {
                #[allow(clippy::cast_possible_truncation)] // a slider's 0.5..=2.0
                let speed = (value as f32).clamp(0.25, 4.0);
                speech::update(move |state| state.speed = speed);
            },
        ))
        .child(
            view()
                .flex_row()
                .items_center()
                .gap_1()
                .child(speed_chip("0.8×", 0.8))
                .child(speed_chip("1×", 1.0))
                .child(speed_chip("1.2×", 1.2))
                .child(speed_chip("1.5×", 1.5))
                .child(view().flex_1())
                .child(
                    view()
                        .flex_row()
                        .items_center()
                        .gap_1()
                        .on_press(move || {
                            speech::update(|state| state.preserve_pitch = !state.preserve_pitch);
                        })
                        .child(
                            icon()
                                .name(IconName::Check)
                                .size(12.0)
                                .tint(move || Tint::from(theme().primary)),
                        )
                        .child(
                            text("Preserve pitch")
                                .text_xs()
                                .text_color(move || theme().foreground),
                        ),
                ),
        )
}

/// A speed preset: pressed, the speed is that.
fn speed_chip(label: &'static str, speed: f32) -> impl IntoElement {
    chip(
        label,
        move || (speech::speech().with(|state| state.speed) - speed).abs() < 0.001,
        move || speech::update(move |state| state.speed = speed),
    )
}

/// The pitch shift: the slider and the web's chips.
fn pitch_block() -> impl IntoElement {
    view()
        .flex_col()
        .gap_2()
        .child(knob_label("Pitch Shift", move || {
            let pitch = speech::speech().with(|state| state.pitch);
            format!("{pitch:+.1} st")
        }))
        .child(knob_slider(
            "Pitch shift",
            move || f64::from(speech::speech().with(|state| state.pitch)),
            -4.0,
            4.0,
            0.5,
            |value| {
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                // a slider's -4..=4
                let pitch = value as f32;
                speech::update(move |state| state.pitch = pitch);
            },
        ))
        .child(
            view()
                .flex_row()
                .flex_wrap()
                .items_center()
                .gap_1()
                .child(pitch_chip("Deep -2", -2.0))
                .child(pitch_chip("Warm -1", -1.0))
                .child(pitch_chip("Original 0", 0.0))
                .child(pitch_chip("Bright +1", 1.0))
                .child(pitch_chip("Higher +2", 2.0)),
        )
}

/// A knob's slider: the web Studio's track with the brand's thumb.
fn knob_slider(
    label: &'static str,
    value: impl Fn() -> f64 + 'static,
    min: f64,
    max: f64,
    step: f64,
    set: impl Fn(f64) + 'static,
) -> impl IntoElement {
    slider()
        .accessibility_label(label)
        .w_full()
        .h(px(22.0))
        .value(move || Some(SliderValue::Single(value())))
        .min(min)
        .max(max)
        .step(step)
        .track_style(|style| style.w_full().h(px(22.0)).justify_center())
        .indicator_style(|style| {
            style
                .h(px(4.0))
                .rounded(px(2.0))
                .bg(AdaptiveColor::rgb(0x0014_1413, 0x003A_3A38))
        })
        .range_style(|style| style.h(px(4.0)).rounded(px(2.0)).bg(palette::accent()))
        .thumb_style(|style| style.size(px(14.0)).rounded(px(7.0)).bg(theme().primary))
        .on_change(move |next: &SliderValue| {
            if let SliderValue::Single(next) = next {
                set(*next);
            }
        })
}

/// A pitch preset: pressed, the pitch is that many semitones.
fn pitch_chip(label: &'static str, semitones: f32) -> impl IntoElement {
    chip(
        label,
        move || (speech::speech().with(|state| state.pitch) - semitones).abs() < 0.001,
        move || speech::update(move |state| state.pitch = semitones),
    )
}

/// The tone presets as chips, the one whose instruction fills the field lit.
fn tone_chips() -> impl IntoElement {
    let engine = computed(move || speech::speech().with(|state| state.engine));
    view()
        .flex_col()
        .gap_1p5()
        .child(dynamic(move || {
            let presets: &[(&str, &str, &str)] = if engine.get() == TtsEngine::CosyVoice3 {
                &COSYVOICE3_STYLE_PRESETS
            } else {
                &TONE_PRESETS
            };
            view()
                .flex_row()
                .flex_wrap()
                .gap_1()
                .children(presets.iter().map(|(id, label, _)| {
                    let id = *id;
                    chip(
                        label,
                        move || speech::speech().with(|state| state.tone == id),
                        move || speech::pick_tone(id),
                    )
                }))
                .into_element()
        }))
        // The custom instruction, under the chips while `Custom…` is chosen.
        .child(when(
            move || speech::speech().with(|state| state.tone == "__custom__"),
            || {
                web::small_field(
                    speech::speech,
                    "Custom voice-design style instruction…",
                    false,
                    |state| state.custom_instruct.clone(),
                    |state, value| state.custom_instruct = value,
                )
            },
        ))
}

/// Advanced Synthesis Settings, shut until opened.
fn advanced_settings() -> impl IntoElement {
    view()
        .flex_col()
        .gap_2()
        .child(
            button()
                .on_press(move || speech::update(|state| state.advanced = !state.advanced))
                .accessibility_label("Advanced synthesis settings")
                .w_full()
                .flex_row()
                .items_center()
                .justify_between()
                .px_4()
                .py_3()
                .rounded(move || theme().radius)
                .border_1()
                .border_color(move || theme().border)
                .bg(move || theme().card)
                .child(
                    text("Advanced Settings")
                        .text_sm()
                        .text_color(move || theme().foreground),
                )
                .child(
                    text(move || {
                        if speech::speech().with(|state| state.advanced) {
                            "Hide".to_owned()
                        } else {
                            "Optional".to_owned()
                        }
                    })
                    .text_xs()
                    .text_color(move || theme().muted_foreground),
                ),
        )
        .child(when(
            move || speech::speech().with(|state| state.advanced),
            advanced,
        ))
}

// --- The text, the clip and the clips ------------------------------------------

/// Enter Text & Synthesize (the web's step 3): the samples, the text, and
/// the two ways to say it; the reference clip and the voice to save it as.
fn synthesize_card() -> impl IntoElement {
    view()
        .flex_col()
        .gap_3()
        .p_4()
        .rounded(move || theme().radius)
        .bg(move || theme().card)
        .border_1()
        .border_color(move || theme().border)
        .child(section_label(|| "3. Enter Text & Synthesize".to_owned()))
        .child(
            view()
                .flex_row()
                .items_center()
                .justify_between()
                .child(sample_texts())
                .child(
                    text(move || {
                        let chars = speech::speech().with(|state| state.text.chars().count());
                        format!("{chars} chars · ⌘+Enter")
                    })
                    .text_xs()
                    .font_family(MONO)
                    .text_color(move || theme().muted_foreground),
                ),
        )
        .child(when(
            move || speech::speech().with(|state| state.engine == TtsEngine::IndexTts),
            director_snippets,
        ))
        .child(bound_area(
            speech::speech,
            "Paste prose, poetry, or dialogue here…",
            120.0,
            |state| state.text.clone(),
            |state, value| state.text = value,
        ))
        .child(
            view()
                .flex_row()
                .flex_wrap()
                .items_center()
                .gap_2()
                .child(primary_button("Speak Now (Live Stream)", || {
                    speech::update(|state| state.stream = true);
                    let _ = speech::generate();
                }))
                .child(secondary_button("Generate & Save WAV", || {
                    speech::update(|state| state.stream = false);
                    let _ = speech::generate();
                }))
                .child(when(
                    move || speech::speech().with(|state| state.busy),
                    || secondary_button("Stop", speech::stop),
                )),
        )
        .child(when(
            move || speech::speech().with(|state| state.error.is_some()),
            || {
                text(move || speech::speech().with(|state| state.error.clone().unwrap_or_default()))
                    .text_xs()
                    .text_color(move || theme().destructive)
            },
        ))
        .child(when(
            move || speech::speech().with(|state| state.engine != TtsEngine::CosyVoice3),
            chunk_actions,
        ))
        .child(when(
            move || speech::speech().with(|state| state.engine == TtsEngine::IndexTts),
            cheatsheet,
        ))
}

/// The web Studio's inline control quick-insert chips: pressed, the snippet
/// goes at the end of the script.
fn director_snippets() -> impl IntoElement {
    view()
        .flex_row()
        .flex_wrap()
        .gap_1()
        .children(
            speech::DIRECTOR_SNIPPETS
                .into_iter()
                .map(|(label, insert)| {
                    button()
                        .on_press(move || speech::insert_control(insert))
                        .accessibility_label(label)
                        .rounded(px(6.0))
                        .border_1()
                        .border_color(palette::border())
                        .bg(palette::inner())
                        .px_2()
                        .py_0p5()
                        .active(|s| s.bg(palette::track()))
                        .child(
                            text(label)
                                .text_size(px(10.0))
                                .font_family(MONO)
                                .text_color(palette::text_body()),
                        )
                }),
        )
}

/// The collapsible inline control reference: the syntax and what it does.
fn cheatsheet() -> impl IntoElement {
    view()
        .flex_col()
        .rounded(px(12.0))
        .border_1()
        .border_color(palette::border_soft())
        .bg(palette::inner())
        .px_3()
        .py_2()
        .child(
            button()
                .on_press(speech::toggle_cheatsheet)
                .accessibility_label("Inline Control Syntax Cheatsheet")
                .w_full()
                .flex_row()
                .items_center()
                .justify_between()
                .child(
                    text("Inline Control Syntax Cheatsheet")
                        .text_size(px(11.0))
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(palette::text_body()),
                )
                .child(
                    icon()
                        .name(move || {
                            if speech::speech().with(|state| state.cheatsheet_open) {
                                IconName::ChevronUp
                            } else {
                                IconName::ChevronDown
                            }
                        })
                        .size(14.0)
                        .tint(move || Tint::from(palette::text_body())),
                ),
        )
        .child(when(
            move || speech::speech().with(|state| state.cheatsheet_open),
            || {
                view()
                    .flex_col()
                    .gap_1p5()
                    .mt_2()
                    .pt_2()
                    .border_t_1()
                    .border_t_color(palette::border())
                    .children(
                        speech::DIRECTOR_REFERENCE
                            .into_iter()
                            .map(|(syntax, what)| {
                                view()
                                    .flex_row()
                                    .items_baseline()
                                    .gap_1()
                                    .flex_wrap()
                                    .child(
                                        text(syntax)
                                            .text_size(px(10.0))
                                            .font_family(MONO)
                                            .text_color(palette::text_body()),
                                    )
                                    .child(
                                        text(format!("— {what}"))
                                            .text_size(px(10.0))
                                            .text_color(palette::text_muted()),
                                    )
                            }),
                    )
            },
        ))
}

fn output_audio(with_cli: bool) -> impl IntoElement {
    let clip = move || speech::speech().with(|state| state.latest.clone());
    let has_clip = move || clip().is_some();
    let clip_id = move || clip().map_or_else(String::new, |clip| clip.id);
    let clip_url = move || clip().map_or_else(String::new, |clip| clip.url());
    let wave_opacity = move || if has_clip() { 1.0_f32 } else { 0.4_f32 };
    view()
        .flex_col()
        .gap_3()
        .p_4()
        .rounded(px(16.0))
        .bg(palette::card())
        .border_1()
        .border_color(palette::border())
        .child(
            view()
                .flex_row()
                .flex_wrap()
                .items_center()
                .justify_between()
                .gap_2()
                .child(section_label(|| "Output Audio".to_owned()))
                // The web's summary line: what the clip cost.
                .child(when(
                    move || speech::speech().with(|state| state.summary.is_some()),
                    move || {
                        text(move || {
                            speech::speech().with(|state| state.summary.clone().unwrap_or_default())
                        })
                        .text_size(px(10.0))
                        .font_family(MONO)
                        .text_color(palette::text_muted())
                    },
                )),
        )
        .child(view().opacity(wave_opacity).child(waveform(
            56.0,
            move || speech::speech().with(|state| state.peaks.clone()),
            move || fraction_of(&clip_id()),
            move |fraction: f32| seek_to(&clip_id(), &clip_url(), fraction),
        )))
        .child(output_controls(has_clip, clip_id, clip_url))
        .child(when(move || with_cli, cli_box))
}

/// The row under the waveform: play or pause, restart, the time, the save.
fn output_controls(
    has_clip: impl Fn() -> bool + Copy + 'static,
    clip_id: impl Fn() -> String + Copy + 'static,
    clip_url: impl Fn() -> String + Copy + 'static,
) -> impl IntoElement {
    let playing = move || is_playing(&clip_id());
    let no_clip = move || !has_clip();
    view()
        .flex_row()
        .items_center()
        .gap_2()
        .pt_1()
        .child(
            button()
                .on_press(move || crate::audio::playback::toggle(&clip_id(), &clip_url()))
                .disabled(no_clip)
                .accessibility_label("Play")
                .h(px(32.0))
                .flex_row()
                .items_center()
                .gap_1p5()
                .rounded(px(8.0))
                .px_3()
                .bg(palette::accent())
                .active(|s| s.bg(palette::accent_deep()))
                .disabled_style(|s| s.opacity(0.4))
                .child(
                    icon()
                        .name(move || {
                            if playing() {
                                IconName::Pause
                            } else {
                                IconName::Play
                            }
                        })
                        .size(14.0)
                        .tint(move || Tint::from(palette::segment())),
                )
                .child(
                    text(move || SharedString::from(if playing() { "Pause" } else { "Play" }))
                        .text_xs()
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(palette::segment),
                ),
        )
        .child(icon_ghost(
            IconName::RotateCcw,
            "Restart",
            move || restart(&clip_id(), &clip_url()),
            no_clip,
        ))
        .child(text_mono(
            move || SharedString::from(timecode_of(&clip_id())),
            12.0,
            palette::text_muted,
        ))
        .child(view().flex_1())
        .child(when(has_clip, || {
            icon_square(
                IconName::Download,
                "Save the clip as a file",
                speech::save_latest,
                || false,
            )
        }))
}

/// The equivalent command, with a way to copy it.
fn cli_box() -> impl IntoElement {
    inner_box()
        .border_1()
        .border_color(palette::border_soft())
        .p_2p5()
        .flex_col()
        .gap_1()
        .child(
            view()
                .flex_row()
                .items_center()
                .justify_between()
                .child(
                    text("Equivalent CLI")
                        .text_size(px(10.0))
                        .text_color(palette::text_subtle()),
                )
                .child(copy_button(
                    move || speech::speech().with(|state| state.copied_cli),
                    speech::copy_cli,
                )),
        )
        .child(text_mono(speech::cli_command, 11.0, palette::text_body))
}

/// Recent History: the clips the server kept, to play again.
fn clips() -> impl IntoElement {
    view()
        .flex_col()
        .gap_2()
        .child(
            view()
                .flex_row()
                .items_center()
                .justify_between()
                .child(section_label(move || {
                    format!(
                        "Recent History ({})",
                        speech::history_for(speech::speech().with(|state| state.engine)).len()
                    )
                }))
                .child(ghost_icon_button(
                    IconName::Refresh,
                    "Refresh the history",
                    || crate::store::media::root_spawn(speech::load_clips()),
                )),
        )
        .child(each(
            || {
                speech::history_for(speech::speech().with(|state| state.engine))
                    .into_iter()
                    .map(|clip| clip.id)
                    .collect::<Vec<_>>()
            },
            Clone::clone,
            |id, _| clip_row(id),
        ))
}

fn clip_row(id: ReadSignal<String>) -> impl IntoElement {
    let clip = move || {
        speech::speech().with(|state| state.clips.iter().find(|clip| clip.id == id.get()).cloned())
    };
    let pressed = move || {
        if let Some(clip) = clip() {
            speech::toggle(&clip);
        }
    };
    let title = move || clip().map_or_default(|clip| clip.title);
    view()
        .flex_row()
        .items_center()
        .gap_2()
        .p_2()
        .rounded(move || theme().radius)
        .border_1()
        .border_color(move || theme().border)
        .bg(move || theme().card)
        .child(
            button()
                .on_press(pressed)
                .accessibility_label(move || SharedString::from(title()))
                .flex_row()
                .items_center()
                .gap_2()
                .flex_1()
                .min_w_0()
                .active(|s| s.opacity(0.7))
                .child(dynamic(move || {
                    clip().map(|clip| play_button(clip.id.clone(), clip.url()).into_element())
                }))
                .child(
                    text(title)
                        .text_sm()
                        .number_of_lines(1)
                        .flex_1()
                        .text_color(move || theme().foreground),
                ),
        )
        .child(
            text(move || {
                clip().map_or_default(|clip| {
                    // The web's row: the file's size, then how long ago.
                    if clip.size_bytes > 0 {
                        format!(
                            "{} · {}",
                            crate::api::dto::format_bytes(clip.size_bytes),
                            time_ago(clip.created_at)
                        )
                    } else {
                        time_ago(clip.created_at)
                    }
                })
            })
            .text_xs()
            .text_color(move || theme().muted_foreground),
        )
        .child(
            text(move || {
                clip().map_or_else(
                    || "—".to_owned(),
                    |clip| {
                        clip.duration_ms
                            .map_or_else(|| "—".to_owned(), crate::ui::parts::clock)
                    },
                )
            })
            .text_xs()
            .font_family(MONO)
            .text_color(move || theme().muted_foreground),
        )
        .child(ghost_row_button(
            IconName::Download,
            "Save the clip as a file",
            move || {
                if let Some(clip) = clip() {
                    speech::save_clip(&clip);
                }
            },
        ))
        .child(when(
            move || clip().is_some_and(|clip| clip.is_kept_by_server()),
            move || {
                ghost_row_button(IconName::Trash, "Delete the clip", move || {
                    if let Some(clip) = clip() {
                        speech::delete_clip(&clip);
                    }
                })
            },
        ))
}

// --- Voice cloning ---------------------------------------------------------------

/// Voice Cloning: the reference clip, what it says, the name, and the voices
/// kept.
fn cloning_view() -> impl IntoElement {
    view()
        .flex_row()
        .items_start()
        .gap_4()
        .w_full()
        .child(
            view()
                .w(px(360.0))
                .flex_col()
                .gap_3()
                .p_4()
                .rounded(move || theme().radius)
                .bg(move || theme().card)
                .border_1()
                .border_color(move || theme().border)
                .child(section_label(|| "Clone a new voice".to_owned()))
                .child(reference_audio())
                .child(bound_field(
                    speech::speech,
                    "Display name (e.g. Tyr Podcast Voice)",
                    |state| state.save_name.clone(),
                    |state, value| state.save_name = value,
                ))
                .child(bound_field(
                    speech::speech,
                    "What the clip says (high fidelity)",
                    |state| state.prompt_text.clone(),
                    |state, value| state.prompt_text = value,
                ))
                .child(save_voice_row())
                .child(when(
                    move || speech::speech().with(|state| state.error.is_some()),
                    || {
                        text(move || {
                            speech::speech().with(|state| state.error.clone().unwrap_or_default())
                        })
                        .text_xs()
                        .text_color(move || theme().destructive)
                    },
                )),
        )
        .child(
            view()
                .flex_1()
                .flex_col()
                .gap_3()
                .p_4()
                .rounded(move || theme().radius)
                .bg(move || theme().card)
                .border_1()
                .border_color(move || theme().border)
                .child(section_label(|| "MY CLONED VOICES".to_owned()))
                .child(cloned_list()),
        )
}

/// The cloned voices as rows: hear, use, drop.
fn cloned_list() -> impl IntoElement {
    view().flex_col().gap_2().child(each(
        || {
            speech::voices().with(|voices| {
                voices
                    .voices
                    .iter()
                    .map(|voice: &SavedVoice| voice.name.clone())
                    .collect::<Vec<_>>()
            })
        },
        Clone::clone,
        |name, _| {
            let voice = move || {
                speech::voices().with(|voices| {
                    voices
                        .voices
                        .iter()
                        .find(|voice| voice.name == name.get())
                        .cloned()
                })
            };
            view()
                .flex_row()
                .items_center()
                .gap_2()
                .p_2()
                .rounded(move || theme().radius)
                .border_1()
                .border_color(move || theme().border)
                .child(
                    text(move || name.get())
                        .text_sm()
                        .font_weight(FontWeight::MEDIUM)
                        .flex_1()
                        .text_color(move || theme().foreground),
                )
                .child(when(voice().is_some_and(|voice| voice.has_ref_audio), {
                    move || {
                        ghost_row_button(IconName::Play, "Preview the voice", move || {
                            speech::preview_voice(&name.get_untracked());
                        })
                    }
                }))
                .child(ghost_row_button(
                    IconName::Trash,
                    "Delete the voice",
                    move || {
                        speech::delete_voice(&name.get_untracked());
                    },
                ))
        },
    ))
}
/// The advanced knobs: engine-appropriate optional tuning.
fn advanced() -> impl IntoElement {
    let engine = computed(move || speech::speech().with(|state| state.engine));
    dynamic(move || {
        if engine.get() == TtsEngine::CosyVoice3 {
            view()
                .flex_col()
                .gap_3()
                .child(knob_of(
                    "Expressiveness",
                    |state| state.cv3_top_k.clone(),
                    |state, value| state.cv3_top_k = value,
                    5.0,
                    60.0,
                    1.0,
                    25.0,
                    0,
                ))
                .child(seed_field())
                .into_element()
        } else {
            view()
                .flex_col()
                .gap_3()
                .child(advanced_cfm())
                .child(advanced_sampling())
                .child(advanced_chunks())
                .child(toggle_field(
                    "Auto chunk",
                    || speech::speech().with(|state| state.auto_chunk),
                    |on| speech::update(move |state| state.auto_chunk = on),
                ))
                .child(toggle_field(
                    "Trim silence of the reference clip",
                    || speech::speech().with(|state| state.trim_vad),
                    |on| speech::update(move |state| state.trim_vad = on),
                ))
                .child(toggle_field(
                    "CFG-Zero*",
                    || speech::speech().with(|state| state.cfg_zero_star),
                    |on| speech::update(move |state| state.cfg_zero_star = on),
                ))
                .child(when(
                    move || speech::speech().with(|state| state.engine == TtsEngine::IndexTts),
                    advanced_indextts,
                ))
                .into_element()
        }
    })
}

/// Two fields side by side, each bound to the page's state.
/// A field's getter and setter over the Speech page's state.
type BoundFn = (
    &'static str,
    fn(&SpeechState) -> String,
    fn(&mut SpeechState, String),
);

fn pair(first: BoundFn, second: BoundFn) -> impl IntoElement {
    view()
        .flex_row()
        .gap_3()
        .items_start()
        .child(
            view()
                .flex_1()
                .child(bound_field(speech::speech, first.0, first.1, first.2)),
        )
        .child(
            view()
                .flex_1()
                .child(bound_field(speech::speech, second.0, second.1, second.2)),
        )
}

fn advanced_cfm() -> impl IntoElement {
    view()
        .flex_row()
        .gap_3()
        .items_start()
        .child(view().flex_1().child(knob_of(
            "CFM Steps",
            |state| state.steps.clone(),
            |state, value| state.steps = value,
            1.0,
            32.0,
            1.0,
            15.0,
            0,
        )))
        .child(view().flex_1().child(knob_of(
            "CFG Scale",
            |state| state.cfg.clone(),
            |state, value| state.cfg = value,
            0.5,
            5.0,
            0.1,
            2.0,
            1,
        )))
}

fn advanced_sampling() -> impl IntoElement {
    view()
        .flex_row()
        .gap_3()
        .items_start()
        .child(view().flex_1().child(knob_of(
            "Temperature",
            |state| state.temperature.clone(),
            |state, value| state.temperature = value,
            0.1,
            2.0,
            0.05,
            1.0,
            2,
        )))
        .child(view().flex_1().child(knob_of(
            "Stream Patches",
            |state| state.stream_patches.clone(),
            |state, value| state.stream_patches = value,
            1.0,
            8.0,
            1.0,
            2.0,
            0,
        )))
}

fn advanced_chunks() -> impl IntoElement {
    view()
        .flex_col()
        .gap_3()
        .child(
            view()
                .flex_row()
                .gap_3()
                .items_start()
                .child(view().flex_1().child(bound_field(
                    speech::speech,
                    "Max patches",
                    |state| state.max_tokens.clone(),
                    |state, value| state.max_tokens = value,
                )))
                .child(view().flex_1().child(seed_field())),
        )
        .child(knob_of(
            "Chunk Units",
            |state| state.chunk_units.clone(),
            |state, value| state.chunk_units = value,
            40.0,
            1000.0,
            10.0,
            180.0,
            0,
        ))
}

/// A knob of the page's state as a slider over the web's range: what is
/// typed there is read (else `fallback`), and the slider writes it back with
/// `digits` decimals.
#[allow(clippy::too_many_arguments)] // a slider's label, field, range and format
fn knob_of(
    label: &'static str,
    field: fn(&SpeechState) -> String,
    set: fn(&mut SpeechState, String),
    min: f64,
    max: f64,
    step: f64,
    fallback: f64,
    digits: usize,
) -> impl IntoElement {
    let value = move || {
        speech::speech()
            .with(|state| field(state).trim().to_owned())
            .parse::<f64>()
            .unwrap_or(fallback)
            .clamp(min, max)
    };
    view()
        .flex_col()
        .gap_2()
        .child(knob_label(label, move || {
            let shown = value();
            format!("{shown:.digits$}")
        }))
        .child(knob_slider(label, value, min, max, step, move |next| {
            speech::update(move |state| set(state, format!("{next:.digits$}")));
        }))
}

/// The seed as the web has it: a field that is blank for a random one, and
/// a die beside it.
fn seed_field() -> impl IntoElement {
    view()
        .flex_col()
        .gap_1()
        .items_start()
        .child(web::field_label("Seed"))
        .child(
            view()
                .flex_row()
                .items_center()
                .gap_1()
                .child(view().flex_1().child(web::small_field(
                    speech::speech,
                    "Random",
                    false,
                    |state| state.seed.clone(),
                    |state, value| state.seed = value,
                )))
                .child(ghost_icon_button(IconName::Dice, "Roll a seed", || {
                    let seed = speech::roll_seed();
                    speech::update(move |state| state.seed = seed);
                })),
        )
}

fn advanced_indextts() -> impl IntoElement {
    view()
        .flex_col()
        .gap_3()
        .child(bound_field(
            speech::speech,
            "Emotion (happy:0.6,calm:0.2)",
            |state| state.emo.clone(),
            |state, value| state.emo = value,
        ))
        .child(pair(
            (
                "Emotion alpha",
                |state| state.emo_alpha.clone(),
                |state, value| state.emo_alpha = value,
            ),
            (
                "Top-k",
                |state| state.top_k.clone(),
                |state, value| state.top_k = value,
            ),
        ))
        .child(bound_field(
            speech::speech,
            "Paragraph pause (ms)",
            |state| state.paragraph_pause_ms.clone(),
            |state, value| state.paragraph_pause_ms = value,
        ))
        .child(toggle_field(
            "48 kHz (high fidelity)",
            || speech::speech().with(|state| state.hifi),
            |on| speech::update(move |state| state.hifi = on),
        ))
        .child(toggle_field(
            "Carry the voice over sentences",
            || speech::speech().with(|state| state.continuity),
            |on| speech::update(move |state| state.continuity = on),
        ))
        .child(toggle_field(
            "Sample greedily",
            || speech::speech().with(|state| state.greedy),
            |on| speech::update(move |state| state.greedy = on),
        ))
        .child(emotion_sliders())
        .child(clip_picker(
            "Emotion clip",
            |state| state.emo_audio.clone(),
            speech::pick_emo_audio,
            speech::drop_emo_audio,
        ))
}

/// The 8 emotions `IndexTTS` reads, as the web Studio names them.
const EMOTION_LABELS: [&str; 8] = [
    "Happy / 高兴",
    "Angry / 愤怒",
    "Sad / 悲伤",
    "Afraid / 恐惧",
    "Disgusted / 反感",
    "Melancholic / 低落",
    "Surprised / 惊讶",
    "Calm / 平静",
];

/// The 8-class emotion vector, slider by slider, with a reset.
fn emotion_sliders() -> impl IntoElement {
    view()
        .flex_col()
        .gap_2()
        .child(
            view()
                .flex_row()
                .items_center()
                .justify_between()
                .child(
                    text("Emotions")
                        .text_xs()
                        .text_color(move || theme().muted_foreground),
                )
                .child(secondary_button("Reset emotions", speech::reset_emotions)),
        )
        .children((0..8).map(emotion_slider))
}

fn emotion_slider(index: usize) -> impl IntoElement {
    view()
        .flex_col()
        .gap_1()
        .child(knob_label(EMOTION_LABELS[index], move || {
            format!(
                "{:.2}",
                speech::speech().with(|state| state.emo_vector[index])
            )
        }))
        .child(knob_slider(
            EMOTION_LABELS[index],
            move || f64::from(speech::speech().with(|state| state.emo_vector[index])),
            0.0,
            1.0,
            0.05,
            move |next| {
                #[allow(clippy::cast_possible_truncation)] // 0..=1, snapped to 0.05
                speech::set_emotion(index, next as f32);
            },
        ))
}

fn reference_audio() -> impl IntoElement {
    clip_picker(
        "Reference clip",
        |state| state.ref_audio.clone(),
        speech::pick_reference_audio,
        speech::drop_reference_audio,
    )
}

/// A clip of the page's state: a button that picks one, its name, and a way
/// to drop it.
fn clip_picker(
    label: &'static str,
    get: impl Fn(&speech::SpeechState) -> Option<speech::ReferenceAudio> + Copy + 'static,
    pick: fn(),
    drop: impl Fn() + Copy + 'static,
) -> impl IntoElement {
    view()
        .flex_row()
        .items_center()
        .gap_2()
        .child(secondary_button(label, pick))
        .child(
            text(move || {
                speech::speech().with(|state| {
                    get(state).map_or_else(|| "none".to_owned(), |audio| audio.label())
                })
            })
            .text_xs()
            .number_of_lines(1)
            .flex_1()
            .text_color(move || theme().muted_foreground),
        )
        .child(when(
            move || speech::speech().with(|state| get(state).is_some()),
            move || ghost_icon_button(IconName::Trash, "Drop the clip", drop),
        ))
}

/// Saves the reference clip as a voice: a name and a button, once a clip is
/// picked.
fn save_voice_row() -> impl IntoElement {
    view()
        .flex_row()
        .items_end()
        .gap_2()
        .child(view().flex_1().child(bound_field(
            speech::speech,
            "Save it as a voice",
            |state| state.save_name.clone(),
            |state, value| state.save_name = value,
        )))
        .child(web::border_button(
            "Save voice",
            None,
            || {
                let _ = speech::save_voice();
            },
            || !speech::speech().with(SpeechState::can_save_voice),
        ))
        .child(view().flex_1().child(bound_field(
            speech::speech,
            "What the clip says (high fidelity)",
            |state| state.prompt_text.clone(),
            |state, value| state.prompt_text = value,
        )))
        .child(ghost_icon_button(
            IconName::Copy,
            "Use the sample prompt",
            speech::fill_sample_prompt,
        ))
}

/// The two sample texts the web Studio offers, as buttons.
fn sample_texts() -> impl IntoElement {
    view()
        .flex_row()
        .items_center()
        .gap_2()
        .child(
            text("Samples")
                .text_xs()
                .text_color(move || theme().muted_foreground),
        )
        .children(speech::SAMPLE_TEXTS.iter().map(|(label, sample_text)| {
            let sample = *sample_text;
            button()
                .on_press(move || speech::fill_text(sample))
                .accessibility_label(format!("Use the sample text: {label}"))
                .text_xs()
                .px_2()
                .py_1()
                .rounded(px(8.0))
                .border_1()
                .border_color(move || theme().border)
                .active(|s| s.bg(move || theme().accent))
                .child(
                    text(*label)
                        .text_xs()
                        .text_color(move || theme().muted_foreground),
                )
        }))
}

/// The chunk preview, and `IndexTTS`'s script annotation with its key.
fn chunk_actions() -> impl IntoElement {
    view()
        .flex_row()
        .items_center()
        .gap_2()
        .child(secondary_button("Preview chunks", speech::preview_chunks))
        .child(when(
            move || speech::speech().with(|state| state.engine == TtsEngine::IndexTts),
            || {
                view()
                    .flex_row()
                    .items_center()
                    .gap_2()
                    .child(secondary_button("Annotate the script", speech::annotate))
                    .child(when(
                        move || speech::speech().with(|state| state.text_before_annotate.is_some()),
                        || secondary_button("Restore Original", speech::restore_before_annotate),
                    ))
                    .child(view().w(px(200.0)).child(bound_field(
                        speech::speech,
                        "DeepSeek key (optional)",
                        |state| state.deepseek_key.clone(),
                        |state, value| state.deepseek_key = value,
                    )))
            },
        ))
        .child(view().flex_1().child(chunk_line()))
}

/// The chunks the text would be made in, when previewed.
fn chunk_line() -> impl IntoElement {
    when(
        move || speech::speech().with(|state| !state.chunks.is_empty()),
        || {
            text(move || {
                speech::speech().with(|state| {
                    let count = state.chunks.len();
                    let first = state.chunks.first().map_or_else(String::new, |chunk| {
                        chunk.chars().take(60).collect::<String>()
                    });
                    format!("{count} chunks · the first: {first}…")
                })
            })
            .text_xs()
            .text_color(move || theme().muted_foreground)
        },
    )
}
