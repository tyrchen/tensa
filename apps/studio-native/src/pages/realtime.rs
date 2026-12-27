//! The Realtime page: a full-duplex voice call with the Fish Realtime1-Mini
//! agent over the server's websocket, the models behind it, a one-shot test
//! of the thinker on a recorded clip, and the events as they happen.

use std::rc::Rc;

use nsh_base::{button, theme};
use nsh_core::prelude::*;

use crate::{
    api::dto::{ModelSnapshot, ModelState},
    store::realtime::{self, CallState, EventKind},
    ui::{
        controls::{primary_button, secondary_button},
        form::{bound_area, bound_field},
        icons::{IconName, Tint, icon},
        palette,
        parts::{MONO, bar},
        web,
    },
};

/// Emerald, as the web Studio's `text-emerald-700` / `text-emerald-300`.
fn emerald() -> AdaptiveColor {
    AdaptiveColor::rgb(0x0005_9669, 0x006e_e7b7)
}

/// Amber, as `text-amber-700` / `text-amber-300`.
fn amber() -> AdaptiveColor {
    AdaptiveColor::rgb(0x00b4_5309, 0x00fc_d34d)
}

/// Sky, as `text-sky-700` / `text-sky-300`.
fn sky() -> AdaptiveColor {
    AdaptiveColor::rgb(0x0003_69a1, 0x007d_d3fc)
}

/// Red, as `text-red-700` / `text-red-300`.
fn red() -> AdaptiveColor {
    AdaptiveColor::rgb(0x00b9_1c1c, 0x00fc_a5a5)
}

/// The Hang Up button's red, as the web's `bg-red-600` / `hover:bg-red-700`.
fn hang_up_red() -> AdaptiveColor {
    AdaptiveColor::rgb(0x00dc_2626, 0x00dc_2626)
}

/// The Hang Up button pressed, as the web's `hover:bg-red-700`.
fn hang_up_red_pressed() -> AdaptiveColor {
    AdaptiveColor::rgb(0x00b9_1c1c, 0x00b9_1c1c)
}

/// The page.
pub fn realtime_page() -> impl IntoElement {
    realtime::load();
    view().flex_1().min_h_0().child(
        scroll().flex_1().child(
            view().flex_1().flex_col().items_center().child(
                view()
                    .w_full()
                    .max_w(px(1024.0))
                    .flex_col()
                    .gap_6()
                    .px_5()
                    .py_6()
                    .child(header())
                    .child(model_cards())
                    .child(call_card())
                    .child(reasoning_card())
                    .child(timeline()),
            ),
        ),
    )
}

/// The title, the models it runs on, and where the call is.
fn header() -> impl IntoElement {
    view()
        .flex_row()
        .items_start()
        .justify_between()
        .gap_4()
        .pb_4()
        .border_b_1()
        .border_b_color(palette::border())
        .child(
            view().flex_col().gap_1().items_start().child(
                view()
                    .flex_row()
                    .items_center()
                    .gap_2()
                    .child(
                        icon()
                            .name(IconName::Radio)
                            .size(18.0)
                            .tint(move || Tint::from(palette::accent())),
                    )
                    .child(
                        view()
                            .flex_col()
                            .gap_0p5()
                            .items_start()
                            .child(
                                text("Realtime Voice (Full-Duplex)")
                                    .text_size(px(20.0))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(palette::text()),
                            )
                            .child(
                                text(
                                    "Fish Realtime1-Mini ATD (320 ms) + Thinker (35B-A3B \
                                     Speech-In) + CosyVoice3 / VoxCPM2 Streaming TTS",
                                )
                                .text_size(px(12.0))
                                .text_color(palette::text_muted()),
                            ),
                    ),
            ),
        )
        .child(
            view()
                .flex_row()
                .items_center()
                .gap_2()
                .px_3()
                .py_1()
                .rounded(px(999.0))
                .border_1()
                .border_color(move || state_color(call_state()).opacity(0.3))
                .bg(move || state_color(call_state()).opacity(0.12))
                .child(
                    icon()
                        .name(IconName::AudioLines)
                        .size(14.0)
                        .tint(move || Tint::from(theme().primary)),
                )
                .child(
                    text(move || call_state().label())
                        .text_xs()
                        .text_color(move || state_color(call_state())),
                ),
        )
}

/// Where the call is, read fresh.
fn call_state() -> CallState {
    realtime::realtime().with(|state| state.call)
}

/// The colour of a call state.
fn state_color(state: CallState) -> AdaptiveColor {
    match state {
        CallState::UserSpeaking => emerald(),
        CallState::AssistantSpeaking => amber(),
        CallState::Idle => sky(),
        CallState::Connecting | CallState::Disconnected => theme().muted_foreground,
    }
}

/// The three models a call needs, as the runtime last described them. They
/// sit side by side and stack on a narrow window (the web's
/// `grid-cols-1 sm:grid-cols-3`).
fn model_cards() -> impl IntoElement {
    view()
        .flex_row()
        .flex_wrap()
        .gap_3()
        .child(model_card("Turn Detection (ATD)", "fish-atd", || {
            realtime::model_of("fish-atd")
        }))
        .child(model_card("Speech Brain (Thinker)", "fish-thinker", || {
            realtime::model_of("fish-thinker")
        }))
        .child(model_card(
            "Streaming Voice (Talker)",
            "cosyvoice3 / voxcpm2",
            realtime::talker_model,
        ))
}

/// One model: its name and whether it is ready.
fn model_card(
    label: &'static str,
    fallback: &'static str,
    lookup: fn() -> Option<crate::api::dto::ModelSnapshot>,
) -> impl IntoElement {
    let model = move || lookup();
    view()
        .flex_col()
        .gap_1()
        .items_start()
        .flex_1()
        .min_w(px(220.0))
        .p_3()
        .rounded(move || theme().radius)
        .border_1()
        .border_color(palette::border())
        .bg(palette::aside())
        .child(
            text(label)
                .text_xs()
                .text_color(move || theme().muted_foreground),
        )
        .child(
            view()
                .flex_row()
                .items_center()
                .justify_between()
                .gap_2()
                .w_full()
                .child(
                    text(move || {
                        model().map_or_else(|| fallback.to_owned(), |model| model.descriptor.id)
                    })
                    .text_sm()
                    .font_weight(FontWeight::SEMIBOLD)
                    .number_of_lines(1)
                    .text_color(move || theme().foreground),
                )
                .child(state_pill(model)),
        )
}

/// The model's state as a pill: green when ready, red when not configured.
fn state_pill(model: impl Fn() -> Option<ModelSnapshot> + 'static) -> impl IntoElement {
    let model = Rc::new(model);
    let text_model = model.clone();
    let bg_model = model.clone();
    let tint_model = model;
    view()
        .px_2()
        .py_0p5()
        .rounded(px(999.0))
        .bg(move || match bg_model().map(|model| model.state) {
            Some(ModelState::Ready) => emerald().opacity(0.15),
            Some(_) => palette::track(),
            None => red().opacity(0.15),
        })
        .child(
            text(move || match text_model() {
                Some(model) => model.state.label().to_owned(),
                None => "not configured".to_owned(),
            })
            .text_size(px(11.0))
            .text_color(move || match tint_model().map(|model| model.state) {
                Some(ModelState::Ready) => emerald(),
                Some(_) => theme().foreground.opacity(0.7),
                None => red(),
            }),
        )
}

/// The call itself: start it or hang up, cut the reply, how loud the
/// microphone is, what the assistant is told, and what it is saying.
fn call_card() -> impl IntoElement {
    view()
        .flex_col()
        .gap_3()
        .p_5()
        .rounded(move || theme().radius)
        .border_1()
        .border_color(palette::border())
        .bg(palette::aside())
        .child(
            view()
                .flex_row()
                .items_center()
                .justify_between()
                .gap_4()
                .child(when(
                    move || {
                        realtime::realtime().with(|state| state.call) == CallState::Disconnected
                    },
                    || {
                        call_button(
                            "Start Full-Duplex Call",
                            IconName::Phone,
                            palette::accent(),
                            palette::accent_deep(),
                            realtime::start_call,
                        )
                    },
                ))
                .child(when(
                    move || {
                        realtime::realtime().with(|state| state.call) != CallState::Disconnected
                    },
                    call_in_progress,
                ))
                .child(
                    view()
                        .flex_row()
                        .items_center()
                        .gap_2()
                        .child(
                            icon()
                                .name(IconName::Mic)
                                .size(16.0)
                                .tint(move || Tint::from(theme().muted_foreground)),
                        )
                        .child(bar(144.0, move || {
                            realtime::realtime().with(|state| state.mic_level)
                        })),
                ),
        )
        .child(voice_picker())
        .child(view().w_full().child(bound_area(
            realtime::realtime,
            "System Instructions",
            56.0,
            |state| state.instructions.clone(),
            |state, value| state.instructions = value,
        )))
        .child(when(
            move || !realtime::realtime().with(|state| state.live_transcript.is_empty()),
            || {
                view()
                    .flex_row()
                    .items_start()
                    .gap_2()
                    .p_3()
                    .rounded(move || theme().radius)
                    .border_1()
                    .border_color(move || amber().opacity(0.25))
                    .bg(move || amber().opacity(0.1))
                    .child(
                        icon()
                            .name(IconName::AudioLines)
                            .size(16.0)
                            .tint(move || Tint::from(amber())),
                    )
                    .child(
                        text(move || {
                            realtime::realtime().with(|state| state.live_transcript.clone())
                        })
                        .text_sm()
                        .text_color(move || theme().foreground),
                    )
            },
        ))
}

/// Saved voice picker sent in `session.update` (required when `CosyVoice3` is the active talker).
fn voice_picker() -> impl IntoElement {
    view()
        .flex_col()
        .gap_1p5()
        .w_full()
        .child(
            text(move || {
                let is_cv3 =
                    realtime::talker_model().is_some_and(|m| m.descriptor.family == "cosyvoice3");
                if is_cv3 {
                    "Saved Voice (required for CosyVoice3)".to_owned()
                } else {
                    "Saved Voice (optional)".to_owned()
                }
            })
            .text_xs()
            .font_weight(FontWeight::MEDIUM)
            .text_color(move || theme().muted_foreground),
        )
        .child(dynamic(move || {
            let voices = crate::store::speech::voices().get();
            let chosen = realtime::realtime().with(|state| state.voice.clone());
            let mut row = view()
                .flex_row()
                .flex_wrap()
                .items_center()
                .gap_1p5()
                .w_full();
            row = row.child(voice_chip("Default".to_owned(), chosen.is_none(), || {
                realtime::set_voice(None);
            }));
            for voice in &voices.voices {
                let name = voice.name.clone();
                let active = chosen.as_deref() == Some(name.as_str());
                let label = name.clone();
                row = row.child(voice_chip(label, active, move || {
                    realtime::set_voice(Some(name.clone()));
                }));
            }
            if voices.voices.is_empty()
                && realtime::talker_model().is_some_and(|m| m.descriptor.family == "cosyvoice3")
            {
                row = row.child(
                    text("No saved voice yet — save one on the Speech page first.")
                        .text_xs()
                        .text_color(amber),
                );
            }
            row.into_element()
        }))
}

/// One selectable voice pill on the Realtime call card.
fn voice_chip(owned: String, active: bool, on_press: impl Fn() + 'static) -> impl IntoElement {
    button()
        .on_press(on_press)
        .px_2p5()
        .py_1()
        .rounded(px(999.0))
        .border_1()
        .border_color(move || {
            if active {
                palette::accent()
            } else {
                palette::border()
            }
        })
        .bg(move || {
            if active {
                palette::accent().opacity(0.15)
            } else {
                palette::track()
            }
        })
        .child(
            text(owned)
                .text_xs()
                .font_weight(if active {
                    FontWeight::SEMIBOLD
                } else {
                    FontWeight::NORMAL
                })
                .text_color(move || {
                    if active {
                        palette::accent()
                    } else {
                        theme().foreground
                    }
                }),
        )
}

/// What a call in progress offers: hang up (red, as the web's) or cut the
/// reply short.
fn call_in_progress() -> impl IntoElement {
    view()
        .flex_row()
        .items_center()
        .gap_2()
        .child(call_button(
            "Hang Up",
            IconName::PhoneOff,
            hang_up_red(),
            hang_up_red_pressed(),
            realtime::stop_call,
        ))
        .child(web::border_button(
            "Interrupt",
            Some(IconName::Square),
            realtime::interrupt,
            || false,
        ))
}

/// The call button: a full fill (the brand's, or red to hang up), 40 tall
/// with its glyph.
fn call_button(
    label: &'static str,
    glyph: IconName,
    fill: AdaptiveColor,
    pressed: AdaptiveColor,
    on_press: impl Fn() + 'static,
) -> impl IntoElement {
    button()
        .on_press(on_press)
        .accessibility_label(label)
        .flex_row()
        .items_center()
        .gap_2()
        .h(px(40.0))
        .px_4()
        .rounded(px(12.0))
        .bg(move || fill)
        .active(move |style| style.bg(pressed))
        .child(
            icon()
                .name(glyph)
                .size(16.0)
                .tint(move || Tint::from(palette::segment())),
        )
        .child(
            text(label)
                .text_sm()
                .font_weight(FontWeight::MEDIUM)
                .text_color(palette::segment()),
        )
}

/// The one-shot test: a WAV goes to the thinker, which answers with its
/// thinking and any tool calls.
fn reasoning_card() -> impl IntoElement {
    view()
        .flex_col()
        .gap_3()
        .p_5()
        .rounded(move || theme().radius)
        .border_1()
        .border_color(palette::border())
        .bg(palette::aside())
        .child(
            view()
                .flex_row()
                .items_center()
                .justify_between()
                .gap_3()
                .child(
                    view()
                        .flex_col()
                        .gap_0p5()
                        .items_start()
                        .child(
                            text("Direct Speech-In Reasoning Test (WAV → Thinker)")
                                .text_sm()
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(move || theme().foreground),
                        )
                        .child(
                            text(
                                "Upload a WAV clip to test direct audio understanding, <think> \
                                 trace, and tool calls without ASR.",
                            )
                            .text_xs()
                            .text_color(move || theme().muted_foreground),
                        ),
                )
                .child(when(
                    move || !realtime::realtime().with(|state| state.chat_busy),
                    || secondary_button("Upload WAV", realtime::pick_wav),
                ))
                .child(when(
                    move || realtime::realtime().with(|state| state.chat_busy),
                    || {
                        secondary_button("Running Thinker...", || {
                            // Busy: the pick waits, as the web's input is disabled.
                        })
                    },
                )),
        )
        .child(bound_field(
            realtime::realtime,
            "Optional trailing instruction (e.g. Answer in one sentence)",
            |state| state.chat_prompt.clone(),
            |state, value| state.chat_prompt = value,
        ))
        .child(when(
            move || realtime::realtime().with(|state| state.wav.is_some()),
            || {
                view()
                    .flex_row()
                    .items_center()
                    .gap_2()
                    .child(
                        text(move || {
                            realtime::realtime().with(|state| {
                                state
                                    .wav
                                    .as_ref()
                                    .map_or_else(String::new, |(name, _)| name.clone())
                            })
                        })
                        .text_sm()
                        .number_of_lines(1)
                        .text_color(move || theme().foreground),
                    )
                    .child(view().flex_1())
                    .child(when(
                        move || !realtime::realtime().with(|state| state.chat_busy),
                        // The pick already ran the thinker once; this runs
                        // it again (as the web's file input does when the
                        // same clip is chosen).
                        || primary_button("Run Thinker", realtime::run_audio_chat),
                    ))
            },
        ))
        .child(when(
            move || realtime::realtime().with(|state| state.chat_error.is_some()),
            || {
                text(move || {
                    realtime::realtime().with(|state| state.chat_error.clone().unwrap_or_default())
                })
                .text_xs()
                .text_color(red)
            },
        ))
        .child(when(
            move || realtime::realtime().with(|state| state.chat_result.is_some()),
            chat_result,
        ))
}

/// The thinker's answer: its thinking, its words, and the tools it called.
fn chat_result() -> impl IntoElement {
    let result =
        move || realtime::realtime().with(|state| state.chat_result.clone().unwrap_or_default());
    view()
        .flex_col()
        .gap_2()
        .items_start()
        .child(when(
            move || !result().reasoning_content.is_empty(),
            move || thinking_box(result),
        ))
        .child(answer_box(result))
        .child(when(
            move || !result().tool_calls.is_empty(),
            move || tool_calls_box(result),
        ))
}

/// The thinking before the answer.
fn thinking_box(
    result: impl Fn() -> crate::api::realtime::AudioChatResult + 'static,
) -> impl IntoElement {
    view()
        .flex_col()
        .gap_1()
        .items_start()
        .p_3()
        .rounded(move || theme().radius)
        .border_1()
        .border_color(palette::border())
        .bg(move || theme().muted.opacity(0.3))
        .child(
            view()
                .flex_row()
                .items_center()
                .gap_1p5()
                .child(
                    icon()
                        .name(IconName::Sparkles)
                        .size(14.0)
                        .tint(move || Tint::from(theme().muted_foreground)),
                )
                .child(
                    text("Thinking")
                        .text_xs()
                        .text_color(move || theme().muted_foreground),
                ),
        )
        .child(
            text(move || result().reasoning_content)
                .text_xs()
                .text_color(move || theme().foreground),
        )
}

/// The answer, and the model and token count behind it.
fn answer_box(
    result: impl Fn() -> crate::api::realtime::AudioChatResult + 'static,
) -> impl IntoElement {
    let result = Rc::new(result);
    let words = result.clone();
    let meta = result;
    view()
        .flex_col()
        .gap_1()
        .items_start()
        .p_3()
        .rounded(move || theme().radius)
        .border_1()
        .border_color(move || emerald().opacity(0.25))
        .bg(move || emerald().opacity(0.1))
        .child(
            text(move || words().content)
                .text_sm()
                .text_color(move || theme().foreground),
        )
        .child(
            text(move || {
                let result = meta();
                format!("{} · {} tokens", result.model, result.generated_tokens)
            })
            .text_size(px(11.0))
            .text_color(move || theme().muted_foreground),
        )
}

/// The tool calls, as JSON.
fn tool_calls_box(
    result: impl Fn() -> crate::api::realtime::AudioChatResult + 'static,
) -> impl IntoElement {
    view()
        .flex_col()
        .gap_1()
        .items_start()
        .p_3()
        .rounded(move || theme().radius)
        .border_1()
        .border_color(move || sky().opacity(0.25))
        .bg(move || sky().opacity(0.1))
        .child(
            view()
                .flex_row()
                .items_center()
                .gap_1p5()
                .child(
                    icon()
                        .name(IconName::Sliders)
                        .size(14.0)
                        .tint(move || Tint::from(theme().foreground)),
                )
                .child(
                    text("Tool Calls")
                        .text_xs()
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(move || theme().foreground),
                ),
        )
        .child(
            text(move || serde_json::to_string_pretty(&result().tool_calls).unwrap_or_default())
                .text_xs()
                .font_family(MONO)
                .text_color(move || theme().foreground),
        )
}

/// The events as they happen, newest first.
fn timeline() -> impl IntoElement {
    view()
        .flex_col()
        .gap_3()
        .p_5()
        .rounded(move || theme().radius)
        .border_1()
        .border_color(palette::border())
        .bg(palette::aside())
        .child(
            text("Duplex Event Timeline")
                .text_sm()
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(move || theme().foreground),
        )
        .child(when(
            move || realtime::realtime().with(|state| state.timeline.is_empty()),
            || {
                text(
                    "Start a call to see live ATD turn events, eager drafts, barge-ins, and heard \
                     transcripts.",
                )
                .text_xs()
                .text_color(move || theme().muted_foreground)
            },
        ))
        .child(each(
            || {
                realtime::realtime().with(|state| {
                    state
                        .timeline
                        .iter()
                        .map(|item| item.id)
                        .collect::<Vec<_>>()
                })
            },
            Clone::clone,
            |id, _| timeline_row(id),
        ))
}

/// One event: its label, its detail, and when.
fn timeline_row(id: ReadSignal<u64>) -> impl IntoElement {
    let item = move || {
        realtime::realtime().with(|state| {
            state
                .timeline
                .iter()
                .find(|item| item.id == id.get())
                .cloned()
        })
    };
    view()
        .flex_row()
        .items_start()
        .justify_between()
        .gap_3()
        .px_3()
        .py_2()
        .rounded(move || theme().radius)
        .border_1()
        .border_color(palette::border_soft())
        .bg(move || theme().background.opacity(0.6))
        .child(
            view()
                .flex_row()
                .items_baseline()
                .gap_2()
                .flex_1()
                .min_w_0()
                .child(
                    text(move || item().map_or_default(|item| item.label))
                        .text_xs()
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(move || {
                            item().map_or_else(|| theme().foreground, |item| kind_color(item.kind))
                        }),
                )
                .child(
                    text(move || item().map_or_default(|item| item.detail))
                        .text_xs()
                        .number_of_lines(3)
                        .text_color(move || theme().muted_foreground),
                ),
        )
        .child(
            text(move || item().map_or_default(|item| item.at.clone()))
                .text_size(px(11.0))
                .font_family(MONO)
                .text_color(move || theme().muted_foreground.opacity(0.7)),
        )
}

/// The colour of an event's kind.
fn kind_color(kind: EventKind) -> AdaptiveColor {
    match kind {
        EventKind::System => theme().muted_foreground,
        EventKind::User => emerald(),
        EventKind::Assistant => amber(),
        EventKind::Tool => sky(),
        EventKind::Error => red(),
    }
}
