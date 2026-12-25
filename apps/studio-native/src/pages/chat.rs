//! The Chat page: the list of conversations, the one shown with its reply
//! streaming in as Markdown, the composer, and the settings. Return sends;
//! Shift+Return adds a line.

use std::{cell::Cell, rc::Rc, time::Duration};

use nsh_base::{
    MarkdownOptions, SelectEntry, SelectItem, alert_dialog, button, dialog, select, text_view,
    text_view::{
        Block, CodeBlock, ConversionId, MarkdownPlugin, MarkdownPlugins, ParseContext, mdast,
    },
    theme,
};
use nsh_core::{
    element::{SubmitBehavior, WebNavigation, input},
    prelude::*,
};

use crate::{
    api::{
        dto::{self, ApiMode, ChatMessage, Role},
        sandbox::{chooses_runtime, extension, is_runnable},
    },
    store::{self, active_conversation, chat},
    ui::{
        controls::{
            avatar, avatar_tint, choice_field, field, ghost_icon_button, ghost_row_button,
            primary_button, secondary_button, toggle_field,
        },
        icons::{IconName, Tint, icon},
        palette,
        preview::{self, Artifact},
        web,
        web::text_mono,
    },
};

/// The sidebar's colors, as the web Studio names them in its own classes.
fn side_bg() -> AdaptiveColor {
    AdaptiveColor::rgb(0x00F0_EEE6, 0x0017_1715)
}

/// The sidebar's muted words (`Default · 1 chats`, dates).
fn side_muted() -> AdaptiveColor {
    AdaptiveColor::rgb(0x006B_685E, 0x00A6_A39A)
}

/// A conversation row's words.
fn side_text() -> AdaptiveColor {
    AdaptiveColor::rgb(0x0057_544C, 0x00B5_B2A8)
}

/// The chosen conversation's row.
fn side_selected() -> AdaptiveColor {
    AdaptiveColor::rgb(0x00E4_E1D6, 0x0032_312D)
}

/// The row under the pointer.
fn side_hover() -> AdaptiveColor {
    AdaptiveColor::rgb(0x00E7_E4DA, 0x002A_2926)
}

/// The button that starts a conversation: white on cream, the brand's plus.
fn side_button() -> AdaptiveColor {
    AdaptiveColor::rgb(0x00FA_F9F5, 0x002A_2926)
}

/// Its border.
fn side_border() -> AdaptiveColor {
    AdaptiveColor::rgb(0x00DF_DCD2, 0x003D_3C38)
}

/// The brand's deep orange for words on its tint.
fn accent_text() -> AdaptiveColor {
    AdaptiveColor::rgb(0x00C6_6647, 0x00E3_886A)
}

/// The page.
pub fn chat_page() -> impl IntoElement {
    let settings_open = signal(false);
    let rename_target = signal(None::<String>);
    let sidebar_open = signal(true);
    view()
        .flex_row()
        .flex_1()
        .min_h_0()
        .child(when(sidebar_open, move || {
            sidebar(rename_target, sidebar_open)
        }))
        .child(
            view()
                .flex_1()
                .flex_col()
                .min_h_0()
                .child(when(
                    move || chat().with(|chat| chat.active.is_none()),
                    move || no_conversation(sidebar_open),
                ))
                .child(when(
                    move || chat().with(|chat| chat.active.is_some()),
                    move || conversation(settings_open, sidebar_open),
                )),
        )
        .child(when(settings_open, move || settings_panel(settings_open)))
        .child(each(
            move || rename_target.with(|target| target.clone().into_iter().collect::<Vec<_>>()),
            Clone::clone,
            move |target, _| rename_dialog(target, rename_target),
        ))
}

// --- The sidebar -------------------------------------------------------------

fn sidebar(rename_target: Signal<Option<String>>, sidebar_open: Signal<bool>) -> impl IntoElement {
    let user = store::active_user();
    let name = signal(
        user.as_ref()
            .map_or_else(|| "Studio".to_owned(), |user| user.name.clone()),
    );
    let color = AdaptiveColor::from(
        avatar_tint(&user.map_or_else(|| "primary".to_owned(), |user| user.avatar_color.clone()))
            .light,
    );
    view()
        .w(px(256.0))
        .flex_col()
        .min_h_0()
        .bg(side_bg())
        .border_r_1()
        .border_r_color(palette::border())
        .child(
            view()
                .flex_row()
                .items_center()
                .justify_between()
                .gap_2()
                .px_3p5()
                .py_3()
                .child(
                    view()
                        .flex_row()
                        .items_center()
                        .gap_2()
                        .flex_1()
                        .min_w_0()
                        .child(avatar(color, name))
                        .child(
                            view()
                                .flex_col()
                                .items_start()
                                .flex_1()
                                .min_w_0()
                                .child(
                                    text("Tensa Chat")
                                        .text_size(px(15.0))
                                        .font_family(crate::ui::parts::SERIF)
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .number_of_lines(1)
                                        .text_color(palette::text()),
                                )
                                .child(
                                    text(move || {
                                        let name = store::active_user()
                                            .map_or_else(|| "Studio".to_owned(), |user| user.name);
                                        let chats = chat().with(|chat| chat.conversations.len());
                                        format!("{name} · {chats} chats")
                                    })
                                    .text_size(px(10.0))
                                    .number_of_lines(1)
                                    .text_color(side_muted()),
                                ),
                        ),
                )
                .child(sidebar_toggle(sidebar_open)),
        )
        .child(view().px_3().pb_2p5().child(new_chat_button()))
        .child(recents_header())
        .child(
            scroll()
                .flex_1()
                .child(view().flex_col().gap_0p5().px_2().py_1().child(each(
                    || {
                        chat().with(|chat| {
                            chat.conversations
                                .iter()
                                .map(|conversation| conversation.id.clone())
                                .collect::<Vec<_>>()
                        })
                    },
                    Clone::clone,
                    move |id, _| conversation_row(id, rename_target),
                ))),
        )
        .child(when(
            move || chat().with(|chat| !chat.persistent && chat.error.is_some()),
            || {
                view().px_3().pb_2().child(
                    text(
                        "The server could not be asked for conversations; they stay on this \
                         device.",
                    )
                    .text_size(px(11.0))
                    .text_color(move || theme().destructive),
                )
            },
        ))
        .child(sidebar_foot())
}

/// The web Studio's header New chat, in the brand's color, when the sidebar
/// (which holds the full-width one) is hidden.
fn new_chat_icon() -> impl IntoElement {
    button()
        .on_press(store::new_conversation)
        .accessibility_label("New chat")
        .rounded(px(8.0))
        .p_2()
        .active(|s| s.bg(palette::accent().opacity(0.1)))
        .child(
            icon()
                .name(IconName::Plus)
                .size(16.0)
                .tint(move || Tint::from(palette::accent())),
        )
}

/// The sidebar's toggle: a panel with its left column marked.
fn sidebar_toggle(sidebar_open: Signal<bool>) -> impl IntoElement {
    button()
        .on_press(move || {
            sidebar_open.update(|open| *open = !*open);
        })
        .accessibility_label("Toggle the sidebar")
        .rounded(px(8.0))
        .p_1p5()
        .active(|s| s.bg(side_hover()))
        .child(
            icon()
                .name(IconName::PanelLeft)
                .size(16.0)
                .tint(move || Tint::from(side_muted())),
        )
}

/// The web Studio's `RECENTS` line: small caps, and how many chats are
/// streaming when any is.
fn recents_header() -> impl IntoElement {
    let active = move || chat().with(|chat| chat.streaming.len());
    view()
        .flex_row()
        .items_center()
        .justify_between()
        .px_3p5()
        .pt_1()
        .pb_1()
        .child(
            text("RECENTS")
                .text_size(px(10.0))
                .font_weight(FontWeight::MEDIUM)
                .text_color(move || AdaptiveColor::rgb(0x008C_887D, 0x007E_7B72)),
        )
        .child(when(
            move || active() > 0,
            move || {
                view()
                    .flex_row()
                    .items_center()
                    .gap_1()
                    .rounded(px(999.0))
                    .bg(palette::accent().opacity(0.15))
                    .px_1p5()
                    .py_0p5()
                    .child(view().size(px(6.0)).rounded(px(3.0)).bg(palette::accent()))
                    .child(
                        text(move || format!("{} active", active()))
                            .text_size(px(10.0))
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(accent_text()),
                    )
            },
        ))
}

/// The sidebar's foot: the engine the chats run on and whether its stream
/// is live, as the web Studio names it.
fn sidebar_foot() -> impl IntoElement {
    let health = move || store::info().with(|info| info.health.clone());
    let online = move || health().is_some();
    let engine = move || health().and_then(|health| health.engine);
    let label = move || {
        if !online() {
            return "Server offline".to_owned();
        }
        engine().map_or_else(|| "tensa".to_owned(), |engine| engine.chip_brand)
    };
    view()
        .flex_col()
        .items_start()
        .gap_1p5()
        .px_3p5()
        .py_3()
        .border_t_1()
        .border_t_color(palette::border())
        .child(
            view()
                .flex_row()
                .items_center()
                .gap_2()
                .child(view().size(px(8.0)).rounded(px(4.0)).bg(move || {
                    if online() {
                        AdaptiveColor::rgb(0x0005_9680, 0x0034_D399)
                    } else {
                        AdaptiveColor::rgb(0x00DC_2626, 0x00F8_7171)
                    }
                }))
                .child(
                    text(label)
                        .text_size(px(11.0))
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(palette::text()),
                ),
        )
        .child(when(
            move || engine().is_some(),
            move || {
                engine().map_or_else(
                    || view().into_element(),
                    |engine| foot_badges(&engine).into_element(),
                )
            },
        ))
}

/// The engine's badges under the sidebar: the backend, its MTP head, the
/// hybrid states, and the store, as the web Studio's status card lists them.
fn foot_badges(engine: &crate::api::dto::EngineHealth) -> impl IntoElement {
    let (nax_verified, mtp_available, mtp_draft_depth) = (
        engine.nax_verified,
        engine.mtp_available,
        engine.mtp_draft_depth,
    );
    let states = move || store::info().with(|info| info.states.len());
    let persistent = move || chat().with(|chat| chat.persistent);
    view()
        .flex_row()
        .flex_wrap()
        .gap_1()
        .child(foot_badge(move || {
            if nax_verified {
                "Metal 4 NAX".to_owned()
            } else {
                "Metal".to_owned()
            }
        }))
        .child(when(mtp_available, move || {
            foot_badge(move || format!("MTP K={mtp_draft_depth}"))
        }))
        .child(foot_badge(move || format!("{} states", states())))
        .child(when(persistent, || {
            foot_badge(|| "SQLite".to_owned()).accent(true)
        }))
}

/// One badge of the sidebar's status card: 10-point words on the tan pill.
fn foot_badge(words: impl Fn() -> String + 'static) -> FootBadge {
    FootBadge {
        words: Box::new(words),
        accent: false,
    }
}

/// A badge under construction; `accent` tints it as the web's SQLite badge.
struct FootBadge {
    words: Box<dyn Fn() -> String>,
    accent: bool,
}

impl FootBadge {
    fn accent(mut self, accent: bool) -> Self {
        self.accent = accent;
        self
    }
}

impl IntoElement for FootBadge {
    fn into_element(self) -> nsh_core::element::AnyElement {
        let Self { words, accent } = self;
        view()
            .px_1p5()
            .py_0p5()
            .rounded(px(6.0))
            .bg(move || {
                if accent {
                    palette::accent().opacity(0.15)
                } else {
                    side_selected()
                }
            })
            .child(
                text(move || SharedString::from(words()))
                    .text_size(px(10.0))
                    .font_weight(if accent {
                        FontWeight::MEDIUM
                    } else {
                        FontWeight::NORMAL
                    })
                    .text_color(move || {
                        if accent {
                            AdaptiveColor::rgb(0x00C6_6647, 0x00E3_886A)
                        } else {
                            side_text()
                        }
                    }),
            )
            .into_element()
    }
}

/// Starts a conversation: the web Studio's full-width New chat.
fn new_chat_button() -> impl IntoElement {
    button()
        .on_press(store::new_conversation)
        .accessibility_label("New chat")
        .w_full()
        .flex_row()
        .items_center()
        .gap_2()
        .h(px(36.0))
        .px_3()
        .rounded(px(12.0))
        .border_1()
        .border_color(side_border())
        .bg(side_button())
        .active(|s| s.bg(side_hover()))
        .child(
            icon()
                .name(IconName::Plus)
                .size(14.0)
                .tint(move || Tint::from(palette::accent())),
        )
        .child(
            text("New chat")
                .text_xs()
                .font_weight(FontWeight::MEDIUM)
                .text_color(palette::text()),
        )
}

fn conversation_row(
    id: ReadSignal<String>,
    rename_target: Signal<Option<String>>,
) -> impl IntoElement {
    let conversation = computed(move || {
        chat().with(|chat| {
            chat.conversations
                .iter()
                .find(|conversation| conversation.id == id.get())
                .cloned()
        })
    });
    let selected = move || chat().with(|chat| chat.active.as_deref() == Some(id.get().as_str()));
    let streaming = move || {
        chat().with(|chat| {
            chat.streaming
                .iter()
                .any(|streaming| *streaming == id.get())
        })
    };
    let title = move || {
        conversation.with(|conversation| {
            conversation
                .as_ref()
                .map_or_default(|conversation| conversation.title.clone())
        })
    };
    let state_pinned = move || {
        conversation.with(|conversation| {
            conversation
                .as_ref()
                .is_some_and(|conversation| conversation.active_state_id.is_some())
        })
    };
    // The web's green dot: a reply finished here while another was shown.
    let unread_done = move || {
        !selected() && chat().with(|chat| chat.unread_done.iter().any(|unread| *unread == id.get()))
    };
    view()
        .flex_row()
        .items_center()
        .gap_1()
        .rounded(px(12.0))
        // A group, so its actions can show when it is hovered (the web's).
        .group()
        .style_when(selected, |s| s.bg(side_selected()))
        .child(
            button()
                .on_press(move || store::select_conversation(&id.get_untracked()))
                .flex_1()
                .min_w_0()
                .flex_row()
                .items_center()
                .gap_2()
                .px_2()
                .py_1p5()
                .rounded(px(8.0))
                .active(|s| s.opacity(0.7))
                .accessibility_label(move || SharedString::from(title()))
                // A reply streaming turns the spark, as the web's spins.
                .child(when(streaming, move || {
                    crate::pages::runtime::spinner(streaming)
                }))
                .child(when(
                    move || !streaming(),
                    move || {
                        icon()
                            .name(IconName::Chat)
                            .size(14.0)
                            .tint(move || Tint::from(side_muted()))
                    },
                ))
                .child(
                    text(title)
                        .text_xs()
                        .font_weight(FontWeight::MEDIUM)
                        .number_of_lines(1)
                        .flex_1()
                        .text_color(move || {
                            if selected() {
                                palette::text()
                            } else {
                                side_text()
                            }
                        }),
                )
                .child(when(unread_done, || {
                    button()
                        .size(px(6.0))
                        .rounded_full()
                        .bg(move || AdaptiveColor::rgb(0x0010_B981, 0x0034_D399))
                        .accessibility_label("Finished generating")
                }))
                .child(when(state_pinned, || {
                    icon()
                        .name(IconName::Fork)
                        .size(12.0)
                        .tint(move || Tint::from(palette::accent()))
                })),
        )
        .child(row_actions(id, streaming, selected, rename_target))
}

/// What sits at the end of a sidebar row: Stop while it streams, Delete
/// always, as the web Studio's rows do.
fn row_actions(
    id: ReadSignal<String>,
    streaming: impl Fn() -> bool + Copy + 'static,
    selected: impl Fn() -> bool + Copy + 'static,
    rename_target: Signal<Option<String>>,
) -> impl IntoElement {
    view()
        .flex_row()
        .items_center()
        .child(when(selected, move || rename_button(id, rename_target)))
        .child(when(streaming, move || {
            let id = id.get_untracked();
            ghost_row_button(
                IconName::Square,
                "Stop generation in this conversation",
                move || store::stop(Some(&id)),
            )
        }))
        .child(
            // Shown when the row is hovered or holds the keyboard focus, as
            // the web's `opacity-0 group-hover:opacity-100`.
            view()
                .child(ghost_row_button(
                    IconName::Trash,
                    "Delete conversation",
                    move || confirm_delete(&id.get_untracked(), rename_target),
                ))
                .opacity(0.0)
                .group_hover(|style| style.opacity(1.0))
                .group_focus_within(|style| style.opacity(1.0)),
        )
}

/// Asks first; a deleted conversation cannot be brought back.
fn confirm_delete(id: &str, rename_target: Signal<Option<String>>) {
    let id = id.to_owned();
    drop(spawn(async move {
        let answer = alert_dialog()
            .title("Delete this conversation?")
            .description("Its messages are removed from the server as well.")
            .cancel("cancel", "Cancel")
            .destructive("delete", "Delete")
            .show()
            .await;
        if matches!(answer, Ok(answer) if answer.action.as_deref() == Some("delete")) {
            rename_target.set(None);
            store::delete_conversation(&id);
        }
    }));
}

fn rename_dialog(
    target: ReadSignal<String>,
    rename_target: Signal<Option<String>>,
) -> impl IntoElement {
    let title = target.with(|target| {
        chat().with(|chat| {
            chat.conversations
                .iter()
                .find(|conversation| conversation.id == *target)
                .map_or_else(String::new, |conversation| conversation.title.clone())
        })
    });
    let draft = signal(title);
    dialog()
        .presentation(ModalPresentation::FormSheet)
        .on_cancel(move || rename_target.set(None))
        .w(px(420.0))
        .p_6()
        .gap_4()
        .rounded(move || theme().radius)
        .bg(move || theme().background)
        .child(
            text("Rename conversation")
                .text_lg()
                .font_weight(FontWeight::SEMIBOLD)
                .text_color(move || theme().foreground),
        )
        .child(field("Title", draft))
        .child(
            view()
                .flex_row()
                .gap_2()
                .justify_end()
                .child(secondary_button("Cancel", move || rename_target.set(None)))
                .child(primary_button("Save", move || {
                    let id = target.get_untracked();
                    store::rename_conversation(&id, &draft.get_untracked());
                    rename_target.set(None);
                })),
        )
}

// --- The conversation --------------------------------------------------------

fn conversation(settings_open: Signal<bool>, sidebar_open: Signal<bool>) -> impl IntoElement {
    let scroller = element_ref();
    let active = computed(move || chat().with(|chat| active_conversation(chat).cloned()));
    // The conversation shown, by id only: the effects below follow it, not
    // every token written into it.
    let active_id = computed(move || {
        active.with(|conversation| {
            conversation
                .as_ref()
                .map(|conversation| conversation.id.clone())
        })
    });
    // Whether the reader is at the end: the web Studio follows a reply only
    // from within 180 px of the bottom, and leaves the view put above that.
    let near_bottom = signal(true);
    // The first run is the page's own opening: its end at once, no glide.
    let opening = Rc::new(Cell::new(true));
    effect(move || {
        // Another conversation shown: its end, as the web's effect on the id.
        let _ = active_id.get();
        near_bottom.set(true);
        if opening.get() {
            opening.set(false);
            scroller.scroll_to_end(false);
        } else {
            // Another conversation: its end, in a glide, as the web's smooth scroll.
            scroller.scroll_to_end(true);
        }
    });
    effect(move || {
        // What a new token or a new message changes; the reader's place decides.
        let _ = active.with(|conversation| {
            conversation.as_ref().map(|conversation| {
                (
                    conversation.messages.len(),
                    conversation.updated_at,
                    conversation
                        .messages
                        .last()
                        .map_or(0, |message| message.content.len() + message.reasoning.len()),
                )
            })
        });
        let _ = chat().with(|chat| chat.streaming.len());
        if near_bottom.get_untracked() {
            scroller.scroll_to_end(false);
        }
    });
    view()
        .flex_1()
        .flex_col()
        .min_h_0()
        .child(header_row(active, settings_open, sidebar_open))
        .child(
            scroll()
                .element_ref(&scroller)
                .flex_1()
                .on_scroll(move |event: &ScrollEvent| {
                    #[allow(clippy::cast_precision_loss)] // points to a distance in points
                    let distance =
                        event.content_size.height.0 - event.size.height.0 - event.offset.y.0;
                    near_bottom.set(distance < 180.0);
                })
                .child(
                    view()
                        .flex_col()
                        .gap_3()
                        .p_4()
                        .child(when(
                            move || {
                                active.with(|conversation| {
                                    conversation
                                        .as_ref()
                                        .is_none_or(|conversation| conversation.messages.is_empty())
                                })
                            },
                            empty_conversation,
                        ))
                        .child(each(
                            move || {
                                active.with(|conversation| {
                                    conversation.as_ref().map_or_default(|conversation| {
                                        conversation
                                            .messages
                                            .iter()
                                            .map(|message| message.id.clone())
                                            .collect::<Vec<String>>()
                                    })
                                })
                            },
                            Clone::clone,
                            move |id, _| message_row(active, id),
                        )),
                ),
        )
        .child(composer(active))
}

fn no_conversation(sidebar_open: Signal<bool>) -> impl IntoElement {
    view()
        .flex_1()
        .flex_col()
        .min_h_0()
        .child(
            view()
                .flex_row()
                .items_center()
                .h(px(48.0))
                .px_4()
                .child(when(
                    move || !sidebar_open.get(),
                    move || show_sidebar_button(sidebar_open),
                )),
        )
        .child(
            view()
                .flex_1()
                .flex_col()
                .items_center()
                .justify_center()
                .gap_3()
                .child(
                    text("No conversation open")
                        .text_lg()
                        .text_color(move || theme().muted_foreground),
                )
                .child(primary_button("New chat", store::new_conversation)),
        )
}

/// What to start with: a label and the prompt it sends (the web Studio's
/// starters).
const STARTER_PROMPTS: [(&str, &str); 4] = [
    (
        "Write safe Rust",
        "Write a lock-free SPSC ring buffer in safe Rust with clear doc comments and a unit test.",
    ),
    (
        "Step-by-step reasoning",
        "A snail climbs 3m up a 10m well each day and slides down 2m each night. On which day \
         does it reach the top? Explain clearly.",
    ),
    (
        "Architecture analysis",
        "Compare DeltaNet linear attention vs sparse QSA attention for 128K context inference on \
         Apple Silicon unified memory.",
    ),
    (
        "Protocol comparison",
        "Compare Anthropic Messages API, OpenAI Chat Completions, and OpenAI Responses API in a \
         concise Markdown table.",
    ),
];

fn empty_conversation() -> impl IntoElement {
    let status = move || store::runtime().with(|state| state.status.clone());
    view()
        .w_full()
        .items_center()
        .justify_center()
        .px_6()
        .py_8()
        .child(
            view()
                .w_full()
                .max_w(px(672.0))
                .flex_col()
                .items_center()
                .gap_0()
                .child(
                    view()
                        .mb_4()
                        .items_center()
                        .justify_center()
                        .child(crate::ui::logo::logo(48.0)),
                )
                .child(
                    text(move || {
                        let name = store::active_user()
                            .map_or_else(|| "Studio".to_owned(), |user| user.name);
                        format!("{}, {name}", greeting())
                    })
                    .text_size(px(30.0))
                    .font_family(crate::ui::parts::SERIF)
                    .text_color(palette::text()),
                )
                .child(
                    text(move || {
                        let status = status();
                        let active_model = chat().with(|chat| {
                            chat.active
                                .as_deref()
                                .and_then(|id| chat.conversations.iter().find(|c| c.id == id))
                                .map(|c| c.model.clone())
                        });
                        let model_label = active_model
                            .or_else(|| {
                                store::models().with(|m| m.first().map(|entry| entry.id.clone()))
                            })
                            .unwrap_or_else(|| "Tensa LLM".to_owned());
                        let device = status.as_ref().map_or_else(
                            || "Tensa GPU".to_owned(),
                            |status| status.device_name.clone(),
                        );
                        let backend = status
                            .as_ref()
                            .map_or_else(String::new, |status| format!(" ({})", status.backend));
                        format!("{model_label} running locally on {device}{backend}")
                    })
                    .text_sm()
                    .mt_2()
                    .text_color(side_muted()),
                )
                .child(
                    view()
                        .w_full()
                        .mt_8()
                        .flex_row()
                        .flex_wrap()
                        .gap_2p5()
                        .children(STARTER_PROMPTS.into_iter().map(|(label, prompt)| {
                            button()
                                .on_press(move || {
                                    let _ = store::send(prompt);
                                })
                                .accessibility_label(label)
                                .w(px(330.0))
                                .flex_col()
                                .items_start()
                                .gap_1()
                                .px_3p5()
                                .py_3p5()
                                .rounded(px(16.0))
                                .border_1()
                                .border_color(palette::border())
                                .bg(palette::card().opacity(0.75))
                                .active(|s| s.bg(palette::track()))
                                .child(
                                    text(label)
                                        .text_xs()
                                        .font_weight(FontWeight::SEMIBOLD)
                                        .text_color(palette::text()),
                                )
                                .child(
                                    text(prompt)
                                        .text_xs()
                                        .number_of_lines(2)
                                        .text_color(side_muted()),
                                )
                        })),
                ),
        )
}

/// `Good morning`, `Good afternoon` or `Good evening`, as the web Studio
/// greets by the local hour (read from the system once).
fn greeting() -> &'static str {
    match local_hour() {
        0..12 => "Good morning",
        12..18 => "Good afternoon",
        _ => "Good evening",
    }
}

/// The local hour (0..24), read once from `date +%H`; the UTC hour when the
/// system cannot say.
fn local_hour() -> u32 {
    static HOUR: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *HOUR.get_or_init(|| {
        #[allow(clippy::disallowed_types)]
        // the system's `date` once, to read the local hour; there is no time-zone API
        let mut command = std::process::Command::new("date");
        command
            .arg("+%H")
            .output()
            .ok()
            .and_then(|output| String::from_utf8(output.stdout).ok())
            .and_then(|text| text.trim().parse::<u32>().ok())
            .unwrap_or_else(|| {
                #[allow(clippy::cast_possible_truncation)] // 0..24
                {
                    ((crate::api::dto::unix_millis() / 1000 / 3600) % 24) as u32
                }
            })
    })
}

fn header_row(
    active: Memo<Option<dto::Conversation>>,
    settings_open: Signal<bool>,
    sidebar_open: Signal<bool>,
) -> impl IntoElement {
    let hidden = move || !sidebar_open.get();
    view()
        .flex_row()
        .items_center()
        .gap_2()
        .h(px(48.0))
        .px_4()
        .border_b_1()
        .border_b_color(move || theme().border)
        // The web Studio's header without the sidebar: the way back, and a
        // new chat.
        .child(when(hidden, move || show_sidebar_button(sidebar_open)))
        .child(when(hidden, new_chat_icon))
        .child(
            view()
                .flex_1()
                .flex_row()
                .items_center()
                .gap_1()
                .child(title(active))
                .child(state_chip(active)),
        )
        .child(ghost_icon_button(
            IconName::Sliders,
            "Settings",
            move || settings_open.set(true),
        ))
}

/// The web Studio's "Show sidebar": the panel comes back.
fn show_sidebar_button(sidebar_open: Signal<bool>) -> impl IntoElement {
    button()
        .on_press(move || sidebar_open.set(true))
        .accessibility_label("Show sidebar")
        .rounded(px(8.0))
        .p_2()
        .active(|s| s.bg(side_hover()))
        .child(
            icon()
                .name(IconName::PanelLeft)
                .size(16.0)
                .tint(move || Tint::from(side_muted())),
        )
}

/// The web Studio's "State pinned ×": the conversation's GPU state is being
/// continued from; pressed, the next turn sends the full history instead.
fn state_chip(active: Memo<Option<dto::Conversation>>) -> impl IntoElement {
    let pinned = move || {
        active.with(|conversation| {
            conversation
                .as_ref()
                .is_some_and(|conversation| conversation.active_state_id.is_some())
        })
    };
    // Disabled while the conversation shown generates, and only then.
    let generating = move || {
        active.with(|conversation| {
            conversation.as_ref().is_some_and(|conversation| {
                chat().with(|chat| chat.streaming.iter().any(|id| id == &conversation.id))
            })
        })
    };
    when(pinned, move || {
        button()
            .on_press(move || {
                let id = active.with(|conversation| {
                    conversation
                        .as_ref()
                        .map(|conversation| conversation.id.clone())
                });
                if let Some(id) = id {
                    store::unpin_state(&id);
                }
            })
            .disabled(generating)
            .accessibility_label("State pinned")
            .flex_row()
            .items_center()
            .gap_1()
            .rounded(px(999.0))
            .border_1()
            .border_color(palette::accent().opacity(0.35))
            .bg(palette::accent().opacity(0.1))
            .px_2p5()
            .py_0p5()
            .active(|s| s.bg(palette::accent().opacity(0.2)))
            .disabled_style(|s| s.opacity(0.4))
            .child(
                icon()
                    .name(IconName::Fork)
                    .size(12.0)
                    .tint(move || Tint::from(palette::accent_deep())),
            )
            .child(
                text("State pinned ×")
                    .text_size(px(11.0))
                    .font_weight(FontWeight::MEDIUM)
                    .text_color(palette::accent_deep()),
            )
    })
}

fn title(active: Memo<Option<dto::Conversation>>) -> impl IntoElement {
    text(move || {
        active.with(|conversation| {
            conversation
                .as_ref()
                .map_or_default(|conversation| conversation.title.clone())
        })
    })
    .text_sm()
    .font_family(crate::ui::parts::SERIF)
    .font_weight(FontWeight::SEMIBOLD)
    .number_of_lines(1)
    .text_color(move || AdaptiveColor::rgb(0x0057_544C, 0x00B5_B2A8))
}

/// Renames the conversation `id`, from its row in the sidebar (the web
/// Studio has no rename; the header stays as the web's, without a pencil).
fn rename_button(
    id: ReadSignal<String>,
    rename_target: Signal<Option<String>>,
) -> impl IntoElement {
    ghost_icon_button(IconName::Pencil, "Rename conversation", move || {
        rename_target.set(Some(id.get_untracked()));
    })
}

/// The conversation's model alias, among the server's.
fn model_choice(active: Memo<Option<dto::Conversation>>) -> impl IntoElement {
    let generating = move || active_generating(active);
    let items: Vec<SelectItem> = store::models()
        .with(|models| {
            models
                .iter()
                .map(|model| {
                    (
                        SharedString::from(model.id.clone()),
                        SharedString::from(model.id.clone()),
                    )
                })
                .collect::<Vec<_>>()
        })
        .into_iter()
        .map(|(value, title)| SelectItem::new(value, title))
        .collect();
    let current = move || {
        active.with(|conversation| {
            conversation
                .as_ref()
                .map(|conversation| SharedString::from(conversation.model.clone()))
        })
    };
    let shown = move || {
        active.with(|conversation| {
            conversation
                .as_ref()
                .map_or_else(String::new, |conversation| conversation.model.clone())
        })
    };
    select()
        .items(items)
        .value(current)
        // As the web Studio's: inert while a reply streams here.
        .disabled(generating)
        .on_change(move |picked: &Option<SharedString>| {
            if let Some(picked) = picked {
                let id = active.with(|conversation| {
                    conversation
                        .as_ref()
                        .map_or_default(|conversation| conversation.id.clone())
                });
                store::set_conversation_mode(&id, Some(picked.to_string()), None);
            }
        })
        .accessibility_label("Select model alias")
        .offset(px(4.0))
        .popup_style(|s| {
            s.p_1()
                .rounded(px(8.0))
                .border_1()
                .border_color(palette::border())
                .bg(palette::card())
        })
        .render_item(|entry: &SelectEntry| {
            view().px_2().py_1().child(
                text(entry.title.clone())
                    .text_xs()
                    .text_color(palette::text()),
            )
        })
        .trigger(
            view()
                .flex_row()
                .items_center()
                .gap_0p5()
                .px_2()
                .py_1()
                .rounded(px(8.0))
                .active(|s| s.bg(side_hover()))
                .child(
                    text(shown)
                        .text_xs()
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(side_text()),
                )
                .child(
                    icon()
                        .name(IconName::ChevronDown)
                        .size(12.0)
                        .tint(move || Tint::from(side_muted())),
                ),
        )
}

/// The conversation's protocol, among the server's three, as a row of
/// segmented buttons (the web Studio's composer).
fn mode_choice(active: Memo<Option<dto::Conversation>>) -> impl IntoElement {
    let generating = move || active_generating(active);
    view()
        .flex_row()
        .items_center()
        .p_0p5()
        .rounded(px(8.0))
        .bg(move || AdaptiveColor::rgb(0x00F0_EEE6, 0x0025_2422))
        .children(ApiMode::ALL.into_iter().map(|mode| {
            let on = move || {
                active.with(|conversation| {
                    conversation
                        .as_ref()
                        .is_some_and(|conversation| conversation.api_mode == mode)
                })
            };
            button()
                .on_press(move || {
                    let id = active.with(|conversation| {
                        conversation
                            .as_ref()
                            .map_or_default(|conversation| conversation.id.clone())
                    });
                    store::set_conversation_mode(&id, None, Some(mode));
                })
                .disabled(generating)
                .accessibility_label(mode.short())
                .px_2()
                .py_0p5()
                .rounded(px(6.0))
                .style_when(on, |style| {
                    style.bg(AdaptiveColor::rgb(0x00FF_FFFF, 0x003A_3935))
                })
                .child(
                    text(mode.short())
                        .text_size(px(11.0))
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(move || {
                            if on() {
                                palette::text()
                            } else {
                                AdaptiveColor::rgb(0x006B_685E, 0x009A_968C)
                            }
                        }),
                )
        }))
}

/// Whether a reply streams into the conversation shown.
fn active_generating(active: Memo<Option<dto::Conversation>>) -> bool {
    active.with(|conversation| {
        conversation.as_ref().is_some_and(|conversation| {
            chat().with(|chat| chat.streaming.iter().any(|id| id == &conversation.id))
        })
    })
}

/// Forks the conversation from this reply's saved state, when it has one.
fn fork_button(message: Memo<Option<ChatMessage>>) -> impl IntoElement {
    let has_state = move || {
        message.with(|message| {
            message
                .as_ref()
                .and_then(|message| message.stats.as_ref())
                .is_some_and(|stats| stats.state_id.is_some())
        })
    };
    when(has_state, move || {
        button()
            .on_press(move || {
                let conversation_id = chat().with(|chat| chat.active.clone());
                let message_id =
                    message.with(|message| message.as_ref().map(|message| message.id.clone()));
                if let (Some(conversation_id), Some(message_id)) = (conversation_id, message_id) {
                    store::fork_conversation(&conversation_id, &message_id);
                }
            })
            .accessibility_label("Fork from this reply's saved state")
            .flex_row()
            .items_center()
            .gap_1()
            .rounded(px(6.0))
            .px_1p5()
            .py_1()
            .active(|s| s.bg(palette::accent().opacity(0.15)))
            .child(
                icon()
                    .name(IconName::Fork)
                    .size(14.0)
                    .tint(move || Tint::from(AdaptiveColor::rgb(0x007A_766B, 0x009A_968C))),
            )
            .child(
                text("Fork")
                    .text_size(px(11.0))
                    .text_color(move || AdaptiveColor::rgb(0x007A_766B, 0x009A_968C)),
            )
    })
}

fn message_row(
    conversation: Memo<Option<dto::Conversation>>,
    id: ReadSignal<String>,
) -> impl IntoElement {
    let message = computed(move || {
        conversation.with(|conversation| {
            conversation.as_ref().and_then(|conversation| {
                conversation
                    .messages
                    .iter()
                    .find(|message| message.id == id.get())
                    .cloned()
            })
        })
    });
    let streaming = move || {
        conversation.with(|conversation| {
            conversation.as_ref().is_some_and(|conversation| {
                chat().with(|chat| {
                    chat.streaming
                        .iter()
                        .any(|streaming| streaming == &conversation.id)
                }) && conversation
                    .messages
                    .last()
                    .is_some_and(|last| last.id == id.get())
            })
        })
    };
    let is_user = move || {
        message.with(|message| {
            message
                .as_ref()
                .is_some_and(|message| message.role == Role::User)
        })
    };
    view()
        .w_full()
        .flex_col()
        .style_when(is_user, Styled::items_end)
        .child(when(is_user, move || user_column(message)))
        .child(when(
            move || !is_user(),
            move || assistant_row(message, streaming),
        ))
}

/// A user's message: the bubble, at the right, and why it failed if it did.
fn user_column(message: Memo<Option<ChatMessage>>) -> impl IntoElement {
    view()
        .flex_col()
        .gap_1()
        .items_end()
        .child(when(
            move || {
                message.with(|message| {
                    message
                        .as_ref()
                        .is_some_and(|message| !message.content.is_empty())
                })
            },
            move || user_bubble(message),
        ))
        .child(when(
            move || {
                message.with(|message| {
                    message
                        .as_ref()
                        .is_some_and(|message| message.error.is_some())
                })
            },
            move || error_note(message),
        ))
        // A turn that ended with the user's message (its empty reply was
        // stopped away): the way to ask again.
        .child(when(
            {
                let is_last = is_last_reply(&message);
                move || {
                    is_last()
                        && chat().with(|chat| chat.streaming.is_empty())
                        && message.with(|message| {
                            message
                                .as_ref()
                                .is_some_and(|message| message.error.is_none())
                        })
                }
            },
            move || retry_row(message),
        ))
}

/// The Retry under a user message that has no reply.
fn retry_row(message: Memo<Option<ChatMessage>>) -> impl IntoElement {
    view().mt_1().child(when(
        move || {
            message.with(|message| {
                message
                    .as_ref()
                    .is_some_and(|message| message.role == Role::User)
            })
        },
        move || {
            ghost_row_button(IconName::Refresh, "Retry the reply", move || {
                let conversation_id = chat().with(|chat| chat.active.clone());
                if let Some(conversation_id) = conversation_id {
                    let _ = store::retry_last(&conversation_id);
                }
            })
        },
    ))
}

/// The assistant's message: its warm spark at the left, then what it thought,
/// said, previewed, and cost.
#[allow(clippy::too_many_lines)] // a column of the reply's parts, one `when` each
fn assistant_row(
    message: Memo<Option<ChatMessage>>,
    streaming: impl Fn() -> bool + Copy + 'static,
) -> impl IntoElement {
    view()
        .w_full()
        .flex_row()
        .items_start()
        .gap_3p5()
        .child(
            view()
                .mt_1()
                .size(px(24.0))
                .flex_shrink_0()
                .items_center()
                .justify_center()
                // The spark turns while the reply streams, as the web's spins.
                .child(when(streaming, move || {
                    crate::pages::runtime::spinner(streaming)
                }))
                .child(when(
                    move || !streaming(),
                    move || {
                        icon()
                            .name(IconName::WarmSpark)
                            .size(20.0)
                            .tint(move || Tint::from(palette::accent()))
                    },
                )),
        )
        .child(
            view()
                .flex_col()
                .gap_1()
                .items_start()
                .flex_1()
                .min_w_0()
                .child(when(
                    move || {
                        message.with(|message| {
                            message
                                .as_ref()
                                .is_some_and(|message| !message.reasoning.is_empty())
                        })
                    },
                    move || reasoning(message, streaming),
                ))
                .child(when(
                    move || {
                        message.with(|message| {
                            message
                                .as_ref()
                                .is_some_and(|message| !message.content.is_empty())
                        })
                    },
                    move || reply(message, streaming),
                ))
                .child(when(
                    move || {
                        message.with(|message| {
                            message.as_ref().is_some_and(|message| {
                                message.role == Role::Assistant
                                    && streaming()
                                    && message.is_empty_reply()
                            })
                        })
                    },
                    move || streaming_caret(streaming),
                ))
                .child(when(
                    move || {
                        message.with(|message| {
                            message
                                .as_ref()
                                .and_then(|message| message.tool_calls.as_ref())
                                .is_some_and(|calls| !calls.is_empty())
                        })
                    },
                    move || tool_call_cards(message),
                ))
                .child(when(
                    move || {
                        message.with(|message| {
                            message
                                .as_ref()
                                .is_some_and(|message| message.error.is_some())
                        })
                    },
                    move || error_note(message),
                ))
                .child(when(
                    move || {
                        message.with(|message| {
                            message.as_ref().is_some_and(|message| {
                                message.role == Role::Assistant && !streaming()
                            })
                        })
                    },
                    move || actions(message, streaming),
                ))
                .child(continue_slot(message, streaming)),
        )
}

/// The web Studio's caret before the first token: the brand's block, where
/// the reply will be.
fn streaming_caret(streaming: impl Fn() -> bool + Copy + 'static) -> impl IntoElement {
    // A blink, as a caret's, while the reply streams; the turns end with it.
    let lit = signal(true);
    let blinking = lit;
    drop(spawn(async move {
        while streaming() {
            blinking.set(!blinking.get_untracked());
            timer(std::time::Duration::from_millis(530)).await;
        }
    }));
    view()
        .w(px(8.0))
        .h(px(16.0))
        .rounded(px(2.0))
        .bg(palette::accent())
        .opacity(move || if lit.get() { 1.0_f32 } else { 0.25_f32 })
        .label("Waiting for the reply")
}

/// The tool calls the reply made, as the web Studio's cards: the tool's
/// name over its arguments, one per call.
#[allow(clippy::too_many_lines)] // a column of the reply's parts, one `when` each
fn tool_call_cards(message: Memo<Option<ChatMessage>>) -> impl IntoElement {
    let calls = move || {
        message.with(|message| {
            message
                .as_ref()
                .and_then(|message| message.tool_calls.clone())
                .unwrap_or_default()
        })
    };
    view().mt_3().flex_col().gap_2().child(each(
        move || {
            calls()
                .into_iter()
                .map(|call| (call.id.clone(), call))
                .collect::<Vec<(String, dto::ToolCall)>>()
        },
        |(id, _)| id.clone(),
        |call, _| tool_call_card(call.with(|(_, call)| call.clone())),
    ))
}

fn tool_call_card(call: dto::ToolCall) -> impl IntoElement {
    let arguments = SharedString::from(call.arguments);
    view()
        .p_3()
        .rounded(px(12.0))
        .border_1()
        .border_color(palette::border())
        .bg(move || AdaptiveColor::rgb(0x00F3_F1E8, 0x002E_2D2A))
        .flex_col()
        .gap_1()
        .items_start()
        .child(
            view()
                .flex_row()
                .items_center()
                .gap_1p5()
                .child(
                    icon()
                        .name(IconName::Terminal)
                        .size(14.0)
                        .tint(move || Tint::from(accent_text())),
                )
                .child(
                    text(SharedString::from(call.name))
                        .text_xs()
                        .font_family(crate::ui::parts::MONO)
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(accent_text()),
                ),
        )
        .child(
            text(move || arguments.clone())
                .text_size(px(11.0))
                .font_family(crate::ui::parts::MONO)
                .text_color(move || theme().foreground.opacity(0.85)),
        )
}

/// Where a finished reply's "ran out of tokens" notice sits, if it does.
fn continue_slot(
    message: Memo<Option<ChatMessage>>,
    streaming: impl Fn() -> bool + 'static,
) -> impl IntoElement {
    let streaming = Rc::new(streaming);
    let streaming_for_show = streaming.clone();
    when(
        move || {
            message.with(|message| {
                message
                    .as_ref()
                    .is_some_and(|message| message.role == Role::Assistant && !streaming_for_show())
            })
        },
        move || {
            let streaming = streaming.clone();
            continue_note(message, move || streaming())
        },
    )
}

/// Whether `message` is the last of the shown conversation.
fn is_last_reply(message: &Memo<Option<ChatMessage>>) -> impl Fn() -> bool + 'static {
    let message = *message;
    move || {
        let id = message.with(|message| message.as_ref().map(|message| message.id.clone()));
        chat().with(|chat| {
            active_conversation(chat)
                .and_then(|conversation| conversation.messages.last())
                .is_some_and(|last| Some(&last.id) == id.as_ref())
        })
    }
}

/// The web Studio's notice under a reply that ran out of tokens: what it hit,
/// and the way to ask for the rest.
fn continue_note(
    message: Memo<Option<ChatMessage>>,
    streaming: impl Fn() -> bool + 'static,
) -> impl IntoElement {
    let streaming = Rc::new(streaming);
    let streaming_for_show = streaming.clone();
    let is_last = is_last_reply(&message);
    let truncated = move || {
        message.with(|message| {
            message.as_ref().is_some_and(|message| {
                message
                    .stats
                    .as_ref()
                    .and_then(|stats| stats.finish_reason.as_deref())
                    .is_some_and(|reason| crate::api::stream::is_truncated(Some(reason)))
            })
        })
    };
    let amber = AdaptiveColor::rgb(0x00B4_5309, 0x00FC_D34D);
    view().child(when(
        move || is_last() && !streaming_for_show() && truncated(),
        move || {
            view()
                .mt_2p5()
                .flex_row()
                .items_center()
                .justify_between()
                .gap_2()
                .rounded(px(12.0))
                .border_1()
                .border_color(amber.opacity(0.3))
                .bg(amber.opacity(0.1))
                .px_3p5()
                .py_2()
                .child(
                    text(move || {
                        let max = crate::store::settings().with(|settings| settings.max_tokens);
                        format!(
                            "Reached Max Tokens ({max}). You can continue generating or raise Max \
                             Tokens in Parameters."
                        )
                    })
                    .text_xs()
                    .flex_1()
                    .text_color(amber),
                )
                .child(
                    button()
                        .on_press(move || {
                            let conversation_id = chat().with(|chat| chat.active.clone());
                            if let Some(conversation_id) = conversation_id {
                                let _ = store::continue_last(&conversation_id);
                            }
                        })
                        .disabled({
                            let streaming = streaming.clone();
                            move || streaming()
                        })
                        .accessibility_label("Continue generating")
                        .rounded(px(8.0))
                        .bg(palette::accent())
                        .active(|s| s.bg(palette::accent_deep()))
                        .disabled_style(|s| s.opacity(0.4))
                        .px_2p5()
                        .py_1()
                        .child(
                            text("Continue generating")
                                .text_xs()
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(palette::segment()),
                        ),
                )
        },
    ))
}

/// Numbers a reply's code blocks as its Markdown is read, so each has an
/// id of its own — its occurrence in the reply, from 0 — however many
/// blocks say the same thing: the web Studio keeps one `CodeArtifact` per
/// block, and so does the reply.
struct CodeBlockIds;

thread_local! {
    /// The conversion being read, and how many code blocks it numbered.
    static NUMBERED: Cell<(Option<ConversionId>, usize)> = const { Cell::new((None, 0)) };
    /// Whether the plugin is having the parser read a block for it.
    static READING: Cell<bool> = const { Cell::new(false) };
}

impl MarkdownPlugin for CodeBlockIds {
    fn name(&self) -> &'static str {
        "code-block-ids"
    }

    fn block(&self, node: &mdast::Node, cx: &mut ParseContext<'_>) -> Option<Block> {
        if READING.get() || !matches!(node, mdast::Node::Code(_)) {
            return None;
        }
        // The parser's own block, as it reads it, with the number added.
        READING.set(true);
        let read = cx.blocks(std::slice::from_ref(node));
        READING.set(false);
        let mut block = read.into_iter().next()?;
        if let Block::CodeBlock(code) = &mut block {
            code.id = Some(number_code_block(cx.conversion_id()).to_string());
        }
        Some(block)
    }
}

/// The next code block's number in `conversion`.
fn number_code_block(conversion: ConversionId) -> usize {
    NUMBERED.with(|numbered| {
        let mut count = numbered.get();
        if count.0 != Some(conversion) {
            count = (Some(conversion), 0);
        }
        count.1 += 1;
        numbered.set(count);
        count.1 - 1
    })
}

/// The id a reply's code block is known by, its runs and its console: the
/// reply's id and the block's number in it.
#[must_use]
fn code_block_id(message_id: &str, code: &CodeBlock) -> String {
    format!("{message_id}:{}", code.id.as_deref().unwrap_or("0"))
}

/// The block as Markdown again, for the code frame that shows it: a fence
/// longer than any run of backticks in the code, under its language.
#[must_use]
fn fenced(code: &CodeBlock) -> String {
    let language = code.language.as_deref().unwrap_or_default();
    let fence = "`".repeat(longest_backtick_run(&code.code).saturating_add(1).max(3));
    format!("{fence}{language}\n{}\n{fence}", code.code)
}

/// The longest run of backticks in `code`.
fn longest_backtick_run(code: &str) -> usize {
    code.split(|c| c != '`').map(str::len).max().unwrap_or(0)
}

/// What one code block of a reply keeps while it shows.
#[derive(Clone)]
struct BlockState {
    /// The block's id (see [`code_block_id`]).
    block_id: String,
    /// The view the user picked, over the default.
    user_view: Signal<Option<PreviewMode>>,
    /// Whether the expanded dialog is up.
    expanded: Signal<bool>,
    /// The preview's reload nonce.
    reload: Signal<u32>,
    /// Where its JavaScript runs (the web's Execution runtime).
    target: Signal<store::CodeRuntime>,
}

/// One code block of a reply, as the web Studio's `CodeArtifact`: a header
/// (the language, Preview / Split / Code for a page, the Execution runtime,
/// Run or Stop, Reload, Expand, Download, Copy), the code or the page it
/// previews, and what its last run wrote under it.
fn code_block_card(
    code: CodeBlock,
    message: Memo<Option<ChatMessage>>,
    streaming: impl Fn() -> bool + Copy + 'static,
) -> impl IntoElement {
    let message_id = message.with(|message| {
        message
            .as_ref()
            .map_or_else(String::new, |message| message.id.clone())
    });
    let language = code.language.clone().unwrap_or_default();
    let artifact = Artifact::of(&language, &code.code);
    let state = BlockState {
        block_id: code_block_id(&message_id, &code),
        user_view: signal(None),
        expanded: signal(false),
        reload: signal(0),
        target: signal(store::code_runtime().with(|choice| choice.0)),
    };
    // The web's default view: a complete page or component opens in
    // Preview, a stylesheet and anything still streaming in Code.
    let auto_artifact = artifact.clone();
    let auto = computed(move || {
        auto_artifact.as_ref().is_some_and(|artifact| {
            artifact.opens_by_itself() && !artifact.code().trim().is_empty()
        }) && !streaming()
    });
    let user_view = state.user_view;
    let view_mode = move || {
        user_view.get().unwrap_or(if auto.get() {
            PreviewMode::Preview
        } else {
            PreviewMode::Code
        })
    };
    let shown = artifact.clone();
    let dialog_state = state.clone();
    view()
        .mt_2()
        .w_full()
        .max_w(px(760.0))
        .flex_col()
        .items_start()
        .gap_1p5()
        .child(block_head(&state, code.clone(), view_mode, streaming))
        .child(dynamic({
            let state = state.clone();
            move || match view_mode() {
                PreviewMode::Code => code_frame(&code).into_element(),
                PreviewMode::Preview | PreviewMode::Split => {
                    let Some(shown) = artifact.as_ref() else {
                        return view().into_element();
                    };
                    let drawn = artifact_stage(shown, &state, view_mode, 360.0);
                    if view_mode() == PreviewMode::Split {
                        view()
                            .flex_col()
                            .gap_1p5()
                            .w_full()
                            .items_start()
                            .child(drawn)
                            .child(code_frame(&code))
                            .into_element()
                    } else {
                        drawn.into_element()
                    }
                }
            }
        }))
        .child(run_panel(state.block_id.clone()))
        .child(dynamic(move || {
            if !dialog_state.expanded.get() {
                return view().into_element();
            }
            let Some(artifact) = shown.as_ref() else {
                return view().into_element();
            };
            expanded_artifact(artifact, &dialog_state).into_element()
        }))
}

/// The block's header, as the web's: the language, the view switch for a
/// page, the Execution runtime (a language that runs in both places),
/// Run or Stop (a language that runs, once the reply is done), Reload and
/// Expand for a page, Download and Copy.
fn block_head(
    state: &BlockState,
    code: CodeBlock,
    view_mode: impl Fn() -> PreviewMode + Copy + 'static,
    streaming: impl Fn() -> bool + Copy + 'static,
) -> impl IntoElement {
    let language = code.language.clone().unwrap_or_default();
    let runnable = is_runnable(&language);
    let chooses = chooses_runtime(&language);
    let previewable = Artifact::of(&language, &code.code).is_some();
    let shown = language.trim().to_ascii_lowercase();
    let download = Rc::new(code.code.clone());
    let copy = code.code.clone();
    let code = Rc::new(code);
    view()
        .w_full()
        .flex_row()
        .flex_wrap()
        .items_center()
        .justify_between()
        .gap_2()
        .px_3()
        .py_1p5()
        .rounded_t(px(12.0))
        .border_1()
        .border_color(palette::border())
        .bg(palette::card())
        .child(
            view()
                .flex_row()
                .items_center()
                .gap_2()
                .child(text_mono(shown, 11.0, palette::text))
                .child(when(previewable, {
                    let state = state.clone();
                    move || {
                        web::segmented(
                            vec![
                                web::Segment::new("Preview", PreviewMode::Preview),
                                web::Segment::new("Split", PreviewMode::Split),
                                web::Segment::new("Code", PreviewMode::Code),
                            ],
                            view_mode,
                            move |chosen| state.user_view.set(Some(chosen)),
                        )
                    }
                })),
        )
        .child(
            view()
                .flex_row()
                .flex_wrap()
                .items_center()
                .gap_1()
                .child(when(move || runnable && chooses && !streaming(), {
                    let state = state.clone();
                    let block_id = state.block_id.clone();
                    move || runtime_choice(state.target, block_id.clone())
                }))
                .child(when(move || runnable && !streaming(), {
                    let block_id = Rc::new(state.block_id.clone());
                    let code = Rc::clone(&code);
                    move || run_button((*block_id).clone(), (*code).clone())
                }))
                .child(when(
                    move || previewable && view_mode() != PreviewMode::Code,
                    {
                        let reload = state.reload;
                        move || {
                            ghost_icon_button(IconName::Refresh, "Reload preview", move || {
                                reload.update(|nonce| *nonce += 1);
                            })
                        }
                    },
                ))
                .child(when(previewable, {
                    let expanded = state.expanded;
                    move || {
                        ghost_icon_button(IconName::Expand, "Expand artifact view", move || {
                            expanded.set(true);
                        })
                    }
                }))
                .child(when(previewable || runnable, {
                    let extension = extension(&language);
                    move || {
                        let download = Rc::clone(&download);
                        ghost_icon_button(IconName::Download, "Download", move || {
                            store::save_artifact_code(extension, &download);
                        })
                    }
                }))
                .child(copy_code_button(copy)),
        )
}

/// The web's Copy: the block on the clipboard, "Copied" for a moment.
fn copy_code_button(code: String) -> impl IntoElement {
    let copied = signal(false);
    view()
        .flex_row()
        .items_center()
        .gap_1()
        .child(ghost_icon_button(IconName::Copy, "Copy code", move || {
            let text = code.clone();
            copied.set(true);
            drop(set_timeout(Duration::from_millis(1600), move || {
                copied.set(false);
            }));
            store::spawn_app(async move {
                let _ = set_clipboard_text(text).await;
            });
        }))
        .child(when(copied, || {
            text("Copied")
                .text_xs()
                .text_color(move || theme().muted_foreground)
        }))
}

/// The block's code in the text view's own frame (highlighted, scrolling,
/// selectable).
fn code_frame(code: &CodeBlock) -> impl IntoElement {
    text_view()
        .markdown(fenced(code))
        .selectable(true)
        .code_block_language_label(false)
        .w_full()
}

/// Run, or Stop while the block runs, as the web's button.
fn run_button(block_id: String, code: CodeBlock) -> impl IntoElement {
    let stop = block_id.clone();
    let running = {
        let block_id = block_id.clone();
        move || is_running(&block_id)
    };
    when(running, move || {
        let stop = stop.clone();
        secondary_button("Stop", move || store::stop_code_run(&stop))
    })
    .otherwise(move || {
        let (block_id, code) = (block_id.clone(), code.clone());
        primary_button("Run", move || store::run_code(&block_id, &code))
    })
}

/// Whether the block `block_id` runs now.
fn is_running(block_id: &str) -> bool {
    store::code_run(block_id).is_some_and(|run| run.state == store::CodeRunState::Running)
}

/// The web's Execution runtime: Browser (the page's Worker) or Node
/// Sandbox (the server), for a language that runs in both; its choice
/// stands still while the block runs, as the web's does.
fn runtime_choice(target: Signal<store::CodeRuntime>, block_id: String) -> impl IntoElement {
    let running = { move || is_running(&block_id) };
    let still = move || Some(SharedString::from(target.with(|choice| choice.label())));
    let current = still;
    when(running, move || {
        text_mono(
            move || still().unwrap_or_default(),
            11.0,
            palette::text_muted,
        )
    })
    .otherwise(move || {
        web::small_choice(
            current,
            store::CodeRuntime::ALL
                .iter()
                .map(|runtime| {
                    (
                        SharedString::from(runtime.label()),
                        SharedString::from(runtime.label()),
                    )
                })
                .collect(),
            "Execution runtime",
            "Execution runtime",
            move |picked: &SharedString| {
                if let Some(runtime) = store::CodeRuntime::ALL
                    .into_iter()
                    .find(|runtime| runtime.label() == picked.as_str())
                {
                    target.set(runtime);
                    store::set_code_runtime(runtime);
                }
            },
        )
    })
}

/// How a reply's artifact is shown: as the web Studio's Preview, Split or
/// Code (a complete page or component opens in Preview).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PreviewMode {
    /// The page or the drawing.
    Preview,
    /// The page or the drawing, and its markup under it.
    Split,
    /// The markup alone, which the reply already shows.
    Code,
}

/// How tall the expanded dialog's panes are.
const EXPANDED_HEIGHT: f32 = 520.0;

/// Whether a finished HTML artifact looks cut off before its closing tags,
/// as the web Studio's `htmlLooksTruncated` asks.
fn html_looks_truncated(artifact: &Artifact) -> bool {
    let Artifact::Html(code) = artifact else {
        return false;
    };
    let lower = code.to_ascii_lowercase();
    (lower.contains("<html") && !lower.contains("</html>"))
        || (lower.contains("<style") && !lower.contains("</style>"))
        || (lower.contains("<script") && !lower.contains("</script>"))
}

/// The warning the web Studio shows over a cut-off HTML block, with its
/// View Code button.
fn html_truncated_banner(user_view: Signal<Option<PreviewMode>>) -> impl IntoElement {
    let amber = AdaptiveColor::rgb(0x00F5_9E0B, 0x00F5_9E0B);
    let ink = AdaptiveColor::rgb(0x0078_350F, 0x00FD_E68A);
    view()
        .w_full()
        .flex_row()
        .items_center()
        .justify_between()
        .gap_2()
        .px_3()
        .py_1p5()
        .rounded(move || theme().radius)
        .border_1()
        .border_color(move || amber.opacity(0.3))
        .bg(move || amber.opacity(0.15))
        .child(
            view().flex_1().child(
                text(
                    "HTML appears incomplete (truncated before closing tags). Increase Max Tokens \
                     or click Continue below.",
                )
                .text_size(px(11.5))
                .text_color(move || ink),
            ),
        )
        .child(secondary_button("View Code", move || {
            user_view.set(Some(PreviewMode::Code));
        }))
}

/// The artifact drawn: its page in a web view (the web Studio's iframe),
/// the page's console under it, as the web's — an SVG drawing too, through
/// the document the web builds for it. The console empties and the
/// "Loading preview…" badge shows whenever the page, the reload or the view
/// changes.
fn artifact_stage(
    artifact: &Artifact,
    state: &BlockState,
    view_mode: impl Fn() -> PreviewMode + Copy + 'static,
    height: f32,
) -> impl IntoElement {
    let page = artifact
        .document()
        .unwrap_or_else(|error| preview::react_error_document(&error));
    // The console is the block's own, apart from the reply's other pages.
    let preview_id = format!("preview:{}", state.block_id);
    let loading = signal(true);
    {
        let preview_id = preview_id.clone();
        let reload = state.reload;
        effect(move || {
            reload.get();
            view_mode();
            store::clear_console(&preview_id);
            loading.set(true);
        });
    }
    let drawn = view()
        .relative()
        .w_full()
        .rounded_b(px(12.0))
        .overflow_hidden()
        .border_1()
        .border_color(move || theme().border)
        .child(page_web_view(
            page,
            preview_id,
            state.reload,
            height,
            loading,
        ))
        .child(when(loading, loading_badge))
        .child(console_panel(state.block_id.clone()));
    if html_looks_truncated(artifact) {
        view()
            .w_full()
            .flex_col()
            .gap_2()
            .items_start()
            .child(html_truncated_banner(state.user_view))
            .child(drawn)
    } else {
        view().w_full().flex_col().items_start().child(drawn)
    }
}

/// The web's badge over a page still loading.
fn loading_badge() -> impl IntoElement {
    let paper = AdaptiveColor::rgb(0x00FA_F9F5, 0x002A_2926);
    let ink = AdaptiveColor::rgb(0x0057_544C, 0x00D5_D2C9);
    view()
        .absolute()
        .top(px(10.0))
        .right(px(10.0))
        .px_2p5()
        .py_1()
        .rounded_full()
        .border_1()
        .border_color(palette::border())
        .bg(paper)
        .child(
            text("Loading preview...")
                .text_size(px(11.0))
                .text_color(ink),
        )
}

/// The sandbox origin the preview pages load under, the script sandbox's:
/// a page of its own, apart from the app and the server, that may navigate
/// nowhere else (the web's iframe: scripts, forms and modals only).
const PREVIEW_ORIGIN: &str = "https://tensa.sandbox/";

/// The artifact's page in a web view; the reload nonce makes it load the
/// page again, as the web Studio's Reload preview does. The badge goes once
/// the page loaded (its bridge says so, or the view does).
fn page_web_view(
    page: String,
    preview_id: String,
    reload: Signal<u32>,
    height: f32,
    loading: Signal<bool>,
) -> impl IntoElement {
    web_view_html(
        move || {
            let nonce = reload.get();
            if nonce == 0 {
                page.clone()
            } else {
                format!("{page}\n<!-- tensa-reload-{nonce} -->")
            }
        },
        Some(PREVIEW_ORIGIN),
    )
    .incognito(true)
    .allow_navigation(["tensa.sandbox"])
    .w_full()
    .h(px(height))
    .on_message(move |data: &str| {
        if preview::is_load_phase(data) {
            loading.set(false);
        } else {
            store::console_line(&preview_id, data);
        }
    })
    .on_load(move |_: &WebNavigation| loading.set(false))
    .on_unavailable(move |_: &str| loading.set(false))
    .on_error(move |_: &str| loading.set(false))
}

/// The web Studio's Expanded artifact preview: the artifact with its
/// markup, in a large dialog over a backdrop (a press on which closes it)
/// with Preview / Split / Code, Reload preview, Download artifact and
/// Close.
fn expanded_artifact(artifact: &Artifact, state: &BlockState) -> impl IntoElement {
    let layout = signal(PreviewMode::Split);
    let shown = artifact.clone();
    let close = {
        let expanded = state.expanded;
        move || expanded.set(false)
    };
    dialog()
        .on_cancel(close)
        .child(
            overlay()
                .inset_0()
                .bg(AdaptiveColor::rgb(0x8C00_0000, 0x8C00_0000))
                .on_press({
                    let expanded = state.expanded;
                    move || expanded.set(false)
                }),
        )
        .child(
            overlay()
                .inset_0()
                .p_4()
                .flex()
                .items_center()
                .justify_center()
                .child(
                    // Its own press, so one inside the card is not the
                    // backdrop's.
                    view()
                        .on_press(|| {})
                        .w(px(960.0))
                        .flex_col()
                        .rounded(move || theme().radius)
                        .overflow_hidden()
                        .border_1()
                        .border_color(side_border)
                        .bg(side_bg)
                        .child(expanded_head(artifact, state, layout))
                        .child(
                            view()
                                .flex_row()
                                .w_full()
                                .child(when(move || layout.get() != PreviewMode::Preview, {
                                    let code = artifact.code().to_owned();
                                    move || expanded_code_pane(code.clone())
                                }))
                                .child(when(move || layout.get() != PreviewMode::Code, {
                                    let state = state.clone();
                                    move || {
                                        let drawn = artifact_stage(
                                            &shown,
                                            &state,
                                            move || layout.get(),
                                            EXPANDED_HEIGHT - 50.0,
                                        );
                                        view()
                                            .flex_1()
                                            .min_w_0()
                                            .flex_col()
                                            .items_start()
                                            .child(drawn)
                                    }
                                })),
                        ),
                ),
        )
}

/// The expanded dialog's header: the artifact's name, Preview / Split /
/// Code, Reload preview, Download artifact and Close.
fn expanded_head(
    artifact: &Artifact,
    state: &BlockState,
    layout: Signal<PreviewMode>,
) -> impl IntoElement {
    let label = artifact.label();
    let download = artifact.code().to_owned();
    view()
        .flex_row()
        .items_center()
        .justify_between()
        .px_4()
        .py_2p5()
        .border_b_1()
        .border_b_color(side_border)
        .child(
            view()
                .flex_row()
                .items_center()
                .gap_3()
                .child(
                    text(format!("{label} artifact").to_uppercase())
                        .text_size(px(12.0))
                        .font_family(crate::ui::parts::MONO)
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(palette::accent()),
                )
                .child(web::segmented(
                    vec![
                        web::Segment::new("Preview", PreviewMode::Preview),
                        web::Segment::new("Split", PreviewMode::Split),
                        web::Segment::new("Code", PreviewMode::Code),
                    ],
                    move || layout.get(),
                    move |chosen| layout.set(chosen),
                )),
        )
        .child(
            view()
                .flex_row()
                .items_center()
                .gap_1()
                .child(ghost_icon_button(IconName::Refresh, "Reload preview", {
                    let reload = state.reload;
                    move || reload.update(|nonce| *nonce += 1)
                }))
                .child(ghost_icon_button(
                    IconName::Download,
                    "Download artifact",
                    move || store::save_artifact_code(label, &download),
                ))
                .child(ghost_icon_button(
                    IconName::XClose,
                    "Close expanded view",
                    {
                        let expanded = state.expanded;
                        move || expanded.set(false)
                    },
                )),
        )
}

/// The expanded dialog's markup pane: the artifact's code on its dark page.
fn expanded_code_pane(code: String) -> impl IntoElement {
    let ink = AdaptiveColor::rgb(0x00F4_F3EE, 0x00F4_F3EE);
    view()
        .flex_1()
        .min_w_0()
        .h(px(EXPANDED_HEIGHT))
        .flex_col()
        .bg(AdaptiveColor::rgb(0x001C_1B19, 0x001C_1B19))
        .child(
            scroll()
                .flex_1()
                .min_h_0()
                .p_4()
                .child(text_mono(code, 13.0, move || ink)),
        )
}

/// The page's console, as the web Studio's: a dark box under the preview
/// once it wrote something, "Console (N)" with the errors counted, opened
/// by the first error, each line in its level's color. The lines are the
/// block's page's own.
fn console_panel(block_id: String) -> impl IntoElement {
    let open = signal(false);
    let id: Memo<String> = computed(move || format!("preview:{block_id}"));
    // The first error opens it, as the web's.
    effect(move || {
        if store::console_lines(&id.get())
            .iter()
            .any(|line| line.level == "error")
        {
            open.set(true);
        }
    });
    let lines = move || store::console_lines(&id.get());
    view().child(when(
        move || !lines().is_empty(),
        move || {
            let shown = lines();
            let errors = shown.iter().filter(|line| line.level == "error").count();
            view()
                .w_full()
                .flex_col()
                .border_t_1()
                .border_t_color(move || theme().border)
                .bg(AdaptiveColor::rgb(0x001C_1B19, 0x001C_1B19))
                .child(
                    button()
                        .on_press(move || open.update(|open| *open = !*open))
                        .accessibility_label("Toggle the console")
                        .w_full()
                        .flex_row()
                        .items_center()
                        .justify_between()
                        .px_3()
                        .py_1p5()
                        .child(
                            view()
                                .flex_row()
                                .items_center()
                                .gap_1p5()
                                .child(
                                    icon()
                                        .name(IconName::Terminal)
                                        .size(12.0)
                                        .tint(move || Tint::from(console_muted())),
                                )
                                .child(
                                    text(format!("Console ({})", shown.len()))
                                        .text_size(px(11.5))
                                        .font_family(crate::ui::parts::MONO)
                                        .text_color(console_muted()),
                                )
                                .child(when(errors > 0, move || {
                                    view()
                                        .px_1p5()
                                        .rounded_full()
                                        .bg(move || palette::danger().opacity(0.2))
                                        .child(
                                            text(format!(
                                                "{errors} error{}",
                                                if errors > 1 { "s" } else { "" }
                                            ))
                                            .text_size(px(10.0))
                                            .font_family(crate::ui::parts::MONO)
                                            .text_color(move || {
                                                AdaptiveColor::rgb(0x00F8_7171, 0x00F8_7171)
                                            }),
                                        )
                                })),
                        )
                        .child(
                            text(move || if open.get() { "Hide" } else { "Show" })
                                .text_size(px(11.5))
                                .text_color(console_muted()),
                        ),
                )
                .child(when(open, move || console_body(shown.clone())))
        },
    ))
}

/// The console's lines, each in its level's color, in a scrolling box.
fn console_body(shown: Vec<store::ConsoleLine>) -> impl IntoElement {
    scroll()
        .max_h(px(144.0))
        .w_full()
        .border_t_1()
        .border_t_color(move || AdaptiveColor::rgb(0x002E_2D2A, 0x002E_2D2A))
        .px_3()
        .py_2()
        .child(
            view()
                .flex_col()
                .gap_1()
                .children(shown.into_iter().map(|line| {
                    text(line.text)
                        .text_size(px(11.5))
                        .font_family(crate::ui::parts::MONO)
                        .text_color(move || match line.level.as_str() {
                            "error" => AdaptiveColor::rgb(0x00F8_7171, 0x00F8_7171),
                            "warn" => AdaptiveColor::rgb(0x00FC_D34D, 0x00FC_D34D),
                            _ => AdaptiveColor::rgb(0x00D5_D2C9, 0x00D5_D2C9),
                        })
                })),
        )
}

/// The console box's words, as the web's `text-[#A6A39A]`.
fn console_muted() -> AdaptiveColor {
    AdaptiveColor::rgb(0x00A6_A39A, 0x00A6_A39A)
}

/// What the block's last run produced, as the web Studio shows it under
/// the block: the runtime, how it ended, how long it took, and what it
/// wrote; nothing while it has nothing to show.
fn run_panel(block_id: String) -> impl IntoElement {
    view().child(dynamic(move || {
        let Some(run) = store::code_run(&block_id) else {
            return view().into_element();
        };
        view()
            .w_full()
            .flex_col()
            .items_start()
            .gap_1p5()
            .rounded(px(12.0))
            .border_1()
            .border_color(palette::border())
            .bg(palette::card())
            .p_3()
            .child(run_head(&block_id, &run))
            .child(run_output(&run))
            .into_element()
    }))
}

/// The run's first line: whether it runs, in what, and how it ended;
/// Stop while it goes, Clear output once it has something.
fn run_head(block_id: &str, run: &store::CodeRun) -> impl IntoElement {
    let running = run.state == store::CodeRunState::Running;
    let failed = run.error.is_some();
    let finished = !running && !failed;
    let clear = block_id.to_owned();
    let mut head = view().flex_row().flex_wrap().items_center().gap_2().child(
        text(if running {
            "Running…".to_owned()
        } else if run.runtime.is_empty() {
            "Sandbox Output".to_owned()
        } else {
            run.runtime.clone()
        })
        .text_xs()
        .font_family(crate::ui::parts::MONO)
        .font_weight(FontWeight::SEMIBOLD)
        .text_color(palette::text()),
    );
    if !run.language.is_empty() && !running {
        head = head.child(text_mono(
            format!("· {}", run.language),
            11.0,
            palette::text_muted,
        ));
    }
    if run.sandboxed {
        head = head.child(text_mono("· sandboxed", 11.0, palette::text_muted));
    }
    if failed {
        head = head.child(text_mono("· failed", 11.0, palette::danger));
    }
    head.child(view().flex_1())
        .child(when(!running, move || {
            let clear = clear.clone();
            ghost_icon_button(IconName::Trash, "Clear output", move || {
                store::clear_code_run(&clear);
            })
        }))
        .child(when(finished, {
            let (exit, timed_out, millis) = (run.exit_code, run.timed_out, run.duration_ms);
            move || run_exit(exit, timed_out, millis)
        }))
}

/// How the run ended: its exit code in its colour, whether it timed out,
/// and how long it took.
fn run_exit(exit: Option<i32>, timed_out: bool, millis: u64) -> impl IntoElement {
    view()
        .flex_row()
        .items_center()
        .gap_2()
        .child(text_mono(
            move || {
                SharedString::from(match exit {
                    Some(code) => format!("exit {code}"),
                    None => "no exit code".to_owned(),
                })
            },
            11.0,
            move || {
                if exit == Some(0) {
                    palette::ok()
                } else {
                    palette::danger()
                }
            },
        ))
        .child(when(timed_out, || {
            text_mono("timed out", 11.0, palette::danger)
        }))
        .child(text_mono(
            move || SharedString::from(format!("{millis} ms")),
            11.0,
            palette::text_muted,
        ))
}

/// What the run wrote, in the web's dark boxes: the web's line while it
/// goes, why it could not, out first, then errors, "(no output)" when it
/// wrote nothing.
fn run_output(run: &store::CodeRun) -> impl IntoElement {
    let mono = AdaptiveColor::rgb(0x00F4_F3EE, 0x00E7_E5DF);
    view()
        .flex_col()
        .items_start()
        .gap_1p5()
        .w_full()
        .child(when(run.state == store::CodeRunState::Running, move || {
            text("Executing safely in isolated sandbox...")
                .text_size(px(12.0))
                .text_color(console_muted())
        }))
        .child(when(run.error.is_some(), {
            let error = run.error.clone().unwrap_or_default();
            move || text_mono(error.clone(), 12.0, palette::danger).w_full()
        }))
        .child(when(!run.stdout.is_empty(), {
            let stdout = run.stdout.clone();
            move || {
                scroll()
                    .max_h(px(240.0))
                    .w_full()
                    .rounded(px(8.0))
                    .bg(AdaptiveColor::rgb(0x0016_1614, 0x000F_0F0E))
                    .p_2p5()
                    .child(text_mono(stdout.clone(), 12.0, move || mono).w_full())
            }
        }))
        .child(when(!run.stderr.is_empty(), {
            let stderr = run.stderr.clone();
            move || {
                scroll()
                    .max_h(px(160.0))
                    .w_full()
                    .rounded(px(8.0))
                    .bg(AdaptiveColor::rgb(0x0026_1414, 0x001F_0D0D))
                    .p_2p5()
                    .child(text_mono(stderr.clone(), 12.0, palette::danger).w_full())
            }
        }))
        .child(when(
            run.state == store::CodeRunState::Done
                && run.error.is_none()
                && run.stdout.is_empty()
                && run.stderr.is_empty(),
            || {
                text("(no output)")
                    .text_size(px(12.0))
                    .text_color(console_muted())
            },
        ))
        .child(when(run.truncated, || {
            text("Output was cut at the capture cap (64 KiB per stream).")
                .text_size(px(10.0))
                .text_color(palette::text_muted())
        }))
}

fn user_bubble(message: Memo<Option<ChatMessage>>) -> impl IntoElement {
    view()
        .px_4()
        .py_2p5()
        .rounded(px(16.0))
        .bg(move || AdaptiveColor::rgb(0x00ED_EBE2, 0x0035_3430))
        .child(
            text(move || {
                message.with(|message| {
                    message
                        .as_ref()
                        .map_or_default(|message| message.content.clone())
                })
            })
            .text_size(px(15.0))
            .line_height(px(22.0))
            .text_color(move || theme().foreground),
        )
}

/// The reply's Markdown, read as streaming while the reply arrives: only the
/// block being written is made again.
fn reply(
    message: Memo<Option<ChatMessage>>,
    streaming: impl Fn() -> bool + Copy + 'static,
) -> impl IntoElement {
    // Every code block numbered, so each shows its own preview and run.
    provide_context(MarkdownPlugins::new().with(CodeBlockIds));
    let card = move |code: &CodeBlock| code_block_card(code.clone(), message, streaming);
    text_view()
        .markdown(move || {
            message.with(|message| {
                message
                    .as_ref()
                    .map(|message| SharedString::from(message.content.clone()))
            })
        })
        .options(move || MarkdownOptions {
            streaming: streaming(),
            ..MarkdownOptions::default()
        })
        .selectable(true)
        .render_code_block(card)
        .gap_3()
        .text_size(px(15.0))
        .line_height(px(22.0))
        .font_family(crate::ui::parts::SERIF)
        .text_color(move || theme().foreground)
        .max_w(px(760.0))
}

fn reasoning(
    message: Memo<Option<ChatMessage>>,
    streaming: impl Fn() -> bool + 'static,
) -> impl IntoElement {
    // Open while the reasoning streams, as the web Studio's block is, and
    // it stays open once the reply ends until the reader closes it.
    let opened = signal(streaming());
    let streaming = Rc::new(streaming);
    let shown = Rc::new(move || opened.get());
    view()
        .flex_col()
        .items_start()
        .gap_1()
        .w_full()
        .max_w(px(760.0))
        .child(
            button()
                .on_press(move || opened.update(|open| *open = !*open))
                .w_full()
                .flex_row()
                .items_center()
                .gap_2()
                .px_3p5()
                .py_2()
                .rounded(px(12.0))
                .border_1()
                .border_color(palette::border())
                .bg(move || AdaptiveColor::rgb(0x00F3_F1E8, 0x002E_2D2A))
                .accessibility_label("Toggle the thinking process")
                .child(view().size(px(8.0)).rounded(px(4.0)).bg({
                    let streaming = streaming.clone();
                    move || {
                        if streaming() {
                            palette::accent()
                        } else {
                            AdaptiveColor::rgb(0x00B6_B1A4, 0x006E_6B63)
                        }
                    }
                }))
                .child(
                    text(move || {
                        let thinking = if streaming() {
                            "Thinking…"
                        } else {
                            "Thought"
                        };
                        let duration = message.with(|message| {
                            message
                                .as_ref()
                                .and_then(|message| message.stats.as_ref())
                                .and_then(|stats| stats.thinking_duration_ms)
                                .map_or_else(String::new, |ms| format!(" for {:.1}s", ms / 1000.0))
                        });
                        format!("{thinking}{duration}")
                    })
                    .text_xs()
                    .font_weight(FontWeight::MEDIUM)
                    .text_color(move || AdaptiveColor::rgb(0x006B_685E, 0x00A6_A39A)),
                )
                .child(view().flex_1())
                .child(
                    icon()
                        .name({
                            let shown = shown.clone();
                            move || {
                                if shown() {
                                    IconName::ChevronDown
                                } else {
                                    IconName::ChevronRight
                                }
                            }
                        })
                        .size(14.0)
                        .tint(move || Tint::from(AdaptiveColor::rgb(0x006B_685E, 0x00A6_A39A))),
                ),
        )
        .child(when(
            {
                let shown = shown.clone();
                move || shown()
            },
            move || {
                view()
                    .w_full()
                    .px_3()
                    .py_2()
                    .rounded(px(10.0))
                    .bg(move || theme().muted)
                    .child(
                        text(move || {
                            message.with(|message| {
                                message
                                    .as_ref()
                                    .map_or_default(|message| message.reasoning.clone())
                            })
                        })
                        .text_xs()
                        .line_height(px(17.0))
                        .text_color(move || theme().muted_foreground),
                    )
            },
        ))
}

fn error_note(message: Memo<Option<ChatMessage>>) -> impl IntoElement {
    view()
        .px_3()
        .py_2()
        .rounded(px(10.0))
        .bg(move || theme().destructive.opacity(0.1))
        .child(
            text(move || {
                message.with(|message| {
                    message
                        .as_ref()
                        .and_then(|message| message.error.clone())
                        .unwrap_or_default()
                })
            })
            .text_xs()
            .text_color(move || theme().destructive),
        )
}

/// Under a finished reply: copy it, and what it cost.
fn actions(
    message: Memo<Option<ChatMessage>>,
    streaming: impl Fn() -> bool + 'static,
) -> impl IntoElement {
    let copied = signal(false);
    let streaming = Rc::new(streaming);
    let is_last = is_last_reply(&message);
    view()
        .flex_row()
        .items_center()
        .gap_2()
        .child(ghost_row_button(IconName::Copy, "Copy reply", move || {
            let text = message.with(|message| {
                message
                    .as_ref()
                    .map_or_default(|message| message.content.clone())
            });
            copied.set(true);
            drop(set_timeout(Duration::from_millis(1500), move || {
                copied.set(false);
            }));
            drop(spawn(async move {
                set_clipboard_text(text).await;
            }));
        }))
        .child(when(copied, || {
            text("Copied")
                .text_xs()
                .text_color(move || theme().muted_foreground)
        }))
        .child({
            let streaming = streaming.clone();
            when(
                move || is_last() && !streaming(),
                move || {
                    ghost_row_button(IconName::Refresh, "Retry the reply", move || {
                        let conversation_id = chat().with(|chat| chat.active.clone());
                        if let Some(conversation_id) = conversation_id {
                            let _ = store::retry_last(&conversation_id);
                        }
                    })
                },
            )
        })
        .child(fork_button(message))
        .child(when(
            move || !streaming(),
            move || {
                text(move || {
                    message.with(|message| {
                        message
                            .as_ref()
                            .and_then(|message| message.stats.as_ref())
                            .map_or_default(stats_line)
                    })
                })
                .text_xs()
                .font_family(crate::ui::parts::MONO)
                .text_color(move || theme().muted_foreground)
            },
        ))
}

/// `1200ms TTFT · 42.4 tok/s · 12 in (25% cached) / 96 out`, as the web
/// Studio's telemetry line.
#[must_use]
pub fn stats_line(stats: &dto::MessageStats) -> String {
    let cached = if stats.cached_tokens > 0 {
        let prompt = stats.prompt_tokens.max(1);
        #[allow(clippy::cast_precision_loss)] // a percentage of token counts
        let percent = (stats.cached_tokens as f64 / prompt as f64 * 100.0).round();
        let percent = percent.clamp(0.0, f64::from(u32::MAX));
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // clamped above
        let percent = percent as u32;
        format!(" ({percent}% cached)")
    } else {
        String::new()
    };
    [
        format!("{:.0}ms TTFT", stats.ttft_ms),
        format!("{:.1} tok/s", stats.tok_per_sec),
        format!(
            "{} in{} / {} out",
            stats.prompt_tokens, cached, stats.completion_tokens
        ),
    ]
    .join(" · ")
}

/// The conversation's draft, as the store keeps it.
fn draft_of(active: Memo<Option<dto::Conversation>>) -> String {
    active.with(|conversation| {
        conversation
            .as_ref()
            .map_or_else(String::new, |conversation| {
                store::draft_of(&conversation.id)
            })
    })
}

/// The composer's prompt box: the conversation's draft, two-way, sent on
/// Return.
fn prompt_box(active: Memo<Option<dto::Conversation>>, prompt: ElementRef) -> Input {
    input()
        .element_ref(&prompt)
        .multiline(true)
        .submit_behavior(SubmitBehavior::Submit)
        .value(move || draft_of(active))
        .on_change(move |text: &str| {
            let id = active.with(|conversation| {
                conversation
                    .as_ref()
                    .map(|conversation| conversation.id.clone())
            });
            if let Some(id) = id {
                // The value the composer is given from the
                // store is not a change.
                if store::draft_of(&id) != text {
                    store::set_draft(&id, text);
                }
            }
        })
        .on_submit(move |_: &str| submit(active))
        .placeholder("How can I help you today?")
        .placeholder_color(Hsla::parse_hex("#8C887D").unwrap_or_default())
        .w_full()
        .min_h(px(44.0))
        .max_h(px(160.0))
        .px_0()
        .py_1()
        .text_size(px(15.0))
        .text_color(palette::text())
}

fn composer(active: Memo<Option<dto::Conversation>>) -> impl IntoElement {
    let streaming = move || {
        active.with(|conversation| {
            conversation.as_ref().is_some_and(|conversation| {
                chat().with(|chat| {
                    chat.streaming
                        .iter()
                        .any(|streaming| streaming == &conversation.id)
                })
            })
        })
    };
    // The draft is the conversation's own, kept by the store; New chat on an
    // empty conversation asks for the keyboard here.
    let prompt = element_ref();
    effect(move || {
        let _ = store::composer_focus().get();
        prompt.focus();
    });
    view().flex_col().items_center().px_4().pt_2().pb_4().child(
        view()
            .w_full()
            .max_w(px(768.0))
            .flex_col()
            .gap_1p5()
            .child(
                view()
                    .flex_col()
                    .gap_2()
                    .px_4()
                    .pt_3()
                    .pb_2p5()
                    .rounded(px(16.0))
                    .border_1()
                    .border_color(move || AdaptiveColor::rgb(0x00DF_DCD2, 0x003D_3C38))
                    .bg(move || AdaptiveColor::rgb(0x00FF_FFFF, 0x0030_302E))
                    .child(prompt_box(active, prompt))
                    .child(
                        view()
                            .flex_row()
                            .items_center()
                            .gap_2()
                            .child(model_choice(active))
                            .child(mode_choice(active))
                            .child(when(
                                move || store::settings().with(|s| s.json_schema_enabled),
                                || {
                                    text("JSON Schema")
                                        .text_size(px(11.0))
                                        .font_weight(FontWeight::MEDIUM)
                                        .rounded(px(999.0))
                                        .px_2()
                                        .py_0p5()
                                        .bg(palette::accent().opacity(0.15))
                                        .text_color(accent_text())
                                },
                            ))
                            .child(when(
                                move || {
                                    store::settings()
                                        .with(|s| s.reasoning_effort != dto::ReasoningEffort::Auto)
                                },
                                || {
                                    text(move || {
                                        SharedString::from(
                                            store::settings()
                                                .with(|s| s.reasoning_effort.label().to_owned()),
                                        )
                                    })
                                    .text_size(px(11.0))
                                    .rounded(px(999.0))
                                    .px_2()
                                    .py_0p5()
                                    .bg(AdaptiveColor::rgb(0x00F0_EEE6, 0x003A_3935))
                                    .text_color(side_muted())
                                },
                            ))
                            .child(view().flex_1())
                            .child(send_button(active, streaming)),
                    ),
            )
            .child(
                text(
                    "100% local native GPU inference via Tensa · Enter to send, Shift+Enter for \
                     new line",
                )
                .text_size(px(11.0))
                .text_center()
                .text_color(move || AdaptiveColor::rgb(0x008C_887D, 0x008E_8B82)),
            ),
    )
}

/// The composer's action: send (the brand's tile, dimmed while nothing is
/// typed) or stop while a reply streams.
fn send_button(
    active: Memo<Option<dto::Conversation>>,
    streaming: impl Fn() -> bool + Copy + 'static,
) -> impl IntoElement {
    when(streaming, move || {
        send_tile(IconName::Square, "Stop", || store::stop(None), || false)
    })
    .otherwise(move || {
        send_tile(
            IconName::ArrowUp,
            "Send",
            {
                let active = active;
                move || submit(active)
            },
            move || draft_of(active).trim().is_empty(),
        )
    })
}

/// A 32-point tile in the brand's fill: the composer's Send or Stop.
fn send_tile(
    glyph: IconName,
    label: &'static str,
    on_press: impl Fn() + 'static,
    disabled: impl Fn() -> bool + Copy + 'static,
) -> impl IntoElement {
    let fill_disabled = disabled;
    button()
        .on_press(on_press)
        .disabled(disabled)
        .accessibility_label(label)
        .size(px(32.0))
        .items_center()
        .justify_center()
        .rounded(px(8.0))
        .bg(move || {
            if fill_disabled() {
                palette::accent().opacity(0.35)
            } else {
                palette::accent()
            }
        })
        .child(
            icon()
                .name(glyph)
                .size(16.0)
                .tint(move || Tint::from(palette::segment())),
        )
}

/// Sends the conversation's draft; the store clears it with the send.
fn submit(active: Memo<Option<dto::Conversation>>) {
    let _ = store::send(&draft_of(active));
}

// --- The settings ------------------------------------------------------------

/// What the settings dialog edits, applied on Save.
#[derive(Clone, Copy)]
struct SettingsDraft {
    max_tokens: Signal<String>,
    temperature: Signal<String>,
    top_p: Signal<String>,
    presence_penalty: Signal<String>,
    frequency_penalty: Signal<String>,
    effort: Signal<Option<SharedString>>,
    system_prompt: Signal<String>,
    save_state: Signal<bool>,
    json_schema: Signal<bool>,
    json_schema_text: Signal<String>,
    server: Signal<String>,
    api_key: Signal<String>,
    error: Signal<Option<String>>,
}

impl SettingsDraft {
    /// The settings and the server as they are.
    fn new() -> Self {
        let settings = store::settings().get_untracked();
        let config = store::config().get_untracked();
        Self {
            max_tokens: signal(settings.max_tokens.to_string()),
            temperature: signal(settings.temperature.to_string()),
            top_p: signal(settings.top_p.to_string()),
            presence_penalty: signal(settings.presence_penalty.to_string()),
            frequency_penalty: signal(settings.frequency_penalty.to_string()),
            effort: signal(Some(SharedString::from(settings.reasoning_effort.label()))),
            system_prompt: signal(settings.system_prompt),
            save_state: signal(settings.save_state),
            json_schema: signal(settings.json_schema_enabled),
            json_schema_text: signal(settings.json_schema_text),
            server: signal(config.base_url),
            api_key: signal(config.api_key),
            error: signal(None),
        }
    }

    /// Puts every parameter back to its default, keeping the server and the
    /// key, as the web Studio's reset does.
    fn reset(&self) {
        let defaults = dto::ChatSettings::default();
        self.max_tokens.set(defaults.max_tokens.to_string());
        self.temperature.set(defaults.temperature.to_string());
        self.top_p.set(defaults.top_p.to_string());
        self.presence_penalty
            .set(defaults.presence_penalty.to_string());
        self.frequency_penalty
            .set(defaults.frequency_penalty.to_string());
        self.effort
            .set(Some(SharedString::from(defaults.reasoning_effort.label())));
        self.system_prompt.set(defaults.system_prompt);
        self.save_state.set(defaults.save_state);
        self.json_schema.set(defaults.json_schema_enabled);
        self.json_schema_text.set(defaults.json_schema_text);
        self.error.set(None);
    }

    /// Applies the draft; a number that is not one keeps the dialog open and
    /// says so.
    fn apply_parameters(&self) -> Result<(), String> {
        let parsed = (
            self.max_tokens.get_untracked().trim().parse::<u32>(),
            self.temperature.get_untracked().trim().parse::<f64>(),
            self.top_p.get_untracked().trim().parse::<f64>(),
            self.presence_penalty.get_untracked().trim().parse::<f64>(),
            self.frequency_penalty.get_untracked().trim().parse::<f64>(),
        );
        let (
            Ok(max_tokens),
            Ok(temperature),
            Ok(top_p),
            Ok(presence_penalty),
            Ok(frequency_penalty),
        ) = parsed
        else {
            return Err(
                "Max tokens is a whole number; the temperature, top p and the penalties are \
                 numbers."
                    .to_owned(),
            );
        };
        let json_schema = self.json_schema.get_untracked();
        let json_schema_text = self.json_schema_text.get_untracked();
        if json_schema
            && !json_schema_text.trim().is_empty()
            && serde_json::from_str::<serde_json::Value>(&json_schema_text).is_err()
        {
            return Err("The JSON schema is not valid JSON.".to_owned());
        }
        let effort = self
            .effort
            .get_untracked()
            .and_then(|picked| {
                dto::ReasoningEffort::ALL
                    .into_iter()
                    .find(|effort| effort.label() == picked.as_str())
            })
            .unwrap_or_default();
        let system_prompt = self.system_prompt.get_untracked();
        let save_state = self.save_state.get_untracked();
        store::update_settings(move |settings| {
            settings.max_tokens = max_tokens;
            settings.temperature = temperature;
            settings.top_p = top_p;
            settings.presence_penalty = presence_penalty;
            settings.frequency_penalty = frequency_penalty;
            settings.reasoning_effort = effort;
            settings.system_prompt = system_prompt;
            settings.save_state = save_state;
            settings.json_schema_enabled = json_schema;
            settings.json_schema_text = json_schema_text;
        });
        Ok(())
    }

    /// Puts the server and the key as written to use, asking that server for
    /// its models, users, conversations and settings (the web's drawer has no
    /// server field; this one keeps it).
    fn apply_connection(&self) {
        store::set_server(&self.server.get_untracked(), &self.api_key.get_untracked());
        store::reload_account();
    }

    /// Saves everything: the parameters, then the server and the key.
    fn save(&self) -> Result<(), String> {
        self.apply_parameters()?;
        self.apply_connection();
        Ok(())
    }

    /// Reads every parameter, so an effect that applies them as they change
    /// hears each one.
    fn track(&self) {
        for typed in [
            self.max_tokens,
            self.temperature,
            self.top_p,
            self.presence_penalty,
            self.frequency_penalty,
            self.system_prompt,
            self.json_schema_text,
            self.server,
            self.api_key,
        ] {
            typed.get();
        }
        self.effort.get();
        self.save_state.get();
        self.json_schema.get();
    }

    /// The form's fields.
    fn form(&self) -> impl IntoElement {
        let effort = self.effort;
        let system_prompt = self.system_prompt;
        let save_state = self.save_state;
        let server = self.server;
        let api_key = self.api_key;
        let max_tokens = self.max_tokens;
        let temperature = self.temperature;
        let top_p = self.top_p;
        let presence_penalty = self.presence_penalty;
        let frequency_penalty = self.frequency_penalty;
        let json_schema = self.json_schema;
        let json_schema_text = self.json_schema_text;
        view()
            .flex_col()
            .gap_3()
            .child(field("System prompt", system_prompt))
            .child(choice_field(
                "Reasoning effort",
                move || effort.get(),
                dto::ReasoningEffort::ALL
                    .iter()
                    .map(|effort| {
                        (
                            effort.label().to_owned().into(),
                            effort.label().to_owned().into(),
                        )
                    })
                    .collect(),
                "Reasoning",
                move |picked: &SharedString| effort.set(Some(picked.clone())),
            ))
            // The web Studio's order: the temperature and the top p, then the
            // most tokens with its presets, then the penalties.
            .child(
                view()
                    .flex_row()
                    .gap_3()
                    .items_start()
                    .child(view().flex_1().child(field("Temperature", temperature)))
                    .child(view().flex_1().child(field("Top p", top_p))),
            )
            .child(field("Max tokens", max_tokens))
            .child(token_presets(max_tokens))
            .child(
                view()
                    .flex_row()
                    .gap_3()
                    .items_start()
                    .style_when(move || !penalties_enabled(), |style| style.opacity(0.55))
                    .child(
                        view()
                            .flex_1()
                            .child(penalty_field("Presence penalty", presence_penalty)),
                    )
                    .child(
                        view()
                            .flex_1()
                            .child(penalty_field("Frequency penalty", frequency_penalty)),
                    ),
            )
            .child(toggle_field(
                "Persist GPU State",
                move || save_state.get(),
                move |next| save_state.set(next),
            ))
            .child(toggle_field(
                "JSON Schema Structured Output",
                move || json_schema.get(),
                move |next| json_schema.set(next),
            ))
            .child(when(
                move || json_schema.get(),
                move || {
                    view()
                        .flex_col()
                        .gap_1()
                        .child(schema_presets(json_schema_text))
                        .child(schema_field(json_schema_text))
                },
            ))
            .child(field("API key (stays on this device)", api_key))
            .child(field("Server", server))
    }
}

/// The 8K, 32K, 64K and 128K buttons under Max tokens.
fn token_presets(max_tokens: Signal<String>) -> impl IntoElement {
    view().flex_row().gap_1().mt_1().children(
        [
            (8_192, "8K"),
            (32_768, "32K"),
            (65_536, "64K"),
            (131_072, "128K"),
        ]
        .into_iter()
        .map(move |(value, label)| {
            let current =
                move || max_tokens.with(|text| text.trim().parse::<u32>().ok() == Some(value));
            button()
                .on_press(move || max_tokens.set(value.to_string()))
                .accessibility_label(format!("Set max tokens to {label}"))
                .px_2()
                .py_1()
                .rounded(px(8.0))
                .style_when(current, |style| style.bg(theme().primary.opacity(0.15)))
                .active(|s| s.bg(move || theme().accent))
                .child(
                    text(label)
                        .text_xs()
                        .text_color(move || theme().muted_foreground),
                )
        }),
    )
}

/// The two schema presets the web Studio offers.
/// Whether the presence and frequency penalties mean anything: the web
/// Studio's drawer lets them be set only for the `OpenAI` protocols.
fn penalties_enabled() -> bool {
    chat().with(|chat| {
        active_conversation(chat)
            .is_none_or(|conversation| conversation.api_mode != dto::ApiMode::Anthropic)
    })
}

/// A penalty field, inert under Anthropic.
fn penalty_field(label: &'static str, value: Signal<String>) -> impl IntoElement {
    let enabled = move || penalties_enabled();
    view()
        .flex_col()
        .gap_1()
        .items_start()
        .child(
            text(label)
                .text_xs()
                .text_color(move || theme().muted_foreground),
        )
        .child(
            crate::ui::controls::text_field(value)
                .placeholder(label)
                .label(label)
                .w_full()
                .disabled(move || !enabled()),
        )
}

/// The JSON Schema, checked as it is typed: red and said so when it is not
/// JSON (the web Studio's live validity).
fn schema_field(value: Signal<String>) -> impl IntoElement {
    let valid = move || value.with(|text| schema_is_json(text));
    view()
        .flex_col()
        .gap_1()
        .items_start()
        .child(
            text("JSON schema")
                .text_xs()
                .text_color(move || theme().muted_foreground),
        )
        .child(
            crate::ui::controls::text_field(value)
                .placeholder("JSON schema")
                .label("JSON schema")
                .w_full()
                .border_color(move || {
                    if valid() {
                        theme().input
                    } else {
                        theme().destructive
                    }
                }),
        )
        .child(when(
            move || !valid(),
            || {
                text("Invalid JSON syntax in schema")
                    .text_xs()
                    .text_color(move || theme().destructive)
            },
        ))
}

/// Whether `text` parses as JSON.
fn schema_is_json(text: &str) -> bool {
    serde_json::from_str::<serde_json::Value>(text).is_ok()
}

fn schema_presets(json_schema_text: Signal<String>) -> impl IntoElement {
    view()
        .flex_row()
        .gap_1()
        .children(dto::SCHEMA_PRESETS.into_iter().map(|(label, schema)| {
            button()
                .on_press(move || json_schema_text.set(schema.to_owned()))
                .accessibility_label(format!("Use the {label} schema"))
                .px_2()
                .py_1()
                .rounded(px(8.0))
                .bg(move || theme().accent)
                .active(|s| s.bg(move || theme().muted))
                .child(
                    text(label)
                        .text_xs()
                        .text_color(move || theme().muted_foreground),
                )
        }))
}

/// The drawer's head: its serif name, the reset, and the close that puts the
/// server and the key as written to use.
fn settings_panel_head(draft: SettingsDraft, open: Signal<bool>) -> impl IntoElement {
    view()
        .flex_row()
        .items_center()
        .justify_between()
        .px_4()
        .py_3()
        .border_b_1()
        .border_b_color(side_border())
        .child(
            text("Parameters")
                .text_size(px(16.0))
                .font_family(crate::ui::parts::SERIF)
                .font_weight(FontWeight::MEDIUM)
                .text_color(side_text()),
        )
        .child(
            view()
                .flex_row()
                .items_center()
                .gap_1()
                .child(ghost_icon_button(
                    IconName::Refresh,
                    "Reset the parameters to defaults",
                    move || draft.reset(),
                ))
                .child(ghost_icon_button(IconName::XClose, "Close parameters", {
                    move || {
                        // The server and the key as written go to use, as Save does.
                        draft.apply_connection();
                        open.set(false);
                    }
                })),
        )
}

/// The parameters as the web Studio's drawer: a column at the conversation's
/// right, its fields applied as they change, Save putting the server and the
/// key to use.
fn settings_panel(open: Signal<bool>) -> impl IntoElement {
    let draft = SettingsDraft::new();
    let error = draft.error;
    {
        // Applied as they change, as the web's drawer does; a number half
        // typed waits for the next change.
        effect(move || {
            draft.track();
            let _ = draft.apply_parameters();
        });
    }
    view()
        .w(px(320.0))
        .flex_col()
        .min_h_0()
        .flex_shrink_0()
        .border_l_1()
        .border_l_color(side_border())
        .bg(side_bg())
        .child(settings_panel_head(draft, open))
        .child(scroll().flex_1().child(view().p_4().child(draft.form())))
        .child(when(
            move || error.with(Option::is_some),
            move || {
                text(move || error.get().unwrap_or_default())
                    .text_xs()
                    .text_color(move || theme().destructive)
                    .px_4()
            },
        ))
        .child(
            view()
                .flex_row()
                .justify_end()
                .px_4()
                .py_3()
                .border_t_1()
                .border_t_color(side_border())
                .child(primary_button("Save", move || match draft.save() {
                    Ok(()) => open.set(false),
                    Err(message) => error.set(Some(message)),
                })),
        )
}
#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use nsh_base::text_view::Parser;

    use super::*;

    #[test]
    fn test_should_number_every_code_block_of_a_reply() {
        let reply = concat!(
            "```python\nprint(1)\n```\n\n",
            "words\n\n- a list\n\n  ```python\n  print(1)\n  ```\n\n",
            "```html\n<p>hi</p>\n```"
        );
        let numbered = |text: &str| {
            Parser::new()
                .plugin(CodeBlockIds)
                .markdown(text)
                .blocks
                .iter()
                .filter_map(|block| match block {
                    Block::CodeBlock(code) => Some((code.id.clone(), code.language.clone())),
                    Block::List { items, .. } => items.iter().find_map(|item| {
                        item.children.iter().find_map(|block| match block {
                            Block::CodeBlock(code) => {
                                Some((code.id.clone(), code.language.clone()))
                            }
                            _ => None,
                        })
                    }),
                    _ => None,
                })
                .collect::<Vec<_>>()
        };
        // Two identical blocks still get their own numbers, in reading
        // order, and the next text read starts over.
        assert_eq!(
            numbered(reply),
            vec![
                (Some("0".to_owned()), Some("python".to_owned())),
                (Some("1".to_owned()), Some("python".to_owned())),
                (Some("2".to_owned()), Some("html".to_owned())),
            ]
        );
        assert_eq!(
            numbered("```js\n1\n```"),
            vec![(Some("0".to_owned()), Some("js".to_owned()))]
        );
        assert_eq!(
            code_block_id("m1", &CodeBlock::new(Some("js".to_owned()), "1")),
            "m1:0"
        );
    }

    #[test]
    fn test_should_fence_a_block_again_for_its_frame() {
        let plain = fenced(&CodeBlock::new(Some("rust".to_owned()), "fn main() {}"));
        assert_eq!(plain, "```rust\nfn main() {}\n```");
        // A fence longer than the backticks in the code, so the block
        // reads back as itself.
        let tricky = fenced(&CodeBlock::new(None, "a\n```\nb\n````"));
        assert!(tricky.starts_with("`````\n"), "{tricky}");
        assert!(tricky.ends_with("\n`````"), "{tricky}");
        let read = Parser::new().markdown(&tricky);
        assert!(
            matches!(read.blocks.first(), Some(Block::CodeBlock(code)) if code.code == "a\n```\nb\n````")
        );
        assert_eq!(longest_backtick_run("no backticks"), 0);
        assert_eq!(longest_backtick_run("a```b``c"), 3);
    }

    #[test]
    fn test_should_describe_what_a_reply_cost() {
        let stats: dto::MessageStats = serde_json::from_str(
            r#"{"ttftMs":1200.0,"tokPerSec":42.4,"promptTokens":10,"cachedTokens":0,"completionTokens":96,"finishReason":"end_turn"}"#,
        )
        .unwrap();
        assert_eq!(
            stats_line(&stats),
            "1200ms TTFT · 42.4 tok/s · 10 in / 96 out"
        );
        let cached: dto::MessageStats = serde_json::from_str(
            r#"{"ttftMs":300.0,"tokPerSec":50.0,"promptTokens":200,"cachedTokens":50,"completionTokens":10}"#,
        )
        .unwrap();
        assert_eq!(
            stats_line(&cached),
            "300ms TTFT · 50.0 tok/s · 200 in (25% cached) / 10 out"
        );
    }
}
