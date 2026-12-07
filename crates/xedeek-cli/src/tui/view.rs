//! Responsive `ratatui` presentation layer for `xedeek tui`.
//!
//! Renders the 1 Hz top telemetry bar, streaming Markdown + collapsible `<think>` chat stage,
//! multi-line CJK-aware input box, collapsible right inspector (`[1] Params` / `[2] Models`),
//! and centered modal overlays (`EditParam`, `PullModel`, `ConfirmRemove`, `Logs`, `Help`).

use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Clear, List, ListItem, Paragraph, Wrap};
use ratatui::Frame;
use unicode_width::UnicodeWidthStr;

use super::markdown::{render_markdown, render_think_section, split_think_blocks, TextSegment};
use super::state::{AppState, ChatRole, FocusPane, InspectorTab, ModalState, ViewSnapshot};

const MIN_SPLIT_WIDTH: u16 = 88;
const ACCENT_ACTIVE: Color = Color::Cyan;
const ACCENT_IDLE: Color = Color::DarkGray;

/// Renders the entire `xedeek tui` frame from `app` and updates chat scroll bounds.
pub(super) fn draw_ui(frame: &mut Frame<'_>, app: &mut AppState) {
    let area = frame.area();
    let root = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),
            Constraint::Min(8),
            Constraint::Length(1),
        ])
        .split(area);

    let scroll_bounds = {
        let snap = app.view_snapshot();
        render_top_bar(frame, root[0], &snap);

        let show_inspector = snap.inspector_open && area.width >= MIN_SPLIT_WIDTH;
        let bounds = if show_inspector {
            let body = Layout::default()
                .direction(Direction::Horizontal)
                .constraints([Constraint::Percentage(68), Constraint::Percentage(32)])
                .split(root[1]);
            let bounds = render_chat_column(frame, body[0], &snap);
            render_inspector(frame, body[1], &snap);
            bounds
        } else {
            render_chat_column(frame, root[1], &snap)
        };

        render_bottom_bar(frame, root[2], &snap);

        if *snap.modal != ModalState::None {
            render_modal(frame, area, &snap);
        }
        bounds
    };
    app.sync_scroll_bounds(scroll_bounds.0, scroll_bounds.1);
}

fn render_top_bar(frame: &mut Frame<'_>, area: Rect, snap: &ViewSnapshot<'_>) {
    let version = env!("CARGO_PKG_VERSION");
    let t = snap.telemetry;
    let bar_bg = Color::Rgb(24, 28, 36);
    let sep = Span::styled(" │ ", Style::default().fg(Color::DarkGray).bg(bar_bg));

    let (dot, dot_color, model_text) = if let Some(ref loading) = t.loading_message {
        ("◐", Color::Yellow, format!("loading {loading}"))
    } else if !t.connected {
        ("○", Color::Red, format!("offline ({})", snap.base_url))
    } else if let Some(ref m) = t.active_model {
        let color = if t.daemon_state == "ready" || t.daemon_state.is_empty() {
            Color::Green
        } else {
            Color::Yellow
        };
        ("●", color, m.clone())
    } else {
        ("○", Color::Yellow, "no model loaded".to_owned())
    };

    let vram_str = format_vram_compact(t.vram_used_bytes, t.vram_cap_bytes);
    let spec_str = if t.active_model.is_some() {
        if t.spec_enabled {
            "on"
        } else {
            "off"
        }
    } else {
        "—"
    };
    let tok_s_str = t
        .live_tok_s
        .map_or_else(|| "—".to_owned(), |v| format!("{v:.1} tok/s"));
    let ttft_str = t
        .last_ttft_ms
        .map_or_else(|| "—".to_owned(), |v| format!("{v:.0} ms"));

    let spans = vec![
        Span::styled(
            format!(" XeDeek v{version}"),
            Style::default()
                .fg(Color::Cyan)
                .bg(bar_bg)
                .add_modifier(Modifier::BOLD),
        ),
        sep.clone(),
        Span::styled(
            format!("{dot} "),
            Style::default()
                .fg(dot_color)
                .bg(bar_bg)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            model_text,
            Style::default()
                .fg(Color::White)
                .bg(bar_bg)
                .add_modifier(Modifier::BOLD),
        ),
        sep.clone(),
        Span::styled("VRAM ", Style::default().fg(Color::DarkGray).bg(bar_bg)),
        Span::styled(vram_str, Style::default().fg(Color::White).bg(bar_bg)),
        sep.clone(),
        Span::styled("SPEC ", Style::default().fg(Color::DarkGray).bg(bar_bg)),
        Span::styled(
            spec_str,
            Style::default()
                .fg(if t.spec_enabled {
                    Color::LightGreen
                } else {
                    Color::Gray
                })
                .bg(bar_bg),
        ),
        sep.clone(),
        Span::styled(tok_s_str, Style::default().fg(Color::LightCyan).bg(bar_bg)),
        sep,
        Span::styled("TTFT ", Style::default().fg(Color::DarkGray).bg(bar_bg)),
        Span::styled(ttft_str, Style::default().fg(Color::White).bg(bar_bg)),
    ];

    let bar = Paragraph::new(Line::from(spans)).style(Style::default().bg(bar_bg));
    frame.render_widget(bar, area);
}

fn render_chat_column(
    frame: &mut Frame<'_>,
    area: Rect,
    snap: &ViewSnapshot<'_>,
) -> (usize, usize) {
    let input_lines = snap.input_text.lines().count().max(1);
    let extra = usize::from(snap.input_text.ends_with('\n'));
    let input_height = ((input_lines + extra).clamp(1, 5) as u16) + 2;

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(4), Constraint::Length(input_height)])
        .split(area);

    let bounds = render_chat_history(frame, chunks[0], snap);
    render_chat_input(frame, chunks[1], snap);
    bounds
}

fn render_chat_history(
    frame: &mut Frame<'_>,
    area: Rect,
    snap: &ViewSnapshot<'_>,
) -> (usize, usize) {
    let border_color = if snap.focus == FocusPane::ChatHistory {
        ACCENT_ACTIVE
    } else {
        ACCENT_IDLE
    };
    let scroll_tag = if snap.auto_scroll {
        ""
    } else {
        " [scroll locked — G / PgDn]"
    };
    let think_tag = if snap.show_thinking {
        "think:on"
    } else {
        "think:collapsed"
    };
    let title = format!(" Chat · {think_tag}{scroll_tag} ");
    let block = Block::default()
        .title(title)
        .borders(Borders::ALL)
        .border_style(Style::default().fg(border_color));
    let inner = block.inner(area);

    let mut lines: Vec<Line<'static>> = Vec::new();
    if snap.turns.is_empty() {
        lines.push(Line::raw(""));
        lines.push(Line::from(vec![
            Span::raw("  "),
            Span::styled(
                "Type a prompt below and press Enter to stream.",
                Style::default().fg(Color::Gray),
            ),
        ]));
        lines.push(Line::from(vec![
            Span::raw("  "),
            Span::styled(
                "Shift+Enter / Alt+Enter for newline · Tab inspector · Ctrl+M models · /help",
                Style::default().fg(Color::DarkGray),
            ),
        ]));
    } else {
        let show_thinking = snap.show_thinking;
        for turn in snap.turns {
            match turn.role {
                ChatRole::User => {
                    lines.push(Line::from(Span::styled(
                        "▸ You",
                        Style::default()
                            .fg(Color::LightCyan)
                            .add_modifier(Modifier::BOLD),
                    )));
                    for l in turn.content.lines() {
                        lines.push(Line::from(vec![
                            Span::raw("  "),
                            Span::styled(l.to_owned(), Style::default().fg(Color::White)),
                        ]));
                    }
                    lines.push(Line::raw(""));
                }
                ChatRole::Assistant => {
                    let label = if turn.streaming {
                        "▸ Assistant (streaming…)"
                    } else {
                        "▸ Assistant"
                    };
                    lines.push(Line::from(Span::styled(
                        label,
                        Style::default()
                            .fg(Color::LightGreen)
                            .add_modifier(Modifier::BOLD),
                    )));
                    if !turn.reasoning.is_empty() {
                        lines.extend(render_think_section(
                            &turn.reasoning,
                            show_thinking,
                            turn.streaming && turn.content.is_empty(),
                        ));
                    }
                    for seg in split_think_blocks(&turn.content) {
                        match seg {
                            TextSegment::Think(t) => {
                                lines.extend(render_think_section(
                                    &t,
                                    show_thinking,
                                    turn.streaming,
                                ));
                            }
                            TextSegment::Answer(a) => {
                                lines.extend(render_markdown(&a));
                            }
                        }
                    }
                    if let Some(ref st) = turn.stats {
                        let mut parts = Vec::new();
                        if let Some(tok_s) = st.decode_tok_s {
                            parts.push(format!("{tok_s:.1} tok/s"));
                        }
                        if st.completion_tokens > 0 {
                            parts.push(format!("{} tok", st.completion_tokens));
                        }
                        if let Some(ttft) = st.ttft_ms {
                            parts.push(format!("TTFT {ttft:.0} ms"));
                        }
                        if st.cached_tokens > 0 {
                            parts.push(format!("cached {}", st.cached_tokens));
                        }
                        if st.cancelled {
                            parts.push("cancelled".to_owned());
                        }
                        if !parts.is_empty() {
                            lines.push(Line::from(Span::styled(
                                format!("  · {}", parts.join(" · ")),
                                Style::default().fg(Color::DarkGray),
                            )));
                        }
                    }
                    lines.push(Line::raw(""));
                }
                ChatRole::System => {
                    lines.push(Line::from(Span::styled(
                        format!("  [system] {}", turn.content),
                        Style::default().fg(Color::Yellow),
                    )));
                    lines.push(Line::raw(""));
                }
            }
        }
    }

    let wrap_width = usize::from(inner.width.max(1));
    let wrapped_total: usize = lines
        .iter()
        .map(|l| {
            let w = l.width();
            if w == 0 {
                1
            } else {
                w.div_ceil(wrap_width)
            }
        })
        .sum();
    let viewport_h = usize::from(inner.height);
    let max_scroll = wrapped_total.saturating_sub(viewport_h);
    let effective_scroll = if snap.auto_scroll {
        max_scroll
    } else {
        snap.scroll_offset.min(max_scroll)
    };

    let para = Paragraph::new(lines)
        .block(block)
        .wrap(Wrap { trim: false })
        .scroll((effective_scroll.min(usize::from(u16::MAX)) as u16, 0));
    frame.render_widget(para, area);
    (wrapped_total, viewport_h)
}

fn render_chat_input(frame: &mut Frame<'_>, area: Rect, snap: &ViewSnapshot<'_>) {
    let focused = snap.focus == FocusPane::ChatInput && *snap.modal == ModalState::None;
    let border_color = if focused { ACCENT_ACTIVE } else { ACCENT_IDLE };
    let title = if snap.streaming {
        " Prompt (Esc to cancel stream) "
    } else {
        " Prompt (Enter send · Shift+Enter newline) "
    };
    let block = Block::default()
        .title(title)
        .borders(Borders::ALL)
        .border_style(Style::default().fg(border_color));
    let inner = block.inner(area);

    let text = snap.input_text;
    let display = if text.is_empty() {
        Line::from(Span::styled(
            "Ask anything, or /help, /model, /temp, /think, /save...",
            Style::default().fg(Color::DarkGray),
        ))
    } else {
        Line::from(Span::raw(""))
    };
    let para = if text.is_empty() {
        Paragraph::new(display).block(block)
    } else {
        Paragraph::new(text).block(block).wrap(Wrap { trim: false })
    };
    frame.render_widget(para, area);

    if focused && inner.width > 0 && inner.height > 0 {
        let (row, line_prefix) = snap.input_cursor;
        let col_width = UnicodeWidthStr::width(line_prefix);
        let cx = inner.x + (col_width.min(usize::from(inner.width.saturating_sub(1))) as u16);
        let cy = inner.y + (row.min(usize::from(inner.height.saturating_sub(1))) as u16);
        frame.set_cursor_position((cx, cy));
    }
}

fn render_inspector(frame: &mut Frame<'_>, area: Rect, snap: &ViewSnapshot<'_>) {
    let focused = snap.focus == FocusPane::Inspector;
    let border_color = if focused { ACCENT_ACTIVE } else { ACCENT_IDLE };
    let dirty_mark = if snap.engine_dirty { " *" } else { "" };
    let title = match snap.inspector_tab {
        InspectorTab::Params => format!(" [1] Params{dirty_mark} │ 2 Models "),
        InspectorTab::Models => format!(" 1 Params{dirty_mark} │ [2] Models "),
    };
    let block = Block::default()
        .title(title)
        .borders(Borders::ALL)
        .border_style(Style::default().fg(border_color));
    let inner = block.inner(area);
    frame.render_widget(block, area);

    if inner.height < 3 || inner.width < 10 {
        return;
    }

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(2), Constraint::Length(2)])
        .split(inner);

    match snap.inspector_tab {
        InspectorTab::Params => render_params_list(frame, chunks[0], chunks[1], snap, focused),
        InspectorTab::Models => render_models_list(frame, chunks[0], chunks[1], snap, focused),
    }
}

fn render_params_list(
    frame: &mut Frame<'_>,
    list_area: Rect,
    footer_area: Rect,
    snap: &ViewSnapshot<'_>,
    focused: bool,
) {
    let mut items: Vec<ListItem<'static>> = Vec::with_capacity(snap.params.len() + 2);
    let mut added_engine_header = false;

    items.push(ListItem::new(Line::from(Span::styled(
        "─ Sampling (instant)",
        Style::default()
            .fg(Color::Cyan)
            .add_modifier(Modifier::BOLD),
    ))));

    for (idx, (field, val, dirty)) in snap.params.iter().enumerate() {
        if field.is_engine() && !added_engine_header {
            added_engine_header = true;
            let fam_tag = snap
                .model_family
                .map_or_else(|| "models.json".to_owned(), |f| f.as_str().to_owned());
            items.push(ListItem::new(Line::from(Span::styled(
                format!("─ Engine ({fam_tag})"),
                Style::default()
                    .fg(Color::Yellow)
                    .add_modifier(Modifier::BOLD),
            ))));
        }

        let selected = focused && idx == snap.param_selected;
        let mark = if *dirty { "*" } else { " " };
        let row_style = if selected {
            Style::default()
                .bg(Color::Rgb(38, 60, 82))
                .fg(Color::White)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(Color::Gray)
        };
        let val_color = if *dirty {
            Color::LightYellow
        } else if field.is_engine() {
            Color::LightGreen
        } else {
            Color::LightCyan
        };
        let line = Line::from(vec![
            Span::styled(format!("{mark}{:<18} ", field.label()), row_style),
            Span::styled(
                val.clone(),
                row_style.fg(val_color).add_modifier(if selected {
                    Modifier::BOLD
                } else {
                    Modifier::empty()
                }),
            ),
        ]);
        items.push(ListItem::new(line));
    }

    let list = List::new(items);
    frame.render_widget(list, list_area);

    let hint = if snap.engine_dirty {
        "←/→ step · Enter edit · s save\nr save+reload (* unsaved)"
    } else {
        "←/→ step · Enter edit\ns save · r save+reload"
    };
    let footer = Paragraph::new(hint).style(Style::default().fg(Color::DarkGray));
    frame.render_widget(footer, footer_area);
}

fn render_models_list(
    frame: &mut Frame<'_>,
    list_area: Rect,
    footer_area: Rect,
    snap: &ViewSnapshot<'_>,
    focused: bool,
) {
    let items: Vec<ListItem<'static>> = if snap.models.is_empty() {
        vec![ListItem::new(Line::from(Span::styled(
            "No models in models.json (press p to pull)",
            Style::default().fg(Color::DarkGray),
        )))]
    } else {
        snap.models
            .iter()
            .enumerate()
            .map(|(idx, m)| {
                let selected = focused && idx == snap.model_selected;
                let active_dot = if m.active { "●" } else { "○" };
                let def_star = if m.is_default { "★" } else { " " };
                let disk_badge = if m.local_ready { "✓" } else { "✗" };
                let row_style = if selected {
                    Style::default()
                        .bg(Color::Rgb(38, 60, 82))
                        .fg(Color::White)
                        .add_modifier(Modifier::BOLD)
                } else {
                    Style::default().fg(Color::Gray)
                };
                let dot_color = if m.active {
                    Color::Green
                } else {
                    Color::DarkGray
                };
                let disk_color = if m.local_ready {
                    Color::LightGreen
                } else {
                    Color::Red
                };
                ListItem::new(Line::from(vec![
                    Span::styled(active_dot, row_style.fg(dot_color)),
                    Span::styled(def_star, row_style.fg(Color::Yellow)),
                    Span::styled(format!("{} ", m.id), row_style.fg(Color::White)),
                    Span::styled(
                        format!("[{disk_badge} {}]", m.arch_label),
                        row_style.fg(disk_color),
                    ),
                ]))
            })
            .collect()
    };

    frame.render_widget(List::new(items), list_area);
    let footer = Paragraph::new("Enter use · d default\np pull · x unregister")
        .style(Style::default().fg(Color::DarkGray));
    frame.render_widget(footer, footer_area);
}

fn render_bottom_bar(frame: &mut Frame<'_>, area: Rect, snap: &ViewSnapshot<'_>) {
    let bg = Color::Rgb(20, 23, 30);
    let msg = snap.busy_status.or(snap.status_message).unwrap_or("Ready");
    let line = Line::from(vec![
        Span::styled(format!(" {msg} "), Style::default().fg(Color::Gray).bg(bg)),
        Span::styled(
            " │ Tab focus · Ctrl+P panel · Ctrl+M models · Ctrl+L logs · Ctrl+Q quit ",
            Style::default().fg(Color::DarkGray).bg(bg),
        ),
    ]);
    frame.render_widget(Paragraph::new(line).style(Style::default().bg(bg)), area);
}

fn render_modal(frame: &mut Frame<'_>, area: Rect, snap: &ViewSnapshot<'_>) {
    match snap.modal {
        ModalState::None => {}
        ModalState::EditParam {
            field,
            value,
            cursor,
        } => {
            let popup = centered_rect(64, 7, area);
            frame.render_widget(Clear, popup);
            let block = Block::default()
                .title(format!(" Edit {} ", field.label()))
                .borders(Borders::ALL)
                .border_style(Style::default().fg(Color::Cyan));
            let inner = block.inner(popup);
            let lines = vec![
                Line::from(Span::styled(
                    field.hint(),
                    Style::default().fg(Color::DarkGray),
                )),
                Line::raw(""),
                Line::from(Span::styled(
                    value.as_str(),
                    Style::default()
                        .fg(Color::White)
                        .add_modifier(Modifier::BOLD),
                )),
                Line::raw(""),
                Line::from(Span::styled(
                    "Enter apply · Esc cancel",
                    Style::default().fg(Color::DarkGray),
                )),
            ];
            frame.render_widget(Paragraph::new(lines).block(block), popup);
            if inner.width > 0 && inner.height >= 3 {
                let prefix = &value[..(*cursor).min(value.len())];
                let cx = inner.x
                    + (UnicodeWidthStr::width(prefix)
                        .min(usize::from(inner.width.saturating_sub(1)))
                        as u16);
                frame.set_cursor_position((cx, inner.y + 2));
            }
        }
        ModalState::PullModel {
            repo_id,
            alias,
            active_field,
        } => {
            let popup = centered_rect(68, 9, area);
            frame.render_widget(Clear, popup);
            let block = Block::default()
                .title(" Pull HuggingFace Model ")
                .borders(Borders::ALL)
                .border_style(Style::default().fg(Color::Cyan));
            let inner = block.inner(popup);
            let repo_style = if *active_field == 0 {
                Style::default()
                    .fg(Color::LightCyan)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(Color::Gray)
            };
            let alias_style = if *active_field == 1 {
                Style::default()
                    .fg(Color::LightCyan)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(Color::Gray)
            };
            let lines = vec![
                Line::from(vec![
                    Span::styled("Repo ID : ", repo_style),
                    Span::styled(repo_id.as_str(), Style::default().fg(Color::White)),
                ]),
                Line::raw(""),
                Line::from(vec![
                    Span::styled("Alias   : ", alias_style),
                    Span::styled(
                        if alias.is_empty() {
                            "(auto from repo basename)"
                        } else {
                            alias.as_str()
                        },
                        Style::default().fg(if alias.is_empty() {
                            Color::DarkGray
                        } else {
                            Color::White
                        }),
                    ),
                ]),
                Line::raw(""),
                Line::from(Span::styled(
                    "Tab switch field · Enter start pull · Esc cancel",
                    Style::default().fg(Color::DarkGray),
                )),
            ];
            frame.render_widget(Paragraph::new(lines).block(block), popup);
            if inner.width > 11 && inner.height >= 3 {
                let (text, row_y) = if *active_field == 0 {
                    (repo_id.as_str(), inner.y)
                } else {
                    (alias.as_str(), inner.y + 2)
                };
                let cx = inner.x
                    + 10
                    + (UnicodeWidthStr::width(text).min(usize::from(inner.width.saturating_sub(11)))
                        as u16);
                frame.set_cursor_position((cx, row_y));
            }
        }
        ModalState::ConfirmRemove { model_id } => {
            let popup = centered_rect(64, 7, area);
            frame.render_widget(Clear, popup);
            let block = Block::default()
                .title(" Unregister Model ")
                .borders(Borders::ALL)
                .border_style(Style::default().fg(Color::Yellow));
            let lines = vec![
                Line::from(Span::styled(
                    format!("Remove '{model_id}' from models.json?"),
                    Style::default()
                        .fg(Color::White)
                        .add_modifier(Modifier::BOLD),
                )),
                Line::raw(""),
                Line::from(Span::styled(
                    "Disk weights are NEVER deleted.",
                    Style::default().fg(Color::LightGreen),
                )),
                Line::raw(""),
                Line::from(Span::styled(
                    "Press y to confirm · n / Esc to cancel",
                    Style::default().fg(Color::DarkGray),
                )),
            ];
            frame.render_widget(Paragraph::new(lines).block(block), popup);
        }
        ModalState::Logs { scroll } => {
            let logs = snap.logs;
            let popup = centered_rect(area.width.saturating_sub(6).min(110), 22, area);
            frame.render_widget(Clear, popup);
            let block = Block::default()
                .title(format!(
                    " TUI Logs ({}) · j/k scroll · Esc/L close ",
                    logs.len()
                ))
                .borders(Borders::ALL)
                .border_style(Style::default().fg(Color::Cyan));
            let visible_rows = usize::from(popup.height.saturating_sub(2));
            let skip = logs
                .len()
                .saturating_sub(visible_rows)
                .saturating_sub(*scroll);
            let lines: Vec<Line<'static>> = if logs.is_empty() {
                vec![Line::from(Span::styled(
                    "No log entries yet.",
                    Style::default().fg(Color::DarkGray),
                ))]
            } else {
                logs.iter()
                    .skip(skip)
                    .take(visible_rows)
                    .map(|l| Line::from(Span::styled(l.clone(), Style::default().fg(Color::Gray))))
                    .collect()
            };
            frame.render_widget(
                Paragraph::new(lines)
                    .block(block)
                    .wrap(Wrap { trim: false }),
                popup,
            );
        }
        ModalState::Help => {
            let popup = centered_rect(74, 18, area);
            frame.render_widget(Clear, popup);
            let block = Block::default()
                .title(" XeDeek TUI Shortcuts & Slash Commands ")
                .borders(Borders::ALL)
                .border_style(Style::default().fg(Color::Cyan));
            let help_lines = vec![
                Line::from("  Enter / Shift+Enter   Send prompt / insert newline"),
                Line::from(
                    "  Esc                   Close modal · cancel active stream · focus input",
                ),
                Line::from("  Tab / Shift+Tab       Cycle focus (Input -> Inspector -> Chat)"),
                Line::from("  Ctrl+P / Ctrl+M       Collapse inspector / open [2] Models"),
                Line::from("  t / Ctrl+T            Toggle collapsible <think> reasoning"),
                Line::from("  L / Ctrl+L            Toggle in-memory TUI log overlay"),
                Line::from(
                    "  PgUp / PgDn / G       Scroll transcript (disengages/re-engages lock)",
                ),
                Line::from(
                    "  Inspector [1] Params  ←/→ step · Enter edit · s save · r save+reload",
                ),
                Line::from("  Inspector [2] Models  Enter use · d default · p pull · x unregister"),
                Line::raw(""),
                Line::from("  Slash: /help /model <id> /temp <v> /top_p <v> /max_tokens <n>"),
                Line::from("         /think on|off /clear /save [path] /reload /logs"),
                Line::raw(""),
                Line::from(Span::styled(
                    "  Press Esc or Enter to close",
                    Style::default().fg(Color::DarkGray),
                )),
            ];
            frame.render_widget(Paragraph::new(help_lines).block(block), popup);
        }
    }
}

fn centered_rect(width: u16, height: u16, area: Rect) -> Rect {
    let w = width.min(area.width.saturating_sub(2)).max(1);
    let h = height.min(area.height.saturating_sub(2)).max(1);
    let x = area.x + (area.width.saturating_sub(w)) / 2;
    let y = area.y + (area.height.saturating_sub(h)) / 2;
    Rect::new(x, y, w, h)
}

fn format_vram_compact(used: u64, cap: u64) -> String {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    match (used, cap) {
        (0, 0) => "—".to_owned(),
        (u, 0) => format!("{:.1} GiB", u as f64 / GIB),
        (u, c) => format!("{:.1}/{:.1} GiB", u as f64 / GIB, c as f64 / GIB),
    }
}

#[cfg(test)]
mod tests {
    use ratatui::backend::TestBackend;
    use ratatui::Terminal;
    use xedeek_core::{ModelFamily, ModelSpec};

    use super::*;
    use crate::tui::state::{ChatTurn, ModelRow, TelemetrySnapshot, TuiEvent, TurnStats};

    #[test]
    fn renders_cleanly_across_wide_and_narrow_terminal_widths_with_modals() {
        let mut app = AppState::new("http://127.0.0.1:8080".to_owned(), None);
        let mut spec = ModelSpec::new("qwen4-35b-a3b");
        spec.max_ctx = Some(16_384);
        let _ = app.update(TuiEvent::Telemetry {
            snapshot: TelemetrySnapshot {
                connected: true,
                daemon_state: "ready".to_owned(),
                active_model: Some("qwen4-35b-a3b".to_owned()),
                vram_used_bytes: 15 * 1024 * 1024 * 1024,
                vram_cap_bytes: 16 * 1024 * 1024 * 1024,
                spec_enabled: true,
                live_tok_s: Some(155.8),
                last_ttft_ms: Some(168.0),
                ..TelemetrySnapshot::default()
            },
            models: vec![ModelRow {
                id: "qwen4-35b-a3b".to_owned(),
                spec,
                active: true,
                is_default: true,
                local_ready: true,
                family: Some(ModelFamily::FlashNextMoe),
                arch_label: "flash-next-moe (40L)".to_owned(),
            }],
        });
        app.push_turn_for_test(ChatTurn {
            role: ChatRole::User,
            content: "Hello 世界".to_owned(),
            reasoning: String::new(),
            stats: None,
            streaming: false,
        });
        app.push_turn_for_test(ChatTurn {
            role: ChatRole::Assistant,
            content: "# Answer\n\n```rust\nfn main() {}\n```".to_owned(),
            reasoning: "thinking step".to_owned(),
            stats: Some(TurnStats {
                ttft_ms: Some(168.0),
                decode_tok_s: Some(155.8),
                completion_tokens: 42,
                cached_tokens: 16,
                cancelled: false,
            }),
            streaming: false,
        });

        // Wide layout with inspector expanded.
        let mut wide = Terminal::new(TestBackend::new(120, 36)).unwrap();
        wide.draw(|f| draw_ui(f, &mut app)).unwrap();
        let wide_buf = wide.backend().buffer();
        let top_row: String = (0..120)
            .map(|x| wide_buf[(x, 0)].symbol())
            .collect::<String>();
        assert!(top_row.contains("XeDeek"));
        assert!(top_row.contains("qwen4-35b-a3b"));
        assert!(top_row.contains("155.8 tok/s"));

        // Narrow terminal collapses inspector gracefully without panicking.
        let mut narrow = Terminal::new(TestBackend::new(60, 20)).unwrap();
        narrow.draw(|f| draw_ui(f, &mut app)).unwrap();

        // Models tab + modals render cleanly without panicking.
        app.set_tab_for_test(InspectorTab::Models);
        wide.draw(|f| draw_ui(f, &mut app)).unwrap();
        app.set_modal_for_test(ModalState::Help);
        wide.draw(|f| draw_ui(f, &mut app)).unwrap();
        app.set_modal_for_test(ModalState::ConfirmRemove {
            model_id: "qwen4-35b-a3b".to_owned(),
        });
        wide.draw(|f| draw_ui(f, &mut app)).unwrap();
        app.set_modal_for_test(ModalState::Logs { scroll: 0 });
        wide.draw(|f| draw_ui(f, &mut app)).unwrap();
    }
}
