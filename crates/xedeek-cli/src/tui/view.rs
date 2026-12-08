//! Responsive `ratatui` presentation layer for `xedeek tui`.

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

fn bordered_block(title: impl Into<String>, color: Color) -> Block<'static> {
    Block::default()
        .title(title.into())
        .borders(Borders::ALL)
        .border_style(Style::default().fg(color))
}

fn list_row_style(selected: bool) -> Style {
    if selected {
        Style::default()
            .bg(Color::Rgb(38, 60, 82))
            .fg(Color::White)
            .add_modifier(Modifier::BOLD)
    } else {
        Style::default().fg(Color::Gray)
    }
}

fn modal_box(
    frame: &mut Frame<'_>,
    area: Rect,
    w: u16,
    h: u16,
    title: impl Into<String>,
    color: Color,
) -> (Rect, Block<'static>) {
    let popup = centered_rect(w, h, area);
    frame.render_widget(Clear, popup);
    (popup, bordered_block(title, color))
}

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
        let bounds = if snap.inspector_open && area.width >= MIN_SPLIT_WIDTH {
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
    let t = snap.telemetry;
    let bg = Color::Rgb(24, 28, 36);
    let st = |fg: Color| Style::default().fg(fg).bg(bg);
    let sep = Span::styled(" │ ", st(Color::DarkGray));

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

    let spec_str = match (t.active_model.is_some(), t.spec_enabled) {
        (false, _) => "—",
        (true, true) => "on",
        (true, false) => "off",
    };
    let tok_s_str = t
        .live_tok_s
        .map_or_else(|| "—".to_owned(), |v| format!("{v:.1} tok/s"));
    let ttft_str = t
        .last_ttft_ms
        .map_or_else(|| "—".to_owned(), |v| format!("{v:.0} ms"));

    let spans = vec![
        Span::styled(
            format!(" XeDeek v{}", env!("CARGO_PKG_VERSION")),
            st(Color::Cyan).add_modifier(Modifier::BOLD),
        ),
        sep.clone(),
        Span::styled(
            format!("{dot} "),
            st(dot_color).add_modifier(Modifier::BOLD),
        ),
        Span::styled(model_text, st(Color::White).add_modifier(Modifier::BOLD)),
        sep.clone(),
        Span::styled("VRAM ", st(Color::DarkGray)),
        Span::styled(
            format_vram_compact(t.vram_used_bytes, t.vram_cap_bytes),
            st(Color::White),
        ),
        sep.clone(),
        Span::styled("SPEC ", st(Color::DarkGray)),
        Span::styled(
            spec_str,
            st(if t.spec_enabled {
                Color::LightGreen
            } else {
                Color::Gray
            }),
        ),
        sep.clone(),
        Span::styled(tok_s_str, st(Color::LightCyan)),
        sep,
        Span::styled("TTFT ", st(Color::DarkGray)),
        Span::styled(ttft_str, st(Color::White)),
    ];
    frame.render_widget(
        Paragraph::new(Line::from(spans)).style(Style::default().bg(bg)),
        area,
    );
}

fn render_chat_column(
    frame: &mut Frame<'_>,
    area: Rect,
    snap: &ViewSnapshot<'_>,
) -> (usize, usize) {
    let input_lines =
        snap.input_text.lines().count().max(1) + usize::from(snap.input_text.ends_with('\n'));
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Min(4),
            Constraint::Length((input_lines.clamp(1, 5) as u16) + 2),
        ])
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
    let color = if snap.focus == FocusPane::ChatHistory {
        ACCENT_ACTIVE
    } else {
        ACCENT_IDLE
    };
    let title = format!(
        " Chat · {}{} ",
        if snap.show_thinking {
            "think:on"
        } else {
            "think:collapsed"
        },
        if snap.auto_scroll {
            ""
        } else {
            " [scroll locked — G / PgDn]"
        }
    );
    let block = bordered_block(title, color);
    let inner = block.inner(area);

    let mut lines: Vec<Line<'static>> = Vec::new();
    if snap.turns.is_empty() {
        lines.extend([
            Line::raw(""),
            Line::from(vec![
                Span::raw("  "),
                Span::styled(
                    "Type a prompt below and press Enter to stream.",
                    Style::default().fg(Color::Gray),
                ),
            ]),
            Line::from(vec![
                Span::raw("  "),
                Span::styled(
                    "Shift+Enter / Alt+Enter for newline · Tab inspector · Ctrl+M models · /help",
                    Style::default().fg(Color::DarkGray),
                ),
            ]),
        ]);
    } else {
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
                }
                ChatRole::Assistant => {
                    lines.push(Line::from(Span::styled(
                        if turn.streaming {
                            "▸ Assistant (streaming…)"
                        } else {
                            "▸ Assistant"
                        },
                        Style::default()
                            .fg(Color::LightGreen)
                            .add_modifier(Modifier::BOLD),
                    )));
                    if !turn.reasoning.is_empty() {
                        lines.extend(render_think_section(
                            &turn.reasoning,
                            snap.show_thinking,
                            turn.streaming && turn.content.is_empty(),
                        ));
                    }
                    for seg in split_think_blocks(&turn.content) {
                        match seg {
                            TextSegment::Think(t) => lines.extend(render_think_section(
                                &t,
                                snap.show_thinking,
                                turn.streaming,
                            )),
                            TextSegment::Answer(a) => lines.extend(render_markdown(&a)),
                        }
                    }
                    if let Some(ref st) = turn.stats {
                        let mut parts = Vec::new();
                        if let Some(v) = st.decode_tok_s {
                            parts.push(format!("{v:.1} tok/s"));
                        }
                        if st.completion_tokens > 0 {
                            parts.push(format!("{} tok", st.completion_tokens));
                        }
                        if let Some(v) = st.ttft_ms {
                            parts.push(format!("TTFT {v:.0} ms"));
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
                }
                ChatRole::System => {
                    lines.push(Line::from(Span::styled(
                        format!("  [system] {}", turn.content),
                        Style::default().fg(Color::Yellow),
                    )));
                }
            }
            lines.push(Line::raw(""));
        }
    }

    let wrap_width = usize::from(inner.width.max(1));
    let wrapped_total: usize = lines
        .iter()
        .map(|l| l.width().max(1).div_ceil(wrap_width))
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
    let title = if snap.streaming {
        " Prompt (Esc to cancel stream) "
    } else {
        " Prompt (Enter send · Shift+Enter newline) "
    };
    let block = bordered_block(title, if focused { ACCENT_ACTIVE } else { ACCENT_IDLE });
    let inner = block.inner(area);

    let para = if snap.input_text.is_empty() {
        Paragraph::new(Line::from(Span::styled(
            "Ask anything, or /help, /model, /temp, /think, /save...",
            Style::default().fg(Color::DarkGray),
        )))
        .block(block)
    } else {
        Paragraph::new(snap.input_text)
            .block(block)
            .wrap(Wrap { trim: false })
    };
    frame.render_widget(para, area);

    if focused && inner.width > 0 && inner.height > 0 {
        let (row, line_prefix) = snap.input_cursor;
        let cx = inner.x
            + (UnicodeWidthStr::width(line_prefix).min(usize::from(inner.width.saturating_sub(1)))
                as u16);
        let cy = inner.y + (row.min(usize::from(inner.height.saturating_sub(1))) as u16);
        frame.set_cursor_position((cx, cy));
    }
}

fn render_inspector(frame: &mut Frame<'_>, area: Rect, snap: &ViewSnapshot<'_>) {
    let focused = snap.focus == FocusPane::Inspector;
    let dirty = if snap.engine_dirty { " *" } else { "" };
    let title = match snap.inspector_tab {
        InspectorTab::Params => format!(" [1] Params{dirty} │ 2 Models "),
        InspectorTab::Models => format!(" 1 Params{dirty} │ [2] Models "),
    };
    let block = bordered_block(title, if focused { ACCENT_ACTIVE } else { ACCENT_IDLE });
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
            let fam_tag = snap.model_family.map_or("models.json", |f| f.as_str());
            items.push(ListItem::new(Line::from(Span::styled(
                format!("─ Engine ({fam_tag})"),
                Style::default()
                    .fg(Color::Yellow)
                    .add_modifier(Modifier::BOLD),
            ))));
        }
        let selected = focused && idx == snap.param_selected;
        let row_style = list_row_style(selected);
        let val_color = if *dirty {
            Color::LightYellow
        } else if field.is_engine() {
            Color::LightGreen
        } else {
            Color::LightCyan
        };
        let mark = if *dirty { "*" } else { " " };
        items.push(ListItem::new(Line::from(vec![
            Span::styled(format!("{mark}{:<18} ", field.label()), row_style),
            Span::styled(val.clone(), row_style.fg(val_color)),
        ])));
    }

    frame.render_widget(List::new(items), list_area);
    let hint = if snap.engine_dirty {
        "←/→ step · Enter edit · s save\nr save+reload (* unsaved)"
    } else {
        "←/→ step · Enter edit\ns save · r save+reload"
    };
    frame.render_widget(
        Paragraph::new(hint).style(Style::default().fg(Color::DarkGray)),
        footer_area,
    );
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
                let row_style = list_row_style(focused && idx == snap.model_selected);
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
                    Span::styled(if m.active { "●" } else { "○" }, row_style.fg(dot_color)),
                    Span::styled(
                        if m.is_default { "★" } else { " " },
                        row_style.fg(Color::Yellow),
                    ),
                    Span::styled(format!("{} ", m.id), row_style.fg(Color::White)),
                    Span::styled(
                        format!(
                            "[{} {}]",
                            if m.local_ready { "✓" } else { "✗" },
                            m.arch_label
                        ),
                        row_style.fg(disk_color),
                    ),
                ]))
            })
            .collect()
    };

    frame.render_widget(List::new(items), list_area);
    frame.render_widget(
        Paragraph::new("Enter use · d default\np pull · x unregister")
            .style(Style::default().fg(Color::DarkGray)),
        footer_area,
    );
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
    let dim = Style::default().fg(Color::DarkGray);
    match snap.modal {
        ModalState::None => {}
        ModalState::EditParam {
            field,
            value,
            cursor,
        } => {
            let (popup, block) = modal_box(
                frame,
                area,
                64,
                7,
                format!(" Edit {} ", field.label()),
                Color::Cyan,
            );
            let inner = block.inner(popup);
            let lines = vec![
                Line::from(Span::styled(field.hint(), dim)),
                Line::raw(""),
                Line::from(Span::styled(
                    value.as_str(),
                    Style::default()
                        .fg(Color::White)
                        .add_modifier(Modifier::BOLD),
                )),
                Line::raw(""),
                Line::from(Span::styled("Enter apply · Esc cancel", dim)),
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
            let (popup, block) =
                modal_box(frame, area, 68, 9, " Pull HuggingFace Model ", Color::Cyan);
            let inner = block.inner(popup);
            let field_style = |active: bool| {
                if active {
                    Style::default()
                        .fg(Color::LightCyan)
                        .add_modifier(Modifier::BOLD)
                } else {
                    Style::default().fg(Color::Gray)
                }
            };
            let lines = vec![
                Line::from(vec![
                    Span::styled("Repo ID : ", field_style(*active_field == 0)),
                    Span::styled(repo_id.as_str(), Style::default().fg(Color::White)),
                ]),
                Line::raw(""),
                Line::from(vec![
                    Span::styled("Alias   : ", field_style(*active_field == 1)),
                    Span::styled(
                        if alias.is_empty() {
                            "(auto from repo basename)"
                        } else {
                            alias.as_str()
                        },
                        if alias.is_empty() {
                            dim
                        } else {
                            Style::default().fg(Color::White)
                        },
                    ),
                ]),
                Line::raw(""),
                Line::from(Span::styled(
                    "Tab switch field · Enter start pull · Esc cancel",
                    dim,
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
            let (popup, block) = modal_box(frame, area, 64, 7, " Unregister Model ", Color::Yellow);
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
                Line::from(Span::styled("Press y to confirm · n / Esc to cancel", dim)),
            ];
            frame.render_widget(Paragraph::new(lines).block(block), popup);
        }
        ModalState::Logs { scroll } => {
            let logs = snap.logs;
            let (popup, block) = modal_box(
                frame,
                area,
                area.width.saturating_sub(6).min(110),
                22,
                format!(" TUI Logs ({}) · j/k scroll · Esc/L close ", logs.len()),
                Color::Cyan,
            );
            let visible_rows = usize::from(popup.height.saturating_sub(2));
            let skip = logs
                .len()
                .saturating_sub(visible_rows)
                .saturating_sub(*scroll);
            let lines: Vec<Line<'static>> = if logs.is_empty() {
                vec![Line::from(Span::styled("No log entries yet.", dim))]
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
            let (popup, block) = modal_box(
                frame,
                area,
                74,
                18,
                " XeDeek TUI Shortcuts & Slash Commands ",
                Color::Cyan,
            );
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
                Line::from(Span::styled("  Press Esc or Enter to close", dim)),
            ];
            frame.render_widget(Paragraph::new(help_lines).block(block), popup);
        }
    }
}

fn centered_rect(width: u16, height: u16, area: Rect) -> Rect {
    let w = width.min(area.width.saturating_sub(2)).max(1);
    let h = height.min(area.height.saturating_sub(2)).max(1);
    Rect::new(
        area.x + (area.width.saturating_sub(w)) / 2,
        area.y + (area.height.saturating_sub(h)) / 2,
        w,
        h,
    )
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

        let mut wide = Terminal::new(TestBackend::new(120, 36)).unwrap();
        wide.draw(|f| draw_ui(f, &mut app)).unwrap();
        let wide_buf = wide.backend().buffer();
        let top_row: String = (0..120).map(|x| wide_buf[(x, 0)].symbol()).collect();
        assert!(top_row.contains("XeDeek"));
        assert!(top_row.contains("qwen4-35b-a3b"));
        assert!(top_row.contains("155.8 tok/s"));

        let mut narrow = Terminal::new(TestBackend::new(60, 20)).unwrap();
        narrow.draw(|f| draw_ui(f, &mut app)).unwrap();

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
