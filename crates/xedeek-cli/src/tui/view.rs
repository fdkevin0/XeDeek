//! Minimal `ratatui` renderer for `xedeek tui`: status bar, streaming chat, input box, logs.

use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Clear, Paragraph, Wrap};
use ratatui::Frame;
use unicode_width::UnicodeWidthStr;

use super::state::{AppState, ChatRole};

impl AppState {
    pub(super) fn draw_ui(&mut self, frame: &mut Frame<'_>) {
        let area = frame.area();
        let input_lines = self.input.text().lines().count().clamp(1, 5) as u16;
        let chunks = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Length(1),
                Constraint::Min(4),
                Constraint::Length(input_lines + 2),
                Constraint::Length(1),
            ])
            .split(area);

        self.draw_status_bar(frame, chunks[0]);
        self.draw_chat_history(frame, chunks[1]);
        self.draw_input(frame, chunks[2]);
        self.draw_footer(frame, chunks[3]);

        if self.show_logs {
            self.draw_logs_overlay(frame, area);
        }
    }

    fn draw_status_bar(&self, frame: &mut Frame<'_>, area: Rect) {
        let t = &self.telemetry;
        let state_label = if t.connected {
            if t.daemon_state.is_empty() {
                "online"
            } else {
                &t.daemon_state
            }
        } else {
            "offline"
        };
        let state_color = if t.connected {
            Color::Green
        } else {
            Color::Red
        };
        let mut spans = vec![
            Span::styled(
                " XeDeek ",
                Style::default()
                    .fg(Color::Black)
                    .bg(Color::Cyan)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::raw(format!(" {} ", self.active_model_label())),
            Span::styled(format!("[{state_label}]"), Style::default().fg(state_color)),
            Span::raw(format!(
                " | VRAM {}",
                fmt_vram(t.vram_used_bytes, t.vram_cap_bytes)
            )),
        ];
        if let Some(tok_s) = t.live_tok_s {
            spans.push(Span::raw(format!(" | {tok_s:.1} tok/s")));
        }
        if let Some(ttft) = t.last_ttft_ms {
            spans.push(Span::raw(format!(" | TTFT {ttft:.0}ms")));
        }
        if t.spec_enabled {
            spans.push(Span::styled(" | SPEC", Style::default().fg(Color::Yellow)));
        }
        frame.render_widget(
            Paragraph::new(Line::from(spans)).style(Style::default().bg(Color::DarkGray)),
            area,
        );
    }

    fn draw_chat_history(&mut self, frame: &mut Frame<'_>, area: Rect) {
        let mut lines: Vec<Line<'static>> = Vec::new();
        if self.turns.is_empty() {
            lines.push(Line::styled(
                format!(
                    "Connected target: {} — type a message and press Enter.",
                    self.base_url
                ),
                Style::default().fg(Color::DarkGray),
            ));
        }
        for turn in &self.turns {
            let (label, color) = match turn.role {
                ChatRole::User => ("You", Color::Cyan),
                ChatRole::Assistant => ("Assistant", Color::Green),
            };
            lines.push(Line::styled(
                format!("── {label} ──"),
                Style::default().fg(color).add_modifier(Modifier::BOLD),
            ));
            if self.enable_thinking && !turn.reasoning.is_empty() {
                for l in turn.reasoning.lines() {
                    lines.push(Line::styled(
                        format!("  {l}"),
                        Style::default().fg(Color::DarkGray),
                    ));
                }
            }
            for l in turn.content.lines() {
                lines.push(Line::raw(l.to_owned()));
            }
            if turn.streaming {
                lines.push(Line::styled("▍", Style::default().fg(Color::Cyan)));
            } else if let Some(ref s) = turn.stats {
                let mut parts = vec![format!("{} tok", s.completion_tokens)];
                if let Some(v) = s.decode_tok_s {
                    parts.push(format!("{v:.1} tok/s"));
                }
                if let Some(v) = s.ttft_ms {
                    parts.push(format!("TTFT {v:.0}ms"));
                }
                if s.cached_tokens > 0 {
                    parts.push(format!("{} cached", s.cached_tokens));
                }
                if s.cancelled {
                    parts.push("cancelled".to_owned());
                }
                lines.push(Line::styled(
                    format!("  [{}]", parts.join(" · ")),
                    Style::default().fg(Color::DarkGray),
                ));
            }
            lines.push(Line::raw(""));
        }

        let inner_h = area.height.saturating_sub(2) as usize;
        self.sync_scroll_bounds(lines.len(), inner_h);
        let widget = Paragraph::new(lines)
            .block(Block::default().borders(Borders::ALL).title(" Chat "))
            .wrap(Wrap { trim: false })
            .scroll((self.scroll_offset.min(u16::MAX as usize) as u16, 0));
        frame.render_widget(widget, area);
    }

    fn draw_input(&self, frame: &mut Frame<'_>, area: Rect) {
        let title = if self.streaming {
            " Input (streaming — Esc to cancel) "
        } else {
            " Input (Enter send · Shift+Enter newline · /clear /think /model) "
        };
        let widget = Paragraph::new(self.input.text())
            .block(Block::default().borders(Borders::ALL).title(title))
            .wrap(Wrap { trim: false });
        frame.render_widget(widget, area);

        if !self.show_logs {
            let (row, prefix) = self.input.cursor_row_and_prefix();
            let x = area
                .x
                .saturating_add(1)
                .saturating_add(prefix.width() as u16)
                .min(area.right().saturating_sub(2));
            let y = area
                .y
                .saturating_add(1)
                .saturating_add(row as u16)
                .min(area.bottom().saturating_sub(2));
            frame.set_cursor_position((x, y));
        }
    }

    fn draw_footer(&self, frame: &mut Frame<'_>, area: Rect) {
        let text = self
            .status
            .as_deref()
            .unwrap_or("Esc cancel · PgUp/PgDn scroll · Ctrl+L logs · Ctrl+C/Ctrl+Q quit");
        frame.render_widget(
            Paragraph::new(text).style(Style::default().fg(Color::DarkGray)),
            area,
        );
    }

    fn draw_logs_overlay(&self, frame: &mut Frame<'_>, area: Rect) {
        let popup = Rect {
            x: area.x + area.width / 10,
            y: area.y + area.height / 10,
            width: area.width * 8 / 10,
            height: area.height * 8 / 10,
        };
        let lines: Vec<Line<'_>> = self.logs.iter().map(|s| Line::raw(s.as_str())).collect();
        frame.render_widget(Clear, popup);
        frame.render_widget(
            Paragraph::new(lines)
                .block(
                    Block::default()
                        .borders(Borders::ALL)
                        .title(" Logs (Esc / Ctrl+L to close) "),
                )
                .wrap(Wrap { trim: false }),
            popup,
        );
    }
}

fn fmt_vram(used: u64, cap: u64) -> String {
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

    use super::*;
    use crate::tui::state::{ChatTurn, TelemetrySnapshot, TuiEvent, TurnStats};

    #[test]
    fn renders_cleanly_across_wide_and_narrow_terminals() {
        let mut app = AppState::new("http://127.0.0.1:8080".to_owned(), None);
        let _ = app.update(TuiEvent::Telemetry(TelemetrySnapshot {
            connected: true,
            daemon_state: "ready".to_owned(),
            active_model: Some("qwen4-35b-a3b".to_owned()),
            vram_used_bytes: 15 * 1024 * 1024 * 1024,
            vram_cap_bytes: 16 * 1024 * 1024 * 1024,
            spec_enabled: true,
            live_tok_s: Some(155.8),
            last_ttft_ms: Some(168.0),
        }));
        app.turns.push(ChatTurn {
            role: ChatRole::User,
            content: "Hello 世界".to_owned(),
            reasoning: String::new(),
            stats: None,
            streaming: false,
        });
        app.turns.push(ChatTurn {
            role: ChatRole::Assistant,
            content: "Answer body".to_owned(),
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
        wide.draw(|f| app.draw_ui(f)).unwrap();
        let wide_buf = wide.backend().buffer();
        let top_row: String = (0..120).map(|x| wide_buf[(x, 0)].symbol()).collect();
        assert!(
            top_row.contains("XeDeek")
                && top_row.contains("qwen4-35b-a3b")
                && top_row.contains("155.8 tok/s")
        );

        let mut narrow = Terminal::new(TestBackend::new(60, 20)).unwrap();
        narrow.draw(|f| app.draw_ui(f)).unwrap();
        app.show_logs = true;
        wide.draw(|f| app.draw_ui(f)).unwrap();
    }
}
