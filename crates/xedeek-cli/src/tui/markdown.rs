//! Lightweight `pulldown-cmark` Markdown & collapsible `<think>` renderer for `xedeek tui`.

use pulldown_cmark::{CodeBlockKind, Event, HeadingLevel, Options, Parser, Tag, TagEnd};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};

/// Segment produced when splitting raw assistant text around `<think>...</think>` blocks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum TextSegment {
    /// Model reasoning text inside `<think>...</think>` (or unclosed streaming `<think>`).
    Think(String),
    /// Standard assistant answer text outside `<think>` tags.
    Answer(String),
}

/// Splits raw text into alternating [`TextSegment::Think`] and [`TextSegment::Answer`] segments.
///
/// Handles multiple `<think>...</think>` blocks as well as unclosed `<think>` blocks during SSE
/// streaming without losing trailing characters.
pub(super) fn split_think_blocks(raw: &str) -> Vec<TextSegment> {
    const OPEN: &str = "<think>";
    const CLOSE: &str = "</think>";

    let mut segments = Vec::new();
    let mut rest = raw;

    while !rest.is_empty() {
        if let Some(open_idx) = rest.find(OPEN) {
            let before = &rest[..open_idx];
            if !before.trim().is_empty() {
                segments.push(TextSegment::Answer(before.to_owned()));
            }
            let after_open = &rest[open_idx + OPEN.len()..];
            if let Some(close_idx) = after_open.find(CLOSE) {
                let think = after_open[..close_idx].trim();
                if !think.is_empty() {
                    segments.push(TextSegment::Think(think.to_owned()));
                }
                rest = &after_open[close_idx + CLOSE.len()..];
            } else {
                let think = after_open.trim_start_matches('\n');
                if !think.is_empty() {
                    segments.push(TextSegment::Think(think.to_owned()));
                }
                break;
            }
        } else {
            let cleaned = rest.trim_start_matches('\n');
            if !cleaned.is_empty() {
                segments.push(TextSegment::Answer(cleaned.to_owned()));
            }
            break;
        }
    }
    segments
}

/// Renders a collapsible `<think>` reasoning section into styled terminal lines.
pub(super) fn render_think_section(
    think: &str,
    expanded: bool,
    streaming: bool,
) -> Vec<Line<'static>> {
    let trimmed = think.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let line_count = trimmed.lines().count().max(1);
    let header_style = Style::default()
        .fg(Color::DarkGray)
        .add_modifier(Modifier::ITALIC);
    let badge_style = Style::default()
        .fg(Color::Yellow)
        .add_modifier(Modifier::BOLD);

    let mut out = Vec::new();
    if expanded {
        let state_label = if streaming {
            "thinking..."
        } else {
            "press t / Ctrl+T to collapse"
        };
        out.push(Line::from(vec![
            Span::styled("  ▾ Thought ", badge_style),
            Span::styled(
                format!("({line_count} lines · {state_label})"),
                header_style,
            ),
        ]));
        let body_style = Style::default().fg(Color::DarkGray);
        for line in trimmed.lines() {
            out.push(Line::from(vec![
                Span::styled("    │ ", Style::default().fg(Color::DarkGray)),
                Span::styled(line.to_owned(), body_style),
            ]));
        }
    } else {
        let state_label = if streaming {
            format!("thinking… {line_count} lines · press t / Ctrl+T to expand")
        } else {
            format!("{line_count} lines · press t / Ctrl+T to expand")
        };
        out.push(Line::from(vec![
            Span::styled("  ▸ Thought ", badge_style),
            Span::styled(format!("({state_label})"), header_style),
        ]));
    }
    out
}

/// Renders Markdown into styled [`ratatui::text::Line`]s using `pulldown-cmark`.
pub(super) fn render_markdown(text: &str) -> Vec<Line<'static>> {
    let mut opts = Options::empty();
    opts.insert(Options::ENABLE_STRIKETHROUGH);
    opts.insert(Options::ENABLE_TABLES);

    let parser = Parser::new_ext(text, opts);
    let mut lines: Vec<Line<'static>> = Vec::new();
    let mut cur_spans: Vec<Span<'static>> = Vec::new();
    let mut style_stack: Vec<Style> = vec![Style::default().fg(Color::White)];
    let mut in_code_block = false;
    let mut code_buf = String::new();
    let mut code_lang = String::new();
    let mut list_stack: Vec<Option<u64>> = Vec::new();
    let mut quote_depth = 0usize;

    let flush_line =
        |lines: &mut Vec<Line<'static>>, cur_spans: &mut Vec<Span<'static>>, quote_depth: usize| {
            if cur_spans.is_empty() {
                return;
            }
            if quote_depth > 0 {
                let mut prefixed = Vec::with_capacity(cur_spans.len() + 1);
                prefixed.push(Span::styled(
                    format!("  {} ", "▎".repeat(quote_depth)),
                    Style::default().fg(Color::DarkGray),
                ));
                prefixed.append(cur_spans);
                lines.push(Line::from(prefixed));
            } else {
                let mut prefixed = Vec::with_capacity(cur_spans.len() + 1);
                prefixed.push(Span::raw("  "));
                prefixed.append(cur_spans);
                lines.push(Line::from(prefixed));
            }
        };

    for event in parser {
        match event {
            Event::Start(tag) => match tag {
                Tag::Heading { level, .. } => {
                    flush_line(&mut lines, &mut cur_spans, quote_depth);
                    let color = match level {
                        HeadingLevel::H1 => Color::Cyan,
                        HeadingLevel::H2 => Color::LightCyan,
                        _ => Color::Yellow,
                    };
                    let hashes = "#".repeat(level as usize);
                    cur_spans.push(Span::styled(
                        format!("{hashes} "),
                        Style::default().fg(color).add_modifier(Modifier::BOLD),
                    ));
                    style_stack.push(Style::default().fg(color).add_modifier(Modifier::BOLD));
                }
                Tag::Strong => {
                    let next = current_style(&style_stack).add_modifier(Modifier::BOLD);
                    style_stack.push(next);
                }
                Tag::Emphasis => {
                    let next = current_style(&style_stack).add_modifier(Modifier::ITALIC);
                    style_stack.push(next);
                }
                Tag::Strikethrough => {
                    let next = current_style(&style_stack).add_modifier(Modifier::CROSSED_OUT);
                    style_stack.push(next);
                }
                Tag::BlockQuote(_) => {
                    flush_line(&mut lines, &mut cur_spans, quote_depth);
                    quote_depth += 1;
                    let next = current_style(&style_stack)
                        .fg(Color::Gray)
                        .add_modifier(Modifier::ITALIC);
                    style_stack.push(next);
                }
                Tag::CodeBlock(kind) => {
                    flush_line(&mut lines, &mut cur_spans, quote_depth);
                    in_code_block = true;
                    code_buf.clear();
                    code_lang = match kind {
                        CodeBlockKind::Fenced(lang) => lang.trim().to_owned(),
                        CodeBlockKind::Indented => String::new(),
                    };
                }
                Tag::List(start) => {
                    flush_line(&mut lines, &mut cur_spans, quote_depth);
                    list_stack.push(start);
                }
                Tag::Item => {
                    flush_line(&mut lines, &mut cur_spans, quote_depth);
                    let indent = "  ".repeat(list_stack.len().saturating_sub(1));
                    let marker = match list_stack.last_mut() {
                        Some(Some(num)) => {
                            let cur = *num;
                            *num += 1;
                            format!("{indent}{cur}. ")
                        }
                        _ => format!("{indent}• "),
                    };
                    cur_spans.push(Span::styled(marker, Style::default().fg(Color::Cyan)));
                }
                Tag::TableCell if !cur_spans.is_empty() => {
                    cur_spans.push(Span::styled(" │ ", Style::default().fg(Color::DarkGray)));
                }
                _ => {}
            },
            Event::End(tag_end) => match tag_end {
                TagEnd::Heading(_) => {
                    style_stack.pop();
                    flush_line(&mut lines, &mut cur_spans, quote_depth);
                }
                TagEnd::Strong | TagEnd::Emphasis | TagEnd::Strikethrough => {
                    style_stack.pop();
                }
                TagEnd::BlockQuote(_) => {
                    flush_line(&mut lines, &mut cur_spans, quote_depth);
                    quote_depth = quote_depth.saturating_sub(1);
                    style_stack.pop();
                }
                TagEnd::CodeBlock => {
                    in_code_block = false;
                    let label = if code_lang.is_empty() {
                        "code".to_owned()
                    } else {
                        code_lang.clone()
                    };
                    lines.push(Line::from(vec![
                        Span::styled("  ┌─ ", Style::default().fg(Color::DarkGray)),
                        Span::styled(label, Style::default().fg(Color::Cyan)),
                    ]));
                    let code_style = Style::default().fg(Color::LightGreen);
                    let body = code_buf.trim_end_matches('\n');
                    if body.is_empty() {
                        lines.push(Line::from(Span::styled(
                            "  │ ",
                            Style::default().fg(Color::DarkGray),
                        )));
                    } else {
                        for code_line in body.lines() {
                            lines.push(Line::from(vec![
                                Span::styled("  │ ", Style::default().fg(Color::DarkGray)),
                                Span::styled(code_line.to_owned(), code_style),
                            ]));
                        }
                    }
                    lines.push(Line::from(Span::styled(
                        "  └─",
                        Style::default().fg(Color::DarkGray),
                    )));
                    code_buf.clear();
                    code_lang.clear();
                }
                TagEnd::List(_) => {
                    flush_line(&mut lines, &mut cur_spans, quote_depth);
                    list_stack.pop();
                }
                TagEnd::Item | TagEnd::TableRow | TagEnd::TableHead | TagEnd::Paragraph => {
                    flush_line(&mut lines, &mut cur_spans, quote_depth);
                }
                _ => {}
            },
            Event::Text(chunk) => {
                if in_code_block {
                    code_buf.push_str(&chunk);
                } else {
                    cur_spans.push(Span::styled(
                        chunk.into_string(),
                        current_style(&style_stack),
                    ));
                }
            }
            Event::Code(inline_code) => {
                cur_spans.push(Span::styled(
                    format!("`{inline_code}`"),
                    Style::default()
                        .fg(Color::LightYellow)
                        .bg(Color::Rgb(40, 44, 52)),
                ));
            }
            Event::SoftBreak | Event::HardBreak => {
                if in_code_block {
                    code_buf.push('\n');
                } else {
                    flush_line(&mut lines, &mut cur_spans, quote_depth);
                }
            }
            Event::Rule => {
                flush_line(&mut lines, &mut cur_spans, quote_depth);
                lines.push(Line::from(Span::styled(
                    "  ────────────────────────",
                    Style::default().fg(Color::DarkGray),
                )));
            }
            _ => {}
        }
    }

    flush_line(&mut lines, &mut cur_spans, quote_depth);
    lines
}

fn current_style(stack: &[Style]) -> Style {
    stack.last().copied().unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_think_blocks_handles_closed_unclosed_and_plain_text() {
        let closed = split_think_blocks("<think>step 1\nstep 2</think>\nFinal answer.");
        assert_eq!(
            closed,
            vec![
                TextSegment::Think("step 1\nstep 2".to_owned()),
                TextSegment::Answer("Final answer.".to_owned()),
            ]
        );

        let streaming = split_think_blocks("<think>partial reasoning");
        assert_eq!(
            streaming,
            vec![TextSegment::Think("partial reasoning".to_owned())]
        );

        let plain = split_think_blocks("Just a plain answer.");
        assert_eq!(
            plain,
            vec![TextSegment::Answer("Just a plain answer.".to_owned())]
        );
    }

    #[test]
    fn render_markdown_and_think_section_produce_expected_lines() {
        let md = "# Title\n\n- **Bold** and `code`\n\n```rust\nlet x = 1;\n```\n";
        let rendered = render_markdown(md);
        let text: Vec<String> = rendered
            .iter()
            .map(|l| {
                l.spans
                    .iter()
                    .map(|s| s.content.as_ref())
                    .collect::<String>()
            })
            .collect();
        assert!(text[0].contains("# Title"));
        assert!(text[1].contains("• Bold and `code`"));
        assert!(text[2].contains("rust"));
        assert!(text[3].contains("let x = 1;"));

        let collapsed = render_think_section("line 1\nline 2", false, false);
        assert_eq!(collapsed.len(), 1);
        let expanded = render_think_section("line 1\nline 2", true, false);
        assert_eq!(expanded.len(), 3);
    }
}
