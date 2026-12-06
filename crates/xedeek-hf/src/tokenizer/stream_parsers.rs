//! Streaming `<think>...</think>` parser with partial-tag holdback.

const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";

pub(crate) fn partial_tag_suffix_len(s: &str, tag: &str) -> usize {
    let max_k = s.len().min(tag.len().saturating_sub(1));
    let s_bytes = s.as_bytes();
    let t_bytes = tag.as_bytes();
    for k in (1..=max_k).rev() {
        if s_bytes[s_bytes.len() - k..] == t_bytes[..k] {
            return k;
        }
    }
    0
}

/// Output chunk produced by [`ThinkStreamParser`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ThinkOutput {
    /// Assistant content outside `<think>...</think>`.
    pub content: String,
    /// Assistant reasoning content inside `<think>...</think>`.
    pub reasoning: String,
}

/// Streaming parser separating `<think>...</think>` reasoning from content.
///
/// Strips a single leading newline immediately after `<think>` and leading
/// `\r`/`\n` characters immediately after `</think>` so streamed `delta.content`
/// never begins with `"\n\n"`.
///
/// # Example
///
/// ```
/// use xedeek_hf::tokenizer::ThinkStreamParser;
///
/// let mut p = ThinkStreamParser::new(true);
/// let a = p.push("step 1\n</thi");
/// assert_eq!(a.reasoning, "step 1\n");
/// assert_eq!(a.content, "");
/// let b = p.push("nk>\n\nAnswer");
/// assert_eq!(b.content, "Answer");
/// ```
#[derive(Debug, Clone)]
pub struct ThinkStreamParser {
    in_think: bool,
    strip_leading_nl_content: bool,
    strip_one_nl_reasoning: bool,
    buf: String,
}

impl ThinkStreamParser {
    /// Creates a new parser, optionally starting inside an open `<think>` block.
    #[must_use]
    pub const fn new(initially_in_think: bool) -> Self {
        Self {
            in_think: initially_in_think,
            strip_leading_nl_content: false,
            strip_one_nl_reasoning: false,
            buf: String::new(),
        }
    }

    /// Feeds incremental decoded text into the parser and returns ready output.
    #[must_use]
    pub fn push(&mut self, text: &str) -> ThinkOutput {
        let mut out = ThinkOutput::default();
        self.buf.push_str(text);
        self.drain(&mut out, false);
        out
    }

    /// Flushes any buffered partial tags at end-of-stream.
    #[must_use]
    pub fn flush(&mut self) -> ThinkOutput {
        let mut out = ThinkOutput::default();
        self.drain(&mut out, true);
        out
    }

    fn drain(&mut self, out: &mut ThinkOutput, flush: bool) {
        while !self.buf.is_empty() {
            if !self.in_think && self.strip_leading_nl_content {
                let skip = self
                    .buf
                    .bytes()
                    .take_while(|&b| b == b'\r' || b == b'\n')
                    .count();
                if skip > 0 {
                    self.buf.drain(..skip);
                }
                if self.buf.is_empty() {
                    break;
                }
                self.strip_leading_nl_content = false;
            }
            if self.in_think && self.strip_one_nl_reasoning {
                let bytes = self.buf.as_bytes();
                if bytes[0] == b'\r' {
                    if bytes.len() == 1 && !flush {
                        break;
                    }
                    let drop_n = if bytes.get(1) == Some(&b'\n') { 2 } else { 1 };
                    self.buf.drain(..drop_n);
                } else if bytes[0] == b'\n' {
                    self.buf.drain(..1);
                }
                self.strip_one_nl_reasoning = false;
                if self.buf.is_empty() {
                    break;
                }
            }

            let tag = if self.in_think {
                THINK_CLOSE
            } else {
                THINK_OPEN
            };
            if let Some(pos) = self.buf.find(tag) {
                if pos > 0 {
                    let dst = if self.in_think {
                        &mut out.reasoning
                    } else {
                        &mut out.content
                    };
                    dst.push_str(&self.buf[..pos]);
                }
                self.buf.drain(..pos + tag.len());
                if self.in_think {
                    self.in_think = false;
                    self.strip_leading_nl_content = true;
                } else {
                    self.in_think = true;
                    self.strip_one_nl_reasoning = true;
                }
                continue;
            }

            if flush {
                let dst = if self.in_think {
                    &mut out.reasoning
                } else {
                    &mut out.content
                };
                dst.push_str(&self.buf);
                self.buf.clear();
                break;
            }

            let hold = partial_tag_suffix_len(&self.buf, tag);
            let safe = self.buf.len() - hold;
            if safe > 0 {
                let dst = if self.in_think {
                    &mut out.reasoning
                } else {
                    &mut out.content
                };
                dst.push_str(&self.buf[..safe]);
                self.buf.drain(..safe);
            }
            break;
        }
    }
}
