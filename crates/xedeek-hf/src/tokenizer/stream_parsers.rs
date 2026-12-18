//! Shared streaming delimiter-scanning helpers with partial-tag holdback.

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

/// Finds the earliest matching tag in `tags`, returning `(byte_pos, tag_index, tag_len)`.
pub(crate) fn find_earliest_tag_idx(s: &str, tags: &[&str]) -> Option<(usize, usize, usize)> {
    tags.iter()
        .enumerate()
        .filter_map(|(idx, tag)| s.find(tag).map(|pos| (pos, idx, tag.len())))
        .min_by_key(|&(pos, _, _)| pos)
}

/// Emits text from `buf` up to the earliest tag in `tags` (consuming that tag and returning
/// `Some(tag_index)`), or emits the safe non-partial-tag prefix (or all of `buf` on `flush`)
/// and returns `None`.
pub(crate) fn drain_until_tag_idx(
    buf: &mut String,
    tags: &[&str],
    flush: bool,
    mut emit: impl FnMut(&str),
) -> Option<usize> {
    if let Some((pos, idx, tag_len)) = find_earliest_tag_idx(buf, tags) {
        if pos > 0 {
            emit(&buf[..pos]);
        }
        buf.drain(..pos + tag_len);
        return Some(idx);
    }
    let safe = if flush {
        buf.len()
    } else {
        let hold = tags
            .iter()
            .map(|tag| partial_tag_suffix_len(buf, tag))
            .max()
            .unwrap_or(0);
        buf.len() - hold
    };
    if safe > 0 {
        emit(&buf[..safe]);
        buf.drain(..safe);
    }
    None
}
