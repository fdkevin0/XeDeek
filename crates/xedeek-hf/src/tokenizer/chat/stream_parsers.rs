//! Shared streaming delimiter scanning with partial-tag holdback.

pub(super) fn first_tag<'a>(s: &str, tags: &[&'a str]) -> Option<(usize, &'a str)> {
    tags.iter()
        .filter_map(|&tag| s.find(tag).map(|pos| (pos, tag)))
        .min_by_key(|&(pos, _)| pos)
}

/// Emit up to the earliest tag. Keep any suffix that can still become a tag.
pub(super) fn drain_until_tag<'a>(
    buf: &mut String,
    tags: &[&'a str],
    flush: bool,
    emit: impl FnOnce(&str),
) -> Option<&'a str> {
    if let Some((pos, tag)) = first_tag(buf, tags) {
        emit(&buf[..pos]);
        buf.drain(..pos + tag.len());
        return Some(tag);
    }
    let mut safe = buf.len();
    if !flush {
        for tag in tags {
            let max = buf.len().min(tag.len().saturating_sub(1));
            let partial = (1..=max)
                .rev()
                .find(|&len| buf.as_bytes().ends_with(&tag.as_bytes()[..len]));
            if let Some(len) = partial {
                safe = safe.min(buf.len() - len);
            }
        }
    }
    emit(&buf[..safe]);
    buf.drain(..safe);
    None
}
