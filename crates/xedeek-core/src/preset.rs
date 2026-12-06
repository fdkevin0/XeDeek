//! Model architecture classification and lexical path normalization.

use std::path::{Component, Path, PathBuf};

/// Architecture family used for model dispatch and speculative defaults.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TargetModelKind {
    /// Standard dense Qwen3 / Qwen3.8 model.
    Dense,
    /// Qwen3-30B-A3B hybrid CPU/GPU MoE.
    HybridMoe,
    /// Qwen3.8-Flash-Next 180B hybrid GDN + QSA 512-expert MoE.
    FlashNextMoe,
    /// Inkling-2-Mini looped MoE + SWA.
    Inkling,
}

/// Lexically normalizes `.` and `..` components without touching the filesystem.
#[must_use]
pub fn lexically_normalize(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                if matches!(out.components().next_back(), Some(Component::Normal(_))) {
                    out.pop();
                } else if !out.has_root() {
                    out.push(comp);
                }
            }
            other => out.push(other),
        }
    }
    if out.as_os_str().is_empty() {
        PathBuf::from(".")
    } else {
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lexically_normalize_preserves_leading_parent_dirs() {
        assert_eq!(
            lexically_normalize(Path::new("../../foo")),
            PathBuf::from("../../foo")
        );
        assert_eq!(
            lexically_normalize(Path::new("a/../../b")),
            PathBuf::from("../b")
        );
        assert_eq!(
            lexically_normalize(Path::new("/../foo/./bar/..")),
            PathBuf::from("/foo")
        );
    }
}
