//! UI language (Japanese / English). Every user-visible string is written in place as a pair:
//! `tr("日本語", "English")`, or `trf!("書式 {}", "format {}", args)` for format strings.

use std::sync::atomic::{AtomicBool, Ordering};

static EN: AtomicBool = AtomicBool::new(false);

/// Switch the UI language (true = English).
pub fn set_english(on: bool) {
    EN.store(on, Ordering::Relaxed);
}

pub fn english() -> bool {
    EN.load(Ordering::Relaxed)
}

/// The string of the current language.
pub fn tr(ja: &'static str, en: &'static str) -> &'static str {
    if english() { en } else { ja }
}

/// Error text of a cancelled job (recognised by [`is_cancelled`] in either language).
pub fn cancelled() -> String {
    tr("中止しました", "Cancelled").to_string()
}

pub fn is_cancelled(e: &str) -> bool {
    e.contains("中止") || e.contains("Cancelled")
}

/// `format!` with a Japanese and an English format string (same arguments, same order).
#[macro_export]
macro_rules! trf {
    ($ja:literal, $en:literal $(, $arg:expr)* $(,)?) => {
        if $crate::i18n::english() { format!($en $(, $arg)*) } else { format!($ja $(, $arg)*) }
    };
}

#[cfg(test)]
mod tests {
    #[test]
    fn trf_captures_names() {
        let n = 3;
        super::set_english(true);
        assert_eq!(crate::trf!("{n}枚", "{n} frames"), "3 frames");
        super::set_english(false);
        assert_eq!(crate::trf!("{n}枚", "{n} frames"), "3枚");
        assert_eq!(super::tr("あ", "a"), "あ");
    }
}
