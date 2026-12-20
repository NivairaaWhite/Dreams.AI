//! Small text helpers that follow Python's definitions (the original code leans on `str.strip`, `splitlines` and character-based slicing).

/// Python's whitespace for str: Unicode White_Space plus the ASCII separators U+001C..U+001F.
pub fn is_py_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

pub fn py_strip(s: &str) -> &str {
    s.trim_matches(is_py_space)
}

/// `str.splitlines()`: splits on \n, \r\n, \r, \v, \f, \x1c-\x1e, \x85, \u2028, \u2029 and has no trailing empty line.
pub fn py_splitlines(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut it = s.char_indices().peekable();
    while let Some((i, c)) = it.next() {
        let is_break = matches!(
            c,
            '\n' | '\r'
                | '\u{0b}'
                | '\u{0c}'
                | '\u{1c}'
                | '\u{1d}'
                | '\u{1e}'
                | '\u{85}'
                | '\u{2028}'
                | '\u{2029}'
        );
        if is_break {
            out.push(&s[start..i]);
            let mut next = i + c.len_utf8();
            if c == '\r' {
                if let Some(&(_, '\n')) = it.peek() {
                    it.next();
                    next += 1;
                }
            }
            start = next;
        }
    }
    if start < s.len() {
        out.push(&s[start..]);
    }
    out
}

/// The first `n` characters (not bytes).
pub fn take_chars(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

/// `s[:n]` + a note saying how much was cut, Python-style (character counts).
pub fn cut_with_note(s: &str, limit: usize, note: impl Fn(usize) -> String) -> String {
    let total = s.chars().count();
    if total <= limit {
        s.to_string()
    } else {
        format!("{}{}", take_chars(s, limit), note(total - limit))
    }
}

pub fn now_secs() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splitlines_matches_python() {
        assert_eq!(py_splitlines("a\nb\r\nc\rd"), vec!["a", "b", "c", "d"]);
        assert_eq!(py_splitlines("a\n"), vec!["a"]);
        assert_eq!(py_splitlines("a\n\nb"), vec!["a", "", "b"]);
        assert_eq!(py_splitlines(""), Vec::<&str>::new());
        assert_eq!(py_splitlines("x\u{2028}y"), vec!["x", "y"]);
    }

    #[test]
    fn strip_and_cut() {
        assert_eq!(py_strip(" \t hi\n"), "hi");
        assert_eq!(cut_with_note("abcdef", 3, |n| format!("..{n}")), "abc..3");
        assert_eq!(cut_with_note("abc", 3, |n| format!("..{n}")), "abc");
    }
}
