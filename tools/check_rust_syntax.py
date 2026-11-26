#!/usr/bin/env python3
"""A dependency-free structural check for the Rust sources: balanced (), [], {} with string, raw-string, char and comment awareness.

It is NOT a compiler. It exists because the code was written without one available: it catches truncated files, unbalanced delimiters,
unterminated strings and mis-closed raw strings, the failure modes of long hand-written files. `cargo check` is the real test.
"""
import pathlib, sys

PAIRS = {")": "(", "]": "[", "}": "{"}

def check(path: pathlib.Path):
    s = path.read_text(encoding="utf-8")
    i, n, line = 0, len(s), 1
    stack = []
    errs = []
    def err(msg): errs.append(f"{path}:{line}: {msg}")
    while i < n:
        c = s[i]
        if c == "\n": line += 1; i += 1; continue
        if s.startswith("//", i):
            j = s.find("\n", i); i = n if j < 0 else j; continue
        if s.startswith("/*", i):
            depth, i = 1, i + 2
            while i < n and depth:
                if s.startswith("/*", i): depth += 1; i += 2
                elif s.startswith("*/", i): depth -= 1; i += 2
                else:
                    if s[i] == "\n": line += 1
                    i += 1
            if depth: err("unterminated block comment")
            continue
        # raw strings: r"..", r#".."#, br#".."#
        if c in "rb" and (i == 0 or not (s[i-1].isalnum() or s[i-1] == "_")):
            j = i + (2 if s.startswith("br", i) else 1) if c == "b" or True else i
            k = i + 1 if c == "r" else (i + 2 if s.startswith("br", i) else -1)
            if k > 0:
                h = k
                while h < n and s[h] == "#": h += 1
                if h < n and s[h] == '"' and (c == "r" or s.startswith("br", i)):
                    hashes = h - k
                    end = '"' + "#" * hashes
                    j = s.find(end, h + 1)
                    if j < 0: err("unterminated raw string"); return errs
                    line += s.count("\n", i, j); i = j + len(end); continue
        if c == '"':
            i += 1
            while i < n and s[i] != '"':
                if s[i] == "\\": i += 1
                if i < n and s[i] == "\n": line += 1
                i += 1
            if i >= n: err("unterminated string"); return errs
            i += 1; continue
        if c == "'":
            # char literal ('x', '\n', '\u{..}') versus lifetime ('a)
            if i + 1 < n and s[i+1] == "\\":
                j = s.find("'", i + 3); i = (j + 1) if j > 0 else i + 1; continue
            if i + 2 < n and s[i+2] == "'" : i += 3; continue
            if i + 1 < n and ord(s[i+1]) > 127 and i + 2 < n and s[i+2] == "'": i += 3; continue
            i += 1; continue
        if c in "([{": stack.append((c, line))
        elif c in ")]}":
            if not stack: err(f"unmatched {c!r}"); return errs
            o, ol = stack.pop()
            if o != PAIRS[c]: err(f"{c!r} closes {o!r} opened on line {ol}"); return errs
        i += 1
    if stack: err(f"unclosed {stack[-1][0]!r} opened on line {stack[-1][1]}")
    return errs

if __name__ == "__main__":
    root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    files = sorted(p for p in root.rglob("*.rs") if "target" not in p.parts)
    bad = []
    for f in files: bad += check(f)
    print(f"checked {len(files)} Rust files")
    for b in bad: print("  ", b)
    sys.exit(1 if bad else 0)
