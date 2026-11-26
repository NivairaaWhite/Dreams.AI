"""Python mirror of the hand-written Rust pre-tokenizer (crates/dreams-core/src/tokenizer.rs::pretokenize).

The original uses a regex with a lookahead. Rust's `regex` crate has none, so the Rust port is a scanner. This file is the same
control flow written in Python and fuzzed against the ORIGINAL regex, to prove the logic before it is trusted in Rust:

    python tools/pretok_mirror.py        # exits non-zero on the first disagreement
"""
import random
import re
import sys

ORIG = re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?[^\W\d_]+| ?\d+| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+""", re.UNICODE)


# classification: in Rust these are char methods; here they are Python's own so any mismatch is a LOGIC bug, not a Unicode-table one
def is_space(c): return c.isspace()
def is_word(c): return c.isalnum() or c == "_"
def is_digit(c): return c.isdecimal()
def is_letter(c): return is_word(c) and not is_digit(c) and c != "_"
def is_other(c): return (not is_space(c) and not is_word(c)) or c == "_"


def pretokenize(s):
    cs = list(s)
    n, i, out = len(cs), 0, []
    while i < n:
        c = cs[i]
        if c == "'":
            if i + 1 < n and cs[i + 1] in "sdmt":
                out.append("".join(cs[i:i + 2])); i += 2; continue
            if "".join(cs[i + 1:i + 3]) in ("ll", "ve", "re"):
                out.append("".join(cs[i:i + 3])); i += 3; continue
        j = i + 1 if c == " " else i
        matched = False
        if j < n:
            for pred in (is_letter, is_digit, is_other):
                if pred(cs[j]):
                    k = j
                    while k < n and pred(cs[k]):
                        k += 1
                    out.append("".join(cs[i:k])); i = k; matched = True
                    break
        if matched:
            continue
        # whitespace run
        k = i
        while k < n and is_space(cs[k]):
            k += 1
        # here cs[i] is whitespace (every char is space, letter, digit or other, and the first three failed)
        if k == n:
            out.append("".join(cs[i:k])); i = k          # \s+(?!\S) at the end of the text: the whole run
        elif k - i >= 2:
            out.append("".join(cs[i:k - 1])); i = k - 1  # \s+(?!\S): give back one so the next piece owns its leading space
        else:
            out.append(cs[i]); i += 1                    # \s+ : a lone whitespace character before a non-space
    return out


ALPHABET = list("aZ09 _'\t\n\r.,!?-()é中ñ½²٣\u00a0\u2003\x1c") + ["ll", "ve", "re", "'s", "'t", "  ", " '", "’", "😀", "\u0301", "ß"]


def fuzz(n=200000, seed=1):
    rng = random.Random(seed)
    for t in range(n):
        s = "".join(rng.choice(ALPHABET) for _ in range(rng.randint(0, 14)))
        want = ORIG.findall(s)
        got = pretokenize(s)
        if want != got:
            print("MISMATCH", repr(s), "\n want", want, "\n got ", got)
            return 1
    print(f"pretokenizer mirror agrees with the original regex on {n} random strings")
    return 0


if __name__ == "__main__":
    sys.exit(fuzz())
