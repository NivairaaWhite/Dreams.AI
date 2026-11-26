#!/usr/bin/env python3
"""Write the golden fixtures the Rust tests compare against, by running the ORIGINAL Python implementation.

    PYTHONPATH=/path/to/dreams python tools/gen_golden.py [--out fixtures]

Nothing here is hand-written expected output: every number comes from the Python code this project replaces, so a passing
`cargo test` means the Rust port behaves like the original on these cases. Re-run it only to extend the cases.
"""
import argparse
import json
import math
import os
import random
import shutil
import sys
import tempfile
import types

import numpy as np

from dreams.agent import grammar as G
from dreams.agent import protocol as P
from dreams.agent.brains import RouterBrain
from dreams.agent.builtin import ToolContext, default_tools, fmt_number, safe_eval
from dreams.agent.constraint import TurnGrammar
from dreams.agent.memory import Memory
from dreams.agent.tools import ToolError
from dreams.chat import generate as GEN
from dreams.chat.model import GPT, GPTConfig
from dreams.chat.optim import AdamW, cosine_lr
from dreams.chat.tokenizer import ChatTemplate, Tokenizer, _PRETOKEN


def dump(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, separators=(",", ":"))
    print("wrote", path, os.path.getsize(path), "bytes")


# ----------------------------------------------------------------------------------------------------------------- tokenizer
CORPUS = [
    "The quick brown fox jumps over the lazy dog. It's a fine day, isn't it? We've been here before; they're leaving.",
    "def add(a, b):\n    return a + b\n\nprint(add(2, 3))  # 5\n",
    "Hello, world! Hello, Dreams. Hello again, hello hello hello.",
    "numbers 12345 and 67890, dates 2026-11-21, prices $19.99 and 1,000,000.",
    "naïve café résumé — Привет мир — 你好，世界 — emoji 😀👍",
    "line one\nline two\n\n\nline five   with   spaces\tand\ttabs\n",
    "the the the the the quick quick quick brown brown fox fox",
] * 4
SPECIALS = ["<|pad|>", "<|system|>", "<|user|>", "<|assistant|>", "<|end|>"]
TOK_CASES = [
    "", "a", "hello world", "Hello, World!", "It's we've they're I'd I'm you'll", "  leading and trailing  ", "tabs\tand\nnewlines\r\n",
    "x" * 70, "12345 67890", "def f(x):\n    return x**2\n", "naïve café", "Привет, мир", "你好，世界", "emoji 😀 👍 test", "<|end|> is plain text here",
    "a  b   c    d", "'", "''s", "don't", "snake_case_name and CamelCase", "...!!!???", "\n\n\n", " \n ", "trailing space ", "URL https://example.com/a?b=c&d=e",
]


def tokenizer_fixtures(out):
    tok = Tokenizer.train(CORPUS, vocab_size=len(SPECIALS) + 256 + 140, specials=SPECIALS, min_frequency=2)
    tok.save(os.path.join(out, "tokenizer.json"))
    cases = []
    for t in TOK_CASES:
        ids = tok.encode(t)
        cases.append(dict(text=t, ids=ids, roundtrip=tok.decode(ids)))
    dump(os.path.join(out, "tok_cases.json"), dict(corpus=CORPUS, specials=SPECIALS, vocab_size=tok.vocab_size, n_merges=len(tok.merges),
                                                   merges=[list(m) for m in tok.merges], cases=cases))
    # the pre-tokeniser on its own (only characters whose Unicode class Rust's std and Python agree on)
    pre = ["Hello, world! It's 12 o'clock", "a  b   c", "x\n\ny", "  lead", "end  ", "foo_bar baz", "'ll 've 're 's 'd 'm 't", "3.14 + 2", "tab\there", "😀 hi", "中文 text"]
    dump(os.path.join(out, "pretok_cases.json"), [dict(text=t, pieces=_PRETOKEN.findall(t)) for t in pre])

    cfg = types.SimpleNamespace(template=types.SimpleNamespace(pad_token="<|pad|>", system_token="<|system|>", user_token="<|user|>",
                                                              assistant_token="<|assistant|>", end_token="<|end|>", extra_tokens=[], train_on="assistant"))
    tpl = ChatTemplate(tok, cfg)
    convo = [dict(role="user", content="What is the capital of France?"), dict(role="assistant", content="Paris."),
             dict(role="user", content="And of Italy?"), dict(role="assistant", content="Rome.")]
    long_convo = convo * 6
    tcases = dict(
        prompt=[dict(system=s, turns=convo[:3], max_len=ml, ids=tpl.prompt_ids(s, convo[:3], ml)) for s, ml in ((None, 200), ("Be brief.", 200), ("Be brief.", 40), (None, 24))],
        chunk=[dict(system=s, turns=long_convo, max_len=ml, windows=[dict(ids=a, mask=b) for a, b in tpl.chunk_chat(s, long_convo, ml)])
               for s, ml in ((None, 64), ("Sys prompt here.", 90))],
        text=dict(text=CORPUS[0], max_len=30, windows=[dict(ids=a, mask=b) for a, b in tpl.encode_text(CORPUS[0], 30)]),
        template_ids=dict(sys=tpl.sys_id, user=tpl.user_id, asst=tpl.asst_id, end=tpl.end_id, pad=tpl.pad_id),
    )
    dump(os.path.join(out, "template_cases.json"), tcases)


# ----------------------------------------------------------------------------------------------------------------- model
def grad_summary(grads):
    return {k: dict(shape=list(v.shape), sum=float(v.astype(np.float64).sum()), sumsq=float((v.astype(np.float64) ** 2).sum()),
                    head=[float(x) for x in v.reshape(-1)[:6]]) for k, v in grads.items()}


def model_fixture(out, name, cfg, seed):
    m = GPT(cfg, seed=seed, init_std=0.25)
    m.save(os.path.join(out, f"{name}.npz"), meta=dict(note="golden"))
    rng = np.random.default_rng(seed + 100)
    B, T = 3, 12
    ids = rng.integers(0, cfg.vocab, size=(B, T)).astype(np.int64)
    tgt = rng.integers(0, cfg.vocab, size=(B, T)).astype(np.int64)
    # two documents packed into row 0, one document each in rows 1 and 2 (the second ends early); weights include a negative one
    seg = np.array([[1] * 7 + [2] * 5, [1] * 12, [1] * 9 + [0] * 3], dtype=np.int64)
    pos = np.array([list(range(7)) + list(range(5)), list(range(12)), list(range(9)) + [0] * 3], dtype=np.int64)
    w = np.ones((B, T), dtype=np.float32)
    w[0, :3] = 0.0
    w[2, 9:] = 0.0
    w[1, 5] = -0.5
    batch = dict(ids=ids, tgt=tgt, w=w, pos=pos, seg=seg)
    loss, grads, info = m.loss_and_grads(batch)
    nll, n = m.eval_nll(batch)
    prompt = [int(x) for x in rng.integers(0, cfg.vocab, size=9)]
    c1 = GEN.KVCache(cfg)
    full = GEN.forward_cached(m, c1, prompt)
    c2 = GEN.KVCache(cfg)
    GEN.forward_cached(m, c2, prompt[:5])
    part = GEN.forward_cached(m, c2, prompt[5:])
    dump(os.path.join(out, f"{name}.json"), dict(
        config=cfg.to_dict(), seed=seed, n_params=m.num_params(),
        batch=dict(B=B, T=T, ids=ids.reshape(-1).tolist(), tgt=tgt.reshape(-1).tolist(), w=[float(x) for x in w.reshape(-1)],
                   pos=pos.reshape(-1).tolist(), seg=seg.reshape(-1).tolist()),
        loss=float(loss), nll_sum=float(info["nll_sum"]), n=int(info["n"]), eval_nll=float(nll), eval_n=int(n),
        grads=grad_summary(grads), prompt=prompt, logits_full=[float(x) for x in full], logits_incremental=[float(x) for x in part]))


def optim_fixture(out):
    rng = np.random.default_rng(5)
    params = {"w": rng.standard_normal((4, 3)).astype(np.float32), "b": rng.standard_normal(3).astype(np.float32)}
    p0 = {k: v.copy() for k, v in params.items()}
    opt = AdamW(params, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.1)
    steps = []
    for i in range(4):
        grads = {k: (rng.standard_normal(v.shape) * (5.0 if i == 2 else 1.0)).astype(np.float32) for k, v in params.items()}
        info = opt.step(params, grads, lr=0.01 * (i + 1), clip=1.0 if i >= 2 else None)
        steps.append(dict(grads={k: v.reshape(-1).tolist() for k, v in grads.items()}, lr=0.01 * (i + 1), clip=1.0 if i >= 2 else None,
                          grad_norm=float(info["grad_norm"]), params={k: v.reshape(-1).tolist() for k, v in params.items()}))
    sched = [dict(peak=3e-3, min_ratio=0.1, warmup=w, step=s, frac=f, lr=cosine_lr(3e-3, 0.1, w, s, f))
             for w in (0, 10) for s, f in ((0, 0.0), (3, 0.05), (9, 0.2), (10, 0.25), (50, 0.5), (99, 1.0), (120, 1.4))]
    dump(os.path.join(out, "optim.json"), dict(initial={k: v.reshape(-1).tolist() for k, v in p0.items()}, shapes={k: list(v.shape) for k, v in p0.items()},
                                               steps=steps, schedule=sched))


# ----------------------------------------------------------------------------------------------------------------- agent
def make_ctx(root):
    os.makedirs(root, exist_ok=True)
    return ToolContext(root, Memory(os.path.join(root, "_mem")))


SAMPLES = [
    ("calc", {"expression": "17*23"}), ("now", {}), ("plan", {"steps": ["look", "answer"]}), ("ask_user", {"question": "which one?"}),
    ("delegate", {"task": "summarise a.txt"}), ("read_file", {"path": "a.txt", "start": 3, "lines": 10}), ("read_file", {"path": "dir/b.md"}),
    ("list_dir", {}), ("list_dir", {"path": "docs"}), ("grep", {"text": "foo", "path": "src"}), ("search", {"query": "hello wörld", "k": 3}),
    ("note_add", {"text": "remember é and 😀", "tags": ["a", "b"]}), ("note_forget", {"id": 12}), ("index", {}),
    ("write_file", {"path": "a.txt", "content": "hi\nthere \"quoted\" \\ back", "append": True}), ("python", {"code": "print(1)"}),
    ("fetch_url", {"url": "https://example.org/a"}),
]


def grammar_fixtures(out, reg):
    rnd = random.Random(7)
    tg = TurnGrammar(reg)
    alphabet = list('{}[]",:0123456789-.abctrue\\ \nFINAL') + ["tool", "args", "é"]
    data = []

    def add(b, ground=None):
        data.append(dict(hex=b.hex(), status=tg.status(b) if ground is None else TurnGrammar(reg, ground=G.ground_bytes(ground)).status(b), ground=ground))

    texts = [P.render_call(reg, n, a) for n, a in SAMPLES] + ["FINAL: 391", "FINAL:", "FINAL: x", "FIN", "final: lower", "", "{", "[]", "{}", '{"tool":"nope","args":{}}']
    for t in texts:
        b = t.encode("utf-8")
        for k in range(len(b) + 1):                                     # every prefix, including ones that cut a UTF-8 character in half
            add(b[:k])
        for _ in range(25):                                             # and damaged copies
            s = bytearray(b)
            if not s:
                break
            op = rnd.randrange(3)
            j = rnd.randrange(len(s))
            if op == 0:
                del s[j]
            elif op == 1:
                s[j] = ord(rnd.choice([c for c in alphabet if len(c) == 1]))
            else:
                s[j:j] = rnd.choice(alphabet).encode("utf-8")
            add(bytes(s))
    # grounded strings: the text a path / query must be copied from
    ground = "please read notes/todo.txt and \"quote\" it\nthen search é"
    for n, a in (("read_file", {"path": "notes/todo.txt"}), ("search", {"query": "quote"}), ("grep", {"text": "é"}), ("read_file", {"path": "other.txt"})):
        b = P.render_call(reg, n, a).encode("utf-8")
        for k in range(len(b) + 1):
            add(b[:k], ground)
    dump(os.path.join(out, "grammar_turns.json"), dict(cases=data))

    # raw schemas: numbers, enums, arrays, optional keys, bounds
    schemas = {
        "int_range": {"type": "integer", "minimum": 3, "maximum": 250},
        "int_neg": {"type": "integer", "minimum": -20, "maximum": -3},
        "int_free": {"type": "integer"},
        "number": {"type": "number"},
        "boolean": {"type": "boolean"},
        "enum": {"enum": ["alpha", "alphabet", "beta"]},
        "str_len": {"type": "string", "minLength": 2, "maxLength": 4},
        "arr": {"type": "array", "items": {"type": "integer", "minimum": 0, "maximum": 9}, "minItems": 1, "maxItems": 3},
        "obj": {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "string"}, "c": {"type": "boolean"}}, "required": ["a", "c"]},
        "any": {"anyOf": [{"type": "null"}, {"type": "integer", "minimum": 0}, {"type": "array", "items": {"type": "boolean"}}]},
    }
    samples = {
        "int_range": ["3", "250", "99", "-1", "0", "7", "251", "25", "2", "1000"], "int_neg": ["-3", "-20", "-", "-1", "-25", "-2", "-19"],
        "int_free": ["0", "-0", "12", "01", "1.5", "-", "123456789012345678901"], "number": ["1", "1.5", "-0.25", "1e5", "1E+10", "1e100", "1.", ".5", "-", "12345678901234567890"],
        "boolean": ["true", "false", "tru", "t", "x"], "enum": ['"alpha"', '"alphabet"', '"alph', '"beta"', '"gamma"', '"'],
        "str_len": ['"ab"', '"abcd"', '"abcde"', '"a"', '"é\\n"', '"\\u00e9x"', '"\\u00e'], "arr": ["[1]", "[1,2,3]", "[1,2,3,4]", "[]", "[1,", "[1,2", "[10]"],
        "obj": ['{"a":1,"c":true}', '{"a":1,"b":"x","c":false}', '{"a":1}', '{"c":true}', '{"a":1,"c":true,}', '{"a":1,', '{"a":1,"b":"x"'],
        "any": ["null", "12", "[true,false]", "-1", "[1]", "nul", "[", "[true,"],
    }
    cases = []
    for name, sch in schemas.items():
        G.compile_schema(sch)
        for s in samples[name]:
            b = s.encode("utf-8")
            for k in range(len(b) + 1):
                cases.append(dict(schema=sch, hex=b[:k].hex(), status=G.check(sch, b[:k])))
    dump(os.path.join(out, "grammar_schemas.json"), dict(cases=cases))

    # validate(): arguments that did not come from constrained decoding
    vcases = []
    for n, a in SAMPLES:
        t = reg.get(n)
        vcases.append(dict(tool=n, args=a, errors=G.validate(t.schema, a)))
    for n, a in (("calc", {}), ("calc", {"expression": 5}), ("calc", {"expression": "x", "extra": 1}), ("read_file", {"path": "a", "start": 0}),
                 ("read_file", {"path": "a", "lines": 5000}), ("note_forget", {"id": True}), ("plan", {"steps": []}), ("write_file", {"path": "a", "content": "b", "append": "yes"})):
        vcases.append(dict(tool=n, args=a, errors=G.validate(reg.get(n).schema, a)))
    dump(os.path.join(out, "validate_cases.json"), vcases)


def calc_fixture(out):
    exprs = ["17*23", "2+3*4", "(2+3)*4", "10/4", "10//4", "-7//2", "-7%3", "7%-3", "2**10", "2**-1", "-2**2", "2**3**2", "2^8", "sqrt(144)", "sqrt(2)", "pi", "e*2",
             "round(2.5)", "round(3.5)", "round(2.675, 2)", "abs(-3)", "abs(-3.5)", "min(3,1,2)", "max(3,1,2)", "floor(2.7)", "ceil(2.1)", "gcd(12,18)", "factorial(10)",
             "1/3", "0.1+0.2", "1e3", "1e20", "123456789*987654321", "10**15", "10**15+0.5", "1/0", "5%0", "5//0", "sqrt(-1)", "log(0)", "foo(1)", "1+", "", "  ", "2**100000",
             "x", "'a'*3", "__import__('os')", "3 × 4", "8 ÷ 2", "(1", "1)", "sin(0)", "cos(0)", "atan(1)*4", "log10(1000)", "log2(8)", "exp(1)", "degrees(pi)", "radians(180)",
             "tau", "1e-7", "0.000123", "123456789012345.0", "1e15", "-0.0", "7 / 2 * 2", "2 ** 0.5", "99999999999*99999999999"]
    cases = []
    for e in exprs:
        try:
            cases.append(dict(expr=e, ok=True, text=fmt_number(safe_eval(e))))
        except ToolError as ex:
            cases.append(dict(expr=e, ok=False, text=str(ex)))
    dump(os.path.join(out, "calc_cases.json"), cases)


def router_fixture(out, reg):
    tasks = ["what is 17*23?", "What's 15 percent of 80?", "calculate 12 plus 30", "square root of 81", "what is 2 to the power of 8", "7 divided by 2", "what time is it",
             "remember that my cat is called Miso", "save that the wifi password is hunter2", 'write "hello there" to notes/a.txt', "save \"x\" into a.txt", "list the files",
             "show me the folders", "read a.txt", "open docs/guide.md", "grep needle in the files", "search for apples", "look up the project deadline", "what do my notes say about cats",
             "fetch https://example.org/page", "run python: print(2+2)", "```python\nprint(5)\n```", "tell me a joke", "hello", "what is the weather like in Paris", "show the contents of config.json"]
    router = RouterBrain(None)
    cases = []
    for t in tasks:
        cases.append(dict(task=t, turn=router.next("sys", [dict(role="user", content=t)], reg, pinned=1)))
    answers = [("OBSERVATION: 391", '{"tool":"calc","args":{"expression":"17*23"}}'), ("OBSERVATION: saved as note #3", '{"tool":"note_add","args":{"text":"x"}}'),
               ("OBSERVATION: wrote 5 bytes to a.txt", '{"tool":"write_file","args":{"path":"a.txt","content":"hello"}}'), ("OBSERVATION: no results", '{"tool":"search","args":{"query":"zzz"}}'),
               ("ERROR: no such file or folder: a.txt", '{"tool":"read_file","args":{"path":"a.txt"}}'), ("OBSERVATION: " + "x" * 700, '{"tool":"read_file","args":{"path":"b"}}')]
    acases = []
    for obs, call in answers:
        turns = [dict(role="user", content="task"), dict(role="assistant", content=call), dict(role="user", content=obs)]
        acases.append(dict(call=call, obs=obs, turn=router.next("sys", turns, reg, pinned=1)))
    dump(os.path.join(out, "router_cases.json"), dict(choose=cases, answer=acases))


def memory_fixture(out, tmp):
    mem = Memory(os.path.join(tmp, "mem_gold"))
    docs = [("note", "The capital of France is Paris, a large city on the Seine."), ("note", "Miso is my cat; Miso likes fish and sleeping."),
            ("note", "Meeting with Ana on Tuesday about the budget."), ("note", "wifi password is hunter2")]
    for _, t in docs:
        mem.add_note(t, ["x"] if "cat" in t else [])
    longtext = "\n\n".join(f"Paragraph {i}: " + "alpha beta gamma delta " * 12 for i in range(6)) + "\n\n" + "z" * 1200 + "\n" + "word " * 400
    from dreams.agent.memory import chunk_text, tokens
    queries = ["capital of France", "cat fish", "budget meeting", "hunter2", "nothing matches xyzzy", "the", "Paris Seine city", "Miso"]
    res = [dict(query=q, hits=[dict(id=h["id"], score=h["score"], kind=h["kind"]) for h in mem.search(q, k=5)]) for q in queries]
    dump(os.path.join(out, "memory_cases.json"), dict(notes=[dict(text=t, tags=["x"] if "cat" in t else []) for _, t in docs], searches=res,
                                                      chunking=dict(text=longtext, size=700, chunks=chunk_text(longtext)),
                                                      tokens=[dict(text=t, tokens=tokens(t)) for t in ["Hello, World_42! naïve café", "a-b c_d 12.5"]]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="fixtures")
    out = ap.parse_args().out
    os.makedirs(out, exist_ok=True)
    tokenizer_fixtures(out)
    model_fixture(out, "model_tiny", GPTConfig(vocab=40, d_model=16, n_layer=2, n_head=2, ffn=24, ctx=16, tie=True), seed=3)
    model_fixture(out, "model_untied", GPTConfig(vocab=33, d_model=12, n_layer=1, n_head=3, ffn=20, ctx=16, tie=False, rope_theta=500.0), seed=4)
    model_fixture(out, "model_moe", GPTConfig(vocab=36, d_model=16, n_layer=2, n_head=2, ffn=12, ctx=16, n_experts=3, top_k=2, moe_aux=0.01), seed=5)
    optim_fixture(out)
    tmp = tempfile.mkdtemp(prefix="dreamsgold_")
    try:
        ctx = make_ctx(os.path.join(tmp, "root"))
        reg = default_tools(ctx)
        grammar_fixtures(out, reg)
        calc_fixture(out)
        router_fixture(out, reg)
        memory_fixture(out, tmp)
        # the default tool registry, so the Rust side can assert its own schemas are identical
        dump(os.path.join(out, "tool_schemas.json"), [dict(name=t.name, perm=t.perm, schema=t.schema, signature=t.signature()) for t in reg])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
