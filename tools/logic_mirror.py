"""Transliterations of the Rust logic for AdamW + the cosine schedule, the chat-template windowing, and the BPE trainer (heap order, tie-break, touched-pair
re-push), checked against fixtures produced by the ORIGINAL Python implementation. Needs numpy and the original package on PYTHONPATH (only for its
tokenizer's `encode`, whose pre-tokenizer is separately proven by pretok_mirror.py):

    PYTHONPATH=/path/to/dreams python tools/logic_mirror.py
"""
import heapq, json, math
import numpy as np
from dreams.chat.tokenizer import Tokenizer, _PRETOKEN

# ---------------------------------------------------------------------------------------------------------------------------- AdamW (optim.rs)
g = json.load(open("fixtures/optim.json")); names = ["w", "b"]
P = {n: np.array(g["initial"][n], dtype=np.float32) for n in names}; shapes = g["shapes"]
m = {n: np.zeros_like(P[n]) for n in names}; v = {n: np.zeros_like(P[n]) for n in names}
b1, b2, eps, wd, t = np.float32(.9), np.float32(.95), np.float32(1e-8), np.float32(.1), 0
worst = 0.0
for i, s in enumerate(g["steps"]):
    G = {n: np.array(s["grads"][n], dtype=np.float32) for n in names}
    gn = float(np.sqrt(sum(float((x.astype(np.float64) ** 2).sum()) for x in G.values())))
    scale = np.float32(1.0); clip = s["clip"]
    if clip is not None and clip > 0 and gn > clip: scale = np.float32(clip / (gn + 1e-12))
    t += 1; bc1 = np.float32(1 - 0.9 ** t); bc2 = np.float32(1 - 0.95 ** t); lr = np.float32(s["lr"])
    for n in names:
        gi = G[n] * scale if scale != 1 else G[n]
        m[n] = m[n] * b1 + (np.float32(1) - b1) * gi; v[n] = v[n] * b2 + (np.float32(1) - b2) * (gi * gi)
        upd = (m[n] / bc1) / (np.sqrt(v[n] / bc2) + eps)
        if len(shapes[n]) >= 2 and wd != 0: upd = upd + wd * P[n]
        P[n] = P[n] - lr * upd
        worst = max(worst, float(np.abs(P[n] - np.array(s["params"][n], dtype=np.float32)).max()))
    assert abs(gn - s["grad_norm"]) < 1e-4 * max(1, gn)
for c in g["schedule"]:
    peak, mr, wu, st, fr = c["peak"], c["min_ratio"], c["warmup"], c["step"], c["frac"]
    got = peak * (st + 1) / wu if wu > 0 and st < wu else peak * (mr + (1 - mr) * 0.5 * (1 + math.cos(math.pi * min(1, max(0, fr)))))
    assert abs(got - c["lr"]) < 1e-12, c
print(f"AdamW + cosine schedule: match the original (worst abs diff {worst:.1e})")

# ---------------------------------------------------------------------------------------------------------------------- chat template (tokenizer.rs)
tok = Tokenizer.load("fixtures/tokenizer.json")
T = json.load(open("fixtures/template_cases.json")); C = json.load(open("fixtures/tok_cases.json"))
ids_ = T["template_ids"]; SYS, USER, ASST, END = ids_["sys"], ids_["user"], ids_["asst"], ids_["end"]
role = {"system": SYS, "user": USER, "assistant": ASST}
def turn(r, content):
    body = tok.encode(content); ids = [role.get(r, USER)] + body + [END]; mask = [0] * len(ids)
    if r == "assistant":
        for i in range(1, len(mask)): mask[i] = 1
    return ids, mask
def header(system, limit):
    if not system: return [], []
    body = tok.encode(system)[:max(0, limit - 2)]; ids = [SYS] + body + [END]; return ids, [0] * len(ids)
def prompt_ids(system, turns, max_len):
    head, _ = header(system, max_len // 2)
    pieces = [turn(t["role"], t["content"])[0] for t in turns if t["content"]]
    budget = max_len - len(head) - 1; kept = []; used = 0
    for p in reversed(pieces):
        if used + len(p) > budget:
            if not kept:
                tail = p[max(0, len(p) - (budget - 1)):] if budget > 1 else []
                kept.append([p[0]] + tail if tail else [])
            break
        kept.append(p); used += len(p)
    out = list(head)
    for p in reversed(kept): out += p
    return out + [ASST]
def chunk_chat(system, turns, max_len):
    head_ids, head_mask = header(system, max_len // 2); room = max_len - len(head_ids)
    if room < 2: return []
    windows, pending = [], []
    def flush():
        if any(any(x > 0 for x in p[1]) for p in pending):
            windows.append((head_ids + [x for p in pending for x in p[0]], head_mask + [x for p in pending for x in p[1]]))
    for t_ in turns:
        if t_["role"] not in role or not t_["content"]: continue
        ids, mask = turn(t_["role"], t_["content"])
        if len(ids) > room:
            last = mask[-1]; ids = ids[:room - 1] + [END]; mask = mask[:room - 1] + [last]
        used = sum(len(p[0]) for p in pending)
        if used + len(ids) > room and pending:
            carry = pending.pop() if pending[-1][2] == "user" else None
            flush(); pending[:] = [carry] if carry is not None and len(carry[0]) + len(ids) <= room else []
        pending.append((ids, mask, t_["role"]))
    flush(); return windows
for c in T["prompt"]: assert prompt_ids(c["system"], c["turns"], c["max_len"]) == c["ids"], ("prompt", c["max_len"])
for c in T["chunk"]:
    got, want = chunk_chat(c["system"], c["turns"], c["max_len"]), c["windows"]
    assert len(got) == len(want) and all(gi == w["ids"] and gm == w["mask"] for (gi, gm), w in zip(got, want))
print(f"chat template: prompt_ids ({len(T['prompt'])} cases, incl. truncation) and chunk_chat ({[len(c['windows']) for c in T['chunk']]} windows) match the original")

# ------------------------------------------------------------------------------------------------------------------------------ BPE trainer (tokenizer.rs)
def train(texts, vocab, nspecial, minf, mpb=64):
    counts = {}
    for t_ in texts:
        for piece in _PRETOKEN.findall(t_):
            raw = piece.encode()
            for i in range(0, len(raw), mpb): counts[raw[i:i + mpb]] = counts.get(raw[i:i + mpb], 0) + 1
    entries = sorted(counts.items()); words = [list(b) for b, _ in entries]; freqs = [c for _, c in entries]
    pc, pw = {}, {}
    for wi, ids in enumerate(words):
        for a, b in zip(ids, ids[1:]): pc[(a, b)] = pc.get((a, b), 0) + freqs[wi]; pw.setdefault((a, b), set()).add(wi)
    heap = [(-c, p) for p, c in pc.items()]; heapq.heapify(heap); merges = []; nxt = 256; n = vocab - nspecial - 256
    while len(merges) < n and heap:
        negc, pair = heapq.heappop(heap); cur = pc.get(pair, 0)
        if cur != -negc:
            if cur > 0: heapq.heappush(heap, (-cur, pair))
            continue
        if cur < max(1, minf): break
        a, b = pair; merges.append(pair); newid = nxt; nxt += 1; touched = []
        for wi in sorted(pw.pop(pair, ())):
            ids = words[wi]
            if len(ids) < 2: continue
            out, i = [], 0
            while i < len(ids):
                if i + 1 < len(ids) and ids[i] == a and ids[i + 1] == b: out.append(newid); i += 2
                else: out.append(ids[i]); i += 1
            if len(out) == len(ids): continue
            for p in zip(ids, ids[1:]): pc[p] = pc.get(p, 0) - freqs[wi]
            for p in zip(out, out[1:]): pc[p] = pc.get(p, 0) + freqs[wi]; pw.setdefault(p, set()).add(wi); touched.append(p)
            words[wi] = out
        pc[pair] = 0; seen = set()
        for p in touched:
            if p not in seen:
                seen.add(p)
                if pc.get(p, 0) > 0: heapq.heappush(heap, (-pc[p], p))
    return merges
got = train(C["corpus"], C["vocab_size"], len(C["specials"]), 2)
assert [list(x) for x in got] == C["merges"], "BPE trainer disagrees"
print(f"BPE trainer: {len(got)} merges identical to the original")
