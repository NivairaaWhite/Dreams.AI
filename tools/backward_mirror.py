"""NumPy transliteration of crates/dreams-core/src/model.rs::loss_and_grads (same steps, same algebra), compared with the gradients the ORIGINAL
Python produced (fixtures/model_*.json). It validates the backward-pass math independently of Rust syntax:   python tools/backward_mirror.py"""
import json, sys
import numpy as np

def silu(x): return x / (1 + np.exp(-x))
def sig(x): return 1 / (1 + np.exp(-x))

def rms_fwd(x, g, eps):
    inv = 1 / np.sqrt((x * x).mean(-1) + eps); xh = x * inv[:, None]; return xh * g, xh, inv
def rms_bwd(dy, g, xh, inv):
    m = (dy * g * xh).mean(-1, keepdims=True); return inv[:, None] * (dy * g - xh * m), (dy * xh).sum(0)

def run(name):
    gj = json.load(open(f"fixtures/{name}.json")); Z = np.load(f"fixtures/{name}.npz"); c = gj["config"]
    P = {k[2:]: Z[k].astype(np.float64) for k in Z.files if k.startswith("p.")}
    d, h, L, ffn, V = c["d_model"], c["n_head"], c["n_layer"], c["ffn"], c["vocab"]; hd = d // h; half = hd // 2
    E, K, aux_w, eps, tie = c.get("n_experts", 1), c.get("top_k", 1), c.get("moe_aux", 0.0), c["eps"], c["tie"]
    b = gj["batch"]; B, T = b["B"], b["T"]; N = B * T
    ids, tgt, w, pos, seg = (np.array(b[k]) for k in ("ids", "tgt", "w", "pos", "seg"))
    inv_f = c["rope_theta"] ** (-(2.0 * np.arange(half)) / hd)
    ang = pos[:, None] * inv_f[None, :]; cos, sin = np.cos(ang), np.sin(ang)           # per token (N, half)
    def rope(x, back=False):                                                           # x: (N, h, hd)
        a, bb = x[..., :half], x[..., half:]; C, S = cos[:, None, :], sin[:, None, :]
        return np.concatenate([a * C + bb * S, bb * C - a * S], -1) if back else np.concatenate([a * C - bb * S, a * S + bb * C], -1)
    allowed = np.zeros((B, T, T), bool)
    for bi in range(B):
        s = seg[bi * T:(bi + 1) * T]; allowed[bi] = np.tril(np.ones((T, T), bool)) & (s[:, None] == s[None, :])
    G = {k: np.zeros_like(v) for k, v in P.items()}
    x = P["tok_emb"][ids]; caches = []; aux = 0.0
    for l in range(L):
        n1, xh1, inv1 = rms_fwd(x, P[f"b{l}.n1"], eps)
        q, k, v = (rope((n1 @ P[f"b{l}.wq"]).reshape(N, h, hd)), rope((n1 @ P[f"b{l}.wk"]).reshape(N, h, hd)), (n1 @ P[f"b{l}.wv"]).reshape(N, h, hd))
        pr = np.zeros((B, h, T, T)); ao = np.zeros((N, h, hd))
        for bi in range(B):
            sl = slice(bi * T, (bi + 1) * T)
            sc = np.einsum("thd,shd->hts", q[sl], k[sl]) / np.sqrt(hd)
            sc = np.where(allowed[bi][None], sc, -np.inf); p = np.exp(sc - sc.max(-1, keepdims=True)); p /= p.sum(-1, keepdims=True)
            pr[bi] = p; ao[sl] = np.einsum("hts,shd->thd", p, v[sl])
        aof = ao.reshape(N, d); xmid = x + aof @ P[f"b{l}.wo"]
        n2, xh2, inv2 = rms_fwd(xmid, P[f"b{l}.n2"], eps)
        cache = dict(n1=n1, xh1=xh1, inv1=inv1, q=q, k=k, v=v, p=pr, aof=aof, n2=n2, xh2=xh2, inv2=inv2)
        if E == 1:
            a, bb = n2 @ P[f"b{l}.wg"], n2 @ P[f"b{l}.wu"]; hh = silu(a) * bb; mlp = hh @ P[f"b{l}.wd"]; cache.update(a=a, bb=bb, hh=hh)
        else:
            g = n2 @ P[f"b{l}.rt"]; idx = np.zeros((N, K), int); gw = np.zeros((N, K)); mlp = np.zeros((N, d)); ex = {}
            for r in range(N):
                sel = list(range(E)) if K >= E else sorted(range(E), key=lambda j: (-g[r, j], j))[:K]
                e_ = np.exp(g[r, sel] - g[r, sel].max()); gw[r] = e_ / e_.sum(); idx[r] = sel
            for j in range(E):
                rows = [(r, s) for r in range(N) for s in range(K) if idx[r, s] == j]
                if not rows: continue
                rr = np.array([r for r, _ in rows]); ss = np.array([s for _, s in rows]); xj = n2[rr]
                a, bb = xj @ P[f"b{l}.e{j}.wg"], xj @ P[f"b{l}.e{j}.wu"]; hh = silu(a) * bb; y = hh @ P[f"b{l}.e{j}.wd"]
                np.add.at(mlp, rr, gw[rr, ss][:, None] * y); ex[j] = dict(rr=rr, ss=ss, xj=xj, a=a, bb=bb, hh=hh, y=y)
            Pm = np.exp(g - g.max(1, keepdims=True)); Pm /= Pm.sum(1, keepdims=True)
            f = np.bincount(idx.ravel(), minlength=E) / (N * K); aux += aux_w * E * float((f * Pm.mean(0)).sum()) if aux_w else 0.0
            cache.update(g=g, idx=idx, gw=gw, ex=ex, Pm=Pm, f=f)
        caches.append(cache); x = xmid + mlp
    xf, xhf, invf = rms_fwd(x, P["nf"], eps)
    Emb = P["tok_emb"] if tie else P["lm_head"]; sel = np.nonzero(w != 0)[0]
    lg = xf[sel] @ Emb.T; mx = lg.max(1, keepdims=True); ez = np.exp(lg - mx); z = ez.sum(1, keepdims=True)
    lp = (lg - mx)[np.arange(len(sel)), tgt[sel]] - np.log(z[:, 0]); loss = float(-(w[sel] * lp).sum()) + aux
    dl = ez / z; dl[np.arange(len(sel)), tgt[sel]] -= 1; dl *= w[sel][:, None]
    dxf = np.zeros((N, d)); dxf[sel] = dl @ Emb; dE = dl.T @ xf[sel]
    dx, G["nf"] = rms_bwd(dxf, P["nf"], xhf, invf)
    for l in reversed(range(L)):
        c_ = caches[l]; dmf = dx; dn2 = np.zeros((N, d))
        if E == 1:
            G[f"b{l}.wd"] += c_["hh"].T @ dmf; dh = dmf @ P[f"b{l}.wd"].T; s_ = sig(c_["a"])
            db = dh * c_["a"] * s_; da = dh * c_["bb"] * (s_ * (1 + c_["a"] * (1 - s_)))
            G[f"b{l}.wg"] += c_["n2"].T @ da; G[f"b{l}.wu"] += c_["n2"].T @ db; dn2 = da @ P[f"b{l}.wg"].T + db @ P[f"b{l}.wu"].T
        else:
            dw = np.zeros((N, K))
            for j, e_ in c_["ex"].items():
                rr, ss = e_["rr"], e_["ss"]; wj = c_["gw"][rr, ss]; dy = wj[:, None] * dmf[rr]; dw[rr, ss] = (dmf[rr] * e_["y"]).sum(1)
                G[f"b{l}.e{j}.wd"] += e_["hh"].T @ dy; dh = dy @ P[f"b{l}.e{j}.wd"].T; s_ = sig(e_["a"])
                db = dh * e_["a"] * s_; da = dh * e_["bb"] * (s_ * (1 + e_["a"] * (1 - s_)))
                G[f"b{l}.e{j}.wg"] += e_["xj"].T @ da; G[f"b{l}.e{j}.wu"] += e_["xj"].T @ db
                np.add.at(dn2, rr, da @ P[f"b{l}.e{j}.wg"].T + db @ P[f"b{l}.e{j}.wu"].T)
            dg = np.zeros((N, E))
            for r in range(N):
                sdw = (c_["gw"][r] * dw[r]).sum()
                for kk in range(K): dg[r, c_["idx"][r, kk]] += c_["gw"][r, kk] * (dw[r, kk] - sdw)
            if aux_w:
                dP = (aux_w * E / N) * c_["f"][None, :]; dg += c_["Pm"] * (dP - (c_["Pm"] * dP).sum(1, keepdims=True))
            G[f"b{l}.rt"] += c_["n2"].T @ dg; dn2 += dg @ P[f"b{l}.rt"].T
        dxm, G[f"b{l}.n2"] = rms_bwd(dn2, P[f"b{l}.n2"], c_["xh2"], c_["inv2"]); dxmid = dx + dxm
        G[f"b{l}.wo"] += c_["aof"].T @ dxmid; dao = (dxmid @ P[f"b{l}.wo"].T).reshape(N, h, hd)
        dq, dk, dv = np.zeros((N, h, hd)), np.zeros((N, h, hd)), np.zeros((N, h, hd))
        for bi in range(B):
            sl = slice(bi * T, (bi + 1) * T); p = c_["p"][bi]
            dP = np.einsum("thd,shd->hts", dao[sl], c_["v"][sl]); dv[sl] = np.einsum("hts,thd->shd", p, dao[sl])
            dS = p * (dP - (dP * p).sum(-1, keepdims=True)) / np.sqrt(hd)
            dq[sl] = np.einsum("hts,shd->thd", dS, c_["k"][sl]); dk[sl] = np.einsum("hts,thd->shd", dS, c_["q"][sl])
        dqf, dkf, dvf = rope(dq, True).reshape(N, d), rope(dk, True).reshape(N, d), dv.reshape(N, d)
        for nm, dd in (("wq", dqf), ("wk", dkf), ("wv", dvf)): G[f"b{l}.{nm}"] += c_["n1"].T @ dd
        dn1 = dqf @ P[f"b{l}.wq"].T + dkf @ P[f"b{l}.wk"].T + dvf @ P[f"b{l}.wv"].T
        dxa, G[f"b{l}.n1"] = rms_bwd(dn1, P[f"b{l}.n1"], c_["xh1"], c_["inv1"]); dx = dxmid + dxa
    G["tok_emb" if tie else "lm_head"] += dE
    np.add.at(G["tok_emb"], ids, dx)
    worst = 0.0
    assert abs(loss - gj["loss"]) < 2e-4 * max(1, abs(loss)), (name, loss, gj["loss"])
    for k, want in gj["grads"].items():
        got = G[k]; sc = np.sqrt(want["sumsq"]) + 1e-9
        e1 = abs(float((got ** 2).sum()) - want["sumsq"]) / (want["sumsq"] + 1e-12)
        e2 = abs(float(got.sum()) - want["sum"]) / sc
        e3 = float(np.abs(got.reshape(-1)[:6] - np.array(want["head"])).max()) / sc
        worst = max(worst, e1, e2, e3)
        assert e1 < 5e-3 and e2 < 2e-3 and e3 < 2e-3, (name, k, e1, e2, e3)
    print(f"{name:13s} loss {loss:.5f} (python {gj['loss']:.5f}); {len(gj['grads'])} parameter gradients agree, worst relative error {worst:.1e}")

for nm in ("model_tiny", "model_untied", "model_moe"): run(nm)
print("backward pass algebra (head, RMSNorm, SwiGLU, attention + RoPE, tied/untied head, MoE routing + balance loss) matches the original")
