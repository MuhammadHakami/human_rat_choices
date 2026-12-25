"""What a linear reader finds in each layer (descriptive, made for the talk, not registered): fit on 8 rooms, scored in the 8 others, both ways, 5 trained agents.
  python talk/layers.py OUTDIR   -> talk/layers.json      (after bun talk/layers.mjs OUTDIR; needs numpy, scipy)"""
import json, sys
from pathlib import Path
import numpy as np
O = Path(sys.argv[1]); f = lambda s, k, d: np.fromfile(O / f"{s}_{k}.f32", np.float32).reshape(-1, d); seeds = sorted({q.name[:4] for q in O.glob("1*_y.f32")})
def ridge(A, Y, B):                                                                 # one penalty for all, set relative to the layer's own scale
    m, s = A.mean(0), A.std(0) + 1e-6; A, B = (A - m) / s, (B - m) / s; A, B = (np.c_[q, np.ones(len(q))] for q in (A, B)); G = A.T @ A; return B @ np.linalg.solve(G + 1e-2 * len(A) * np.eye(len(G)) , A.T @ Y)
res = {}
for s in seeds:
    x, y = f(s, "x", 252), f(s, "y", 14); kc = np.fromfile(O / f"{s}_kc.u8", np.uint8).reshape(-1, 2048).astype(np.float32); L = {"eye": x[:, :144], "place": x[:, 150:250], "mlp1": f(s, "h1", 64), "mlp2": f(s, "h2", 64), "kenyon": kc, "map": f(s, "drive", 4)}
    cell, last, op, good = (y[:, 2] * 10 + y[:, 3]).astype(int), y[:, 4].astype(int), y[:, 5:9], y[:, 9:13]; half = (y[:, 0].astype(int) // 2) % 2; ahead = op[np.arange(len(y)), np.maximum(last, 0)]; assert len(y) == len(kc)
    R = {k: {} for k in [*L, "chance"]}
    for fold in (0, 1):
        tr, te = half != fold, half == fold; P = np.eye(100)[cell[tr]]
        d = lambda p: np.abs(p // 10 - cell[te] // 10) + np.abs(p % 10 - cell[te] % 10)
        bal = lambda p, t: 50 * (np.mean(p[t > .5] > .5) + np.mean(p[t < .5] <= .5)); mv = te & (last >= 0); mt = tr & (last >= 0)
        w = np.where(ahead[mt] > .5, .5 / ahead[mt].mean(), .5 / (1 - ahead[mt]).mean())
        for k, v in L.items():
            R[k].setdefault("where", []).append(100 * np.mean(d(ridge(v[tr], P, v[te]).argmax(1)) <= 1))
            q = np.sqrt(w)[:, None]; m_, s_ = v[mt].mean(0), v[mt].std(0) + 1e-6; A, B = np.c_[(v[mt] - m_) / s_, np.ones(mt.sum())] * q, np.c_[(v[mv] - m_) / s_, np.ones(mv.sum())]; b = np.linalg.solve(A.T @ A + 1e-2 * len(A) * np.eye(A.shape[1]), A.T @ (ahead[mt, None] * q)); R[k].setdefault("wall", []).append(bal((B @ b)[:, 0], ahead[mv]))
            R[k].setdefault("goal", []).append(100 * np.mean(good[te][np.arange(te.sum()), ridge(v[tr], good[tr], v[te]).argmax(1)]))
        u = np.bincount(cell[tr], minlength=100); R["chance"].setdefault("where", []).append(100 * np.mean(d(np.full(te.sum(), u.argmax())) <= 1)); R["chance"].setdefault("wall", []).append(50.); R["chance"].setdefault("goal", []).append(100 * np.mean(good[te][:, good[tr].mean(0).argmax()]))
    n = f"new{s}"; xn, yn = f(n, "x", 252), f(n, "y", 5); kn = np.fromfile(O / f"{n}_kc.u8", np.uint8).reshape(-1, 2048).astype(np.float32); N = {"eye": xn[:, :144], "place": xn[:, 150:250], "mlp1": f(n, "h1", 64), "mlp2": f(n, "h2", 64), "kenyon": kn, "map": f(n, "drive", 4)}; hn = (yn[:, 0].astype(int) // 2) % 2
    for fold in (0, 1):                                                                # the same reader, not refitted, after the goal jumps to a place it never was
        tr, te = half != fold, hn == fold
        for k in L: R[k].setdefault("new", []).append(100 * np.mean(yn[te, 1:][np.arange(te.sum()), ridge(L[k][tr], good[tr], N[k][te]).argmax(1)]))
        R["chance"].setdefault("new", []).append(100 * np.mean(yn[te, 1:]))
    R["map"]["direct"] = [100 * np.mean(good[np.arange(len(y)), L["map"].argmax(1)])]; R["agent"] = {"goal": [100 * np.mean(good[np.arange(len(y)), y[:, 13].astype(int)])]}
    res[s] = R; print(s, len(y), {k: {a: round(float(np.mean(b)), 1) for a, b in v.items()} for k, v in R.items()})
out = {k: {a: [round(float(np.mean([np.mean(res[s][k][a]) for s in seeds])), 1), round(float(min(np.mean(res[s][k][a]) for s in seeds)), 1), round(float(max(np.mean(res[s][k][a]) for s in seeds)), 1)] for a in res[seeds[0]][k]} for k in res[seeds[0]]}
Path(__file__).with_name("layers.json").write_text(json.dumps(dict(note="linear reader per layer, percent: mean, lowest and highest of 5 trained agents; fit on 8 rooms, read in the other 8, both ways; two goals per room; descriptive, not registered", layers=out))); print(json.dumps(out, indent=0))
