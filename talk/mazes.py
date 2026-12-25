"""The mazes of the film as 3-D pictures in motion: textured floors, recorded paths growing as solid tubes, the value hill. Path traced on the GPU; every path is a record.
CUDA_VISIBLE_DEVICES=1 python talk/mazes.py NAME ... [q=1]     (notebook-venv; after poster/data.py, talk/moment.mjs, talk/film_data.py)   writes talk/build/shot_NAME/*.webp, transparent outside the maze"""
import json, sys, time
from pathlib import Path
import numpy as np
H_ = Path(__file__).resolve().parent; sys.path[:0] = [str(H_.parent / "poster"), str(H_)]
import scenes as S
from tracer import Scene, render, COAT, GLOW, STONE
from camera import CAM, eye_of, SIZE
import hill
T = H_ / "build"; F = json.loads((T / "film.json").read_text()); M = json.loads((T / "moment.json").read_text()); lin = S.lin; K = .48
LIGHT = dict(sun=(-.40, -.45, .8), sun_col=(2.05, 1.95, 1.78), sun_r=.13, zen=(.80, .88, 1.02), hor=(.55, .60, .70), exposure=.70)
BIO = lin("#a64be8")                                                              # our circuit and the fly
HUM, RAT, PPO, LOST, YEL = lin("#1f86d6"), lin("#e0402c"), lin("#00a896"), lin("#3f4653"), lin("#ffc21f")


def tubes(paths, cols, rad, spread, seed=0, back=False, z0=.05, dz=.16):
    """All recorded trials as one mesh, each face stamped with the moment (0 to 1) the agent passes it."""
    g = np.random.default_rng(seed); n = len(paths); off = np.stack([g.permutation(np.linspace(-spread, spread, n)), g.permutation(np.linspace(-spread, spread, n))], 1); m = max(len(p) for p in paths) - 1; s = Scene(); W, heads = [], []
    for i, (p, col) in enumerate(zip(paths, cols)):
        q = np.asarray(p, float) + off[i]; z = z0 + dz * i / n; keep = np.r_[True, np.any(np.diff(np.asarray(p, float), axis=0) != 0, axis=1)]; tk = np.arange(len(p))[keep]; q = q[keep]; heads.append((np.c_[q[:, 1], -q[:, 0], np.full(len(q), z)], tk / m, col))
        if len(q) < 2: continue
        Q = S.smooth(np.c_[q[:, 1], -q[:, 0], tk / m]); a = len(s.F); s.tube(np.c_[Q[:, :2], np.full(len(Q), z)], rad, col, sides=8); k = len(Q) - 1; f = s.F[a]
        if len(f) == 2 * k * 8: W.append(np.tile(np.repeat(Q[1:, 2], 8), 2))
        else: W.append(np.linspace(0, Q[-1, 2], len(f)))
        for extra in s.F[a + 1:]: W.append(np.full(len(extra), 0. if extra is s.F[a + 1] else Q[-1, 2]))
        if back:                                                                   # a step onto the animal's own path
            c = [tuple(x) for x in p]
            for j in range(1, len(c)):
                if c[j] in c[:j] and c[j] != c[j - 1]: A, B = np.array(c[j - 1]) + off[i], np.array(c[j]) + off[i]; a = len(s.F); s.tube([(A[1], -A[0], z + .02), (B[1], -B[0], z + .02)], rad * 1.9, YEL * .8, GLOW, sides=8); W += [np.full(len(x), j / m) for x in s.F[a:]]
    return s, np.concatenate(W), heads
def frame(base, tb, u, extra=None, dots=.075):
    s = Scene(); t, w, heads = tb; F_ = np.concatenate(t.F)[w <= u + 1e-6]; C, M_ = np.concatenate(t.C)[w <= u + 1e-6], np.concatenate(t.M)[w <= u + 1e-6]; s.V, s.N, s.F, s.C, s.M, s.n = list(base.V), list(base.N), list(base.F), list(base.C), list(base.M), base.n
    if len(F_): s.V.append(np.concatenate(t.V)); s.N.append(np.concatenate(t.N)); s.F.append(F_ + s.n); s.C.append(C); s.M.append(M_); s.n += t.n
    for P, tk, col in heads:
        if 0 < u < tk[-1]: s.ball([np.interp(u, tk, P[:, k]) for k in range(3)], dots, col * .5 + .4, COAT, 8)
    extra(s, u) if extra else None; return s
def save(s, d, j, q, **k):
    from PIL import Image
    p = d / f"{j:03d}.png"; kk = dict(LIGHT, **k); cz = kk.pop("catch_z", -.52); render(s, p, int(SIZE[0] * K * (1 if q > .5 else .5)), int(SIZE[1] * K * (1 if q > .5 else .5)), eye_of(), CAM["look"], CAM["fov"], spp=int(18 + 46 * q), catch_z=cz, **kk); Image.open(p).save(p.with_suffix(".webp"), quality=90, method=2); p.unlink()
def folder(n): d = T / f"shot_{n}"; d.mkdir(exist_ok=True); [x.unlink() for x in d.glob("*")]; return d
star = lambda s, g, r=.42: (s.star(g[1], -g[0], r, .34, .47, S.GOLD), s.tube([(g[1], -g[0], 0), (g[1], -g[0], .34)], .05, S.GOLD))
ring = lambda s, g, z=.34: s.ring(g[1], -g[0], .36, .05, z, S.GOLD)
def run(n, base, tb, N, q, extra=None, **k):
    N = max(60, round(.6 * N))                                                    # 20 to 25 pictures a second at the speed the talk plays them
    N = N if q > .5 else 5; d = folder(n); t = time.time(); [save(frame(base, tb, j / (N - 1), extra), d, j, q, **k) for j in range(N)]; print(n, N, "frames", round(time.time() - t), "s", flush=True)
srt = lambda A: sorted(A, key=lambda x: x[1])


def make(n, q):
    if n in ("people", "rats"):
        A = F["animals"]; sp, col = (("human", HUM), ("rat", RAT))[n == "rats"]; b = S.room(np.array(A["walk"]), "maze" if n == "rats" else "vr"); star(b, A["goal"]); b.ball((A["spawn"][1], -A["spawn"][0], .14), .2, lin("#f4f4f4")); run(n, b, tubes(A[sp], [col] * len(A[sp]), .042, .28, back=True), 200, q, **(dict(catch_z=-2.5) if n == "rats" else {}))
    elif n in ("human", "legal"): A = F["swap"]; P = srt(A[n]); b = S.room(np.array(A["walk"])); star(b, A["goal"]); b.ball((A["spawn"][1], -A["spawn"][0], .14), .2, lin("#f4f4f4")); run(n, b, tubes([p for p, _ in P], [HUM if ok else LOST for _, ok in P], .042, .28), 170, q)
    elif n in ("ppo", "goalmap"): A = F["old"]; P = srt(A["ppo" if n == "ppo" else "bl8s"]); b = S.room(np.array(A["walk"])); star(b, A["goal"]); ring(b, A["moved"]); run(n, b, tubes([p for p, _ in P], [(PPO if n == "ppo" else BIO) if ok else LOST for _, ok in P], .028, .36), 200, q)
    elif n.startswith("dmg"):
        A = F["damage"]; d = A["runs"][{"dmg0": "0", "dmg20": "0.2", "dmg40": "0.4"}[n]]; W = np.array(A["walk"]); b = S.room(W); star(b, A["goal"]); P = srt(d["paths"])
        for c in d["lost"]:
            if W[c // 10, c % 10]: b.box((c % 10 - .47, -(c // 10) - .47, 0), (c % 10 + .47, -(c // 10) + .47, .014), lin("#7f97b8"), STONE, bevel=.005)
        run(n, b, tubes([p for p, _ in P], [BIO if ok else LOST for _, ok in P], .030, .36), 90, q)
    elif n == "life":
        A = F["life"]; W = np.array(A["walk"]); d = folder(n); t = time.time(); N = 44 if q > .5 else 2; j = 0
        for g in range(8):
            b = S.room(W); [ring(b, x) for x in A["goals"][:g]]; star(b, A["goals"][g]); tb = tubes(A["paths"]["curious"][g], [BIO] * len(A["paths"]["curious"][g]), .030, .34)
            for i in range(N): save(frame(b, tb, i / (N - 1)), d, j, q); j += 1
        print(n, j, "frames", round(time.time() - t), "s", flush=True)
    elif n in ("wire0", "wire1"):
        st = [x["pos"] for x in M["wired" if n == "wire1" else "steps"]]; b = S.room(np.array(M["walk"])); star(b, M["goal"]); col = BIO if n == "wire1" else lin("#3f4653"); hit = next((i for i in range(1, len(st)) if st[i] == st[i - 1]), None); m = len(st) - 1; h = M["steps"][hit - 1]["heading"] if hit else None
        def bump(s, u):
            if hit and u * m >= hit - .35: a = st[hit]; e = (a[1] + .60 * h[1], -(a[0] + .60 * h[0])); s.tube([(a[1], -a[0], .13), (*e, .13)], .10, lin("#ff2f4e"), GLOW); s.ball((*e, .13), .2, lin("#ff2f4e"), GLOW)
        run(n, b, tubes([st], [col], .10, 0, z0=.12), 130, q, bump)
    elif n == "plain":
        A = F["old"]; b = S.room(np.array(A["walk"])); star(b, A["goal"]); save(b, folder(n), 0, q); print(n)
    elif n in ("seek_old", "seek_new"):                                            # one lost goal: the tries one after the other; rings are the goals it remembers
        A = json.loads((T / "explore.json").read_text()); tr = A["shipped" if n == "seek_old" else "explorer+wire"]; b = S.room(np.array(A["walk"])); star(b, A["goal"]); [ring(b, m) for m in A["mem"] if A["walk"][m[0]][m[1]]]; parts, W, heads, k = Scene(), [], [], len(tr)
        for i, x in enumerate(tr):
            c = BIO if x["ok"] else lin("#8a63b8") if n == "seek_new" else LOST; t_, w_, h_ = tubes([x["path"]], [c], .045 if x["ok"] else .034, 0, z0=.06 + .025 * i); o = np.random.default_rng(i).uniform(-.26, .26, 2)
            t_.V = [v + [o[0], o[1], 0] for v in t_.V]; parts.V += t_.V; parts.N += t_.N; parts.F += [f + parts.n for f in t_.F]; parts.C += t_.C; parts.M += t_.M; parts.n += t_.n; W.append((i + w_) / k); heads += [(P + [o[0], o[1], 0], (i + tk) / k, col) for P, tk, col in h_]
        hs = [(P, tk, col) for P, tk, col in heads]; run(n, b, (parts, np.concatenate(W), []), 180, q, lambda s, u: [s.ball([np.interp(u, tk, P[:, j]) for j in range(3)], .13, lin("#ffffff"), COAT, 10) for P, tk, _ in hs if tk[0] <= u <= tk[-1]])
    elif n == "hill":
        d = folder(n); t = time.time(); times = np.arange(1.5, 19.5, 1 / 15) if q > .5 else (3.5, 7, 10, 14, 19); W = np.array(M["walk"]); lo, hi = lin("#46536b"), lin("#b45cff")
        for j, tt in enumerate(times):
            h, P = hill.state(M, float(tt)); s = Scene(); top = lambda r, c: max(h[int(a) * 10 + int(b)] for a in {np.floor(r), np.ceil(r)} for b in {np.floor(c), np.ceil(c)})
            for r in range(10):
                for c in range(10):
                    e = h[r * 10 + c] / hill.TOP; w = min(1., 1.2 * e) ** .8; s.box((c - .47, -r - .47, -.5), (c + .47, -r + .47, h[r * 10 + c]), (lo + (hi - lo) * w) * (1 if W[r][c] else .42), STONE, bevel=.03)
            s.star(M["goal"][1], -M["goal"][0], .42, top(*M["goal"]) + .30, top(*M["goal"]) + .43, S.GOLD); o = (5, 6); s.ring(o[1], -o[0], .36, .05, top(*o) + .12, S.GOLD) if tt > 7.4 else None
            if len(P) > 1: Q = np.concatenate([np.linspace(a, b, 5)[:-1] for a, b in zip(P, P[1:])] + [np.array(P[-1:])]); s.tube(S.smooth(np.array([(c, -r, top(r, c) + .22) for r, c in Q]), 2), .075, lin("#ffffff"), COAT)
            if tt > 10.4: r, c = P[-1]; s.ball((c, -r, top(r, c) + .2), .2, lin("#ffffff"))
            save(s, d, j, q)
        print(n, j + 1, "frames", round(time.time() - t), "s", flush=True)


if __name__ == "__main__":
    q = next((float(a[2:]) for a in sys.argv[1:] if a.startswith("q=")), 1.); [make(n, q) for n in sys.argv[1:] if not n.startswith("q=")]
