"""The circuit's eye on real photographs: can it tell from them that the way ahead is blocked, and do its sparse Kenyon cells help?   python -I tools/eye_on_photos.py prep | prereg | run      (numpy, pillow; CPU)
Pictures: TUM RGB-D, freiburg2_pioneer_slam (Sturm et al., IROS 2012; CC BY 4.0): a Pioneer robot drives through a real hall with a colour and a depth camera. Not redistributed here.
Eye: as in the circuit. Grey, 64 x 36 pixels, averaged to 9 x 16 = 144 numbers. Every photograph gives five viewing directions (five 16:9 windows side by side).
Two readers learn from the same 8,192 lessons with the same local delta rule (rate .03, light adaptation as in tools/eye_to_map.mjs; every other lesson is a blocked view, since bumps are rare and matter):
  linear   one unit on the 144 numbers;   sparse   one unit on 2,048 cells, each wired to 7 random inputs, of which the 71 most driven fire: the insect mushroom body's layout and the circuit's own numbers.
Teacher: in the maze it was the agent's own bump; a recorded drive has none, so here the depth camera says whether something stands in that direction within REACH metres."""
import hashlib, json, subprocess, sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]; O = R / "data/audit/v4n_eye_on_photos_20261224"; RAW = Path.home() / "Documents/papers/embodiome/data/external/tum_rgbd/pioneer_slam"; CACHE = RAW.parent / "pioneer_slam_eye.npz"
REACH, TEACH, GAP, LESSONS, LR, SEEDS, BLOCK, K, FIRE, IN = 1.5, .60, 5., 8192, .03, 10, 5., 2048, 71, 7; CW, CH, OFF = 400, 225, (0, 60, 120, 180, 240); sig = lambda z: 1 / (1 + np.exp(-z))
def listing(n): return [(float(a), b) for a, b in (l.split()[:2] for l in (RAW / n).read_text().splitlines() if l and l[0] != "#")]
def prep():
    from PIL import Image
    D = listing("depth.txt"); dt = np.array([a for a, _ in D]); L = listing("rgb.txt"); X, N, T, W, F = [], [], [], [], []
    for a, f in L[::3]:                                                            # ten pictures a second
        j = int(np.argmin(abs(dt - a)))
        if abs(dt[j] - a) > .03: continue
        g = np.asarray(Image.open(RAW / f).convert("L")); z = np.asarray(Image.open(RAW / D[j][1]), float) / 5000
        for o in OFF:
            w = z[150:290, o + CW // 2 - 70:o + CW // 2 + 70]; ok = w > 0          # the middle of this view, above the floor
            if ok.mean() < .25: continue                                           # the depth camera is blind here: no teacher
            c = np.asarray(Image.fromarray(g[130:130 + CH, o:o + CW]).resize((64, 36), Image.BOX), float); X.append((2 * (c / 255).reshape(9, 4, 16, 4).mean((1, 3)) - 1).ravel()); N.append(np.percentile(w[ok], 10)); T.append(a - L[0][0]); W.append(o); F.append(f)
    np.savez_compressed(CACHE, X=np.array(X, np.float32), near=np.array(N), t=np.array(T), off=np.array(W), files=np.array(F), end=L[-1][0] - L[0][0]); print(len(X), "views")
def reader(X, y, seed, sparse, shift=0):
    g = np.random.default_rng(seed); y = np.roll(y, shift); X = (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + .05) if sparse else X; mu, va = np.zeros(144), np.full(144, .01); J = np.zeros((K, 144))
    if sparse:
        for k in range(K): J[k, g.choice(144, IN, replace=False)] = g.choice([-1, 1], IN)
    def cells(p):
        if not sparse: return p
        u = p @ J.T; return (u >= np.partition(u, -FIRE, axis=-1)[..., [-FIRE]]) * .5
    w, b, sides = np.zeros(K if sparse else 144), 0., (np.flatnonzero(~y), np.flatnonzero(y))
    for n in range(LESSONS): i = int(g.choice(sides[n % 2])); k = 1 / min(n + 2, 500); d = X[i] - mu; mu += k * d; va += k * (d * d - va); p = cells((X[i] - mu) / (np.sqrt(va) + .01)); e = LR * (float(y[i]) - sig(w @ p + b)); w += e * p; b += e
    return lambda Q: cells((((Q - Q.mean(1, keepdims=True)) / (Q.std(1, keepdims=True) + .05) if sparse else Q) - mu) / (np.sqrt(va) + .01)) @ w + b
def bal(z, y): return 50 * ((z[y] > 0).mean() + (z[~y] <= 0).mean())
def auc(z, y): r = np.argsort(np.argsort(z)); n = y.sum(); return 100 * (r[y].sum() - n * (n - 1) / 2) / (n * (~y).sum())
if __name__ == "__main__":
    c = sys.argv[1]
    if c == "prep": prep(); sys.exit()
    Z = np.load(CACHE); X, near, t = Z["X"].astype(float), Z["near"], Z["t"]; y = near < REACH; e = float(Z["end"]) * TEACH; a, b = t <= e, t > e + GAP
    if c == "prereg":
        assert not (O / "results.json").exists()
        (O / "PROTOCOL.json").write_text(json.dumps(dict(registered_utc=subprocess.run(["date", "-u", "+%Y-%m-%dT%H:%M:%SZ"], capture_output=True, text=True).stdout.strip(), question="The circuit has only seen a simulated maze. Can its eye, with a local learning rule, tell from real photographs that the way is blocked, and does the sparse Kenyon-cell layer read them better than a plain linear unit?",
            data="TUM RGB-D freiburg2_pioneer_slam, CC BY 4.0", teaching=dict(views=int(a.sum()), blocked=float(y[a].mean())), test=dict(views=int(b.sum()), note="the last 40% of the drive after a gap of 5 s; none of its labels or scores has been looked at"),
            seen_before="a first registration (void_first/) was withdrawn before its test was run: its pilot had one blocked picture in 90 and could measure nothing. exploration_teaching_part_only.py then compared, inside the first 60% of the drive only and in five contiguous folds, three distances (1.5, 2, 2.5 m) and three readers. At 1.5 m: linear 65.7% balanced accuracy, AUC 74; sparse 70.2%, AUC 84. The sparse cells were ahead at every distance",
            unit=f"blocks of {BLOCK:.0f} s of the test drive; mean over {SEEDS} runs with their own wiring and lesson order; 95% bootstrap over blocks",
            predictions=dict(P1="PRIMARY: sparse cells, unseen part: ranking (AUC) with an interval above 60", P2="sparse cells: balanced accuracy with an interval above 50%", P3="sparse minus linear, AUC: above 0 (interval reported)", P4="sparse cells above the same reader taught with shifted outcomes, AUC, interval of the difference above 0"),
            limits="one hall and one robot, and the later part can show objects seen earlier; it reads one fact from a picture and does not steer the robot", sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), indent=1)); print(json.dumps({k: v for k, v in json.loads((O / "PROTOCOL.json").read_text()).items() if k in ("registered_utc", "teaching", "test")}))
    elif c == "run":
        assert (O / "PROTOCOL.json").exists(); Q, yt, blk = X[b], y[b], (t[b] // BLOCK).astype(int); S = {n: np.array([reader(X[a], y[a], s, sp, sh)(Q) for s in range(SEEDS)]) for n, sp, sh in (("sparse", True, 0), ("linear", False, 0), ("shifted", True, int(a.sum() // 2)))}
        U = np.unique(blk); g = np.random.default_rng(0); f = {"auc": auc, "balanced": bal}; bo = []
        while len(bo) < 1500:
            m = np.concatenate([np.flatnonzero(blk == u) for u in g.choice(U, len(U))])
            if 10 < yt[m].sum() < len(m) - 10: bo.append({(n, k): np.mean([h(z[m], yt[m]) for z in S[n][:4]]) for n in S for k, h in f.items()})
        q = lambda v: [round(float(np.quantile(v, x)), 1) for x in (.025, .975)]; M = lambda n, k: float(np.mean([f[k](z, yt) for z in S[n]])); r = dict(views=len(yt), blocked=round(float(yt.mean()), 3), blocks=len(U), **{n: {k: [round(M(n, k), 1), *q([x[n, k] for x in bo])] for k in f} for n in S}, sparse_minus_linear={k: [round(M("sparse", k) - M("linear", k), 1), *q([x["sparse", k] - x["linear", k] for x in bo])] for k in f}, sparse_minus_shifted={k: [round(M("sparse", k) - M("shifted", k), 1), *q([x["sparse", k] - x["shifted", k] for x in bo])] for k in f})
        r["verdicts"] = dict(P1=r["sparse"]["auc"][1] > 60, P2=r["sparse"]["balanced"][1] > 50, P3=r["sparse_minus_linear"]["auc"][0] > 0, P4=r["sparse_minus_shifted"]["auc"][1] > 0); (O / "results.json").write_text(json.dumps(r, indent=1)); np.savez_compressed(CACHE.with_name("pioneer_slam_read.npz"), z=S["sparse"].mean(0), y=yt, near=near[b], t=t[b], off=Z["off"][b], files=Z["files"][b]); print(json.dumps(r))
