"""Real ARC-AGI-3 levels in 3-D with the walks recorded in them (embodiome data/audit/fly_arc_levels_20261225; arc_fly/boards.py knows the levels).   CUDA_VISIBLE_DEVICES=1 python poster/levels.py still|clip LEVEL SEED QUALITY [frames]   (notebook-venv)
  still   the level with the whole path of one run -> poster/build/r_lv_LEVEL.png
  clip    the run from above, at most 220 pictures -> talk/build/shot_lv_LEVEL/*.jpg and clip.json (which move of the game each picture belongs to)"""
import json, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent)); import locksmith as K; from scenes import lin, EMB, OUT, R; from tracer import Scene, render, COAT, GLOW, LAMP, SLATE, STONE
sys.path.insert(0, str(EMB)); os.chdir(EMB); from arc_fly import boards as B; REC, CELL, TB = EMB / "data/audit/fly_arc_levels_20261225/rec", 6.0, R / "talk/build"
PAL = json.loads((R / "site/data/fly/fly.json").read_text())["palette"]; TURN = [[None, 0, None], [1, 0, 0], [None, 1, None]]; PAINT = [[9, 14, 14], [9, 0, 8], [12, 12, 8]]; SHAPE = [[0, None, None], [None, 0, 0], [None, 0, None]]; GUARD = dict(charger="#f93c31", patrol="#ff851b", follower="#8f1230")


class Run:
    """One recorded run, picture by picture. A picture is a decision (30 ms) or a moment of a spring's throw."""
    def __init__(s, level, seed):
        s.level = level; d = s.dir = REC / f"{level.replace('#', '_')}_{seed}"; z = s.z = {k: v for k, v in np.load(d / "run.npz").items()}; s.res = json.loads((d / "result.json").read_text()); s.js = {k: json.loads(str(z[k])) for k in ("drops", "shut", "key", "guards")}; xy, lives = z["xy"], z["lives"]; n = len(xy); far = np.linalg.norm(np.diff(xy, axis=0), axis=1) > 3.; s.of = []      # of[picture] = decision
        for i in range(n):
            if i and far[i - 1] and lives[i] == lives[i - 1]: s.of += [i] * 11
            s.of.append(i)
        extra = len(z["xpos"]) - len(s.of); s.of += [n - 1] * max(0, extra); s.of = np.array(s.of[:len(z["xpos"])]); assert abs(extra) <= 11, (level, extra)
        s.b = B.board(level); s.bodies = z["xpos"][:, 0, :2]; s.life0 = [0]
        for i in range(1, n):
            if lives[i] != lives[i - 1]: s.life0.append(i)
    def tiles(s, i):
        """The key tiles at decision i; some of them move one square with every move of the game."""
        b = B.board(s.level); a = max(q for q in s.life0 if q <= i); k = int(s.z["moves"][i]) - (int(s.z["moves"][a]) if a else 0); [m.step() for _ in range(k) for m in b.g.wsoslqeku]; return {n: [p for p, _ in v] for n, v in b.tiles().items()}
def glyph(s, x, y, px, u, z1=.07, mat=LAMP, z0=0.):
    m = len(px)
    for r, row in enumerate(px):
        for c, q in enumerate(row):
            if q is not None and q >= 0: s.box((x + (c - m / 2) * u, y + (m / 2 - 1 - r) * u, z0), (x + (c + 1 - m / 2) * u, y + (m / 2 - r) * u, z1), lin(PAL[q]), mat)
def world(run, i, wall=2.2):
    b = run.b; occ = np.pad(b.occ, 1); r0, c0 = b.start; s = Scene(); X = lambda c: (c - c0) * CELL; Y = lambda r: (r0 - r) * CELL; h = CELL / 2; H, W = occ.shape; near = lambda r, c: any(0 <= r + a < H and 0 <= c + q < W and occ[r + a, c + q] for a in (-1, 0, 1) for q in (-1, 0, 1)); tu = b.hop == 2; shut = {tuple(q) for q in run.js["shut"][i]}
    for r in range(H):
        for c in range(W):
            p = (r - 1, c - 1); x, y = X(p[1]), Y(p[0])
            if occ[r, c]:
                goal, start = p in b.goals, p == b.start; col = "#4fcc30" if tu and goal else "#1e93ff" if tu and start else "#17191d" if goal else ("#f4f3ee" if p[0] % 2 == p[1] % 2 == 0 else "#a7a9ab") if tu else ("#c9c8c4" if (p[0] + p[1]) % 2 else "#b3b2af"); s.box((x - h + .05, y - h + .05, -.5), (x + h - .05, y + h - .05, 0), lin(col), LAMP if tu and (goal or start) else COAT if goal else STONE, bevel=.10)
            elif near(r, c): s.box((x - h + .03, y - h + .03, -.5), (x + h - .03, y + h - .03, wall), lin("#39414f"), SLATE, bevel=.26)
    if not tu:
        for n, v in run.tiles(i).items():
            for r, c in v: glyph(s, X(c), Y(r), dict(turn=TURN, colour=PAINT, shape=SHAPE)[n], 1.15)
        for r, c in b.refills(): x, y = X(c), Y(r); [s.box((x + a, y + q, 0), (x + a2, y + q2, .06), lin("#ffdc00"), LAMP) for a, q, a2, q2 in ((-1.9, -1.9, 1.9, -1.2), (-1.9, 1.2, 1.9, 1.9), (-1.9, -1.2, -1.2, 1.2), (1.2, -1.2, 1.9, 1.2))]
        for (r, c), (dr, dc) in b.spring_dir.items():                                       # a sprung plate with chevrons pointing where it throws
            x, y = X(c), Y(r); s.box((x - 2.6, y - 2.6, 0), (x + 2.6, y + 2.6, .10), lin("#59626e"), COAT, bevel=.06); f = np.array([dc, -dr], float); g = np.array([-f[1], f[0]])
            for k in (-1.25, 0., 1.25): m = np.array([x, y]) + f * (k + .55); s.tube([(*(m - .95 * f + 1.5 * g), .16), (*m, .16), (*(m - .95 * f - 1.5 * g), .16)], .19, lin("#f2f4f7"), COAT, 8)
        for q, goal in enumerate(b.goals):
            x, y = X(goal[1]), Y(goal[0]); shape, turn, col = b.g.ijessuuig[b.g.ldxlnycps[q]].pixels, b.g.ehwheiwsk[q], b.g.tnkekoeuk[b.g.yjdexjsoa[q]]; px = np.rot90(np.where(np.asarray(shape) >= 0, col, -1), -turn); glyph(s, x, y, px.tolist(), .98, mat=LAMP if goal in shut else GLOW)
            if goal in shut:
                for a, e in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    k = (goal[0] + a, goal[1] + e)
                    if 0 <= k[0] < 12 and 0 <= k[1] < 12 and b.occ[k] and k not in b.goals:
                        f = np.array([e, -a], float); g = np.array([-f[1], f[0]]); m = np.array([x, y]) + f * (h - .3)
                        for t in np.linspace(-2.4, 2.4, 5): w = m + g * t; s.box((w[0] - .16, w[1] - .16, 0), (w[0] + .16, w[1] + .16, wall + .8), lin("#c9ccd2"), COAT, bevel=.08)
                        l, u = np.minimum(m - g * 2.9, m + g * 2.9), np.maximum(m - g * 2.9, m + g * 2.9); s.box((l[0] - .2, l[1] - .2, wall + .3), (u[0] + .2, u[1] + .2, wall + .85), lin("#c9ccd2"), COAT, bevel=.1)
    for n, (r, c), rot in run.js["guards"][i]:                                             # a guard: a block with a bright eye on the side it faces
        x, y = X(c), Y(r); f = {0: (0, 1), 90: (1, 0), 180: (0, -1), 270: (-1, 0)}[rot % 360]; s.box((x - 2., y - 2., .02), (x + 2., y + 2., 2.6), lin(GUARD[n]), COAT, bevel=.45); s.ball((x + 1.95 * f[0], y + 1.95 * f[1], 1.6), .62, lin("#ffffff"), GLOW)
    for r, c in run.js["drops"][i]: s.ball((X(c), Y(r), .06), 1.25, lin(K.SUGAR), COAT, n=22, squash=.30)
    return s, X, Y
def fly(s, run, k):
    """The scanned body in its recorded pose; its parts are those saved with study I."""
    if run.dir not in K.PARTS:
        d0 = K.REC / f"full_{K.SEED}"
        if d0 not in K.PARTS: K.fly(Scene(), d0, 0)
        K.PARTS[run.dir] = K.PARTS[d0][0], run.z["xpos"], run.z["xmat"]
    return K.fly(s, run.dir, k)
def camera(run, W, H):
    b = run.b; rr, cc = np.where(np.pad(b.occ, 1)); rr, cc = rr - 1, cc - 1; r0, c0 = b.start; x = (np.array([cc.min() - 1.7, cc.max() + 1.7]) - c0) * CELL; y = (r0 - np.array([rr.max() + 1.7, rr.min() - 1.7])) * CELL; c = np.array([x.mean(), y.mean(), 0.]); e = np.radians(62); D = 420.; eye = c + D * np.array([0, -np.cos(e), np.sin(e)]); f = -np.array([0, -np.cos(e), np.sin(e)]); u = np.cross([1., 0, 0], f); P = np.array([(a, q, t) for a in x for q in y for t in (0, 3.)]) - eye; d = P @ f; tx, ty = np.abs(P[:, 0] / d).max(), np.abs(P @ u / d).max(); return eye, c, float(2 * np.degrees(np.arctan(max(tx, ty * W / H) * 1.01)))
def path(s, run, upto, rad=.30, hue="#a04be0"):
    """The walk so far in this life; the end of a throw starts a new piece."""
    i = run.of[upto]; a = max(q for q in run.life0 if q <= i); p0 = int(np.flatnonzero(run.of == a)[0]); P = run.bodies[p0:max(p0 + 2, upto):4]
    if len(P) > 2: s.tube(np.c_[P, np.full(len(P), .10)], rad, lin(hue), COAT, 8)


if __name__ == "__main__":
    what, level, seed, q = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]); run = Run(level, seed); n = len(run.of); tag = level.replace("#", "_")
    if what == "still":
        eat = [k for k in range(n) if run.z["eat"][run.of[k]]]; W, H = int(500 + 900 * q), int(500 + 900 * q); a = run.life0[-1]; s, X, Y = world(run, a + 1); s2 = s; path(s, run, n - 1, .42, "#a04be0" if run.res["solved"] else "#a596bd"); eye, look, fov = camera(run, W, H); render(s, OUT / f"r_lv_{tag}.png", W, H, eye, look, fov, spp=int(30 + 260 * q), catch_z=-.6, **K.LIGHT)
    else:
        N = min(220, n // 2); pick = np.unique(np.linspace(0, n - 1, N).round().astype(int)); out = K.frames(f"lv_{tag}", len(pick)); W, H = (720, 720) if q > .5 else (360, 360); eye, look, fov = camera(run, W, H); sel = [int(a) for a in sys.argv[5:]] or range(len(pick))
        for j in sel: k = int(pick[j]); s, X, Y = world(run, run.of[k]); path(s, run, k); fly(s, run, k); t = out / f"{j:04d}.png"; render(s, t, W, H, eye, look, fov, spp=int(20 + 24 * q), catch_z=-.6, **K.LIGHT); K.jpg(t, out / f"{j:04d}.jpg")
        z = run.z; (out / "clip.json").write_text(json.dumps(dict(level=level, seed=seed, solved=run.res["solved"], moves_total=run.res["moves"], best=len(B.BEST[level]), move=[int(z["moves"][run.of[k]]) for k in pick], lives=[int(z["lives"][run.of[k]]) for k in pick], second=[round(float(run.of[k]) * .03, 2) for k in pick], eat=[bool(z["eat"][run.of[k]]) for k in pick], energy=[round(float(z["energy"][run.of[k]]), 2) for k in pick])))
    print(what, level, "done")
