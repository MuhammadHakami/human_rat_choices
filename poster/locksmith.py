"""LS20 level 1, a real ARC-AGI-3 puzzle, in 3-D with the fly that played it: drawn from the recorded run (embodiome data/audit/fly_arc_ls20_20261225).   CUDA_VISIBLE_DEVICES=1 python poster/locksmith.py top | near | hero QUALITY [frames]   (notebook-venv)
  top    the whole run from above, every decision a frame -> talk/build/shot_ls_top
  near   the fly at the first drop of sugar, the camera coming closer -> talk/build/shot_ls_near
  hero   the poster's picture -> poster/build/r_locksmith.png
  level  the poster's level: the whole path, the fly at its first meal -> poster/build/r_ls_level.png
  mini   the first run of each of the four flies -> poster/build/r_ls_{full,notaste,nosmell,blind}.png"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent)); import scenes as S; from scenes import lin, EMB, OUT, R; from tracer import Scene, render, COAT, GLOW, LAMP, SLATE, STONE, WING
REC, CELL, SUGAR, KEYBLUE = EMB / "data/audit/fly_arc_ls20_20261225/rec", 6.0, "#ffc94a", "#1e93ff"; TB = R / "talk/build"
SYMBOL = [(0, 0), (0, 1), (0, 2), (1, 2), (2, 0), (2, 2)]                               # the key of the game, 3 x 3, as the goal shows it


SEED = 9                                                                                # the run that is drawn: the shortest of the ten (13 moves, and none is shorter)
def load(seed=SEED, who="full"): d = REC / f"{who}_{seed}"; z = {k: v for k, v in np.load(d / "run.npz").items()}; return d, z, json.loads((d / "result.json").read_text())
def world(z, i, wall=2.4, floor="#c9c8c4"):
    """The level at decision i: squares, turning tile, locked goal and what is left of the two drops, all as recorded."""
    occ, (r0, c0), turn, goal = np.pad(z["occ"], 1), z["spawn"], tuple(z["turn"]), tuple(z["goal"]); s = Scene(); X = lambda c: (c - c0) * CELL; Y = lambda r: (r0 - r) * CELL; h = CELL / 2; near = lambda r, c: any(0 <= r + a < occ.shape[0] and 0 <= c + b < occ.shape[1] and occ[r + a, c + b] for a in (-1, 0, 1) for b in (-1, 0, 1)); opened = bool(z["open"][i]); drops = z["drops"][i]
    for r in range(occ.shape[0]):
        for c in range(occ.shape[1]):
            a, b = r - 1, c - 1; x, y = X(b), Y(a)
            if occ[r, c]:
                col = lin("#17191d") if (a, b) == goal else lin(floor) if (a + b) % 2 else lin("#b3b2af"); s.box((x - h + .05, y - h + .05, -.5), (x + h - .05, y + h - .05, 0), col, STONE if (a, b) != goal else COAT, bevel=.10)
            elif near(r, c): s.box((x - h + .03, y - h + .03, -.5), (x + h - .03, y + h - .03, wall), lin("#39414f"), SLATE, bevel=.26)
    x, y = X(turn[1]), Y(turn[0]); u = CELL / 5                                                 # the white cross of the turning tile
    for dx, dy, q in ((0, 1, "#ffffff"), (0, 0, "#ffffff"), (1, 0, "#ffffff"), (-1, 0, "#cfcfcf"), (0, -1, "#cfcfcf")): s.box((x + (dx - .5) * u, y + (dy - .5) * u, 0), (x + (dx + .5) * u, y + (dy + .5) * u, .06), lin(q), LAMP)
    x, y = X(goal[1]), Y(goal[0])
    for r, c in SYMBOL: s.box((x + (c - 1.5) * .98, y + (.5 - r) * .98, 0), (x + (c - .5) * .98, y + (1.5 - r) * .98, .07), lin(KEYBLUE), GLOW if opened else LAMP)
    if not opened: [s.box((x - h + .12 + k * (2 * h - .24) / 5 - .14 + .28, y - h + .05, 0), (x - h + .12 + k * (2 * h - .24) / 5 + .42, y - h + .5, wall + .9), lin("#c9ccd2"), COAT, bevel=.08) for k in range(5)]; s.box((x - h + .05, y - h, wall + .4), (x + h - .05, y - h + .55, wall + .95), lin("#c9ccd2"), COAT, bevel=.1)      # the locked doorway, as bars
    for k, cell in enumerate((turn, goal)):
        if drops[k]: eaten = min(1., .03 * float((z["feed"][:i + 1] & z["sugar"][:i + 1] & np.array([bool(q[0]) == (k == 0) for q in z["drops"][:i + 1]])).sum())); rad = 1.35 * (1 - .9 * eaten) ** .5; s.ball((X(cell[1]), Y(cell[0]), .03), rad, lin(SUGAR), COAT, n=30, squash=.26)
    return s, X, Y
PARTS = {}
def fly(s, d, j):
    """scenes.add_fly, with the surface normals worked out once and then turned with each part."""
    if d not in PARTS:
        m, q = np.load(d / "fly_mesh.npz"), np.load(d / "fly_pose.npz"); L = []
        for k, g in enumerate(m["ids"]):
            v, f, name = m[f"v{g}"], m[f"f{g}"], str(m[f"n{g}"]); fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); _, inv = np.unique(np.round(v, 5), axis=0, return_inverse=True); inv = inv.ravel(); n = np.zeros((inv.max() + 1, 3)); [np.add.at(n, inv[f[:, a]], fn) for a in range(3)]; n = n[inv]; n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
            wing = "wing" in name; L.append((v, f, n, lin("#e9eef5") if wing else next(lin(c) for a, c in S.BODY.items() if a in name), WING if wing else 4 if "eye" in name else COAT, name))
        PARTS[d] = L, q["xpos"], q["xmat"]
    L, xp, xm = PARTS[d]; eyes = {}
    for k, (v, f, n, col, mat, name) in enumerate(L):
        Q = xm[j, k].reshape(3, 3).T; w = v @ Q + xp[j, k]; s.add(w, f, col, mat, n @ Q)
        if "eye" in name: q = np.linalg.lstsq(np.c_[2 * w, np.ones(len(w))], (w ** 2).sum(1), rcond=None)[0][:3]; a = w - q; a = (a / np.linalg.norm(a, axis=1, keepdims=True)).mean(0); eyes[name[4]] = (q, a / np.linalg.norm(a))
    return eyes
def trail(s, z, i, rad=.30, z0=.10, hue="#a04be0"): P = z["xy"][:max(3, i):4]; s.tube(np.c_[P, np.full(len(P), z0)], rad, lin(hue), COAT, 8)
LIGHT = dict(tex=1 / 6, sun=(-.45, -.4, .8), sun_col=(2.2, 2.1, 1.95), sun_r=.16, zen=(.72, .82, 1.02), hor=(.50, .56, .68), exposure=.74)
def topcam(X, Y): c = np.array([X(5.5), Y(5.65), 0.]); e, az = np.radians(63), np.radians(-90); return c + 200 * np.array([np.cos(az) * np.cos(e), np.sin(az) * np.cos(e), np.sin(e)]), c, 17.3
def frames(name, n): d = TB / f"shot_{name}"; d.mkdir(parents=True, exist_ok=True); [p.unlink() for p in d.glob("*.jpg") if int(p.stem) >= n]; return d
def jpg(png, dst): from PIL import Image; im = Image.open(png).convert("RGBA"); b = Image.new("RGBA", im.size, (13, 16, 34, 255)); b.alpha_composite(im); b.convert("RGB").save(dst, quality=93); png.unlink()


if __name__ == "__main__":
    what, q = sys.argv[1], float(sys.argv[2]); d, z, res = load(); n = len(z["xy"]); fr = z["frame"]; m = len(fr)
    if what == "top":
        sel = [int(a) for a in sys.argv[3:]] or list(range(m)); out = frames("ls_top", m); w, h = (864, 900) if q > .5 else (480, 500)
        for j in sel: i = int(fr[j]); s, X, Y = world(z, i); trail(s, z, i); fly(s, d, j); eye, look, fov = topcam(X, Y); t = out / f"{j:04d}.png"; render(s, t, w, h, eye, look, fov, spp=int(24 + 32 * q), catch_z=-.6, **LIGHT); jpg(t, out / f"{j:04d}.jpg")
        X, Y = (lambda c: (c - z["spawn"][1]) * CELL), (lambda r: (z["spawn"][0] - r) * CELL); eye, look, fov = topcam(X, Y); (TB / "ls_cam.json").write_text(json.dumps(dict(eye=eye.tolist(), look=look.tolist(), fov=fov, w=w, h=h)))
    elif what == "level":
        t0 = int(np.flatnonzero(z["feed"])[0]); s, X, Y = world(dict(z, open=np.ones(len(z["open"]), bool)), 0); trail(s, z, len(z["xy"]), rad=.36, z0=.12); fly(s, d, t0 + 8); eye, look, fov = topcam(X, Y); render(s, OUT / "r_ls_level.png", int(700 + 1900 * q), int(730 + 1980 * q), eye, look, fov, spp=int(32 + 340 * q), catch_z=-.6, **LIGHT)
    elif what == "mini":
        for who in ("full", "notaste", "nosmell", "blind"):
            d, z, _ = load(0, who); s, X, Y = world(z, len(z["xy"]) - 1); trail(s, z, len(z["xy"]), rad=.42, z0=.12, hue="#a04be0" if who == "full" else S.DIMX); eye, look, fov = topcam(X, Y); render(s, OUT / f"r_ls_{who}.png", int(400 + 500 * q), int(417 + 521 * q), eye, look, fov, spp=int(32 + 260 * q), catch_z=-.6, **LIGHT)
    elif what in ("near", "hero"):                                                              # low over the floor, at the first drop: the fly comes, tastes, eats
        t0 = int(np.flatnonzero(z["sugar"])[0]); a, b = max(0, t0 - 62), min(m - 1, t0 + 42); sel = [int(q_) for q_ in sys.argv[3:]] or ([t0 - a + 13] if what == "hero" else list(range(b - a + 1))); out = frames("ls_near", b - a + 1) if what == "near" else None; X = lambda c: (c - z["spawn"][1]) * CELL; Y = lambda r: (z["spawn"][0] - r) * CELL; drop = np.array([X(z["turn"][1]), Y(z["turn"][0]), .5]); go = z["xy"][t0] - z["xy"][max(0, t0 - 40)]; az0 = np.arctan2(go[1], go[0])      # from the front: it walks towards the camera
        for k in sel:
            i = a + k; u = min(1., k / max(1, t0 - a)); u = u * u * (3 - 2 * u); s, _, _ = world(z, i, wall=6.0); trail(s, z, max(4, min(i, t0) - 15), rad=.10, z0=.04); eyes = fly(s, d, int(np.argmin(np.abs(fr - i)))); body = np.array([*z["xy"][i], 1.0]); c = body * (.30 + .32 * u) + drop * (.70 - .32 * u); e, az, dist = np.radians(34 - 8 * u), az0 + .62 - .22 * u + .003 * max(0, k - (t0 - a)), 11.5 - 4.6 * u; eye = c + dist * np.array([np.cos(az) * np.cos(e), np.sin(az) * np.cos(e), np.sin(e)])
            kw = dict(LIGHT, exposure=.62, hor=(.66, .72, .86), zen=(.95, 1.05, 1.3), sun=(-.5, -.3, .82), sun_col=(2.9, 2.72, 2.4), sun_r=.12)
            if what == "near": t = out / f"{k:04d}.png"; render(s, t, *((1600, 900) if q > .5 else (640, 360)), eye, c + [0, 0, .5], 54, spp=int(28 + 90 * q), lens=.02, focus=dist, eyes=(*eyes["l"], *eyes["r"]), **kw); jpg(t, out / f"{k:04d}.jpg")
            else: rt = np.array([-np.sin(az), np.cos(az), 0]); e, dist = np.radians(31), 7.4; eye = c + dist * np.array([np.cos(az) * np.cos(e), np.sin(az) * np.cos(e), np.sin(e)]) + .45 * rt; c = c + .45 * rt; render(s, OUT / "r_locksmith.png", int(1300 + 2900 * q), int(750 + 1673 * q), eye, c + [0, 0, .75], 60, spp=int(40 + 360 * q), lens=.02, focus=dist, eyes=(*eyes["l"], *eyes["r"]), **kw)
    print(what, "done")
