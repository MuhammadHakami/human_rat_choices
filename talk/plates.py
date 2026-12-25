"""The film's camera moves, path traced on the GPU from recorded data.   CUDA_VISIBLE_DEVICES=1 python talk/plates.py in | out | fly | tu93 QUALITY [NAME]   (notebook-venv; after poster/data.py, talk/moment.mjs, talk/film_data.py; mazes in motion: talk/mazes.py)
  in      from above the curtained room down to the agent's own camera (cell, heading, field of view and eye height of the simulator); out: the same way back, with the path the wired agent then took
  fly     TU93, a real ARC-AGI-3 level: down to the walking fly in its recorded poses, along with it, then closer until its eye fills the frame
  tu93    one recorded walk through that level seen from above, its path growing: fearoff, both, blind, memory, alone, naive"""
import json, sys
from pathlib import Path
import numpy as np
H_ = Path(__file__).resolve().parent; sys.path[:0] = [str(H_.parent / "poster"), str(H_)]
import scenes as S
from tracer import render, COAT, GLOW
T = H_ / "build"; F = json.loads((T / "film.json").read_text()); M = json.loads((T / "moment.json").read_text()); lin = S.lin
def ease(x): x = min(1., max(0., x)); return x * x * x * (10 - 15 * x + 6 * x * x)
def frames(name, n): d = T / name; d.mkdir(exist_ok=True); [q.unlink() for q in d.glob("*")]; return d


def keep(p):
    """Store a frame with its transparency."""
    from PIL import Image
    Image.open(p).save(p.with_suffix(".webp"), quality=90, method=2); p.unlink()
def best_stretch(z):
    """The video frame where the fly walks down the middle of a corridor, straight, with two open cells ahead: room for the camera."""
    fr, hd, xy, occ, sp, cell = z["frame"], np.unwrap(z["hd"]), z["xy"], z["occ"], z["spawn"], float(z["cell_mm"]); best = (-1e9, 0)
    for i in range(50, len(fr) - 6):
        t = fr[i]; h = hd[t]; r, c = sp[0] - xy[t, 1] / cell, sp[1] + xy[t, 0] / cell; k = int(round(h / (np.pi / 2))) % 4; dr, dc = ((0, 1), (-1, 0), (0, -1), (1, 0))[k]; R0, C0 = int(round(r)), int(round(c)); free = 0
        while free < 4 and 0 <= R0 + dr * (free + 1) < occ.shape[0] and 0 <= C0 + dc * (free + 1) < occ.shape[1] and occ[R0 + dr * (free + 1), C0 + dc * (free + 1)]: free += 1
        side = abs((c - C0) if dc == 0 else (r - R0)) * cell; off = abs(np.angle(np.exp(1j * (h - k * np.pi / 2)))); wob = hd[fr[max(0, i - 30)]:t + 1].std()
        if free >= 2: score = -side * 1.2 - 5 * off - 2.5 * wob + .3 * free; best = max(best, (score, i))
    return best[1]

if __name__ == "__main__":
    what, q = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 1.
    if what in ("in", "out"):                                                    # the view of talk/build/moment.json, step 7: cell (4, 6), facing south; the maze stands in its curtained room, one module of space around it, as in the agents' simulator
        k = 7; (r, c), (dr, dc) = M["steps"][k]["pos"], M["steps"][k]["heading"]; e1 = np.array([c, -r, .25]); f1 = np.array([dc, -dr, 0.]); n = int((150 if what == "in" else 165) * (1 if q > .5 else .1)); d = frames(f"shot_{what}", n); P = np.array([[p["pos"][1], -p["pos"][0]] for p in M["wired"][k:]], float)
        e0, l0 = np.array([4.5, 8.8, 12.6]), np.array([4.5, -4.3, 0.]); fine = S.smooth(P); L_ = dict(sun=(-.30, -.35, .9), sun_col=(1.75, 1.66, 1.5), sun_r=.22, zen=(1.0, 1.05, 1.15), hor=(.55, .60, .70), exposure=.80)
        for j in range(n):
            u = j / (n - 1); u = u if what == "in" else 1 - u; g = ease(u); hi = 1 - g; e = e0 + (e1 - e0) * np.array([ease(u * 1.15), g, g]); look = l0 + (e1 + 3 * f1 - l0) * ease(u * 1.05); look[2] = l0[2] + (.25 - l0[2]) * ease(u * 1.05); fov = 40 + 70 * ease((u - .35) / .65)
            s = S.room(np.array(M["walk"]), stage="all"); gy, gx = M["goal"]; s.star(gx, -gy, .42, .34, .47, S.GOLD); s.tube([(gx, -gy, 0), (gx, -gy, .34)], .05, S.GOLD)
            if what == "out":
                w = max(0., min(1., (j / (n - 1) - .42) / .5)); m = min(len(fine), max(2, int(1 + w * (len(fine) - 1)) + 1)); s.tube(np.c_[fine[:m], np.full(m, .10)], .07, lin("#4fae3a")) if w > 0 else None; tip = fine[m - 1] if w > 0 else P[0]; s.ball((*tip, .16), .2 * min(1, 3 * hi), lin("#2b7bd6")) if hi > .12 else None
            elif hi > .06: s.ball((c, -r, .12), .2 * min(1, 2.5 * hi), lin("#2b7bd6"))
            render(s, d / f"{j:03d}.png", int(1920 * (.7 if q > .5 else .4)), int(1080 * (.7 if q > .5 else .4)), e, look, fov, spp=int(16 + 34 * q), **L_); keep(d / f"{j:03d}.png")
        print(what, n)
    elif what == "fly":                                                          # TU93 level 1: down from the whole maze to the walking fly, along with it, then to its eye
        d0, z = S.tu93_rec("fearoff"); n0, n1 = (165, 105) if q > .5 else (11, 8); d = frames("shot_fly", n0 + n1); w, h = (1600, 900) if q > .5 else (768, 432); fr, xy_, hd_ = z["frame"], z["xy"], z["hd"]; run = best_stretch(z); i1 = run; i0 = max(0, i1 - int(n0 * .30)); sel = [int(a) for a in sys.argv[3:]] or range(n0 + n1)
        sm = lambda A, i, k=9: np.mean([A[max(0, min(len(A) - 1, i + o))] for o in range(-k, k + 1)], 0); hd1 = float(hd_[fr[i1]]); L_ = dict(tex=1 / 6, sun=(.42 * np.cos(hd1 + .45), .42 * np.sin(hd1 + .45), .88), sun_col=(2.9, 2.72, 2.4), sun_r=.12, zen=(.95, 1.05, 1.3), hor=(.66, .72, .86), exposure=.63)
        for j in sel:
            i = i0 + round((i1 - i0) * min(1, j / (n0 - 1))); u = ease(j / (n0 * .80)) if j < n0 else 1.; e2 = ease((j - n0) / (n1 - 1)) if j >= n0 else 0.; s, lv, X, Y = S.tu93_world(1); eyes = S.add_fly(s, i, d0); t = int(fr[i]); P = xy_[:max(2, t - 26):6]; s.tube(np.c_[P, np.full(len(P), .16)], .15, lin("#a04be0"), COAT, 10)
            mid = np.array([X(5), Y(5), 0.]); fly = np.array([*sm(xy_[fr], i), 1.1]); mix = lambda a, b, v: a + (b - a) * v; far_ = mid + 330 * np.array([np.cos(np.radians(-80)) * np.cos(np.radians(58)), np.sin(np.radians(-80)) * np.cos(np.radians(58)), np.sin(np.radians(58))])
            az, el, dist = hd1 + np.radians(mix(10, -54, ease((e2 - .45) / .55))), np.radians(mix(52, 16, ease((e2 - .2) / .8))), 13.5 * (1.6 / 13.5) ** e2; eye_c = eyes["r"][0]; c = mix(fly, eye_c, e2); near = c + dist * np.array([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)]); v = u ** 1.0
            lg = lambda a, b, v: np.exp(np.log(a) * (1 - v) + np.log(b) * v); D = np.linalg.norm(far_ - c) if e2 == 0 else 1.; dirf, dirn = (far_ - c) / np.linalg.norm(far_ - c), (near - c) / np.linalg.norm(near - c); dr = dirf * (1 - v) + dirn * v; dr /= np.linalg.norm(dr); eye = c + dr * lg(D, dist, v) if e2 == 0 else near; look = mix(mid, c, min(1, v * 1.25)) if e2 == 0 else c
            render(s, d / f"{j:03d}.png", w, h, eye, look, mix(mix(19, 46, v), 34, e2), spp=int(16 + 56 * q), lens=.010 * v, focus=float(np.linalg.norm(eye - c)), eyes=(*eyes["l"], *eyes["r"]), catch_z=-2.6 if v < .5 else None, **L_); keep(d / f"{j:03d}.png")
        print("fly", len(list(sel)), "moment", i1)
    elif what == "tu93":                                                         # the whole walk seen from above; walls drawn low so the path shows. NAME: fearoff, both, blind, memory, alone, naive
        name = sys.argv[3]; d0, z = S.tu93_rec(name); xy = z["xy"]; long = len(xy) > 5200; hue = {"fearoff": "#a64be8", "both": "#a64be8"}.get(name, "#a596bd"); n = (150 if name == "fearoff" else 90) if q > .5 else 5; d = frames(f"shot_tu_{name}", n); W, H = (1032, 840) if q > .5 else (590, 480)
        for j in range(n):
            f = j / (n - 1); m = max(3, int(len(xy) * f)); s, lv, X, Y = S.tu93_world(1, wall=2.0); P = xy[:m:6 if not long else 10]; s.tube(np.c_[P, np.full(len(P), .9)], .62 if not long else .42, lin(hue), COAT, 8); s.ball((*xy[m - 1], 1.6), 1.7, lin("#ffffff")); c = np.array([X(5), Y(5), 0.])
            if name in ("memory", "alone"): dr, dc = lv["decoy"]; s.ball((X(dc), Y(dr), 2.2), 2.0, lin("#ff9a1a")); s.ring(X(dc), Y(dr), 3.6, .3, .5, lin("#ff9a1a"), GLOW)
            e, az = np.radians(60), np.radians(-82 + 6 * f); render(s, d / f"{j:03d}.png", W, H, c + 330 * np.array([np.cos(az) * np.cos(e), np.sin(az) * np.cos(e), np.sin(e)]), c + [0, -2, 0], 17.0, spp=int(20 + 38 * q), catch_z=-2.6, tex=1 / 6, sun=(-.45, -.4, .8), sun_col=(2.2, 2.1, 1.95), sun_r=.16, zen=(.72, .82, 1.02), hor=(.50, .56, .68), exposure=.74); keep(d / f"{j:03d}.png")
        print(name, n, len(xy))
