"""The poster's 3-D pictures, all drawn from recorded data.  CUDA_VISIBLE_DEVICES=1 python poster/scenes.py NAME [quality 0-1]
  people rats     every recorded trial of 18 people / 9 rats in one maze and start (de Cothi et al. 2022; configuration 21, start 7: of the 14 trial sets all 18 people and all 9 rats ran, the closest to both population means)
  human legal ratbc ratlegal   30 frozen agents per arm, one unseen room (100) and start (6, 5), texture 0 (registered records of the fresh-room study)
  ppo goalmap     agents that learned a moved goal, asked for the OLD one: 3 agents x 30 probe trials in room 100 (poster/rollouts.mjs)
  dmg0 dmg20 dmg40  the rat-style map with 0, 20 and 40% of its place cells silent, nothing retrained: 3 agents x 30 trials (poster/damage.mjs; room chosen by rule)
  arc fly eye     the scanned fly on ARC-AGI-3 level wa30#7, seeing, seed 2 (registered, scored run; body poses re-recorded from it)"""
import gzip, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent)); from tracer import Scene, render, DIFFUSE, COAT, WING, GLOW
R = Path(__file__).resolve().parents[1]; EMB = Path.home() / "Documents/papers/embodiome"; OUT = R / "poster/build"; OUT.mkdir(exist_ok=True)
lin = lambda h: np.array([((c / 255 + .055) / 1.055) ** 2.4 if c / 255 > .04045 else c / 255 / 12.92 for c in (int(h[i:i + 2], 16) for i in (1, 3, 5))])
HUM, RAT, BRAIN, PPO, GOLD, LOST, WALL, FLOOR = map(lin, ("#1b6ca8", "#c8402f", "#7d3c98", "#00938a", "#f2b01e", "#5b5f66", "#39424e", "#f3efe6"))


def smooth(P, k=3):
    P = np.asarray(P, float)
    for _ in range(k):
        if len(P) < 3: break
        P = np.concatenate([P[:1], np.stack([.75 * P[:-1] + .25 * P[1:], .25 * P[:-1] + .75 * P[1:]], 1).reshape(-1, P.shape[1])[1:-1], P[-1:]])
    return P


def room(walk):
    """A 10 x 10 room: x = column, y = -row, unit = cell."""
    s = Scene(); H, W = walk.shape; s.box((-.72, -H + .28, -.34), (W - .28, .72, -.03), lin("#d8d2c4"), bevel=.05)
    for r in range(H):
        for c in range(W):
            if walk[r, c]: s.box((c - .48, -r - .48, -.03), (c + .48, -r + .48, 0), FLOOR, bevel=.02)
            else: s.box((c - .49, -r - .49, -.03), (c + .49, -r + .49, .55), WALL, bevel=.05)
    return s


def bundle(s, paths, cols, rad=.028, spread=.30, seed=0, back=False):
    """One tube per recorded trial; each trial keeps its own small sideways offset so overlapping trials stay countable."""
    rng = np.random.default_rng(seed); n = len(paths); off = np.stack([rng.permutation(np.linspace(-spread, spread, n)), rng.permutation(np.linspace(-spread, spread, n))], 1)
    for i, (p, col) in enumerate(zip(paths, cols)):
        q = np.asarray(p, float); q = q[np.r_[True, np.any(np.diff(q, axis=0) != 0, axis=1)]] + off[i]
        z = .05 + .16 * i / n
        if back:                                                        # moves onto a cell of its own track are drawn in ink
            c = [tuple(x) for x in p]; rv = [c[j] in c[:j] for j in range(1, len(c))]
            for j, b in enumerate(rv):
                if b and c[j + 1] != c[j]: a, d = np.array(c[j]) + off[i], np.array(c[j + 1]) + off[i]; s.tube([(a[1], -a[0], z + .012), (d[1], -d[0], z + .012)], rad * 1.7, lin("#15181d"), sides=10)
        if len(q) > 1: s.tube(np.c_[smooth(np.c_[q[:, 1], -q[:, 0]]), np.full(len(smooth(q)), .05 + .16 * i / n)], rad, col, sides=8)


def shot(s, name, q, W=2600, H=2000, look=(4.5, -4.7, 0), fov=24, dist=36, az=-76, el=52):
    a, e = np.radians(az), np.radians(el); eye = np.asarray(look) + dist * np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)]); k = .35 + .65 * q
    render(s, OUT / f"r_{name}.png", int(W * k), int(H * k), eye, look, fov, spp=int(32 + 480 * q), catch_z=-.34, exposure=.80)


def animals(sp):
    T = [t for t in json.loads((R / "data/unified/tartarus_trajectories.json").read_text())["trials"] if t["task_id"] == "tartarus/21/7" and t["species"] == sp]
    sys.path.insert(0, str(R)); from arc_fly.unified_env import load_tasks
    t = next(t for t in load_tasks(R / "data/unified/tartarus/tasks.json") if t.id == "tartarus/21/7"); s = room(np.asarray(t.walkable)); col = HUM if sp == "human" else RAT
    bundle(s, [x["cells"] for x in T], [col] * len(T), rad=.04, back=True); s.star(t.goal[1], -t.goal[0], .42, .30, .42, GOLD); s.prism([(t.goal[1] + .06 * np.cos(a), -t.goal[0] + .06 * np.sin(a)) for a in np.linspace(0, 6.28, 12, endpoint=False)], 0, .3, GOLD)
    s.ball((t.spawn[1], -t.spawn[0], .12), .20, lin("#14171c")); return s


def rooms(): return {r["configuration"]: r for r in json.loads((R / "site/data/env.json").read_text())["rooms"]}


def frozen(arm):
    ps = []
    for sd in range(1000, 1030):
        E = json.loads(gzip.decompress((EMB / f"data/audit/wacv_fresh_rooms_confirm_claude/cohort/main/{arm}/seed{sd}/pair0_A.full.json.gz").read_bytes()))["episodes"]
        e = next(e for e in E if tuple(e.get("spawn", ())) == (6, 5) and e["rotation_index"] == 0); ps.append((e["path"], e["success"]))
    s = room(np.array(rooms()[100]["walkable"])); ps.sort(key=lambda x: x[1]); bundle(s, [p for p, _ in ps], [(RAT if arm[0] == "r" else HUM) if ok else LOST for _, ok in ps], rad=.04)
    s.star(3, -3, .42, .30, .42, GOLD); s.ball((5, -6, .12), .20, lin("#14171c")); print(arm, sum(ok for _, ok in ps), "of", len(ps)); return s


def damaged(share):
    o = json.loads((OUT / "damage.json").read_text()); d = o["shares"][share]; walk = np.array(rooms()[o["cfg"]]["walkable"]); s = room(walk); ps = sorted(((e["path"], e["ok"]) for e in d["paths"]), key=lambda x: x[1])
    for c in d["lost"]:                                                 # floor over a silent map cell
        if walk[c // 10, c % 10]: s.box((c % 10 - .48, -(c // 10) - .48, 0), (c % 10 + .48, -(c // 10) + .48, .012), lin("#8f86a8"), bevel=.005)
    bundle(s, [p for p, _ in ps], [RAT if ok else LOST for _, ok in ps], rad=.03, spread=.36); g = o["goal_cell"]; s.star(g[1], -g[0], .42, .34, .46, GOLD); print(share, d["ok"], "of", d["n"]); return s


def learned(kind):
    o = json.loads((OUT / "rollouts.json").read_text()); ps = [(e["path"], e["ok"]) for r in o["runs"] if r["kind"] == kind and r["cfg"] == 100 and r["goal"] == "old" for e in r["paths"]]
    s = room(np.array(rooms()[100]["walkable"])); ps.sort(key=lambda x: x[1]); bundle(s, [p for p, _ in ps], [(PPO if kind == "ppo" else RAT) if ok else LOST for _, ok in ps], rad=.026, spread=.36)
    s.star(3, -3, .42, .34, .46, GOLD); m = rooms()[100]["moved_goal"]; s.ring(m[1], -m[0], .36, .05, .36, GOLD); print(kind, sum(ok for _, ok in ps), "of", len(ps)); return s


# ---------------------------------------------------------------- the fly
POSE, REC, LEVEL = EMB / "data/audit/fly_arc_page_b_20261210/poster_pose/wa30_7", EMB / "data/audit/fly_arc_page_b_20261210/rec/wa30_7-vision-s2", "wa30#7"


def arc_world(cut=False):
    """The compiled level at the study's true scale (6 mm cells, 6 mm walls), each cell in the colour of its ARC-AGI-3 pixel (display only).
    cut: the front border wall is cut away, so the whole path shows."""
    sys.path.insert(0, str(EMB)); from arc_fly.arc_compile import compile_frames
    F = np.load(EMB / "data/arc_corpus/arc_all_levels.npz")[LEVEL]; b = compile_frames(F)["bbox"]; z = np.load(REC / "rec.npz"); occ, sp, g, cell = z["occ"], z["spawn"], z["goal"], float(z["cell_mm"])
    pal = [lin(c) for c in json.loads((R / "site/data/fly/fly.json").read_text())["palette"]]; pad = (occ.shape[0] - (b[1] - b[0] + 1)) // 2; s = Scene(); H, W = occ.shape; h = cell / 2
    X = lambda c: (c - sp[1]) * cell; Y = lambda r: (sp[0] - r) * cell; s.box((X(0) - h, Y(H - 1) - h, -2.2), (X(W - 1) + h, Y(0) + h, -.06), lin("#262b33"))
    for r in range(H):
        for c in range(W):
            a, d = r - pad + b[0], c - pad + b[2]; inside = b[0] <= a <= b[1] and b[2] <= d <= b[3]; col = np.clip(pal[F[0][a, d]] if inside else lin("#262b33"), .012, .86)
            if occ[r, c] or (cut and r >= H - pad): s.box((X(c) - h + .05, Y(r) - h + .05, -.06), (X(c) + h - .05, Y(r) + h - .05, 0), col)
            else: s.box((X(c) - h + .02, Y(r) - h + .02, -.06), (X(c) + h - .02, Y(r) + h - .02, 6.0), col, COAT, bevel=.22)
    gx, gy = X(g[1]), Y(g[0])
    return s, z, (gx, gy)


BODY = {"thorax": "#96601f", "head": "#9a6424", "abdomen12": "#b98a45", "abdomen3": "#a87634", "abdomen4": "#8a5a24", "abdomen5": "#5a3a18", "abdomen6": "#33200f", "eye": "#a81a18", "arista": "#4a3520", "haltere": "#d9b070", "rostrum": "#a5743a", "haustellum": "#7d5526", "pedicel": "#94602a", "funiculus": "#b98748", "coxa": "#b07c3c", "femur": "#a87232", "tibia": "#976328", "tarsus": "#70481e"}


def add_fly(s, i):
    """NeuroMechFly's scanned meshes in the recorded pose of video frame i."""
    m, p = np.load(POSE / "fly_mesh.npz"), np.load(POSE / "fly_pose.npz"); eyes = {}
    for k, g in enumerate(m["ids"]):
        v, f, name = m[f"v{g}"], m[f"f{g}"], str(m[f"n{g}"]); w = v @ p["xmat"][i, k].reshape(3, 3).T + p["xpos"][i, k]
        fn = np.cross(w[f[:, 1]] - w[f[:, 0]], w[f[:, 2]] - w[f[:, 0]]); _, inv = np.unique(np.round(v, 5), axis=0, return_inverse=True); inv = inv.ravel(); n = np.zeros((inv.max() + 1, 3)); [np.add.at(n, inv[f[:, j]], fn) for j in range(3)]; n = n[inv]; n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        if "wing" in name: s.add(w, f, lin("#e9eef5"), WING, n); continue
        col = next(lin(c) for q, c in BODY.items() if q in name); s.add(w, f, col, 4 if "eye" in name else COAT, n)
        if "eye" in name:                                               # the sphere under the eye: 721 facets are laid evenly on it
            q = np.linalg.lstsq(np.c_[2 * w, np.ones(len(w))], (w ** 2).sum(1), rcond=None)[0][:3]; d = w - q; d = (d / np.linalg.norm(d, axis=1, keepdims=True)).mean(0); eyes[name[4]] = (q, d / np.linalg.norm(d))
    return eyes


def trail(s, z, upto, rad=.32, z0=.4, skip=0): s.tube(np.c_[z["xy"][skip:upto:6], np.full(len(z["xy"][skip:upto:6]), z0)], rad, lin("#f08a12"), COAT, 10)


def fly_frame(z, i): return int(z["frame"][i]), z["xy"][z["frame"][i]], float(z["hd"][z["frame"][i]])


ARMS = {"human": "human_bc", "legal": "human_legal_uniform", "ratbc": "rat_bc", "ratlegal": "rat_legal_uniform"}

if __name__ == "__main__":
    name, q = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 0.0; a = [float(x) for x in sys.argv[3:]]
    if name in ("people", "rats"): shot(animals("human" if name == "people" else "rat"), name, q)
    elif name in ARMS: shot(frozen(ARMS[name]), name, q)
    elif name.startswith("dmg"): shot(damaged({"dmg0": "0", "dmg20": "0.2", "dmg40": "0.4"}[name]), name, q)
    elif name in ("ppo", "goalmap"): shot(learned("ppo" if name == "ppo" else "bl8s"), name, q)
    elif name == "arc":
        s, z, g = arc_world(cut=True); trail(s, z, len(z["xy"]), rad=.85, z0=1.2); s.star(*g, 5.5, 8, 10, GOLD); s.tube([(*g, 0), (*g, 8)], .7, GOLD); s.ball((0, 0, 2), 3, lin("#14171c")); lo, hi = np.concatenate(s.V).min(0), np.concatenate(s.V).max(0); c = (lo + hi) / 2
        e, az = np.radians(a[1] if len(a) > 1 else 60), np.radians(a[0] if a else -78); eye = c + 900 * np.array([np.cos(az) * np.cos(e), np.sin(az) * np.cos(e), np.sin(e)]); k = .35 + .65 * q
        render(s, OUT / "r_arc.png", int(3800 * k), int(2300 * k), eye, (c[0], c[1] - 6, 0), 25.5, spp=int(32 + 480 * q), catch_z=-2.2, exposure=.74)
    elif name in ("fly", "eye"):                                        # args: frame, azimuth from heading (deg), elevation, distance, fov, lens, tag, shift right, shift up
        i, az, el, dist, fov, lens = (a + [300, 35, 25, 9, 60, 0][len(a):])[:6]; s, z, g = arc_world(); t, xy, hd = fly_frame(z, int(i)); eyes = add_fly(s, int(i)); trail(s, z, max(2, t - 14), rad=.16, z0=.18); s.star(*g, 2.6, 8, 8.9, GOLD); s.tube([(*g, 0), (*g, 8)], .3, GOLD)
        c = np.array([xy[0], xy[1], 1.2]) if name == "fly" else (eyes["l"][0] + eyes["r"][0]) / 2; th, e = hd + np.radians(az), np.radians(el); eye = c + dist * np.array([np.cos(th) * np.cos(e), np.sin(th) * np.cos(e), np.sin(e)]); look = c + (a[7] if len(a) > 7 else 0) * np.array([-np.sin(th), np.cos(th), 0]) + [0, 0, a[8] if len(a) > 8 else 0]; W, H = (5200, 3000) if name == "fly" else (2400, 2000); k = .2 + .8 * q
        render(s, OUT / f"r_{name}{a[6]:.0f}.png" if len(a) > 6 else OUT / f"r_{name}.png", int(W * k), int(H * k), eye, look, fov, spp=int(48 + 460 * q), lens=lens, focus=dist, eyes=(*eyes["l"], *eyes["r"]), sun_r=.06, hor=(.80, .84, .92), zen=(.62, .78, 1.1), exposure=.66, sun=tuple(np.r_[np.cos(hd + 1.1) * .62, np.sin(hd + 1.1) * .62, .78]))
