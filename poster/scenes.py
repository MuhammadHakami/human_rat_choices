"""The poster's 3-D pictures, all drawn from recorded data.  CUDA_VISIBLE_DEVICES=1 python poster/scenes.py NAME [quality 0-1]
  people rats     every recorded trial of 18 people / 9 rats in one maze and start (de Cothi et al. 2022; configuration 21, start 7: of the 14 trial sets all 18 people and all 9 rats ran, the closest to both population means)
  human legal ratbc ratlegal   30 frozen agents per arm, one unseen room (100) and start (6, 5), texture 0 (registered records of the fresh-room study)
  ppo goalmap     agents that learned a moved goal, asked for the OLD one: 3 agents x 30 probe trials in room 100 (poster/rollouts.mjs)
  dmg0 dmg20 dmg40  the rat-style map with 0, 20 and 40% of its place cells silent, nothing retrained: 3 agents x 30 trials (poster/damage.mjs; room chosen by rule)
  arc fly eye     the scanned fly on ARC-AGI-3 level wa30#7, seeing, seed 2 (registered, scored run; body poses re-recorded from it)"""
import gzip, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent)); from tracer import Scene, render, DIFFUSE, COAT, WING, GLOW, BOARD, STONE, SLATE, CLOTH, LAMP
R = Path(__file__).resolve().parents[1]; EMB = Path.home() / "Documents/papers/embodiome"; OUT = R / "poster/build"; OUT.mkdir(exist_ok=True)
lin = lambda h: np.array([((c / 255 + .055) / 1.055) ** 2.4 if c / 255 > .04045 else c / 255 / 12.92 for c in (int(h[i:i + 2], 16) for i in (1, 3, 5))])
BIOX, DIMX, AVOID = "#8e3fc0", "#a596bd", "#ff9a1a"; BIO = lin(BIOX)                  # one meaning per colour: blue people, red rats, teal AI, purple biologically plausible (the fly, its brain and our circuit); amber: a smell the fly avoids, a silent cell
HUM, RAT, BRAIN, PPO, GOLD, LOST, WALL, FLOOR = map(lin, ("#1b6ca8", "#c8402f", "#7d3c98", "#00938a", "#f2b01e", "#5b5f66", "#39424e", "#f3efe6"))


PIT = "#1d2229"


def smooth(P, k=3):
    P = np.asarray(P, float)
    for _ in range(k):
        if len(P) < 3: break
        P = np.concatenate([P[:1], np.stack([.75 * P[:-1] + .25 * P[1:], .25 * P[:-1] + .75 * P[1:]], 1).reshape(-1, P.shape[1])[1:-1], P[-1:]])
    return P


def room(walk, look="vr", floor=None, stage=False, base=None):
    """A 10 x 10 room: x = column, y = -row, unit = one module (20 cm). A blocked square is a floor module taken out: a gap, not a wall (de Cothi et al. 2022).
    look "maze": the rats' real maze as the paper describes it, 20 cm platforms of grey-painted fibreboard, 50 cm above the ground, each with a 32 mm plastic well.
    look "vr": the maze people and agents saw, the same squares with a seamless texture (the texture here is ours) and no wells. stage: the white curtain with a black sheet on one side."""
    s = Scene(); H, W = walk.shape; real = look == "maze"; col = lin(floor) if floor else lin("#a9adb0") if real else lin("#c9c4b6"); mat = BOARD if real else STONE; side = lin("#8d6f4e") if real else col * .82; T_ = .13 if real else .50
    for r in range(H):
        for c in range(W):
            if not walk[r, c]: continue
            s.box((c - .488, -r - .488, -T_), (c + .488, -r + .488, 0), col, mat, bevel=.022)
            if real:
                s.box((c - .455, -r - .455, -T_ - .10), (c + .455, -r + .455, -T_ - .002), side, BOARD, bevel=.0); s.box((c - .15, -r - .15, -2.5), (c + .15, -r + .15, -T_ - .1), side * .8, BOARD)      # the board and the post it stands on
                s.ring(c, -r, .080, .013, .004, lin("#e9e6de")); a = np.linspace(0, 2 * np.pi, 20, endpoint=False); s.prism(np.c_[c + .078 * np.cos(a), -r + .078 * np.sin(a)], .0005, .0035, lin("#3a2c22"))      # the well
    if base: z0 = -2.5 if real else -T_ - .02; s.box((-.66, -H + .34, z0 - .12), (W - .34, .66, z0), lin(base), bevel=.03)      # on the page: a dark ground under the gaps
    if stage:                                                                      # curtains one module outside the maze and 4 modules high, as in the agents' simulator; "all" closes the front too
        n = 300; u = np.linspace(0, 1, n); fold = .10 * np.sin(u * 2 * np.pi * 34) + .05 * np.sin(u * 2 * np.pi * 13 + 1); a, b = -1.5, 10.5
        for (x0, y0), (x1, y1), cc in (((a, 1.5), (b, 1.5), "#0b0c0f"), ((a, -b), (a, 1.5), "#d9d6cf"), ((b, 1.5), (b, -b), "#d9d6cf"), *([((b, -b), (a, -b), "#d9d6cf")] if stage == "all" else [])):
            nx, ny = (0, 1) if y0 == y1 else (1, 0); P = np.c_[x0 + (x1 - x0) * u + nx * fold, y0 + (y1 - y0) * u + ny * fold]; v = np.concatenate([np.c_[P, np.full(n, -2.5)], np.c_[P, np.full(n, 4.)]]); k = np.arange(n - 1); g = np.gradient(P, axis=0); nv = np.c_[g[:, 1], -g[:, 0], np.zeros(n)]; nv /= np.linalg.norm(nv, axis=1, keepdims=True)
            s.add(v, np.concatenate([np.c_[k, k + 1, k + n + 1], np.c_[k, k + n + 1, k + n]]), lin(cc), CLOTH, np.concatenate([nv, nv]))
        s.box((-7, -17, -2.6), (17, 7, -2.5), lin("#55595f"), STONE)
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
    look, fov = ((4.7, -5.7, -.9), 28.6) if name == "rats" else (look, fov); a, e = np.radians(az), np.radians(el); eye = np.asarray(look) + dist * np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)]); k = .35 + .65 * q
    render(s, OUT / f"r_{name}.png", int(W * k), int(H * k), eye, look, fov, spp=int(32 + 480 * q), catch_z=-2.62 if name == "rats" else -.64, exposure=.80)


def animals(sp):
    T = [t for t in json.loads((R / "data/unified/tartarus_trajectories.json").read_text())["trials"] if t["task_id"] == "tartarus/21/7" and t["species"] == sp]
    sys.path.insert(0, str(R)); from arc_fly.unified_env import load_tasks
    t = next(t for t in load_tasks(R / "data/unified/tartarus/tasks.json") if t.id == "tartarus/21/7"); s = room(np.asarray(t.walkable), "vr" if sp == "human" else "maze", base=PIT); col = HUM if sp == "human" else RAT
    bundle(s, [x["cells"] for x in T], [col] * len(T), rad=.04, back=True); s.star(t.goal[1], -t.goal[0], .42, .30, .42, GOLD); s.prism([(t.goal[1] + .06 * np.cos(a), -t.goal[0] + .06 * np.sin(a)) for a in np.linspace(0, 6.28, 12, endpoint=False)], 0, .3, GOLD)
    s.ball((t.spawn[1], -t.spawn[0], .12), .20, lin("#14171c")); return s


def rooms(): return {r["configuration"]: r for r in json.loads((R / "site/data/env.json").read_text())["rooms"]}


def frozen(arm):
    ps = []
    for sd in range(1000, 1030):
        E = json.loads(gzip.decompress((EMB / f"data/audit/wacv_fresh_rooms_confirm_claude/cohort/main/{arm}/seed{sd}/pair0_A.full.json.gz").read_bytes()))["episodes"]
        e = next(e for e in E if tuple(e.get("spawn", ())) == (6, 5) and e["rotation_index"] == 0); ps.append((e["path"], e["success"]))
    s = room(np.array(rooms()[100]["walkable"]), base=PIT); ps.sort(key=lambda x: x[1]); bundle(s, [p for p, _ in ps], [(RAT if arm[0] == "r" else HUM) if ok else LOST for _, ok in ps], rad=.04)
    s.star(3, -3, .42, .30, .42, GOLD); s.ball((5, -6, .12), .20, lin("#14171c")); print(arm, sum(ok for _, ok in ps), "of", len(ps)); return s


def damaged(share):
    o = json.loads((OUT / "damage.json").read_text()); d = o["shares"][share]; walk = np.array(rooms()[o["cfg"]]["walkable"]); s = room(walk, base=PIT); ps = sorted(((e["path"], e["ok"]) for e in d["paths"]), key=lambda x: x[1])
    for c in d["lost"]:                                                 # floor over a silent map cell
        if walk[c // 10, c % 10]: s.box((c % 10 - .48, -(c // 10) - .48, 0), (c % 10 + .48, -(c // 10) + .48, .012), lin("#8fa3bd"), bevel=.005)
    bundle(s, [p for p, _ in ps], [BIO if ok else LOST for _, ok in ps], rad=.03, spread=.36); g = o["goal_cell"]; s.star(g[1], -g[0], .42, .34, .46, GOLD); print(share, d["ok"], "of", d["n"]); return s


def learned(kind):
    o = json.loads((OUT / "rollouts.json").read_text()); ps = [(e["path"], e["ok"]) for r in o["runs"] if r["kind"] == kind and r["cfg"] == 100 and r["goal"] == "old" for e in r["paths"]]
    s = room(np.array(rooms()[100]["walkable"]), base=PIT); ps.sort(key=lambda x: x[1]); bundle(s, [p for p, _ in ps], [(PPO if kind == "ppo" else BIO) if ok else LOST for _, ok in ps], rad=.026, spread=.36)
    s.star(3, -3, .42, .34, .46, GOLD); m = rooms()[100]["moved_goal"]; s.ring(m[1], -m[0], .36, .05, .36, GOLD); print(kind, sum(ok for _, ok in ps), "of", len(ps)); return s


def wired(on):
    """One recorded trial of the agent of talk/moment.mjs, without and with the wire from the eye to the map; same room, start and goal."""
    m = json.loads((R / "talk/build/moment.json").read_text()); st = [q["pos"] for q in m["wired" if on else "steps"]]; s = room(np.array(m["walk"]), base=PIT); P = np.array([st[0]] + [b for a, b in zip(st, st[1:]) if a != b], float); P = np.c_[P[:, 1], -P[:, 0]]; k = int(np.argmin(P[:, 1])); Q = np.concatenate([smooth(P[:k + 1]), smooth(np.r_[[P[k] - [.16, 0]], P[k + 1:] - [.16 * (len(P) - k > 2), 0]])])      # out to the gap, and back
    s.tube(np.c_[Q, np.full(len(Q), .12)], .10, BIO if on else LOST, sides=12); g = m["goal"]; s.star(g[1], -g[0], .46, .34, .46, GOLD); s.ball((P[0][0], P[0][1], .16), .24, lin("#14171c"))
    if not on:                                                          # the bump: it tries to step into the gap
        for a, b in zip(st, st[1:]):
            if a == b: h = m["steps"][st.index(a)]["heading"]; e = (a[1] + .62 * h[1], -(a[0] + .62 * h[0])); s.tube([(a[1], -a[0], .13), (*e, .13)], .10, lin("#e0344f"), sides=12); s.ball((*e, .13), .2, lin("#e0344f"))
    print("wired" if on else "not wired", len(st) - 1, "moves"); return s


def seek(new):
    """One lost goal, searched for with memory only (new=False) and with the explorer; every try is drawn, rings are the remembered goals (talk/explorer_paths.mjs)."""
    m = json.loads((R / "talk/build/explore.json").read_text()); s = room(np.array(m["walk"]), base=PIT); g = m["goal"]
    for i, t in enumerate(m["explorer+wire" if new else "shipped"]):
        o = np.random.default_rng(i).uniform(-.26, .26, 2); p = np.array(t["path"], float); p = p[np.r_[True, np.any(np.diff(p, axis=0) != 0, axis=1)]]; Q = smooth(np.c_[p[:, 1] + o[0], -p[:, 0] + o[1]]); s.tube(np.c_[Q, np.full(len(Q), .07 + .025 * i)], .06 if t["ok"] else .042, BIO if t["ok"] else lin(DIMX) if new else LOST, sides=10)
    s.star(g[1], -g[0], .46, .34, .46, GOLD); [s.ring(q[1], -q[0], .36, .05, .36, GOLD) for q in m["mem"] if m["walk"][q[0]][q[1]]]; return s


# ---------------------------------------------------------------- the fly
POSE, REC, LEVEL = EMB / "data/audit/fly_arc_steer_20261218/poster_pose/wa30_7", EMB / "data/audit/fly_arc_steer_20261218/rec/wa30_7-vision-s2", "wa30#7"   # the repaired fly (2026-12-18); the run of 2026-12-10 had the steering bug


def arc_world(cut=False, rec=None):
    """The compiled level at the study's true scale (6 mm cells, 6 mm walls), each cell in the colour of its ARC-AGI-3 pixel (display only).
    cut: the front border wall is cut away, so the whole path shows."""
    sys.path.insert(0, str(EMB)); from arc_fly.arc_compile import compile_frames
    F = np.load(EMB / "data/arc_corpus/arc_all_levels.npz")[LEVEL]; b = compile_frames(F)["bbox"]; z = np.load((rec or REC) / "rec.npz"); occ, sp, g, cell = z["occ"], z["spawn"], z["goal"], float(z["cell_mm"])
    pal = [lin(c) for c in json.loads((R / "site/data/fly/fly.json").read_text())["palette"]]; pad = (occ.shape[0] - (b[1] - b[0] + 1)) // 2; s = Scene(); H, W = occ.shape; h = cell / 2
    X = lambda c: (c - sp[1]) * cell; Y = lambda r: (sp[0] - r) * cell; s.box((X(0) - h, Y(H - 1) - h, -2.2), (X(W - 1) + h, Y(0) + h, -.06), lin("#262b33"))
    for r in range(H):
        for c in range(W):
            a, d = r - pad + b[0], c - pad + b[2]; inside = b[0] <= a <= b[1] and b[2] <= d <= b[3]; col = np.clip(pal[F[0][a, d]] if inside else lin("#262b33"), .012, .86)
            if occ[r, c] or (cut and r >= H - pad): s.box((X(c) - h + .05, Y(r) - h + .05, -.06), (X(c) + h - .05, Y(r) + h - .05, 0), col)
            else: s.box((X(c) - h + .02, Y(r) - h + .02, -.06), (X(c) + h - .02, Y(r) + h - .02, 6.0), col, COAT, bevel=.22)
    gx, gy = X(g[1]), Y(g[0])
    return s, z, (gx, gy)


def tu93_world(k=1, wall=6.0, cell=6.0, wallcol="#39414f", exit_=True):
    """Level k of TU93, a real ARC-AGI-3 game: its true walls, start and exit (embodiome arc_fly/tu93.py), one maze cell = 6 mm as the fly walks it. Colours are the game's: white and grey path, blue start, green exit. wall: height drawn, 6 mm in the study."""
    sys.path.insert(0, str(EMB)); from arc_fly import tu93
    lv = tu93.level(k); occ = np.pad(np.asarray(lv["occ"], bool), 1); s = Scene(); sp = lv["spawn"]; X = lambda c: (c - sp[1]) * cell; Y = lambda r: (sp[0] - r) * cell; h = cell / 2; H, W = occ.shape
    s.box((X(-1) - h - 1.5, Y(H - 2) - h - 1.5, -2.6), (X(W - 2) + h + 1.5, Y(-1) + h + 1.5, -.5), lin("#12161d"), SLATE, bevel=.5)
    for r in range(H):
        for c in range(W):
            a, b = r - 1, c - 1; x, y = X(b), Y(a)
            if occ[r, c]:
                e, st = exit_ and (a, b) == lv["goal"], (a, b) == sp; node = a % 2 == 0 and b % 2 == 0; col = lin("#4fcc30") if e else lin("#1e93ff") if st else lin("#f4f3ee") if node else lin("#a7a9ab"); s.box((x - h + .06, y - h + .06, -.5), (x + h - .06, y + h - .06, 0), col, LAMP if e or st else STONE, bevel=.10)
                if e: s.box((x - 1.6, y - 1.6, 0), (x + 1.6, y + 1.6, .25), lin("#8dff6a"), GLOW)
            else: s.box((x - h + .03, y - h + .03, -.5), (x + h - .03, y + h - .03, wall), lin(wallcol), SLATE, bevel=.28)
    return s, lv, X, Y


TU93 = EMB / "data/audit/fly_arc_tu93_20261224/rec"
def tu93_rec(fly, seed=0, k=1):
    d = (TU93 if fly in ("alone", "memory", "naive") else TU93.parents[1] / "fly_arc_tu93_strict_20261224/rec") / f"{k}_{fly}_{seed}"; assert json.loads((d / "check.json").read_text())["same"], "the replay must equal its scored run"; return d, np.load(d / "rec.npz")


BODY = {"thorax": "#96601f", "head": "#9a6424", "abdomen12": "#b98a45", "abdomen3": "#a87634", "abdomen4": "#8a5a24", "abdomen5": "#5a3a18", "abdomen6": "#33200f", "eye": "#a81a18", "arista": "#4a3520", "haltere": "#d9b070", "rostrum": "#a5743a", "haustellum": "#7d5526", "pedicel": "#94602a", "funiculus": "#b98748", "coxa": "#b07c3c", "femur": "#a87232", "tibia": "#976328", "tarsus": "#70481e"}


def add_fly(s, i, pose=None):
    """NeuroMechFly's scanned meshes in the recorded pose of video frame i."""
    m, p = np.load((pose or POSE) / "fly_mesh.npz"), np.load((pose or POSE) / "fly_pose.npz"); eyes = {}
    for k, g in enumerate(m["ids"]):
        v, f, name = m[f"v{g}"], m[f"f{g}"], str(m[f"n{g}"]); w = v @ p["xmat"][i, k].reshape(3, 3).T + p["xpos"][i, k]
        fn = np.cross(w[f[:, 1]] - w[f[:, 0]], w[f[:, 2]] - w[f[:, 0]]); _, inv = np.unique(np.round(v, 5), axis=0, return_inverse=True); inv = inv.ravel(); n = np.zeros((inv.max() + 1, 3)); [np.add.at(n, inv[f[:, j]], fn) for j in range(3)]; n = n[inv]; n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        if "wing" in name: s.add(w, f, lin("#e9eef5"), WING, n); continue
        col = next(lin(c) for q, c in BODY.items() if q in name); s.add(w, f, col, 4 if "eye" in name else COAT, n)
        if "eye" in name:                                               # the sphere under the eye: 721 facets are laid evenly on it
            q = np.linalg.lstsq(np.c_[2 * w, np.ones(len(w))], (w ** 2).sum(1), rcond=None)[0][:3]; d = w - q; d = (d / np.linalg.norm(d, axis=1, keepdims=True)).mean(0); eyes[name[4]] = (q, d / np.linalg.norm(d))
    return eyes


def trail(s, z, upto, rad=.32, z0=.4, skip=0): s.tube(np.c_[z["xy"][skip:upto:6], np.full(len(z["xy"][skip:upto:6]), z0)], rad, BIO, COAT, 10)


def fly_frame(z, i): return int(z["frame"][i]), z["xy"][z["frame"][i]], float(z["hd"][z["frame"][i]])


ARMS = {"human": "human_bc", "legal": "human_legal_uniform", "ratbc": "rat_bc", "ratlegal": "rat_legal_uniform"}

if __name__ == "__main__":
    name, q = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 0.0; a = [float(x) for x in sys.argv[3:]]
    if name in ("people", "rats"): shot(animals("human" if name == "people" else "rat"), name, q)
    elif name in ARMS: shot(frozen(ARMS[name]), name, q)
    elif name.startswith("dmg"): shot(damaged({"dmg0": "0", "dmg20": "0.2", "dmg40": "0.4"}[name]), name, q)
    elif name in ("ppo", "goalmap"): shot(learned("ppo" if name == "ppo" else "bl8s"), name, q)
    elif name in ("seek0", "seek1"): shot(seek(name == "seek1"), name, q)
    elif name in ("wire0", "wire1"): shot(wired(name == "wire1"), name, q)
    elif name.startswith("far_"):                                       # one far goal, six flies: replays of scored runs of the ablation (level wa30#7, seed 0)
        rec = EMB / f"data/audit/fly_arc_fourpaths_20261223/{name[4:]}"; assert json.loads((rec / "check.json").read_text())["same"], "the replay must equal its scored run"; s, z, g = arc_world(cut=True, rec=rec); xy = z["xy"]; long = len(xy) > 6000; P = xy[::8 if long else 6]
        s.tube(np.c_[P, np.full(len(P), 1.4)], 1.15 if long else 1.7, lin({"both": BIOX, "gate": BIOX, "ppo": "#00938a"}.get(name[4:], "#1d2733")), COAT, 8); s.star(*g, 9, 9, 11.5, GOLD); s.tube([(*g, 0), (*g, 9)], 1, GOLD); s.ball((0, 0, 3), 4.6, lin("#14171c"))
        sp, cell, dc = z["spawn"], float(z["cell_mm"]), z["decoy"]; d0 = ((dc[1] - sp[1]) * cell, (sp[0] - dc[0]) * cell); s.ball((*d0, 6), 6.5, lin("#e0344f")); s.ring(*d0, 15, 1.2, 1.4, lin("#e0344f")); lo, hi = np.concatenate(s.V).min(0), np.concatenate(s.V).max(0); c = (lo + hi) / 2
        e, az = np.radians(60), np.radians(-82); eye = c + 900 * np.array([np.cos(az) * np.cos(e), np.sin(az) * np.cos(e), np.sin(e)]); k = .35 + .65 * q; render(s, OUT / f"r_{name}.png", int(1500 * k), int(1050 * k), eye, (c[0], c[1] - 4, 0), 21.6, spp=int(32 + 300 * q), exposure=.74)
    elif name == "arc":
        s, z, g = arc_world(cut=True); trail(s, z, len(z["xy"]), rad=.85, z0=1.2); s.star(*g, 5.5, 8, 10, GOLD); s.tube([(*g, 0), (*g, 8)], .7, GOLD); s.ball((0, 0, 2), 3, lin("#14171c")); lo, hi = np.concatenate(s.V).min(0), np.concatenate(s.V).max(0); c = (lo + hi) / 2
        e, az = np.radians(a[1] if len(a) > 1 else 60), np.radians(a[0] if a else -78); eye = c + 900 * np.array([np.cos(az) * np.cos(e), np.sin(az) * np.cos(e), np.sin(e)]); k = .35 + .65 * q
        render(s, OUT / "r_arc.png", int(3800 * k), int(2300 * k), eye, (c[0], c[1] - 6, 0), 25.5, spp=int(32 + 480 * q), catch_z=-2.2, exposure=.74)
    elif name in ("tufly", "tueye"):                                    # the walking fly in TU93 level 1, and its eye; args: tag, azimuth from heading (deg), elevation, distance, fov, shift right, shift up, video frame
        d0, z = tu93_rec("fearoff"); a = a + [1, 24, 34, 9, 58, 1.6, .4, 194][len(a):]; i = int(a[7]); s, lv, X, Y = tu93_world(1); eyes = add_fly(s, i, d0); t = int(z["frame"][i]); xy, hd = z["xy"][t], float(z["hd"][t])      # no path drawn here: from this low only its end would show, behind the title
        th, e = hd + np.radians(a[1]), np.radians(a[2]); c = np.array([*xy, 1.1]) if name == "tufly" else eyes["r"][0]; eye = c + a[3] * np.array([np.cos(th) * np.cos(e), np.sin(th) * np.cos(e), np.sin(e)]); look = c + (a[5] if name == "tufly" else 0) * np.array([-np.sin(th), np.cos(th), 0]) + [0, 0, a[6] if name == "tufly" else 0]; W, H = (5200, 3000) if name == "tufly" else (2400, 2000); k = .16 + .84 * q
        render(s, OUT / f"r_{name}{a[0]:.0f}.png", int(W * k), int(H * k), eye, look, a[4], spp=int(40 + 360 * q), lens=.012 if name == "tufly" else .004, focus=a[3], eyes=(*eyes["l"], *eyes["r"]), tex=1 / 6, sun=(.42 * np.cos(hd + .45), .42 * np.sin(hd + .45), .88), sun_col=(2.9, 2.72, 2.4), sun_r=.12, zen=(.95, 1.05, 1.3), hor=(.66, .72, .86), exposure=.60)
    elif name.startswith("tu_"):                                        # level 1 from above with one recorded walk; tu_level is drawn large
        big = name == "tu_level"; f = "fearoff" if big else name[3:]; d0, z = tu93_rec(f); xy = z["xy"]; long = len(xy) > 5200; s, lv, X, Y = tu93_world(1, wall=2.0); hue = {"fearoff": "#a04be0", "both": "#a04be0", "ppo": "#00a896"}.get(f, DIMX)
        P = xy[::10 if long else 6]; s.tube(np.c_[P, np.full(len(P), .9)], .62 if big else .55 if long else .85, lin(hue), COAT, 10)
        if f in ("memory", "alone"): dr, dc = lv["decoy"]; s.ball((X(dc), Y(dr), 2.4), 2.3, lin(AVOID)); s.ring(X(dc), Y(dr), 4., .35, .5, lin(AVOID))
        c = np.array([X(5), Y(5), 0.]); e, az = np.radians(60), np.radians(-78); W, H = (3400, 2700) if big else (1500, 1200); k = .3 + .7 * q; render(s, OUT / f"r_{name}.png", int(W * k), int(H * k), c + 330 * np.array([np.cos(az) * np.cos(e), np.sin(az) * np.cos(e), np.sin(e)]), c + [0, -2, 0], 17.0, spp=int(32 + 340 * q), catch_z=-2.6, tex=1 / 6, sun=(-.45, -.4, .8), sun_col=(2.2, 2.1, 1.95), sun_r=.16, zen=(.72, .82, 1.02), hor=(.50, .56, .68), exposure=.74)
    elif name in ("fly", "eye"):                                        # args: frame, azimuth from heading (deg), elevation, distance, fov, lens, tag, shift right, shift up
        i, az, el, dist, fov, lens = (a + [300, 35, 25, 9, 60, 0][len(a):])[:6]; s, z, g = arc_world(); t, xy, hd = fly_frame(z, int(i)); eyes = add_fly(s, int(i)); trail(s, z, max(2, t - 14), rad=.16, z0=.18); s.star(*g, 2.6, 8, 8.9, GOLD); s.tube([(*g, 0), (*g, 8)], .3, GOLD)
        c = np.array([xy[0], xy[1], 1.2]) if name == "fly" else (eyes["l"][0] + eyes["r"][0]) / 2; th, e = hd + np.radians(az), np.radians(el); sg = -1 if az < 0 else 1; eye = c + dist * np.array([np.cos(th) * np.cos(e), np.sin(th) * np.cos(e), np.sin(e)]); look = c + (a[7] if len(a) > 7 else 0) * np.array([-np.sin(th), np.cos(th), 0]) + [0, 0, a[8] if len(a) > 8 else 0]; W, H = (5200, 3000) if name == "fly" else (2400, 2000); k = .2 + .8 * q
        render(s, OUT / f"r_{name}{a[6]:.0f}.png" if len(a) > 6 else OUT / f"r_{name}.png", int(W * k), int(H * k), eye, look, fov, spp=int(48 + 460 * q), lens=lens, focus=dist, eyes=(*eyes["l"], *eyes["r"]), sun_r=.06, hor=(.80, .84, .92), zen=(.62, .78, 1.1), exposure=.66, sun=tuple(np.r_[np.cos(hd + sg * 1.1) * .62, np.sin(hd + sg * 1.1) * .62, .78]))
