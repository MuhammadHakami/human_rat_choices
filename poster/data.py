"""Every number and small picture on the poster, taken from the records -> poster/build/poster.json, view.png, eye data.  python poster/data.py"""
import collections, gzip, json, sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]; EMB = Path.home() / "Documents/papers/embodiome"; OUT = R / "poster/build"; J = lambda p: json.loads(Path(p).read_text()); o = {}
# 1  steps back onto the own track, per subject (raw trajectories)
T = J(R / "data/unified/tartarus_trajectories.json")["trials"]; sub = collections.defaultdict(list)
for t in T:
    c = [tuple(x) for x in t["cells"]]
    if len(c) > 1: sub[(t["species"], t["subject"])].append(100 * sum(x in c[:i] for i, x in enumerate(c) if i) / (len(c) - 1))
o["back"] = {s: sorted(round(float(np.mean(v)), 2) for k, v in sub.items() if k[0] == s) for s in ("human", "rat")}
# 2  the fresh-room study: success per room and arm, 30 paired seeds
D = EMB / "data/audit/wacv_fresh_rooms_confirm_claude/cohort/main"; rooms = [f"pair{p}_{s}" for p in range(8) for s in "AB"]; arms = ("human_bc", "human_legal_uniform", "rat_bc", "rat_legal_uniform")
S = np.array([[[np.mean([e["success"] for e in json.loads(gzip.decompress((D / a / f"seed{sd}/{r}.full.json.gz").read_bytes()))["episodes"] if "spawn" in e]) for r in rooms] for sd in range(1000, 1030)] for a in arms]) * 100
ci = lambda d: [round(float(x), 1) for x in (d.mean(), d.mean() - 2.045 * d.std(ddof=1) / len(d) ** .5, d.mean() + 2.045 * d.std(ddof=1) / len(d) ** .5)]
o["rooms"] = {a: [round(float(x), 1) for x in S[i].mean(0)] for i, a in enumerate(arms)}; o["gain"] = {"human": ci((S[0] - S[1]).mean(1)), "rat": ci((S[2] - S[3]).mean(1))}; o["seeds_up"] = int(((S[0] - S[1]).mean(1) > 0).sum())
# 3  old and new goals after learning the moved goal (wall penalty 0.10, n = 90 runs per arm)
A = J(R / "data/audit/v4n_wall_goalmap_spike_20261123/analysis.json")["c010"]; P = J(R / "data/audit/v4n_wall_penalty_stage2_20261118/analysis.json")["c010"]["means"]["ppo"]
K = ("familiar_trained_room", "moved_trained_room", "familiar_heldout_room", "moved_heldout_room"); o["memory"] = {k: [round(P[k], 1), round(A["means"]["bl8_none"][k], 1)] for k in K}
# 4  the fly
F = J(R / "site/data/fly/fly.json"); o["fly"] = {p: F["results"][p]["episodes_solved"] | {"n": F["results"][p]["n"]} for p in ("0.35", "0.15")}; o["far"] = F["far"]; o["controllers"] = F["controllers"]; o["llm"] = F["llm"]; o["contrasts"] = F.get("verdicts")
FR = 531; z = np.load(EMB / "data/audit/fly_arc_page_b_20261210/rec/wa30_7-vision-s2/rec.npz"); o["rec_keys"] = {k: list(z[k].shape) for k in z.files}; o["frame"] = FR; o["decision"] = int(z["frame"][FR]); o["eye"] = {"lum": z["lum"][FR].tolist(), "p": z["p"][int(z["frame"][FR])].round(2).tolist(), "y": z["y"][int(z["frame"][FR])].tolist(), "x": F["eye"]["x"], "yy": F["eye"]["y"]}
# 5  one recorded decision of a person: what the camera sees there, and the legal moves
sys.path[:0] = [str(R), str(R / "scripts")]; from arc_fly.unified_env import load_tasks; import tartarus_visual_env as V
import inspect; view = next(c for n, c in inspect.getmembers(V, inspect.isclass) if hasattr(c, "hfov"))(); task = next(t for t in load_tasks(R / "data/unified/tartarus/tasks.json") if t.id == "tartarus/21/7"); W = np.asarray(task.walkable); cand = []
for t in T:
    if t["task_id"] != "tartarus/21/7": continue
    c = [tuple(x) for x in t["cells"]]
    for i in range(1, len(c) - 1):
        h = (c[i][0] - c[i - 1][0], c[i][1] - c[i - 1][1]); m = (c[i + 1][0] - c[i][0], c[i + 1][1] - c[i][1])
        if abs(h[0]) + abs(h[1]) != 1 or abs(m[0]) + abs(m[1]) != 1: continue
        rel = {(0, 1): "ahead", (1, 0): "right", (-1, 0): "left", (0, -1): "back"}; f = lambda q: rel[(q[0] * h[1] - q[1] * h[0], q[0] * h[0] + q[1] * h[1])]
        legal = [f(q) for q in ((0, 1), (1, 0), (0, -1), (-1, 0)) if 0 <= c[i][0] + q[0] < 10 and 0 <= c[i][1] + q[1] < 10 and W[c[i][0] + q[0], c[i][1] + q[1]]]
        cand.append((t["subject"], i, c[i], h, f(m), sorted(legal), t["species"]))
from PIL import Image; o["choice"] = {}
for sp in ("human", "rat"):                                                     # the first recorded turn with all four moves legal
    C = next(x for x in cand if x[6] == sp and x[4] in ("left", "right") and len(x[5]) == 4 and (sp == "rat" or x[2] == (8, 1))); o["choice"][sp] = {"subject": C[0], "cell": C[2], "move": C[4], "legal": C[5]}
    Image.fromarray((V.render(view, W, C[2], C[3])[0].clip(0, 1) * 255).astype(np.uint8)).save(OUT / f"view_{sp}.png")
# 6  the level as the benchmark gives it
G = np.load(EMB / "data/arc_corpus/arc_all_levels.npz")["wa30#7"]; pal = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in F["palette"]], np.uint8); Image.fromarray(pal[G[0]]).save(OUT / "arc_frame.png")
(OUT / "poster.json").write_text(json.dumps(o, indent=1)); print(o["choice"], o["gain"], o["memory"], o["decision"], o["eye"]["p"])
