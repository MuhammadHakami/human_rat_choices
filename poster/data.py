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
# 3b  goals four or more cells from any remembered place: the stage-8 circuit (the family on the poster) and PPO
import re; L = (EMB / "data/audit/v4n_brainlike8_20261108/diagnosis/leakage_after_test.txt").read_text(); o["offmap"] = [float(re.search(k + r"\s+([\d.]+)% ±", L).group(1)) for k in (r"bl8 goal map, goal FAR from memory", r"PPO, goal FAR")]
# 4  the fly
F = J(R / "site/data/fly/fly.json"); o["fly"] = {p: F["results"][p]["episodes_solved"] | {"n": F["results"][p]["n"]} for p in ("0.35", "0.15")}; o["far"] = F["far"]; o["controllers"] = F["controllers"]; o["llm"] = F["llm"]; o["contrasts"] = F.get("verdicts")
o["flywall"] = {p: F["results"][p]["wall_targets"] for p in ("0.35", "0.15")}; o["flyfix"] = F.get("repair"); o["flyfar"] = F.get("far_repaired"); e = next(x for x in F["examples"] if x["id"] == "wa30_7-vision-s2"); b = e.get("before") or {}; o["flypath"] = dict(level={k: F["levels"]["wa30#7"][k] for k in ("occ", "spawn", "goal", "cell_mm")}, after=e["xy"], before=b.get("xy"), decisions=[b.get("decisions"), e["decisions"]])   # the repaired fly (2026-12-18) and the same run before the repair
H = EMB / "data/audit/fly_arc_tu93_20261224"; ST = EMB / "data/audit/fly_arc_tu93_strict_20261224"; z = np.load(ST / "rec/1_fearoff_0/rec.npz"); ck = J(ST / "rec/1_fearoff_0/check.json"); assert ck["same"] and ck["engine"]["won"]; FR = 194      # study H: TU93, a real ARC-AGI-3 game. The moment of the poster's big picture: what both eyes and the five wall neurons report there
o["frame"] = FR; o["decision"] = int(z["frame"][FR]); o["eye"] = {"lum": z["lum"][FR].tolist(), "p": z["p"][int(z["frame"][FR])].round(2).tolist(), "x": F["eye"]["x"], "yy": F["eye"]["y"]}
an = J(H / "analysis.json") if (H / "analysis.json").exists() else None; sa = J(ST / "analysis.json");o["tu93"] = dict(shown=ck["engine"]["moves"], analysis=an, pending=sa["pending"], level1={f: [[x["seed"], x["on_exit"], x["moves"], x["won"]] for x in v] for f, v in sa["flies"].items()})
from flygym.vision.retina import Retina; o["eye"]["pale"] = Retina().pale_type_mask.astype(int).tolist()      # which facets read blue (1) and which green (0), as flygym assigns them
# 4b  far goals, and the fly's decision against PPO with the same inputs and outputs (study E)
AF = EMB / "data/audit/fly_arc_ablate_20261219/analysis.json"; a = J(AF); o["ablate"] = {k: {m: {q: v[q] for q in ("solved", "runs", "path_over_shortest_solved")} for m, v in a[k2].items()} for k, k2 in (("far", "far"), ("near", "near_clean23"))}      # study F: memory x fear, and the untaught mushroom body
AG = EMB / "data/audit/fly_arc_ablate_floor_20261219/analysis.json"      # study G: the searching fly with no fear at all
if AG.exists(): o["floor"] = {m: {q: J(AG)[m][q] for q in ("solved", "runs")} for m in ("sgate", "snofear")}
RE = EMB / "data/audit/fly_arc_reach_20261218"; a = J(RE / "analysis.json"); o["reach"] = {"far": a["far"], "near": a["near_clean23"], "verdicts": a["verdicts"], "contrasts": a["contrasts"], "registered": J(RE / "PROTOCOL.json")["registered_utc"]}
q = RE / "rec/far_wa30_7-vision-s2"
if (q / "rec.npz").exists(): z2 = np.load(q / "rec.npz"); o["reach"]["path"] = {"level": {"occ": ["".join(str(int(v)) for v in row) for row in z2["occ"]], "spawn": z2["spawn"].tolist(), "goal": z2["goal"].tolist(), "cell_mm": float(z2["cell_mm"])}, "xy": z2["xy"][::max(1, len(z2["xy"]) // 600)].round(1).tolist(), "opt": J(q / "result.json")["opt"]}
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
# 6  the level as the official game shows it
import importlib.util as U_; sp_ = U_.spec_from_file_location("embodiome_tu93", EMB / "arc_fly/tu93.py"); tu93 = U_.module_from_spec(sp_); sp_.loader.exec_module(tu93); lv = tu93.level(1); g = tu93.module().Tu93(); g.set_level(0); won = tu93.judge(1, [tuple(n) for n in ck["nodes"]]); assert won["won"] and won["moves"] == ck["engine"]["moves"]; o["tu93"] |= dict(allowed=lv["allowed"], best=lv["opt"] // 2)
pal = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in F["palette"]], np.uint8); Image.fromarray(pal[np.asarray(g.camera.render(g.current_level.get_sprites()))[9:55, 9:55]]).resize((690, 690), 0).save(OUT / "tu93_frame.png")      # the middle of the game screen; the rest is black
X = J(R / "data/audit/v4n_explorer_20261224/analysis.json"); Y = J(R / "data/audit/v4n_life_explorer_20261224/analysis.json"); Z_ = J(R / "data/audit/v4n_eye_on_photos_20261224/results.json"); assert all(all(q["verdicts"].values()) for q in (X, Y, Z_)); o["explore"] = dict(far={a: [q[0] for q in X["found"]["far"][a]] for a in ("shipped", "explorer+wire", "ppo")}, ratio={a: Y["late_over_early"][a][0] for a in ("room", "room+trust")}); o["photos"] = {n: Z_[n]["auc"][0] for n in ("sparse", "linear")} | dict(views=Z_["views"])
RM = R / "data/audit/v4n_rosetta_matched_20261031"; B_ = J(RM / "lexfree/analysis.json"); arms4 = ("human_bc", "human_legal_uniform", "rat_bc", "cold_ppo"); per = collections.defaultdict(list); [per[k.split("/")[0]].append(v) for k, v in B_["B"].items()]; import glob
one = lambda q: 100 * float(np.mean([np.mean([x[q] for x in per[a]]) for a in arms4])); loop = [100 * x["goals"] / x["trials"] for x in map(J, glob.glob(str(RM / "lexfree/closed/human_bc/seed*/cfg*.json")))]; own = float(re.search(r"human choices & 76 & 77 & 46 .*& ([\d.]+)\\\\", (R / "paper/wacv2027/vision4neuro_camera_supp.tex").read_text()).group(1)); N_ = J(RM / "brains/foscttm_summary.json"); KP = J(R / "site/data/results.json")["kpi"]
o["vla"] = dict(guess=one("majority"), read=one("text"), views=float(np.mean(loop)), random=13.3, own=own, same=N_["N"]["human_bc|human_bc"]["0"][0], rats=N_["N"]["human_bc|rat_bc"]["0"][0], view_act=N_["P"]["image-act|prior:human_bc"]["0"][0]); o["keep"] = {a: KP[f"ppo/{a}/familiar_trained_room"][0] for a in arms4 if a != "rat_bc"}; print(o["vla"], o["keep"])
(OUT / "poster.json").write_text(json.dumps(o, indent=1)); print(o["choice"], o["gain"], o["memory"], o["decision"], o["eye"]["p"])
