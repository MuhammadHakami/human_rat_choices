"""Everything the film draws, pulled from the records into talk/build/film.json.  python talk/film_data.py   (needs numpy; after poster/build, talk/moment.mjs, talk/layers.py, tools/eye_to_map.py)"""
import gzip, json, sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]; EMB = Path.home() / "Documents/papers/embodiome"; J = lambda p: json.loads(Path(p).read_text()); B = R / "poster/build"; sys.path.insert(0, str(R)); from arc_fly.unified_env import load_tasks
P, bio, br, dmg = J(B / "poster.json"), J(R / "site/data/bio.json"), J(R / "site/data/brain.json"), J(B / "damage.json"); rooms = {r["configuration"]: r for r in J(R / "site/data/env.json")["rooms"]}; o = {}
t = next(t for t in load_tasks(R / "data/unified/tartarus/tasks.json") if t.id == "tartarus/21/7"); T = [q for q in J(R / "data/unified/tartarus_trajectories.json")["trials"] if q["task_id"] == t.id]
o["animals"] = dict(walk=np.asarray(t.walkable).astype(int).tolist(), goal=[int(v) for v in t.goal], spawn=[int(v) for v in t.spawn], **{s: [[[int(a), int(b)] for a, b in q["cells"]] for q in T if q["species"] == s] for s in ("human", "rat")}); o["back"] = P["back"]
def frozen(arm):
    out = []
    for sd in range(1000, 1030): e = next(e for e in json.loads(gzip.decompress((EMB / f"data/audit/wacv_fresh_rooms_confirm_claude/cohort/main/{arm}/seed{sd}/pair0_A.full.json.gz").read_bytes()))["episodes"] if tuple(e.get("spawn", ())) == (6, 5) and e["rotation_index"] == 0); out.append([e["path"], bool(e["success"])])
    return out
o["swap"] = dict(walk=rooms[100]["walkable"], goal=[3, 3], spawn=[6, 5], human=frozen("human_bc"), legal=frozen("human_legal_uniform"), choice=P["choice"]["human"], gain=P["gain"], rooms=bio["rooms"])
L = J(B / "rollouts.json"); o["old"] = dict(walk=rooms[100]["walkable"], goal=[3, 3], moved=rooms[100]["moved_goal"], **{k: [[e["path"], bool(e["ok"])] for r in L["runs"] if r["kind"] == k and r["cfg"] == 100 and r["goal"] == "old" for e in r["paths"]] for k in ("ppo", "bl8s")}, means=P["memory"])
o["ladder"] = [[n, round(sum(v) / 4)] for n, v in bio["ladder"]]; F = bio["life"]; X = F["example"]; o["life"] = dict(walk=X["walk"], goals=X["goals"], paths=X["paths"], end={a: X["success"][a][7] for a in ("curious", "ppo_replay")}, curve={a: [q[0] for q in F["all"][a]] for a in ("curious", "ppo_replay")}, speed=[q[0] for q in F["speed"]["curious"]], ci=F["contrasts"]["P0"]["units"])
o["brain"] = dict(keys=br["example"]["keys"], group=br["group"], sim={b: {k: v["ci"][0] for k, v in br["sim"][b]["systems"].items()} for b in ("CA1", "hippocampus")}, gap={b: br["sim"][b]["systems"]["Kenyon cells"]["gap"] for b in ("CA1", "hippocampus")}, trips=br["trips"], sentences=br["sentences"], units=br["example"]["units"], read={k: {a: v[0] for a, v in br["read"]["rat"][k].items()} for k in ("CA1", "circuit")})
o["fly"] = P["fly"]["0.35"]; o["flythin"] = P["fly"]["0.15"]; o["flywall"] = {k: P["reach"]["near"][f"gate {k}"]["wall_targets_per10s"][0] for k in ("vision", "blind")}; o["flyfar"] = [P["reach"]["far"]["gate vision"]["solved"], P["reach"]["far"]["gate vision"]["runs"]]; o["far"] = P["far"]["results"]["0.35"]["episodes_solved"]["vision"]; A_ = P["ablate"]["far"]; o["flyabl"] = {k: [A_[m]["solved"], A_[m]["runs"]] for k, m in (("on", "mem"), ("naive", "naive"))}; o["offmap"] = P["offmap"][0]      # the repaired fly (registered 2026-12-18)
les = J(R / "data/audit/v4n_map_damage_20261216/analysis.json")
o["damage"] = dict(walk=rooms[dmg["cfg"]]["walkable"], goal=dmg["goal_cell"], runs={k: dict(ok=d["ok"], n=d["n"], lost=d["lost"], paths=[[e["path"], bool(e["ok"])] for e in d["paths"]]) for k, d in dmg["shares"].items()}, shares=les["shares"], curve={k: [c[0] for c in les["curves"][k]["steps_back"]] for k in ("map", "habit")})
W = J(R / "data/audit/v4n_eye_to_map_20261217/results.json")["rows"]; ag = sorted({(r["prior"], r["seed"]) for r in W}); o["wire"] = dict(an=J(R / "data/audit/v4n_eye_to_map_20261217/analysis.json"), agents={a: [sum(r["bumps"] for r in W if (r["prior"], r["seed"]) == g and r["arm"] == a) / sum(r["n"] for r in W if (r["prior"], r["seed"]) == g and r["arm"] == a) for g in ag] for a in ("none", "wire")})
o["know"] = J(R / "talk/layers.json")["layers"]; ws = J(EMB / "data/audit/v4n_wsp_goalmap_20261124/analysis.json")["c010"]["wsp_spike_none_minus_wavefront"]["moved_heldout_room"]; o["transformer"] = [ws["mean"], *ws["ci95"]]
o["checks"] = dict(people=len(o["animals"]["human"]), rats=len(o["animals"]["rat"]), human=sum(q[1] for q in o["swap"]["human"]), legal=sum(q[1] for q in o["swap"]["legal"]), ppo=[sum(q[1] for q in o["old"]["ppo"]), len(o["old"]["ppo"])], map=[sum(q[1] for q in o["old"]["bl8s"]), len(o["old"]["bl8s"])])
H = EMB / "data/audit/fly_arc_tu93_20261224"; ST = EMB / "data/audit/fly_arc_tu93_strict_20261224"; z = np.load(ST / "rec/1_fearoff_0/rec.npz"); q = P["eye"]; ck = J(ST / "rec/1_fearoff_0/check.json"); assert ck["same"] and ck["engine"]["won"]      # study H: TU93, a real ARC-AGI-3 game; what both eyes and the five wall neurons report, frame by frame, in the walk the film shows
def spikes(l):                                                                    # the OFF neuron of the study
    v = n = 0; I = 4 * (1 - l / 255)
    for _ in range(30):
        v += (I - v) / 10
        if v >= 1: n += 1; v = 0
    return n
import importlib.util as U_; sp_ = U_.spec_from_file_location("embodiome_tu93", EMB / "arc_fly/tu93.py"); tu93 = U_.module_from_spec(sp_); sp_.loader.exec_module(tu93); PAD = (z["occ"].shape[0] - 11) // 2; won = tu93.judge(1, [tuple(n) for n in ck["nodes"]]); lv = tu93.level(1); assert won["won"] and won["moves"] == ck["engine"]["moves"]
cells = [(int(round(z["spawn"][0] - y / 6)) - PAD, int(round(z["spawn"][1] + x / 6)) - PAD) for x, y in z["xy"]]; t_of, n = [0], 0      # the moment the fly makes each move of the game
for i_, c_ in enumerate(cells):
    if n + 1 < len(ck["nodes"]) and tuple(ck["nodes"][n + 1]) == c_: n += 1; t_of.append(i_ / len(cells))
gap = np.abs(z["xy"][-1] - (z["goal"][::-1] - z["spawn"][::-1]) * [6, -6]).max(); assert len(t_of) == len(ck["nodes"]) - 1 and gap < 3.4, (len(t_of), gap); t_of.append(1.);      # the recorder stops one step before the body crosses onto the exit tile (3 mm from its centre): that is the last move
g0 = tu93.module().Tu93(); g0.set_level(0); first = np.asarray(g0.camera.render(g0.current_level.get_sprites()))[:64, :64]; fr_ = [first] + [np.asarray(f)[:64, :64] for f in won["frames"]]; 
from arcengine import ActionInput, GameAction; A_ = {(-1, 0): GameAction.ACTION1, (1, 0): GameAction.ACTION2, (0, -1): GameAction.ACTION3, (0, 1): GameAction.ACTION4}; sg = lambda v: (v > 0) - (v < 0)
for (r_, c_), (r2, c2) in zip(ck["nodes"], ck["nodes"][1:]): last = g0.perform_action(ActionInput(id=A_[sg(r2 - r_), sg(c2 - c_)])).frame
fr_[-1] = np.asarray(last[-2])[:64, :64]; assert not (fr_[-1] == 14).any() and (np.asarray(last[-1])[:64, :64] == 14).any()      # the engine's own picture of the player on the exit; its next one already is level 2
C_ = np.array([spikes(v) for v in range(256)]); np.savez_compressed(R / "talk/build/fly_eye.npz", lum=z["lum"].astype(np.uint8), fires=C_[z["lum"].astype(int)] >= .9 * C_[int(z["lum"].min())], p=z["p"][z["frame"]], x=q["x"], y=q["yy"], pale=q["pale"], game=np.stack(fr_).astype(np.uint8), t_of=np.array(t_of), pal=np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in J(R / "site/data/fly/fly.json")["palette"]], np.uint8))
o["tu93"] = P["tu93"]; o["vla"], o["keep"] = P["vla"], P["keep"]
X = J(R / "data/audit/v4n_explorer_20261224/analysis.json"); Y = J(R / "data/audit/v4n_life_explorer_20261224/analysis.json"); assert all(X["verdicts"].values()) and all(Y["verdicts"].values()); o["explore"] = dict(far={a: [q_[0] for q_ in X["found"]["far"][a]] for a in ("shipped", "explorer+wire", "ppo")}, old1=X["found"]["old"]["explorer+wire"][0][0], ratio={a: Y["late_over_early"][a][0] for a in ("room", "room+trust")}, curve=Y["curve"])
A_ = P["ablate"]; o["fourfar"] = {m: [A_["far"][m]["solved"], A_["far"][m]["runs"]] for m in ("none", "mem", "gate", "both", "naive")}; o["fournear"] = {m: [A_["near"][m]["solved"], A_["near"][m]["runs"]] for m in ("none", "mem", "gate", "both", "naive")}
(R / "talk/build/film.json").write_text(json.dumps(o)); print(o["checks"], o["ladder"], [round(v) for v in o["life"]["speed"]], o["transformer"], o["life"]["ci"], o["brain"]["read"])
