"""Page data for the fly section: site/data/fly/ from the two registered fly studies in the embodiome repository.
  python tools/build_site_fly.py STUDY_B STUDY_A [EMBODIOME] [BEFORE]
  With BEFORE (study B as registered on 2026-12-10, the fly whose steering was wrong) STUDY_B is the repaired fly in the same file layout
  (embodiome/data/audit/fly_arc_steer_20261218/page, written by scripts/fly_arc_steer_export_claude_20261218.py): every example then carries the
  path the old fly walked in the same run, and `before` / `repair` hold the old results and the registered before-and-after readout.
  STUDY_B = embodiome/data/audit/fly_arc_page_b_20261210   the audited goal rule on 26 held-out ARC-AGI-3 mazes (the examples come from here)
  STUDY_A = embodiome/data/audit/fly_arc_page_20261210     the 13 controllers' layouts: far goals, aversive decoy mid-arena
Reads PROTOCOL.json, results.json, analysis.json, STUDY_B/analysis_clean.json (the headline: 23 layouts, the three that
duplicate a level the wall neurons were fitted on removed), rec/<id>/{rec.npz, result.json, chase.mp4}, the compiled
ARC-AGI-3 corpus (first frame of each level, MIT licence, ARC Prize Foundation) and the recorded controller scores.
Writes fly.json, <id>.bin (per video frame: 28 float32, then 2 x 721 uint8 ommatidia) and <id>.mp4."""
import json, shutil, sys
from pathlib import Path
import numpy as np

S, SA, ROOT = Path(sys.argv[1]), Path(sys.argv[2]), Path(__file__).resolve().parents[1]; EMB = Path(sys.argv[3]) if len(sys.argv) > 3 else S.parents[2]; OUT = ROOT / "site/data/fly"; OUT.mkdir(parents=True, exist_ok=True)
BEFORE = Path(sys.argv[4]) if len(sys.argv) > 4 else None
for old in [*OUT.glob("*.bin"), *OUT.glob("*.mp4"), OUT / "fly.json"]: old.unlink(missing_ok=True)      # never leave an earlier build's files behind
PAL = ["#FFFFFF", "#CCCCCC", "#999999", "#666666", "#333333", "#000000", "#E53AA3", "#FF7BCC", "#F93C31", "#1E93FF", "#88D8F1", "#FFDC00", "#FF851B", "#921231", "#4FCC30", "#A356D6"]
P, RES, A26, A = [json.loads((S / f).read_text()) for f in ("PROTOCOL.json", "results.json", "analysis.json", "analysis_clean.json")]
PA = json.loads((SA / "PROTOCOL.json").read_text()); AA = json.loads((SA / "analysis.json").read_text()) if (SA / "analysis.json").exists() else None; RESA = json.loads((SA / "results.json").read_text())   # study A may still be running
corpus = np.load(EMB / "data/arc_corpus/arc_all_levels.npz")
r1 = lambda v: [round(float(x) * 100, 1) for x in v]

# the eye: centre of each ommatidium in the raw eye image (flygym Retina, Apache-2.0)
sys.path.insert(0, str(EMB / "flygym-repo/src"))
from flygym.vision.retina import Retina
idm = Retina().ommatidia_id_map; rr, cc = np.nonzero(idm > 0); ids = idm[rr, cc] - 1; cnt = np.bincount(ids)
eye = dict(x=[round(float(v), 4) for v in np.bincount(ids, cc) / cnt / idm.shape[1]], y=[round(float(v), 4) for v in np.bincount(ids, rr) / cnt / idm.shape[0]])

examples, levels = [], {}
for d in sorted((S / "rec").iterdir()):
    if not (d / "rec.npz").exists(): continue
    z, r = np.load(d / "rec.npz"), json.loads((d / "result.json").read_text()); f = z["frame"]; n = len(f)
    assert len(z["lum"]) == n and f.max() < len(z["xy"])
    num = np.concatenate([z["xy"][f], z["hd"][f, None], z["phase"][f, None].astype(np.float32), z["od"][f], z["p"][f], z["y"][f].astype(np.float32), z["motion"][f].reshape(n, 12)], 1).astype("<f4")
    assert num.shape == (n, 28)
    (OUT / f"{d.name}.bin").write_bytes(num.tobytes() + z["lum"].reshape(n, -1).tobytes()); shutil.copy(d / "chase.mp4", OUT / f"{d.name}.mp4")
    k = r["level"]
    levels[k] = dict(occ=["".join(map(str, row)) for row in z["occ"]], spawn=z["spawn"].tolist(), goal=z["goal"].tolist(), cell_mm=float(z["cell_mm"]), opt=r["opt"],
                     arc="".join("%x" % v for v in corpus[k][0].ravel()))
    old = None
    if BEFORE and (BEFORE / "rec" / d.name / "rec.npz").exists():                 # the same level, arm, seed and plume, walked by the fly as first registered
        zo, ro = np.load(BEFORE / "rec" / d.name / "rec.npz"), json.loads((BEFORE / "rec" / d.name / "result.json").read_text())
        assert (zo["occ"] == z["occ"]).all() and (ro["level"], ro["arm"], ro["seed"], ro["inter"]) == (r["level"], r["arm"], r["seed"], r["inter"])
        old = dict(solved=ro["solved"], decisions=ro["ticks"], path_mm=round(ro["path"], 1), xy=np.round(np.concatenate([zo["xy"][::6], zo["xy"][-1:]]), 1).tolist())
    examples.append(dict(before=old, xy=np.round(np.concatenate([z["xy"][::6], z["xy"][-1:]]), 1).tolist(), id=d.name, level=k, arm=r["arm"], seed=r["seed"], plume=r["inter"], solved=r["solved"], decisions=r["ticks"], budget=r["budget"], frames=n,
                         every=int(f[1] - f[0]) if n > 1 else 1, seconds=round(r["ticks"] * 0.03, 1), path_mm=round(r["path"], 1), reverses=r["reverses"], vision_acc=r["vision_acc"],
                         valence=[round(float(v), 3) for v in z["valence"]], kc=dict(n=int(z["n_kc"]), active=int(z["kc_active"]), val=[round(float(v), 3) for v in z["kc_val"][:200]])))

def boot(v, n=10000, seed=0):
    v = np.asarray(v, float); m = v[np.random.default_rng(seed).integers(0, len(v), (n, len(v)))].mean(1)
    return r1([v.mean(), np.quantile(m, .025), np.quantile(m, .975)])
ctrl = {ch: [dict(tag=r["tag"], solve=boot(list(r["per_cond"].values())), per=[v * 100 for v in r["per_cond"].values()]) for r in json.loads((EMB / f"data/ladder/arc_eval_{ch}.json").read_text())] for ch in ("odour", "default")}
names = {r["tag"]: (r["name"].split(" (")[0], r["kind"]) for r in json.loads((EMB / "data/ladder/arc_13controllers.json").read_text())}
llm = json.loads((EMB / "data/arc_corpus/avo_class_sonnet.json").read_text())
def block(An, levels, res):
    return {i: dict(solve={a: r1(v) for a, v in An[i]["solve"].items()}, per_level={a: [round(d[k] * 100, 1) for k in levels] for a, d in An[i]["per_level"].items()},
                    wall_targets={a: [round(x, 2) for x in v] for a, v in An[i]["wall_targets_per100"].items()}, reverses={a: [round(x, 2) for x in v] for a, v in An[i]["reverses_per1000"].items()},
                    slowness={a: [round(x, 1) for x in v] for a, v in An[i]["decisions_per_optimal_cell"].items()}, vision_acc=round(An[i]["vision_acc"] * 100, 1), n=An[i]["n"], episodes_solved={a: sum(r["solved"] for r in res if r["level"] in levels and r["arm"] == a and str(r["inter"]) == i) for a in An[i]["solve"]}) for i in An if i[:1].isdigit()}
# the three levels the LLM agent harness was run on (same goal rule as study B): what the seeing fly did there
dev = json.loads((S / "devtry.json").read_text())
def seeing(k):
    t = [r for r in RES if r["level"] == k and r["arm"] == "vision" and r["inter"] == 0.35 and "error" not in r]; src = "test"
    if not t: t, src = [r for r in dev if r["level"] == k and r["arm"] == "vision" and "error" not in r], "dev"      # a level its wall neurons were fitted on
    return dict(solved=sum(r["solved"] for r in t), n=len(t), source=src, decisions=round(float(np.median([r["ticks"] for r in t]))) if t else None)
out = dict(palette=PAL, eye=eye, levels=levels, examples=examples, test_levels=list(A["levels"]), dropped=list(A["dropped"]), plumes=P["plume"], registered=P["registered_utc"],
           arms=dict(vision="sees the walls", map="given the map", blind="no wall sense"),
           results=block(A, list(A["levels"]), RES), registered26=block(A26, list(P["test_levels"]), RES),
           far=dict(levels=list(PA["test_levels"]), registered=PA["registered_utc"], results=block(AA, list(PA["test_levels"]), RESA)) if AA else None,
           wall_neurons=dict(val_acc=r1(PA["wall_neurons"]["val_acc"]), val_majority=r1(PA["wall_neurons"]["val_majority"]), n_fit=PA["wall_neurons"]["n_fit"], rays=PA["wall_neurons"]["rays_deg"]),
           controllers=dict(names=names, odour=ctrl["odour"], coords=ctrl["default"]),
           llm=[dict(level=r["level"], solved=r["solved"], calls=r["llm_calls"], minutes=round(r["wall_s"] / 60), fly=seeing(r["level"])) for r in llm],
           verdicts=dict(B=A26["verdicts"], B_clean=A["verdicts"], A=AA["verdicts"] if AA else None),
           source="pre-registered; embodiome data/audit/fly_arc_page_b_20261210 and fly_arc_page_20261210 (PROTOCOL.json, results.json, record.json)")
if BEFORE:
    PB, AB, RB, C = [json.loads((BEFORE / f).read_text()) for f in ("PROTOCOL.json", "analysis_clean.json", "results.json")] + [json.loads((S.parent / "analysis.json").read_text())]
    assert AB["levels"] == A["levels"]
    out["before"] = dict(registered=PB["registered_utc"], results=block(AB, list(AB["levels"]), RB))
    r2 = lambda v: [round(float(x), 2) for x in v]; keep = lambda E: {a: dict(solved=E[a]["solved"], slowness={k: r1([x / 100 for x in v]) for k, v in E[a]["decisions_per_optimal_cell"].items()},
        path={k: r2(v) for k, v in E[a]["path_over_shortest_both_solved"].items() if k != "levels" and k != "median_of_runs"}, median=r2(E[a]["path_over_shortest_both_solved"]["median_of_runs"].values()), both=E[a]["path_over_shortest_both_solved"]["levels"]) for a in ("vision", "map", "blind") if a in E}
    out["repair"] = dict(tau=C["tau"], seconds=round(C["tau"] * 0.03, 1), verdicts=C["verdicts"], results={i: keep(E) for i, E in C["clean_23"].items()}, verdicts_b=AB["verdicts"])
    out["source"] = "pre-registered 2026-12-18; embodiome data/audit/fly_arc_steer_20261218 (PROTOCOL.json, results.json, analysis.json); before: fly_arc_page_b_20261210; far goals: fly_arc_page_20261210"
    # two addenda of the same day, read when finished: the steering repair alone (nothing added to the fly), and the repaired fly on the far goals
    ONLY, FAR = (S.parents[1] / d for d in ("fly_arc_steer_only_20261218", "fly_arc_steer_far_20261218"))
    if (ONLY / "analysis.json").exists():
        O = json.loads((ONLY / "analysis.json").read_text()); r1d = lambda v: [round(float(x), 1) for x in v]
        out["repair"]["steering_only"] = dict(registered=json.loads((ONLY / "PROTOCOL.json").read_text())["registered_utc"], verdicts=O["verdicts"], results={i: dict(runs=E["runs"], solved=E["solved"],
            slowness={n: r1d(v) for n, v in E["decisions_per_optimal_cell"].items()}, path={n: r2(v) for n, v in E["path_over_shortest_all_solved"].items() if n != "levels"}, levels=E["path_over_shortest_all_solved"]["levels"],
            median={n: round(v, 2) for n, v in E["median_path_over_shortest_of_solved_runs"].items()}) for i, E in O["clean_23"].items()})
    if (FAR / "analysis.json").exists():
        D = json.loads((FAR / "analysis.json").read_text())
        out["far_repaired"] = dict(registered=json.loads((FAR / "PROTOCOL.json").read_text())["registered_utc"], verdicts=D["verdicts"], best_controller=round(D["best_controller_odour"] * 100, 1),
            **{a: dict(solved=D[a]["solved"], layouts=D[a]["layouts_with_a_solve"], solve={k: r1(v) for k, v in D[a]["solve"].items()}, per_layout=[round(v * 100, 1) for v in D[a]["per_layout"].values()]) for a in ("vision", "map")})
    REACH = S.parents[1] / "fly_arc_reach_20261218"              # one rule of ours for far goals, and the fly's decision against PPO with the same inputs and outputs
    if (REACH / "analysis.json").exists():
        Z = json.loads((REACH / "analysis.json").read_text()); pc = lambda v: [round(float(x) * 100, 1) for x in v]
        pick = lambda b: dict(solved=b["solved"], runs=b["runs"], layouts=b["layouts_all_solved"], solve=pc(b["solve"]), per_layout=[round(v * 100, 1) for v in b["per_layout"].values()], wall10=[round(float(x), 2) for x in b["wall_targets_per10s"]],
                              path=None if b["path_over_shortest_solved"] is None else round(b["path_over_shortest_solved"], 2), budget=pc(b["budget_used"]), before=b.get("baseline_solved"))
        out["reach"] = dict(registered=json.loads((REACH / "PROTOCOL.json").read_text())["registered_utc"], verdicts=Z["verdicts"], far={k: pick(v) for k, v in Z["far"].items()}, near={k: pick(v) for k, v in Z["near_clean23"].items()},
                            contrasts={k: v for k, v in Z["contrasts"].items() if v is not None})
    ABL = S.parents[1] / "fly_arc_ablate_20261219"               # memory x fear, and the mushroom body with its learning erased
    if (ABL / "analysis.json").exists():
        Z = json.loads((ABL / "analysis.json").read_text()); q = lambda b: dict(solved=b["solved"], runs=b["runs"], layouts=b["layouts"], path=None if b["path_over_shortest_solved"] is None else round(b["path_over_shortest_solved"], 1))
        out["ablate"] = dict(registered=json.loads((ABL / "PROTOCOL.json").read_text())["registered_utc"], verdicts=Z["verdicts"], replay={k: [v["equal"], v["runs"]] for k, v in Z["replay"].items()}, far={k: q(v) for k, v in Z["far"].items()}, near={k: q(v) for k, v in Z["near_clean23"].items()})
(OUT / "fly.json").write_text(json.dumps(out) + "\n")
print("fly.json", (OUT / "fly.json").stat().st_size, "examples", [(e["id"], e["frames"]) for e in examples], "dir", sum(f.stat().st_size for f in OUT.iterdir()) // 1024, "KB")
