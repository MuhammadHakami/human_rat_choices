"""Page data for the fly section: site/data/fly/ from the two registered fly studies in the embodiome repository.
  python tools/build_site_fly.py STUDY_B STUDY_A [EMBODIOME]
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
    examples.append(dict(id=d.name, level=k, arm=r["arm"], seed=r["seed"], plume=r["inter"], solved=r["solved"], decisions=r["ticks"], budget=r["budget"], frames=n,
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
(OUT / "fly.json").write_text(json.dumps(out) + "\n")
print("fly.json", (OUT / "fly.json").stat().st_size, "examples", [(e["id"], e["frames"]) for e in examples], "dir", sum(f.stat().st_size for f in OUT.iterdir()) // 1024, "KB")
