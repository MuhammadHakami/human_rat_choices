"""Page data for the four-level evidence (tools/levels_study.py results): site/data/levels.json, and the subspaces rounded.
  python tools/build_site_levels.py STUDY_DIR      (STUDY_DIR holds results.json and ../record.json)"""
import json, sys
from pathlib import Path
import numpy as np

S, ROOT = Path(sys.argv[1]), Path(__file__).resolve().parents[1]; R = json.loads((S / "results.json").read_text()); rec = json.loads((S.parent / "record.json").read_text())
AG, SEEDS, LV = ["bl8@human_bc", "human_bc", "rat_bc", "ppo@cold_ppo"], [1000, 1001, 1002, 1003, 1004], ["L1", "L2", "L3", "L4"]
st = lambda v: dict(m=round(float(np.mean(v)) * 100, 1), ci=round(float(2.776 * np.std(v, ddof=1) / np.sqrt(len(v))) * 100, 1), seeds=[round(x * 100, 1) for x in v])
out = dict(agents=AG, predictions={k: v[0] for k, v in rec["predictions"].items()}, source="pre-registered; embodiome data/audit/levels_page_20261209 (prereg.json, record.json); development analysis", per={})
for a in AG:
    u = [R[f"{a}_{s}"] for s in SEEDS]; key = lambda lv: "into_wall" if lv in ("L1", "L2") else "success"
    out["per"][a] = dict(clean={k: st([x["clean"][k] for x in u]) for k in ("success", "bump", "into_wall")},
        read={lv: st([x["readout"][lv]["acc"] - x["readout"][lv]["chance"] for x in u]) for lv in LV},
        erase={lv: dict(metric=key(lv), **st([x["erase"][lv][key(lv)] - x["rand"][lv][key(lv)] for x in u])) for lv in LV},
        steer={k: st([x["steer"][k] for x in u]) for k in u[0]["steer"]},
        amnesia=dict(success=st([x["amnesia"]["success"] - x["clean"]["success"] for x in u]), into_wall=st([x["amnesia"]["into_wall"] - x["clean"]["into_wall"] for x in u]), L3_agree=st([x["amnesia"]["L3_agree"] for x in u])))
    if a.startswith("bl8"): out["per"][a]["memory_off"] = st([x["erase"]["memory_off"]["success"] - x["clean"]["success"] for x in u])
(ROOT / "site/data/levels.json").write_text(json.dumps(out) + "\n")
p = ROOT / "site/data/levels_subspaces.json"; sub = json.loads(p.read_text())
p.write_text(json.dumps({k: dict(mu=[round(x, 4) for x in v["mu"]], U={l: [[round(x, 4) for x in row] for row in Q] for l, Q in v["U"].items()}) for k, v in sub.items()}) + "\n")
print("levels.json", (ROOT / "site/data/levels.json").stat().st_size, "subspaces", p.stat().st_size)
