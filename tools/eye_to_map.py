"""Score the missing-wire study: python tools/eye_to_map.py   (needs numpy, scipy; reads data/audit/v4n_eye_to_map_20261217/results.json)"""
import json
from pathlib import Path
import numpy as np
from scipy import stats
O = Path(__file__).resolve().parents[1] / "data/audit/v4n_eye_to_map_20261217"; R = json.loads((O / "results.json").read_text())["rows"]; ag = sorted({(r["prior"], r["seed"]) for r in R})
def per(arm, k, goal=None):                                                          # one number per agent, over its 15 never-seen rooms
    return np.array([100 * sum(r["ok"] for r in q) / sum(r["n"] for r in q) if k == "ok" else sum(r[k] for r in q) / sum(r["n"] for r in q) for a in ag for q in [[r for r in R if (r["prior"], r["seed"]) == a and r["arm"] == arm and goal in (None, r["goal"])]]])
def ci(v): v = np.asarray(v); h = stats.t.ppf(.975, len(v) - 1) * v.std(ddof=1) / len(v) ** .5; return [round(float(x), 3) for x in (v.mean(), v.mean() - h, v.mean() + h)]
seed = lambda v: [np.mean([q for q, a in zip(v, ag) if a[1] == s]) for s in sorted({a[1] for a in ag})]
out = dict(agents=len(ag), means={a: {k: ci(per(a, k)) for k in ("bumps", "moves", "ok")} for a in ("none", "wire", "sham", "truth")},
           diff={f"{a}_minus_none": {k: dict(agents=ci(per(a, k) - per("none", k)), seeds=ci(seed(per(a, k) - per("none", k)))) for k in ("bumps", "moves", "ok")} for a in ("wire", "sham", "truth")},
           by_goal={g: {a: {k: ci(per(a, k, g)) for k in ("bumps", "moves", "ok")} for a in ("none", "wire")} for g in ("old", "new")}, shortest=ci(per("none", "shortest")))
d = out["diff"]["wire_minus_none"]; w = per("wire", "bumps") - per("sham", "bumps")
out["verdicts"] = dict(P1_fewer_bumps=d["bumps"]["agents"][2] < 0 and d["bumps"]["seeds"][2] < 0, P2_fewer_moves=d["moves"]["agents"][2] < 0, P3_arrivals_not_lower_by_2=d["ok"]["agents"][1] > -2, P4_beats_sham=ci(w)[2] < 0)
(O / "analysis.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
