"""Scores data/audit/v4n_map_damage_20261216 against its protocol.  python tools/lesion_analysis.py"""
import collections, hashlib, json
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]; A = R / "data/audit/v4n_map_damage_20261216"; P = json.loads((A / "PROTOCOL.json").read_text()); D = json.loads((A / "results.json").read_text())
assert all(hashlib.sha256((R / f).read_bytes()).hexdigest() == h for f, h in P["sha256"].items()), "code changed after registration"
cell = collections.defaultdict(list)
for r in D["rows"]: cell[(r["prior"], r["seed"], r["part"], r["share"])].append((100 * r["ok"] / r["n"], 100 * r["back"] / max(1, r["moves"])))
ag = sorted({k[:2] for k in cell}); V = lambda part, s, m: np.array([np.mean([x[m] for x in cell[(*a, "map" if s == 0 else part, s)]]) for a in ag]); T = {12: 2.201, 4: 3.182}
def ci(d): m, h = d.mean(), T[len(d)] * d.std(ddof=1) / len(d) ** .5; return [round(float(x), 2) for x in (m, m - h, m + h)]
seedm = lambda d: np.array([d[[i for i, a in enumerate(ag) if a[1] == s]].mean() for s in sorted({a[1] for a in ag})])
o = {"agents": len(ag), "shares": D["shares"], "curves": {p: {n: [ci(V(p, s, m)) for s in D["shares"]] for m, n in ((0, "goals"), (1, "steps_back"))} for p in ("map", "habit")}}
d = {"goals_map100": V("map", 1, 0) - V("map", 0, 0), "goals_habit100": V("habit", 1, 0) - V("map", 0, 0), "back_map5": V("map", .05, 1) - V("map", 0, 1), "goals_map5": V("map", .05, 0) - V("map", 0, 0)} | {f"back_map_minus_habit{round(100 * s)}": V("map", s, 1) - V("habit", s, 1) for s in (.2, .3, .4, .6, .8)}
o["contrasts"] = {k: {"agents": ci(v), "seeds": ci(seedm(v))} for k, v in d.items()}; c = {k: v["agents"] for k, v in o["contrasts"].items()}
o["verdicts"] = {"P1": c["goals_map100"][0] <= -50 and c["goals_map100"][2] < 0, "P2": -c["goals_habit100"][1] < 10, "P3": c["back_map5"][1] > 0 and -c["goals_map5"][0] < 5, "P4": all(v[1] > 0 for k, v in c.items() if k.startswith("back_map_minus"))}
(A / "analysis.json").write_text(json.dumps(o, indent=1)); print(json.dumps(o["contrasts"], indent=0), o["verdicts"])
for p in ("map", "habit"): print(p, [(s, g[0], b[0]) for s, g, b in zip(D["shares"], o["curves"][p]["goals"], o["curves"][p]["steps_back"])])
