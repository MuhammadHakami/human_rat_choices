"""Data for "What each layer knows" and "One missing wire" on the page: site/data/layers.json.
  python tools/build_site_layers.py
From talk/layers.json (linear reader per layer, 5 agents, descriptive, not registered) and the registered wire study
data/audit/v4n_eye_to_map_20261217 (14 agents, never-seen rooms, CPU). Checked by site/test/layers.mjs."""
import json
from collections import defaultdict
from pathlib import Path
R = Path(__file__).resolve().parents[1]; J = lambda p: json.loads((R / p).read_text()); S = "data/audit/v4n_eye_to_map_20261217"
L, A, rows = J("talk/layers.json")["layers"], J(f"{S}/analysis.json"), J(f"{S}/results.json")["rows"]
ORDER, ASK = ["eye", "place", "mlp1", "mlp2", "kenyon", "map"], ["where", "wall", "new"]
tot = defaultdict(lambda: [0, 0])
for r in rows: t = tot[r["arm"], r["prior"], r["seed"]]; t[0] += r["bumps"]; t[1] += r["n"]
each = {arm: [round(b / n, 3) for (a, _, _), (b, n) in sorted(tot.items()) if a == arm] for arm in A["means"]}
assert all(len(v) == A["agents"] for v in each.values())
out = dict(layers=ORDER, ask=ASK, read={q: [L[l][q] for l in ORDER] for q in ASK}, chance={q: L["chance"][q][0] for q in ASK},
           wire=dict(agents=A["agents"], bumps={a: A["means"][a]["bumps"] for a in A["means"]}, each=each, ok={a: A["means"][a]["ok"] for a in A["means"]},
                     diff=A["diff"]["wire_minus_none"], better=sum(w < n for w, n in zip(each["wire"], each["none"])), verdicts=A["verdicts"]))
(R / "site/data/layers.json").write_text(json.dumps(out, separators=(",", ":")))
print("site/data/layers.json", out["wire"]["bumps"], "better in", out["wire"]["better"], "of", A["agents"])
