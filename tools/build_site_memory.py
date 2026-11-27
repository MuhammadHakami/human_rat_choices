"""Memory section of the project page: our goal memory against the CMM memory adapted to local rules, inside the same spiking
goal-map circuit (development study, penalty 0.10, scripts/v4n_biocmm_claude_20261125.py). Nothing here is a new result:
weights come from the development checkpoints (ours) and the exact re-runs that kept the CMM slots
(scripts/v4n_biocmm_page_claude_20261126.py); the table is read from the 30-run development records.
  python tools/build_site_memory.py --study DIR      (DIR = data/audit/v4n_biocmm_20261125)
Rooms: the development (exposed) rooms, not the page's registered rooms.
Writes site/data/models/<prior>_w10_<seed>.bin, site/data/learned/mem_{ours,cmm}_<prior>_<seed>.bin and site/data/memory.json.
Checked by: node site/test/memory.mjs
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_site_data as BS

PRIORS = ("human_bc", "human_legal_uniform", "cold_ppo")
KEYS = ("moved_trained_room", "familiar_trained_room", "moved_heldout_room", "familiar_heldout_room")
ARMS = ("ours", "rep", "rep_d0", "rep_M45", "rep_L1", "rep_sync", "add1", "add3", "stm")
CMM = dict(L=8, M=10, rho=.95, d=.5, beta=10.)                           # arm "rep" of the study


def table(dev):
    out = {}
    for base in ("none", "inferred"):
        rec = {a: {(r["prior"], r["seed"]): r for r in (json.loads(f.read_text()) for f in (dev / f"{base}_{a}").glob("*/seed*.json"))} for a in ARMS}
        for a in ARMS:
            assert len(rec[a]) == 30, (base, a, len(rec[a]))
            row = {}
            for k in KEYS:
                v = np.array([rec[a][u][k] for u in sorted(rec["ours"])]) * 100 / 30; o = np.array([rec["ours"][u][k] for u in sorted(rec["ours"])]) * 100 / 30
                d = v - o; row[k] = [round(v.mean(), 1), round(d.mean(), 1), round(2.045 * d.std(ddof=1) / np.sqrt(len(d)), 1)]
            out[f"{base}/{a}"] = row
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--study", required=True); q = ap.parse_args()
    S, site = Path(q.study), BS.OUT; seeds = json.loads((site / "circuits.json").read_text())["seeds"]; units = []; cfg = None
    for s in seeds:
        i, w = BS.kc(s); P = np.zeros((64, 2048), np.float32)
        for j in range(2048): P[i[j], j] = w[j]
        for p in PRIORS:
            for arm, root in (("ours", S / "dev/c010/_none_ours/c010"), ("cmm", S / "page/c010/_none_rep/c010")):
                f = root / "raw/bl8_none" / p / f"seed{s}.final.pt"; sd = torch.load(f, map_location="cpu", weights_only=False)
                raw = json.loads(f.with_name(f"seed{s}.json").read_text()); cfg = cfg or raw["cfg"]; assert raw["cfg"] == cfg
                assert np.array_equal(P, sd["pi.P"].numpy()), f"expansion differs for seed {s}"
                body = np.concatenate([sd[x].float().numpy().ravel() for x in ("body.0.weight", "body.0.bias", "body.2.weight", "body.2.bias", "pi.base.weight", "pi.base.bias", "v.base.weight", "v.base.bias")]).astype("<f4")
                mf = site / "models" / f"{p}_w10_{s}.bin"
                if arm == "ours": mf.write_bytes(body.tobytes())
                else: assert np.array_equal(np.fromfile(mf, "<f4"), body), f"backbone differs between arms ({p}, {s})"
                if arm == "ours": mem = BS.goal_map(raw)
                else:
                    z = np.load(S / "page" / f"none_rep_{p}_{s}.npz"); assert json.loads(str(z["cfg"])) == dict(CMM, rep=1, mu=0.)
                    mem = np.concatenate([z["C"].ravel(), z["s"]])
                dev = json.loads((S / "dev/c010" / f"none_{'ours' if arm == 'ours' else 'rep'}" / p / f"seed{s}.json").read_text())
                (site / "learned" / f"mem_{arm}_{p}_{s}.bin").write_bytes(np.concatenate([sd["pi.R.weight"].float().numpy().ravel(), mem]).astype("<f4").tobytes())
                units.append(dict(arm=arm, prior=p, seed=s, pair=raw["pair"], **{k: dev[k] for k in KEYS}))
    FR, M, _ = BS.imports(); man = json.loads(FR.EXPOSED.read_text()); gm = M.goal_map(FR.EXPOSED)   # the development rooms these units learned in
    rooms = [dict(configuration=r["configuration"], pair=r["pair"], stage=r["stage"], walkable=r["walkable"], familiar_goal=list(FR.GOAL),
                  moved_goal=list(map(int, gm[r["configuration"]]))) for r in man["rows"]]
    (site / "memory.json").write_text(json.dumps(dict(penalty=.1, rooms=rooms, config=dict(cfg, spike=1), cmm=CMM, units=units, table=table(S / "dev/c010"),
        source="scripts/v4n_biocmm_claude_20261125.py (development rooms, 10 seeds x 3 priors, 30 runs per arm; not a registered test)"), indent=1) + "\n")
    print(len(units), "units ->", site)


if __name__ == "__main__":
    main()
