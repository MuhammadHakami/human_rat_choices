"""Add the wall-contact-penalty agents (supplement Sec. 25, penalty 0.02) to the project page, next to the paper's
agents. Nothing here is a new result: weights and numbers are read from the two registered studies.
  python tools/build_site_wall.py --stage1 DIR --stage2 DIR
DIR = data/audit/v4n_wall_penalty_20261117 and data/audit/v4n_wall_penalty_stage2_20261118 holding the checkpoints.
Writes site/data/models/<prior>_wall_<seed>.bin, site/data/learned/{ppo,bl3}_<prior>_wall_<seed>.bin and
site/data/wall.json (which agents exist and the 30-seed reference values). Checked by: node site/test/learned.mjs wall
"""
import argparse, json, shutil, sys, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_site_data as BS

DOSE = "c002"
FROZEN = ("human_bc", "human_legal_uniform", "rat_bc", "rat_legal_uniform", "cold_ppo")
LEARN = ("human_bc", "human_legal_uniform", "cold_ppo")
KPI = (("new", "moved_trained_room"), ("familiar_trained_room",) * 2, ("moved_heldout_room",) * 2, ("familiar_heldout_room",) * 2)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--stage1", required=True); ap.add_argument("--stage2", required=True); q = ap.parse_args()
    s1, s2, site = Path(q.stage1), Path(q.stage2), BS.OUT; seeds = json.loads((site / "circuits.json").read_text())["seeds"]
    FR, M, CR = BS.imports()
    for s in seeds:
        for p in FROZEN: (site / "models" / f"{p}_wall_{s}.bin").write_bytes(BS.weights(BS.build(M, p, s, s1 / DOSE / "cohort").net).tobytes())
    with tempfile.TemporaryDirectory() as tmp:                     # the registered exporter (expansion check included), then renamed
        BS.OUT, BS.LEARNED = Path(tmp), {k: DOSE + "/raw/" + k + "/{p}/seed{s}.final.pt" for k in ("ppo", "bl3")}
        learned = BS.learned(s2, seeds); BS.OUT = site
        for L in learned:
            shutil.copy(Path(tmp) / "learned" / f"{L['kind']}_{L['prior']}_{L['seed']}.bin", site / "learned" / f"{L['kind']}_{L['prior']}_wall_{L['seed']}.bin")
            L["prior"] += "_wall"
    assert len(learned) == 2 * len(LEARN) * len(seeds), len(learned)
    a1 = json.loads((s1 / "analysis.json").read_text())[DOSE]; kpi = {}
    for l in ("ppo", "bl3"):
        for p in LEARN:
            R = [json.loads(f.read_text()) for f in sorted((s2 / DOSE / l / p).glob("seed*.json"))]; assert len(R) == 30
            for key, rk in KPI: kpi[f"{l}/{p}/{key}"] = BS.ci([r[rk] * 100 / 30 for r in R])
    (site / "wall.json").write_text(json.dumps(dict(penalty=a1["penalty"], frozen_priors=FROZEN, learn_priors=LEARN, learned=learned,
        frozen_familiar={p: round(a1["means"]["success"][p], 1) for p in FROZEN}, kpi=kpi), indent=1) + "\n")
    print("wall agents for seeds", seeds, "->", site)


if __name__ == "__main__":
    main()
