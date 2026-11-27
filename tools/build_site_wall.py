"""Add the wall-contact-penalty agents (supplement Sec. 25, penalty 0.02) to the project page, next to the paper's
agents. Nothing here is a new result: weights and numbers are read from the two registered studies.
  python tools/build_site_wall.py --stage1 DIR --stage2 DIR --spike DIR
DIR = data/audit/v4n_wall_penalty_20261117, v4n_wall_penalty_stage2_20261118 and v4n_wall_goalmap_spike_20261123 holding the checkpoints.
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
    ap = argparse.ArgumentParser(); ap.add_argument("--stage1", required=True); ap.add_argument("--stage2", required=True); ap.add_argument("--spike", required=True); q = ap.parse_args()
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
    # The latest circuit: stage-8 goal map with single-spike Kenyon cells under the same penalty (registered spiking study).
    sp = Path(q.spike); cfg = None
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp); (t / "models").mkdir()
        for s in seeds:
            for p_ in LEARN: shutil.copy(site / "models" / f"{p_}_wall_{s}.bin", t / "models" / f"{p_}_{s}.bin")   # exporter asserts the body equals this prior
        BS.OUT, BS.LEARNED = t, {"bl8": DOSE + "/raw/bl8_none/{p}/seed{s}.final.pt"}
        spiking = BS.learned(sp, seeds); BS.OUT = site
        for L in spiking:
            shutil.copy(t / "learned" / f"bl8_{L['prior']}_{L['seed']}.bin", site / "learned" / f"bl8s_{L['prior']}_wall_{L['seed']}.bin")
            cfg = cfg or json.loads((sp / L["source"]).with_suffix("").with_suffix(".json").read_text())["cfg"]
            L["kind"] = "bl8s"; L["prior"] += "_wall"
    assert len(spiking) == len(LEARN) * len(seeds), len(spiking); learned += spiking
    for p_ in LEARN:
        R = [json.loads(f.read_text()) for f in sorted((sp / DOSE / "bl8_none" / p_).glob("seed*.json"))]; assert len(R) == 30
        for key, rk in KPI: kpi[f"bl8s/{p_}/{key}"] = BS.ci([r[rk] * 100 / 30 for r in R])
    for l in ("ppo", "bl3"):
        for p in LEARN:
            R = [json.loads(f.read_text()) for f in sorted((s2 / DOSE / l / p).glob("seed*.json"))]; assert len(R) == 30
            for key, rk in KPI: kpi[f"{l}/{p}/{key}"] = BS.ci([r[rk] * 100 / 30 for r in R])
    (site / "wall.json").write_text(json.dumps(dict(penalty=a1["penalty"], spiking_config=dict(cfg, spike=1), frozen_priors=FROZEN, learn_priors=LEARN, learned=learned,
        frozen_familiar={p: round(a1["means"]["success"][p], 1) for p in FROZEN}, kpi=kpi), indent=1) + "\n")
    print("wall agents for seeds", seeds, "->", site)


if __name__ == "__main__":
    main()
