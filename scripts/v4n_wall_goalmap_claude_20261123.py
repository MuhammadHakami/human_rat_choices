"""The paper's goal-map circuit (stage 8) under the wall-bump penalty: one fresh-room test (Claude, GPU 1; author 2026-11-23:
"investigate where the bio plausible method fails on those aspect and fix it to have more OOD generalization, resistance to
catastrophic forgetting, continue learning").
Finding of the investigation: the penalty study (v4n_wall_penalty_stage2_20261118) and both punishment fixes tested the STAGE-3
mushroom-body circuit only. That circuit stores goals as view -> action habits; its never-seen-room failure (about half of all
moves blocked) is the failure stages 7 and 8 diagnosed and removed without the penalty (hippocampal goal map on the agent's own
place belief, bump short-term depression, inhibition of return at every visited place; proofs_ml/ProofsML/Wavefront.lean).
The stage-8 circuit was never run with the penalty. This script does that, with NOTHING tuned:
  learner   stage 8 exactly (v4n_brainlike8_claude_20261108.cfgs(): bl8_none, bl8_inferred), imported read-only
  penalty   as in stage 2: wall-penalty source checkpoint of the same dose, and during learning the returned reward is
            success - C * [the move was blocked]; the penalised reward reaches the mushroom-body habit unchanged (no separate
            punishment pathway); the goal memory writes at success only (r > .5), as registered in stage 7
  probes    the unchanged 30-trial probe, four conditions, never penalised; blocked-move rate recorded
  python scripts/v4n_wall_goalmap_claude_20261123.py dry | prereg | queue W N | analyse
"""
import json, os, sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4n_wall_penalty_stage2_claude_20261118 as W2          # patches the rooms (penalty) and the source cohort
import v4n_brainlike8_claude_20261108 as B8
from prior_seed_power_claude import contrast

B7, M, STATE, KEYS, DOSES, PRIORS, SEEDS, sha = B8.B7, W2.M, W2.STATE, W2.KEYS, W2.DOSES, W2.PRIORS, W2.SEEDS, W2.sha
assert B7.M is M and B7.G is W2.G, "one learner module chain"
OUT = M.ROOT / "data/audit/v4n_wall_goalmap_20261123"; PROTO = OUT / "PROTOCOL.json"
ARMS = ("bl8_none", "bl8_inferred")                            # primary first
OTHERS = {"ppo": W2.OUT, "bl3": W2.OUT, "fix_gated": M.ROOT / "data/audit/v4n_wall_circuit_fix_20261120",
          "lean_gated": M.ROOT / "data/audit/v4n_wall_circuit_lean_20261120"}


def unit(dose, arm, prior, seed, manifest=None, root=OUT):
    out = root / dose / arm / prior / f"seed{seed}.json"
    if out.exists(): return json.loads(out.read_text())
    STATE.update(dose=dose, C=DOSES[dose], bumps=0, steps=0); contact = []; real = M.probe_now; proto0 = B7.PROTOCOL
    def watched(*a, **k):
        r = real(*a, **k); contact.append(float(np.mean([e["contact_rate"] for e in r["episodes"]]))); return r
    M.probe_now = watched; B7.PROTOCOL = PROTO if PROTO.exists() else proto0
    try: raw = B7.run7((B8.cfgs()[arm[4:]], prior, seed, str(manifest or M.FR.MAN), str(root / dose / "raw" / arm / prior / f"seed{seed}.json")))
    finally: M.probe_now = real; B7.PROTOCOL = proto0
    bump = STATE["bumps"] / STATE["steps"]; STATE["C"] = 0.; assert len(contact) == 4 or raw["diverged"] is not None
    assert str(W2.F.SEEDS30) == str(W2.COHORT[dose]), "penalised source cohort not used"
    rec = dict(dose=dose, penalty=DOSES[dose], learner=arm, prior=prior, seed=seed, **{k: raw[k] for k in KEYS},
               **{k + "_contact": c for k, c in zip(KEYS, contact)}, train_bump_rate=bump, diverged=raw["diverged"], goal_writes=raw["goal_writes"],
               protocol_sha256=sha(PROTO) if PROTO.exists() else None, gpu_name=torch.cuda.get_device_name(0))
    out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(rec) + "\n"); return rec


def queue(w, n):
    W2.gpu1(); assert json.loads(PROTO.read_text())["script_sha256"] == sha(__file__)
    for d, a, p, s in [(d, a, p, s) for d in DOSES for s in SEEDS for p in PRIORS for a in ARMS][w::n]:
        try: unit(d, a, p, s)
        except Exception as e:
            f = OUT / "failed" / f"{d}_{a}_{p}_{s}.txt"; f.parent.mkdir(parents=True, exist_ok=True); f.write_text(repr(e) + "\n"); print("FAILED", d, a, p, s, repr(e), flush=True)
    print(json.dumps(dict(worker=w, done=True)), flush=True)


def prereg():
    assert not PROTO.exists(), "never overwrite the pre-registration"; OUT.mkdir(parents=True, exist_ok=True)
    PROTO.write_text(json.dumps(dict(
        written_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), script_sha256=sha(__file__), design=__doc__, configs=B8.cfgs(),
        scripts={x.__name__: sha(x.__file__) for x in (W2, B8, B7)}, stage2_protocol_sha256=sha(W2.PROTO), stage8_protocol_sha256=sha(B8.PROTOCOL),
        status="post hoc robustness test, nothing tuned. Seen before this registration: all no-penalty outcomes of stages 1-8; the penalised "
               "fresh-room outcomes of PPO, the stage-3 circuit and its first punishment fix; development outcomes of the second fix (its "
               "fresh-room test was running, unread); and the dry run of this script (development rooms, one prior, seed 1000, dose c010, "
               "written to DRY.json). No penalised fresh-room outcome of the stage-8 circuit has been seen. PPO was not re-tuned either.",
        primary=dict(arm="bl8_none", comparator="PPO with the same penalty (stage 2 records), paired over 90 (prior, seed)",
                     tests="the four probes (moved / old goal x trained / never-seen room) at c010 and at c002: 8 tests", multiplicity="Holm over the 8",
                     reading="each holds if mean>0 and the Holm-adjusted p<0.05; otherwise not shown"),
        secondary=["bl8_inferred", "blocked-move rate vs PPO per condition", "bl8 - stage-3 circuit, - first fix, - second fix",
                   "bl8 with penalty - bl8 without (stage 8 test records)", "training-time bump rate", "diverged runs"],
        exclusions="none; failed units listed and dropped from paired contrasts", device="GPU 1"), indent=1) + "\n"); print("registered", sha(PROTO))


def analyse():
    R = {}
    for root in (OUT, *set(OTHERS.values())):
        for f in root.glob("c0*/*/*/seed*.json"):
            if "/raw/" not in str(f): r = json.loads(f.read_text()); R[(r["dose"], r["learner"], r["prior"], r["seed"])] = r
    for arm in ARMS:                                              # the same circuit without the penalty (stage 8 test)
        for f in (B8.OUT / "test" / arm).glob("*/seed*.json"):
            r = json.loads(f.read_text())
            for d in DOSES: R[(d, arm + "_nopen", r["prior"], r["seed"])] = r
    Q = [q for k in KEYS for q in (k, k + "_contact")]; L = (*ARMS, *OTHERS)
    val = lambda d, l, q: {(p, s): (r[q] * 100 if q.endswith("_contact") else r[q] * 100 / 30) for (dd, ll, p, s), r in R.items() if dd == d and ll == l and q in r}
    def con(a, b):
        ks = sorted(set(a) & set(b)); return contrast({"a": {k: a[k] for k in ks}, "b": {k: b[k] for k in ks}}, "a", "b", 5.) if len(ks) > 1 else None
    res = dict(units="percent / percentage points", protocol_sha256=sha(PROTO), failed=sorted(f.name for f in (OUT / "failed").glob("*.txt")))
    for d in DOSES:
        D = dict(n={l: len(val(d, l, KEYS[0])) for l in L}, means={l: {q: float(np.mean(list(val(d, l, q).values()))) for q in Q} for l in L if val(d, l, KEYS[0])},
                 diverged={a: sum(r["diverged"] is not None for (dd, ll, _, _), r in R.items() if dd == d and ll == a) for a in ARMS},
                 train_bump_rate={l: float(np.mean([r["train_bump_rate"] for (dd, ll, _, _), r in R.items() if dd == d and ll == l])) for l in L if val(d, l, KEYS[0])})
        for a in ARMS:
            for o in (*OTHERS, a + "_nopen"): D[f"{a}_minus_{o}"] = {q: con(val(d, a, q), val(d, o, q)) for q in Q}
        res[d] = D
    P = [res[d]["bl8_none_minus_ppo"][q] for d in DOSES for q in KEYS]; order = sorted(range(len(P)), key=lambda i: P[i]["t_p"]); run = 0.
    for rank, i in enumerate(order): run = max(run, min(1., (len(P) - rank) * P[i]["t_p"])); P[i]["holm_t_p"] = run
    (OUT / "analysis.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    f = lambda t: "n/a" if not t else "%+.1f [%+.1f,%+.1f] p=%.2g" % (t["mean"], *t["ci95"], t["t_p"]) + (" holm=%.2g" % t["holm_t_p"] if "holm_t_p" in t else "")
    print("failed", res["failed"])
    for d in DOSES:
        D = res[d]; print(d, "n", D["n"], "diverged", D["diverged"], "bump", {k: round(v, 3) for k, v in D["train_bump_rate"].items()})
        for l, m in D["means"].items(): print("  mean", f"{l:12s}", {q.replace("_room", "").replace("familiar", "old"): round(v, 1) for q, v in m.items()})
        for a in ARMS:
            for o in ("ppo", a + "_nopen"):
                for q in Q: print(f"  {a}-{o}", q, f(D[f"{a}_minus_{o}"][q]))


def dry():
    """Development rooms only: the pipeline runs end to end with the penalty and records four blocked-move rates."""
    W2.gpu1(); assert not PROTO.exists(); scratch = Path(os.environ["DRY_DIR"])
    r = unit("c010", "bl8_none", "human_bc", 1000, M.FR.EXPOSED, scratch); assert r["train_bump_rate"] > 0 and r["goal_writes"] > 0
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "DRY.json").write_text(json.dumps(r) + "\n"); print("dry ok", r)


if __name__ == "__main__":
    {"dry": dry, "prereg": prereg, "analyse": analyse, "queue": lambda: queue(int(sys.argv[2]), int(sys.argv[3]))}[sys.argv[1]]()
