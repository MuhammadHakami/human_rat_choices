"""Mushroom-body circuit with a separate punishment pathway under the wall penalty: one fresh-room test (Claude, GPU 1;
author 2026-11-20: "investigate why the circuit is now lower and fix the issues for it").
Diagnosis (development rooms, seeds 1000-1009, v4n_wall_circuit_diag_20261120): the drop comes from the punishment
entering the circuit's reward-prediction error (penalised learning signal -7.6 pp alone, -17 pp with the penalised
source; the penalised source alone +2.2 pp; ignoring the punishment restores learning but not wall avoidance).
Fix = one mechanism, as in the insect mushroom body where punishment and reward are carried by different dopamine
neurons onto different compartments: the punishment never enters the reward-prediction error; a blocked move instead
depresses the active cells' synapses onto the action just taken, immediately (no trace, no bootstrapping):
    Wa[a] -= eta_p * C * z   (mean over the parallel animals).   Everything else is stage 3, unchanged.
Selected on development rooms by the stage-3 rule (largest new + old in the trained room, per gate): ungated eta_p = 10
(88.6 + 14.7), latent-cause gated eta_p = 30 (77.2 + 39.7; the largest of all). eta_p was searched at C = 0.10 only and
is applied unchanged at C = 0.02. Tested once: 30 seeds x 3 priors x 2 configs x 2 penalties, fresh rooms, four probes.
  python scripts/v4n_wall_circuit_fix_claude_20261120.py dry | prereg | queue W N | analyse
"""
import json, sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4n_wall_penalty_stage2_claude_20261118 as W2
from prior_seed_power_claude import contrast

B3, B, M, STATE, KEYS, DOSES, PRIORS, SEEDS, sha = W2.B3, W2.B, W2.M, W2.STATE, W2.KEYS, W2.DOSES, W2.PRIORS, W2.SEEDS, W2.sha
OUT = M.ROOT / "data/audit/v4n_wall_circuit_fix_20261120"; PROTO = OUT / "PROTOCOL.json"; DIAG = M.ROOT / "data/audit/v4n_wall_circuit_diag_20261120"
BEST = json.loads((B3.OUT / "BEST.json").read_text())["configs"]
CONFIGS = {"fix_gated": dict(BEST["inferred"], pun="split", eta_p=30.), "fix_none": dict(BEST["none"], pun="split", eta_p=10.)}   # primary first
Base = B3.Circuit3


class Circuit3P(Base):
    """Stage 3 with the punishment routed to its own pathway (see the module docstring)."""
    @torch.no_grad()
    def step(self, z, p, v, a, r, done, v_next):
        c = self.c; r = np.asarray(r, np.float32); hit = r < -1e-6
        if STATE["C"] and hit.any():
            oh = torch.nn.functional.one_hot(a.to(self.dev), 4).float() * torch.as_tensor(hit, device=self.dev)[:, None]
            self.Wa -= c["eta_p"] * STATE["C"] * (oh[:, :, None] * z[:, None, :]).mean(0)
        return super().step(z, p, v, a, r + STATE["C"] * hit, done, v_next)          # reward channel: success only


def unit(dose, name, prior, seed, manifest=None, root=OUT):
    out = root / dose / name / prior / f"seed{seed}.json"
    if out.exists(): return json.loads(out.read_text())
    STATE.update(dose=dose, C=DOSES[dose], bumps=0, steps=0); B3.Circuit3 = Circuit3P; contact = []; real = M.probe_now
    def watched(*a, **k):                                           # the registered probe, its blocked-move rate kept
        r = real(*a, **k); contact.append(float(np.mean([e["contact_rate"] for e in r["episodes"]]))); return r
    M.probe_now = watched
    try: raw = B3.run_cfg((CONFIGS[name], prior, seed, str(manifest or M.FR.MAN), str(root / dose / "raw" / name / prior / f"seed{seed}.json")))
    finally: M.probe_now = real; B3.Circuit3 = Base
    bump = STATE["bumps"] / STATE["steps"]; STATE["C"] = 0.; assert len(contact) == 4 or raw["diverged"] is not None
    rec = dict(dose=dose, penalty=DOSES[dose], learner=name, prior=prior, seed=seed, **{k: raw[k] for k in KEYS},
               **{k + "_contact": c for k, c in zip(KEYS, contact)}, train_bump_rate=bump, diverged=raw["diverged"], switches=raw["switches"],
               protocol_sha256=sha(PROTO) if PROTO.exists() else None, gpu_name=torch.cuda.get_device_name(0))
    out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(rec) + "\n"); return rec


def queue(w, n):
    W2.gpu1(); assert PROTO.exists() and json.loads(PROTO.read_text())["script_sha256"] == sha(__file__)
    for d, c, p, s in [(d, c, p, s) for d in DOSES for s in SEEDS for p in PRIORS for c in CONFIGS][w::n]:
        try: unit(d, c, p, s)
        except Exception as e:
            f = OUT / "failed" / f"{d}_{c}_{p}_{s}.txt"; f.parent.mkdir(parents=True, exist_ok=True); f.write_text(repr(e) + "\n"); print("FAILED", d, c, p, s, repr(e), flush=True)
    print(json.dumps(dict(worker=w, done=True)), flush=True)


def prereg():
    assert not PROTO.exists(), "never overwrite the pre-registration"; OUT.mkdir(parents=True, exist_ok=True)
    dev = {d.name: len(list(d.glob("*/seed*.diag.json"))) for d in sorted(DIAG.iterdir())}
    PROTO.write_text(json.dumps(dict(
        written_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), script_sha256=sha(__file__), design=__doc__, configs=CONFIGS,
        stage2_protocol_sha256=sha(W2.PROTO), stage2_script_sha256=sha(W2.__file__), development_variants_run=dev,
        status="post hoc. The mechanism was designed and its strength selected AFTER the fresh-room penalty outcomes of the unmodified "
               "circuit and PPO were seen (stage 2). 25 development variants were run (listed); development seeds 1000-1009 are also "
               "test seeds, in different rooms, as in the circuit's registered search. PPO was NOT re-tuned for the penalty: the "
               "comparison favours the circuit in tuning effort and is reported as such. No fresh-room outcome of the modified circuit "
               "has been seen.",
        primary=dict(dose="c010", config="fix_gated", comparator="PPO with the same penalty (stage 2 records), paired over 90 (prior, seed)",
                     P1="moved goal, trained room", P2="old goal, trained room", multiplicity="Holm over P1, P2",
                     reading="each holds if mean>0 and the Holm-adjusted p<0.05; otherwise not shown"),
        secondary=["moved and old goal in the never-seen room vs PPO", "blocked-move rate vs PPO and vs the unmodified circuit, per condition",
                   "fix - unmodified circuit (stage 2), all conditions", "fix_none", "all of the above at c002", "training-time bump rate", "diverged runs (0 goals)"],
        exclusions="none; failed units listed and dropped from paired contrasts", device="GPU 1"), indent=1) + "\n"); print("registered", sha(PROTO))


def analyse():
    R = {}
    for root in (OUT, W2.OUT):
        for f in root.glob("c0*/*/*/seed*.json"):
            if "/raw/" in str(f): continue
            r = json.loads(f.read_text()); R[(r["dose"], r["learner"], r["prior"], r["seed"])] = r
    val = lambda d, l, q: {(p, s): (r[q] * 100 / 30 if not q.endswith("_contact") else r[q] * 100) for (dd, ll, p, s), r in R.items() if dd == d and ll == l}
    def con(a, b):
        ks = sorted(set(a) & set(b)); return contrast({"a": {k: a[k] for k in ks}, "b": {k: b[k] for k in ks}}, "a", "b", 5.) if len(ks) > 1 else None
    Q = [q for k in KEYS for q in (k, k + "_contact")]; L = (*CONFIGS, "bl3", "ppo")
    res = dict(units="percent / percentage points", protocol_sha256=sha(PROTO), failed=sorted(f.name for f in (OUT / "failed").glob("*.txt")) if (OUT / "failed").exists() else [])
    for d in DOSES:
        D = dict(n={l: len(val(d, l, KEYS[0])) for l in L}, means={l: {q: float(np.mean(list(val(d, l, q).values()))) for q in Q} for l in L},
                 diverged={c: sum(r["diverged"] is not None for (dd, ll, _, _), r in R.items() if dd == d and ll == c) for c in CONFIGS},
                 train_bump_rate={l: float(np.mean([r["train_bump_rate"] for (dd, ll, _, _), r in R.items() if dd == d and ll == l])) for l in L})
        for c in CONFIGS:
            for o in ("ppo", "bl3"): D[f"{c}_minus_{o}"] = {q: con(val(d, c, q), val(d, o, q)) for q in Q}
        res[d] = D
    P = [res["c010"]["fix_gated_minus_ppo"][q] for q in KEYS[:2]]; ps = sorted(range(2), key=lambda i: P[i]["t_p"])
    P[ps[0]]["holm_t_p"] = min(1., 2 * P[ps[0]]["t_p"]); P[ps[1]]["holm_t_p"] = max(P[ps[0]]["holm_t_p"], P[ps[1]]["t_p"])
    (OUT / "analysis.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    f = lambda t: "n/a" if not t else "%+.1f [%+.1f,%+.1f] p=%.2g" % (t["mean"], *t["ci95"], t["t_p"]) + (" holm=%.2g" % t["holm_t_p"] if "holm_t_p" in t else "")
    print("failed", res["failed"])
    for d in DOSES:
        D = res[d]; print(d, "n", D["n"], "diverged", D["diverged"], "bump", {k: round(v, 3) for k, v in D["train_bump_rate"].items()})
        for l in L: print("  mean", f"{l:9s}", {q.replace("_room", "").replace("familiar", "old"): round(v, 1) for q, v in D["means"][l].items()})
        for c in CONFIGS:
            for o in ("ppo", "bl3"):
                for q in Q: print(f"  {c}-{o}", q, f(D[f"{c}_minus_{o}"][q]))


def dry():
    """Development rooms only: the registered class reproduces the development records it was selected on."""
    W2.gpu1(); import os; scratch = Path(os.environ["DRY_DIR"]); ok = True
    for name, dv in (("fix_gated", "c010_gate_split30"), ("fix_none", "c010_split10")):
        want = json.loads((DIAG / dv / "human_bc/seed1000.diag.json").read_text()); got = unit("c010", name, "human_bc", 1000, M.FR.EXPOSED, scratch)
        print(name, {k: (got[k], want[k]) for k in KEYS}, "contact", [round(got[k + "_contact"], 3) for k in KEYS], "bump", round(got["train_bump_rate"], 3), round(want["bump_rate"], 3))
        ok &= all(got[k] == want[k] for k in KEYS)
    assert ok; print("dry ok")


if __name__ == "__main__":
    {"dry": dry, "prereg": prereg, "analyse": analyse, "queue": lambda: queue(int(sys.argv[2]), int(sys.argv[3]))}[sys.argv[1]]()
