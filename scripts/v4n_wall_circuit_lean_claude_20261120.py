"""Mushroom-body circuit with an error-corrected punishment pathway (Lean-verified rule) under the wall penalty
(Claude, GPU 1; author 2026-11-20: "fix the circuit over LEAN").
The first fix (v4n_wall_circuit_fix_20261120: fixed depression step eta_p * C per blocked move) bumped more than the
unmodified circuit and gave no gain at C = 0.02. proofs/Proofs/Punish.lean shows why (unbounded, never given back, five
times weaker at C = 0.02) and verifies the replacement: an aversive compartment that predicts blocking,
    delta = blocked - Wp[a].z ;  Wp[a] += eta_w * delta * z ;  policy weight = reward part - margin * Wp
(mean over the parallel animals; eta_w = 1, the largest rate the proofs allow). Bounded by the margin, undone on free
moves, independent of the penalty size, reward part untouched. The reward channel sees success only, as in the first fix.
Development then showed a leak onto free moves at the margin needed to avoid walls, so the selected form thresholds the
aversive output and keeps it out of the reward weights: logit[a] -= margin * relu(Wp[a].z - theta) (theorems thr_* in Punish.lean).
A variant reading the dense hidden layer instead of the sparse code was also tried and not selected.
  dev VARIANT ...  development rooms, seeds 1000-1009, both penalties   |  show
  select           writes SELECTED.json by the stage-3 rule (largest new + old in the trained room, mean of both
                   penalties, per gate)                                  |  prereg | queue W N | analyse   (fresh rooms, once)
"""
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4n_wall_circuit_fix_claude_20261120 as F
from prior_seed_power_claude import contrast

W2, M, STATE, KEYS, DOSES, PRIORS, SEEDS, sha = F.W2, F.M, F.STATE, F.KEYS, F.DOSES, F.PRIORS, F.SEEDS, F.sha
FIX_PROTO = F.PROTO; OUT = M.ROOT / "data/audit/v4n_wall_circuit_lean_20261120"; DEV = OUT / "dev"; PROTO = OUT / "PROTOCOL.json"; SEL = OUT / "SELECTED.json"
LEAN = M.ROOT / "proofs/Proofs/Punish.lean"; MARGINS = (3., 10., 30.); DEV_SEEDS = tuple(range(1000, 1010))
VARIANTS = {f"{g}_m{int(m)}": dict(F.BEST[b], margin=m, eta_w=1.) for g, b in (("gated", "inferred"), ("none", "none")) for m in MARGINS}
THETAS = (.15, .3)                                   # aversive output cell fires only above this predicted blocking
VARIANTS.update({f"{g}_m30_t{int(th * 100)}": dict(F.BEST[b], margin=30., eta_w=1., theta=th) for g, b in (("gated", "inferred"), ("none", "none")) for th in THETAS})
VARIANTS.update({f"{g}_m30_t30_dense": dict(F.BEST[b], margin=30., eta_w=1., theta=.3, src="dense") for g, b in (("gated", "inferred"), ("none", "none"))})


class Circuit3L(F.Base):
    """Stage 3 with the aversive compartment of proofs/Proofs/Punish.lean."""
    def __init__(self, net, cfg):
        super().__init__(net, cfg); self.Wp = torch.zeros_like(self.Wa); assert not cfg.get("O") or "theta" not in cfg
        self.dense = cfg.get("src") == "dense"; self.x = self.x_prev = None
        if self.dense: self.Wp = torch.zeros(4, net.pi.P.shape[0], device=self.dev)   # innate-like pathway: reads the dense layer, not the sparse code
        def out_hook(mod, inp, out):                 # thresholded aversive output: acts on the choice, never written into Wa
            self.x_prev, self.x = self.x, torch.nn.functional.normalize(inp[0].detach(), dim=-1)
            return out - cfg["margin"] * torch.relu((self.x if self.dense else mod.code(inp[0])) @ self.Wp.T - cfg["theta"])
        if "theta" in cfg: net.pi.register_forward_hook(out_hook)

    @torch.no_grad()
    def step(self, z, p, v, a, r, done, v_next):
        c = self.c; r = np.asarray(r, np.float32); hit = r < -1e-6
        if STATE["C"]:
            oh = torch.nn.functional.one_hot(a.to(self.dev), 4).float()
            x = self.x_prev if self.dense else z                                                      # unit-norm either way
            err = torch.as_tensor(hit, device=self.dev).float() - (oh * (x @ self.Wp.T)).sum(-1)      # blocked - predicted
            d = c["eta_w"] * ((oh * err[:, None])[:, :, None] * x[:, None, :]).mean(0)
            self.Wp += d
            if "theta" not in c: self.Wa -= c["margin"] * d
        return super().step(z, p, v, a, r + STATE["C"] * hit, done, v_next)          # reward channel: success only


def unit(dose, name, prior, seed, manifest=None, root=None):
    F.Circuit3P, F.CONFIGS, F.PROTO = Circuit3L, CONFIGS, PROTO; return F.unit(dose, name, prior, seed, manifest, root or OUT)


def _dev(job): unit(*job, M.FR.EXPOSED, DEV)


def dev(names):
    W2.gpu1(); assert not PROTO.exists(), "development ends at the pre-registration"
    with ProcessPoolExecutor(4) as ex: list(ex.map(_dev, [(d, v, p, s) for v in names for d in DOSES for s in DEV_SEEDS for p in PRIORS]))
    show()


def table(root, names):
    T = {}
    for v in names:
        for d in DOSES:
            R = [json.loads(f.read_text()) for f in (root / d / v).glob("*/seed*.json")]
            if R: T[(v, d)] = dict(n=len(R), **{k: float(np.mean([r[k] for r in R])) * 100 / 30 for k in KEYS},
                                   **{k + "_contact": float(np.mean([r[k + "_contact"] for r in R])) * 100 for k in KEYS})
    return T


def show():
    for (v, d), t in table(DEV, VARIANTS).items():
        print(f"{v:10s} {d} n={t['n']:2d} " + " ".join(f"{k.replace('_room', '').replace('familiar', 'old')}={t[k]:5.1f}/{t[k + '_contact']:4.1f}" for k in KEYS))


def select():
    assert not SEL.exists() and not PROTO.exists(); T = table(DEV, VARIANTS); assert len(T) == 2 * len(VARIANTS) and all(t["n"] == 30 for t in T.values())
    score = {v: float(np.mean([T[(v, d)][KEYS[0]] + T[(v, d)][KEYS[1]] for d in DOSES])) for v in VARIANTS}
    pick = {g: max((v for v in VARIANTS if v.startswith(g)), key=score.get) for g in ("gated", "none")}
    SEL.write_text(json.dumps(dict(rule="largest moved + old goal in the trained room, mean of both penalties, per gate", score=score,
                                   configs={f"lean_{g}": VARIANTS[v] for g, v in pick.items()}, picked=pick, development=({f"{v}/{d}": t for (v, d), t in T.items()})), indent=1) + "\n")
    print(json.dumps(dict(score=score, picked=pick), indent=1))


CONFIGS = json.loads(SEL.read_text())["configs"] if SEL.exists() else VARIANTS               # primary first: lean_gated


def queue(w, n):
    W2.gpu1(); P = json.loads(PROTO.read_text()); assert P["script_sha256"] == sha(__file__) and P["selected_sha256"] == sha(SEL) and P["lean_sha256"] == sha(LEAN)
    for d, c, p, s in [(d, c, p, s) for d in DOSES for s in SEEDS for p in PRIORS for c in CONFIGS][w::n]:
        try: unit(d, c, p, s)
        except Exception as e:
            f = OUT / "failed" / f"{d}_{c}_{p}_{s}.txt"; f.parent.mkdir(parents=True, exist_ok=True); f.write_text(repr(e) + "\n"); print("FAILED", d, c, p, s, repr(e), flush=True)
    print(json.dumps(dict(worker=w, done=True)), flush=True)


def prereg():
    assert not PROTO.exists() and SEL.exists(), "select first; never overwrite the pre-registration"
    PROTO.write_text(json.dumps(dict(
        written_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), script_sha256=sha(__file__), selected_sha256=sha(SEL), lean_sha256=sha(LEAN),
        first_fix_protocol_sha256=sha(FIX_PROTO), design=__doc__, configs=CONFIGS,
        status="post hoc, second attempt. The rule was designed AFTER the fresh-room outcomes of the unmodified circuit, PPO and the first fix "
               "were seen. Development: 12 variants x 2 penalties (SELECTED.json), designed in three rounds each after seeing the previous one, on top of the 25 of the first fix; development seeds 1000-1009 are "
               "also test seeds, in different rooms. PPO was NOT re-tuned for the penalty. No fresh-room outcome of this rule has been seen.",
        primary=dict(config="lean_gated", comparator="PPO with the same penalty (stage 2 records), paired over 90 (prior, seed), at c010 and at c002",
                     tests="moved goal and old goal, trained room, at each penalty (4 tests)", multiplicity="Holm over the 4",
                     reading="each holds if mean>0 and the Holm-adjusted p<0.05; otherwise not shown"),
        secondary=["blocked-move rate vs PPO, the unmodified circuit and the first fix, per condition", "never-seen room, both goals",
                   "lean - first fix and lean - unmodified circuit, all conditions", "lean_none", "training-time bump rate", "diverged runs"],
        exclusions="none; failed units listed and dropped from paired contrasts", device="GPU 1"), indent=1) + "\n"); print("registered", sha(PROTO))


def analyse():
    R = {}
    for root in (OUT, F.OUT, W2.OUT):
        for f in root.glob("c0*/*/*/seed*.json"):
            if "/raw/" not in str(f): r = json.loads(f.read_text()); R[(r["dose"], r["learner"], r["prior"], r["seed"])] = r
    val = lambda d, l, q: {(p, s): (r[q] * 100 if q.endswith("_contact") else r[q] * 100 / 30) for (dd, ll, p, s), r in R.items() if dd == d and ll == l}
    def con(a, b):
        ks = sorted(set(a) & set(b)); return contrast({"a": {k: a[k] for k in ks}, "b": {k: b[k] for k in ks}}, "a", "b", 5.)
    Q = [q for k in KEYS for q in (k, k + "_contact")]; OTHERS = ("ppo", "bl3", "fix_gated", "fix_none"); L = (*CONFIGS, *OTHERS)
    res = dict(units="percent / percentage points", protocol_sha256=sha(PROTO), failed=sorted(f.name for f in (OUT / "failed").glob("*.txt")))
    for d in DOSES:
        res[d] = dict(n={l: len(val(d, l, KEYS[0])) for l in L}, means={l: {q: float(np.mean(list(val(d, l, q).values()))) for q in Q} for l in L},
                      diverged={c: sum(r["diverged"] is not None for (dd, ll, _, _), r in R.items() if dd == d and ll == c) for c in CONFIGS},
                      train_bump_rate={l: float(np.mean([r["train_bump_rate"] for (dd, ll, _, _), r in R.items() if dd == d and ll == l])) for l in L},
                      **{f"{c}_minus_{o}": {q: con(val(d, c, q), val(d, o, q)) for q in Q} for c in CONFIGS for o in OTHERS})
    P = sorted((res[d]["lean_gated_minus_ppo"][q] for d in DOSES for q in KEYS[:2]), key=lambda t: t["t_p"]); run = 0.
    for i, t in enumerate(P): run = max(run, min(1., (len(P) - i) * t["t_p"])); t["holm_t_p"] = run
    (OUT / "analysis.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    f = lambda t: "%+.1f [%+.1f,%+.1f] p=%.2g" % (t["mean"], *t["ci95"], t["t_p"]) + (" holm=%.2g" % t["holm_t_p"] if "holm_t_p" in t else "")
    print("failed", res["failed"])
    for d in DOSES:
        D = res[d]; print(d, "n", D["n"], "diverged", D["diverged"], "bump", {k: round(v, 3) for k, v in D["train_bump_rate"].items()})
        for l in L: print("  mean", f"{l:10s}", {q.replace("_room", "").replace("familiar", "old"): round(v, 1) for q, v in D["means"][l].items()})
        for c in CONFIGS:
            for o in OTHERS:
                for q in Q: print(f"  {c}-{o}", q, f(D[f"{c}_minus_{o}"][q]))


if __name__ == "__main__":
    {"dev": lambda: dev(sys.argv[2:] or list(VARIANTS)), "show": show, "select": select, "prereg": prereg, "analyse": analyse,
     "queue": lambda: queue(int(sys.argv[2]), int(sys.argv[3]))}[sys.argv[1]]()
