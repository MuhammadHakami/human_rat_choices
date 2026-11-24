"""Why does the mushroom-body circuit lose its moved-goal lead under the wall penalty? (Claude, GPU 1; author 2026-11-20:
"investigate why the circuit is now lower and fix the issues for it".) DEVELOPMENT ONLY: exposed (development) rooms,
seeds 1000-1009, as the circuit's own registered search used. No fresh-room outcome is produced here. Each variant is
(source checkpoint dose, penalty C during circuit learning, config overrides). Per run the registered runner is used
unchanged; a subclass only records plasticity statistics and, for "split", routes punishment to its own pathway.
  python scripts/v4n_wall_circuit_diag_claude_20261120.py run VARIANT [VARIANT ...] | show
"""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4n_wall_penalty_stage2_claude_20261118 as W2

B3, B, M, STATE, CFG = W2.B3, W2.B, W2.M, W2.STATE, W2.CFG
OUT = M.ROOT / "data/audit/v4n_wall_circuit_diag_20261120"; SEEDS = tuple(range(1000, 1010)); PRE = B.G.PRE // M.N_ENV
KEYS = W2.KEYS; STATS = {}
GATED = json.loads((B3.OUT / "BEST.json").read_text())["configs"]["inferred"]          # the registered latent-cause-gated circuit
VARIANTS = {                                   # name: (source dose, C while the circuit learns, config overrides)
    "none": ("none", 0., {}), "c010": ("c010", .10, {}), "c002": ("c002", .02, {}),
    "src_only": ("c010", 0., {}), "rew_only": ("none", .10, {}),                      # 2 x 2: which change hurts
    "c010_m0": ("c010", .10, dict(m=0.)), "c010_A0": ("c010", .10, dict(A=0)), "c010_E1": ("c010", .10, dict(E=1)),
    "c010_split": ("c010", .10, dict(pun="split", eta_p=1.)), "c010_split3": ("c010", .10, dict(pun="split", eta_p=3.)),
    "c010_split03": ("c010", .10, dict(pun="split", eta_p=.3)), "c010_drop": ("c010", .10, dict(pun="split", eta_p=0.)),
    "c002_split": ("c002", .02, dict(pun="split", eta_p=1.)),
    **{f"c010_split{e}": ("c010", .10, dict(pun="split", eta_p=float(e))) for e in (10, 30, 100)},
    **{f"c010_cons{e}": ("c010", .10, dict(pun="split", eta_p=float(e), cons=1)) for e in (10, 30, 100, 300)},
    "none_gate": ("none", 0., dict(GATED)), "c010_gate": ("c010", .10, dict(GATED)), **{f"c010_gate_split{e}": ("c010", .10, dict(GATED, pun="split", eta_p=float(e))) for e in (10, 30, 100, 300)},
    **{f"c002_split{e}": ("c002", .02, dict(pun="split", eta_p=float(e))) for e in (10, 30, 100)},
}


class Diag(B3.Circuit3):
    """Circuit3 plus (a) plasticity statistics, (b) cfg['pun'] == 'split': the punishment never enters the reward-prediction
    error; a blocked move instead depresses the active cells' synapses onto the action just taken (aversive compartment:
    immediate, no trace, no bootstrapping), with step eta_p * C."""
    @torch.no_grad()
    def step(self, z, p, v, a, r, done, v_next):
        c = self.c; r = np.asarray(r, np.float32); blocked = torch.as_tensor(r < -1e-6, device=self.dev)
        if c.get("pun") == "split" and STATE["C"]:
            r = r + STATE["C"] * (r < -1e-6)                                   # reward channel: success only
            if blocked.any() and c["eta_p"]:
                oh = torch.nn.functional.one_hot(a.to(self.dev), 4).float() * blocked[:, None]
                u = c["eta_p"] * STATE["C"] * (oh[:, :, None] * z[:, None, :]).mean(0)
                if c.get("cons"): u = u / (1 + c["m"] * self.Ma); self.Ma += u.abs()        # punishment respects (and adds to) synaptic consolidation
                self.Wa -= u
        d = super().step(z, p, v, a, r, done, v_next); S = STATS
        S["n"] = S.get("n", 0) + 1; S["abs_delta"] = S.get("abs_delta", 0.) + float(d.abs().mean()); S["blocked"] = S.get("blocked", 0.) + float(blocked.float().mean())
        if self.t > 1536: S["late_n"] = S.get("late_n", 0) + 1; S["late_blocked"] = S.get("late_blocked", 0.) + float(blocked.float().mean())   # last quarter of learning
        snap = dict(Ma=float(self.Ma.detach().mean()), Mv=float(self.Mv.detach().mean()), Wa=float(self.Wa.detach().abs().mean()), rms=None if self.rms is None else float(self.rms.mean()),
                    rate=float((c["eta"] / (1 + c["m"] * self.Ma.detach())).mean()))
        if self.t == PRE: S["after_familiar"] = snap
        if self.t in (PRE + 256, PRE + 1024): S[f"moved_{self.t - PRE}"] = snap
        S["end"] = snap; return d


def one(args):
    name, prior, seed = args; dose, C, over = VARIANTS[name]; out = OUT / name / prior / f"seed{seed}.json"
    if out.with_suffix(".diag.json").exists(): return
    STATS.clear(); STATE.update(dose=dose, C=C, bumps=0, steps=0); B3.Circuit3 = Diag; B.G.CTX.update(c=0, mode="G0")
    rec = B3.run_cfg(({**CFG, **over}, prior, seed, str(M.FR.EXPOSED), str(out))); STATE["C"] = 0.
    n = max(STATS.get("n", 1), 1)
    out.with_suffix(".diag.json").write_text(json.dumps(dict(variant=name, prior=prior, seed=seed, **{k: rec[k] for k in KEYS}, diverged=rec["diverged"],
        bump_rate=STATS.get("blocked", 0.) / n, late_bump_rate=STATS.get("late_blocked", 0.) / max(STATS.get("late_n", 1), 1), abs_delta=STATS.get("abs_delta", 0.) / n, **{k: v for k, v in STATS.items() if isinstance(v, dict)})) + "\n")


def run(names):
    W2.gpu1(); jobs = [(v, p, s) for v in names for s in SEEDS for p in W2.PRIORS]
    with ProcessPoolExecutor(4) as ex: list(ex.map(one, jobs))
    show()


def show():
    for d in sorted(OUT.iterdir()):
        R = [json.loads(f.read_text()) for f in d.glob("*/seed*.diag.json")]
        if not R: continue
        g = lambda k: float(np.mean([r[k] for r in R])); s = lambda a, k: float(np.mean([r[a][k] for r in R if a in r]))
        print(f"{d.name:13s} n={len(R):2d} " + " ".join(f"{k.replace('_room', '')[:14]}={g(k) * 100 / 30:5.1f}" for k in KEYS) +
              f" | bump={g('bump_rate') * 100:4.1f}% late={float(np.mean([r.get('late_bump_rate', np.nan) for r in R])) * 100:4.1f}% |d|={g('abs_delta'):.2f} rate fam/256/1024/end={s('after_familiar', 'rate'):.2f}/{s('moved_256', 'rate'):.2f}/{s('moved_1024', 'rate'):.2f}/{s('end', 'rate'):.2f}"
              f" Ma end={s('end', 'Ma'):.3f} Wa={s('end', 'Wa'):.4f} div={sum(r['diverged'] is not None for r in R)}")


if __name__ == "__main__":
    run(sys.argv[2:]) if sys.argv[1] == "run" else show()
