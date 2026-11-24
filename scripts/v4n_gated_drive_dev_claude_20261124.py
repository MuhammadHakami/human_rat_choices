"""DEVELOPMENT ONLY (Claude, one GPU): why is the gated goal-map arm weaker in never-seen rooms (60-77% vs 89-100% ungated)?
The two stage-8 configs differ in the map drive's weight (kappa 10 gated, 50 ungated; searched per base in stage 7). This runs the
gated spiking circuit on development rooms, penalty 0.10, seeds 1000-1009 x 3 priors, with kappa in {10, 20, 50, 100, 200}; nothing else changes.
  python scripts/v4n_gated_drive_dev_claude_20261124.py run | show
"""
import json, sys, multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4n_wsp_goalmap_claude_20261124 as W

OUT = W.OUT / "dev_gated_kappa"; KAPPAS = (10., 20., 50., 100., 200.); CFGS0 = W.GM.B8.cfgs


def one(a):
    k, p, s = a; W.GM.B8.cfgs = lambda: {g: dict(c, kappa=k) if g == "inferred" else c for g, c in CFGS0().items()}
    try: return W.unit("c010", "wave_spike_inferred", p, s, W.M.FR.EXPOSED, OUT / f"kappa{k:g}")
    finally: W.GM.B8.cfgs = CFGS0


def show():
    for k in KAPPAS:
        R = [json.loads(f.read_text()) for f in (OUT / f"kappa{k:g}/c010/wave_spike_inferred").glob("*/seed*.json")]
        if R: print(f"kappa {k:g} n={len(R)} " + " ".join(f"{q.replace('_room', '').replace('familiar', 'old')}={np.mean([r[q] for r in R]) * 100 / 30:5.1f}/{np.mean([r[q + '_contact'] for r in R]) * 100:4.1f}" for q in W.KEYS))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        with ProcessPoolExecutor(10, mp_context=mp.get_context("spawn")) as ex: list(ex.map(one, [(k, p, s) for k in KAPPAS for s in W.DEVSEEDS for p in W.PRIORS]))
    show()
