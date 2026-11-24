"""The goal-map circuit with the LoopedWSP maze transformer as its planner (Claude, GPU only; author 2026-11-24: "focus on our
biologically plausible system ... utilize LoopedWSP over the biologically plausible weights ... prove the biologically plausible
4 items given also our found strategies like the dendrite and others").
What changes versus the registered goal-map circuit (v4n_wall_goalmap_claude_20261123, stage 8, wall penalty):
  planner   the numpy wavefront sweep is replaced, IN THE PROBES (arms wsp_*; learning keeps the wavefront) or in learning and
            probes (development arms wspL_*), by the hand-written looped transformer of
            LoopedWSP run UNCHANGED over the agent's own place map (v4n_wsp_planner_claude_20261124): S = believed place,
            G = the peak of the episode's goal field (after inhibition of return), walls = bump-depressed links. Its first move
            gets drive 0, the other three -2 (one wrong step costs two). The transformer plans to REMEMBERED goals only: it is
            used while the field's peak is at least half the write strength eta_g. After a disappointment has inhibited the
            remembered goals (peak below that), and where it marks no path (S = G, unreachable peak), the stage-8 wavefront
            drive is kept; that residual drive is what searches for a moved goal. Development finding behind this rule
            (development room, one run, seen): sending the transformer to the residual peak instead left the moved goal
            unfound (0/30 and 3/30); so did planning with it during learning even with this rule (same run, same scores): its
            single deterministic path removes the tie-level variety of routes through which the circuit discovers a moved
            goal, although its move was one the wavefront also rated best in 10,637 of 10,752 plans. Arms wave_* are the same
            circuit with the wavefront only, on the same development rooms. kappa, the goal memory, the depression and the inhibition are stage 8's.
  spike     Kenyon cells emit one spike per decision (the registered spiking code).
  kappa     PRIMARY arm k50_spike_inferred: the gated circuit's map-drive weight raised from 10 to 50 (development study
            v4n_gated_drive_dev_claude_20261124); wavefront planner, nothing else changed.
  dend      DEVELOPMENT arm: active dendrites (Iyer et al. 2022 gate, fixed random segments reading the place belief);
            ADAPTATION: a Kenyon spike is kept only if its best segment matches the current place context (sigmoid > .5).
The four properties are read on the circuit itself, per penalty, as goal-reached rates in the 30-trial probes:
  continual learning   moved goal, trained room        forgetting   old goal, trained room
  OOD                  moved and old goal, never-seen room          spiking   all of the above with spiking Kenyon cells
  python scripts/v4n_wsp_goalmap_claude_20261124.py demo | dev ARM [ARM ...] | show | prereg | queue W N | analyse
"""
import json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4n_wall_goalmap_spike_claude_20261123 as SP
import v4n_wsp_planner_claude_20261124 as P
from prior_seed_power_claude import contrast

GM, B7, M, KEYS, DOSES, PRIORS, SEEDS, sha, KCB, CODE0 = SP.GM, SP.B7, SP.M, SP.KEYS, SP.DOSES, SP.PRIORS, SP.SEEDS, SP.sha, SP.KCB, SP.CODE0
assert tuple(map(tuple, B7.NB)) == P.NB, "action order"
OUT = M.ROOT / "data/audit/v4n_wsp_goalmap_20261124"; PROTO = OUT / "PROTOCOL.json"; DEVSEEDS = tuple(range(1000, 1010))
ARMS = {"k50_spike_inferred": ("bl8_inferred", "spike", "off"),                                                            # registered test, primary first
        "wsp_spike_none": ("bl8_none", "spike", "probe"), "wsp_spike_inferred": ("bl8_inferred", "spike", "probe")}
KAPPA = {"k50_spike_inferred": 50.}; CFGS0 = SP.GM.B8.cfgs
DEVARMS = dict(ARMS, wsp_none=("bl8_none", "graded", "probe"), wsp_dend_none=("bl8_none", "dend", "probe"), wsp_dend_inferred=("bl8_inferred", "dend", "probe"),
               wspL_spike_none=("bl8_none", "spike", "both"), wspL_spike_inferred=("bl8_inferred", "spike", "both"),
               wave_spike_none=("bl8_none", "spike", "off"), wave_spike_inferred=("bl8_inferred", "spike", "off"),
               wave_dend_none=("bl8_none", "dend", "off"), wave_dend_inferred=("bl8_inferred", "dend", "off"))
HIPPO0 = B7.Hippo; STAT = dict(plans=0, fallback=0); USE = dict(plan="probe", probing=False); PROBE0 = B7.G.probe


def probing(*a, **k):
    USE["probing"] = True
    try: return PROBE0(*a, **k)
    finally: USE["probing"] = False


class HippoW(HIPPO0):
    def drive(self, obs):
        if self.prev is not None and self.n == len(obs) and np.array_equal(self.prev, obs): return self.D
        D = super().drive(obs).copy()
        if USE["plan"] == "off" or (USE["plan"] == "probe" and not USE["probing"]): return D
        jobs = [(self.open[i], int(x[150:250].argmax()), int(self.Ge[i].argmax())) for i, x in enumerate(obs)]
        for i, a in enumerate(P.first_moves([j if self.Ge[i].max() >= .5 * self.eta else (j[0], 0, 0) for i, j in enumerate(jobs)])):
            STAT["plans"] += 1
            if a is None: STAT["fallback"] += 1
            else: D[i] = -2.; D[i, a] = 0.
        self.D = D; return D


def dend_code(self, h):
    z = (CODE0(self, h) > 0).to(h.dtype)
    if not hasattr(self, "U"): self.U = torch.randn(z.shape[-1], 4, 100, generator=torch.Generator().manual_seed(5150)).to(z)
    b = B7.OBS["x"][..., 150:250].reshape(*h.shape[:-1], 100).to(z); keep = torch.einsum("ksx,...x->...ks", self.U, b).amax(-1) > 0   # sigmoid > .5
    z = z * keep; return z / (z.norm(dim=-1, keepdim=True) + 1e-6)


CODES = dict(graded=CODE0, spike=SP.spike_code, dend=dend_code)


def unit(dose, arm, prior, seed, manifest=None, root=OUT):
    base, code, USE["plan"] = DEVARMS[arm]; out = root / dose / arm / prior / f"seed{seed}.json"
    if out.exists(): return json.loads(out.read_text())
    assert torch.cuda.is_available(), "GPU only"; KCB.code = CODES[code]; B7.Hippo = HippoW; B7.G.probe = probing
    if arm in KAPPA: GM.B8.cfgs = lambda: {g: dict(c, kappa=KAPPA[arm]) for g, c in CFGS0().items()}
    proto0 = GM.PROTO; GM.PROTO = PROTO; STAT.update(plans=0, fallback=0)
    tmp = root / dose / ("_" + arm)                                                   # GM.unit names records by its own arm; move under ours
    try: r = GM.unit(dose, base, prior, seed, manifest, tmp)
    finally: KCB.code = CODE0; B7.Hippo = HIPPO0; B7.G.probe = PROBE0; GM.B8.cfgs = CFGS0; GM.PROTO = proto0
    r = dict(r, learner=arm, planner_calls=STAT["plans"], planner_fallbacks=STAT["fallback"], distinct_plans=len(P.CACHE))
    out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(r) + "\n"); return r


def _dev(a): return unit("c010", *a, M.FR.EXPOSED, OUT / "dev")


def dev(arms):
    assert all(a in DEVARMS for a in arms)
    import multiprocessing as mp
    with ProcessPoolExecutor(12, mp_context=mp.get_context("spawn")) as ex: list(ex.map(_dev, [(a, p, s) for a in arms for s in DEVSEEDS for p in PRIORS]))
    show()


def show():
    for a in DEVARMS:
        R = [json.loads(f.read_text()) for f in (OUT / "dev/c010" / a).glob("*/seed*.json")]
        if R: print(f"{a:18s} n={len(R):2d} " + " ".join(f"{k.replace('_room', '').replace('familiar', 'old')}={np.mean([r[k] for r in R]) * 100 / 30:5.1f}/{np.mean([r[k + '_contact'] for r in R]) * 100:4.1f}" for k in KEYS)
                    + f" fallback={np.sum([r['planner_fallbacks'] for r in R]) / max(1, np.sum([r['planner_calls'] for r in R])):.3f} div={sum(r['diverged'] is not None for r in R)}")


def queue(w, n):
    assert json.loads(PROTO.read_text())["script_sha256"] == sha(__file__)
    for d, a, p, s in [(d, a, p, s) for d in DOSES for s in SEEDS for p in PRIORS for a in ARMS][w::n]:
        try: unit(d, a, p, s)
        except Exception as e:
            f = OUT / "failed" / f"{d}_{a}_{p}_{s}.txt"; f.parent.mkdir(parents=True, exist_ok=True); f.write_text(repr(e) + "\n"); print("FAILED", d, a, p, s, repr(e), flush=True)
    print(json.dumps(dict(worker=w, done=True)), flush=True)


def prereg():
    assert not PROTO.exists() and (OUT / "DEVICE_CHECK_GPU0.json").exists(), "device check first; never overwrite the pre-registration"
    PROTO.write_text(json.dumps(dict(
        written_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), script_sha256=sha(__file__), design=__doc__, planner_script_sha256=sha(P.__file__),
        loopedwsp_weights_sha256=sha(P.EXT / "maze.npz"), spike_protocol_sha256=sha(SP.PROTO), goalmap_protocol_sha256=sha(GM.PROTO),
        status="post hoc. Seen before this registration: everything in the goal-map and spiking registrations and their fresh-room outcomes, "
               "and this script's development runs (development rooms, penalty 0.10, seeds 1000-1009). No fresh-room outcome of a circuit "
               "with the transformer planner has been seen. Nothing is tuned.",
        development=dict(note="development rooms, penalty 0.10, 30 runs per row, goal % in moved/old trained, moved/old never-seen; all seen",
            wave_spike_none="93.3 100.0 92.6 100.0", wsp_spike_none="90.0 99.0 89.1 92.0", wspL_spike_none="70.0 100.0 68.1 100.0",
            wave_spike_inferred="90.0 96.4 62.3 73.4", wsp_spike_inferred="86.2 88.2 67.8 81.6", wspL_spike_inferred="89.3 83.6 65.1 75.6",
            wave_dend_none="93.3 100.0 92.7 100.0", wave_dend_inferred="90.0 94.2 60.7 73.1",
            gated_kappa={"10": "90.0 96.4 62.3 73.4", "20": "90.0 99.6 78.1 84.6", "50": "93.3 99.7 86.8 95.3", "100": "93.3 99.8 87.9 96.8", "200": "93.3 99.1 87.9 95.8"},
            reading="the transformer planner does not improve on the wavefront; the dendritic gate changes nothing; the gated arm's "
                    "never-seen-room weakness is its map-drive weight (kappa 10). kappa 50 is taken (the ungated arm's registered value; "
                    "100 and 200 add about 1 pp)"),
        primary=dict(arm="k50_spike_inferred: the registered spiking gated goal-map circuit with kappa 50 instead of 10, wavefront planner",
                     tests="vs the registered spiking gated circuit (kappa 10; same seeds, rooms): the two never-seen-room probes at each "
                           "penalty, 4 paired tests, Holm; each holds if mean>0 and Holm p<0.05",
                     guard="the two trained-room probes at each penalty: not worse by more than 5 pp (mean difference > -5)"),
        secondary=["wsp_spike_none and wsp_spike_inferred (LoopedWSP transformer plans in the probes): paired difference to the registered "
                   "spiking wavefront circuit with 95% CI and TOST margin 5 pp; development predicts no gain for the ungated arm",
                   "absolute goal rates with lower 95% bounds for every arm and probe", "blocked-move rates", "planner fallback rate", "diverged runs"],
        comparator_device="the registered spiking records were computed on CPU (GPU fault addendum); DEVICE_CHECK_GPU0.json reruns three of them on this GPU",
        exclusions="none; failed units listed and dropped from paired contrasts", device="GPU; one GPU for the whole test"), indent=1) + "\n"); print("registered", sha(PROTO))


def analyse():
    load = lambda root: {(r["dose"], r["learner"], r["prior"], r["seed"]): r for r in (json.loads(f.read_text()) for f in root.glob("c0*/*/*/seed*.json") if "/raw/" not in str(f) and "/_" not in str(f))}
    W, S = load(OUT), load(SP.OUT); Q = [q for k in KEYS for q in (k, k + "_contact")]
    val = lambda R, d, l, q: {(p, s): (r[q] * 100 if q.endswith("_contact") else r[q] * 100 / 30) for (dd, ll, p, s), r in R.items() if dd == d and ll == l}
    def con(a, b):
        ks = sorted(set(a) & set(b)); return contrast({"a": {k: a[k] for k in ks}, "b": {k: b[k] for k in ks}}, "a", "b", 5.) if len(ks) > 1 else None
    res = dict(units="percent / percentage points", protocol_sha256=sha(PROTO), failed=sorted(f.name for f in (OUT / "failed").glob("*.txt")))
    for d in DOSES:
        D = dict(n={a: len(val(W, d, a, KEYS[0])) for a in ARMS}, diverged={a: sum(r["diverged"] is not None for (dd, ll, _, _), r in W.items() if dd == d and ll == a) for a in ARMS},
                 gpu={a: sorted({r["gpu_name"] for (dd, ll, _, _), r in W.items() if dd == d and ll == a}) for a in ARMS})
        for a, (base, _) in ARMS.items():
            x = {q: np.array(list(val(W, d, a, q).values())) for q in Q}
            D[a] = {q: dict(mean=float(v.mean()), lo95=float(v.mean() - 1.96 * v.std(ddof=1) / np.sqrt(len(v)))) for q, v in x.items() if len(v) > 1}
            D[f"{a}_minus_wavefront"] = {q: con(val(W, d, a, q), val(S, d, base, q)) for q in Q}
            D[f"{a}_fallback"] = float(np.sum([r["planner_fallbacks"] for (dd, ll, _, _), r in W.items() if dd == d and ll == a]) / max(1, np.sum([r["planner_calls"] for (dd, ll, _, _), r in W.items() if dd == d and ll == a])))
        res[d] = D
    T = [t for d in DOSES for q in KEYS if "heldout" in q and (t := res[d]["k50_spike_inferred_minus_wavefront"][q])]; order = sorted(range(len(T)), key=lambda i: T[i]["t_p"]); run = 0.
    for rank, i in enumerate(order): run = max(run, min(1., (len(T) - rank) * T[i]["t_p"])); T[i]["holm_t_p"] = run
    (OUT / "analysis.json").write_text(json.dumps(res, indent=1, default=float) + "\n"); print("failed", res["failed"])
    for d in DOSES:
        D = res[d]; print(d, "n", D["n"], "diverged", D["diverged"], D["gpu"])
        for a in ARMS:
            print("  ", a, {q.replace("_room", "").replace("familiar", "old"): "%.1f (>%.1f)" % (v["mean"], v["lo95"]) for q, v in D[a].items()}, "fallback %.3f" % D[f"{a}_fallback"])
            for q in KEYS:
                t = D[f"{a}_minus_wavefront"][q]; print("    vs wavefront", q, "n/a" if not t else "%+.1f [%+.1f,%+.1f] p=%.2g tost=%.2g" % (t["mean"], *t["ci95"], t["t_p"], t["tost_p"]) + (" holm=%.2g" % t["holm_t_p"] if "holm_t_p" in t else ""))


def devicecheck():
    """Three registered spiking records (computed on CPU) rerun on this GPU must match exactly."""
    import tempfile; tmp = Path(tempfile.mkdtemp()); rows = []
    for d, a, p, s in (("c010", "bl8_none", PRIORS[0], SEEDS[0]), ("c002", "bl8_inferred", PRIORS[1], SEEDS[1]), ("c010", "bl8_inferred", PRIORS[2], SEEDS[2])):
        ref = json.loads((SP.OUT / d / a / p / f"seed{s}.json").read_text()); r = SP.unit(d, a, p, s, None, tmp)
        rows.append(dict(dose=d, arm=a, prior=p, seed=s, same=all(r[k] == ref[k] for k in KEYS), gpu=r["gpu_name"], ref_device=ref["gpu_name"]))
    (OUT / "DEVICE_CHECK_GPU0.json").write_text(json.dumps(rows, indent=1) + "\n"); print(rows)


def demo():
    """On an open lattice the transformer's move is one the stage-8 wavefront also rates best (drive 0)."""
    USE.update(plan="both"); h = HippoW(dict(kappa=50., sigma=.5, gamma_h=.9, eta_g=1., thr=0., stp=1, ior=1)); h.G = B7.kern(37, .5); rng = np.random.default_rng(1)
    for _ in range(5):
        c = int(rng.choice([x for x in range(100) if x != 37])); x = np.zeros((1, 252), np.float32); x[0, 150 + c] = 1.; x[0, 146] = 1.   # mid-episode step
        h.prev = None; base = HIPPO0.drive(h, x).copy(); h.prev = None; D = h.drive(x); a = int(D[0].argmax()); assert base[0, a] > -1e-6 and (D[0] == 0).sum() == 1, (c, base, D)
    print("demo ok", STAT)


if __name__ == "__main__":
    {"demo": demo, "devicecheck": devicecheck, "dev": lambda: dev(sys.argv[2:]), "show": show, "prereg": prereg, "analyse": analyse, "queue": lambda: queue(int(sys.argv[2]), int(sys.argv[3]))}[sys.argv[1]]()
