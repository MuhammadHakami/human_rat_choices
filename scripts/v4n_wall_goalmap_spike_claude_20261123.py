"""The goal-map circuit with SPIKING Kenyon cells under the wall-bump penalty: one fresh-room test (Claude; author
2026-11-23: "... and spiking activation"; "test the suggestions and the interesting spiking/dendrite/multi-synaptic papers").
Development (v4n_bio_mechanisms_20261123, development rooms, habit circuit, penalty 0.10, 30 runs each; all seen before this file):
  one spike per active cell (binary code)  moved/old trained 89.6/14.3 vs base 88.6/14.7, never-seen 35.1/12.3 vs 31.7/10.2
  active dendrites on place belief, multi-synaptic gating, DLL plastic wiring: none improved the never-seen room
  (26-32% moved goal); multi-synaptic traded new for old learning; DLL lowered new learning.
So the only change carried into the paper's best circuit is the one that was free: every active Kenyon cell emits ONE spike per
decision (code = 1[cell is among the k winners] / sqrt(k)); rank and rate are dropped. Everything else is
v4n_wall_goalmap_claude_20261123 exactly (stage 8, nothing tuned, same penalty handling, probes, rooms, seeds).
The place-belief input and the goal map are unchanged (graded); the claim is about the Kenyon-cell layer only.
Operation count per decision (reported, not a test): k active cells x 5 output synapses, additions only.
  python scripts/v4n_wall_goalmap_spike_claude_20261123.py dry | prereg | queue W N | analyse
"""
import json, os, sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4n_wall_goalmap_claude_20261123 as GM
from prior_seed_power_claude import contrast

W2, B7, M, KEYS, DOSES, PRIORS, SEEDS, sha = GM.W2, GM.B7, GM.M, GM.KEYS, GM.DOSES, GM.PRIORS, GM.SEEDS, GM.sha
OUT = M.ROOT / "data/audit/v4n_wall_goalmap_spike_20261123"; PROTO = OUT / "PROTOCOL.json"; ARMS = GM.ARMS
KCB = B7.B.KC; CODE0 = KCB.code


def spike_code(self, h):
    z = (CODE0(self, h) > 0).to(h.dtype); return z / (z.norm(dim=-1, keepdim=True) + 1e-6)


def unit(dose, arm, prior, seed, manifest=None, root=OUT):
    KCB.code = spike_code; proto0 = GM.PROTO; GM.PROTO = PROTO                    # records carry this file's registration hash
    try: return GM.unit(dose, arm, prior, seed, manifest, root)
    finally: KCB.code = CODE0; GM.PROTO = proto0


def queue(w, n):
    W2.gpu1(); assert json.loads(PROTO.read_text())["script_sha256"] == sha(__file__)
    for d, a, p, s in [(d, a, p, s) for d in DOSES for s in SEEDS for p in PRIORS for a in ARMS][w::n]:
        try: unit(d, a, p, s)
        except Exception as e:
            f = OUT / "failed" / f"{d}_{a}_{p}_{s}.txt"; f.parent.mkdir(parents=True, exist_ok=True); f.write_text(repr(e) + "\n"); print("FAILED", d, a, p, s, repr(e), flush=True)
    print(json.dumps(dict(worker=w, done=True)), flush=True)


def prereg():
    assert not PROTO.exists() and (OUT / "DRY.json").exists(), "dry first; never overwrite the pre-registration"
    PROTO.write_text(json.dumps(dict(
        written_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), script_sha256=sha(__file__), design=__doc__, goalmap_script_sha256=sha(GM.__file__),
        goalmap_protocol_sha256=sha(GM.PROTO), goalmap_analysis_sha256=sha(GM.OUT / "analysis.json") if (GM.OUT / "analysis.json").exists() else None,
        status="post hoc. Seen before this registration: everything listed in the goal-map registration, the development table in the design "
               "text, the fresh-room penalised outcomes of the graded goal-map circuit (analysis hash above, if present), and this file's dry "
               "run (development rooms, DRY.json). No fresh-room outcome of the spiking circuit has been seen. Nothing is tuned.",
        primary=dict(arm="bl8_none with spiking Kenyon cells",
                     A="vs PPO with the same penalty: four probes x two penalties, Holm over the 8; each holds if mean>0 and Holm p<0.05",
                     B="vs the graded goal-map circuit (same seeds, rooms): equivalence, TOST margin 5 pp, per probe and penalty (descriptive)"),
        secondary=["bl8_inferred", "blocked-move rates", "active cells per decision and operation count", "diverged runs"],
        exclusions="none; failed units listed and dropped from paired contrasts",
        device="CPU through scripts/v4n_wall_goalmap_gpu0_addendum_claude_20261124.py (GPU 1 hardware fault; CPU reproduced three GPU-1 units exactly, "
               "DEVICE_CHECK.json of the goal-map test); the dry run was on GPU 1 before the fault"), indent=1) + "\n"); print("registered", sha(PROTO))


def analyse():
    load = lambda root: {(r["dose"], r["learner"], r["prior"], r["seed"]): r for r in (json.loads(f.read_text()) for f in root.glob("c0*/*/*/seed*.json") if "/raw/" not in str(f))}
    S, G, P = load(OUT), load(GM.OUT), load(W2.OUT); Q = [q for k in KEYS for q in (k, k + "_contact")]
    val = lambda R, d, l, q: {(p, s): (r[q] * 100 if q.endswith("_contact") else r[q] * 100 / 30) for (dd, ll, p, s), r in R.items() if dd == d and ll == l}
    def con(a, b):
        ks = sorted(set(a) & set(b)); return contrast({"a": {k: a[k] for k in ks}, "b": {k: b[k] for k in ks}}, "a", "b", 5.) if len(ks) > 1 else None
    act = [json.loads(f.read_text())["active_cells"] for f in OUT.glob("c0*/raw/*/*/seed*.json")]
    res = dict(units="percent / percentage points", protocol_sha256=sha(PROTO), failed=sorted(f.name for f in (OUT / "failed").glob("*.txt")),
               active_cells_per_decision=float(np.mean(act)), synaptic_events_per_decision=float(np.mean(act)) * 5, dense_hidden_macs_per_decision=4416)
    for d in DOSES:
        D = dict(n={a: len(val(S, d, a, KEYS[0])) for a in ARMS}, means={a: {q: float(np.mean(list(val(S, d, a, q).values()))) for q in Q} for a in ARMS},
                 diverged={a: sum(r["diverged"] is not None for (dd, ll, _, _), r in S.items() if dd == d and ll == a) for a in ARMS})
        for a in ARMS:
            D[f"{a}_minus_ppo"] = {q: con(val(S, d, a, q), val(P, d, "ppo", q)) for q in Q}; D[f"{a}_minus_graded"] = {q: con(val(S, d, a, q), val(G, d, a, q)) for q in Q}
        res[d] = D
    T = [res[d]["bl8_none_minus_ppo"][q] for d in DOSES for q in KEYS]; order = sorted(range(len(T)), key=lambda i: T[i]["t_p"]); run = 0.
    for rank, i in enumerate(order): run = max(run, min(1., (len(T) - rank) * T[i]["t_p"])); T[i]["holm_t_p"] = run
    (OUT / "analysis.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    f = lambda t: "n/a" if not t else "%+.1f [%+.1f,%+.1f] p=%.2g tost=%.2g" % (t["mean"], *t["ci95"], t["t_p"], t["tost_p"]) + (" holm=%.2g" % t["holm_t_p"] if "holm_t_p" in t else "")
    print("failed", res["failed"], "active cells", round(res["active_cells_per_decision"], 1), "events", round(res["synaptic_events_per_decision"]))
    for d in DOSES:
        D = res[d]; print(d, "n", D["n"], "diverged", D["diverged"])
        for a in ARMS:
            print("  mean", a, {q.replace("_room", "").replace("familiar", "old"): round(v, 1) for q, v in D["means"][a].items()})
            for o in ("ppo", "graded"):
                for q in KEYS: print(f"  {a}-{o}", q, f(D[f"{a}_minus_{o}"][q]))


def dry():
    """Development rooms only: the spiking code is binary and the pipeline runs end to end."""
    W2.gpu1(); assert not PROTO.exists(); scratch = Path(os.environ["DRY_DIR"]); seen = []
    global spike_code; inner = spike_code
    def checked(self, h):
        z = inner(self, h); seen.append(int(z[z > 0].unique().numel() <= 2 if z.dim() == 1 else all(r[r > 0].unique().numel() == 1 for r in z.reshape(-1, z.shape[-1])[:2]))); return z
    spike_code = checked
    try: r = unit("c010", "bl8_none", "human_bc", 1000, M.FR.EXPOSED, scratch)
    finally: spike_code = inner
    assert seen and all(seen), "code not binary"; OUT.mkdir(parents=True, exist_ok=True); (OUT / "DRY.json").write_text(json.dumps(r) + "\n"); print("dry ok", len(seen), r)


if __name__ == "__main__":
    {"dry": dry, "prereg": prereg, "analyse": analyse, "queue": lambda: queue(int(sys.argv[2]), int(sys.argv[3]))}[sys.argv[1]]()
