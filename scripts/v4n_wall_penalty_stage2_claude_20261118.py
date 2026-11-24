"""Wall-bump penalty, second stage (Claude, GPU 1; author 2026-11-18: "what about the PPO and the mushroom body
biologically plausible?"). The two moved-goal learners of the paper and page, PPO and the stage-3 mushroom-body circuit
(bl3, gate none, registered BEST config), are re-run from the wall-penalty source checkpoints
(v4n_wall_penalty_20261117/{c010,c002}/cohort) instead of the no-penalty seeds30 cohort. The audited learner code is
imported read-only. The ONLY changes: (1) the source checkpoint, (2) during learning the returned reward is
success - C * [the move was blocked], with the same C as the checkpoint. Observation (including its reward channel),
dynamics, budgets, seeds, rooms, hyperparameters and probes are untouched; probe environments are never penalised.
Every final network (and, as dose "none", the saved no-penalty finals) is probed frozen with the unchanged 30-trial
probe in four conditions: moved / familiar goal x trained / never-seen paired room.
  python scripts/v4n_wall_penalty_stage2_claude_20261118.py dry | prereg | queue W N | analyse
"""
import json, os, sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4n_wall_penalty_claude_20261117 as W1
import v4n_brainlike3_claude_20261105 as B3
import v4n_kpi_claude_20261031 as K
from prior_seed_power_claude import contrast

B, M = B3.B, B3.M; G, F, worlds = B.G, M.F, M.worlds
OUT = M.ROOT / "data/audit/v4n_wall_penalty_stage2_20261118"; PROTO = OUT / "PROTOCOL.json"
PRIORS, SEEDS, DOSES, LEARNERS = M.PRIORS, tuple(M.FR.S30), W1.DOSES, ("ppo", "bl3")
CFG = json.loads((B3.OUT / "BEST.json").read_text())["configs"]["none"]
COHORT = {"none": M.ROOT / "data/wacv/seeds30/cohort", **{d: W1.OUT / d / "cohort" for d in DOSES}}
OLD = {"ppo": M.OUT / "test2/ppo/registered", "bl3": B3.OUT / "test/bl3_none"}          # no-penalty finals (already analysed)
KEYS = ("moved_trained_room", "familiar_trained_room", "moved_heldout_room", "familiar_heldout_room")
STATE = dict(dose="none", C=0., bumps=0, steps=0)
sha = M.sha


class PenaltyRooms(worlds.ContinuousRooms):
    """Returned reward = success - C*blocked for learning environments (no schedule). Probes (scheduled) are untouched."""
    def step(self, actions):
        n_done = len(self.completed); obs, r, done = super().step(actions)
        if self.schedule is None and STATE["C"]:
            ended = {e["slot"]: e for e in self.completed[n_done:]}
            for i in range(len(r)):
                blocked = ended[i]["path"][-1] == ended[i]["path"][-2] if i in ended else self.worlds[i]["contact"]
                r[i] -= STATE["C"] * float(blocked); STATE["bumps"] += int(blocked)
            STATE["steps"] += len(r)
        return obs, r, done


def build(prior, seed):
    """M.build with the source cohort chosen by STATE['dose']."""
    method = next(x for x in json.loads(F.study.MANIFEST.read_text())["methods"] if x["id"] == "ppo")
    F.SEEDS30 = COHORT[STATE["dose"]]; F.study.source_model = lambda s: F.source_checkpoint(prior, s)
    return F.study.build(method, seed)


worlds.ContinuousRooms, M.build = PenaltyRooms, build


def load(learner, prior, seed, final):
    m = B.build(prior, seed, CFG) if learner == "bl3" else M.build(prior, seed); dev = next(m.net.parameters()).device
    m.net.load_state_dict({k: v.to(dev) for k, v in torch.load(final).items()}); return m


def probe4(m, seed):
    pair, stage = M.room_of(seed); gm = M.goal_map(M.FR.MAN); fam = {c: K.FAM for c in gm}; res = {}
    for key, goals, st in zip(KEYS, (gm, fam, gm, fam), (stage, stage, "B", "B")):
        r = M.probe_now(m, M.FR.MAN, goals, pair, st, seed)
        res[key] = r["goals"]; res[key + "_contact"] = float(np.mean([e["contact_rate"] for e in r["episodes"]]))
    return res


def unit(dose, learner, prior, seed, root=OUT):
    out = root / dose / learner / prior / f"seed{seed}.json"
    if out.exists(): return json.loads(out.read_text())
    STATE.update(dose=dose, C=DOSES.get(dose, 0.), bumps=0, steps=0); G.CTX.update(c=0, mode="G0"); raw = None
    if dose == "none": final = (OLD[learner] / prior / f"seed{seed}.json").with_suffix(".final.pt")
    else:
        rawf = root / dose / "raw" / learner / prior / f"seed{seed}.json"
        raw = M.run_one("ppo", prior, seed, None, M.FR.MAN, rawf) if learner == "ppo" else B3.run_cfg((CFG, prior, seed, str(M.FR.MAN), str(rawf)))
        final = rawf.with_suffix(".final.pt")
    bump = STATE["bumps"] / STATE["steps"] if STATE["steps"] else None; STATE["C"] = 0.
    diverged = None if raw is None else raw.get("diverged", raw.get("diverged_at"))
    rec = dict(dose=dose, penalty=DOSES.get(dose, 0.), learner=learner, prior=prior, seed=seed, **probe4(load(learner, prior, seed, final), seed),
               train_bump_rate=bump, diverged=diverged, final_sha256=sha(final), source_cohort=str(COHORT[dose]),
               protocol_sha256=sha(PROTO) if PROTO.exists() else None, gpu_name=torch.cuda.get_device_name(0))
    out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(rec) + "\n"); return rec


def gpu1(): assert os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID" and os.environ.get("CUDA_VISIBLE_DEVICES") == "1"


def queue(w, n):
    gpu1(); assert PROTO.exists() and json.loads(PROTO.read_text())["script_sha256"] == sha(__file__)
    for d, l, p, s in [(d, l, p, s) for d in (*DOSES, "none") for s in SEEDS for p in PRIORS for l in LEARNERS][w::n]:
        try: unit(d, l, p, s)
        except Exception as e:                                       # reported, never silent
            f = OUT / "failed" / f"{d}_{l}_{p}_{s}.txt"; f.parent.mkdir(parents=True, exist_ok=True); f.write_text(repr(e) + "\n"); print("FAILED", d, l, p, s, repr(e), flush=True)
    print(json.dumps(dict(worker=w, done=True)), flush=True)


def prereg():
    assert not PROTO.exists(), "never overwrite the pre-registration"; OUT.mkdir(parents=True, exist_ok=True)
    PROTO.write_text(json.dumps(dict(
        written_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), script_sha256=sha(__file__), design=__doc__,
        stage1_protocol_sha256=sha(W1.PROTO), stage1_script_sha256=sha(W1.__file__), learner_scripts={x.__name__: sha(x.__file__) for x in (M, B, B3, K)},
        priors=PRIORS, seeds=SEEDS, doses=DOSES, learners=LEARNERS, bl3_cfg=CFG,
        status="post hoc robustness study. Seen before this registration: all no-penalty second-stage outcomes, all stage-1 "
               "penalty outcomes (fresh rooms, familiar goal), and the no-penalty finals of seed 1000 re-probed in the dry check. "
               "No penalised second-stage outcome has been seen. Penalty sizes are those of stage 1; nothing is tuned.",
        primary=dict(dose="c010", P1="bl3 - ppo, moved goal in the trained room, paired over 90 (prior, seed), 95% CI",
                     reading="the local-learning advantage survives the penalty if mean>0 and the CI excludes 0; reversed if "
                             "mean<0 and the CI excludes 0; otherwise inconclusive",
                     P2="blocked-move rate, penalty - none, per learner and probe condition (Holm over 8)"),
        secondary=["bl3 - ppo in the other three conditions", "success penalty - none per learner and condition",
                   "human_bc - human_legal_uniform per learner (moved and familiar goal, trained room)", "all of the above at c002",
                   "training-time bump rate", "diverged runs (count as 0 goals, as registered for bl3)"],
        exclusions="none; failed units are listed and their (prior, seed) dropped from paired contrasts",
        device="GPU 1 for every run and probe"), indent=1) + "\n"); print("registered", sha(PROTO))


def analyse():
    R = {}
    for f in OUT.glob("*/*/*/seed*.json"):
        r = json.loads(f.read_text()); R[(r["dose"], r["learner"], r["prior"], r["seed"])] = r
    val = lambda d, l, q: {(p, s): (r[q] * 100 / 30 if not q.endswith("_contact") else r[q] * 100) for (dd, ll, p, s), r in R.items() if dd == d and ll == l}
    def con(a, b, bound=5.):
        ks = sorted(set(a) & set(b)); return contrast({"a": {k: a[k] for k in ks}, "b": {k: b[k] for k in ks}}, "a", "b", bound) if len(ks) > 1 else None
    def holm(tests):
        order = sorted(tests, key=lambda k: tests[k]["t_p"]); run = 0.
        for i, k in enumerate(order): run = max(run, min(1., (len(order) - i) * tests[k]["t_p"])); tests[k]["holm_t_p"] = run
    res = dict(units="percent / percentage points", protocol_sha256=sha(PROTO), n={d: {l: len(val(d, l, KEYS[0])) for l in LEARNERS} for d in (*DOSES, "none")},
               failed=sorted(f.name for f in (OUT / "failed").glob("*.txt")) if (OUT / "failed").exists() else [])
    for d in (*DOSES, "none"):
        D = dict(means={l: {q: float(np.mean(list(val(d, l, q).values()))) for k in KEYS for q in (k, k + "_contact") if val(d, l, q)} for l in LEARNERS},
                 bl3_minus_ppo={q: con(val(d, "bl3", q), val(d, "ppo", q)) for q in KEYS},
                 human_bc_minus_legal={l: {q: con({s: v for (p, s), v in val(d, l, q).items() if p == "human_bc"},
                                                  {s: v for (p, s), v in val(d, l, q).items() if p == "human_legal_uniform"}) for q in KEYS[:2]} for l in LEARNERS},
                 train_bump_rate={l: float(np.mean([r["train_bump_rate"] for (dd, ll, _, _), r in R.items() if dd == d and ll == l and r["train_bump_rate"] is not None] or [np.nan])) for l in LEARNERS},
                 diverged={l: sum(r["diverged"] is not None for (dd, ll, _, _), r in R.items() if dd == d and ll == l) for l in LEARNERS})
        if d != "none":
            D["penalty_minus_none"] = {l: {q: con(val(d, l, q), val("none", l, q)) for k in KEYS for q in (k, k + "_contact")} for l in LEARNERS}
            T = {(l, q): t for l in LEARNERS for q, t in D["penalty_minus_none"][l].items() if q.endswith("_contact") and t}
            if T: holm(T)
        res[d] = D
    (OUT / "analysis.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    f = lambda t: "n/a" if not t else "%+.1f [%+.1f,%+.1f] p=%.2g" % (t["mean"], *t["ci95"], t["t_p"]) + (" holm=%.2g" % t["holm_t_p"] if "holm_t_p" in t else "")
    print("n", res["n"], "failed", res["failed"])
    for d in (*DOSES, "none"):
        D = res[d]; print(d, "bump", D["train_bump_rate"], "diverged", D["diverged"])
        for l in LEARNERS: print("  mean", l, {q.replace("_room", ""): round(v, 1) for q, v in D["means"][l].items()})
        for q in KEYS: print("  bl3-ppo", q, f(D["bl3_minus_ppo"][q]))
        for l in LEARNERS:
            for q in KEYS[:2]: print("  human-legal", l, q, f(D["human_bc_minus_legal"][l][q]))
            for q, t in D.get("penalty_minus_none", {}).get(l, {}).items(): print("  pen-none", l, q, f(t))


def dry():
    """No penalised outcome is produced: (a) reward is exactly success - C*blocked in a learning env and never negative in a
    probe; (b) the penalty cohort is the source; (c) re-probing the saved no-penalty finals reproduces the registered records."""
    gpu1(); assert not any(OUT.glob("c0*/*/*/seed*.json")), "dry check only before any penalised unit"
    gm = M.goal_map(M.FR.MAN); rng = np.random.default_rng(0)
    for C in (0., .1):
        STATE.update(C=C, bumps=0, steps=0); env = M.env_for(M.FR.MAN, gm, 0, M.N_ENV, 1000, "clean", 4096); env.reset(); seen = set()
        for _ in range(60):
            n0 = len(env.completed); a = rng.integers(0, 4, M.N_ENV); _, r, _ = env.step(a); ended = {e["slot"]: e for e in env.completed[n0:]}
            for i in range(M.N_ENV):
                e = ended.get(i); blocked = e["path"][-1] == e["path"][-2] if e else env.worlds[i]["contact"]; succ = bool(e and e["success"])
                assert abs(float(r[i]) - (float(succ) - C * float(blocked))) < 1e-6; seen.add(round(float(r[i]), 3))
        assert (STATE["bumps"] > 0 and -.1 in seen) if C else (STATE["bumps"] == 0 and min(seen) == 0.), (C, seen)
        print("reward check C=%g" % C, sorted(seen), "bumps", STATE["bumps"], "/", STATE["steps"])
    w = {}
    for d in ("none", "c010", "c002"):
        STATE.update(dose=d, C=0.); m = M.build("human_bc", 1000); w[d] = torch.cat([p.detach().flatten().cpu() for p in m.net.parameters()])
        ck = COHORT[d] / "human_bc/seed1000/checkpoint_source.pt"; assert F.SEEDS30 == COHORT[d] and ck.exists()
    assert not torch.equal(w["none"], w["c010"]) and not torch.equal(w["c010"], w["c002"]); print("source cohorts differ: ok")
    scratch = Path(os.environ["DRY_DIR"]); ppo_old = json.loads((OLD["ppo"] / "human_bc/seed1000.json").read_text())
    kpi = json.loads((K.OUT / "kpi/ppo/human_bc/seed1000.json").read_text()); bl_old = json.loads((OLD["bl3"] / "human_bc/seed1000.json").read_text())
    a = unit("none", "ppo", "human_bc", 1000, scratch); b = unit("none", "bl3", "human_bc", 1000, scratch)
    want = dict(moved_trained_room=ppo_old["curve"][str(M.BUDGET)], **{q: kpi[q] for q in KEYS[1:]})
    print("ppo", {q: (a[q], want[q]) for q in KEYS}); print("bl3", {q: (b[q], bl_old[q]) for q in KEYS})
    assert all(a[q] == want[q] for q in KEYS) and all(b[q] == bl_old[q] for q in KEYS); print("dry ok")


if __name__ == "__main__":
    {"dry": dry, "prereg": prereg, "analyse": analyse, "queue": lambda: queue(int(sys.argv[2]), int(sys.argv[3]))}[sys.argv[1]]()
