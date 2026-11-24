"""Wall-bump penalty retraining (Claude, GPU 1; author 2026-11-17: "retrain our 4 models with negative reward for wall
bumping"). The four prior arms of the main result (human/rat x recorded choices/legal labels) plus the no-prior
baseline are rebuilt with the audited seeds30 code (same seeds, BC, PPO budget), imported read-only. The ONLY change:
during PPO the learner's reward is  success - C * [the move was blocked by a wall or the border].  The observation
(including its reward channel), dynamics, budget and episode records are untouched. Frozen checkpoints are then probed
in the 16 fresh rooms with the unchanged fresh-room probe. PROTOCOL.json is written before any fit.
  python scripts/v4n_wall_penalty_claude_20261117.py prereg
  python scripts/v4n_wall_penalty_claude_20261117.py dry                 (1024 frames + one probe, scratch dir)
  python scripts/v4n_wall_penalty_claude_20261117.py queue W N           (fit then probe; seed-major)
  python scripts/v4n_wall_penalty_claude_20261117.py analyse
"""
import argparse, gzip, json, os, sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prior_seeds30_claude as S30
import fresh_rooms_confirm_claude as FR
import v4n_camera_ready_claude_20261031 as CR
from prior_seed_power_claude import contrast

run, parent, ROOT = S30.run, S30.parent, S30.ROOT
OUT = ROOT / "data/audit/v4n_wall_penalty_20261117"; PROTO = OUT / "PROTOCOL.json"
ARMS = ("human_bc", "human_legal_uniform", "rat_bc", "rat_legal_uniform", "cold_ppo")
SEEDS = S30.SEEDS
DOSES = {"c010": 0.10, "c002": 0.02}          # primary first
BASE = FR.D / "cohort/main"                    # no-penalty fresh-room records of the same seeds (already analysed)
METRICS = ("success", "contact_rate", "revisit_rate", "trapped")
sha = FR.sha


class PenaltyBatch(parent.LongBatch):
    """LongBatch whose returned reward is success - C*blocked. Nothing else changes."""
    C = 0.0

    def step(self, actions):
        n_done = len(self.completed)
        obs, r, done = super().step(actions)
        ended = {e["slot"]: e for e in self.completed[n_done:]}
        for i in range(len(r)):
            blocked = ended[i]["path"][-1] == ended[i]["path"][-2] if i in ended else self.worlds[i]["contact"]
            r[i] -= self.C * float(blocked)
        self.bumps = getattr(self, "bumps", 0) + int(round(float((np.asarray(r) < 0).sum())))
        return obs, r, done


def hashes():
    return dict(runner=sha(__file__), seeds30=S30.hashes(), fresh_probe=FR.hashes(), metrics=sha(CR.__file__))


def prereg():
    assert not PROTO.exists(), "never overwrite the pre-registration"
    OUT.mkdir(parents=True, exist_ok=True)
    PROTO.write_text(json.dumps(dict(
        written_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), hashes=hashes(), arms=ARMS, seeds=SEEDS, doses=DOSES,
        change="PPO learner reward = success - C*[move blocked]; observation, dynamics, BC, budget (524,288 frames), seeds unchanged",
        probe="frozen, sampled actions, 16 fresh rooms x 30 trials, familiar goal (3,3), unchanged fresh-room probe",
        status="post hoc robustness study requested after acceptance. The 16 rooms and the no-penalty outcomes of these seeds "
               "were already seen. Penalty sizes were fixed here before any penalty fit; none will be added or tuned.",
        primary=dict(dose="c010", P1="human_bc - human_legal_uniform, fresh-room success, paired t over 30 seeds, 95% CI",
                     P2="contact rate, penalty - no penalty, paired by seed, per arm (does the penalty remove bumping?)",
                     reading="choice advantage survives the penalty if P1 mean>0 and CI excludes 0; it is explained by wall "
                             "bumping if P1 CI lies inside +-3 pp; otherwise inconclusive"),
        secondary=["rat_bc - rat_legal_uniform", "human_bc - cold_ppo", "success, revisit rate, trapped: penalty - no penalty per arm",
                   "all of the above at c002", "training-time bump rate"],
        multiplicity="P1 unadjusted (single primary); Holm over the 5 per-arm P2 tests; secondary descriptive",
        device="GPU 1 (RTX 3090) for every fit and probe, as the no-penalty cohort",
        exclusions="none; failed or non-finite fits are reported and their seed dropped from paired contrasts, listed"), indent=1) + "\n")
    print(PROTO.read_text())


def fit(dose, arm, seed, dry, device="cuda:0"):
    P, cache, L = run.load(); d = OUT / ("dry" if dry else dose) / "cohort" / arm / f"seed{seed}"; d.mkdir(parents=True, exist_ok=True)
    f = d / "result.json"
    if f.exists() and json.loads(f.read_text())["status"] == "complete": return
    if not dry: assert json.loads(PROTO.read_text())["hashes"] == hashes(), "code changed after pre-registration"
    r = dict(dose=dose, penalty=DOSES[dose], arm=arm, seed=seed, dry=dry, protocol_sha256=sha(PROTO) if not dry else None, status="running")
    t0 = time.perf_counter(); env = None
    try:
        net = run.build(seed, device, L); r["bc"] = S30.pretrain(net, arm, seed, P, dry)
        frames = 1024 if dry else P["rl"]["frames_each"]
        env = PenaltyBatch(cache, n=8, seed=seed, frames=frames); env.C = DOSES[dose]
        parent.base.run_ppo_train(net, env); assert env.frames == net.count["frames"] == frames
        torch.save(net, d / "checkpoint_source.pt"); r["checkpoint_sha256"] = sha(d / "checkpoint_source.pt")
        eps = env.completed; steps = sum(len(e["path"]) - 1 for e in eps)
        r["train"] = dict(frames=frames, episodes=len(eps), successes=sum(e["success"] for e in eps), penalised_steps=env.bumps,
                          bump_rate_completed=sum(a == b for e in eps for a, b in zip(e["path"], e["path"][1:])) / max(steps, 1))
        r["status"] = "complete"
    except FloatingPointError as exc:
        r.update(status="failed", error=repr(exc), training_frames_completed=env.frames if env else 0)
    r.update(wall_s=time.perf_counter() - t0, gpu_name=torch.cuda.get_device_name(0))
    f.write_text(json.dumps(r, indent=1) + "\n")
    print(json.dumps({k: r.get(k) for k in ("dose", "arm", "seed", "status", "wall_s")}), flush=True)     # no score printed


def summarise(episodes):
    m = [CR.episode_metrics(e, FR.GOAL) for e in episodes if "spawn" in e]; assert len(m) == 30
    return {k: float(np.mean([x[k] for x in m])) for k in METRICS}


def probe(dose, arm, seed, dry):
    root = OUT / ("dry" if dry else dose) / "cohort"
    if json.loads((root / arm / f"seed{seed}" / "result.json").read_text())["status"] != "complete": return
    FR.F.environment = FR.env_fresh
    method = next(x for x in json.loads(FR.F.study.MANIFEST.read_text())["methods"] if x["id"] == "ppo")
    ck = sha(root / arm / f"seed{seed}" / "checkpoint_source.pt")
    for p, st in ([(0, "A")] if dry else [(p, st) for p in range(8) for st in "AB"]):
        f = OUT / ("dry" if dry else dose) / "probe" / arm / f"seed{seed}" / f"pair{p}_{st}.json"
        if f.exists(): assert json.loads(f.read_text())["checkpoint_sha256"] == ck; continue
        rec, inp = FR.probe_one(root, arm, seed, p, st, method); assert rec["trials"] == 30 and rec["weights_frozen_verified"] and inp == "full"
        f.parent.mkdir(parents=True, exist_ok=True); full = f.with_suffix(".full.json.gz")
        full.write_bytes(gzip.compress(json.dumps(rec, default=float).encode()))
        f.write_text(json.dumps(dict(dose=dose, arm=arm, seed=seed, pair=p, room=st, goals=rec["goals"], trials=30, **summarise(rec["episodes"]),
                                     checkpoint_sha256=ck, full_record_sha256=sha(full), gpu_name=torch.cuda.get_device_name(0))) + "\n")


def queue(worker, n):
    for dose in DOSES:
        for arm, seed in [(a, s) for s in SEEDS for a in ARMS][worker::n]:
            fit(dose, arm, seed, False); probe(dose, arm, seed, False)
    print(json.dumps(dict(worker=worker, done=True)), flush=True)


def table(dose):
    """{metric: {arm: {seed: mean over 16 rooms}}}; dose None = the no-penalty records of the same seeds."""
    T = {k: {a: {} for a in ARMS} for k in METRICS}; missing = []
    for a in ARMS:
        for s in SEEDS:
            try:
                if dose is None:
                    rows = [summarise(json.loads(gzip.decompress((BASE / a / f"seed{s}" / f"pair{p}_{st}.full.json.gz").read_bytes()))["episodes"])
                            for p in range(8) for st in "AB"]
                else:
                    rows = [json.loads((OUT / dose / "probe" / a / f"seed{s}" / f"pair{p}_{st}.json").read_text()) for p in range(8) for st in "AB"]
            except FileNotFoundError:
                missing.append((a, s)); continue
            for k in METRICS: T[k][a][s] = 100 * float(np.mean([r[k] for r in rows]))
    return T, missing


def paired(X, Y):
    """contrast() on the seeds present in both."""
    k = sorted(set(X) & set(Y)); return contrast(dict(x={s: X[s] for s in k}, y={s: Y[s] for s in k}), "x", "y", 3.)


def analyse():
    from analyse_seeds30_claude import holm
    assert json.loads(PROTO.read_text())["hashes"] == hashes()
    B, miss0 = table(None); assert not miss0
    chk = json.loads((FR.D / "analysis.json").read_text())["means"]["main"]     # the baseline table must reproduce the registered analysis
    for a in ARMS: assert abs(np.mean(list(B["success"][a].values())) / 100 - chk[a] / 30) < 1e-6, a      # goals per 30 trials
    out = dict(protocol_sha256=sha(PROTO), units="percent / percentage points", baseline_means={k: {a: float(np.mean(list(v.values()))) for a, v in B[k].items()} for k in METRICS})
    for dose in DOSES:
        T, miss = table(dose); o = dict(penalty=DOSES[dose], missing=miss, means={k: {a: float(np.mean(list(v.values()))) for a, v in T[k].items()} for k in METRICS})
        o["choice_vs_legal"] = dict(human=paired(T["success"]["human_bc"], T["success"]["human_legal_uniform"]),
                                    rat=paired(T["success"]["rat_bc"], T["success"]["rat_legal_uniform"]),
                                    human_vs_none=paired(T["success"]["human_bc"], T["success"]["cold_ppo"]),
                                    human_no_penalty=paired(B["success"]["human_bc"], B["success"]["human_legal_uniform"]))
        o["penalty_minus_none"] = {k: {a: paired(T[k][a], B[k][a]) for a in ARMS} for k in METRICS}
        for a, h in zip(ARMS, holm([o["penalty_minus_none"]["contact_rate"][a]["t_p"] for a in ARMS])): o["penalty_minus_none"]["contact_rate"][a]["holm_t_p"] = h
        fits = [json.loads((OUT / dose / "cohort" / a / f"seed{s}" / "result.json").read_text()) for a in ARMS for s in SEEDS if (OUT / dose / "cohort" / a / f"seed{s}" / "result.json").exists()]
        o["fits"] = dict(complete=sum(f["status"] == "complete" for f in fits), failed=[(f["arm"], f["seed"]) for f in fits if f["status"] != "complete"],
                         train_bump_rate={a: float(np.mean([f["train"]["bump_rate_completed"] for f in fits if f["arm"] == a and f["status"] == "complete"])) for a in ARMS})
        out[dose] = o
    (OUT / "analysis.json").write_text(json.dumps(out, indent=1) + "\n"); print(json.dumps(out, indent=1)[:6000])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("command", choices=["prereg", "dry", "queue", "analyse"])
    ap.add_argument("a", nargs="?", type=int); ap.add_argument("b", nargs="?", type=int); a = ap.parse_args()
    torch.set_num_threads(1); torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    if a.command in ("dry", "queue"):
        assert os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID" and os.environ.get("CUDA_VISIBLE_DEVICES") == "1"
        assert "3090" in torch.cuda.get_device_name(0)
    if a.command == "prereg": prereg()
    elif a.command == "dry":
        # self-check of the only change: with C=0.1 every reward is 1, 0 or -0.1, and -0.1 exactly on blocked moves
        P, cache, L = run.load(); e = PenaltyBatch(cache, n=8, seed=0, frames=2048); e.C = 0.1; e.reset(); rng = np.random.default_rng(0); nb = 0
        for _ in range(200):
            before = [w["position"] for w in e.worlds]; act = rng.integers(0, 4, 8); n0 = len(e.completed); _, r, dn = e.step(act)
            for i in range(8):
                if dn[i]: p = next(x for x in e.completed[n0:] if x["slot"] == i)["path"]; stay = p[-1] == p[-2]
                else: stay = e.worlds[i]["position"] == before[i]
                assert np.isclose(r[i], -0.1 if stay else float(r[i] > .5)), (r[i], stay); nb += stay
        assert nb > 50; print(json.dumps(dict(penalty_selfcheck="ok", blocked_moves=int(nb))))
        fit("c010", "human_bc", 1000, True); probe("c010", "human_bc", 1000, True); print("dry ok")
    elif a.command == "queue": queue(a.a, a.b)
    else: analyse()
