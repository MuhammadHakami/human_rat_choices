"""Data for "Checked against real brains": site/data/brain.json, from the registered study v4n_brain_geometry_20261216 (recordings: Shin & Jadhav,
DANDI 000978, and Seger, Lega & Ekstrom 2023, Zenodo 8058006, both CC BY 4.0; only summaries and eight short trips of one rat are exported).
  python tools/build_site_brain.py --study DIR     DIR: data/audit/v4n_brain_geometry_20261216 of the checkout that ran it (needs its subjects/ and the recordings)
The rat shown is the one with the median drawing score; its trips are the held-out ones read about as well as that rat's average."""
import argparse, json, sys
from pathlib import Path
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--study", required=True); S = Path(ap.parse_args().study).resolve(); R = Path(__file__).resolve().parents[1]; J = lambda p: json.loads(Path(p).read_text())
SYS = ["place map", "untrained", "PPO", "Kenyon cells", "human-trained", "rat-trained", "camera"]; A = J(S / "analysis.json"); r3 = lambda c: [round(c[k], 3) for k in ("mean", "lo", "hi")]
out = dict(sim={b: dict(ceiling=round(A[f"{b}/ceiling"]["mean"], 3), n=A[f"{b}/ceiling"]["n"], systems={s: dict(ci=r3(A[f"{b}/rho/{s}"]), each=A[f"{b}/rho/{s}"]["each"], gap=r3(A[f"{b}/map-minus/{s}"])) for s in SYS}) for b in ("CA1", "PFC", "hippocampus")},
           read={sp: {s: {a: r3(A[k]) for k in A if k.startswith(f"{sp}/read/{s}/") for a in [k.split("/")[-1]]} for s in ss} for sp, ss in (("rat", ("CA1", "PFC", "circuit", "PPO")), ("human", ("hippocampus", "place map")))},
           draw=r3(A["fine/CA1/r2"]), straight=r3(A["fine/CA1/straight-path"]), match=r3(A["match/CA1/another rat, %"]), choices_away=r3(A["CA1/untrained-minus-human"]), verdicts=A["verdicts"])
recs = {f: J(f) for f in sorted((S / "subjects").glob("rat_*.json"))}; ids = sorted({r["id"] for r in recs.values()}); score = {i: np.mean([r["fine"]["CA1"]["r2"] for r in recs.values() if r["id"] == i]) for i in ids}
name = sorted(ids, key=score.get)[len(ids) // 2]; rf, rec = next((f, r) for f, r in recs.items() if r["id"] == name); xy = lambda a: np.round(a, 2).tolist()
out["rats"] = [dict(id=r["id"].split("-")[-1], units=r["units"]["CA1"], r2=round(r["fine"]["CA1"]["r2"], 2), true=xy(r["fine"]["N"]), drawn=xy(r["fine"]["CA1"]["xy"])) for r in recs.values()]
out["example"] = dict(id=name.split("-")[-1], units=rec["units"]["CA1"], keys=rec["keys"])
# a few held-out trips, with the activity of every CA1 cell in the analysis
sys.path.insert(0, str(S.parents[2] / "scripts")); import v4n_brain_geometry_claude_20261216 as G
(s, f), = G.subjects("rat", name); eps, meta = G.BM.subject_states(s, G.BM.Replayer([s["maze"]])); mt = [m for m in meta if m["neural"] is not None]; Y = np.stack([m["neural"] for m in mt])
act = np.sqrt(Y[:, (s["region"] == "CA1") & (Y.mean(0) > .1)]); act = np.clip(act / np.percentile(act, 97, axis=0), 0, 1); act = act[:, np.argsort([np.average(np.arange(100), weights=np.bincount([m["key"][0] * 10 + m["key"][1] for m in mt], a, 100) / np.maximum(np.bincount([m["key"][0] * 10 + m["key"][1] for m in mt], minlength=100), 1) + 1e-9) for a in act.T])]
trial, cell = np.array(rec["steps"]["trial"]), np.array(rec["steps"]["cell"]); assert [m["trial"] for m in mt] == trial.tolist() and [m["key"][0] * 10 + m["key"][1] for m in mt] == cell.tolist()
T, W = {a: np.array(v) for a, v in rec["truth"].items()}, {b: {a: np.array(v) for a, v in rec["shown"][b].items()} for b in ("CA1", "circuit")}; AT = ("arm", "heading", "well")
held = [i for i in np.unique(trial) if all((W[b][a][trial == i] >= 0).all() for b in W for a in AT) and (trial == i).sum() >= 8]; hit = {i: np.mean([(W["CA1"][a][trial == i] == T[a][trial == i]).mean() for a in AT]) for i in held}
pick = sorted(sorted(held, key=lambda i: abs(hit[i] - np.mean(list(hit.values()))))[:8])
out["trips"] = [dict(trip=int(i), cell=cell[trial == i].tolist(), truth={a: T[a][trial == i].tolist() for a in AT}, **{b: {a: W[b][a][trial == i].tolist() for a in AT} for b in W}, act=[(a * 9).round().astype(int).tolist() for a in act[trial == i]]) for i in pick]
# group drawings (descriptive, not registered): similarity patterns averaged over the rats, and for networks over 30 seeds, then drawn as in the study
subs = [(a, b) for a, b in G.subjects("rat") if not b.stem.startswith(G.DEVRAT)]; rep = G.BM.Replayer([subs[0][0]["maze"]]); KS = rec["keys"]; g = {}; K = np.stack([G.B7.kern(c, G.B8.cfgs()["none"]["sigma"]) for c in range(100)])
for (a, b), r in zip(subs, recs.values()):
    assert r["keys"] == KS; e, mm = G.BM.subject_states(a, rep); ok = np.array([m["neural"] is not None for m in mm]); X = np.concatenate(e)[ok]; c = np.array([m["key"][0] * 10 + m["key"][1] for m, o in zip(mm, ok) if o]); w = 1 / sum(q["id"] == r["id"] for q in recs.values())
    for n, M in [("CA1", r["nrdm"]["CA1"]), ("PFC", r["nrdm"]["PFC"]), ("place map", G.rdm(X[:, 150:250] @ K, c, KS))]: g.setdefault(n, []).append((w, np.array(M)))
    for n, (kd, pr) in G.NETS.items():
        for q in G.SEEDS: h, kc = G.layer(kd, pr, q, X); g.setdefault(n, []).append((w / len(G.SEEDS), G.rdm(h if kc is None else kc, c, KS)))
true = np.array([(k % 10, -(k // 10)) for k in KS], float); grp = {}
for n, L in g.items(): pn, r2 = G.draw(G.mds(sum(w * M for w, M in L) / sum(w for w, _ in L)), true, np.eye(len(KS), dtype=bool)); grp[n] = dict(xy=xy(pn), r2=round(r2, 2))
out["group"] = grp; print({n: v["r2"] for n, v in grp.items()})
out["sentences"] = {a: G.SENT[a] for a in AT}; out["trip_hit"] = [round(float(hit[i]), 3) for i in pick]; out["trip_hit_mean"] = round(float(np.mean(list(hit.values()))), 3)
(R / "site/data/brain.json").write_text(json.dumps(out) + "\n"); print(name, {k: round(float(v), 2) for k, v in score.items()}, "trips", pick, out["trip_hit"], out["trip_hit_mean"], (R / "site/data/brain.json").stat().st_size)
