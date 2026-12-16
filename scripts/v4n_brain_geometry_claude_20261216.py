"""Which part of the circuit resembles which recorded brain, and what can one reader say about both? (poster / talk / page, author
2026-12-16: "platonic presentation and neuroAI geometry analysis with brain data and have good visual evidence"). GPU 1.
No training: shipped networks, public recordings. Same replay as v4n_brain_mazes_claude_20261107 (functions reused unchanged).
Data   rats: Shin & Jadhav W-track, DANDI 000978 (CC BY 4.0), dorsal CA1 and PFC single units; humans: Seger, Lega & Ekstrom 2023, Zenodo
       8058006 (CC BY 4.0), hippocampal iEEG band power, two virtual towns.
Seen before registration: (a) the 2026-11-07/08 studies of the same recordings (hidden layers vs brain by cell x heading: raw rho .02-.23;
space .24-.29; bl7 hidden = Kenyon cells + place cells together .11 in CA1); (b) a pilot on ONE rat, ER1, now the development rat and excluded
from every confirmatory number: CA1 drawing in-sample R2 .75; rho(CA1) place map .52, Kenyon + place .00-.04, imitation -.07-.05, PPO from
scratch .42-.60, fixed random network .49, camera .40; straight-line distance .64 vs path distance .54 (the reverse of what our wavefront
idea suggested); platonic reading CA1 arm 67 heading 58 well 74 turn 61, PFC 53/49/79/59, agents' turn 50-52; unpaired matching map 24%,
PPO 0%. Neural predictivity (ridge to units) saturated at the cell x heading bound for every model (.46-.47), so it is NOT used.
Systems on the same steps: CA1 / PFC (sqrt rate, unit variance, > .1 Hz) or human hippocampus; camera (144 pooled pixels); place map (the
place belief smoothed by the circuit's own place fields, sigma .75: what the goal map is written on; hand-built, shared input, no seeds);
Kenyon cells (2048, stage 8, human start, habit part only); human-trained, rat-trained, PPO from scratch after learning (last hidden
layer); untrained network (same layers, fresh weights). 30 seeds each.
Conditions: cells (heading pooled; a cell counts if some heading has >= 4 visits in each trial half), RDM 1 - Pearson, Spearman rho.
Reading: the project page's reader unchanged (build_site_platonic.fit: ridge, 100 labelled moments, Platonic JEPA sentences), fitted on a
random half of the trips, tested on the other half, 20 repeats, balanced accuracy: arm (4), heading (4), reward near (2), coming turn
(2; middle arm of trips that start there and end in a side arm). Circuit = net layer + Kenyon + place map + value map + drive, value map
holding every well rewarded so far (causal), reset each trip as shipped. Humans: west/east half, north/south half, heading; no prediction.
Drawing: 3-d classical MDS of 48 track bins (running > 5 cm/s), linear map to the track's x, y fitted without the bin and its two
neighbours on each side, R2 of left-out bins; null = same after permuting bins (200).
Matching without labels: quadratic assignment (FAQ, 50 starts) between rank-scaled cell RDMs; % cells matched, up to the track's
left-right mirror; chance = the same matches after random relabelling (1,000).
Confirmatory, 7 rats (ZT2's two sessions averaged), paired t 95% CI over rats:
  P1 PRIMARY  rho(CA1, place map) - rho(CA1, Kenyon cells) > 0.
  P2 PRIMARY  CA1 reading of the coming turn > 50%, and the circuit's 95% CI inside 45-55%.
  P3 CA1 reading of arm, heading, well each above chance (25, 25, 50).      P4 drawing R2 > 0 and above its null in CA1.
  P5 straight-line minus path distance, rho with fine CA1 RDM > 0.          P6 CA1 matching rat-to-rat above chance.
  P8 choices replace place: rho(CA1, untrained) - rho(CA1, human-trained) > 0.
  P7 humans (11 patients): rho(hippocampus, place map) - rho(hippocampus, Kenyon cells) > 0 (space effect seen before, so not blind).
The check run of this script on ER1 (dev_ER1.json, hashed below): rho(CA1) place map .53, Kenyon .08, human-trained .02, rat-trained .08, PPO .45,
untrained .55, camera .40; circuit's turn 50; left-out drawing R2 .54; place map-to-rat matching 0% (chance 8), so no matching prediction for it.
No prediction: place map vs untrained network or PPO (ER1 says they tie or lose). A match to CA1 is a check on a hand-built part, not a
discovery, and not evidence that a network is a brain.
  check | prereg | run | analyse
"""
import collections, hashlib, json, os, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as TF

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4n_brain_mazes_claude_20261107 as BM
import v4n_brainlike7_claude_20261107 as B7
import v4n_brainlike8_claude_20261108 as B8
SM, M, B = BM.SM, BM.M, BM.B
PAGE = M.ROOT.parent / "human_rat_choices"; sys.path.insert(0, str(PAGE / "tools"))
import build_site_platonic as P
ROOT = M.ROOT; OUT = ROOT / "data/audit/v4n_brain_geometry_20261216"; PROTOCOL = OUT / "PROTOCOL.json"
JEPA = ROOT.parent / "external_repos/hf/platonic-jepa-wiki-bert-l"; RAT = ROOT / "data/real_sources/shin_jadhav_dandi000978"
SEEDS = tuple(range(1000, 1030)); DEV = "cuda:0"; DEVRAT = "sub-JDS-SingleDay-ER1"; REPS = 20; QSEEDS = 10
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
NETS = {"human-trained": ("frozen", "human_bc"), "rat-trained": ("frozen", "rat_bc"), "PPO": ("ppo", "cold_ppo"), "untrained": ("untrained", "human_bc"), "Kenyon cells": ("bl8", "human_bc")}
SENT = {"arm": ["It is in the left arm.", "It is in the middle arm.", "It is in the right arm.", "It is in the bottom corridor."],
        "heading": ["It moves south.", "It moves north.", "It moves east.", "It moves west."],
        "well": ["The reward is far away.", "The reward is close by."], "turn": ["It will turn left.", "It will turn right."],
        "west-east": ["It is in the west half of the town.", "It is in the east half of the town."],
        "north-south": ["It is in the north half of the town.", "It is in the south half of the town."]}


# ---------------- systems ----------------
@torch.no_grad()
def layer(kind, prior, seed, X):
    """last hidden layer (64) and, for the circuit, its Kenyon cells (2048)"""
    if kind == "bl8":
        B.KC = B7.KC7; m = B7.build7(prior, seed, B8.cfgs()["none"]); f = B8.OUT / f"test/bl8_none/{prior}/seed{seed}.final.pt"
        dev = next(m.net.parameters()).device; m.net.load_state_dict({k: v.to(dev) for k, v in torch.load(f, map_location="cpu", weights_only=True).items()})
    else: m = SM.agent("frozen" if kind == "untrained" else kind, prior, seed)
    if kind == "untrained":
        torch.manual_seed(seed); [x.reset_parameters() for x in m.net.body.modules() if hasattr(x, "reset_parameters")]
    BM.G.CTX.update(c=0, mode="G0"); h = m.net.body(torch.as_tensor(X, device=next(m.net.parameters()).device))
    return h.cpu().numpy(), (m.net.pi.code(h)[:, :2048].cpu().numpy() if kind == "bl8" else None)


def goal_map(S, eps, meta):
    """value map (100) and drive (4) at each step; wells written when the rat was rewarded there on an earlier trip"""
    hp = B7.Hippo(B8.cfgs()["none"]); V, D, i, last = [], [], 0, -1
    for X in eps:
        ti = meta[i]["trial"]
        for q in range(last, ti):                                        # trips finished before this one
            if q >= 0 and S["trials"][q]["correct"] == 1:
                r, c = S["trials"][q]["steps"][-1][0]; hp.G = np.maximum(hp.G, hp.eta * B7.kern(r * 10 + c, hp.sig))
        last = ti
        for x in X: D.append(hp.drive(x[None])[0].copy()); V.append(hp.v[0].copy()); hp.prev = None
        i += len(X)
    return np.asarray(V, np.float32), np.asarray(D, np.float32)


def rdm(A, cells, keys, half=None, trial=None):
    s = np.ones(len(cells), bool) if half is None else trial % 2 == half
    X = np.stack([A[s & (cells == k)].mean(0) for k in keys]).astype(np.float64); X -= X.mean(1, keepdims=True); X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
    return 1 - X @ X.T


def rho(a, b): iu = np.triu_indices(len(a), 1); return float(np.corrcoef(BM.rank(a[iu]), BM.rank(b[iu]))[0, 1])


# ---------------- reading in words ----------------
def read(X, labels, trial, sent):
    """balanced accuracy (and per-step reads of repeat 0) of the page's reader on held-out trips"""
    Xt = torch.tensor(X, dtype=torch.float64, device=DEV); out, shown = {}, {}
    for a, lab in labels.items():
        acc = []
        for r in range(REPS):
            g = np.random.default_rng(r); half = g.integers(0, 2, trial.max() + 1)[trial]; tr, te = np.flatnonzero((lab >= 0) & (half == 0)), np.flatnonzero((lab >= 0) & (half == 1))
            pk = g.choice(tr, 100, replace=len(tr) < 100); mu, sd, Zk, Ai = P.fit(Xt, tr, pk)
            u = ((Xt[te] - mu) / sd) @ Zk.T / Zk.shape[1] @ Ai; y = (u @ sent[a][torch.tensor(lab[pk], device=DEV)] @ sent[a].T).argmax(1).cpu().numpy()
            acc.append(np.mean([(y[lab[te] == c] == c).mean() for c in np.unique(lab[te])]))
            if r == 0: z = np.full(len(lab), -1); z[te] = y; shown[a] = z
        out[a] = float(np.mean(acc))
    return out, shown


# ---------------- fine drawing of the track ----------------
def track(f):
    """48 track bins: positions (cm), path and straight distances, unit rates per bin (all running)"""
    from scipy.ndimage import gaussian_filter1d
    from sklearn.cluster import KMeans
    d = np.load(f); Q, t = d["pos"][:, :2], d["pos_t"]; trial = np.searchsorted(d["trials__start_time"], t, side="right") - 1
    m = (trial >= 0) & (t <= d["trials__stop_time"][np.maximum(trial, 0)]) & ~np.isnan(Q).any(1); x, y = Q[m].T
    cx = np.sort(KMeans(3, n_init=10, random_state=0).fit(x[y > np.percentile(y, 60), None]).cluster_centers_.ravel()); y0, y1 = np.percentile(y, 2), np.percentile(y, 98)
    H = y1 - y0; N = [(c, y1 - (j + .5) * H / 12) for c in cx for j in range(12)] + [(a + (j + .5) * (b - a) / 6, y0) for a, b in (cx[:2], cx[1:]) for j in range(6)]
    N = np.array(N); n = len(N); D = np.full((n, n), np.inf); np.fill_diagonal(D, 0)
    for a, b in [(k * 12 + j, k * 12 + j + 1) for k in range(3) for j in range(11)] + [(36 + j, 37 + j) for j in range(11)] + [(11, 36), (23, 41), (23, 42), (35, 47)]:
        D[a, b] = D[b, a] = np.linalg.norm(N[a] - N[b])
    for k in range(n): D = np.minimum(D, D[:, k:k + 1] + D[k:k + 1])
    S = np.stack([gaussian_filter1d(np.where(np.isnan(Q[:, i]), np.nanmean(Q[:, i]), Q[:, i]), 4) for i in (0, 1)], 1); dt = np.diff(t, append=t[-1] + 1)
    v = np.r_[0, np.linalg.norm(np.diff(S, axis=0), axis=1) / np.maximum(dt[:-1], 1e-3)]; e = ((S[:, None] - N[None]) ** 2).sum(-1); node = e.argmin(1)
    run = m & (v > 5) & (e.min(1) < 225) & (dt < .1); occ = np.bincount(node[run], minlength=n) * np.median(np.diff(t)); R = []
    for i, z in enumerate(d["spike_index"]):
        s = d["spike_times"][(d["spike_index"][i - 1] if i else 0):z]; j = np.clip(np.searchsorted(t, s) - 1, 0, n and len(t) - 1); j = j[run[j]]; R.append(np.bincount(node[j], minlength=n) / np.maximum(occ, .2))
    return N, D, np.linalg.norm(N[:, None] - N[None], axis=-1), np.array(R).T, d["electrode_location"][d["unit_electrodes"]], float(occ.min())


def mds(A, k=3):
    n = len(A); J = np.eye(n) - 1 / n; w, V = np.linalg.eigh(-.5 * J @ (A ** 2) @ J); o = np.argsort(-w)[:k]; return V[:, o] * np.sqrt(np.maximum(w[o], 0))


def draw(Y, N, near):
    """left-out positions predicted from the embedding; near[i] = bins left out with bin i"""
    Z = np.c_[Y, np.ones(len(Y))]; Pn = np.stack([Z[i] @ np.linalg.lstsq(Z[~near[i]], N[~near[i]], rcond=None)[0] for i in range(len(N))])
    return Pn, float(1 - ((N - Pn) ** 2).sum() / ((N - N.mean(0)) ** 2).sum())


def match(Ra, Rb, keys, mirror, starts=50):
    from scipy.optimize import quadratic_assignment
    def scale(R): iu = np.triu_indices(len(R), 1); q = np.zeros_like(R); q[iu] = BM.rank(R[iu]) / len(iu[0]); return q + q.T
    a, b = scale(Ra), scale(Rb); best = max((quadratic_assignment(a, b, method="faq", options=dict(maximize=True, P0="randomized", rng=np.random.default_rng(s))) for s in range(starts)), key=lambda o: o.fun).col_ind
    mi = np.array([keys.index(mirror(k)) if mirror(k) in keys else -1 for k in keys]); sc = lambda p: max((p == np.arange(len(p))).mean(), (p == mi).mean()); g = np.random.default_rng(0)
    return float(sc(best)), float(np.mean([sc(g.permutation(len(best))[best]) for _ in range(1000)]))


# ---------------- one subject ----------------
def one(S, rep, sent, fine=None):
    eps, meta = BM.subject_states(S, rep); ok = np.array([m["neural"] is not None for m in meta]); X = np.concatenate(eps)[ok]; mt = [m for m, o in zip(meta, ok) if o]; rat = S["species"] == "rat"
    trial = np.array([m["trial"] for m in mt]); cells = np.array([m["key"][0] * 10 + m["key"][1] for m in mt]); keys = sorted({k[0] * 10 + k[1] for k in BM.keys_of(meta)}); Y = np.stack([m["neural"] for m in mt])
    if len(keys) < BM.MINK: return None
    brains = {g: np.sqrt(Y[:, (S["region"] == g) & (Y.mean(0) > .1)]) for g in ("CA1", "PFC")} if rat else {"hippocampus": Y}
    brains = {g: A / (A.std(0) + 1e-9) for g, A in brains.items() if A.shape[1] >= 5}
    K = np.stack([B7.kern(c, B8.cfgs()["none"]["sigma"]) for c in range(100)]); pm = X[:, 150:250] @ K
    fixed = {"camera": X[:, :144], "place map": pm}; res = dict(species=S["species"], id=S["id"], n_steps=len(X), n_cells=len(keys), keys=keys, units={g: A.shape[1] for g, A in brains.items()}, rho={}, ceiling={}, read={}, match={}, emb={})
    NR = {g: rdm(A, cells, keys) for g, A in brains.items()}; MR = {n: [rdm(A, cells, keys)] for n, A in fixed.items()}; feats = {}
    for n, (kind, prior) in NETS.items():
        MR[n] = []
        for s in SEEDS:
            h, kc = layer(kind, prior, s, X); A = h if kc is None else kc; MR[n].append(rdm(A, cells, keys))
            if s == SEEDS[0]: feats[n] = A; hb = h if kc is not None else None
            if s == SEEDS[0] and kc is not None: h0 = h
    for g, A in brains.items():
        r = rho(rdm(A, cells, keys, 0, trial), rdm(A, cells, keys, 1, trial)); res["ceiling"][g] = 2 * r / (1 + r); res["rho"][g] = {n: [rho(NR[g], R) for R in L] for n, L in MR.items()}
    heading = np.array([BM.NB.index(m["view"][2:]) for m in mt]); row, col = cells // 10, cells % 10
    if rat:
        ends = [(t["steps"][0][0][1], t["steps"][-1][0][1]) for t in S["trials"]]; turn = np.array([int(ends[i][1] == 6) if ends[i][0] == 4 and ends[i][1] in (2, 6) else -1 for i in trial])
        arm = np.where(row == 6, 3, np.where(col == 2, 0, np.where(col == 4, 1, 2))); lab = dict(arm=arm, heading=heading, well=(row <= 2).astype(int), turn=np.where(arm == 1, turn, -1))
        V, D = goal_map(S, eps, meta); feats = {"circuit": np.concatenate([h0, feats["Kenyon cells"], pm, V[ok], D[ok]], 1), **{k: v for k, v in feats.items() if k != "Kenyon cells"}}
        for g, R in NR.items(): res["match"][g] = {n: [match(R, q, keys, lambda k: k // 10 * 10 + 8 - k % 10) for q in L[:QSEEDS]] for n, L in MR.items()}
    else: lab = dict(heading=heading, **{"west-east": (col > np.median(col)).astype(int), "north-south": (row > np.median(row)).astype(int)}); feats = {"place map": pm}
    for n, A in {**brains, **feats, "camera": X[:, :144]}.items(): res["read"][n], sh = read(A, lab, trial, sent); res.setdefault("shown", {})[n] = {a: z.tolist() for a, z in sh.items()}
    res["truth"] = {a: z.tolist() for a, z in lab.items()}; res["steps"] = dict(trial=trial.tolist(), cell=cells.tolist())
    xy = np.array([(k % 10, -(k // 10)) for k in keys], float); loo = np.eye(len(keys), dtype=bool)
    for n, R in {**NR, **{n: L[0] for n, L in MR.items()}}.items(): pn, r2 = draw(mds(R), xy, loo); res["emb"][n] = dict(xy=pn.round(4).tolist(), r2=r2)
    res["emb_seeds"] = {n: [draw(mds(R), xy, loo)[1] for R in L] for n, L in MR.items()}; res["nrdm"] = {g: R.round(5).tolist() for g, R in NR.items()}
    if fine is not None:
        N, Dp, E, R, reg, occ = track(fine); near = Dp <= 2.2 * np.median(np.sort(Dp, 1)[:, 1]); res["fine"] = dict(N=N.tolist(), min_occ_s=occ); g0 = np.random.default_rng(0)
        for g in ("CA1", "PFC"):
            k = (reg == g) & (R.max(0) > 1)
            if k.sum() < 5: continue
            Z = np.sqrt(R[:, k]); Z = Z / Z.max(0); Z = Z - Z.mean(1, keepdims=True); Z /= np.linalg.norm(Z, axis=1, keepdims=True); A = 1 - Z @ Z.T; W = mds(A); pn, r2 = draw(W, N, near)
            res["fine"][g] = dict(units=int(k.sum()), xy=pn.tolist(), r2=r2, null=float(np.mean([draw(W[g0.permutation(len(W))], N, near)[1] for _ in range(200)])), straight=rho(A, E), path=rho(A, Dp))
    return res


def rat_files(): return sorted(RAT.glob("*.npz"))


def sentences(): return {a: TF.normalize((e := P.embed(t, JEPA, DEV)) - e.mean(0), dim=1) for a, t in SENT.items()}


def subjects(species, only=None):
    if species == "human": return [(s, None) for s in BM.humans()]
    fs = [f for f in rat_files() if only is None or f.stem.startswith(only)]; BM.RAT = type("R", (), {"glob": lambda self, p: fs})(); return list(zip(BM.rats(), fs))


def check():
    """development rat only"""
    (S, f), = subjects("rat", DEVRAT); r = one(S, BM.Replayer([S["maze"]]), sentences(), f); OUT.mkdir(parents=True, exist_ok=True); (OUT / "dev_ER1.json").write_text(json.dumps(r)); show(r)


def show(r):
    print(r["id"], r["units"], "cells", r["n_cells"], flush=True)
    for g, d in r["rho"].items(): print(" rho", g, "ceil", round(r["ceiling"][g], 2), {n: round(float(np.mean(v)), 2) for n, v in d.items()})
    for n, d in r["read"].items(): print("  read", n, {a: round(v * 100) for a, v in d.items()})
    for g, d in r["match"].items(): print("  match", g, {n: [round(float(x) * 100) for x in np.mean(v, 0)] for n, v in d.items()})
    if "fine" in r: print("  fine", {g: {k: round(v, 2) for k, v in d.items() if k != "xy"} for g, d in r["fine"].items() if g in ("CA1", "PFC")}, flush=True)


def prereg():
    assert not PROTOCOL.exists() and (OUT / "dev_ER1.json").exists()
    PROTOCOL.write_text(json.dumps(dict(registered_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), script_sha256=sha(__file__), protocol=__doc__, development=dict(rat=DEVRAT, record_sha256=sha(OUT / "dev_ER1.json")),
        inputs={str(p.relative_to(ROOT.parent)): sha(p) for p in (*rat_files(), Path(BM.__file__), Path(B7.__file__), Path(B8.__file__), Path(P.__file__))}), indent=1) + "\n"); print(sha(PROTOCOL))


def run():
    p = json.loads(PROTOCOL.read_text()); assert p["script_sha256"] == sha(__file__) and os.environ.get("CUDA_VISIBLE_DEVICES") == "1"; sent = sentences()
    for species in ("rat", "human"):
        subs = subjects(species); seen = {}; mazes = list({S["maze"]["configuration"]: S["maze"] for S, _ in subs}.values()); rep = BM.Replayer(mazes)
        for i, (S, f) in enumerate(subs):
            if species == "rat" and f.stem.startswith(DEVRAT): continue
            o = OUT / "subjects" / f"{species}_{i:02d}.json"
            if o.exists(): continue
            r = one(S, rep, sent, f)
            if r is None: print(species, S["id"], "excluded, too few cells", flush=True); continue
            o.parent.mkdir(exist_ok=True); o.write_text(json.dumps(r)); show(r)
    print("done", flush=True)


def ci(v):
    from scipy.stats import t
    v = np.asarray(v, float); h = t.ppf(.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)); return dict(mean=float(v.mean()), lo=float(v.mean() - h), hi=float(v.mean() + h), n=len(v), each=[round(float(x), 4) for x in v])


def analyse():
    rs = [json.loads(f.read_text()) for f in sorted((OUT / "subjects").glob("*.json"))]; by = collections.defaultdict(list); [by[(r["species"], r["id"])].append(r) for r in rs]; out = {}
    def over(sp, f): return [float(np.mean([f(r) for r in L])) for (s, _), L in by.items() if s == sp]
    for sp, gs in (("rat", ("CA1", "PFC")), ("human", ("hippocampus",))):
        for g in gs:
            out[f"{g}/ceiling"] = ci(over(sp, lambda r: r["ceiling"][g])); names = rs[0]["rho"]["CA1"].keys()
            for n in names: out[f"{g}/rho/{n}"] = ci(over(sp, lambda r: np.mean(r["rho"][g][n])))
            for n in names: out[f"{g}/map-minus/{n}"] = ci(over(sp, lambda r: np.mean(r["rho"][g]["place map"]) - np.mean(r["rho"][g][n])))
        L = [r for r in rs if r["species"] == sp]
        for n in L[0]["read"]:
            for a in L[0]["read"][n]: out[f"{sp}/read/{n}/{a}"] = ci(over(sp, lambda r: r["read"][n][a] * 100))
        for n in L[0]["emb_seeds"]: out[f"{sp}/draw17/{n}"] = ci(over(sp, lambda r: np.mean(r["emb_seeds"][n])))
        for g in gs: out[f"{sp}/draw17/{g}"] = ci(over(sp, lambda r: r["emb"][g]["r2"]))
    out["CA1/untrained-minus-human"] = ci(over("rat", lambda r: np.mean(r["rho"]["CA1"]["untrained"]) - np.mean(r["rho"]["CA1"]["human-trained"])))
    for g in ("CA1", "PFC"):
        out[f"fine/{g}/r2"] = ci(over("rat", lambda r: r["fine"][g]["r2"])); out[f"fine/{g}/r2-null"] = ci(over("rat", lambda r: r["fine"][g]["r2"] - r["fine"][g]["null"])); out[f"fine/{g}/straight-path"] = ci(over("rat", lambda r: r["fine"][g]["straight"] - r["fine"][g]["path"]))
        for n in rs[0]["match"]["CA1"]: out[f"match/{g}/{n}"] = ci(over("rat", lambda r: 100 * np.mean([x[0] - x[1] for x in r["match"][g][n]])))
    R = [r for r in rs if r["species"] == "rat"]; pair = collections.defaultdict(list); hit = collections.defaultdict(list)
    for i, a in enumerate(R):
        for j, b in enumerate(R):
            if a["id"] == b["id"]: continue
            ks = [k for k in a["keys"] if k in b["keys"]]; sub = lambda r: np.array(r["nrdm"]["CA1"])[np.ix_(*[[r["keys"].index(k) for k in ks]] * 2)]; m, c = match(sub(a), sub(b), ks, lambda k: k // 10 * 10 + 8 - k % 10)
            pair[a["id"]].append(100 * (m - c)); hit[a["id"]].append(100 * m)
    out["match/CA1/another rat"] = ci([np.mean(v) for v in pair.values()]); out["match/CA1/another rat, %"] = ci([np.mean(v) for v in hit.values()]); c = out; gt = lambda k, x=0: c[k]["lo"] > x
    out["verdicts"] = dict(P1=gt("CA1/map-minus/Kenyon cells"), P2=gt("rat/read/CA1/turn", 50) and 45 < c["rat/read/circuit/turn"]["lo"] and c["rat/read/circuit/turn"]["hi"] < 55,
        P3=gt("rat/read/CA1/arm", 25) and gt("rat/read/CA1/heading", 25) and gt("rat/read/CA1/well", 50), P4=gt("fine/CA1/r2") and gt("fine/CA1/r2-null"), P5=gt("fine/CA1/straight-path"),
        P6=gt("match/CA1/another rat"), P7=gt("hippocampus/map-minus/Kenyon cells"), P8=gt("CA1/untrained-minus-human"))
    out["protocol_sha256"] = sha(PROTOCOL); (OUT / "analysis.json").write_text(json.dumps(out, indent=1) + "\n")
    for k, v in out.items(): print(k, f"{v['mean']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}] n={v['n']}" if isinstance(v, dict) and "mean" in v else v)


if __name__ == "__main__": dict(check=check, prereg=prereg, run=run, analyse=analyse)[sys.argv[1]]()
