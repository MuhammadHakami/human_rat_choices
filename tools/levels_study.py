"""Four levels of what the agents know (Recognition, Behavior, Decision, Prediction; after Yang & Liu 2026, arXiv 2612.06379),
tested causally on the page's agents with the GPU twin (tools/twin.py). Pre-registered: embodiome
data/audit/levels_page_20261209/prereg.json. Studies: 1 Platonic readout per level, 2 subspace erasure vs matched-energy random
subspaces, 3 steering toward a counterfactual goal, 4 temporal window (amnesia).
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 python tools/levels_study.py TWIN_DIR JEPA_DIR OUT_DIR
Writes OUT_DIR/results.json and site/data/levels.json (summary + the subspaces the page uses live).
"""
import json, sys
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import twin as TW

SEEDS, REPS, NRAND = (1000, 1001, 1002, 1003, 1004), 8, 20
RANK = {"L1": 1, "L2": 4, "L3": 3, "L4": 3}
MV = ["south", "north", "east", "west"]
def can(bits): n = [MV[a] for a in range(4) if bits >> a & 1]; return "It can go " + (n[0] if len(n) == 1 else ", ".join(n[:-1]) + " and " + n[-1]) + "."
CORP = {"L1": ["The way ahead is open.", "A wall is straight ahead."], "L2": [can(b) for b in range(1, 16)],
        "L3": [f"It moves {m}." for m in MV], "L4": [f"Moving {m} brings it closest to the goal." for m in MV]}


_BFS = {}
def bfs(walk, goal):
    key = (walk.tobytes(), tuple(goal))
    if key in _BFS: return _BFS[key]
    d = np.full(100, 99.); g = goal[0] * 10 + goal[1]; d[g] = 0; q = deque([g])
    while q:
        s = q.popleft()
        for dr, dc in TW.MOVES.tolist():
            r, c = s // 10 + dr, s % 10 + dc
            if 0 <= r < 10 and 0 <= c < 10 and walk[r * 10 + c] and d[r * 10 + c] > d[s] + 1: d[r * 10 + c] = d[s] + 1; q.append(r * 10 + c)
    _BFS[key] = d; return d


class Ctx:
    """Labels of the four levels at every recorded step of one batch of episodes."""
    def __init__(self, W, eps):
        self.W = W; dev = W.dev; self.room = torch.tensor([W.cfg_index[e["cfg"]] for e in eps], device=dev)
        self.dist = torch.tensor(np.stack([bfs(W.walk[W.cfg_index[e["cfg"]]].cpu().numpy(), e["goal"]) for e in eps]), device=dev)

    def nxt(self, pos):                                                        # [B, 4] cell after each move (bump: stay)
        q = pos[:, None] + TW.MOVES.to(pos.device)[None]; inb = (q >= 0).all(2) & (q < 10).all(2)
        cell = q[..., 0].clamp(0, 9) * 10 + q[..., 1].clamp(0, 9); ok = inb & self.W.walk[self.room[:, None], cell]
        return torch.where(ok, cell, (pos[:, 0] * 10 + pos[:, 1])[:, None]), ok

    def labels(self, r):
        n, ok = self.nxt(r["pos"]); d = self.dist.gather(1, n); B = len(n); ar = torch.arange(B, device=n.device)
        return dict(L1=(~ok[ar, r["head"]]).long(), L2=(ok.long() * torch.tensor([1, 2, 4, 8], device=n.device)).sum(1), L3=r["a"], L4=d.argmin(1),
                    short=(d[ar, r["a"]] == d.min(1).values), live=r["live"], into=(r["a"] == r["head"]) & ~ok[ar, r["head"]])


def episodes(W, seed, cfgs, goals=("moved",), reps=REPS, goal_fn=None):
    out = []
    for cfg in cfgs:
        room = W.rooms[W.cfg_index[cfg]]
        for gk in goals:
            for rep in range(reps):
                for rot in range(3):
                    for s in W.E["starts"]:
                        g = goal_fn(room, s, rep, rot) if goal_fn else (room["moved_goal"] if gk == "moved" else room["familiar_goal"])
                        if g is not None: out.append(dict(cfg=cfg, goal=list(g), spawn=list(s), rot=rot))
    return out


def outcomes(out, ctx):
    L = [ctx.labels(r) for r in out["recs"]]; live = torch.stack([l["live"] for l in L]); f = lambda k: torch.stack([l[k] for l in L])
    wall = f("L1").bool() & live
    return dict(success=out["success"].float().mean().item(), bump=(out["bumps"].sum() / out["steps"].sum()).item(),
                into_wall=(f("into") & wall).sum().item() / max(wall.sum().item(), 1), shortest=(f("short") & live).sum().item() / live.sum().item())


def per_ep(out, ctx, n):                                                      # outcomes of n equal blocks of episodes (batched controls)
    B = len(out["success"]) // n; res = []
    for j in range(n):
        sl = slice(j * B, (j + 1) * B); sub = dict(success=out["success"][sl], bumps=out["bumps"][sl], steps=out["steps"][sl],
            recs=[{k: (v[sl] if torch.is_tensor(v) else v) for k, v in r.items()} for r in out["recs"]])
        c = Ctx.__new__(Ctx); c.W, c.room, c.dist = ctx.W, ctx.room[sl], ctx.dist[sl]; res.append(outcomes(sub, c))
    return res


def collect(out, ctx, A):
    """Live steps of a batch: h, the anchor of the Platonic readout, and the level labels."""
    H, X, LB = [], [], {k: [] for k in RANK}
    for r in out["recs"]:
        m = r["live"]; l = ctx.labels(r)
        H.append(r["h"][m])
        X.append(torch.cat([r["h"], r["z"], r["Ge"] / r["Ge"].max(1, keepdim=True).values.clamp_min(1e-12), r["D"]], 1)[m] if A.bio else torch.cat([r["h1"], r["h"]], 1)[m])
        for k in RANK: LB[k].append(l[k][m])
    return torch.cat(H), torch.cat(X), {k: torch.cat(v) for k, v in LB.items()}


def subspaces(H, LB):
    mu = H.mean(0); U = {}
    U["L1"] = F.normalize(H[LB["L1"] == 1].mean(0) - H[LB["L1"] == 0].mean(0), dim=0)[:, None]
    U["L2"] = torch.linalg.qr(torch.stack([H[(LB["L2"] >> b) & 1 == 1].mean(0) - H[(LB["L2"] >> b) & 1 == 0].mean(0) for b in range(4)], 1))[0]
    for k in ("L3", "L4"):
        M = torch.stack([H[LB[k] == c].mean(0) - mu for c in range(4) if (LB[k] == c).sum() > 0]); U[k] = torch.linalg.svd(M, full_matrices=False)[2][:RANK[k]].T
    C = torch.cov((H - mu).T); P16 = torch.linalg.eigh(C)[1][:, -16:]
    m4 = torch.stack([H[LB["L4"] == c].mean(0) if (LB["L4"] == c).sum() > 0 else mu for c in range(4)])
    return mu, U, P16, m4


def readout(Xf, Lf, Xt, Lt, emb, seed):
    """Platonic v2 readout (maps.ridge_map + nearest) per level: accuracy - majority guess on the test steps."""
    out = {}; pool_mu, sd = Xf.mean(0), Xf.std(0); sd = torch.maximum(sd, .1 * sd.mean())
    pk = torch.from_numpy(np.random.default_rng(seed).choice(len(Xf), 100, replace=False)).to(Xf.device)
    Zk = (Xf[pk] - pool_mu) / sd; D = Zk.shape[1]; K = Zk @ Zk.T / D; Ai = torch.linalg.inv(K + torch.trace(K) / 100 * torch.eye(100, dtype=K.dtype, device=K.device))
    u = ((Xt - pool_mu) / sd) @ Zk.T / D @ Ai
    for k, d in emb.items():
        lab = lambda L: L - 1 if k == "L2" else L
        g = (u @ d[lab(Lf[k][pk])] @ d.T).argmax(1); t = lab(Lt[k]); acc = (g == t).double().mean().item()
        out[k] = dict(acc=acc, chance=(torch.bincount(t).max() / len(t)).item())
    return out


def main():
    twin_dir, jepa, outdir = map(Path, sys.argv[1:4]); assert torch.cuda.device_count() == 1, "GPU 1 only"
    W = TW.World(twin_dir); dev = W.dev; outdir.mkdir(parents=True, exist_ok=True)
    from build_site_platonic import embed
    emb = {k: F.normalize((e := embed(t, str(jepa), dev)) - e.mean(0), dim=1) for k, t in CORP.items()}
    R, ship = {}, {}
    for key in TW.AGENTS:
        for seed in SEEDS:
            A = TW.Agent(key, seed); g = lambda k: torch.Generator(device=dev).manual_seed(seed * 100 + k)
            tr, te = 100 + 2 * (seed % 8), 101 + 2 * (seed % 8)
            fe = episodes(W, seed, [tr], ("moved", "familiar"), reps=4); fo = TW.run(W, A, fe, gen=g(1), record=True); fc = Ctx(W, fe)
            H, Xf, Lf = collect(fo, fc, A); mu, U, P16, m4 = subspaces(H, Lf)
            ee = episodes(W, seed, [te]); ec = Ctx(W, ee); clean = TW.run(W, A, ee, gen=g(2), record=True); base = outcomes(clean, ec)
            _, Xt, Lt = collect(clean, ec, A); r = dict(clean=base, readout=readout(Xf, Lf, Xt, Lt, emb, seed), erase={}, rand={})
            # Study 2: erasure, target and 20 matched-energy random subspaces (batched: one random subspace per block of episodes)
            E_ = lambda Q: (((H - mu) @ Q) ** 2).sum(1).mean()
            for k, Q in U.items():
                r["erase"][k] = outcomes(TW.run(W, A, ee, gen=g(3), record=True, hooks=dict(hidden=lambda h, x, c, Q=Q: h - ((h - mu) @ Q) @ Q.T)), ec)
                gr = torch.Generator(device=dev).manual_seed(seed * 7 + RANK[k] * 31 + len(k))
                Rs = torch.stack([torch.linalg.qr(P16 @ torch.randn(16, RANK[k], generator=gr, device=dev, dtype=torch.float64))[0] for _ in range(NRAND)])
                sc = torch.stack([(E_(Q) / E_(Rq)).sqrt() for Rq in Rs]); Rb = Rs.repeat_interleave(len(ee), 0); sb = sc.repeat_interleave(len(ee))
                eb = ee * NRAND; cb = Ctx(W, eb)
                hook = lambda h, x, c: h - sb[:, None] * torch.einsum("br,bdr->bd", torch.einsum("bd,bdr->br", h - mu, Rb), Rb)
                res = per_ep(TW.run(W, A, eb, gen=g(4), record=True, hooks=dict(hidden=hook)), cb, NRAND)
                r["rand"][k] = {m: float(np.mean([x[m] for x in res])) for m in res[0]}
            if A.bio: r["erase"]["memory_off"] = outcomes(TW.run(W, A, ee, gen=g(3), record=True, hooks=dict(kappa=0.)), ec)
            # Study 3: steering toward a counterfactual goal g'
            rng = np.random.default_rng(seed); walk = lambda room: np.array(room["walkable"]).ravel().astype(bool)
            def gfn(room, s, rep, rot):
                ds, dg = bfs(walk(room), s), bfs(walk(room), room["moved_goal"]); ok = np.where(walk(room) & (ds >= 5) & (ds < 99) & (dg >= 5))[0]
                if not len(ok): return None
                c = int(rng.choice(ok)); return [c // 10, c % 10]
            ge = episodes(W, seed, [te], goal_fn=gfn); gc = Ctx(W, ge); st = {"natural": outcomes(TW.run(W, A, ge, gen=g(5), record=True), gc)["success"]}
            alpha = 2 * (H - mu).norm(dim=1).mean()
            def steer(vecs):
                def hk(h, x, c):
                    n, _ = gc.nxt(c["pos"]); a = gc.dist.gather(1, n).argmin(1); return h + vecs[a]
                return hk
            v4 = F.normalize(m4 - mu, dim=1) * alpha; st["steer_L4"] = outcomes(TW.run(W, A, ge, gen=g(6), record=True, hooks=dict(hidden=steer(v4))), gc)["success"]
            gr = torch.Generator(device=dev).manual_seed(seed + 99); ctl = []
            for _ in range(10):
                vr = F.normalize((P16 @ torch.randn(16, 4, generator=gr, device=dev, dtype=torch.float64)).T, dim=1) * alpha
                ctl.append(outcomes(TW.run(W, A, ge, gen=g(6), record=True, hooks=dict(hidden=steer(vr))), gc)["success"])
            st["steer_random"] = float(np.mean(ctl))
            if A.bio:
                KER = TW.Hippo(A, W, 1).KER; Gp = KER[torch.tensor([e["goal"][0] * 10 + e["goal"][1] for e in ge], device=dev)] * A.G.max()
                st["memory_edit"] = outcomes(TW.run(W, A, ge, gen=g(5), record=True, hooks=dict(G=Gp)), gc)["success"]
            r["steer"] = st
            # Study 4: temporal window (amnesia), closed loop; L3 open loop on the clean states
            am = TW.run(W, A, ee, gen=g(2), record=True, hooks=dict(amnesia=True)); r["amnesia"] = outcomes(am, ec)
            agree, n = 0, 0
            for rr in clean["recs"]:
                m = rr["live"]; x = rr["x"][m].clone(); e = ((W.atlas[None] - x[:, None, None, :64]) ** 2).sum(-1); lp = torch.logsumexp(-e / 64 / W.s2, 2)
                p = TW.f32(torch.softmax(lp, 1)); x[:, 150:250] = p; x[:, 250:252] = TW.f32(p @ W.coord); h1, h = A.body(x); lg = h @ A.Wp.T + A.bp
                if A.bio:
                    xh = x.clone(); xh[:, 146:150] = 0; lg = lg + A.code(h) @ A.Wa.T + x[:, 150:250] @ A.Wb.T * A.cfg["g"] + A.cfg["kappa"] * TW.Hippo(A, W, len(x)).drive(xh)
                agree += (lg.argmax(1) == rr["lg"][m].argmax(1)).sum().item(); n += m.sum().item()
            r["amnesia"]["L3_agree"] = agree / n; R[f"{key}_{seed}"] = r
            ship[f"{key}_{seed}"] = dict(mu=mu.float().cpu().numpy().round(6).tolist(), U={k: Q.float().cpu().numpy().round(6).tolist() for k, Q in U.items()})
            print(key, seed, json.dumps({"clean": {k: round(v, 3) for k, v in base.items()}, "steer": {k: round(v, 3) for k, v in st.items()}}), flush=True)
    (outdir / "results.json").write_text(json.dumps(R) + "\n")
    (TW.DATA / "levels_subspaces.json").write_text(json.dumps(ship) + "\n"); print("done")


if __name__ == "__main__":
    main()
