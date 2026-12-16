"""GPU twin of the page simulator (site/js/sim.js + platonic.js agents), batched over episodes, for causal studies.
Camera features come from the page's own renderer (tools/twin_export.mjs frames.f32); belief, networks, Kenyon code and the
goal map are ported line by line. Gate: `python tools/twin.py parity TWIN_DIR` must replay the page's traces exactly.
Hooks (interventions): hidden(h) -> h, drive scale kappa, goal map G override, history reset each step.
"""
import json, sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]; DATA = ROOT / "site/data"
MOVES = torch.tensor([[1, 0], [-1, 0], [0, 1], [0, -1]])
AGENTS = ["bl8@human_bc", "human_bc", "rat_bc", "ppo@cold_ppo"]


def f32(t): return t.float().double()                                                   # JS Float32Array store


class World:
    def __init__(self, twin_dir, dev="cuda"):
        self.dev = dev; E = json.loads((DATA / "env.json").read_text()); self.E = E
        self.rooms = E["rooms"]; self.cfg_index = {r["configuration"]: i for i, r in enumerate(self.rooms)}
        self.frames = torch.from_numpy(np.fromfile(Path(twin_dir) / "frames.f32", "<f4").reshape(len(self.rooms), 100, 4, 3, 144)).to(dev)
        self.walk = torch.tensor([r["walkable"] for r in self.rooms], dtype=torch.bool, device=dev).reshape(len(self.rooms), 100)
        self.atlas = torch.tensor(E["atlas"], dtype=torch.float64, device=dev).reshape(100, 4, 64); self.s2 = 2 * E["sigma"] ** 2
        self.coord = torch.tensor(E["coord"], dtype=torch.float64, device=dev); self.T = E["max_decisions"]
        r, c = torch.arange(100) // 10, torch.arange(100) % 10; nxt = []
        for dr, dc in MOVES.tolist():
            r2, c2 = r + dr, c + dc; ok = (r2 >= 0) & (r2 < 10) & (c2 >= 0) & (c2 < 10); nxt.append(torch.where(ok, r2 * 10 + c2, torch.arange(100)))
        self.NXT = torch.stack(nxt, 1).to(dev); self.OPEN0 = (self.NXT != torch.arange(100, device=dev)[:, None])     # [100, 4]


def inward(pos):
    dr, dc = 4.5 - pos[:, 0], 4.5 - pos[:, 1]
    return torch.where(dr.abs() >= dc.abs(), torch.where(dr >= 0, 0, 1), torch.where(dc >= 0, 2, 3))


class Agent:
    """One agent of the page (key as in platonic.js AGENTS) for one seed."""
    def __init__(self, key, seed, dev="cuda"):
        self.key, self.seed, self.dev = key, seed, dev; kind, base = key.split("@") if "@" in key else (None, key)
        f = DATA / (f"learned/ppo_{base}_{seed}.bin" if kind == "ppo" else f"models/{base}_{seed}.bin")
        a = torch.from_numpy(np.fromfile(f, "<f4")).double().to(dev); o = 0
        def take(n, shape):
            nonlocal o; t = a[o:o + n].reshape(shape); o += n; return t
        self.W1, self.b1, self.W2, self.b2 = take(64 * 252, (64, 252)), take(64, (64,)), take(64 * 64, (64, 64)), take(64, (64,))
        self.Wp, self.bp, self.Wv, self.bv = take(256, (4, 64)), take(4, (4,)), take(64, (64,)), take(1, (1,))
        self.bio = kind == "bl8"
        if self.bio:
            C = json.loads((DATA / "circuits.json").read_text()); self.cfg = C["configs"]["bl8"]; K, cc = self.cfg["K"], self.cfg["c"]
            kb = (DATA / f"kc/{seed}.bin").read_bytes()
            self.idx = torch.from_numpy(np.frombuffer(kb, "<i4", K * cc).reshape(K, cc).astype(np.int64)).to(dev)
            self.w = torch.from_numpy(np.frombuffer(kb, "<f4", K * cc, K * cc * 4).reshape(K, cc).copy()).double().to(dev)
            self.k = max(1, round(self.cfg["f"] * K)); self.K = K
            lw = torch.from_numpy(np.fromfile(DATA / f"learned/bl8_{base}_{seed}.bin", "<f4")).double().to(dev)
            R = lw[:4 * 2148].reshape(4, 2148); self.Wa, self.Wb, self.G = R[:, :2048], R[:, 2048:], lw[8592:8692]

    def body(self, x):
        h1 = f32(torch.tanh(x @ self.W1.T + self.b1)); return h1, f32(torch.tanh(h1 @ self.W2.T + self.b2))

    def code(self, h):
        pre = (h[:, self.idx] * self.w).sum(-1); thr = pre.sort(1).values[:, self.K - self.k:self.K - self.k + 1]
        m = (pre >= thr) & (pre > 0); m &= m.cumsum(1) <= self.k
        n = ((pre * m) ** 2).sum(1, keepdim=True).sqrt() + 1e-6; return pre * m / n


class Hippo:
    def __init__(self, A, W, B, G=None):
        c = A.cfg; self.k, self.sig, self.gam, self.thr, self.stp, self.ior = c["kappa"], c["sigma"], c["gamma_h"], c["thr"], c["stp"], c["ior"]
        self.W = W; self.G = (A.G if G is None else G).expand(B, 100).clone()
        self.open = W.OPEN0.expand(B, 100, 4).clone(); self.Ge = self.G.clone(); self.v = self.wave(self.open, self.Ge); self.D = torch.zeros(B, 4, dtype=torch.float64, device=W.dev); self.prev = None
        rr, cc = torch.arange(100, device=W.dev) // 10, torch.arange(100, device=W.dev) % 10
        self.KER = torch.exp(-((rr[:, None] - rr[None]) ** 2 + (cc[:, None] - cc[None]) ** 2) / (2 * self.sig ** 2)).double()      # [centre, x]

    def wave(self, open_, Ge):
        v = Ge.clone(); live = Ge.max(1).values > 0
        for _ in range(100):
            nb = torch.where(open_, v[:, self.W.NXT.reshape(-1)].reshape(-1, 100, 4), torch.zeros((), dtype=v.dtype, device=v.device)).amax(2).clamp_min(0)
            nv = torch.maximum(Ge, self.gam * nb); nv = torch.where(live[:, None], nv, Ge)
            if torch.equal(nv, v): break
            v = nv
        return v

    def drive(self, x):
        same = (x == self.prev).all(1) if self.prev is not None else torch.zeros(len(x), dtype=torch.bool, device=x.device)
        b = x[:, 150:250].double(); c = b.argmax(1); start = x[:, 146:150].sum(1) == 0; ch = torch.zeros_like(start)
        if start.any():
            self.open[start] = self.W.OPEN0; self.Ge[start] = self.G[start]; self.v[start] = self.wave(self.open[start], self.Ge[start])
        go = ~start & ~same; ar = torch.arange(len(x), device=x.device)
        if self.stp:
            a = x[:, 146:150].argmax(1); hit = go & (x[:, 144] > .5) & self.open[ar, c, a]
            self.open[ar[hit], c[hit], a[hit]] = False; ch |= hit
        if self.ior:
            mx = self.Ge.max(1).values; dip = go & (mx > 0) & (self.Ge[ar, c] > self.thr * mx)
            self.Ge = torch.where(dip[:, None], self.Ge * (1 - self.KER[c]), self.Ge); ch |= dip
        if ch.any(): self.v[ch] = self.wave(self.open[ch], self.Ge[ch])
        q = torch.where(self.open, self.v[:, self.W.NXT.reshape(-1)].reshape(-1, 100, 4), self.v[:, :, None])       # [B, y, a]
        q = (b[:, :, None] * q).sum(1); qm = q.max(1, keepdim=True).values
        D = torch.clamp(torch.log(q.clamp_min(1e-12) / qm) / -np.log(self.gam), min=-10.)
        D = torch.where((self.v.max(1).values > 0)[:, None], D, torch.zeros_like(D))
        self.D = torch.where(same[:, None], self.D, D); self.prev = x.clone(); return self.D


def run(W, A, eps, policy="sample", gen=None, forced=None, hooks=None, record=False):
    """Episodes eps: list of dict(cfg, goal [r, c], spawn [r, c], rot). Returns per-episode outcomes (and per-step records).
    policy: "sample" (softmax at tau 1, as the page) | "greedy"; forced: [B, T] actions (teacher forcing, -1 = ended).
    hooks: dict(hidden=f(h, x, ctx) -> h, kappa=float, G=[B, 100] tensor, amnesia=bool: belief and goal-map episode state reset every step)."""
    hooks = hooks or {}; dev = W.dev; B = len(eps); ar = torch.arange(B, device=dev)
    room = torch.tensor([W.cfg_index[e["cfg"]] for e in eps], device=dev); rot = torch.tensor([e["rot"] for e in eps], device=dev)
    pos = torch.tensor([e["spawn"] for e in eps], device=dev); goal = torch.tensor([e["goal"] for e in eps], device=dev)
    head = inward(pos); last = torch.full((B,), -1, device=dev); contact = torch.zeros(B, dtype=torch.bool, device=dev)
    logp = torch.full((B, 100), -np.log(100), dtype=torch.float64, device=dev); done = torch.zeros(B, dtype=torch.bool, device=dev)
    succ = torch.zeros(B, dtype=torch.bool, device=dev); steps = torch.zeros(B, dtype=torch.long, device=dev); bumps = torch.zeros(B, dtype=torch.long, device=dev)
    hp = Hippo(A, W, B, hooks.get("G")) if A.bio else None; recs = []
    path = [pos.clone()]
    for t in range(W.T):
        cell = pos[:, 0] * 10 + pos[:, 1]; feat = W.frames[room, cell, head, rot].double(); cue = feat[:, :64]
        # belief (Belief.observe): shift by the move unless it bumped, then the likelihood of the cue
        act = last >= 0; bact = act                                               # bact: the belief sees the move (not under amnesia)
        if hooks.get("amnesia"): logp = torch.full_like(logp, -np.log(100)); bact = torch.zeros_like(act)
        mv = bact & ~contact
        if mv.any():
            nl = torch.full_like(logp, -np.inf); src = torch.arange(100, device=dev)
            for a in range(4):
                rows = mv & (last == a)
                if rows.any():
                    tgt = W.NXT[:, a]; ok = tgt != src; nl[rows.nonzero()[:, :1], tgt[ok][None]] = logp[rows][:, src[ok]]
            logp = torch.where(mv[:, None], nl, logp)
        e = ((W.atlas[None] - cue[:, None, None]) ** 2).sum(-1); ll = -e / 64 / W.s2                     # [B, 100, 4]
        lnull = torch.logsumexp(ll, 2) - np.log(4); lact = ll.gather(2, last.clamp_min(0)[:, None, None].expand(B, 100, 1))[:, :, 0]
        lp = logp + torch.where(bact[:, None], lact, lnull); logp = torch.where(done[:, None], logp, lp - torch.logsumexp(lp, 1, keepdim=True))   # finished rows frozen
        p32 = f32(logp.exp()); x = torch.zeros(B, 252, dtype=torch.float64, device=dev)
        x[:, :144] = feat; x[:, 144] = contact.double(); x[ar[act], 146 + last[act]] = 1; x[:, 150:250] = p32; x[:, 250:252] = f32(p32 @ W.coord)
        if hooks.get("amnesia") and hp is not None: x_h = x.clone(); x_h[:, 146:150] = 0
        else: x_h = x
        h1, h = A.body(x)
        if "hidden" in hooks: h = hooks["hidden"](h, x, dict(pos=pos, head=head, room=room, t=t))
        lg = h @ A.Wp.T + A.bp; z = None
        if A.bio:
            z = A.code(h); lg = lg + z @ A.Wa.T + x[:, 150:250] @ A.Wb.T * A.cfg["g"]
            Dd = hp.drive(x_h); lg = lg + hooks.get("kappa", hp.k) * Dd
        assert torch.isfinite(lg[~done]).all(), "non-finite logits in a live episode"
        lg = torch.where(done[:, None], torch.zeros_like(lg), lg)
        if forced is not None: a = forced[:, t].clamp_min(0)
        elif policy == "greedy": a = lg.argmax(1)
        else: a = torch.multinomial(torch.softmax(lg, 1), 1, generator=gen)[:, 0]
        if record: recs.append(dict(x=x, h1=h1, h=h, lg=lg, a=a, z=z, D=(hp.D.clone() if hp else None), Ge=(hp.Ge.clone() if hp else None), live=~done, pos=pos.clone(), head=head.clone()))
        q = pos + MOVES.to(dev)[a]; inb = (q >= 0).all(1) & (q < 10).all(1)
        ok = inb & W.walk[room, (q[:, 0].clamp(0, 9) * 10 + q[:, 1].clamp(0, 9))]
        live = ~done; pos = torch.where((ok & live)[:, None], q, pos); contact = torch.where(live, ~ok, contact); head = torch.where(live, a, head); last = torch.where(live, a, last)
        bumps += (live & ~ok).long(); steps += live.long(); s = live & (pos == goal).all(1); succ |= s; done |= s
        if forced is not None and t + 1 < forced.shape[1]: done |= forced[:, t + 1] < 0
        path.append(pos.clone())
        if done.all(): break
    return dict(success=succ, steps=steps, bumps=bumps, recs=recs, path=torch.stack(path, 1))


def parity(twin_dir):
    W = World(twin_dir); worst = {}
    for key in AGENTS:
        for seed in (1000, 1001, 1002, 1003, 1004):
            eps = json.loads((Path(twin_dir) / f"trace_{key.replace('@', '-')}_{seed}.json").read_text()); A = Agent(key, seed)
            T = max(len(e["steps"]) for e in eps); forced = torch.full((len(eps), T), -1, device=W.dev)
            for i, e in enumerate(eps): forced[i, :len(e["steps"])] = torch.tensor([s["a"] for s in e["steps"]])
            out = run(W, A, [dict(cfg=e["cfg"], goal=e["goal"], spawn=e["spawn"], rot=e["rot"]) for e in eps], forced=forced, record=True)
            dx = dl = dd = 0.
            for i, e in enumerate(eps):
                for t, s in enumerate(e["steps"]):
                    r = out["recs"][t]; dx = max(dx, (r["x"][i].cpu() - torch.tensor(s["x"], dtype=torch.float64)).abs().max().item())
                    dl = max(dl, (r["lg"][i].cpu() - torch.tensor(s["lg"], dtype=torch.float64)).abs().max().item())
                    if s["D"] is not None: dd = max(dd, (r["D"][i].cpu() - torch.tensor(s["D"], dtype=torch.float64)).abs().max().item())
            worst[f"{key}_{seed}"] = (dx, dl, dd); print(f"{key}_{seed}: max |dx| {dx:.2e}  |dlogit| {dl:.2e}  |dDrive| {dd:.2e}  ({sum(len(e['steps']) for e in eps)} steps)")
    ok = all(v[0] < 1e-5 and v[1] < 1e-4 and v[2] < 1e-6 for v in worst.values()); print("twin parity ok" if ok else "TWIN PARITY FAIL"); return ok


if __name__ == "__main__" and sys.argv[1] == "parity":
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1, "GPU 1 only: CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1"
    sys.exit(0 if parity(sys.argv[2]) else 1)
