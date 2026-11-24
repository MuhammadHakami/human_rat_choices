"""Mechanisms from recent biologically plausible work, added one at a time to the mushroom-body habit circuit (Claude, GPU 1;
author 2026-11-23: "test the suggestions and the interesting spiking/dendrite/multi-synaptic papers").
DEVELOPMENT ONLY: development rooms, seeds 1000-1009, 3 priors, penalty 0.10. No fresh-room outcome is produced here.
Base = the registered first-fix circuit (v4n_wall_circuit_fix_claude_20261120, fix_none), the habit circuit that fails in
never-seen rooms. Each variant changes only how the Kenyon-cell code is formed; learning rule and budgets are the base's.
  base    unchanged
  spike   one spike per active cell: binary sparse code (rank and rate dropped); events per decision = active cells x 5 synapses
  dend    active dendrites (Iyer et al. 2022, eq. 5): each cell has S dendritic segments reading a context vector; the cell's
          feed-forward drive is multiplied by sigmoid(beta * max_j u_j . c) before the winner-take-all. ADAPTATION: context =
          the agent's own place belief (room-invariant), segment weights fixed random (the paper trains them by backprop)
  multi   multi-synaptic connections gated by local synaptic activity (after Li et al., ICLR 2026, abstract-level ADAPTATION,
          full text not read): K/n cells each make n synapses per target, synapse s transmits relu(z - theta_s * max z), so
          strong and weak activity recruit different synapses; the number of plastic weights is unchanged
  dll     Dendritic Localized Learning (Lv et al., ICML 2025; official code read: FC_layer.DLL_FCLayer): the hidden -> Kenyon
          wiring P, fixed and random in the base, learns from a local error delivered by SEPARATE learned feedback weights
          Theta (no weight transport): e_out = delta (onehot(a) - p); e_kc = (e_out Theta^T) on the active cells;
          dP = eta_P h^T e_kc on existing synapses; dTheta = eta_P / 10 e_kc^T e_out (the repository's rule and 1/10 ratio).
          ADAPTATION: the error is the circuit's reward-prediction error (no labels), no Adam, no eligibility trace
  python scripts/v4n_bio_mechanisms_claude_20261123.py run VARIANT [VARIANT ...] | show
"""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4n_wall_circuit_fix_claude_20261120 as F

W2, B, M, KEYS = F.W2, F.B, F.M, F.KEYS
OUT = M.ROOT / "data/audit/v4n_bio_mechanisms_20261123"; SEEDS = tuple(range(1000, 1010)); DOSE = "c010"
BASE = F.CONFIGS["fix_none"]; KC0, BUILD0 = B.KC, B.build; PLACE = {}
VARIANTS = {"base": {}, "spike": dict(mech="spike"), "dend": dict(mech="dend", S=4, beta=2.), "dend8": dict(mech="dend", S=8, beta=4.),
            "multi": dict(mech="multi", n=2), "multi4": dict(mech="multi", n=4), "spike_dend": dict(mech="spike+dend", S=4, beta=2.),
            "dll": dict(mech="dll", eta_P=.01), "dll3": dict(mech="dll", eta_P=.1), "dll01": dict(mech="dll", eta_P=.001)}
MECH = {}


class KCm(KC0):
    def __init__(self, base, H, cfg, seed, gated):
        super().__init__(base, H, cfg, seed, gated); m = MECH
        if "dend" in m.get("mech", ""):
            g = torch.Generator().manual_seed(5150 + seed); self.register_buffer("U", torch.randn(self.P.shape[1], m["S"], 100, generator=g).to(self.P.device))

    def code(self, h):
        m = MECH; mech = m.get("mech", ""); z = h @ self.P
        if "dend" in mech:                                             # eq. 5: drive x sigmoid(max segment response to the context)
            d = torch.einsum("ksx,...x->...ks", self.U, PLACE["b"].reshape(*h.shape[:-1], 100).to(z.dtype)).amax(-1); z = z * torch.sigmoid(m["beta"] * d)
        if mech == "multi":
            n = m["n"]; Kc = z.shape[-1] // n; zc = z[..., :Kc]; top = torch.topk(zc, max(1, self.k // n), -1)
            zc = torch.zeros_like(zc).scatter(-1, top.indices, torch.relu(top.values)); hi = zc.amax(-1, keepdim=True)
            z = torch.cat([torch.relu(zc - s / n * hi) for s in range(n)] + [torch.zeros_like(z[..., Kc * n:])], -1)
        else:
            top = torch.topk(z, self.k, -1); z = torch.zeros_like(z).scatter(-1, top.indices, torch.relu(top.values))
        if "spike" in mech: z = (z > 0).to(z.dtype)
        return z / (z.norm(dim=-1, keepdim=True) + 1e-6)


class CircuitD(F.Circuit3P):
    """First-fix circuit plus DLL plasticity of the hidden -> Kenyon wiring (see the module docstring)."""
    def __init__(self, net, cfg):
        super().__init__(net, cfg); self.h = self.h_prev = None; self.wired = (net.pi.P != 0).float()
        self.Theta = torch.randn(net.pi.P.shape[1], 4, generator=torch.Generator().manual_seed(2501), device="cpu").to(self.dev)

    @torch.no_grad()
    def forward(self, obs):
        self.h_prev, self.h = self.h, self.net.body(torch.as_tensor(obs, device=self.dev)); return super().forward(obs)

    @torch.no_grad()
    def step(self, z, p, v, a, r, done, v_next):
        delta = super().step(z, p, v, a, r, done, v_next); eta = MECH["eta_P"]
        if self.h_prev is not None and len(self.h_prev) == len(z):
            e_out = delta[:, None] * (torch.nn.functional.one_hot(a.to(self.dev), 4).float() - p); e_kc = (e_out @ self.Theta.T) * (z > 0)
            self.net.pi.P += eta * (self.h_prev.T @ e_kc) / len(z) * self.wired; self.Theta += eta / 10 * (e_kc.T @ e_out) / len(z)
        return delta


def build(prior, seed, cfg):
    m = BUILD0(prior, seed, cfg); m.net.body.register_forward_pre_hook(lambda mod, a: PLACE.__setitem__("b", a[0][..., 150:250].float())); return m


def one(args):
    name, prior, seed = args; MECH.clear(); MECH.update(VARIANTS[name]); B.KC, B.build = KCm, build; F.CONFIGS = {name: BASE}; C0 = F.Circuit3P
    if MECH.get("mech") == "dll": F.Circuit3P = CircuitD
    try: return F.unit(DOSE, name, prior, seed, M.FR.EXPOSED, OUT)
    finally: B.KC, B.build, F.Circuit3P = KC0, BUILD0, C0


def run(names):
    import os; assert os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID" and os.environ.get("CUDA_VISIBLE_DEVICES") in ("0", "1") and all(n in VARIANTS for n in names)   # one GPU for the whole study
    with ProcessPoolExecutor(4) as ex: list(ex.map(one, [(v, p, s) for v in names for s in SEEDS for p in W2.PRIORS]))
    show()


def show():
    for name in VARIANTS:
        R = [json.loads(f.read_text()) for f in (OUT / DOSE / name).glob("*/seed*.json")]
        raw = [json.loads(f.read_text()) for f in (OUT / DOSE / "raw" / name).glob("*/seed*.json")]
        if R: print(f"{name:11s} n={len(R):2d} " + " ".join(f"{k.replace('_room', '').replace('familiar', 'old')}={np.mean([r[k] for r in R]) * 100 / 30:5.1f}/{np.mean([r[k + '_contact'] for r in R]) * 100:4.1f}" for k in KEYS)
                    + f" active={np.mean([r['active_cells'] for r in raw]):.0f} div={sum(r['diverged'] is not None for r in R)}")


def demo():
    """Self-check on CPU: every variant gives a unit-norm, sparse code; spike is binary; base equals the registered code."""
    lin = torch.nn.Linear(64, 4); cfg = dict(K=256, c=7, f=.05); h = torch.randn(3, 64); PLACE["b"] = torch.eye(100)[:3]
    for name, v in VARIANTS.items():
        MECH.clear(); MECH.update(v); kc = KCm(lin, 64, cfg, 1, False); z = kc.code(h)
        assert torch.allclose(z.norm(dim=-1), torch.ones(3), atol=1e-4) and (z > 0).sum(-1).max() <= kc.k * max(1, v.get("n", 1)), name
        if "spike" in v.get("mech", ""): assert z[z > 0].unique().numel() <= 3, name
        if name == "base": assert torch.equal(z, KC0(lin, 64, cfg, 1, False).code(h))
    print("demo ok")


if __name__ == "__main__":
    {"run": lambda: run(sys.argv[2:]), "show": show, "demo": demo}[sys.argv[1]]()
