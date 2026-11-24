"""The LoopedWSP maze transformer (Elsayed, Heakl et al. 2026, github.com/mbzuai-oryx/LoopedWSP, MIT) as the path planner over
the circuit's own 10 x 10 place map (Claude; author 2026-11-24: "utilize this over the biologically plausible weights").
The transformer is used UNCHANGED: its 19,936 hand-written weights (weights/networks/maze.npz), its generic forward
(weights/run.py: embed, R x the one shared block, linear readout) and its loop rule R = 2 x tokens. Nothing is trained.
Only the encoding is ours: the place lattice with its bump-depressed links becomes a 21 x 21 character maze (place cell (r, c)
at (2r+1, 2c+1), the link between two cells is the character between them, '#' if the link is depressed in either direction),
S = believed place, G = remembered goal place. Read-out: the cell marked 'o' next to S gives the first move.
  python scripts/v4n_wsp_planner_claude_20261124.py demo
"""
import json, math, os, sys
from collections import deque
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

EXT = Path(os.environ.get("LOOPEDWSP", Path.home() / "Documents/papers/external_repos/LoopedWSP")) / "weights/networks"
N, SIDE = 10, 21
NB = ((1, 0), (-1, 0), (0, 1), (0, -1))          # arc_fly.unimaze.NB, the circuit's action order
DEV = "cuda" if torch.cuda.is_available() else "cpu"


@lru_cache(1)
def net():
    cfg = json.loads((EXT / "maze.json").read_text()); z = np.load(EXT / "maze.npz", allow_pickle=False)
    def dense(k):
        a = np.zeros(math.prod(int(s) for s in z[k + ".shape"])); a[z[k + ".idx"].astype(np.int64)] = z[k + ".val"]
        return torch.as_tensor(a.reshape(tuple(int(s) for s in z[k + ".shape"]))).to(DEV)
    assert cfg["layers"] == [[[8, 8]] * 4] and cfg["loops"] == dict(n="input", const=0, lin=2, div=1, log2=0) and cfg["io"]["charset"] == "# SGo"
    return dict(emb=[dense("emb." + f) for f in cfg["fields"]], out=dense("out.W"), bo=dense("out.b"),
                **{k: dense("L0." + k) for k in ("Wq", "Wk", "Wv", "Wo", "W1", "b1", "W2", "b2")})


@torch.no_grad()
def solve(grids):
    """grids: (B, side*side) char ids in '# SGo' -> output ids, run.py's forward in batched float64 torch."""
    w = net(); T = torch.as_tensor(np.asarray(grids), dtype=torch.long, device=DEV); B, L = T.shape; side = math.isqrt(L); i = torch.arange(L, device=DEV)
    h = w["emb"][0][i // side] + w["emb"][1][i % side] + w["emb"][2][T]
    for _ in range(2 * L):
        Q, K, V = (h @ w["Wq"]).view(B, L, 4, 8), (h @ w["Wk"]).view(B, L, 4, 8), (h @ w["Wv"]).view(B, L, 4, 8)
        s = torch.einsum("bihd,bjhd->bhij", Q, K) / math.sqrt(8); s = s - s.amax(-1, keepdim=True); e = s.exp(); att = e / e.sum(-1, keepdim=True)
        h0 = h; h = h + torch.einsum("bhij,bjhd->bihd", att, V).reshape(B, L, 32) @ w["Wo"]
        h = h + torch.relu(h @ w["W1"] + w["b1"]) @ w["W2"] + w["b2"]
        if torch.equal(h, h0): break                                       # bitwise fixed point: the remaining loops of R = 2 x tokens cannot change it
    return (h @ w["out"] + w["bo"]).argmax(-1).cpu().numpy()


def encode(open_, s, g):
    """Place lattice -> 21 x 21 maze ids. open_: (100, 4) bool links in NB order."""
    m = np.zeros((SIDE, SIDE), np.int64)                                   # '#'
    for c in range(N * N):
        r, q = divmod(c, N); m[2 * r + 1, 2 * q + 1] = 1
        for a, (dr, dc) in enumerate(NB):
            rr, qq = r + dr, q + dc
            if 0 <= rr < N and 0 <= qq < N and open_[c, a] and open_[rr * N + qq, NB.index((-dr, -dc))]: m[2 * r + 1 + dr, 2 * q + 1 + dc] = 1
    m[2 * (s // N) + 1, 2 * (s % N) + 1] = 2; m[2 * (g // N) + 1, 2 * (g % N) + 1] = 3; return m.reshape(-1)


CACHE = {}


def first_moves(jobs):
    """jobs: [(open_, s, g)] -> action index of the first step of the transformer's S -> G path, or None (S = G, or no
    path marked). Cache misses are solved in one batch."""
    keys = [(o.tobytes(), s, g) for o, s, g in jobs]; miss = {k: j for k, j in zip(keys, jobs) if k not in CACHE and j[1] != j[2]}
    if miss:
        outs = solve(np.stack([encode(*j) for j in miss.values()]))
        for (k, (o, s, g)), out in zip(miss.items(), outs):
            out = out.reshape(SIDE, SIDE); r, q = 2 * (s // N) + 1, 2 * (s % N) + 1
            hit = [a for a, (dr, dc) in enumerate(NB) if out[r + dr, q + dc] == 4]      # 'o' on a link next to S
            CACHE[k] = hit[0] if len(hit) == 1 else None
    return [CACHE.get(k) for k in keys]


def first_move(open_, s, g): return first_moves([(open_, s, g)])[0]


def bfs(open_, g):
    """Reference distances to g over links open in both directions (the check only; never used by the agent)."""
    d = {g: 0}; qu = deque([g])
    while qu:
        c = qu.popleft(); r, q = divmod(c, N)
        for a, (dr, dc) in enumerate(NB):
            rr, qq = r + dr, q + dc; x = rr * N + qq
            if 0 <= rr < N and 0 <= qq < N and open_[c, a] and open_[x, NB.index((-dr, -dc))] and x not in d: d[x] = d[c] + 1; qu.append(x)
    return d


def demo():
    """The transformer's first move always lies on a shortest path of the encoded lattice; unreachable goals give None."""
    import time
    rng = np.random.default_rng(0); t0 = time.perf_counter(); n = 0
    for trial in range(12):
        open_ = np.ones((100, 4), bool)
        for c in range(100):
            for a, (dr, dc) in enumerate(NB):
                if not (0 <= c // N + dr < N and 0 <= c % N + dc < N) or rng.random() < (.25 if trial < 11 else .6): open_[c, a] = False
        s, g = (int(x) for x in rng.choice(100, 2, replace=False)); d = bfs(open_, g); a = first_move(open_, s, g); n += 1
        if s not in d: assert a is None, (trial, a)
        else:
            dr, dc = NB[a]; x = (s // N + dr) * N + s % N + dc; assert open_[s, a] and d[x] == d[s] - 1, (trial, s, g, a)
    print("demo ok", n, "plans", round((time.perf_counter() - t0) / n, 2), "s each")


if __name__ == "__main__":
    {"demo": demo}[sys.argv[1]]()
