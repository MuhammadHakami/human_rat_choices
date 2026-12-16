"""Platonic readout for the project page (Platonic Reasoning, Balestriero & LeCun 2026, MIT: platonic/maps.py ridge_map
and nearest, re-implemented here): each agent's internal state is read as its nearest descriptions in the Platonic JEPA's
text space through one linear-kernel ridge map fitted on 100 (state, description) pairs. v2 (shipped): one short corpus per
attribute; v1 (registered first, negative): one joint corpus of 1152 sentences. Both are in platonic.json.
  bun tools/platonic_rollouts.mjs RUN
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 python tools/build_site_platonic.py --rollouts RUN --jepa DIR
DIR: galilai-group/platonic-jepa-wiki-bert-l (Apache-2.0). Writes site/data/platonic/ and site/test/platonic_ref.json.
Deviation from maps.py, fixed before any test result: the anchor spread is floored at 0.1 x its mean over dimensions,
because Kenyon cells silent in the pair rooms would otherwise get a spread of 1e-6.
"""
import argparse, json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "site/data/platonic"
AGENTS = ["bl8@human_bc", "human_bc", "rat_bc", "ppo@cold_ppo", "camera"]                      # camera: the pooled camera alone (control)
K_PAIRS, G = 100, 1.0
ATTR = {"reg": 9, "ahead": 2, "dir": 8, "near": 2, "move": 4}


def attrs(i):
    i = np.asarray(i); return dict(move=i % 4, near=(i >> 2) % 2, dir=(i // 8) % 8, ahead=(i // 64) % 2, reg=i // 128)


def embed(texts, path, dev):
    from transformers import AutoModel, AutoTokenizer
    tok, m = AutoTokenizer.from_pretrained(path), AutoModel.from_pretrained(path, add_pooling_layer=False).to(dev).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), 128):
            b = tok(texts[i:i + 128], return_tensors="pt", truncation=True, max_length=64, padding=True).to(dev)
            out.append(m(**b).last_hidden_state[:, 0].double())
    return torch.cat(out)


REG = ["the north-west corner", "the north side", "the north-east corner", "the west side", "the middle", "the east side", "the south-west corner", "the south side", "the south-east corner"]
DIRS = ["north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west"]
CORP = {"reg": [f"It is in {r} of the room." for r in REG], "ahead": ["The way ahead is open.", "A wall is straight ahead."],      # = site/js/platonic.js CORP
        "dir": [f"The goal lies to the {d}." for d in DIRS], "near": ["The goal is close by.", "The goal is far away."], "move": [f"It moves {m}." for m in ("south", "north", "east", "west")]}


def fit(X, tr, pk):
    """maps.ridge_map pieces: standardization from the pair-room pool, standardized pair anchors, (K + lam I)^-1."""
    pool = X[tr]; mu_a = pool.mean(0); sd = pool.std(0); sd = torch.maximum(sd, .1 * sd.mean())
    Zk = ((X[pk] - mu_a) / sd).half().double(); D = Zk.shape[1]; Kk = Zk @ Zk.T / D; lam = G * torch.trace(Kk) / len(pk)
    return mu_a, sd, Zk, torch.linalg.inv(Kk + lam * torch.eye(len(pk), dtype=Kk.dtype, device=X.device)).float().double()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--rollouts", required=True); ap.add_argument("--jepa", required=True); q = ap.parse_args()
    R, dev = Path(q.rollouts), "cuda"; assert torch.cuda.device_count() == 1, "run with CUDA_VISIBLE_DEVICES=1"
    texts, rows = json.loads((R / "corpus.json").read_text()), json.loads((R / "rows.json").read_text())
    joint = F.normalize((e := embed(texts, q.jepa, dev)) - e.mean(0), dim=1)                       # v1: one corpus of 1152 sentences
    cd = {a: F.normalize((e := embed(t, q.jepa, dev)) - e.mean(0), dim=1).half().double() for a, t in CORP.items()}   # v2, as shipped
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "dirs.f16").write_bytes(torch.cat(list(cd.values())).cpu().numpy().astype("<f2").tobytes())
    maps, res, ref = {}, {}, {}
    for key in AGENTS:
        for s in (1000, 1001, 1002, 1003, 1004):
            name = f"{key}_{s}"; info = rows[name]
            X = torch.from_numpy(np.fromfile(R / f"{name}.f32", "<f4").reshape(-1, info["dim"])).double().to(dev)
            meta = np.array(info["meta"]); tr, te = np.where(meta[:, 0] == 0)[0], np.where(meta[:, 0] == 1)[0]
            pk = np.random.default_rng(s).choice(tr, K_PAIRS, replace=False); tru, mv, pa = attrs(meta[te, 1]), meta[te, 2] == 1, attrs(meta[pk, 1])
            O = torch.from_numpy(np.concatenate([np.eye(n)[attrs(meta[:, 1])[a]] for a, n in ATTR.items()], 1)).double().to(dev)
            row = dict(seed=s, n_test=int(len(te)), n_pairs=K_PAIRS)
            for tag, A in (("v1", X), ("v2", X), ("ceiling", O)):
                mu_a, sd, Zk, Ainv = fit(A, tr, pk); u = ((A[te] - mu_a) / sd) @ Zk.T / Zk.shape[1] @ Ainv
                if tag == "v1": g = attrs((F.normalize(u @ joint[torch.from_numpy(meta[pk, 1]).to(dev)], dim=1) @ joint.T).argmax(1).cpu().numpy())
                else: g = {a: (u @ cd[a][torch.from_numpy(pa[a]).to(dev)] @ cd[a].T).argmax(1).cpu().numpy() for a in ATTR}
                acc = {a: float((g[a] == tru[a]).mean()) for a in ATTR}; acc["dir_moved"] = float((g["dir"][mv] == tru["dir"][mv]).mean()); row[tag] = acc
                if tag == "v2":
                    ref[name] = {a: g[a][:200].tolist() for a in ATTR}
                    if key != "camera":
                        (OUT / f"{name.replace('@', '-')}.bin").write_bytes(np.concatenate([mu_a.float().cpu().numpy(), sd.float().cpu().numpy(), Ainv.float().cpu().numpy().ravel()]).astype("<f4").tobytes()
                                                                           + Zk.cpu().numpy().astype("<f2").tobytes())
                        maps[name] = dict(D=int(Zk.shape[1]), k=K_PAIRS, idx=meta[pk, 1].tolist())
            row["chance"] = {a: float(np.bincount(tru[a], minlength=ATTR[a]).max() / len(te)) for a in ATTR}
            row["chance"]["dir_moved"] = float(np.bincount(tru["dir"][mv], minlength=8).max() / mv.sum())
            res.setdefault(key, []).append(row); print(name, {t: {a: round(v * 100) for a, v in row[t].items()} for t in ("v1", "v2", "ceiling")})
    table = {}
    for key, L in res.items():
        table[key] = {}
        for a in list(ATTR) + ["dir_moved"]:
            c = np.array([u["chance"][a] for u in L]) * 100; table[key][a] = {"chance": round(c.mean(), 1), "uniform": round(100 / ATTR["dir" if a == "dir_moved" else a], 1)}
            for t in ("v1", "v2", "ceiling"):
                v = np.array([u[t][a] for u in L]) * 100; table[key][a][t] = [round(v.mean(), 1), round(2.776 * v.std(ddof=1) / np.sqrt(len(v)), 1)]
    (OUT / "platonic.json").write_text(json.dumps(dict(corpora=CORP, maps=maps, table=table, per_seed=res, k=K_PAIRS, g=G, sd_floor=.1,
        source="tools/build_site_platonic.py; pre-registered embodiome data/audit/platonic_page_20261209/prereg.json (v1) and prereg_v2.json (v2, shipped); development analysis")) + "\n")
    (ROOT / "site/test/platonic_ref.json").write_text(json.dumps(ref) + "\n")
    for key, t in table.items(): print(f"{key:14s}", "  ".join(f"{a}: v2 {v['v2'][0]:.0f}±{v['v2'][1]:.0f} v1 {v['v1'][0]:.0f} ceil {v['ceiling'][0]:.0f} ch {v['chance']:.0f}" for a, v in t.items()))


if __name__ == "__main__":
    main()
