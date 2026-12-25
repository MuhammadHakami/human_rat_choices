"""What the film and the page need from the recorded run of LS20: the scanned brain lighting up neuron by neuron, the official game's screens, the smell on every square, the traces.   python talk/locksmith_data.py [RUN_DIR]   (notebook-venv; after the study in the embodiome repository)
Writes talk/build/shot_ls_brain/*.jpg (one a decision, 30 ms) and talk/build/ls.npz, ls.json"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter
R = Path(__file__).resolve().parents[1]; EMB = Path.home() / "Documents/papers/embodiome"; T = R / "talk/build"; sys.path[:0] = [str(EMB)]; ST = EMB / "data/audit/fly_arc_ls20_20261225"; d = Path(sys.argv[1]) if len(sys.argv) > 1 else ST / "rec/full_9"; z = np.load(d / "run.npz"); res = json.loads((d / "result.json").read_text())      # by default the run the pictures show, the shortest of the ten
import os; os.chdir(EMB); from arc_fly.full_connectome import load_connectome; from arc_fly.whole_brain import MN9, groups; from arc_fly import ls20 as G; C = load_connectome(); ids = np.asarray(C.ids)
D = pd.read_csv("data/real_sources/flywire/Supplemental_file1_neuron_annotations.tsv", sep="\t", low_memory=False, usecols=["root_id", "pos_x", "pos_y"]).drop_duplicates("root_id").set_index("root_id").reindex(ids); P = D[["pos_x", "pos_y"]].to_numpy(float); lo, hi = np.nanpercentile(P, .05, 0), np.nanpercentile(P, 99.95, 0); X = (P - (lo + hi) / 2) / (hi[0] - lo[0]) * 2; ok = np.isfinite(X).all(1) & (np.abs(X[:, 0]) < 1.03) & (np.abs(X[:, 1]) < .53)
W, H = 1000, 540; px = np.where(ok, ((X[:, 0] / 1.08 + 1) / 2 * (W - 1)), 0).astype(int); py = np.where(ok, ((X[:, 1] / (1.08 * H / W) + 1) / 2 * (H - 1)), 0).astype(int)
def splat(i, w, s): a = np.zeros((H, W)); i, w = i[ok[i]], w[ok[i]]; np.add.at(a, (py[i], px[i]), w); return gaussian_filter(a, s) * 2 * np.pi * s * s
base = 1 - np.exp(-.42 * splat(np.arange(len(ids)), np.ones(len(ids)), .9)); BG, PUR, FIRE, SUG = (np.array(c, float) for c in ((13, 16, 34), (128, 84, 178), (255, 159, 67), (255, 214, 92))); ground = BG + (PUR - BG) * base[..., None] * .62
g = groups(ids); mn = C.indices(MN9); sug = C.indices(g["sugar"]); sm = C.indices(g["smell"]); n = len(z["spk_n"]); off = np.r_[0, np.cumsum(z["spk_n"])]; out = T / "shot_ls_brain"; out.mkdir(parents=True, exist_ok=True); [p.unlink() for p in out.glob("*.jpg")]
special = np.zeros(len(ids), bool); special[np.r_[mn, sug]] = True; a = np.zeros(len(ids)); act = []
for t in range(n):
    i, c = z["spk_i"][off[t]:off[t + 1]].astype(int), z["spk_c"][off[t]:off[t + 1]].astype(float); a *= .55; a[i] = np.minimum(1.6, a[i] + .55 * c); on = np.flatnonzero(a > .03); o, s = on[~special[on]], on[special[on]]; f = 1 - np.exp(-(.42 * splat(o, a[o], .9) + .035 * splat(o, a[o], 4.))); im = ground + (FIRE - ground) * f[..., None] * .92
    if len(s): h = 1 - np.exp(-(2.2 * splat(s, a[s], 2.4) + .35 * splat(s, a[s], 9.))); im = im + (np.array([255, 246, 214.]) - im) * h[..., None]      # the sugar receptors and the feeding neurons, drawn larger
    Image.fromarray(im.clip(0, 255).astype(np.uint8)).save(out / f"{t:04d}.jpg", quality=92); act.append(len(i))
lv = G.level(); smell = []
for open_, (a0, a1) in zip(z["open"], z["drops"]): smell.append((bool(a0), bool(a1 and open_)))      # which drop can be smelled
from arc_fly import odour as OD; F = [np.where(q >= 0, np.exp(-q / 4.), 0.) for q in (OD.geodesic(np.pad(z["occ"], 2), tuple(np.array(z[k]) + 2))[2:-2, 2:-2] for k in ("turn", "goal"))]; f0 = G.Official(); first = np.asarray(f0.g.camera.render(f0.g.current_level.get_sprites()), np.uint8)[:64, :64]
walk, mv, k = res["walk"], [], 0                                                       # which of the game's moves each decision belongs to
for q in z["sq"].tolist():
    while walk[k] != q: k += 1
    mv.append(k)
pal = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in json.loads((R / "site/data/fly/fly.json").read_text())["palette"]], np.uint8); where = lambda q: [float(np.mean(px[q[ok[q]]]) / W), float(np.mean(py[q[ok[q]]]) / H)]
np.savez_compressed(T / "ls.npz", game=np.concatenate([first[None], z["game"].reshape(-1, 64, 64)]), pal=pal, moves=np.array(mv), fields=np.array(F), smell_on=np.array(smell), smell=z["smell"], sugar=z["sugar"], mn9=z["mn9"], feed=z["feed"], open=z["open"], turned=z["turned"], active=np.array(act), lum=z["lum"], p=z["p"], frame=z["frame"], xy=z["xy"])
AN = json.loads((ST / "analysis.json").read_text()) if (ST / "analysis.json").exists() else None; (T / "ls.json").write_text(json.dumps(dict(result={k: v for k, v in res.items() if k != "walk"}, analysis=AN, brain=json.loads((ST / "brain.json").read_text()), mn9_at=[[float(px[q] / W), float(py[q] / H)] for q in mn if ok[q]], sugar_at=where(sug), smell_at=where(sm), n=n), indent=1)); print(n, "decisions,", int(ok.sum()), "neurons placed, most active", max(act), "| moves", mv[-1], res["moves"])
PB = R / "poster/build"; t0 = int(np.flatnonzero(z["feed"])[0]) + 14; Image.open(out / f"{t0:04d}.jpg").save(PB / "ls_brain.jpg", quality=95); Image.fromarray(pal[first[1:55, 8:62]]).resize((756, 756), 0).save(PB / "ls20_frame.png")      # the poster's brain, tasting; and the official game's first screen, cut to the maze
