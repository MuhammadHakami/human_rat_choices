"""Data for the Biology section and the medicine cards: site/data/bio.json, every number from a registered record.  python tools/build_site_bio.py   (after tools/kc_snapshot.mjs > poster/build/kc.json)"""
import base64, json
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]; A = Path.home() / "Documents/papers/embodiome/data/audit"; J = lambda p: json.loads(Path(p).read_text()); P = J(R / "poster/build/poster.json"); D8 = J(R / "data/audit/v4n_map_damage_20261216/analysis.json")
KEYS = ("moved_trained_room", "familiar_trained_room", "moved_heldout_room", "familiar_heldout_room"); row = lambda m: [round(float(m[k]), 1) for k in KEYS]
# no wall penalty for PPO and stages 3-8; the last step (one spike) was trained with it
pen = J(A / "v4n_wall_penalty_stage2_20261118/analysis.json")["none"]["means"]; sp = J(A / "v4n_wall_goalmap_spike_20261123/analysis.json")
ladder = [["Backpropagation (PPO)", row(pen["ppo"])], ["Dopamine habit", row(J(A / "v4n_brainlike3_20261105/analysis.json")["none"]["means"])], ["+ place map", row(J(A / "v4n_brainlike7_20261107/analysis.json")["none"]["means"])],
          ["+ dopamine dip", row(J(A / "v4n_brainlike8_20261108/analysis.json")["none"]["means"])], ["+ one spike per cell", row(sp["c010"]["means"]["bl8_none"])]]
ablation = row(J(A / "v4n_brainlike7_20261107/analysis.json")["ablation"]["means"])
img = lambda f: "data:image/png;base64," + base64.b64encode((R / "poster/build" / f).read_bytes()).decode()
out = dict(keys=KEYS, ladder=ladder, ablation=ablation, events=dict(cells=sp["active_cells_per_decision"], additions=sp["synaptic_events_per_decision"], dense=sp["dense_hidden_macs_per_decision"]), kc=J(R / "poster/build/kc.json"),
           back=P["back"], damage_back=[c[0] for c in D8["curves"]["map"]["steps_back"]], shares=D8["shares"], gain=P["gain"], rooms={s: [round(a - b, 1) for a, b in zip(P["rooms"][f"{s}_bc"], P["rooms"][f"{s}_legal_uniform"])] for s in ("human", "rat")},
           choice=P["choice"], view=img("view_human.png"), fly={k: P["fly"]["0.15"][k] for k in ("vision", "map", "blind")}, flywall={k: round(P["flywall"]["0.35"][k][0], 2) for k in ("vision", "map", "blind")}, flyruns=P["fly"]["0.15"]["n"]["vision"])
L = A / "v4n_lifelong_goals_20261216"
if (L / "analysis.json").exists():
    a = J(L / "analysis.json"); units = [J(f) for f in sorted((L / "curious").glob("*/seed????.json"))]; m = a["all"]["curious"][-1][0]; mr = a["all"]["ppo_replay"][-1][0]
    other = lambda r: J(L / "ppo_replay" / r["prior"] / f"seed{r['seed']}.json"); tot = lambda r: sum(r["success"][-1]) / 2.4
    ex = min(units, key=lambda r: np.hypot(tot(r) - m, tot(other(r)) - mr))                     # example life chosen by rule: closest to both arms' means
    rooms = {r["configuration"]: r for r in J(R / "site/data/env.json")["rooms"]}; pth = lambda arm: [[e["path"] for e in g] for g in J(L / arm / ex["prior"] / f"seed{ex['seed']}.paths.json")]
    out["life"] = dict(n=a["n"], all=a["all"], keep=a["keep"], new=a["new"], speed=a["speed"], contrasts=a["contrasts"], verdicts=a["verdicts"], example=dict(prior=ex["prior"], seed=ex["seed"], goals=ex["goals"], walk=rooms[100 + 2 * ex["pair"]]["walkable"],
                       success={x: J(L / x / ex["prior"] / f"seed{ex['seed']}.json")["success"] for x in ("curious", "ppo_replay", "ppo", "map")}, paths={x: pth(x) for x in ("curious", "ppo_replay")}))
(R / "site/data/bio.json").write_text(json.dumps(out)); print({k: (v if k in ("ladder", "ablation", "events") else "...") for k, v in out.items()})
