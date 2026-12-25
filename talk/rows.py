#!/usr/bin/env python3
"""The backup table, one source for both decks: claim, result, 95% interval, sample size. Read from the records wherever the records carry the interval."""
import json
from pathlib import Path

R = Path(__file__).resolve().parent.parent; J = lambda p: json.loads((R / p).read_text())


def rows():
    B, P, D, L, N = J("site/data/bio.json"), J("poster/build/poster.json"), J("talk/build/film.json"), J("data/audit/v4n_map_damage_20261216/analysis.json")["contrasts"], J("site/data/brain.json")["sim"]
    m = lambda s: s.replace("-", "−"); h = lambda v: v + (1e-9 if v > 0 else -1e-9)      # halves round away from zero, as everywhere else
    to = lambda c, n=1: m(f"{h(c[1]):.{n}f} to {h(c[2]):.{n}f}"); val = lambda c, n=1, u=" points": m(f"{h(c[0]):+.{n}f}{u}")
    W, T = D["wire"]["an"]["diff"]["wire_minus_none"], D["transformer"]; q = P["tu93"]["analysis"]["contrasts"]["eyes_minus_none_wall_headings_per10s"]; C = [q[k] for k in ("mean", "lo", "hi")]; L1 = lambda f: sum(v[3] for v in P["tu93"]["level1"][f])
    LK = J("site/data/fly/ls20.json")["flies"]
    XP, YP, ZP = J("data/audit/v4n_explorer_20261224/analysis.json")["diff"]["far3_full_minus_shipped"], J("data/audit/v4n_life_explorer_20261224/analysis.json")["late_over_early"]["room+trust"], J("data/audit/v4n_eye_on_photos_20261224/results.json")["sparse_minus_linear"]["auc"]
    return [("Claim", "Result", "95% interval", "n"),
            ("Copy people over any allowed move, unseen rooms", val(B["gain"]["human"]), to(B["gain"]["human"]), "16 rooms"),
            ("Copy rats over any allowed move, unseen rooms", val(B["gain"]["rat"]), to(B["gain"]["rat"]), "16 rooms"),
            ("Old goal kept, spiking map over PPO", "+70.8 points", "65.3 to 76.4", "90 runs"), ("New goal learned, spiking map over PPO", "+43.6 points", "36.9 to 50.3", "90 runs"),
            ("Eight goals at the end of life, circuit over PPO with replay", val(B["life"]["contrasts"]["P0"]["units"]), to(B["life"]["contrasts"]["P0"]["units"]), "24 lives"),
            *((lab, val(N[b]["systems"]["Kenyon cells"]["gap"], 2, ""), to(N[b]["systems"]["Kenyon cells"]["gap"], 2), n) for lab, b, n in (("Likeness to rat CA1, our map over our habit cells", "CA1", "7 rats"), ("The same in patients' hippocampus", "hippocampus", "11 patients"))),
            ("Goals lost with the whole map silent", val(L["goals_map100"]["agents"]), to(L["goals_map100"]["agents"]), "12 agents"), ("Steps back with 5% of the map silent", val(L["back_map5"]["agents"]), to(L["back_map5"]["agents"]), "12 agents"),
            ("Fly, wall headings every 10 seconds, eyes over none", val(C, 1, ""), to(C), "9 mazes"),
            ("Fly on the real level: as scanned, fear off, learning erased", f"{L1('alone')}, {L1('fearoff')}, {L1('naive')} of 3", "official engine", "9 runs"),
            ("Fly on the real puzzle: all senses, no taste, no smell", f"{LK['full']['solved']}, {LK['notaste']['solved']}, {LK['nosmell']['solved']} of {LK['full']['runs']}", "official engine", "30 runs"),
            ("Goals far from memory, 3 tries: search over memory", val(XP), to(XP), "14 agents"), ("Late goals over early ones, moves, learning when to give up", f"{YP[0]:.2f} times", f"{YP[1]:.2f} to {YP[2]:.2f}", "14 agents"),
            ("Blocked view, real photos: Kenyon cells over plain unit", val(ZP), to(ZP), "1,190 views"),
            ("Bumps per trial with the eye to map wire", val(W["bumps"]["agents"], 2, ""), to(W["bumps"]["agents"], 2), "14 agents"), ("The same, one value per training seed", val(W["bumps"]["seeds"], 2, ""), to(W["bumps"]["seeds"], 2), "5 seeds"),
            ("Arrivals with the wire", val(W["ok"]["agents"]), to(W["ok"]["agents"]), "14 agents"), ("Transformer planner over ours, new goal, unseen rooms", val(T), to(T), "90 runs")]
