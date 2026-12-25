"""Registers and analyses tools/life_explorer.mjs.   python tools/life_explorer.py prereg | run W | analyse"""
import hashlib, json, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]; O = R / "data/audit/v4n_life_explorer_20261224"; J = lambda p: json.loads(Path(p).read_text()); AG = [f"{l['prior']}_{l['seed']}" for l in J(R / "site/data/wall.json")["learned"] if l["kind"] == "bl8s" and (l["prior"], l["seed"]) != ("human_bc_wall", 1000)]
def ci(v): from scipy.stats import t; v = np.asarray(v, float); h = t.ppf(.975, len(v) - 1) * v.std(ddof=1) / len(v) ** .5; return [round(float(q), 3) for q in (v.mean(), v.mean() - h, v.mean() + h)]
if sys.argv[1] == "prereg":
    assert not (O / "results.json").exists()
    (O / "PROTOCOL.json").write_text(json.dumps(dict(registered_utc=subprocess.run(["date", "-u", "+%Y-%m-%dT%H:%M:%SZ"], capture_output=True, text=True).stdout.strip(),
        question="In the registered life study later goals took 1.4 times longer. With the explorer, what makes a goal slower to find with age, and does learning how much to trust old places remove it?",
        pilot="agent human_bc_wall 1000 only (pilot_*.txt). A first version had two flaws that made the first goals slow and so faked a large speed-up with age (348 to 53 moves): the search never started with an empty map, and places found empty were checked again on every try. Both were fixed before this protocol. Corrected pilot, moves to find goals 1 to 8: room 51 72 61 80 97 135 204 185; room+trust 51 72 61 60 47 72 54 58; explorer 50 74 74 100 116 98 156 141",
        test="the 14 other agents, 15 rooms each that they did not learn in, 2 lives per room, 8 goals per life; the same rooms, goals and random numbers in all arms", arms=["explorer", "room", "room+trust"], unit="agent; 95% t interval over 14 agents",
        measures="early = mean moves until found, goals 2 to 4; late = goals 6 to 8 (the life study's contrast); recall = each of the eight goals asked again at the end, 6 tries of 45 moves, old places first",
        predictions=dict(P1="PRIMARY: (late minus early) is smaller with trust than without (room+trust minus room): interval below 0", P2="without trust later goals are slower: room, late minus early, interval above 0", P3="with trust the slowdown is gone: late over early, upper bound below 1.15", P4="recall is not paid for it: room+trust minus room, lower bound above -5 points"),
        not_claimed="that it learns faster with age: goals are placed at random, so nothing about the next goal can be learned from the last", sha256={q: hashlib.sha256((R / q).read_bytes()).hexdigest() for q in ("tools/life_explorer.mjs", "tools/life_explorer.py", "site/js/sim.js", "site/js/protocol.js", "site/data/wall.json")}), indent=1)); print("registered", J(O / "PROTOCOL.json")["registered_utc"])
elif sys.argv[1] == "run":
    assert (O / "PROTOCOL.json").exists()
    def go(a): q = subprocess.run([str(Path.home() / ".bun/bin/bun"), str(R / "tools/life_explorer.mjs"), "test", a], capture_output=True, text=True, cwd=R); print(q.stderr.strip()[-400:], flush=True); return json.loads(q.stdout)["rows"]
    with ThreadPoolExecutor(int(sys.argv[2])) as ex: rows = [r for q in ex.map(go, AG) for r in q]
    (O / "results.json").write_text(json.dumps(dict(rows=rows))); print("DONE", len(rows))
else:
    rows = J(O / "results.json")["rows"]; A = ("explorer", "room", "room+trust"); g = lambda a, f: np.array([np.mean([f(r) for r in rows if r["arm"] == a and f"{r['prior']}_{r['seed']}" == x]) for x in AG]); mv = lambda ks: (lambda r: np.mean([r["out"][k]["moves"] for k in ks])); E, L = mv((1, 2, 3)), mv((5, 6, 7)); rc = lambda r: 100 * np.mean(r["recall"])
    o = dict(agents=len(AG), curve={a: [round(float(g(a, mv((k,))).mean()), 1) for k in range(8)] for a in A}, early={a: ci(g(a, E)) for a in A}, late={a: ci(g(a, L)) for a in A}, late_minus_early={a: ci(g(a, L) - g(a, E)) for a in A}, late_over_early={a: ci(g(a, L) / g(a, E)) for a in A}, trust_effect_on_slope=ci((g("room+trust", L) - g("room+trust", E)) - (g("room", L) - g("room", E))), recall={a: ci(g(a, rc)) for a in A}, recall_diff=ci(g("room+trust", rc) - g("room", rc)))
    o["verdicts"] = dict(P1=o["trust_effect_on_slope"][2] < 0, P2=o["late_minus_early"]["room"][1] > 0, P3=o["late_over_early"]["room+trust"][2] < 1.15, P4=o["recall_diff"][1] > -5); (O / "analysis.json").write_text(json.dumps(o, indent=1)); print(json.dumps(o, indent=1))
