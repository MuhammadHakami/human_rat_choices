"""Registers and analyses the explorer test of tools/explorer.mjs.   python tools/explorer.py prereg | run W | analyse      (numpy, scipy; bun on CPU)"""
import hashlib, json, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1]; O = R / "data/audit/v4n_explorer_20261224"; J = lambda p: json.loads(Path(p).read_text()); AG = [f"{l['prior']}_{l['seed']}" for l in J(R / "site/data/wall.json")["learned"] if l["kind"] == "bl8s" and (l["prior"], l["seed"]) != ("human_bc_wall", 1000)]
def ci(v): from scipy.stats import t; v = np.asarray(v, float); h = t.ppf(.975, len(v) - 1) * v.std(ddof=1) / len(v) ** .5; return [round(float(q), 2) for q in (v.mean(), v.mean() - h, v.mean() + h)]
if sys.argv[1] == "prereg":
    assert not (O / "results.json").exists(); p = J(O / "pilot.json")
    f = lambda a, g, k: round(100 * np.mean([0 < t[0] <= k for r in p["rows"] if r["arm"] == a and r["goal"] == g for t in r["tries"]]), 1)
    (O / "PROTOCOL.json").write_text(json.dumps(dict(registered_utc=subprocess.run(["date", "-u", "+%Y-%m-%dT%H:%M:%SZ"], capture_output=True, text=True).stdout.strip(),
        question="The shipped agents find 5% of goals four or more cells from every remembered goal. Does one added part, a novelty signal on the same map that takes over when the remembered places prove empty, let them find such goals, without losing the old ones?",
        motivation="data/audit v4n_brainlike8 diagnosis/leakage_after_test.txt (5.3%); a Lean proof that such a search stands on any reachable goal within |S| x unseen places moves (proofs_ml/ProofsML/Explore.lean, explorer_finds) if the agent knows where it is and always climbs",
        pilot=dict(agent="human_bc_wall 1000 only", found_percent_within_1_3_8_tries={g: {a: [f(a, g, k) for k in (1, 3, 8)] for a in ("shipped", "explorer", "explorer+wire")} for g in ("far", "old")}, tried="first version: a constant tiny novelty (no effect), then six strengths (0.2 to 0.001; 20 to 37% on the first try, the strongest losing old goals); then this rule, run once, kept as is"),
        test="the 14 other shipped spiking goal-map agents, 15 rooms each that they did not learn in, one far goal and the old goal per room, 10 sequences of up to 8 tries of 45 moves; the goal stays put within a sequence, starts are drawn anew, novelty starts fresh with each sequence; nothing is retrained",
        arms=dict(shipped="the stage-8 agent", explorer="plus novelty", **{"explorer+wire": "plus novelty and the registered eye-to-map wire"}, ppo="the same prior's PPO agent"), unit="agent, mean over its rooms and sequences; 95% t interval over 14 agents",
        predictions=dict(P1="PRIMARY: far goals found within 3 tries, explorer+wire minus shipped: interval above 0, and explorer+wire at 60% or more", P2="far goals within 8 tries, explorer+wire: 90% or more", P3="old goal on the first try, explorer+wire minus shipped: lower bound above -3 points", P4="the eyes help the search: explorer+wire minus explorer, far goals within 3 tries, interval above 0"),
        limits="CPU simulation; rooms are shared between agents; far goals exclude start cells; the place filter is the shipped one, so the agent can be wrong about where it is", sha256={q: hashlib.sha256((R / q).read_bytes()).hexdigest() for q in ("tools/explorer.mjs", "tools/explorer.py", "site/js/sim.js", "site/js/protocol.js", "site/data/wall.json")}), indent=1)); print("registered", J(O / "PROTOCOL.json")["registered_utc"], len(AG), "agents")
elif sys.argv[1] == "run":
    assert (O / "PROTOCOL.json").exists()
    def go(a): q = subprocess.run([str(Path.home() / ".bun/bin/bun"), str(R / "tools/explorer.mjs"), "test", a], capture_output=True, text=True, cwd=R); print(q.stderr.strip()[-330:], flush=True); return json.loads(q.stdout)["rows"]
    with ThreadPoolExecutor(int(sys.argv[2])) as ex: rows = [r for q in ex.map(go, AG) for r in q]
    (O / "results.json").write_text(json.dumps(dict(rows=rows))); print("DONE", len(rows))
else:
    rows = J(O / "results.json")["rows"]; A = ("shipped", "explorer", "explorer+wire", "ppo"); m = {(a, g, k): [100 * np.mean([0 < t[0] <= k for r in rows if (r["arm"], r["goal"], f"{r['prior']}_{r['seed']}") == (a, g, x) for t in r["tries"]]) for x in AG] for a in A for g in ("far", "old") for k in range(1, 9)}
    d = lambda a, b, g, k: ci(np.subtract(m[a, g, k], m[b, g, k])); o = dict(agents=len(AG), found={g: {a: [ci(m[a, g, k]) for k in range(1, 9)] for a in A} for g in ("far", "old")}, diff=dict(far3_full_minus_shipped=d("explorer+wire", "shipped", "far", 3), far1_full_minus_shipped=d("explorer+wire", "shipped", "far", 1), old1_full_minus_shipped=d("explorer+wire", "shipped", "old", 1), far3_wire=d("explorer+wire", "explorer", "far", 3), far3_full_minus_ppo=d("explorer+wire", "ppo", "far", 3)),
        bumps_per_100_moves={a: round(100 * sum(t[2] for r in rows if r["arm"] == a and r["goal"] == "far" for t in r["tries"]) / sum(t[1] for r in rows if r["arm"] == a and r["goal"] == "far" for t in r["tries"]), 1) for a in A})
    F = o["found"]; D = o["diff"]; o["verdicts"] = dict(P1=D["far3_full_minus_shipped"][1] > 0 and F["far"]["explorer+wire"][2][0] >= 60, P2=F["far"]["explorer+wire"][7][0] >= 90, P3=D["old1_full_minus_shipped"][1] > -3, P4=D["far3_wire"][1] > 0); (O / "analysis.json").write_text(json.dumps(o, indent=1)); print(json.dumps({k: v for k, v in o.items() if k != "found"}, indent=1)); [print(g, a, [q[0] for q in F[g][a]]) for g in F for a in A]
