// The poster's damage example: bun poster/damage.mjs > poster/build/damage.json
// Example room chosen by rule, not by eye: of the 16 registered test probes (4 rooms pairs x trained/unseen x old/new goal; three agents each, first damage draw),
// the one whose goals reached at 0, 20 and 40% lost are closest to the population means.
import { readFileSync } from "node:fs";
import { Prior, stage7, prepare } from "../site/js/sim.js";
import { probe, circuitAgent } from "../site/js/protocol.js";
import { damage, lose } from "../site/js/lesion.js";
const D = new URL("../site/data/", import.meta.url), J = f => JSON.parse(readFileSync(new URL(f, D))), bin = f => { const b = readFileSync(new URL(f, D)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
const R = JSON.parse(readFileSync(new URL("../data/audit/v4n_map_damage_20261216/results.json", import.meta.url))).rows.filter(r => r.part === "map"), S = [0, .2, .4];
const pct = f => { const q = R.filter(f); return 100 * q.reduce((s, r) => s + r.ok, 0) / q.reduce((s, r) => s + r.n, 0); }, pop = S.map(s => pct(r => r.share === s)), c = [];
for (const seed of [1001, 1002, 1003, 1004]) for (const where of ["trained", "unseen"]) for (const goal of ["old", "new"])
  c.push({ seed, where, goal, d: Math.hypot(...S.map((s, i) => pct(r => r.share === s && r.draw === 0 && r.seed === seed && r.where === where && r.goal === goal) - pop[i])) });
c.sort((a, b) => a.d - b.d); const { seed, where, goal } = c[0];
const E = prepare(J("env.json")), C = J("circuits.json"), W = J("wall.json"), pair = seed - 1000, cfg = 100 + 2 * pair + (where === "unseen"), room = E.rooms.find(r => r.configuration === cfg), g = goal === "old" ? [3, 3] : room.moved_goal, out = { seed, where, goal, cfg, goal_cell: g, population: pop, candidates: c, shares: {} };
for (const s of S) { const paths = [];
  for (const L of W.learned.filter(l => l.kind === "bl8s" && l.seed === seed)) { const buf = bin(`learned/bl8s_${L.prior}_${seed}.bin`);
    const A = damage(stage7(new Prior(bin(`models/${L.prior}_${seed}.bin`)), bin(`kc/${seed}.bin`), W.spiking_config, C.gate_half0, buf), W.spiking_config, new Float32Array(buf).subarray(8592), "map", s, 7000 + seed);
    paths.push(...probe(E, room, g, circuitAgent(A), (goal === "old" ? 7 : where === "trained" ? 5 : 6) + seed).map(e => ({ ok: e.success, path: e.path }))); }
  const rec = R.filter(r => r.share === s && r.draw === 0 && r.seed === seed && r.where === where && r.goal === goal).reduce((a, r) => a + r.ok, 0), ok = paths.filter(p => p.ok).length;
  if (rec !== ok) throw new Error(`replay ${ok} is not the record ${rec}`);
  out.shares[s] = { ok, n: paths.length, lost: lose(100, s, 7000 + seed), paths }; }
console.log(JSON.stringify(out));
