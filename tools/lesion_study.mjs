// In-silico damage study: bun tools/lesion_study.mjs pilot|test > out.json   (shipped agents, no training, CPU)
import { readFileSync } from "node:fs";
import { Prior, stage7, prepare } from "../site/js/sim.js";
import { probe, circuitAgent } from "../site/js/protocol.js";
import { damage, stepsBack } from "../site/js/lesion.js";
const D = new URL("../site/data/", import.meta.url), J = f => JSON.parse(readFileSync(new URL(f, D)));
const bin = f => { const b = readFileSync(new URL(f, D)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
const mode = process.argv[2], SEEDS = mode === "pilot" ? [1000] : [1001, 1002, 1003, 1004], SHARES = [0, .05, .1, .2, .3, .4, .6, .8, 1], DRAWS = mode === "pilot" ? 3 : 5;
const E = prepare(J("env.json")), C = J("circuits.json"), W = J("wall.json"), rows = [];
for (const L of W.learned.filter(l => l.kind === "bl8s" && SEEDS.includes(l.seed))) {
  const prior = new Prior(bin(`models/${L.prior}_${L.seed}.bin`)), kc = bin(`kc/${L.seed}.bin`), buf = bin(`learned/bl8s_${L.prior}_${L.seed}.bin`), G = new Float32Array(buf).subarray(8592), t0 = Date.now();
  for (const part of ["map", "habit"]) for (const share of SHARES) for (let d = 0; d < (share === 0 || (share === 1) ? 1 : DRAWS); d++) {
    if (part === "habit" && share === 0) continue;
    for (const [where, cfg] of [["trained", 100 + 2 * L.pair], ["unseen", 101 + 2 * L.pair]]) { const room = E.rooms.find(r => r.configuration === cfg);
      for (const [goal, g, off] of [["old", [3, 3], 7], ["new", room.moved_goal, where === "trained" ? 5 : 6]]) {
        const A = damage(stage7(prior, kc, W.spiking_config, C.gate_half0, buf), W.spiking_config, G, part, share, 7000 + 100 * d + L.seed), eps = probe(E, room, g, circuitAgent(A), off + L.seed);
        const sb = eps.map(e => [...stepsBack(e.path), +e.success, e.path.length - 1]), sum = (f, i) => sb.filter(f).reduce((s, r) => s + r[i], 0);
        rows.push({ prior: L.prior, seed: L.seed, part, share, draw: d, where, goal, n: eps.length, ok: sum(() => 1, 2), back: sum(() => 1, 0), moves: sum(() => 1, 1), back_ok: sum(r => r[2], 0), moves_ok: sum(r => r[2], 1), steps: sum(() => 1, 3) });
      } } }
  console.error(L.prior, L.seed, ((Date.now() - t0) / 1000).toFixed(0) + " s");
}
console.log(JSON.stringify({ mode, shares: SHARES, draws: DRAWS, rows }));
