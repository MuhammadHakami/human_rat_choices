// What every layer of the shipped spiking goal-map agent puts out at every step, in 16 rooms, for two goals.  bun talk/layers.mjs OUTDIR   (no training, CPU; 5 seeds)
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { Prior, stage7, prepare, bfs, MOVES } from "../site/js/sim.js";
import { probe, circuitAgent } from "../site/js/protocol.js";
const OUT = process.argv[2], D = new URL("../site/data/", import.meta.url), J = f => JSON.parse(readFileSync(new URL(f, D))), bin = f => { const b = readFileSync(new URL(f, D)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
mkdirSync(OUT, { recursive: true }); const E = prepare(J("env.json")), C = J("circuits.json"), W = J("wall.json"), free = (w, r, c) => r >= 0 && r < 10 && c >= 0 && c < 10 && !!w[r][c];
for (const L of W.learned.filter(l => l.kind === "bl8s" && l.prior === "human_bc_wall")) {
  const V = { x: [], h1: [], h2: [], drive: [], kc: [], y: [] }, ok = [];
  for (const room of E.rooms) for (const [g, goal] of [[0, [3, 3]], [1, room.moved_goal]]) {
    const A = stage7(new Prior(bin(`models/${L.prior}_${L.seed}.bin`)), bin(`kc/${L.seed}.bin`), W.spiking_config, C.gate_half0, bin(`learned/bl8s_${L.prior}_${L.seed}.bin`)), f0 = A.forward.bind(A), log = [], dist = bfs(room.walkable, goal);
    A.forward = x => { const f = f0(x); log.push([x, f, Float64Array.from(A.hippo.D)]); return f; };
    const eps = probe(E, room, goal, circuitAgent(A), 900 + L.seed); let q = 0; ok.push([room.configuration, g, eps.filter(e => e.success).length]);
    for (const e of eps) for (let t = 0; t < e.actions.length; t++, q++) {
      const [x, f, d] = log[q], [r, c] = e.path[t], h = t ? MOVES[e.actions[t - 1]] : e.heading0 ?? null, here = dist.get(r * 10 + c), n = k => [r + MOVES[k][0], c + MOVES[k][1]];
      V.x.push(...x); V.h1.push(...f.h1); V.h2.push(...f.h); V.drive.push(...d); const z = new Uint8Array(2048); for (const j of f.z.i) z[j] = 1; V.kc.push(z);
      const open = [0, 1, 2, 3].map(k => +free(room.walkable, ...n(k))), good = [0, 1, 2, 3].map(k => +(open[k] && dist.get(n(k)[0] * 10 + n(k)[1]) < here));
      V.y.push(room.configuration, g, r, c, t ? e.actions[t - 1] : -1, ...open, ...good, e.actions[t]);                    // 14 labels
    }
    if (q !== log.length) throw new Error("steps do not line up");
  }
  for (const k of ["x", "h1", "h2", "drive", "y"]) writeFileSync(`${OUT}/${L.seed}_${k}.f32`, Float32Array.from(V[k])); writeFileSync(`${OUT}/${L.seed}_kc.u8`, Buffer.concat(V.kc)); console.log(L.seed, V.kc.length, "steps;", ok.reduce((s, o) => s + o[2], 0), "of", 30 * ok.length, "arrive");
}
