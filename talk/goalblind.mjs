// One reward in a new place: is any layer's output informed?  The goal map gets ONE write (its own rule), nothing else changes.  bun talk/goalblind.mjs OUTDIR  (after layers.mjs)
import { readFileSync, writeFileSync } from "node:fs";
import { Prior, stage7, prepare, Hippo, bfs, rng, MOVES } from "../site/js/sim.js";
import { probe, circuitAgent } from "../site/js/protocol.js";
const OUT = process.argv[2], D = new URL("../site/data/", import.meta.url), J = f => JSON.parse(readFileSync(new URL(f, D))), bin = f => { const b = readFileSync(new URL(f, D)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
const E = prepare(J("env.json")), C = J("circuits.json"), W = J("wall.json"), cfg = W.spiking_config;
for (const L of W.learned.filter(l => l.kind === "bl8s" && l.prior === "human_bc_wall")) {
  const V = { x: [], h1: [], h2: [], drive: [], kc: [], y: [] }; let ok = 0, n = 0; const u = rng(60 + L.seed);
  for (const room of E.rooms) { const from = bfs(room.walkable, room.moved_goal), cells = [...from.keys()].filter(s => { const r = Math.floor(s / 10), c = s % 10; return [[3, 3], room.moved_goal, ...E.starts].every(g => Math.abs(g[0] - r) + Math.abs(g[1] - c) >= (E.starts.includes(g) ? 1 : 4)); });
    for (let k = 0; k < 2 && cells.length; k++) { const s = cells.splice(Math.floor(u() * cells.length), 1)[0], goal = [Math.floor(s / 10), s % 10], dist = bfs(room.walkable, goal), G = Float64Array.from({ length: 100 }, (_, q) => cfg.eta_g * Math.exp(-((Math.floor(q / 10) - goal[0]) ** 2 + (q % 10 - goal[1]) ** 2) / (2 * cfg.sigma ** 2)));
      const A = stage7(new Prior(bin(`models/${L.prior}_${L.seed}.bin`)), bin(`kc/${L.seed}.bin`), cfg, C.gate_half0, bin(`learned/bl8s_${L.prior}_${L.seed}.bin`)); A.hippo = new Hippo(cfg, G);
      const f0 = A.forward.bind(A), log = []; A.forward = x => { const f = f0(x); log.push([x, f, Float64Array.from(A.hippo.D)]); return f; };
      const eps = probe(E, room, goal, circuitAgent(A), 300 + L.seed); let q = 0; ok += eps.filter(e => e.success).length; n += eps.length;
      for (const e of eps) for (let t = 0; t < e.actions.length; t++, q++) { const [x, f, d] = log[q], [r, c] = e.path[t], here = dist.get(r * 10 + c); V.x.push(...x); V.h1.push(...f.h1); V.h2.push(...f.h); V.drive.push(...d); const z = new Uint8Array(2048); for (const j of f.z.i) z[j] = 1; V.kc.push(z);
        V.y.push(room.configuration, ...MOVES.map(m => +((dist.get((r + m[0]) * 10 + c + m[1]) ?? 99) < here && r + m[0] >= 0 && r + m[0] < 10 && c + m[1] >= 0 && c + m[1] < 10))); }
    } }
  for (const k of ["x", "h1", "h2", "drive", "y"]) writeFileSync(`${OUT}/new${L.seed}_${k}.f32`, Float32Array.from(V[k])); writeFileSync(`${OUT}/new${L.seed}_kc.u8`, Buffer.concat(V.kc)); console.log(L.seed, V.kc.length, "steps; one write, arrive", ok, "of", n);
}
