// Inputs for the GPU twin of the page simulator (tools/twin.py): every camera feature vector the rooms can show, and
// step-by-step reference traces of every agent (teacher forcing: the twin replays these actions and must match x, logits, drive).
//   bun tools/twin_export.mjs OUT_DIR      (frames.f32 [16 rooms x 100 cells x 4 headings x 3 rotations x 144], trace_<agent>_<seed>.json)
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { Env, rng, pick, prepare, MOVES } from "../site/js/sim.js";
import { AGENTS, build } from "../site/js/platonic.js";

const out = process.argv[2]; mkdirSync(out, { recursive: true });
const D = new URL("../site/data/", import.meta.url), get = (f, kind) => kind === "arrayBuffer" ? (b => b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength))(readFileSync(new URL(f, D))) : JSON.parse(readFileSync(new URL(f, D)));
const E = prepare(get("env.json")), C = get("circuits.json");
const F = new Float32Array(E.rooms.length * 100 * 4 * 3 * 144);
E.rooms.forEach((room, ri) => { const env = new Env(E, { walkable: room.walkable, goal: room.moved_goal }, 1, () => ({ spawn: E.starts[0], rotation_index: 0 }));
  for (let s = 0; s < 100; s++) { const cell = [Math.floor(s / 10), s % 10]; if (!room.walkable[cell[0]][cell[1]]) continue;
    for (let hd = 0; hd < 4; hd++) for (let rot = 0; rot < 3; rot++) F.set(env.frame(cell, MOVES[hd], rot).feat, (((ri * 100 + s) * 4 + hd) * 3 + rot) * 144); } });
writeFileSync(`${out}/frames.f32`, Buffer.from(F.buffer)); writeFileSync(`${out}/rooms.json`, JSON.stringify(E.rooms.map(r => r.configuration)));
for (const seed of C.seeds) for (const A of AGENTS) {
  const ag = await build(A.key, seed, get, C), eps = [];
  for (const cfg of [100 + 2 * (seed % 8), 101 + 2 * (seed % 8)]) for (const gk of ["moved", "familiar"]) for (const [si, s] of E.starts.slice(0, 4).entries()) {
    const room = E.rooms.find(r => r.configuration === cfg), goal = gk === "moved" ? room.moved_goal : room.familiar_goal, rot = si % 3;
    const env = new Env(E, { walkable: room.walkable, goal }, 1, () => ({ spawn: s, rotation_index: rot })), u = rng(seed + cfg + si); let x = env.reset()[0]; const ep = { cfg, goal, spawn: s, rot, steps: [] };
    for (;;) { const o = ag.act(x), a = pick(o.p, u()); ep.steps.push({ x: Array.from(x), lg: Array.from(o.lg), a, D: ag.L ? Array.from(ag.L.hippo.D) : null }); const r = env.step([a]); if (r.done[0]) break; x = r.obs[0]; }
    eps.push(ep);
  }
  writeFileSync(`${out}/trace_${A.key.replace("@", "-")}_${seed}.json`, JSON.stringify(eps));
}
console.log("frames", F.length / 144, "traces", C.seeds.length * AGENTS.length);
