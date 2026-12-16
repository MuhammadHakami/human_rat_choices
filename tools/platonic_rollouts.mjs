// Anchors for the Platonic readout, made with the page's own code: every agent of site/js/platonic.js, seeds 1000-1004,
// its trained room (pairs) and its never-seen room (test), moved and familiar goal, every start x 3 texture rotations.
//   bun tools/platonic_rollouts.mjs OUT_DIR       (writes <key>_<seed>.f32 [n x D], camera_<seed>.f32, rows.json)
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { Env, rng, pick, prepare } from "../site/js/sim.js";
import { AGENTS, build, truth, index, camera, corpus } from "../site/js/platonic.js";

const out = process.argv[2]; mkdirSync(out, { recursive: true }); writeFileSync(`${out}/corpus.json`, JSON.stringify(corpus()));
const D = new URL("../site/data/", import.meta.url), get = (f, kind) => kind === "arrayBuffer" ? (b => b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength))(readFileSync(new URL(f, D))) : JSON.parse(readFileSync(new URL(f, D)));
const E = prepare(get("env.json")), C = get("circuits.json"), rows = {};
for (const seed of C.seeds) for (const A of AGENTS) {
  const ag = await build(A.key, seed, get, C), F = [], cam = [], meta = [];
  for (const [split, cfg] of [[0, 100 + 2 * (seed % 8)], [1, 101 + 2 * (seed % 8)]]) {
    const room = E.rooms.find(r => r.configuration === cfg);
    for (const goalKind of ["moved", "familiar"]) for (let rot = 0; rot < 3; rot++) for (const [si, s] of E.starts.entries()) {
      const goal = goalKind === "moved" ? room.moved_goal : room.familiar_goal, env = new Env(E, { walkable: room.walkable, goal }, 1, () => ({ spawn: s, rotation_index: rot }));
      const u = rng(seed * 1000 + cfg * 37 + rot * 11 + si + (goalKind === "moved" ? 0 : 500)); let x = env.reset()[0];
      for (;;) {
        const w = env.w[0], o = ag.act(x), a = pick(o.p, u());
        F.push(ag.feat(o)); cam.push(camera(x)); meta.push([split, index(truth(room.walkable, w.pos, w.heading, goal, a)), goalKind === "moved" ? 1 : 0]);
        const r = env.step([a]); if (r.done[0]) break; x = r.obs[0];
      }
    }
  }
  const dim = F[0].length, buf = new Float32Array(F.length * dim); F.forEach((f, i) => buf.set(f, i * dim));
  writeFileSync(`${out}/${A.key}_${seed}.f32`, Buffer.from(buf.buffer)); rows[`${A.key}_${seed}`] = { dim, meta };
  if (A.key.startsWith("bl8")) { const cb = new Float32Array(cam.length * 144); cam.forEach((f, i) => cb.set(f, i * 144)); writeFileSync(`${out}/camera_${seed}.f32`, Buffer.from(cb.buffer)); rows[`camera_${seed}`] = { dim: 144, meta }; }
  console.log(A.key, seed, F.length, "steps, dim", dim);
}
writeFileSync(`${out}/rows.json`, JSON.stringify(rows));
