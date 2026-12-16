// Platonic readout in the browser code vs the Python record (tools/build_site_platonic.py): same rollouts, same maps, the
// nearest description per attribute on the first 200 never-seen-room steps of every agent and seed.
//   bun site/test/platonic.mjs        (or node)
import { readFileSync } from "node:fs";
import { Env, rng, pick, prepare } from "../js/sim.js";
import { AGENTS, build, reader, half, CORP, KEYS, argmax } from "../js/platonic.js";
const D = new URL("../data/", import.meta.url), raw = f => (b => b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength))(readFileSync(new URL(f, D)));
const get = (f, kind) => kind === "arrayBuffer" ? raw(f) : JSON.parse(readFileSync(new URL(f, D)));
const E = prepare(get("env.json")), C = get("circuits.json"), P = get("platonic/platonic.json"), dirs = half(raw("platonic/dirs.f16"));
const REF = JSON.parse(readFileSync(new URL("platonic_ref.json", import.meta.url)));
if (JSON.stringify(P.corpora) !== JSON.stringify(CORP)) throw new Error("corpora differ between page and record");
let all = 0, same = 0;
for (const seed of C.seeds) for (const A of AGENTS) {
  const name = `${A.key}_${seed}`, ag = await build(A.key, seed, get, C), read = reader(raw(`platonic/${name.replace("@", "-")}.bin`), P.maps[name], dirs), got = [];
  const room = E.rooms.find(r => r.configuration === 101 + 2 * (seed % 8)), goal = room.moved_goal;          // first test episodes: moved goal, rot 0, starts in order
  outer: for (let rot = 0; rot < 3; rot++) for (const [si, s] of E.starts.entries()) {
    const env = new Env(E, { walkable: room.walkable, goal }, 1, () => ({ spawn: s, rotation_index: rot })), u = rng(seed * 1000 + room.configuration * 37 + rot * 11 + si); let x = env.reset()[0];
    for (;;) { const o = ag.act(x), a = pick(o.p, u()), r = read(ag.feat(o)); got.push(r); if (got.length === 200) break outer; const st = env.step([a]); if (st.done[0]) break; x = st.obs[0]; }
  }
  let ok = 0; got.forEach((r, i) => KEYS.forEach(q => { all++; const m = argmax(r[q]) === REF[name][q][i]; same += m; ok += m; }));
  console.log(name.padEnd(20), `${(100 * ok / (got.length * KEYS.length)).toFixed(1)}% of readouts identical`);
}
console.log(`all: ${same}/${all}`); if (same / all < .995) throw new Error("browser readout differs from the record"); console.log("platonic ok");
