// One decision inside the spiking circuit: which of the 2,048 Kenyon cells fire, the goal map and its wavefront.  bun tools/kc_snapshot.mjs > out.json
import { readFileSync } from "node:fs";
import { Prior, Env, stage7, prepare } from "../site/js/sim.js";
const D = new URL("../site/data/", import.meta.url), J = f => JSON.parse(readFileSync(new URL(f, D))), bin = f => { const b = readFileSync(new URL(f, D)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
const E = prepare(J("env.json")), C = J("circuits.json"), W = J("wall.json"), s = 1003, p = "human_bc_wall", L = stage7(new Prior(bin(`models/${p}_${s}.bin`)), bin(`kc/${s}.bin`), W.spiking_config, C.gate_half0, bin(`learned/bl8s_${p}_${s}.bin`));
const room = E.rooms.find(r => r.configuration === 107), env = new Env(E, { walkable: room.walkable, goal: [3, 3] }, 1, () => ({ spawn: E.starts[0], rotation_index: 0 })); const x = env.reset()[0], f = L.forward(x);
console.log(JSON.stringify({ cells: [...f.z.i], K: 2048, G: Array.from(L.hippo.G, v => +v.toFixed(4)), v: Array.from(L.hippo.v, v => +v.toFixed(5)), walk: room.walkable, start: E.starts[0] }));
