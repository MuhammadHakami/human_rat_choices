// One real decision, layer by layer, for the opening and the network scenes: the same agent, room and cell that tools/kc_snapshot.mjs uses, followed for a whole trial.  bun talk/moment.mjs > talk/build/moment.json
import { readFileSync } from "node:fs";
import { Prior, Env, stage7, prepare, softmax, Hippo, wave, rng } from "../site/js/sim.js";
const D = new URL("../site/data/", import.meta.url), J = f => JSON.parse(readFileSync(new URL(f, D))), bin = f => { const b = readFileSync(new URL(f, D)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); }, R = (a, k = 3) => Array.from(a, v => +v.toFixed(k));
const E = prepare(J("env.json")), C = J("circuits.json"), W = J("wall.json"), s = 1003, p = "human_bc_wall", L = stage7(new Prior(bin(`models/${p}_${s}.bin`)), bin(`kc/${s}.bin`), W.spiking_config, C.gate_half0, bin(`learned/bl8s_${p}_${s}.bin`));
const room = E.rooms.find(r => r.configuration === 107);
// the registered wire of tools/eye_to_map.mjs (same eye, same lessons, same rule), for this one agent
const adapt = (x, e) => Float64Array.from({ length: 144 }, (_, i) => (x[i] - e.mu[i]) / (Math.sqrt(e.va[i]) + .01)), last = x => [0, 1, 2, 3].find(a => x[146 + a] > .5) ?? -1;
const eye = (() => { const u = rng(4000 + s), home = E.rooms.find(r => r.configuration === 106), env = new Env(E, { walkable: home.walkable, goal: [-1, -1] }, 1, () => ({ spawn: E.starts[Math.floor(u() * 10)], rotation_index: Math.floor(u() * 3) })), e = { w: new Float64Array(145), mu: new Float64Array(144), va: new Float64Array(144).fill(.01) }; let x = env.reset()[0];
  for (let t = 0; t < 8192; t++) { for (let i = 0; i < 144; i++) { const k = 1 / Math.min(t + 2, 500), d = x[i] - e.mu[i]; e.mu[i] += k * d; e.va[i] += k * (d * d - e.va[i]); } const q = adapt(x, e), h = last(x), a = Math.floor(u() * 4), o = env.step([a]), y = env.w[0].contact;
    if (!o.done[0] && a === h) { let z = e.w[144]; for (let i = 0; i < 144; i++) z += e.w[i] * q[i]; const g = .03 * (+y - 1 / (1 + Math.exp(-z))); for (let i = 0; i < 144; i++) e.w[i] += g * q[i]; e.w[144] += g; } x = o.obs[0]; } return e; })();
class Wired extends Hippo { drive(x) { const a = last(x); if (a >= 0 && x[144] < .5 && !(this.prev && this.prev.every((y, i) => y === x[i]))) { const v = adapt(x, eye); let z = eye.w[144]; for (let i = 0; i < 144; i++) z += eye.w[i] * v[i]; this.saw = z; let c = 0; for (let q = 1; q < 100; q++) if (x[150 + q] > x[150 + c]) c = q; if (z > 1 && this.open[c * 4 + a]) { this.open[c * 4 + a] = 0; this.v = wave(this.open, this.Ge, this.gam); } } return super.drive(x); } }
function trial(hippo) {
  if (hippo) L.hippo = hippo; L.hippo.reset(); L.hippo.prev = null; const env = new Env(E, { walkable: room.walkable, goal: [3, 3] }, 1, () => ({ spawn: E.starts[0], rotation_index: 0 })), steps = []; let x = env.reset()[0];
  for (let t = 0; t < 45; t++) {
    const w = env.w[0], f = L.forward(x), P = softmax(f.lg), a = P.indexOf(Math.max(...P)), hd = L.prior.heads(f.h);                                // the likeliest move, so the film needs no dice
    steps.push({ pos: w.pos, heading: w.heading, img: R(env.frame(w.pos, w.heading, w.rot).img), x: R(x), h1: R(f.h1), h2: R(f.h), kc: [...f.z.i], cortex: R(hd.lg), map: R(L.hippo.D), v: R(L.hippo.v, 5), open: [...L.hippo.open], Ge: R(L.hippo.Ge, 5), lg: R(f.lg), p: R(P), a, saw: L.hippo.saw ?? null });
    const o = env.step([a]); x = o.obs[0]; if (o.done[0]) { steps.push({ pos: env.completed[0].path.at(-1) }); break; }
  } return steps;
}
const steps = trial(), wired = trial(new Wired(W.spiking_config, L.hippo.G));
console.log(JSON.stringify({ walk: room.walkable, goal: [3, 3], gamma: W.spiking_config.gamma_h, G: R(L.hippo.G, 5), W1: R(L.prior.W1, 2), W2: R(L.prior.W2, 2), steps, wired }));
