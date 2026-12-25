// The missing wire: does telling the goal map what the eye sees help?   bun tools/eye_to_map.mjs pilot|test > out.json   (shipped agents, nothing else retrained, CPU)
// Eye: one linear unit on the 144 pooled pixels after light adaptation (each pixel minus its running mean, over its running spread), "the cell ahead is a wall". It learns by a local delta rule while the agent babbles (random moves) in the ONE room it was
// trained in; its teacher is the agent's own bump. Wire: when the unit fires, the map closes the link ahead of the believed place, exactly as a bump does, and replans.
// Arms: none (the shipped agent), wire, sham (the same unit, shown the pixels of a random other moment of the babbling), truth (the wire fed the real wall: its ceiling).
import { readFileSync } from "node:fs";
import { Prior, stage7, prepare, Env, Hippo, wave, rng, bfs, MOVES } from "../site/js/sim.js";
import { probe, circuitAgent } from "../site/js/protocol.js";
const D = new URL("../site/data/", import.meta.url), J = f => JSON.parse(readFileSync(new URL(f, D))), bin = f => { const b = readFileSync(new URL(f, D)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
const mode = process.argv[2], E = prepare(J("env.json")), C = J("circuits.json"), W = J("wall.json"), BABBLE = 8192, LR = .03, SURE = 1, sig = z => 1 / (1 + Math.exp(-z));
const lastMove = x => { for (let a = 0; a < 4; a++) if (x[146 + a] > .5) return a; return -1; }, place = x => { let c = 0; for (let s = 1; s < 100; s++) if (x[150 + s] > x[150 + c]) c = s; return c; };

const adapt = (x, mu, va) => Float64Array.from({ length: 144 }, (_, i) => (x[i] - mu[i]) / (Math.sqrt(va[i]) + .01));
function babble(room, seed) {                                                     // the eye's only lesson: 8,192 random moves in the room it knows
  const u = rng(seed), env = new Env(E, { walkable: room.walkable, goal: [-1, -1] }, 1, () => ({ spawn: E.starts[Math.floor(u() * 10)], rotation_index: Math.floor(u() * 3) })), w = new Float64Array(145), mu = new Float64Array(144), va = new Float64Array(144).fill(.01), seen = []; let x = env.reset()[0], bumps = 0, n = 0;
  for (let t = 0; t < BABBLE; t++) {
    for (let i = 0; i < 144; i++) { const k = 1 / Math.min(t + 2, 500), d = x[i] - mu[i]; mu[i] += k * d; va[i] += k * (d * d - va[i]); }
    const p = adapt(x, mu, va), h = lastMove(x), a = Math.floor(u() * 4), o = env.step([a]), y = env.w[0].contact;
    if (!o.done[0] && a === h) { let z = w[144]; for (let i = 0; i < 144; i++) z += w[i] * p[i]; const e = LR * (+y - sig(z)); for (let i = 0; i < 144; i++) w[i] += e * p[i]; w[144] += e; n++; bumps += +y; }   // moved where it was looking: the outcome labels the view
    seen.push(x.slice(0, 144)); x = o.obs[0];
  }
  return { w, mu, va, seen, n, bumps };
}
class Wired extends Hippo {
  constructor(cfg, G, eye, sham, seed, truth) { super(cfg, G); this.truth = truth; this.eye = eye; this.sham = sham; this.u = rng(seed); }
  drive(x) {
    const a = lastMove(x), fresh = !(this.prev && this.prev.every((y, i) => y === x[i]));
    if (this.eye && fresh && a >= 0 && x[144] < .5) {
      const v = adapt(this.sham ? this.eye.seen[Math.floor(this.u() * this.eye.seen.length)] : x, this.eye.mu, this.eye.va); let z = this.eye.w[144]; for (let i = 0; i < 144; i++) z += this.eye.w[i] * v[i];
      const c = place(x), q = c * 4 + a; if (this.truth) z = this.truth[Math.floor(c / 10) + MOVES[a][0]]?.[c % 10 + MOVES[a][1]] ? -9 : 9;
      if (z > SURE && this.open[q]) { this.open[q] = 0; this.v = wave(this.open, this.Ge, this.gam); }
    }
    return super.drive(x);
  }
}
const rows = [];
for (const L of W.learned.filter(l => l.kind === "bl8s" && ((l.prior === "human_bc_wall" && l.seed === 1000) === (mode === "pilot")))) {
  const buf = bin(`learned/bl8s_${L.prior}_${L.seed}.bin`), G = new Float32Array(buf).subarray(8592), home = E.rooms.find(r => r.configuration === 100 + 2 * L.pair), eye = babble(home, 4000 + L.seed);
  for (const room of E.rooms.filter(r => r !== home)) for (const [g, goal] of [["old", [3, 3]], ["new", room.moved_goal]]) for (const arm of ["none", "wire", "sham", "truth"]) {
    const A = stage7(new Prior(bin(`models/${L.prior}_${L.seed}.bin`)), bin(`kc/${L.seed}.bin`), W.spiking_config, C.gate_half0, buf); A.hippo = new Wired(W.spiking_config, G, arm === "none" ? null : eye, arm === "sham", 77 + L.seed, arm === "truth" ? room.walkable : null);
    const dist = bfs(room.walkable, goal), eps = probe(E, room, goal, circuitAgent(A), 500 + L.seed), s = f => eps.reduce((q, e) => q + f(e), 0);
    rows.push({ prior: L.prior, seed: L.seed, home: home.configuration, room: room.configuration, goal: g, arm, n: eps.length, ok: s(e => +e.success), moves: s(e => e.actions.length), bumps: s(e => e.actions.length - e.travelled), shortest: s(e => dist.get(e.spawn[0] * 10 + e.spawn[1])) });
  }
  const t = a => rows.filter(r => r.arm === a && r.seed === L.seed && r.prior === L.prior).reduce((q, r) => [q[0] + r.ok, q[1] + r.bumps, q[2] + r.moves, q[3] + r.n], [0, 0, 0, 0]); console.error(L.prior, L.seed, "eye lessons", eye.n, "bumps", eye.bumps, ["none", "wire", "sham", "truth"].map(a => { const q = t(a); return `${a}: ok ${(100 * q[0] / q[3]).toFixed(1)}% bumps/trial ${(q[1] / q[3]).toFixed(2)} moves/trial ${(q[2] / q[3]).toFixed(2)}`; }).join(" | "));
}
console.log(JSON.stringify({ mode, babble: BABBLE, lr: LR, sure: SURE, rows }));
