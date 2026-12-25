// The missing explorer: can the shipped agents find a goal that lies off their map?   bun tools/explorer.mjs pilot|test [AGENT] > out.json   (nothing retrained, CPU)
// Task: the leakage audit's (site/test/leakage.mjs): a never-seen room, the goal four or more cells from every remembered goal, 45 moves a try, and nobody tells the agent.
// Here the goal stays put for up to TRIES tries from different starts, so an agent that remembers where it has looked can gain from try to try.
// Explorer: memory first. A remembered place that turns out empty is spent (the shipped dopamine dip; a bump or a seen gap now spends the blocked place too). When less than a quarter of the strongest memory is left, the map runs on novelty alone:
//   every place carries a value until the agent has stood there or found it blocked, and the map's own rule spreads it, so the agent walks to the nearest place it has not been. Novelty lasts across tries (hippocampal novelty that habituates).
// Eyes: the registered wire of tools/eye_to_map.mjs, taught by the agent's own bumps in its home room; it also marks a seen gap as nothing to look for.
import { readFileSync } from "node:fs";
import { Prior, stage7, prepare, Env, Hippo, wave, rng, pick, bfs, MOVES, NXT } from "../site/js/sim.js";
import { circuitAgent, frozenAgent } from "../site/js/protocol.js";
const KN = new Map(), kern = (c, s) => { if (!KN.has(c)) KN.set(c, Float64Array.from({ length: 100 }, (_, x) => Math.exp(-((Math.floor(x / 10) - Math.floor(c / 10)) ** 2 + (x % 10 - c % 10) ** 2) / (2 * s * s)))); return KN.get(c); };
const D = new URL("../site/data/", import.meta.url), J = f => JSON.parse(readFileSync(new URL(f, D))), bin = f => { const b = readFileSync(new URL(f, D)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
const mode = process.argv[2], E = prepare(J("env.json")), C = J("circuits.json"), W = J("wall.json"), BABBLE = 8192, LR = .03, SURE = 1, TRIES = 8, SEQ = 10, SPENT = .25, sig = z => 1 / (1 + Math.exp(-z)), man = (a, b) => Math.abs(a[0] - b[0]) + Math.abs(a[1] - b[1]);
const lastMove = x => { for (let a = 0; a < 4; a++) if (x[146 + a] > .5) return a; return -1; }, place = x => { let c = 0; for (let s = 1; s < 100; s++) if (x[150 + s] > x[150 + c]) c = s; return c; }, adapt = (x, mu, va) => Float64Array.from({ length: 144 }, (_, i) => (x[i] - mu[i]) / (Math.sqrt(va[i]) + .01));
function babble(room, seed) {                                                     // as in tools/eye_to_map.mjs
  const u = rng(seed), env = new Env(E, { walkable: room.walkable, goal: [-1, -1] }, 1, () => ({ spawn: E.starts[Math.floor(u() * 10)], rotation_index: Math.floor(u() * 3) })), w = new Float64Array(145), mu = new Float64Array(144), va = new Float64Array(144).fill(.01); let x = env.reset()[0];
  for (let t = 0; t < BABBLE; t++) {
    for (let i = 0; i < 144; i++) { const k = 1 / Math.min(t + 2, 500), d = x[i] - mu[i]; mu[i] += k * d; va[i] += k * (d * d - va[i]); }
    const p = adapt(x, mu, va), h = lastMove(x), a = Math.floor(u() * 4), o = env.step([a]), y = env.w[0].contact;
    if (!o.done[0] && a === h) { let z = w[144]; for (let i = 0; i < 144; i++) z += w[i] * p[i]; const e = LR * (+y - sig(z)); for (let i = 0; i < 144; i++) w[i] += e * p[i]; w[144] += e; }
    x = o.obs[0];
  }
  return { w, mu, va };
}
class Explorer extends Hippo {
  constructor(cfg, G, search, eye) { super(cfg, G); this.search = search; this.eye = eye; this.forget(); }
  forget() { this.N = new Float64Array(100).fill(1); }                            // a new goal: everywhere is worth a look again
  empty(c) { const K = kern(c, this.sig); this.Ge = this.Ge.map((g, s) => g * (1 - K[s])); this.N[c] = 0; }
  drive(x) {
    if (this.prev && this.prev.every((y, i) => y === x[i])) return this.D;
    const a = lastMove(x), c = place(x); let see = false;
    if (this.eye && a >= 0 && x[144] < .5) { const v = adapt(x, this.eye.mu, this.eye.va); let z = this.eye.w[144]; for (let i = 0; i < 144; i++) z += this.eye.w[i] * v[i]; see = z > SURE && this.open[c * 4 + a]; if (see) this.open[c * 4 + a] = 0; }
    if (!this.search) { if (see) this.v = wave(this.open, this.Ge, this.gam); return super.drive(x); }
    super.drive(x); this.N[c] = 0;                                                // the shipped map's own dips, bumps and reset; its drive is replaced below
    if (a >= 0 && (x[144] > .5 || see) && NXT[c * 4 + a] !== c) this.empty(NXT[c * 4 + a]);
    const spent = Math.max(...this.Ge) < SPENT * Math.max(...this.G), src = spent ? (this.N.some(v => v > 0) ? this.N : (this.forget(), this.N)) : this.Ge; this.v = wave(this.open, src, this.gam);
    const b = x.subarray(150, 250), v = this.v, Q = new Float64Array(4);
    if (Math.max(...v) > 0) { const q = [0, 1, 2, 3].map(k => { let s = 0; for (let y = 0; y < 100; y++) s += b[y] * (this.open[y * 4 + k] ? v[NXT[y * 4 + k]] : v[y]); return s; }), m = Math.max(...q); for (let k = 0; k < 4; k++) Q[k] = Math.max(Math.log(Math.max(q[k], 1e-300) / m) / -Math.log(this.gam), -10); }
    return this.D = Q;
  }
}
function tries(room, goal, act, seed, onNew) {                                    // SEQ goals' worth of tries: a start is drawn for each try; returns the try that found the goal (0: none), moves and bumps
  const u = rng(seed), out = []; for (let q = 0; q < SEQ; q++) {
    onNew?.(); let found = 0, moves = 0, bumps = 0; for (let k = 1; k <= TRIES && !found; k++) {
      const st = { spawn: E.starts[Math.floor(u() * 10)], rotation_index: Math.floor(u() * 3) }, env = new Env(E, { walkable: room.walkable, goal }, 1, () => st); let x = env.reset()[0];
      while (!env.completed.length) x = env.step([pick(act(x).p, u())]).obs[0];
      const e = env.completed[0]; moves += e.actions.length; bumps += e.actions.length - e.travelled; if (e.success) found = k;
    } out.push([found, moves, bumps]);
  } return out;
}
const rows = [], ARMS = (process.env.ARMS ?? "shipped,explorer,explorer+wire,ppo").split(","), who = process.argv[3];
for (const L of W.learned.filter(l => l.kind === "bl8s" && ((l.prior === "human_bc_wall" && l.seed === 1000) === (mode === "pilot")) && (!who || `${l.prior}_${l.seed}` === who))) {
  const buf = bin(`learned/bl8s_${L.prior}_${L.seed}.bin`), G = new Float32Array(buf).subarray(8592), home = E.rooms.find(r => r.configuration === 100 + 2 * L.pair), eye = babble(home, 4000 + L.seed), mem = [[3, 3], home.moved_goal];
  for (const room of E.rooms.filter(r => r !== home)) {
    const reach = bfs(room.walkable, E.starts.find(s => room.walkable[s[0]][s[1]]) ?? E.starts[0]), far = []; for (let r = 0; r < 10; r++) for (let c = 0; c < 10; c++) if (room.walkable[r][c] && reach.has(r * 10 + c) && !E.starts.some(s => s[0] === r && s[1] === c) && mem.every(m => man(m, [r, c]) >= 4)) far.push([r, c]);
    const goal = far[(L.seed * 7 + L.prior.length + room.configuration) % far.length];
    for (const [g, gl] of [["far", goal], ["old", [3, 3]]]) for (const arm of ARMS) {
      let act, hip; if (arm === "ppo") act = frozenAgent(new Prior(bin(`learned/ppo_${L.prior}_${L.seed}.bin`)));
      else { const A = stage7(new Prior(bin(`models/${L.prior}_${L.seed}.bin`)), bin(`kc/${L.seed}.bin`), W.spiking_config, C.gate_half0, buf); hip = A.hippo = new Explorer(W.spiking_config, G, arm.startsWith("explorer"), arm.endsWith("wire") ? eye : null); act = circuitAgent(A); }
      rows.push({ prior: L.prior, seed: L.seed, room: room.configuration, goal: g, cell: gl, arm, tries: tries(room, gl, act, 900 + L.seed + room.configuration, () => hip?.forget()) });
    }
  }
  const t = (g, a) => { const q = rows.filter(r => r.arm === a && r.goal === g && r.seed === L.seed && r.prior === L.prior).flatMap(r => r.tries), f = k => (100 * q.filter(v => v[0] > 0 && v[0] <= k).length / q.length).toFixed(0); return `${a} ${f(1)}/${f(3)}/${f(8)}%`; }; console.error(L.prior, L.seed, "found within 1/3/8 tries | far:", ARMS.map(a => t("far", a)).join(", "), "| old:", ARMS.map(a => t("old", a)).join(", "));
}
console.log(JSON.stringify({ mode, tries: TRIES, sequences: SEQ, spent: SPENT, rows }));
