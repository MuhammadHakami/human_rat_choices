// Does it learn faster the more it knows?   bun tools/life_explorer.mjs pilot|test [AGENT] > out.json   (CPU; no weights change, the goal map writes one bump per reward as in the paper's circuit)
// One life: one never-seen room, eight goals one after the other. The goal moves without notice; the agent looks until it finds it (tries of 45 moves, new start each try), one reward writes it on the map, and the goal moves again.
// Measured: moves until goal k is first found (k = 1 to 8), and at the end whether each of the eight is still reached within one try.
// Arms: explorer (tools/explorer.mjs, eyes on; believed gaps are forgotten after every try, as in the shipped map), room (the same, but gaps it has bumped into or seen stay on the map for the rest of the life),
//   In all arms a place found empty stays spent until the next reward, also across tries, and with nothing remembered the agent searches at once.
//   room+trust (and it learns one number, how often a remembered place still pays after a disappointment; when that is low it stops checking all old places first and searches near to far).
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
  constructor(cfg, G, search, eye) { super(cfg, G); this.search = search; this.eye = eye; this.trust = 1; this.keep = false; this.learnTrust = false; this.forget(); }
  forget() { this.N = new Float64Array(100).fill(1); this.dip = new Float64Array(100).fill(1); }                            // a new goal: everywhere is worth a look again
  empty(c) { const K = kern(c, this.sig); for (let s = 0; s < 100; s++) this.dip[s] *= 1 - K[s]; this.Ge = this.Ge.map((g, s) => g * (1 - K[s])); this.N[c] = 0; }
  drive(x) {
    if (this.prev && this.prev.every((y, i) => y === x[i])) return this.D;
    const a = lastMove(x), c = place(x); let see = false;
    if (this.eye && a >= 0 && x[144] < .5) { const v = adapt(x, this.eye.mu, this.eye.va); let z = this.eye.w[144]; for (let i = 0; i < 144; i++) z += this.eye.w[i] * v[i]; see = z > SURE && this.open[c * 4 + a]; if (see) this.open[c * 4 + a] = 0; }
    if (!this.search) { if (see) this.v = wave(this.open, this.Ge, this.gam); return super.drive(x); }
    const known = this.keep && a < 0 ? Uint8Array.from(this.open) : null; super.drive(x); if (a < 0) this.Ge = this.G.map((g, s) => g * this.dip[s]); if (known) for (let q = 0; q < 400; q++) this.open[q] = Math.min(this.open[q], known[q]); this.N[c] = 0;                                                // the shipped map's own dips, bumps and reset; its drive is replaced below
    if (a >= 0 && (x[144] > .5 || see) && NXT[c * 4 + a] !== c) this.empty(NXT[c * 4 + a]);
    const spent = Math.max(...this.Ge) <= SPENT * Math.max(...this.G) || (this.learnTrust && this.trust < .5), src = spent ? (this.N.some(v => v > 0) ? this.N : (this.forget(), this.N)) : this.Ge; this.v = wave(this.open, src, this.gam);
    const b = x.subarray(150, 250), v = this.v, Q = new Float64Array(4);
    if (Math.max(...v) > 0) { const q = [0, 1, 2, 3].map(k => { let s = 0; for (let y = 0; y < 100; y++) s += b[y] * (this.open[y * 4 + k] ? v[NXT[y * 4 + k]] : v[y]); return s; }), m = Math.max(...q); for (let k = 0; k < 4; k++) Q[k] = Math.max(Math.log(Math.max(q[k], 1e-300) / m) / -Math.log(this.gam), -10); }
    return this.D = Q;
  }
}
  // one reward writes a bump on the map (the shipped rule: G = max(G, eta K)); finding the goal ends the search
function write(h, c) { const K = kern(c, h.sig); h.G = h.G.map((g, x) => Math.max(g, W.spiking_config.eta_g * K[x])); }
function life(room, goals, A, u) {
  const h = A.hippo, act = circuitAgent(A), old = []; h.G = new Float64Array(100); h.trust = 1; h.open = Uint8Array.from(h.open).fill(1); h.reset(); const fresh = Uint8Array.from(h.open), out = [];
  const one = goal => { const st = { spawn: E.starts[Math.floor(u() * 10)], rotation_index: Math.floor(u() * 3) }, env = new Env(E, { walkable: room.walkable, goal }, 1, () => st); let x = env.reset()[0]; while (!env.completed.length) x = env.step([pick(act(x).p, u())]).obs[0]; return env.completed[0]; };
  for (const g of goals) {
    h.forget(); let moves = 0, bumps = 0, tries = 0, seen = new Set(), ok = false; while (!ok && tries < 12) { const e = one(g); tries++; moves += e.actions.length; bumps += e.actions.length - e.travelled; e.path.forEach(p => seen.add(String(p))); ok = e.success; }
    const checked = old.filter(o => seen.has(String(o))).length; if (checked) h.trust *= .7 ** checked;      // old places that no longer pay lower the trust; one that pays would restore it
    out.push({ moves, bumps, tries, ok }); if (ok) write(h, g[0] * 10 + g[1]); old.push(g);
  }
  const lt = h.learnTrust, open = Uint8Array.from(h.open), recall = []; h.learnTrust = false; for (const g of goals) { let k = 0; for (let i = 0; i < 6; i++) { h.open.set(open); h.forget(); k += +one(g).success; } recall.push(k / 6); } h.learnTrust = lt; return { out, recall };
}
const rows = [], ARMS = (process.env.ARMS ?? "explorer,room,room+trust").split(","), who = process.argv[3], LIVES = +(process.env.LIVES ?? 2);
for (const L of W.learned.filter(l => l.kind === "bl8s" && ((l.prior === "human_bc_wall" && l.seed === 1000) === (mode === "pilot")) && (!who || `${l.prior}_${l.seed}` === who))) {
  const buf = bin(`learned/bl8s_${L.prior}_${L.seed}.bin`), home = E.rooms.find(r => r.configuration === 100 + 2 * L.pair), eye = babble(home, 4000 + L.seed);
  for (const room of E.rooms.filter(r => r !== home)) for (let l = 0; l < LIVES; l++) {
    const u0 = rng(31 * L.seed + 7 * room.configuration + l), reach = bfs(room.walkable, E.starts.find(s => room.walkable[s[0]][s[1]]) ?? E.starts[0]), cells = []; for (let r = 0; r < 10; r++) for (let c = 0; c < 10; c++) if (room.walkable[r][c] && reach.has(r * 10 + c) && !E.starts.some(s => s[0] === r && s[1] === c)) cells.push([r, c]);
    const goals = []; while (goals.length < 8) { const g = cells[Math.floor(u0() * cells.length)]; if (goals.every(o => man(o, g) >= 2)) goals.push(g); }
    for (const arm of ARMS) {
      const A = stage7(new Prior(bin(`models/${L.prior}_${L.seed}.bin`)), bin(`kc/${L.seed}.bin`), W.spiking_config, C.gate_half0, buf); A.hippo = new Explorer(W.spiking_config, new Float64Array(100), true, eye); A.hippo.keep = arm.startsWith("room"); A.hippo.learnTrust = arm.endsWith("trust");
      rows.push({ prior: L.prior, seed: L.seed, room: room.configuration, life: l, arm, ...life(room, goals, A, rng(977 + L.seed + room.configuration + 13 * l)) });
    }
  }
  const mean = v => v.reduce((a, b) => a + b, 0) / v.length; console.error(L.prior, L.seed, ARMS.map(a => { const q = rows.filter(r => r.arm === a && r.seed === L.seed && r.prior === L.prior), m = k => mean(q.map(r => r.out[k].moves)); return `${a}: moves to find goal 1..8 ${[0, 1, 2, 3, 4, 5, 6, 7].map(k => m(k).toFixed(0)).join(" ")} | recall ${(100 * mean(q.flatMap(r => r.recall))).toFixed(0)}%`; }).join("\n   "));
}
console.log(JSON.stringify({ mode, rows }));
