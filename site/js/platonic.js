// Platonic readout of what each agent is thinking (Platonic Reasoning, Balestriero & LeCun 2026, MIT,
// github.com/galilai-group/platonic-reasoning: platonic/maps.py ridge_map + nearest). The anchor is the agent's own
// internal state; the text space is the Platonic JEPA (BERT-L, Apache-2.0) over a corpus of situation descriptions;
// one linear-kernel ridge map fitted on 100 (state, description) pairs reads any state as its nearest descriptions.
// Data: data/platonic/ (tools/build_site_platonic.py); exporter tools/platonic_rollouts.mjs; checked by site/test/platonic.mjs.
import { Prior, stage7 } from "./sim.js";
import { frozenAgent, circuitAgent } from "./protocol.js";

export const REG = ["the north-west corner", "the north side", "the north-east corner", "the west side", "the middle", "the east side", "the south-west corner", "the south side", "the south-east corner"];
export const DIR = ["north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west"];
export const AHEAD = ["the way ahead is open", "a wall is straight ahead"];
export const NEAR = ["near", "far"];
export const MOVE = ["south", "north", "east", "west"];                         // = sim.js MOVE_NAMES order
// The corpus: every combination, in this order (index = ((((reg*2+ahead)*8+dir)*2+near)*4+move)).
export const sentence = t => `In ${REG[t.reg]}, ${AHEAD[t.ahead]}; the goal is ${NEAR[t.near]} to the ${DIR[t.dir]}, so it moves ${MOVE[t.move]}.`;
export const index = t => (((t.reg * 2 + t.ahead) * 8 + t.dir) * 2 + t.near) * 4 + t.move;
export const attrs = i => { const move = i % 4, near = (i >> 2) % 2, dir = Math.floor(i / 8) % 8, ahead = Math.floor(i / 64) % 2, reg = Math.floor(i / 128); return { reg, ahead, dir, near, move }; };
export const N_CORPUS = 9 * 2 * 8 * 2 * 4;
export const corpus = () => Array.from({ length: N_CORPUS }, (_, i) => sentence(attrs(i)));

const band = v => v <= 2 ? 0 : v <= 6 ? 1 : 2;
// Ground truth at a decision: position, heading (last move), goal, and the move the agent then makes.
export function truth(walk, pos, heading, goal, move) {
  const [r, c] = pos, q = [r + heading[0], c + heading[1]], open = q[0] >= 0 && q[0] < 10 && q[1] >= 0 && q[1] < 10 && !!walk[q[0]][q[1]];
  const dr = goal[0] - r, dc = goal[1] - c, ang = Math.atan2(dc, -dr);                       // 0 = north, clockwise
  return { reg: band(r) * 3 + band(c), ahead: +!open, dir: ((Math.round(ang / (Math.PI / 4)) % 8) + 8) % 8, near: +(Math.abs(dr) + Math.abs(dc) > 4), move };
}

// The agents of the section and their anchors (internal state): frozen and PPO networks give both hidden layers;
// the goal-map circuit gives its hidden layer, Kenyon-cell code, the goal field recalled now and its memory drive.
export const AGENTS = [
  { key: "bl8@human_bc", name: "Goal-map circuit", sub: "bio-plausible · local plasticity", col: "#a25ddc" },
  { key: "human_bc", name: "Human-trained", sub: "copies human actions", col: "#1b6ca8" },
  { key: "rat_bc", name: "Rat-trained", sub: "copies rat actions", col: "#c0392b" },
  { key: "ppo@cold_ppo", name: "Classical PPO", sub: "backprop · no demonstrator", col: "#00938a" } ];
export async function build(key, seed, get, C) {
  const [kind, base] = key.includes("@") ? key.split("@") : [null, key], bin = f => get(f, "arrayBuffer");
  if (kind === "ppo") { const P = new Prior(await bin(`learned/ppo_${base}_${seed}.bin`)); return { P, act: frozenAgent(P), feat: o => cat([o.h1, o.h]) }; }
  const P = new Prior(await bin(`models/${base}_${seed}.bin`));
  if (!kind) return { P, act: frozenAgent(P), feat: o => cat([o.h1, o.h]) };
  const L = stage7(P, await bin(`kc/${seed}.bin`), C.configs[kind], C.gate_half0, await bin(`learned/${kind}_${base}_${seed}.bin`)), act = circuitAgent(L);
  return { P, act, L, feat: o => { const kc = new Float32Array(L.K); o.z.i.forEach((j, t) => kc[j] = o.z.v[t]); const g = L.hippo.Ge, m = Math.max(...g, 1e-12);
    return cat([o.h, kc, Array.from(g, v => v / m), L.hippo.D]); } };
}
const cat = parts => { const n = parts.reduce((s, p) => s + p.length, 0), o = new Float32Array(n); let k = 0; for (const p of parts) { o.set(p, k); k += p.length; } return o; };
export const camera = x => x.slice(0, 144);                                     // the control: the pooled camera alone

export const f16 = u => { const s = u >> 15, e = (u >> 10) & 31, m = u & 1023; return (s ? -1 : 1) * (e === 0 ? m * 2 ** -24 : e === 31 ? (m ? NaN : Infinity) : (1 + m / 1024) * 2 ** (e - 15)); };
export const half = buf => Float32Array.from(new Uint16Array(buf), f16);

// v2 (shipped): one short corpus per attribute, each its own centred text space (= tools/build_site_platonic.py CORP).
export const CORP = { reg: REG.map(r => `It is in ${r} of the room.`), ahead: ["The way ahead is open.", "A wall is straight ahead."],
  dir: DIR.map(d => `The goal lies to the ${d}.`), near: ["The goal is close by.", "The goal is far away."], move: MOVE.map(m => `It moves ${m}.`) };
export const KEYS = Object.keys(CORP);

// One fitted map (data/platonic/<agent>_<seed>.bin): mu, sd (D), (K + lam I)^-1 (k x k), standardized pair anchors Zk (k x D, half).
// read(x) -> per attribute, the cosine of the mapped state with each description (maps.ridge_map + maps.nearest).
export function reader(buf, M, dirs, T = 1024) {
  const { D, k } = M, f = new Float32Array(buf, 0, 2 * D + k * k), mu = f.subarray(0, D), sd = f.subarray(D, 2 * D), Ainv = f.subarray(2 * D), Zk = half(buf.slice(4 * (2 * D + k * k)));
  const B = new Float32Array(k * D), c = new Float64Array(k), off = {}; let o = 0; for (const q of KEYS) { off[q] = o; o += CORP[q].length; }
  for (let j = 0; j < k; j++) for (let d = 0; d < D; d++) { const b = Zk[j * D + d] / sd[d]; B[j * D + d] = b; c[j] += b * mu[d]; }
  const lab = M.idx.map(attrs);
  return x => {
    const kq = new Float64Array(k); for (let j = 0; j < k; j++) { let s = -c[j]; for (let d = 0; d < D; d++) s += B[j * D + d] * x[d]; kq[j] = s / D; }
    const u = new Float64Array(k); for (let i = 0; i < k; i++) { let s = 0; for (let j = 0; j < k; j++) s += kq[j] * Ainv[j * k + i]; u[i] = s; }
    const out = {};
    for (const q of KEYS) {
      const z = new Float64Array(T); for (let i = 0; i < k; i++) { const r = (off[q] + lab[i][q]) * T; for (let t = 0; t < T; t++) z[t] += u[i] * dirs[r + t]; }
      let n = 0; for (let t = 0; t < T; t++) n += z[t] * z[t]; n = Math.sqrt(n) || 1;
      out[q] = CORP[q].map((_, j) => { let s = 0; const r = (off[q] + j) * T; for (let t = 0; t < T; t++) s += dirs[r + t] * z[t]; return s / n; });
    }
    return out;
  };
}
export const argmax = v => v.indexOf(Math.max(...v));
export const soft = (v, temp = .1) => { const m = Math.max(...v), e = v.map(x => Math.exp((x - m) / temp)), s = e.reduce((a, b) => a + b); return e.map(x => x / s); };   // display weights only
