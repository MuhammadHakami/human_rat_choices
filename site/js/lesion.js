// Damage to one part of the learned circuit, with nothing retrained. Map: a share of the 100 place cells of the goal map falls silent
// (they hold no goal memory, relay no route and give no drive while the agent stands on them). Habit: the same share of the Kenyon cells
// and place inputs that drive the learned habit falls silent. Used by tools/lesion_study.mjs and the page's damage slider.
import { Hippo, NXT, rng } from "./sim.js";

export const lose = (n, share, seed) => { const u = rng(seed), o = Array.from({ length: n }, (_, i) => i); for (let i = n - 1; i > 0; i--) { const j = Math.floor(u() * (i + 1)); [o[i], o[j]] = [o[j], o[i]]; } return o.slice(0, Math.round(n * share)); };

export class DamagedHippo extends Hippo {
  constructor(cfg, G, gone) { super(cfg, G); this.lost = new Uint8Array(100); for (const s of gone) { this.lost[s] = 1; this.G[s] = 0; } this.reset(); }
  reset() {
    if (!this.lost) return;                                                              // called by super() before the damage is set
    super.reset(); for (let q = 0; q < 400; q++) if (this.lost[NXT[q]]) this.open[q] = 0; this.rewave();
  }
  rewave() { const g = this.gam; let v = Float64Array.from(this.Ge);                     // the same wavefront, over the surviving cells
    for (let it = 0; it < 100; it++) { const nv = new Float64Array(100); let same = true;
      for (let s = 0; s < 100; s++) { if (this.lost[s]) continue; let m = 0; for (let a = 0; a < 4; a++) if (this.open[s * 4 + a]) m = Math.max(m, v[NXT[s * 4 + a]]); nv[s] = Math.max(this.Ge[s], g * m); same &&= nv[s] === v[s]; }
      if (same) break; v = nv; }
    this.v = v; }
  drive(x) {
    const b = x.subarray(150, 250); let c = 0; for (let s = 1; s < 100; s++) if (b[s] > b[c]) c = s;
    if (this.lost[c]) { if (x[146] + x[147] + x[148] + x[149] === 0) this.reset(); this.prev = Float32Array.from(x); return this.D = new Float64Array(4); }
    const D = super.drive(x); return this.D = D.every(Number.isFinite) ? D : new Float64Array(4);
  }
}

export function damage(L, cfg, G, part, share, seed) {                                   // L: a fresh stage-7 circuit
  if (part === "map") L.hippo = new DamagedHippo(cfg, G, lose(100, share, seed));
  else { for (const k of lose(2048, share, seed)) for (let a = 0; a < 4; a++) L.Wa[a * 2048 + k] = 0; for (const k of lose(100, share, seed + 1)) for (let a = 0; a < 4; a++) L.Wb[a * 100 + k] = 0; }
  return L;
}

// Steps back, measured as in the animals: real moves (bumps removed) that land on a cell already visited in this trial.
export const stepsBack = path => { const p = path.map(String).filter((c, i, o) => !i || c !== o[i - 1]), s = new Set([p[0]]); let r = 0; for (const c of p.slice(1)) { r += s.has(c); s.add(c); } return [r, p.length - 1]; };
