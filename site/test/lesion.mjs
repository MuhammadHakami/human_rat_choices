// The page's live damage demo reproduces the registered records, and zero damage is the shipped agent.  bun site/test/lesion.mjs
import { readFileSync } from "node:fs";
import { prepare } from "../js/sim.js";
import { runDamage } from "../js/medicine.js";
const D = new URL("../data/", import.meta.url), J = f => JSON.parse(readFileSync(new URL(f, D))), bin = async f => { const b = readFileSync(new URL(f, D)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
const E = prepare(J("env.json")), C = J("circuits.json"), W = J("wall.json"), R = JSON.parse(readFileSync(new URL("../../data/audit/v4n_map_damage_20261216/results.json", import.meta.url))).rows; let bad = 0, n = 0;
for (const part of ["map", "habit"]) for (const share of part === "map" ? [0, .05, .2, .4, 1] : [.2, 1]) for (const [seed, where, goal] of [[1003, "unseen", "old"], [1001, "trained", "new"]]) {
  const r = await runDamage(E, C, W, bin, { seed, where, goal, part, share, draw: 0 }), q = R.filter(x => x.part === part && x.share === share && x.draw === 0 && x.seed === seed && x.where === where && x.goal === goal), ok = q.reduce((a, x) => a + x.ok, 0), back = 100 * q.reduce((a, x) => a + x.back, 0) / q.reduce((a, x) => a + x.moves, 0);
  n++; if (r.ok !== ok || Math.abs(r.back - back) > 1e-9 || r.eps.length !== 90) { bad++; console.log("MISMATCH", part, share, seed, r.ok, ok, r.back, back); } }
console.log(bad ? `FAIL ${bad}/${n}` : `damage demo ok: ${n} conditions equal the registered records`); process.exit(bad ? 1 : 0);
