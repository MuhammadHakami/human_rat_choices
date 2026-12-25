// The layer and wire panels against their records: every number shown, and the sentences in the page.  bun site/test/layers.mjs
import { readFileSync } from "node:fs"; import assert from "node:assert"; import { heat, wire } from "../js/layers.js";
const J = f => JSON.parse(readFileSync(new URL(f, import.meta.url))), D = J("../data/layers.json"), A = J("../../data/audit/v4n_eye_to_map_20261217/analysis.json"), L = J("../../talk/layers.json").layers, html = readFileSync(new URL("../index.html", import.meta.url), "utf8"), mean = v => v.reduce((a, b) => a + b) / v.length;
for (const q of D.ask) D.layers.forEach((l, i) => assert.deepEqual(D.read[q][i], L[l][q]));
for (const k of ["none", "wire", "sham", "truth"]) { assert.deepEqual(D.wire.bumps[k], A.means[k].bumps); assert.equal(D.wire.each[k].length, 14); assert(Math.abs(mean(D.wire.each[k]) - A.means[k].bumps[0]) < 2e-3); }
const d = A.diff.wire_minus_none, f = (v, n) => Math.abs(v).toFixed(n); assert(Object.values(A.verdicts).every(Boolean)); assert.equal(D.wire.better, 14);
assert(html.includes(`Bumps fell by ${f(d.bumps.agents[0], 2)} a trial [${f(d.bumps.agents[2], 2)}, ${f(d.bumps.agents[1], 2)}] and every agent improved`)); assert(d.bumps.seeds[2] < 0);
assert(html.includes(`+${f(d.ok.agents[0], 1)} points [&minus;${f(d.ok.agents[1], 1)}, ${f(d.ok.agents[2], 1)}]`)); assert(html.includes("not a registered test") && !html.includes("later than the paper"));
assert(D.read.wall[0][0] === 100 && Math.abs(D.read.wall[5][0] - D.chance.wall) < 3 && D.read.new[5][0] === Math.max(...D.read.new.map(v => v[0])));   // the eye sees the wall, the map reads at chance, the map knows the moved goal best
assert(heat(D).includes("74%") && wire(D.wire).includes("1.94"));
console.log("layers ok:", D.layers.length, "layers,", D.wire.agents, "agents, bumps", D.wire.bumps.none[0], "to", D.wire.bumps.wire[0]);
