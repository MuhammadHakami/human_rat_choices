// Fly section data: every recorded example is whole, and the charted numbers agree with each other.
//   bun site/test/fly.mjs
import { readFileSync, statSync } from "node:fs";
const D = new URL("../data/fly/", import.meta.url).pathname, F = JSON.parse(readFileSync(D + "fly.json", "utf8"));
const fail = m => { console.error("FAIL " + m); process.exit(1); }, mean = v => v.reduce((a, b) => a + b, 0) / v.length;
const ROW = 28 * 4 + 2 * F.eye.x.length;
if (F.eye.x.length !== 721) fail(`an eye has ${F.eye.x.length} ommatidia, not 721`);
for (const e of F.examples) {
  if (statSync(D + e.id + ".bin").size !== e.frames * ROW) fail(`${e.id}.bin is not ${e.frames} frames`);
  if (statSync(D + e.id + ".mp4").size < 10000) fail(`${e.id}.mp4 is empty`);
  if (!F.levels[e.level] || F.levels[e.level].arc.length !== 64 * 64) fail(`${e.id}: no ARC frame`);
  if (!F.test_levels.includes(e.level)) fail(`${e.id} is not a test level`);
  if (e.decisions > e.budget) fail(`${e.id} ran past its budget`);
}
const check = (R, levels, tag) => { for (const [p, r] of Object.entries(R)) for (const a of ["vision", "map", "blind"]) {
  if (r.per_level[a].length !== levels.length) fail(`${tag} ${p} ${a}: ${r.per_level[a].length} levels`);
  if (Math.abs(mean(r.per_level[a]) - r.solve[a][0]) > .15) fail(`${tag} ${p} ${a}: bar ${r.solve[a][0]} is not the mean of its dots`);
  if (r.episodes_solved && Math.abs(100 * r.episodes_solved[a] / r.n[a] - r.solve[a][0]) > .15) fail(`${tag} ${p} ${a}: runs solved disagree with the bar`);
  if (!(r.solve[a][1] <= r.solve[a][0] && r.solve[a][0] <= r.solve[a][2])) fail(`${tag} ${p} ${a}: interval`);
} };
check(F.results, F.test_levels, "study B"); if (F.far) check(F.far.results, F.far.levels, "study A");
if (F.dropped.some(k => F.test_levels.includes(k))) fail("a dropped duplicate layout is charted");
if (F.llm.length !== 3 || F.llm.some(r => r.fly.n < 1)) fail("language-model rows");
const B = F.results["0.35"];
console.log(`${F.examples.length} examples, ${F.test_levels.length} levels; seeing ${B.episodes_solved.vision}/${B.n.vision}, map ${B.episodes_solved.map}/${B.n.map}, no wall sense ${B.episodes_solved.blind}/${B.n.blind}; far-goal study ${F.far ? "in" : "pending"}`);
console.log("fly data ok");
