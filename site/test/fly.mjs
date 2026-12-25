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
// the locksmith level: the runs add up, the shown run is the shortest, and the brain test says what the page says
{ const L = JSON.parse(readFileSync(D + "ls20.json", "utf8")); for (const [k, f] of Object.entries(L.flies)) { if (f.moves.length !== f.runs || f.moves.filter(m => m !== null).length !== f.solved) fail(`ls20 ${k}: runs do not add up`); if (f.moves.some(m => m !== null && (m < L.best || m > L.allowed))) fail(`ls20 ${k}: impossible number of moves`); }
  if (L.shown.moves !== Math.min(...L.flies.full.moves.filter(m => m !== null))) fail("ls20: the shown run is not the shortest"); if (L.mn9.false_meals !== 0) fail("ls20: a meal without sugar"); if (Math.min(...L.brain.sugar) < 30 || Math.max(...L.brain.smell, ...L.brain["sugar, wiring shuffled"]) > 1) fail("ls20: brain test"); }
// the level wall: sixteen levels, five runs each, counts that add up, a film, a picture and an official screen for every move of each
{ const V = new URL("../data/levels/", import.meta.url).pathname, W = JSON.parse(readFileSync(V + "levels.json", "utf8")); if (W.levels.length !== 16) fail("the wall has not 16 levels");
  for (const l of W.levels) { if (l.runs !== 5 || l.moves.length !== 5 || l.moves.filter(m => m !== null).length !== l.solved) fail(`${l.id}: runs do not add up`); if (l.fewest !== null && (l.fewest < l.best || l.fewest !== Math.min(...l.moves.filter(m => m !== null)))) fail(`${l.id}: fewest moves`);
    for (const f of [".mp4", ".jpg", ".webp", "_game.png"]) if (statSync(V + l.id + f).size < 100) fail(`${l.id}${f} is missing`); const h = readFileSync(V + l.id + "_game.png").readUInt32BE(20) / 64; if (Math.max(...l.clip.move) > h - 1) fail(`${l.id}: ${h} official screens for move ${Math.max(...l.clip.move)}`); } }
// the steering repair of 2026-12-18: the before-and-after numbers agree with the two studies they come from, and every example carries its old run
if (F.repair) {
  for (const [p, R] of Object.entries(F.repair.results)) for (const a of ["vision", "map", "blind"]) {
    const r = R[a]; if (r.solved.repaired !== F.results[p].episodes_solved[a]) fail(`repair ${p} ${a}: repaired runs disagree with the results`);
    if (r.solved.registered !== F.before.results[p].episodes_solved[a]) fail(`repair ${p} ${a}: runs before the repair disagree with the first study`);
    for (const k of ["repaired", "registered"]) if (!(r.path[k][1] <= r.path[k][0] && r.path[k][0] <= r.path[k][2])) fail(`repair ${p} ${a} ${k}: interval`);
  }
  for (const e of F.examples) if (!e.before || e.before.xy.length < 2 || e.xy.length < 2) fail(`${e.id}: no path before the repair`);
  const so = F.repair.steering_only; if (so) for (const [p, r] of Object.entries(so.results)) {
    if (r.solved.memory !== F.results[p].episodes_solved.vision || r.solved.registered !== F.before.results[p].episodes_solved.vision) fail(`steering only ${p}: runs solved disagree`);
    if (!(r.solved.steering >= 0 && r.solved.steering <= r.runs)) fail(`steering only ${p}: runs`);
  }
  const fr = F.far_repaired; if (fr) for (const a of ["vision", "map"]) {
    if (fr[a].solved.registered !== F.far.results["0.35"].episodes_solved[a]) fail(`far ${a}: runs before the repair disagree with the first study`);
    if (Math.abs(mean(fr[a].per_layout) - fr[a].solve.repaired[0]) > .15 || fr[a].per_layout.length !== F.far.levels.length) fail(`far ${a}: bar is not the mean of its layouts`);
  }
}
const B = F.results["0.35"];
if (F.ablate) {                                                        // the ablation must repeat the studies it takes apart
  for (const k of Object.keys(F.ablate.replay)) if (F.ablate.replay[k][0] !== F.ablate.replay[k][1]) fail(`ablation ${k}: a repeated run differs`);
  for (const su of ["near", "far"]) if (F.ablate[su].both.solved !== F.reach[su]["gate vision"].solved) fail(`ablation ${su}: memory and rule disagree with the far-goal study`);
  if (F.ablate.far.mem.solved !== F.far_repaired.vision.solved.repaired) fail("ablation far: memory alone disagrees with the repaired fly");
}
if (F.reach) for (const [su, G] of [["far", F.reach.far], ["near", F.reach.near]]) for (const [k, b] of Object.entries(G)) {      // far goals with the food rule; PPO in the fly's place
  if (Math.abs(mean(b.per_layout) - b.solve[0]) > .15) fail(`reach ${su} ${k}: bar is not the mean of its layouts`);
  if (Math.abs(b.solved / b.runs * 100 - b.solve[0]) > .15) fail(`reach ${su} ${k}: solved runs disagree with the solve rate`);
  if (!(b.wall10[1] <= b.wall10[0] && b.wall10[0] <= b.wall10[2])) fail(`reach ${su} ${k}: wall interval`);
}
console.log(`${F.examples.length} examples, ${F.test_levels.length} levels; seeing ${B.episodes_solved.vision}/${B.n.vision}, map ${B.episodes_solved.map}/${B.n.map}, no wall sense ${B.episodes_solved.blind}/${B.n.blind}; far-goal study ${F.far ? "in" : "pending"}${F.repair ? `; steering repaired, ${F.repair.steering_only ? "steering-only study in" : "steering-only study pending"}, far goals ${F.far_repaired ? "run again" : "not run again"}` : ""}`);
console.log("fly data ok");
