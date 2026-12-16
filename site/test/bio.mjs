// The Biology section and medicine cards: the lit cells are recomputed from the shipped circuit, and the numbers agree with the other records on the page.  bun site/test/bio.mjs
import { readFileSync } from "node:fs"; import { execFileSync } from "node:child_process"; import assert from "node:assert";
const J = f => JSON.parse(readFileSync(new URL(f, import.meta.url))), B = J("../data/bio.json"), K = JSON.parse(execFileSync(process.execPath, [new URL("../../tools/kc_snapshot.mjs", import.meta.url).pathname], { maxBuffer: 1e8 }));
assert.deepEqual(K, B.kc); assert(B.kc.cells.length > 40 && B.kc.cells.length < 140); assert.equal(B.ladder.length, 5);
for (const [n, v] of B.ladder) assert(v.length === 4 && v.every(x => x >= 0 && x <= 100), n);
const L = J("../data/lesion.json"), html = readFileSync(new URL("../index.html", import.meta.url), "utf8"), last = B.ladder.at(-1)[1].map(Math.round);
assert(html.includes(`${last[0]}% reach a new goal and ${last[1]}% still reach the old one`)); for (let i = 0; i < 5; i++) assert(html.includes(`id="mdp-${i}"`));
assert(Math.max(...B.back.human) < Math.min(...B.back.rat));
if (B.life) for (const a of ["curious", "map", "ppo", "ppo_replay"]) { assert.equal(B.life.all[a].length, 8); for (const r of B.life.example.success[a]) assert(r.every(x => x >= 0 && x <= 30)); }
console.log("bio ok:", B.kc.cells.length, "cells, ladder", B.ladder.map(([, v]) => Math.round(v.reduce((a, b) => a + b) / 4)).join(" "), B.life ? "life yes" : "life pending");
