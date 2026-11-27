// Memory section: our goal memory and the CMM memory (data/memory.json) in the browser code against the recorded 30-trial probes,
// moved goal in the trained and the never-seen room:  node site/test/memory.mjs
import { readFileSync } from "node:fs";
import { Prior, stage7, stageCMM, prepare } from "../js/sim.js";
import { probe, circuitAgent } from "../js/protocol.js";
const D = new URL("../data/", import.meta.url), J = f => JSON.parse(readFileSync(new URL(f, D)));
const bin = f => { const b = readFileSync(new URL(f, D)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
const E = prepare(J("env.json")), C = J("circuits.json"), M = J("memory.json"), d = {};
for (const u of M.units) {
  const mk = () => { const P = new Prior(bin(`models/${u.prior}_w10_${u.seed}.bin`)), kc = bin(`kc/${u.seed}.bin`), b = bin(`learned/mem_${u.arm}_${u.prior}_${u.seed}.bin`);
    return circuitAgent(u.arm === "ours" ? stage7(P, kc, M.config, C.gate_half0, b) : stageCMM(P, kc, M.config, M.cmm, C.gate_half0, b)); };
  for (const [k, cfg] of [["moved_trained_room", 100], ["moved_heldout_room", 101]]) {
    const room = M.rooms.find(r => r.configuration === cfg + 2 * u.pair), js = probe(E, room, room.moved_goal, mk(), 5 + u.seed).filter(e => e.success).length;
    (d[`${u.arm} ${k}`] ??= []).push(js - u[k]); console.log(u.arm.padEnd(4), k.padEnd(18), u.prior.padEnd(20), u.seed, "recorded", String(u[k]).padStart(2), "browser", String(js).padStart(2));
  }
}
let bad = 0;
for (const k in d) { const v = d[k], m = v.reduce((a, b) => a + b) / v.length, s = Math.sqrt(v.reduce((a, b) => a + (b - m) ** 2, 0) / (v.length - 1)), ci = 2.145 * s / Math.sqrt(v.length);
  console.log(k, `browser - recorded: ${(100 * m / 30).toFixed(1)} pp ± ${(100 * ci / 30).toFixed(1)} (95% CI, n=${v.length})`); if (Math.abs(m) > ci + 1e-9 && Math.abs(100 * m / 30) > 3) bad++; }
if (bad) { console.error("FAIL: browser memory differs from the records"); process.exit(1); } console.log("memory ok");
