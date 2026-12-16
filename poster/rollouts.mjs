// Act II of the poster: the shipped agents after they learned the moved goal in room 100 (wall penalty 0.10 for both learners; seed 1000, three priors, 30 registered probe
// trials each), probed on the OLD and the NEW goal.  bun poster/rollouts.mjs > poster/build/rollouts.json
import { readFileSync } from "node:fs";
import { Prior, stage7, prepare } from "../site/js/sim.js";
import { probe, frozenAgent, circuitAgent } from "../site/js/protocol.js";
const D = new URL("../site/data/", import.meta.url), J = f => JSON.parse(readFileSync(new URL(f, D)));
const bin = f => { const b = readFileSync(new URL(f, D)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); };
const E = prepare(J("env.json")), C = J("circuits.json"), W = J("wall.json"), out = { runs: [], rooms: {} };
for (const [kind, list] of [["ppo", W.learned], ["bl8s", W.learned]]) for (const L of list.filter(l => l.kind === kind)) {
  for (const [where, cfg] of [["trained", 100 + 2 * L.pair], ["unseen", 101 + 2 * L.pair]]) {
    const room = E.rooms.find(r => r.configuration === cfg); out.rooms[cfg] = { walk: room.walkable ?? room.walk, moved: room.moved_goal, keys: Object.keys(room) };
    for (const [goal, g, off] of [["old", [3, 3], 7], ["new", room.moved_goal, where === "trained" ? 5 : 6]]) {
      const act = kind === "ppo" ? frozenAgent(new Prior(bin(`learned/ppo_${L.prior}_${L.seed}.bin`)))
        : circuitAgent(stage7(new Prior(bin(`models/${L.prior}_${L.seed}.bin`)), bin(`kc/${L.seed}.bin`), W.spiking_config, C.gate_half0, bin(`learned/bl8s_${L.prior}_${L.seed}.bin`)));
      const eps = probe(E, room, g, act, off + L.seed);
      out.runs.push({ kind, prior: L.prior, seed: L.seed, cfg, where, goal, success: eps.filter(e => e.success).length, recorded: goal === "new" ? (where === "trained" ? L.recorded : L.recorded_unseen) : null, paths: L.pair ? undefined : eps.map(e => ({ ok: e.success, path: e.path })) });
    } } }
console.log(JSON.stringify(out));
