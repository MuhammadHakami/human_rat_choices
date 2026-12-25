// One lost goal, searched for by the shipped agent and by the explorer: the paths behind the film's pictures.   bun talk/explorer_paths.mjs > talk/build/explore.json
// Same code as the registered test (tools/explorer.mjs is read and its agents reused); agent human_bc_wall 1003 (the film's agent), chosen room and goal by rule: the room and far goal of the test whose explorer result is closest to the average (3 tries).
import { readFileSync, writeFileSync, unlinkSync } from "node:fs";
const src = readFileSync(new URL("../tools/explorer.mjs", import.meta.url), "utf8"), cut = src.indexOf("const rows = []"), T = new URL("../tools/.explorer_paths_tmp.mjs", import.meta.url);
writeFileSync(T, src.slice(0, cut) + `
export function show(prior, seed) {
  const L = W.learned.find(l => l.kind === "bl8s" && l.prior === prior && l.seed === seed), buf = bin("learned/bl8s_" + prior + "_" + seed + ".bin"), G = new Float32Array(buf).subarray(8592), home = E.rooms.find(r => r.configuration === 100 + 2 * L.pair), eye = babble(home, 4000 + seed), mem = [[3, 3], home.moved_goal], out = [];
  for (const room of E.rooms.filter(r => r !== home)) {
    const reach = bfs(room.walkable, E.starts.find(s => room.walkable[s[0]][s[1]]) ?? E.starts[0]), far = []; for (let r = 0; r < 10; r++) for (let c = 0; c < 10; c++) if (room.walkable[r][c] && reach.has(r * 10 + c) && !E.starts.some(s => s[0] === r && s[1] === c) && mem.every(m => man(m, [r, c]) >= 4)) far.push([r, c]);
    const goal = far[(seed * 7 + prior.length + room.configuration) % far.length], o = { room: room.configuration, walk: room.walkable, goal, mem };
    for (const arm of ["shipped", "explorer+wire"]) {
      const A = stage7(new Prior(bin("models/" + prior + "_" + seed + ".bin")), bin("kc/" + seed + ".bin"), W.spiking_config, C.gate_half0, buf); A.hippo = new Explorer(W.spiking_config, G, arm !== "shipped", arm !== "shipped" ? eye : null); const act = circuitAgent(A), u = rng(900 + seed + room.configuration), tr = [];
      for (let k = 1; k <= TRIES; k++) { const st = { spawn: E.starts[Math.floor(u() * 10)], rotation_index: Math.floor(u() * 3) }, env = new Env(E, { walkable: room.walkable, goal }, 1, () => st); let x = env.reset()[0]; while (!env.completed.length) x = env.step([pick(act(x).p, u())]).obs[0]; const e = env.completed[0]; tr.push({ path: e.path, ok: e.success }); if (e.success) break; }
      o[arm] = tr;
    } out.push(o);
  } return out;
}`);
process.argv[2] = "test"; const { show } = await import(T.href); const all = show("human_bc_wall", 1003); unlinkSync(T);
const ok = all.filter(o => o["explorer+wire"].at(-1).ok && !o.shipped.at(-1).ok), pickd = ok.sort((a, b) => Math.abs(a["explorer+wire"].length - 3) - Math.abs(b["explorer+wire"].length - 3) || a.room - b.room)[0];
console.error("rooms", all.length, "explorer found", all.filter(o => o["explorer+wire"].at(-1).ok).length, "shipped found", all.filter(o => o.shipped.at(-1).ok).length, "| shown: room", pickd.room, "goal", pickd.goal, "explorer tries", pickd["explorer+wire"].length, "shipped tries", pickd.shipped.length); console.log(JSON.stringify(pickd));
