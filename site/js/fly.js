// "A scanned fly in ARC-AGI-3": recorded episodes of the NeuroMechFly body on ARC-AGI-3 levels compiled to 3-D, replayed in step with
// what the fly sensed: its compound eyes, the OFF spiking layer and five wall neurons, optic flow, antennae, mushroom body and reflex.
// Data: data/fly/ (tools/build_site_fly.py, from the registered study in the embodiome repository). Nothing is simulated in the page.
import { $, h, segment } from "./dom.js";
import { bars } from "./charts.js";

const FLY = "#a25ddc", WALL = "#c0392b", OPEN = "#2e8b57", RAYS = [-90, -45, 0, 45, 90], NF = 28, NO = 1442, FPS = 25;
const ARM = { vision: "sees the walls", map: "given the map", blind: "no wall sense" };
const ctx = c => { const r = devicePixelRatio || 1, w = c.clientWidth, hh = c.clientHeight, W = Math.round(w * r), H = Math.round(hh * r); if (c.width !== W || c.height !== H) { c.width = W; c.height = H; }
  const g = c.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0); return [g, w, hh]; };                      // CSS sets the size; the buffer follows it
const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
// the OFF spiking layer of the page = the study's (arc_fly/vision/wall_sense.py): LIF, 30 steps of 1 ms, tau 10, gain 4, threshold 1
const spikes = lum => { let v = 0, n = 0; const I = 4 * (1 - lum / 255); for (let t = 0; t < 30; t++) { v += (I - v) / 10; if (v >= 1) { n++; v = 0; } } return n; };
let EY = [0, 1];
const SPK = Uint8Array.from({ length: 256 }, (_, l) => spikes(l));

/** The locksmith level: which senses solve it, and what makes the brain's feeding neuron fire. Numbers: tools/build_site_ls20.py. */
export function locksmith(L) {
  const N = { full: "smell and taste", notaste: "no taste", nosmell: "no smell", blind: "no eyes" }, f = L.flies, GREYS = "#8d97a5";
  bars($("ls-c1"), Object.keys(N).map(k => ({ label: `${N[k]}\n${f[k].solved} of ${f[k].runs}`, m: f[k].solved, h: 0, col: k === "full" ? FLY : GREYS })), { ymax: f.full.runs, ylabel: `runs solved, of ${f.full.runs}` });
  bars($("ls-c2"), Object.entries(L.brain).map(([k, v]) => ({ label: { smell: "smell", sugar: "sugar", "sugar and bitter": "sugar +\nbitter", "sugar, wiring shuffled": "sugar, wiring\nshuffled" }[k], values: v, col: k === "sugar" ? FLY : GREYS })), { ymax: 90, ylabel: "feeding neuron, spikes a second" });
  $("ls-cap").innerHTML = `Recorded, not acted: every dot in the brain is a neuron, orange when it fires. The official game plays the fly's moves live and opens the gate. This run: ${L.shown.moves} moves${L.shown.moves === L.best ? ", the fewest possible" : ""}; ${L.allowed} are allowed.`;
  $("ls-t1").textContent = `With both senses it solves ${f.full.solved} of ${f.full.runs} runs. Without taste, ${f.notaste.solved}: it turns the key but never eats, so the first smell never lets it go. Without smell, ${f.nosmell.solved}. Without eyes, ${f.blind.solved}.`;
  $("ls-t2").textContent = "Sugar makes the scanned brain fire the neuron that pushes out the proboscis. Smell alone does not, and bitter blocks it. Shuffle the wiring and sugar does nothing.";
  $("ls-note").textContent = `Pre-registered; ten runs a fly; solved means the official engine accepts the level. Eyes change how often it heads for a wall: ${f.full.walls} times every 10 seconds with them, ${f.blind.walls} without. Ours, not from the scan: the sugar and its smell, the five wall neurons, a 0.9 s smell memory, the rule that it stands still while that neuron fires, and its position, which the simulator gives. This is level 1; the other levels follow below.`;
}

export function flySection(F, get) {
  EY = [Math.min(...F.eye.y), Math.max(...F.eye.y)];
  const S = { ex: null, speed: 1 }, video = $("fly-video"), cache = {}; let E = null, L = null, num = null, lum = null, frame = -1, strip = null;
  const load = id => cache[id] ??= get(`fly/${id}.bin`, "arrayBuffer").then(b => { const n = F.examples.find(e => e.id === id).frames; return { num: new Float32Array(b, 0, n * NF), lum: new Uint8Array(b, n * NF * 4, n * NO) }; });
  const f = (i, k) => num[i * NF + k];
  async function pick(id) {
    const my = S.ex = id, d = await load(id); if (my !== S.ex) return;
    E = F.examples.find(e => e.id === id); L = F.levels[E.level]; num = d.num; lum = d.lum; frame = -1; strip = null;
    video.src = new URL(`../data/fly/${id}.mp4`, import.meta.url); video.playbackRate = S.speed; video.play().catch(() => {});
    $("fly-cap").innerHTML = `<b>${E.level}</b> · ${ARM[E.arm]} · ${E.solved ? `reached the goal in ${E.seconds} s of fly time` : "did not reach the goal"} · ${E.decisions} decisions (shortest path ${L.opt} cells) · ${E.reverses} reverses · seed ${E.seed}`
      + (E.vision_acc != null ? ` · wall neurons right ${(100 * E.vision_acc).toFixed(0)}%` : "") + (E.before ? ` · grey: the same run before the steering repair, ${E.before.decisions} decisions` : "");
    arc(); draw(0);
  }
  // the level as ARC-AGI-3 shows it (64 x 64 colour indices, first frame)
  function arc() { const c = $("fly-arc"), g = c.getContext("2d"); c.width = c.height = 256; for (let i = 0; i < 4096; i++) { g.fillStyle = F.palette[parseInt(L.arc[i], 16)]; g.fillRect((i % 64) * 4, (i >> 6) * 4, 4, 4); } }
  const rc = (x, y) => [L.spawn[0] - y / L.cell_mm, L.spawn[1] + x / L.cell_mm];                 // world mm -> grid (row, column), as the study
  function overview(i) {
    const c = $("fly-over"), [g, w, hh] = ctx(c), R = L.occ.length, C = L.occ[0].length, s = Math.min(w / C, hh / R), ox = (w - C * s) / 2, oy = (hh - R * s) / 2;
    g.clearRect(0, 0, w, hh); g.fillStyle = css("--soft"); g.fillRect(ox, oy, C * s, R * s); g.fillStyle = css("--fg");
    for (let r = 0; r < R; r++) for (let q = 0; q < C; q++) if (L.occ[r][q] === "0") g.fillRect(ox + q * s, oy + r * s, s + .5, s + .5);
    if (E.before) { g.strokeStyle = css("--muted"); g.globalAlpha = .45; g.lineWidth = 1; g.beginPath(); E.before.xy.forEach(([x, y], k) => { const [r, q] = rc(x, y); k ? g.lineTo(ox + (q + .5) * s, oy + (r + .5) * s) : g.moveTo(ox + (q + .5) * s, oy + (r + .5) * s); }); g.stroke(); g.globalAlpha = 1; }
    g.strokeStyle = FLY; g.lineWidth = 1.6; g.beginPath();
    for (let k = 0; k <= i; k++) { const [r, q] = rc(f(k, 0), f(k, 1)); k ? g.lineTo(ox + (q + .5) * s, oy + (r + .5) * s) : g.moveTo(ox + (q + .5) * s, oy + (r + .5) * s); } g.stroke();
    const dot = (r, q, col, rad) => { g.fillStyle = col; g.beginPath(); g.arc(ox + (q + .5) * s, oy + (r + .5) * s, rad, 0, 7); g.fill(); };
    dot(L.goal[0], L.goal[1], "#e0a100", Math.max(4, s)); dot(...rc(f(i, 0), f(i, 1)), FLY, Math.max(3, s * .8));
  }
  function zoom(i) {                                   // 7 x 7 cells around the fly: walls, the five wall neurons as rays, the reflex
    const c = $("fly-zoom"), [g, w, hh] = ctx(c), V = 7, s = Math.min(w, hh) / V, [fr, fq] = rc(f(i, 0), f(i, 1)), R = L.occ.length, C = L.occ[0].length;
    const X = q => w / 2 + (q - fq) * s, Y = r => hh / 2 + (r - fr) * s;
    g.clearRect(0, 0, w, hh); g.fillStyle = css("--soft"); g.fillRect(0, 0, w, hh); g.fillStyle = css("--fg");
    for (let r = Math.floor(fr - V / 2) - 1; r <= fr + V / 2 + 1; r++) for (let q = Math.floor(fq - V / 2) - 1; q <= fq + V / 2 + 1; q++)
      if (r < 0 || q < 0 || r >= R || q >= C || L.occ[r][q] === "0") g.fillRect(X(q - .5), Y(r - .5), s + .5, s + .5);
    g.strokeStyle = FLY; g.globalAlpha = .5; g.lineWidth = 2; g.beginPath();
    for (let k = Math.max(0, i - 120); k <= i; k++) { const [r, q] = rc(f(k, 0), f(k, 1)); k > Math.max(0, i - 120) ? g.lineTo(X(q), Y(r)) : g.moveTo(X(q), Y(r)); } g.stroke(); g.globalAlpha = 1;
    if (Math.abs(L.goal[0] - fr) < V / 2 && Math.abs(L.goal[1] - fq) < V / 2) { g.fillStyle = "#e0a100"; g.beginPath(); g.arc(X(L.goal[1]), Y(L.goal[0]), s * .32, 0, 7); g.fill(); }
    const hd = f(i, 2), cx = w / 2, cy = hh / 2;
    RAYS.forEach((a, k) => { const th = hd + a * Math.PI / 180, p = f(i, 6 + k), tr = f(i, 11 + k), len = .75 * s, on = p > .5;
      g.strokeStyle = on ? WALL : OPEN; g.lineWidth = on ? 4 : 2; g.globalAlpha = on ? 1 : .55; g.beginPath(); g.moveTo(cx, cy); g.lineTo(cx + len * Math.cos(th), cy - len * Math.sin(th)); g.stroke(); g.globalAlpha = 1;
      if (on !== tr > .5) { g.strokeStyle = css("--fg"); g.lineWidth = 1; g.setLineDash([2, 2]); g.beginPath(); g.arc(cx + len * Math.cos(th), cy - len * Math.sin(th), 4, 0, 7); g.stroke(); g.setLineDash([]); } });
    g.fillStyle = f(i, 3) > 0 ? WALL : FLY; g.beginPath();                                       // the fly: a wedge pointing along its heading
    [[.42, 0], [-.3, .22], [-.3, -.22]].forEach(([a, b], k) => { const x = cx + s * (a * Math.cos(hd) - b * Math.sin(hd)), y = cy - s * (a * Math.sin(hd) + b * Math.cos(hd)); k ? g.lineTo(x, y) : g.moveTo(x, y); }); g.fill();
    if (f(i, 3) !== 0) { g.fillStyle = WALL; g.font = "600 12px Inter, sans-serif"; g.fillText(f(i, 3) > 0 ? "reverse (MDN)" : "turn away", 8, 16); }
  }
  function eyes(i) {
    const c = $("fly-eyes"), [g, w, hh] = ctx(c), ew = w / 2, r = Math.max(1.6, ew / 62); g.clearRect(0, 0, w, hh);
    for (let e = 0; e < 2; e++) {
      for (let k = 0; k < 721; k++) { const v = lum[i * NO + e * 721 + k], x = e * ew + F.eye.x[k] * ew, y = 4 + (F.eye.y[k] - EY[0]) / (EY[1] - EY[0]) * (hh - 44);
        g.fillStyle = `rgb(${v},${v},${v})`; g.beginPath(); g.arc(x, y, r, 0, 7); g.fill();
        const n = SPK[v]; if (n) { g.strokeStyle = `rgba(199,125,26,${Math.min(1, n / 10)})`; g.lineWidth = 1; g.stroke(); } }
      const m = k => f(i, 16 + e * 6 + k), sc = 6000, x0 = e * ew + ew / 2, y0 = hh - 16;        // optic flow (T4/T5): up, down, left, right; looming
      [[0, -1], [0, 1], [-1, 0], [1, 0]].forEach(([dx, dy], k) => { const l = Math.min(14, m(k) * sc); g.strokeStyle = css("--fg"); g.lineWidth = 2; g.beginPath(); g.moveTo(x0, y0); g.lineTo(x0 + dx * l, y0 + dy * l); g.stroke(); });
      g.strokeStyle = WALL; g.lineWidth = 1.5; g.beginPath(); g.arc(x0, y0, Math.min(15, 2 + m(4) * sc), 0, 7); g.stroke();
      g.fillStyle = css("--muted"); g.font = "11px Inter, sans-serif"; g.fillText(e ? "right eye" : "left eye", e * ew + 6, hh - 6);
    }
  }
  function brain(i) {                                  // odour -> Kenyon cells -> output neuron -> approach drive
    const c = $("fly-mb"), [g, w, hh] = ctx(c), od = [f(i, 4), f(i, 5)], mx = strip.odMax || 1e-9, conc = Math.min(1, (od[0] + od[1]) / 2 / mx), fg = css("--fg"), mu = css("--muted");
    g.clearRect(0, 0, w, hh); g.font = "11px Inter, sans-serif"; g.fillStyle = mu; g.fillText("food odour, sampled toward its next step", 4, 12);
    g.fillStyle = css("--soft"); g.fillRect(4, 20, w - 8, 12); g.fillStyle = FLY; g.fillRect(4, 20, (w - 8) * conc, 12);
    g.fillStyle = mu; g.fillText(`mushroom body: ${E.kc.active} of ${E.kc.n} Kenyon cells answer (FlyWire wiring)`, 4, 58);
    const K = E.kc.val, cw = (w - 8) / K.length, km = Math.max(...K.map(Math.abs));
    K.forEach((v, k) => { g.fillStyle = FLY; g.globalAlpha = .08 + .92 * conc * Math.abs(v) / km; g.fillRect(4 + k * cw, 64, Math.max(1, cw - .4), 16); }); g.globalAlpha = 1;
    g.fillStyle = mu; g.fillText(`output neuron: food odour is worth ${E.valence[0] > 0 ? "+" : ""}${E.valence[0].toFixed(2)}`, 4, 98);
    g.fillStyle = css("--soft"); g.fillRect(4, 104, w - 8, 9); g.fillStyle = OPEN; g.fillRect(4, 104, (w - 8) * conc * Math.max(0, E.valence[0]), 9);
    g.fillStyle = fg; g.fillText("approach drive", 4, 126);
  }
  function timeline(i) {                               // the whole episode: five wall neurons, their teacher, the reflex, odour; click to seek
    const c = $("fly-time"), [g, w, hh] = ctx(c), n = E.frames, ml = 74, rh = (hh - 6) / 8;
    if (!strip || strip.w !== w) {
      const o = document.createElement("canvas"); o.width = c.width; o.height = c.height; const q = o.getContext("2d"); q.scale(c.width / w, c.height / hh); let odMax = 0;
      for (let k = 0; k < n; k++) odMax = Math.max(odMax, f(k, 4), f(k, 5));
      for (let k = 0; k < n; k++) { const x = ml + (w - ml - 4) * k / n, bw = Math.max(1, (w - ml - 4) / n);
        for (let r = 0; r < 5; r++) { if (f(k, 6 + r) > .5) { q.fillStyle = f(k, 11 + r) > .5 ? WALL : "#e39a8f"; q.fillRect(x, 3 + (4 - r) * rh, bw, rh - 2); } else if (f(k, 11 + r) > .5) { q.fillStyle = "#9aa3ad"; q.fillRect(x, 3 + (4 - r) * rh + rh / 2 - 1, bw, 2); } }
        if (f(k, 3) !== 0) { q.fillStyle = f(k, 3) > 0 ? WALL : "#e39a8f"; q.fillRect(x, 3 + 5.5 * rh, bw, rh - 2); }
        q.fillStyle = FLY; q.globalAlpha = Math.min(1, (f(k, 4) + f(k, 5)) / 2 / odMax); q.fillRect(x, 3 + 6.8 * rh, bw, rh - 2); q.globalAlpha = 1; }
      q.fillStyle = css("--muted"); q.font = "10px Inter, sans-serif";
      ["left 90°", "left 45°", "ahead", "right 45°", "right 90°"].forEach((t, r) => q.fillText(t, 2, 3 + r * rh + rh - 3)); q.fillText("reflex", 2, 3 + 5.5 * rh + rh - 3); q.fillText("food odour", 2, 3 + 6.8 * rh + rh - 3);
      strip = { o, w, odMax };
    }
    g.clearRect(0, 0, w, hh); g.drawImage(strip.o, 0, 0, w, hh); const x = ml + (w - ml - 4) * i / n; g.strokeStyle = css("--fg"); g.lineWidth = 1; g.beginPath(); g.moveTo(x, 0); g.lineTo(x, hh); g.stroke();
  }
  function draw(i) { if (!E || i === frame && strip) return; frame = i; timeline(i); overview(i); zoom(i); eyes(i); brain(i); }
  const tick = () => { if (E) draw(Math.min(E.frames - 1, Math.max(0, Math.floor(video.currentTime * FPS)))); requestAnimationFrame(tick); };
  $("fly-time").onclick = ev => { const r = ev.currentTarget.getBoundingClientRect(), x = (ev.clientX - r.left - 74) / (r.width - 78); if (E) video.currentTime = Math.max(0, Math.min(1, x)) * E.frames / FPS; };
  new IntersectionObserver(es => { if (!es.some(e => e.isIntersecting)) video.pause(); else if (!S.paused) video.play().catch(() => {}); }).observe($("fly-stage"));
  addEventListener("resize", () => { strip = null; frame = -1; });

  // controls: which recorded episode, play, speed
  const host = $("fly-controls"), exs = h("span", { class: "seg" }), spd = h("span", { class: "seg" }), play = h("button", { class: "btn ghost", onclick: () => { S.paused = !video.paused; S.paused ? video.pause() : video.play(); play.textContent = S.paused ? "▶ play" : "❚❚ pause"; } }, "❚❚ pause");
  host.append(exs, play, h("label", {}, "Speed ", spd));
  segment(exs, F.examples.map(e => [e.id, `${e.level} · ${ARM[e.arm]}`]), F.examples[0].id, pick);
  segment(spd, [[.5, "½×"], [1, "1×"], [2, "2×"], [4, "4×"]], 1, v => { S.speed = +v; video.playbackRate = S.speed; });

  // measured, two registered studies; a bar is the mean over levels (3 seeds each), dots are levels, whiskers 95% bootstrap intervals over levels
  const col = { vision: FLY, map: "#6b5a86", blind: "#8c8c8c" }, hw = v => (v[2] - v[1]) / 2, AR = ["vision", "map", "blind"];
  const fly = R => AR.map(a => ({ label: `fly\n${ARM[a]}`, col: col[a], m: R.solve[a][0], h: hw(R.solve[a]), values: R.per_level[a] }));
  const best = kind => F.controllers.odour.filter(c => (F.controllers.names[c.tag] || ["", ""])[1] === kind).sort((x, y) => y.solve[0] - x.solve[0])[0];
  const ctl = (c, t, colr) => ({ label: `${t}\n${F.controllers.names[c.tag][0].split(" ")[0]}`, col: colr, m: c.solve[0], h: hw(c.solve), values: c.per, alpha: .75 });
  const B = F.results["0.35"], thin = F.results["0.15"], far = F.far && F.far.results["0.35"], opt = { ymin: 0, ymax: 100, h: 260, mb: 44 };
  // when every fly solves every run at both plumes, a second solve chart says nothing: the thin plume joins the wall-heading chart instead
  const allSolve = thin && AR.every(a => B.episodes_solved[a] === B.n[a] && thin.episodes_solved[a] === thin.n[a]);
  bars($("fly-chart"), fly(B), { ...opt, ylabel: "goal reached (%)", w: allSolve ? 640 : 420 });
  if (thin && !allSolve) bars($("fly-chart2"), fly(thin), { ...opt, ylabel: "goal reached, thin plume (%)", w: 420 }); else $("fly-chart2").closest("figure").remove();
  const RX = F.reach, S10 = 10 / 3, w10 = v => v.map(x => x * S10);                       // one decision is 0.03 s, so per 100 decisions is per 3 s
  const wt = (R, a, label, alpha) => ({ label, col: col[a], alpha, m: w10(R.wall_targets[a])[0], h: hw(w10(R.wall_targets[a])) });
  const wx = a => ({ label: `fly\n${ARM[a]}`, col: col[a], m: RX.near[`gate ${a}`].wall10[0], h: hw(RX.near[`gate ${a}`].wall10) });
  bars($("fly-chart3"), RX ? AR.map(wx) : allSolve ? AR.flatMap(a => [wt(B, a, `${ARM[a]}\naudited plume`, 1), wt(thin, a, `${ARM[a]}\nthin plume`, .6)]) : AR.map(a => wt(B, a, `fly\n${ARM[a]}`, 1)),
    { ylabel: "wall headings every 10 seconds", ymin: 0, ymax: Math.max(1, ...AR.map(a => RX ? RX.near[`gate ${a}`].wall10[2] : S10 * Math.max(B.wall_targets[a][2], allSolve ? thin.wall_targets[a][2] : 0))) * 1.15, w: RX || !allSolve ? 420 : 640, h: 260, mb: 44 });
  const FR = F.far_repaired, top = F.controllers.odour.slice().sort((x, y) => y.solve[0] - x.solve[0])[0], nl = top.per.length, ctls = [ctl(best("global-gradient"), "best deep RL", "#00938a"), ctl(best("local-plausible"), "best local rule", "#b07fd0")];
  if (RX && FR) {                                                     // far goals: without the food rule, with it, with the map, PPO with the same inputs and outputs, the strict smell
    const g = RX.far, fx = (k, label, c, alpha) => g[k] && ({ label, col: c, alpha, m: g[k].solve[0], h: hw(g[k].solve), values: g[k].per_layout });
    bars($("fly-chart4"), [{ label: "fly, without\nthe food rule", col: "#8c8c8c", m: FR.vision.solve.repaired[0], h: hw(FR.vision.solve.repaired), values: FR.vision.per_layout }, fx("gate vision", `fly\n${ARM.vision}`, col.vision), fx("gate map", `fly\n${ARM.map}`, col.map),
      fx("ppo map", "PPO, same inputs\nand outputs", "#00938a"), fx("strict vision", "fly, food too far\nto smell: search", col.vision, .55), ...ctls].filter(Boolean), { ...opt, ylabel: "far goals reached (%)", w: 760 });
    const v = g["gate vision"], p = g["ppo map"], st = g["strict vision"], n = RX.near;
    $("fly-c4").firstElementChild.textContent = "Far goals.";
    $("fly-c4").append(` The fly added its two smells, so the nearer aversive one hid the food. One rule of ours switches that fear off while it smells food. Seeing, it then reaches the goal in ${v.solved} of ${v.runs} runs at ${v.path.toFixed(1)} times the shortest path; without the rule, ${v.before}. `
      + `The near goals are unchanged: ${n["gate vision"].solved} of ${n["gate vision"].runs}. `
      + (p ? `A PPO network with the same inputs and outputs in the same body, given the map, solves ${p.solved} of ${p.runs} far runs and ${n["ppo map"].solved} of ${n["ppo map"].runs} near runs; the fly given the map, ${g["gate map"].solved} and ${n["gate map"].solved}. ` : "")
      + `In this smell model some food is always smelled, so the rule keeps fear off for the whole run; it does not show that a fly smells food from this far. ` + (st ? `With the food too weak to smell from the start and a search of ours added, the fly reaches it in ${st.solved} of ${st.runs}.` : ""));
  } else if (FR) {                                                    // the repaired fly on the far goals, beside the fly as first registered
    const fb = (a, k, label, c) => ({ label, col: c, m: FR[a].solve[k][0], h: hw(FR[a].solve[k]), values: k === "repaired" ? FR[a].per_layout : undefined });
    bars($("fly-chart4"), [fb("vision", "registered", "fly, before\nthe repair", "#8c8c8c"), fb("vision", "repaired", `fly\n${ARM.vision}`, col.vision), fb("map", "repaired", `fly\n${ARM.map}`, col.map), ...ctls], { ...opt, ylabel: "far goals reached (%)", w: 640 });
    const v = FR.vision, fails = v.solved.repaired < v.solved.runs / 2;
    $("fly-c4").firstElementChild.textContent = fails ? "Where it fails." : "Far goals.";
    $("fly-c4").append(` Seeing, the repaired fly reaches it in ${v.solved.repaired} of ${v.solved.runs} runs on ${v.layouts.repaired} of ${nl} layouts; before the repair, ${v.solved.registered}. Given the map: ${FR.map.solved.repaired}. The best controller reaches ${Math.round(top.solve[0] * nl / 100)} of ${nl} layouts.`
      + (FR.verdicts.F1 ? "" : " We predicted the repair would help here. It did not."));
  } else if (far) {
    bars($("fly-chart4"), [...fly(far), ...ctls], { ...opt, ylabel: "far goals reached (%)", w: 640 });
    $("fly-c4").append(` Seeing, the fly reaches it in ${far.episodes_solved.vision} of ${far.n.vision} runs, and no more when given the map. The best controller reaches ${Math.round(top.solve[0] * nl / 100)} of ${nl} layouts. The fly loses here.`
      + (F.repair ? ` These runs used the old steering.` : ""));
  } else $("fly-chart4").closest("figure").remove();
  // the three levels a language-model agent harness was given: it against the seeing fly
  $("fly-llm").append(...F.llm.map(r => h("div", { class: "llmrow" }, h("b", {}, r.level),
    h("span", { class: r.fly.solved === r.fly.n ? "ok" : r.fly.solved ? "part" : "no" }, `fly, seeing: ${r.fly.solved} of ${r.fly.n}${r.fly.source === "dev" ? " *" : ""}`),
    h("span", { class: r.solved ? "ok" : "no" }, `language-model agent: ${r.solved ? "solved" : "not solved"} · ${r.calls} calls · ${r.minutes} min`))));
  // before and after the steering repair: the same six runs, and the walked path over the shortest path
  if (F.repair && $("fly-pairs")) {
    const map = (e, xy, colr, t) => { const L = F.levels[e.level], R = L.occ.length, C = L.occ[0].length, P = ([x, y]) => `${(L.spawn[1] + x / L.cell_mm + .5).toFixed(2)} ${(L.spawn[0] - y / L.cell_mm + .5).toFixed(2)}`; let w = "";
      for (let r = 0; r < R; r++) for (let q = 0; q < C; q++) if (L.occ[r][q] === "0") { let n = 1; while (q + n < C && L.occ[r][q + n] === "0") n++; w += `<rect x="${q}" y="${r}" width="${n}" height="1.04"/>`; q += n - 1; }
      return `<svg viewBox="0 0 ${C} ${R}" role="img" aria-label="${e.level}, ${t}"><rect width="${C}" height="${R}" fill="var(--soft)"/><g fill="var(--fg)" shape-rendering="crispEdges">${w}</g><path d="M${xy.map(P).join("L")}" fill="none" stroke="${colr}" stroke-width="${Math.max(C, R) / 90}" stroke-linejoin="round"/><circle cx="${L.goal[1] + .5}" cy="${L.goal[0] + .5}" r="${Math.max(C, R) / 34}" fill="#e0a100"/></svg>`; };
    $("fly-pairs").replaceChildren(...F.examples.filter(e => e.before).map(e => { const fg = h("figure", {}); fg.innerHTML = `${map(e, e.before.xy, "#8c8c8c", "before")}${map(e, e.xy, FLY, "repaired")}<figcaption><b>${e.level}</b> ${e.before.decisions.toLocaleString("en")} → ${e.decisions.toLocaleString("en")} decisions</figcaption>`; return fg; }));
    const Q = F.repair.results["0.35"], V = Q.vision, SO = F.repair.steering_only && F.repair.steering_only.results["0.35"], x1 = v => v[0].toFixed(1);
    // three flies on the same runs: as first registered, steering repaired with nothing added, and with the smell memory
    const st = SO ? [["as first\nregistered", "#8c8c8c", SO.path.registered], ["steering\nrepaired", "#cda6ee", SO.path.steering], ["plus smell\nmemory", FLY, SO.path.memory]]
      : [["as first\nregistered", "#8c8c8c", V.path.registered], ["steering repaired,\nsmell memory", FLY, V.path.repaired]];
    bars($("fly-chart0"), st.map(([label, c, v]) => ({ label, col: c, m: v[0], h: hw(v) })), { ylabel: "walked path ÷ shortest path", ymin: 0, ymax: Math.ceil(Math.max(...st.map(x => x[2][2])) / 2) * 2, w: 520, h: 260, mb: 44 });
    $("fly-fix").textContent = `Our first fly reached its goals but looped on the way: seeing, the runs that arrived walked ${x1(V.path.registered)} times the shortest path. `
      + `The cause was a steering bug of ours. The walking controller takes a left-leg and a right-leg command; our code sent it forward and turn, so a fly aimed straight at its target curved right. `
      + (SO ? `With the steering repaired and nothing added to the fly, it walks ${x1(SO.path.steering)} times the shortest path. Four leaky units of ours that hold the last ${F.repair.seconds} s of smell bring that to ${x1(SO.path.memory)}. `
        : `With the steering repaired and a ${F.repair.seconds} s memory of what it just smelled, it walks ${x1(V.path.repaired)} times the shortest path. `)
      + `Top: before. Bottom: the same run, repaired.`;
    $("fly-c0").append(SO ? ` Runs in which all three arrived, ${SO.levels} of ${F.test_levels.length} levels. Runs solved: ${SO.solved.registered}, ${SO.solved.steering} and ${SO.solved.memory} of ${SO.runs}.`
      : ` Runs in which both arrived, ${V.both} of ${F.test_levels.length} levels. Runs solved went from ${V.solved.registered} to ${V.solved.repaired} of ${B.n.vision}.`);
  } else document.querySelectorAll(".flyfix").forEach(e => e.remove());
  // headline and limits, written from the data so no number is typed by hand
  const es = B.episodes_solved, R26 = F.registered26["0.35"], pc = v => Math.round(v[0]);
  $("fly-h").textContent = `Measured on ${F.test_levels.length} levels its eyes never trained on: seeing, it reaches the goal in ${es.vision} of ${B.n.vision} runs`;
  if (allSolve) $("fly-c1").append(` All three reach the goal on every run, ${es.vision} of ${B.n.vision} each. The same holds at the thin plume, where odour reaches the fly less than half as often.`);
  else if (thin) $("fly-c2").append(` Seeing, it solves ${thin.episodes_solved.vision} of ${thin.n.vision} runs; given the map ${thin.episodes_solved.map}, with no wall sense ${thin.episodes_solved.blind}.`);
  $("fly-c3").append(` Seeing, ${(RX ? RX.near["gate vision"].wall10[0] : S10 * B.wall_targets.vision[0]).toFixed(1)} times every 10 seconds; with no wall sense, ${(RX ? RX.near["gate blind"].wall10[0] : S10 * B.wall_targets.blind[0]).toFixed(1)}.`
    + (pc(B.solve.vision) >= pc(B.solve.blind) + 5 ? " It also arrives more often." : " It does not arrive more often: food odour does not enter walls, so smell alone avoids most of them."));
  if (F.ablate) {                                                     // memory x fear, one code path; the last row erases what the mushroom body learned
    const G = F.ablate, cell = (su, k) => G[su][k] ? `${G[su][k].solved} of ${G[su][k].runs}` : "", row = (c, ...t) => h("div", { class: `ablrow ${c}` }, h("div", {}, t[0]), h("span", {}, t[1]), h("span", {}, t[2]));
    $("fly-ablbox").hidden = false;
    $("fly-abl").append(row("hd", "", "near goals", "far goals"), ...[["none", "scanned fly alone", ""], ["mem", "with a 0.9 s smell memory", ""], ["gate", "with fear of the aversive smell off", ""], ["both", "with both", "top"], ["naive", "with both, and the mushroom body's learning erased", ""]].filter(([k]) => G.far[k] && G.near[k]).map(([k, t, c]) => row(c, t, cell("near", k), cell("far", k))));
    $("fly-c5").append(` Each does one job. Memory gets it into goals set in a notch of a wall and takes the walk from ${G.near.none.path} to ${G.near.mem.path} times the shortest path. Switching fear off opens the far goals. `
      + `With fear off only the sign of the brain's food score steers the fly, not its size${G.far.naive ? "; with the learning erased there is no score, and it is lost" : ""}. Registered before the runs; ${Object.values(G.replay).reduce((a, v) => a + v[0], 0)} of ${Object.values(G.replay).reduce((a, v) => a + v[1], 0)} repeated runs equal the earlier ones.${G.far.naive ? " The last row has one seed a level." : ""}`);
  }
  $("fly-note").textContent = `Pre-registered, three seeds a level, nothing tuned on these levels. The fly's position and heading are read from the simulator. `
    + `Odour is sampled at the four neighbouring cells. The wall neurons are our own spiking model fitted on five other levels, not wiring read from the brain scan. `
    + `A goal is set by a fixed rule, not by the game's win condition. Physics runs on the CPU. ${F.dropped.length} more levels compile to the same layout as a fitting level and are left out; `
    + `with them the three flies arrive in ${AR.map(a => `${R26.episodes_solved[a]} (${ARM[a]})`).join(", ")} of ${R26.n.vision} runs.`
    + (thin && thin.episodes_solved.vision - thin.episodes_solved.map >= 5 ? " Why the seeing fly holds up better than the fly given the map at the thin plume was not tested." : "")
    + (far ? " The 13 trained controllers are point agents without a body." : " The far-goal study is still running.")
    + (F.repair ? ` The smell memory is four leaky units of ours, one for each direction, not wiring read from the brain scan.` + (RX ? ` The food rule is one gate of ours as well, registered before its test runs; so is the search used when no food can be smelled.` : FR ? ` The far-goal layouts were run again with the repaired fly.` : ` The far-goal layouts were run with the old steering and have not been repeated.`) : "");
  pick(F.examples[0].id); requestAnimationFrame(tick);
  return { get frame() { return frame; }, get example() { return E; }, video, pick };
}
