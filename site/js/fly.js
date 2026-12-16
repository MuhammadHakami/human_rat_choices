// "A scanned fly in ARC-AGI-3": recorded episodes of the NeuroMechFly body on ARC-AGI-3 levels compiled to 3-D, replayed in step with
// what the fly sensed: its compound eyes, the OFF spiking layer and five wall neurons, optic flow, antennae, mushroom body and reflex.
// Data: data/fly/ (tools/build_site_fly.py, from the registered study in the embodiome repository). Nothing is simulated in the page.
import { $, h, segment } from "./dom.js";
import { bars } from "./charts.js";

const FLY = "#c77d1a", WALL = "#c0392b", OPEN = "#0e7a63", RAYS = [-90, -45, 0, 45, 90], NF = 28, NO = 1442, FPS = 25;
const ARM = { vision: "sees the walls", map: "given the map", blind: "no wall sense" };
const ctx = c => { const r = devicePixelRatio || 1, w = c.clientWidth, hh = c.clientHeight, W = Math.round(w * r), H = Math.round(hh * r); if (c.width !== W || c.height !== H) { c.width = W; c.height = H; }
  const g = c.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0); return [g, w, hh]; };                      // CSS sets the size; the buffer follows it
const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
// the OFF spiking layer of the page = the study's (arc_fly/vision/wall_sense.py): LIF, 30 steps of 1 ms, tau 10, gain 4, threshold 1
const spikes = lum => { let v = 0, n = 0; const I = 4 * (1 - lum / 255); for (let t = 0; t < 30; t++) { v += (I - v) / 10; if (v >= 1) { n++; v = 0; } } return n; };
let EY = [0, 1];
const SPK = Uint8Array.from({ length: 256 }, (_, l) => spikes(l));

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
      + (E.vision_acc != null ? ` · wall neurons right ${(100 * E.vision_acc).toFixed(0)}%` : "");
    arc(); draw(0);
  }
  // the level as ARC-AGI-3 shows it (64 x 64 colour indices, first frame)
  function arc() { const c = $("fly-arc"), g = c.getContext("2d"); c.width = c.height = 256; for (let i = 0; i < 4096; i++) { g.fillStyle = F.palette[parseInt(L.arc[i], 16)]; g.fillRect((i % 64) * 4, (i >> 6) * 4, 4, 4); } }
  const rc = (x, y) => [L.spawn[0] - y / L.cell_mm, L.spawn[1] + x / L.cell_mm];                 // world mm -> grid (row, column), as the study
  function overview(i) {
    const c = $("fly-over"), [g, w, hh] = ctx(c), R = L.occ.length, C = L.occ[0].length, s = Math.min(w / C, hh / R), ox = (w - C * s) / 2, oy = (hh - R * s) / 2;
    g.clearRect(0, 0, w, hh); g.fillStyle = css("--soft"); g.fillRect(ox, oy, C * s, R * s); g.fillStyle = css("--fg");
    for (let r = 0; r < R; r++) for (let q = 0; q < C; q++) if (L.occ[r][q] === "0") g.fillRect(ox + q * s, oy + r * s, s + .5, s + .5);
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
  const col = { vision: FLY, map: "#1b6ca8", blind: "#8c8c8c" }, hw = v => (v[2] - v[1]) / 2, AR = ["vision", "map", "blind"];
  const fly = R => AR.map(a => ({ label: `fly\n${ARM[a]}`, col: col[a], m: R.solve[a][0], h: hw(R.solve[a]), values: R.per_level[a] }));
  const best = kind => F.controllers.odour.filter(c => (F.controllers.names[c.tag] || ["", ""])[1] === kind).sort((x, y) => y.solve[0] - x.solve[0])[0];
  const ctl = (c, t, colr) => ({ label: `${t}\n${F.controllers.names[c.tag][0].split(" ")[0]}`, col: colr, m: c.solve[0], h: hw(c.solve), values: c.per, alpha: .75 });
  const B = F.results["0.35"], thin = F.results["0.15"], far = F.far && F.far.results["0.35"], opt = { ymin: 0, ymax: 100, h: 260, mb: 44 };
  bars($("fly-chart"), fly(B), { ...opt, ylabel: "levels solved (%)", w: 420 });
  if (thin) bars($("fly-chart2"), fly(thin), { ...opt, ylabel: "solved, thin plume (%)", w: 420 }); else $("fly-chart2").closest("figure").remove();
  bars($("fly-chart3"), AR.map(a => ({ label: `fly\n${ARM[a]}`, col: col[a], m: B.wall_targets[a][0], h: hw(B.wall_targets[a]) })),
    { ylabel: "wall headings per 100 decisions", ymin: 0, ymax: Math.max(1, ...AR.map(a => B.wall_targets[a][2])) * 1.15, w: 420, h: 260, mb: 44 });
  if (far) bars($("fly-chart4"), [...fly(far), ctl(best("global-gradient"), "best deep RL", "#6b7480"), ctl(best("local-plausible"), "best local rule", "#b07fd0")], { ...opt, ylabel: "far goals solved (%)", w: 640 });
  else $("fly-chart4").closest("figure").remove();
  if (far) { const top = F.controllers.odour.slice().sort((x, y) => y.solve[0] - x.solve[0])[0], n = top.per.length;
    $("fly-c4").append(` Seeing, the fly solves ${far.episodes_solved.vision} of ${far.n.vision} runs, and no more when given the map. The best controller solves ${Math.round(top.solve[0] * n / 100)} of ${n} layouts. The fly loses here.`); }
  // the three levels a language-model agent harness was given: it against the seeing fly
  $("fly-llm").append(...F.llm.map(r => h("div", { class: "llmrow" }, h("b", {}, r.level),
    h("span", { class: r.fly.solved === r.fly.n ? "ok" : r.fly.solved ? "part" : "no" }, `fly, seeing: ${r.fly.solved} of ${r.fly.n}${r.fly.source === "dev" ? " *" : ""}`),
    h("span", { class: r.solved ? "ok" : "no" }, `language-model agent: ${r.solved ? "solved" : "not solved"} · ${r.calls} calls · ${r.minutes} min`))));
  // headline and limits, written from the data so no number is typed by hand
  const es = B.episodes_solved, R26 = F.registered26["0.35"], pc = v => Math.round(v[0]);
  $("fly-h").textContent = `Measured on ${F.test_levels.length} ARC-AGI-3 levels its eyes never trained on: seeing, it solves ${es.vision} of ${B.n.vision} runs`;
  if (thin) $("fly-c2").append(` Seeing, it solves ${thin.episodes_solved.vision} of ${thin.n.vision} runs; given the map ${thin.episodes_solved.map}, with no wall sense ${thin.episodes_solved.blind}.`);
  $("fly-c3").append(pc(B.solve.vision) >= pc(B.solve.blind) + 5 ? " It also solves more." : " It does not solve more: food odour does not enter walls, so smell alone avoids most of them.");
  $("fly-note").textContent = `Pre-registered ${F.registered.slice(0, 10)}, three seeds a level, nothing tuned on these levels. The fly's position and heading are read from the simulator. `
    + `Odour is sampled at the four neighbouring cells. The wall neurons are our own spiking model fitted on five other levels, not wiring read from the brain scan. `
    + `A goal is set by a fixed rule, not by the game's win condition. Physics runs on the CPU. ${F.dropped.length} more levels compile to the same layout as a fitting level and are left out; `
    + `with them the three flies solve ${AR.map(a => `${R26.episodes_solved[a]} (${ARM[a]})`).join(", ")} of ${R26.n.vision} runs.`
    + (thin ? " Why the seeing fly holds up better than the fly given the map at the thin plume was not tested." : "")
    + (far ? " The 13 trained controllers are point agents without a body." : " The far-goal study is still running.");
  pick(F.examples[0].id); requestAnimationFrame(tick);
  return { get frame() { return frame; }, get example() { return E; }, video, pick };
}
