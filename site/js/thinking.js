// "What each agent knows, and what it uses": the four agents in the same live episode; every decision, each agent's inner state
// is read through its Platonic map (platonic.js) and drawn against the truth. Live interventions (erase a level's subspace of the
// hidden layer, silence or move the circuit's memory) and the measured four-level evidence (levels.json, tools/levels_study.py).
import { Env, rng, pick, MOVES } from "./sim.js";
import { fit, drawView, drawRoom, COL } from "./viz.js";
import { bars } from "./charts.js";
import { $, h, sel, segment } from "./dom.js";
import { AGENTS, build, reader, half, truth, KEYS, CORP, argmax, soft } from "./platonic.js";

const NAME = { move: "next move", ahead: "wall ahead", reg: "where it is", dir: "goal direction", dir_moved: "goal direction\n(moved goal)", near: "goal near/far" };
const TAG = { reg: "place", ahead: "ahead", dir: "goal", near: "near/far", move: "move" };
const ROWS = [...AGENTS.map(a => [a.key, a.name, a.col]), ["camera", "Camera alone", "#8c8c8c"]];
const ANG = d => d * Math.PI / 4;                                                     // 0 = north, clockwise

export function thinkingSection(D, get) {
  const P = D.P, LV = D.LV, SUB = D.LVS, S = { speed: 3, playing: true, auto: true, int: "none", memGoal: null }, U = rng((Date.now() % 1e9) >>> 0), bin = f => get(f, "arrayBuffer"), cache = {};
  const load = (k, f) => cache[k] ??= f(); let dirs = null, lanes = null, ep = null, trial = 0, pending = false, cards = [];
  const tally = Object.fromEntries(AGENTS.map(a => [a.key, Object.fromEntries(KEYS.map(q => [q, [0, 0]]))]));
  const pick1 = a => a[Math.floor(U() * a.length)];
  async function reset(same = false) {
    if (!same) S.memGoal = null;
    const old = same && ep, seed = old ? ep.seed : S.seed ?? pick1(D.C.seeds), unseen = old ? ep.unseen : U() < .6, my = ++trial, room = D.E.rooms.find(r => r.configuration === 100 + 2 * (seed % 8) + unseen);
    const E = old ? ep : { seed, unseen, room, goalKind: U() < .65 ? "moved" : "familiar", start: D.E.starts[Math.floor(U() * D.E.starts.length)], rot: Math.floor(U() * 3), u: Math.floor(U() * 1e9) };
    dirs ??= half(await bin("platonic/dirs.f16")); const goal = E.goalKind === "moved" ? room.moved_goal : room.familiar_goal;
    const next = await Promise.all(AGENTS.map(async A => {
      const name = `${A.key}_${seed}`, ag = await load(`a${name}`, () => build(A.key, seed, get, D.C)), map = await load(`m${name}`, async () => reader(await bin(`platonic/${name.replace("@", "-")}.bin`), P.maps[name], dirs));
      intervene(ag, A.key, seed); if (ag.L) ag.L.hippo.reset();                          // fresh episode memory (dips, depressed links)
      const env = new Env(D.E, { walkable: room.walkable, goal }, 1, () => ({ spawn: E.start, rotation_index: E.rot }));
      const l = { A, ag, map, env, x: env.reset()[0], u: rng(E.u), done: false }; think(l); return l;
    }));
    if (my !== trial) return; ep = E; lanes = next;
    $("pl-cap").innerHTML = `<b>Live episode ${trial}</b> · seed ${seed} · room ${room.pair + 1}${room.stage} ${unseen ? "(never seen)" : "(trained)"} · ${E.goalKind === "moved" ? "moved goal" : "old goal"} · start (${E.start}) · same room, start and random numbers for all four`;
    build_(); draw();
  }
  // Interventions (as tools/levels_study.py): erase a level's subspace U of h (h - U U^T (h - mu)), silence the memory (kappa 0),
  // or move the memory's goal (G' = kernel at the clicked cell x max G).
  function intervene(ag, key, seed) {
    const sub = SUB?.[`${key}_${seed}`], U_ = sub && /^L[1-4]$/.test(S.int) ? sub.U[S.int] : null;
    ag.P.hook = U_ ? hh => { const r = U_[0].length, c = new Float64Array(r); for (let d = 0; d < 64; d++) for (let j = 0; j < r; j++) c[j] += U_[d][j] * (hh[d] - sub.mu[d]);
      const o = new Float32Array(64); for (let d = 0; d < 64; d++) { let v = hh[d]; for (let j = 0; j < r; j++) v -= U_[d][j] * c[j]; o[d] = v; } return o; } : null;
    if (ag.L) { const hp = ag.L.hippo; hp.G0 ??= Float64Array.from(hp.G); hp.k0 ??= hp.k; hp.k = S.int === "mem" ? 0 : hp.k0;
      if (S.memGoal) { const m = Math.max(...hp.G0), [gr, gc] = S.memGoal, sg = hp.sig; hp.G = Float64Array.from({ length: 100 }, (_, x) => m * Math.exp(-((Math.floor(x / 10) - gr) ** 2 + (x % 10 - gc) ** 2) / (2 * sg * sg))); }
      else hp.G = Float64Array.from(hp.G0); }
  }
  function think(l) {                                       // one decision: act, read the inner state, and the truth it should match
    const o = l.ag.act(l.x), a = pick(o.p, l.u()), w = l.env.w[0];
    l.o = o; l.a = a; l.read = l.map(l.ag.feat(o)); l.tru = truth(l.env.walk, w.pos, w.heading, l.env.goal, a);
    for (const q of KEYS) { const t = tally[l.A.key][q]; t[0] += +(argmax(l.read[q]) === l.tru[q]); t[1]++; }
  }
  function tick() {
    if (!lanes) return; let any = false;
    for (const l of lanes) { if (l.done) continue; any = true; const r = l.env.step([l.a]);
      if (r.done[0]) { l.done = true; l.result = l.env.completed.at(-1); } else { l.x = r.obs[0]; think(l); } }
    draw(); if (!any && S.auto && !pending) { pending = true; setTimeout(() => { pending = false; if (S.auto) reset(); }, 1400); }
  }
  function build_() {
    const host = $("pl-lanes"); host.innerHTML = "";
    cards = lanes.map(l => {
      const c = { view: h("canvas", { class: "plview" }), room: h("canvas", { class: "plsq" }), dir: h("canvas", { class: "plsq" }), move: h("canvas", { class: "plsq" }), say: h("div", { class: "plsay" }), meter: h("div", { class: "plmeter" }), badge: h("span", { class: "ctxbadge" }) };
      if (l.ag.L) { c.room.style.cursor = "crosshair"; c.room.title = "click: move this circuit's memory of the goal here";
        c.room.onclick = ev => { const r = c.room.getBoundingClientRect(), q = Math.floor((ev.clientX - r.left) / r.width * 10), w = Math.floor((ev.clientY - r.top) / r.height * 10);
          if (ep.room.walkable[w]?.[q]) { S.memGoal = [w, q]; reset(true); } }; }
      host.append(h("div", { class: "pllane", style: `--c:${l.A.col}` }, h("h3", {}, h("span", {}, l.A.name, h("small", {}, l.A.sub)), c.badge), c.view,
        h("div", { class: "pltrio" }, fig(c.room, "where it is"), fig(c.dir, "where the goal is"), fig(c.move, "next move")), c.say, c.meter));
      return c;
    });
    requestAnimationFrame(() => { for (const c of cards) { fit(c.view, c.view.clientWidth, c.view.clientWidth * 36 / 64); for (const k of ["room", "dir", "move"]) fit(c[k], c[k].clientWidth, c[k].clientWidth); } draw(); });
  }
  const fig = (cv, t) => h("figure", {}, cv, h("figcaption", {}, t));
  function draw() {
    if (!lanes || !cards.length) return;
    lanes.forEach((l, j) => {
      const c = cards[j], w = l.done ? l.result : l.env.w[0], R = l.read, T = l.tru, col = l.A.col;
      if (c.view.width) { drawView(c.view, l.env.frame(w.pos, w.heading, w.rot).img, D.E.view); wallBadge(c.view, soft(R.ahead)[1], T.ahead); }
      if (c.room.width) { drawRoom(c.room, ep.room.walkable, { goal: l.env.goal, alt: l.ag.L && S.memGoal ? S.memGoal : null, path: w.path, pos: w.pos, heading: w.heading, col }); regions(c.room, soft(R.reg), T.reg, col); }
      if (c.dir.width) compass(c.dir, soft(R.dir), T.dir, argmax(R.near), T.near, col);
      if (c.move.width) moves(c.move, soft(R.move), l.o.p, l.a, col);
      c.say.innerHTML = l.done ? (l.result.success ? `<b class="ok">reached the goal in ${l.result.decisions} moves</b>` : `<b class="bad">time out</b>`)
        : KEYS.map(q => `<span class="${argmax(R[q]) === T[q] ? "hit" : "miss"}" title="read: ${CORP[q][argmax(R[q])]} · true: ${CORP[q][T[q]]}">${CORP[q][argmax(R[q])]}</span>`).join(" ");
      c.meter.innerHTML = KEYS.map(q => { const [a, n] = tally[l.A.key][q]; return `<i title="${NAME[q]}: read right ${a} of ${n} decisions"><b style="width:${n ? 100 * a / n : 0}%"></b><em>${TAG[q]}</em></i>`; }).join("");
      const t = KEYS.reduce((s, q) => s + tally[l.A.key][q][0], 0), n = KEYS.reduce((s, q) => s + tally[l.A.key][q][1], 0); c.badge.textContent = `${n ? Math.round(100 * t / n) : 0}% right`; c.badge.title = "share of readouts that match the truth, this visit";
    });
  }
  // the camera: what it sees; the badge: is a wall straight ahead, read from inside (fill) against the truth (✓ or ✗)
  function wallBadge(cv, p, t) {
    const g = cv.getContext("2d"), W = cv.width / (g.getTransform().a || 1), right = (p > .5) === !!t;
    g.fillStyle = "rgba(0,0,0,.55)"; g.fillRect(6, 6, 104, 20); g.fillStyle = p > .5 ? "#e74c3c" : "#2ecc71"; g.fillRect(8, 20, 100 * p, 4);
    g.fillStyle = "#fff"; g.font = "600 11px system-ui"; g.fillText(`${p > .5 ? "wall ahead" : "open ahead"} ${right ? "✓" : "✗"}`, 10, 18); void W;
  }
  function regions(cv, p, t, col) {                                    // 3 x 3 bands of the room: fill = read, dashed = true
    const g = cv.getContext("2d"), S = cv.width / (g.getTransform().a || 1), c = S / 10, B = [[0, 3], [3, 7], [7, 10]], m = Math.max(...p);
    for (let i = 0; i < 9; i++) { const [r0, r1] = B[Math.floor(i / 3)], [q0, q1] = B[i % 3];
      g.globalAlpha = .55 * p[i] / m; g.fillStyle = col; g.fillRect(q0 * c, r0 * c, (q1 - q0) * c, (r1 - r0) * c); g.globalAlpha = 1;
      if (i === t) { g.setLineDash([5, 4]); g.lineWidth = 2.5; g.strokeStyle = "#111"; g.strokeRect(q0 * c + 1.5, r0 * c + 1.5, (q1 - q0) * c - 3, (r1 - r0) * c - 3); g.setLineDash([]); } }
  }
  function compass(cv, p, t, nearRead, nearTrue, col) {                // 8 petals = read goal direction; dashed spoke + star = true
    const g = cv.getContext("2d"), S = cv.width / (g.getTransform().a || 1), o = S / 2, R = S * .42, m = Math.max(...p), dark = matchMedia("(prefers-color-scheme: dark)").matches;
    g.clearRect(0, 0, S, S); g.strokeStyle = dark ? "#555" : "#ccc"; g.lineWidth = 1; g.beginPath(); g.arc(o, o, R, 0, 7); g.stroke();
    for (let d = 0; d < 8; d++) { const a = ANG(d), L = R * (.12 + .88 * p[d] / m), s = Math.PI / 9;
      g.beginPath(); g.moveTo(o, o); g.lineTo(o + Math.sin(a - s) * L, o - Math.cos(a - s) * L); g.lineTo(o + Math.sin(a + s) * L, o - Math.cos(a + s) * L); g.closePath();
      g.fillStyle = col; g.globalAlpha = .2 + .8 * p[d] / m; g.fill(); g.globalAlpha = 1; }
    const a = ANG(t); g.setLineDash([4, 3]); g.strokeStyle = dark ? "#eee" : "#111"; g.lineWidth = 2; g.beginPath(); g.moveTo(o, o); g.lineTo(o + Math.sin(a) * R, o - Math.cos(a) * R); g.stroke(); g.setLineDash([]);
    g.fillStyle = COL.gold; g.beginPath(); g.arc(o + Math.sin(a) * R, o - Math.cos(a) * R, S * .045, 0, 7); g.fill(); g.strokeStyle = "#000"; g.lineWidth = .8; g.stroke();
    g.fillStyle = dark ? "#ddd" : "#333"; g.font = `600 ${Math.round(S * .09)}px system-ui`; g.textAlign = "center";
    g.fillText("N", o, S * .07); g.font = `${Math.round(S * .075)}px system-ui`; g.fillText(`${nearRead ? "far" : "near"} ${nearRead === nearTrue ? "✓" : "✗"}`, o, S - 3); g.textAlign = "start";
  }
  function moves(cv, p, pol, a, col) {                                  // petals = next move read from inside; black arrows = the policy; ring = the move made
    const g = cv.getContext("2d"), S = cv.width / (g.getTransform().a || 1), o = S / 2, R = S * .42, m = Math.max(...p), dark = matchMedia("(prefers-color-scheme: dark)").matches;
    g.clearRect(0, 0, S, S);
    MOVES.forEach(([dr, dc], k) => { const L = R * (.15 + .85 * p[k] / m), s = .42, ux = dc, uy = dr, vx = -uy, vy = ux;
      g.beginPath(); g.moveTo(o, o); g.lineTo(o + (ux + vx * s) * L, o + (uy + vy * s) * L); g.lineTo(o + (ux - vx * s) * L, o + (uy - vy * s) * L); g.closePath();
      g.fillStyle = col; g.globalAlpha = .2 + .7 * p[k] / m; g.fill(); g.globalAlpha = 1;
      const Lp = R * (.1 + .9 * pol[k]); g.strokeStyle = dark ? "#eee" : "#111"; g.lineWidth = 1.5 + 3 * pol[k]; g.lineCap = "round"; g.beginPath(); g.moveTo(o, o); g.lineTo(o + ux * Lp, o + uy * Lp); g.stroke();
      if (k === a) { g.strokeStyle = COL.gold; g.lineWidth = 3; g.beginPath(); g.arc(o + ux * R * .92, o + uy * R * .92, S * .07, 0, 7); g.stroke(); } });
  }
  // controls
  const ctl = $("pl-controls"), speed = h("input", { type: "range", min: 1, max: 12, value: S.speed, oninput: () => S.speed = +speed.value });
  ctl.append(sel("Seed", [["", "random"], ...D.C.seeds.map(s => [s, s])], "", v => { S.seed = v ? +v : undefined; reset(); }), h("label", {}, "Speed", speed),
    h("button", { class: "btn", onclick: () => S.playing = !S.playing }, "▶ / ❚❚"), h("button", { class: "btn ghost", onclick: () => { S.playing = false; tick(); } }, "step"),
    h("button", { class: "btn ghost", onclick: () => reset() }, "🎲 new episode"), h("label", {}, h("input", { type: "checkbox", checked: "", onchange: e => S.auto = e.target.checked }), "loop"));
  let acc = 0, last = performance.now(), visible = false; new IntersectionObserver(es => visible = es.some(e => e.isIntersecting)).observe($("pl-lanes"));
  const loop = t => { acc += (t - last) / 1000 * S.speed; last = t; if (S.playing && visible && !document.hidden) while (acc >= 1) { acc -= 1; tick(); } else acc = Math.min(acc, 1); requestAnimationFrame(loop); };
  requestAnimationFrame(loop); addEventListener("resize", () => lanes && build_());
  const iseg = $("pl-int"); if (iseg) segment(iseg, [["none", "no intervention"], ["L1", "erase L1 wall"], ["L2", "erase L2 moves"], ["L3", "erase L3 decision"], ["L4", "erase L4 forecast"], ["mem", "silence the memory"]], S.int,
    v => { if (v !== S.int) { S.int = v; if (lanes) reset(true); } });
  // measured evidence: tools/levels_study.py, pre-registered, 5 seeds; never-seen room, moved goal
  if (LV) board();
  function board() {
    const NS = "http://www.w3.org/2000/svg", el = (t, at, par) => { const e = document.createElementNS(NS, t); for (const k in at) e.setAttribute(k, at[k]); par.appendChild(e); return e; };
    const tip = (e, t) => { el("title", {}, e).textContent = t; return e; }, sig = x => Math.abs(x.m) > x.ci;
    // A: readable (Platonic readout above the best guess) vs used (erasing it hurts more than matched random subspaces)
    const LVL = [["L1", "Recognition", "wall ahead"], ["L2", "Behavior", "open moves"], ["L3", "Decision", "next move"], ["L4", "Prediction", "best move to goal"], ["mem", "Memory", "goal map (circuit)"]];
    { const host = $("lv-matrix"), cw = 150, ch = 54, ml = 150, mt = 46, W = ml + cw * AGENTS.length + 4, H = mt + ch * LVL.length + 4;
      host.innerHTML = ""; const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart", role: "img" }, host);
      AGENTS.forEach((A, j) => { el("text", { x: ml + cw * j + cw / 2, y: 16, "text-anchor": "middle", class: "tick", fill: A.col, "font-weight": 700 }, svg).textContent = A.name;
        ["readable", "used"].forEach((t, k) => { el("text", { x: ml + cw * j + 40 + k * 66, y: 36, class: "tick", "text-anchor": "middle" }, svg).textContent = t; }); });
      LVL.forEach(([lv, name, what], i) => {
        const y = mt + ch * i;
        el("text", { x: 8, y: y + 22, class: "tick", "font-weight": 700 }, svg).textContent = lv === "mem" ? name : `${lv} ${name}`;
        el("text", { x: 8, y: y + 37, class: "tick" }, svg).textContent = what;
        AGENTS.forEach((A, j) => {
          const x0 = ml + cw * j, Q = LV.per[A.key]; el("rect", { x: x0 + 2, y: y + 2, width: cw - 6, height: ch - 6, rx: 6, fill: "var(--soft)" }, svg);
          let cells;
          if (lv === "mem") cells = [null, Q.memory_off ? { m: -Q.memory_off.m, ci: Q.memory_off.ci, t: `silencing the memory: success ${Q.memory_off.m} ± ${Q.memory_off.ci} points` } : null];
          else { const e = Q.erase[lv], r = Q.read[lv];
            cells = [{ m: r.m, ci: r.ci, t: `read from inside (Platonic readout): ${r.m > 0 ? "+" : ""}${r.m} ± ${r.ci} points above the best guess` },
                     { m: e.metric === "success" ? -e.m : e.m, ci: e.ci, t: `erasing ${lv} vs 20 random subspaces: ${e.metric === "success" ? "goal reached" : "walking into walls"} ${e.m > 0 ? "+" : ""}${e.m} ± ${e.ci} points` }]; }
          cells.forEach((c, k) => {
            const cx = x0 + 12 + k * 66, cy = y + 10, bw = 56, bh = ch - 22;
            if (!c) { el("text", { x: cx + bw / 2, y: cy + bh / 2 + 4, "text-anchor": "middle", class: "tick", opacity: .45 }, svg).textContent = "—"; return; }
            const s = sig(c) && c.m > 0, col = c.m > 0 ? A.col : "#8c8c8c", a = Math.min(1, Math.abs(c.m) / 50);   // only a positive, CI-clear effect is filled
            tip(el("rect", { x: cx, y: cy, width: bw, height: bh, rx: 4, fill: s ? col : "none", "fill-opacity": .2 + .8 * a, stroke: col, "stroke-width": 1.2, "stroke-dasharray": s ? "" : "3 2", "stroke-opacity": s ? 1 : .6 }, svg), c.t + (s ? "" : sig(c) ? " (below zero: not readable / erasing did not hurt)" : " (within the 95% CI: no effect shown)"));
            el("text", { x: cx + bw / 2, y: cy + bh / 2 + 4, "text-anchor": "middle", class: "cellv", "font-weight": s ? 700 : 400, opacity: s ? 1 : .6, fill: s && a > .5 ? "#fff" : "var(--fg)" }, svg).textContent = `${c.m >= 0 ? "+" : "−"}${Math.abs(c.m).toFixed(0)}`;
          });
        });
      }); }
    // B: where the goal lives: reach a counterfactual goal, as is vs after moving the memory (circuit) or steering h along L4 (networks)
    { const short = { "bl8@human_bc": "circuit", human_bc: "human", rat_bc: "rat", "ppo@cold_ppo": "PPO" }, g = [];
      AGENTS.forEach(A => { const st = LV.per[A.key].steer, n = short[A.key];
        g.push({ label: `${n}\nas is`, col: A.col, alpha: .35, values: st.natural.seeds });
        if (st.memory_edit) g.push({ label: `${n}\nmemory`, col: A.col, values: st.memory_edit.seeds });
        else { g.push({ label: `${n}\nsteer`, col: A.col, values: st.steer_L4.seeds }); g.push({ label: `${n}\nrandom`, col: "#8c8c8c", alpha: .5, values: st.steer_random.seeds }); } });
      bars($("lv-steer"), g, { ylabel: "reach the new goal (%)", ymin: 0, ymax: 100, w: 720, h: 250, mb: 40 }); }
    // C: history: change when the agent keeps nothing but the current view (amnesia)
    { const host = $("lv-time"), rows = AGENTS.flatMap(A => [[A, "success", "goal reached"], [A, "into_wall", "walks into walls"]]), rh = 22, ml = 250, W = 660, H = rows.length * rh + 30, X = v => ml + (W - ml - 20) * (v + 100) / 200;
      host.innerHTML = ""; const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart", role: "img" }, host);
      el("line", { x1: X(0), x2: X(0), y1: 4, y2: H - 22, class: "base" }, svg);
      [-100, -50, 0, 50, 100].forEach(t => { el("text", { x: X(t), y: H - 6, "text-anchor": "middle", class: "tick" }, svg).textContent = t > 0 ? `+${t}` : t; });
      rows.forEach(([A, k, t], i) => { const r = LV.per[A.key].amnesia[k], y = 6 + i * rh;
        el("text", { x: ml - 8, y: y + 14, "text-anchor": "end", class: "tick", fill: A.col, "font-weight": k === "success" ? 700 : 400 }, svg).textContent = k === "success" ? `${A.name}: ${t}` : t;
        tip(el("rect", { x: Math.min(X(0), X(r.m)), y: y + 3, width: Math.max(1, Math.abs(X(r.m) - X(0))), height: rh - 8, rx: 3, fill: A.col, opacity: sig(r) ? .85 : .3 }, svg), `${A.name}, ${t}: ${r.m > 0 ? "+" : ""}${r.m} ± ${r.ci} points without history`);
        el("line", { x1: X(r.m - r.ci), x2: X(r.m + r.ci), y1: y + rh / 2 - 1, y2: y + rh / 2 - 1, class: "err" }, svg); }); }
  }
  return { reset, tick, get lanes() { return lanes; }, tally };
}
