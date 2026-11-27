// Memory over time: our goal memory against the CMM memory adapted to local rules, both inside the same spiking goal-map
// circuit, deciding live in looped random episodes. Data: data/memory.json (tools/build_site_memory.py); checked by site/test/memory.mjs.
import { Env, Prior, stage7, stageCMM, rng, pick, MOVE_NAMES, NXT } from "./sim.js";
import { bumps } from "./protocol.js";
import { fit, drawRoom, PRIOR_INFO } from "./viz.js";
import { bars } from "./charts.js";
import { $, h, sel, segment } from "./dom.js";

const ARM = { ours: { t: "Our goal memory", col: "#0e7a63", sub: "one goal map on the place cells · dopamine dip at every visited place" },
  cmm: { t: "CMM memory, local rules", col: "#b5651d", sub: "8 long-term slots · 10-step short-term delay line · slot dip · attention" } };
const LBL = { ours: "ours", rep: "CMM", rep_d0: "CMM\nno dip", rep_M45: "CMM\nfull STM", rep_L1: "CMM\n1 slot", rep_sync: "CMM\n+sync", add1: "ours\n+trace 1", add3: "ours\n+trace 3", stm: "no long-\nterm mem." };
const PROBES = [["moved_heldout_room", "moved goal, never-seen room"], ["familiar_heldout_room", "old goal, never-seen room"], ["moved_trained_room", "moved goal, trained room"], ["familiar_trained_room", "old goal, trained room"]];
const cellName = s => `(${Math.floor(s / 10)},${s % 10})`;

export function memorySection(D, get) {
  const M = D.M, host = $("mem-lanes"), S = { speed: 4, auto: true, playing: true }, tally = { ours: [0, 0], cmm: [0, 0] }; let lanes = null, trial = 0, ep = null, pending = false;
  const U = rng((Date.now() % 1e9) >>> 0), bin = f => get(f, "arrayBuffer"), cache = {};
  const load = f => cache[f] ??= bin(f);
  const seeds = [...new Set(M.units.map(u => u.seed))], priors = [...new Set(M.units.map(u => u.prior))];
  const pick1 = a => a[Math.floor(U() * a.length)];
  function newEpisode() {
    const seed = S.seed ?? pick1(seeds), prior = S.prior ?? pick1(priors), unseen = U() < .6, pair = M.units.find(u => u.seed === seed).pair;
    const room = M.rooms.find(r => r.configuration === 100 + 2 * pair + unseen);
    return { seed, prior, room, unseen, goal: U() < .65 ? "moved" : "familiar", start: Math.floor(U() * D.E.starts.length), rot: Math.floor(U() * 4), u: Math.floor(U() * 1e9) };
  }
  async function reset() {
    const my = ++trial, E = newEpisode(), P = new Prior(await load(`models/${E.prior}_w10_${E.seed}.bin`)), kc = await load(`kc/${E.seed}.bin`);
    const goal = E.goal === "moved" ? E.room.moved_goal : E.room.familiar_goal, start = D.E.starts[E.start];
    const next = await Promise.all(["ours", "cmm"].map(async k => {
      const buf = await load(`learned/mem_${k}_${E.prior}_${E.seed}.bin`);
      const L = k === "ours" ? stage7(P, kc, M.config, D.C.gate_half0, buf) : stageCMM(P, kc, M.config, M.cmm, D.C.gate_half0, buf);
      const env = new Env(D.E, { walkable: E.room.walkable, goal }, 1, () => ({ spawn: start, rotation_index: E.rot })), x = env.reset()[0];
      const lane = { k, L, env, x, u: rng(E.u), done: false, log: [], dips: 0 }; lane.out = forward(lane); return lane;
    }));
    if (my !== trial) return;                                       // a newer reset started while this one loaded: drop this one
    ep = E; lanes = next;
    $("mem-cap").innerHTML = `<b>Live episode ${trial}</b> · ${PRIOR_INFO[ep.prior].short} prior · seed ${ep.seed} · room ${ep.room.pair + 1}${ep.room.stage} ${ep.unseen ? "(never seen in learning)" : "(where both learned)"} · ${ep.goal === "moved" ? "moved goal" : "old goal (3,3)"} · start (${start}) · both lanes draw the same random numbers`;
    build(); draw();
  }
  function forward(l) {                                            // one decision: logits = habit (prior + Kenyon + place synapses) + kappa x memory drive
    const f = l.L.forward(l.x), k = l.L.hippo.k, Dm = Float64Array.from(l.L.hippo.D), habit = f.lg.map((v, a) => v - k * Dm[a]);
    return { ...f, p: f.p, Dm, habit, k };                        // f.p is softmax(lg / tau); probes and this page act at tau = 1
  }
  function act(l) { const e = Math.exp, m = Math.max(...l.out.lg), z = l.out.lg.map(v => e(v - m)), s = z.reduce((a, b) => a + b); return z.map(v => v / s); }
  function tick() {
    if (!lanes) return; let any = false;
    for (const l of lanes) {
      if (l.done) continue; any = true; const p = act(l), a = pick(p, l.u()), hb = l.out.habit.indexOf(Math.max(...l.out.habit)), dm = l.out.Dm.indexOf(Math.max(...l.out.Dm));
      const o = l.env.step([a]); l.log.push({ a, mem: a === dm, habit: a === hb, bump: l.env.w[0]?.contact ?? false });
      if (o.done[0]) { l.done = true; l.result = l.env.completed.at(-1); l.log.at(-1).bump = false; tally[l.k][1]++; tally[l.k][0] += +l.result.success; }
      else { l.log.at(-1).bump = l.env.w[0].contact; l.x = o.obs[0]; l.out = forward(l); }
    }
    draw();
    if (!any && S.auto && !pending) { pending = true; setTimeout(() => { pending = false; if (S.auto) reset(); }, 1600); }
  }
  let cards = [];
  function build() {
    host.innerHTML = "";
    cards = lanes.map(l => {
      const A = ARM[l.k], c = { room: h("canvas", { class: "mroom" }), val: h("canvas", { class: "mroom" }), mem: h("div", { class: "mmem" }), dec: h("div", { class: "mdec" }), log: h("div", { class: "mlog" }), st: h("div", { class: "lstat" }), badge: h("span", { class: "ctxbadge" }) };
      host.append(h("div", { class: "mlane" }, h("h3", { style: `color:${A.col}` }, A.t, c.badge), h("div", { class: "sub" }, A.sub),
        h("figure", {}, c.room, h("figcaption", {}, "path · ◉ place belief · shade: goal field recalled now")), h("figure", {}, c.val, h("figcaption", {}, "wavefront value · red: links a bump depressed")),
        c.mem, c.dec, c.log, c.st));
      return c;
    });
    requestAnimationFrame(() => { for (const c of cards) { fit(c.room, c.room.clientWidth, c.room.clientWidth); fit(c.val, c.val.clientWidth, c.val.clientWidth); } draw(); });
  }
  const norm = a => { const m = Math.max(...a); return m > 0 ? Array.from(a, v => v / m) : null; };
  function links(cv, hp) {                                          // depressed lattice links, drawn on the edge between the two cells
    const g = cv.getContext("2d"), c = cv.width / (g.getTransform().a || 1) / 10; g.strokeStyle = "#e74c3c"; g.lineWidth = Math.max(2, c * .16); g.lineCap = "round";
    for (let s = 0; s < 100; s++) for (let a = 0; a < 4; a++) { const n = NXT[s * 4 + a]; if (n === s || hp.open[s * 4 + a]) continue;
      const r = Math.floor(s / 10), q = s % 10, x = (q + .5 + (n % 10 - q) * .5) * c, y = (r + .5 + (Math.floor(n / 10) - r) * .5) * c, vx = (Math.floor(n / 10) - r) * c * .4, vy = (n % 10 - q) * c * .4;
      g.beginPath(); g.moveTo(x - vy, y - vx); g.lineTo(x + vy, y + vx); g.stroke(); }
  }
  function memPanel(l) {
    const hp = l.L.hippo, b = l.x.subarray(150, 250);
    if (l.k === "ours") {
      const peaks = []; for (let s = 0; s < 100; s++) if (hp.G[s] >= .2499) peaks.push(cellName(s));
      const sum = v => v.reduce((x, y) => x + y, 0), gone = 100 * (1 - sum(hp.Ge) / Math.max(sum(hp.G), 1e-12));
      return `<b>Long-term:</b> one goal map, fields at ${peaks.join(" ") || "none"} (written once at reward, frozen here).<br><b>This episode:</b> dopamine dips at visited places have removed ${gone.toFixed(0)}% of the map's expected reward; nothing else is kept and there is no clock, every step reads the whole map.`;
    }
    const a = hp.attn(), mx = Math.max(...hp.s, 1e-9), rows = [];
    for (let i = 0; i < hp.L; i++) { if (!(hp.s[i] > 0)) continue; let pk = 0; for (let x = 1; x < 100; x++) if (hp.C[i * 100 + x] > hp.C[i * 100 + pk]) pk = x;
      rows.push(`<div class="slot${a[i] > .5 ? " on" : ""}" title="slot ${i + 1}: strength ${hp.s[i].toFixed(2)}, this episode ${hp.e[i].toFixed(2)}, attention ${(100 * a[i]).toFixed(0)}%"><span>slot ${i + 1} ${cellName(pk)}</span><i style="--s:${(100 * hp.s[i] / mx).toFixed(0)}%;--e:${(100 * hp.e[i] / mx).toFixed(0)}%"></i><em>${(100 * a[i]).toFixed(0)}%</em></div>`); }
    const st = hp.stm.slice().reverse().map((c, lag) => `<span class="stm" style="opacity:${(.25 + .75 * hp.mc.rho ** lag).toFixed(2)}">${cellName(c)}</span>`).join("");
    return `<b>Long-term slots</b> (outline: learned strength; fill: left this episode after dips; %: attention now)${rows.join("") || " none"}<b>Short-term delay line</b>, newest first, last ${hp.mc.M} places (inhibits recall there): ${st}`;
  }
  function draw() {
    if (!lanes || !cards.length) return;
    lanes.forEach((l, j) => {
      const c = cards[j], hp = l.L.hippo, w = l.done ? l.result : l.env.w[0], col = ARM[l.k].col;
      if (c.room.width) drawRoom(c.room, ep.room.walkable, { goal: l.env.goal, alt: ep.goal === "moved" ? ep.room.familiar_goal : null, start: w.spawn, path: w.path, pos: w.pos, heading: w.heading, col,
        occ: norm(hp.Ge), occCol: col, belief: l.done ? null : l.x.subarray(150, 250) });
      if (c.val.width) { drawRoom(c.val, ep.room.walkable, { goal: l.env.goal, pos: w.pos, col, occ: norm(hp.v), occCol: "#2980b9" }); links(c.val, hp); }
      c.mem.innerHTML = memPanel(l);
      const o = l.out, row = (name, v, f) => `<div class="drow"><span>${name}</span>${MOVE_NAMES.map((n, a) => `<b class="${a === v.indexOf(Math.max(...v)) ? "top" : ""}">${n[0].toUpperCase()} ${f(v[a])}</b>`).join("")}</div>`;
      const p = act(l);
      c.dec.innerHTML = l.done ? "" : row("memory drive (−extra steps)", Array.from(o.Dm), v => v.toFixed(1)) + row("habit logits", o.habit, v => v.toFixed(1)) + row(`decision (habit + ${o.k}×drive)`, p, v => `${(100 * v).toFixed(0)}%`);
      c.log.innerHTML = `<span class="mini">each move:</span>` + l.log.map(s => `<i class="${s.mem ? "m" : s.habit ? "h" : "x"}${s.bump ? " b" : ""}" title="${MOVE_NAMES[s.a]}${s.mem ? ", what the memory preferred" : s.habit ? ", what the habit preferred" : ""}${s.bump ? ", bumped" : ""}"></i>`).join("");
      c.st.innerHTML = (l.done ? (l.result.success ? `<span class="ok">reached the goal in ${l.result.decisions} moves</span>` : `<span class="bad">time out (45 moves)</span>`) : `move ${w.decisions}`) + ` · ${bumps(w.path)} bumps`;
      c.badge.textContent = `live: ${tally[l.k][0]}/${tally[l.k][1]} reached`;
    });
  }
  // controls
  const c = $("mem-controls"), speed = h("input", { type: "range", min: 1, max: 20, value: S.speed, oninput: () => S.speed = +speed.value });
  c.append(sel("Prior", [["", "random"], ...priors.map(p => [p, PRIOR_INFO[p].label])], "", v => { S.prior = v || undefined; reset(); }),
    sel("Seed", [["", "random"], ...seeds.map(s => [s, s])], "", v => { S.seed = v ? +v : undefined; reset(); }),
    h("label", {}, "Speed", speed), h("button", { class: "btn", onclick: () => S.playing = !S.playing }, "▶ / ❚❚"),
    h("button", { class: "btn ghost", onclick: () => { S.playing = false; tick(); } }, "step"), h("button", { class: "btn ghost", onclick: () => reset() }, "🎲 new episode"),
    h("label", {}, h("input", { type: "checkbox", checked: "", onchange: e => S.auto = e.target.checked }), "loop"));
  let acc = 0, last = performance.now(), visible = false; new IntersectionObserver(es => visible = es.some(e => e.isIntersecting)).observe(host);
  const f = t => { acc += (t - last) / 1000 * S.speed; last = t; if (S.playing && visible && !document.hidden) while (acc >= 1) { acc -= 1; tick(); } else acc = Math.min(acc, 1); requestAnimationFrame(f); };
  requestAnimationFrame(f);
  addEventListener("resize", () => lanes && build());
  // the measured comparison, 30 runs per memory
  const R = { base: "none", probe: PROBES[0][0] };
  const chart = () => { const T = M.table, o = T[`${R.base}/ours`][R.probe][0];
    bars($("mem-chart"), Object.keys(LBL).map(a => { const [m, d, ci] = T[`${R.base}/${a}`][R.probe]; return { label: LBL[a], col: a === "ours" ? ARM.ours.col : a.startsWith("add") ? "#5fa894" : a === "stm" ? "#8c8c8c" : ARM.cmm.col, m, h: a === "ours" ? 0 : ci }; }),
      { ylabel: "goal reached (%)", ymin: 0, ymax: 100, ref: o, refLabel: "ours", w: 620, h: 260, mb: 40, mr: 40 }); };
  segment($("mem-base"), [["none", "ungated"], ["inferred", "latent-cause gate"]], R.base, v => { R.base = v; chart(); });
  segment($("mem-probe"), PROBES, R.probe, v => { R.probe = v; chart(); });
  return { reset, tick, get lanes() { return lanes; }, tally };
}
