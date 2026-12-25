// Damage the map: silence a share of the circuit's 100 map cells (or of its habit synapses) and run the paper's 90-trial probe live, nothing retrained.
// Curves: data/lesion.json, the registered study (data/audit/v4n_map_damage_20261216, tools/lesion_study.mjs + lesion_analysis.py); checked by site/test/lesion.mjs.
import { Prior, stage7 } from "./sim.js";
import { probe, circuitAgent } from "./protocol.js";
import { damage, lose, stepsBack } from "./lesion.js";
import { fit, drawRoom } from "./viz.js";
import { $, h, segment } from "./dom.js";

const MAP = "#a25ddc", HABIT = "#7a7f87", LOST = "#8c9098", SEEDS = [1003, 1001, 1002, 1004], PLACES = [["unseen", "old"], ["trained", "new"], ["unseen", "new"], ["trained", "old"]];

// one condition: three agents (one per prior) x 30 trials; the same seeds as the registered study, so the page reproduces its records
export async function runDamage(E, C, W, bin, { seed, where, goal, part, share, draw }) {
  const pair = seed - 1000, room = E.rooms.find(r => r.configuration === 100 + 2 * pair + (where === "unseen")), g = goal === "old" ? [3, 3] : room.moved_goal, eps = [];
  for (const L of W.learned.filter(l => l.kind === "bl8s" && l.seed === seed)) {
    const [p, kc, buf] = await Promise.all([bin(`models/${L.prior}_${seed}.bin`), bin(`kc/${seed}.bin`), bin(`learned/bl8s_${L.prior}_${seed}.bin`)]);
    const A = damage(stage7(new Prior(p), kc, W.spiking_config, C.gate_half0, buf), W.spiking_config, new Float32Array(buf).subarray(8592), part, share, 7000 + 100 * draw + seed);
    eps.push(...probe(E, room, g, circuitAgent(A), (goal === "old" ? 7 : where === "trained" ? 5 : 6) + seed));
    await new Promise(r => setTimeout(r));                             // keep the slider responsive between agents
  }
  const sb = eps.reduce((s, e) => { const [b, n] = stepsBack(e.path); return [s[0] + b, s[1] + n]; }, [0, 0]);
  return { room, goal: g, eps, ok: eps.filter(e => e.success).length, back: 100 * sb[0] / Math.max(1, sb[1]), gone: part === "map" ? lose(100, share, 7000 + 100 * draw + seed) : [] };
}

function curve(T, S) {                                               // two panels, one measure each; the marker follows the slider
  const pw = 250, X = (k, v) => 46 + v * pw, P = [["goals", "Goals reached", 100], ["steps_back", "Moves that step back", 70]];
  return P.map(([key, title, max], k) => {
    let s = ""; const Y = v => 206 - 160 * v / max; s += `<text x="${X(k, 0)}" y="20" class="mt">${title}</text>`;
    for (const v of key === "goals" ? [0, 50, 100] : [0, 35, 70]) s += `<line x1="${X(k, 0)}" x2="${X(k, 1)}" y1="${Y(v)}" y2="${Y(v)}" class="mg"/><text x="${X(k, 0) - 7}" y="${Y(v) + 4}" text-anchor="end" class="ma">${v}%</text>`;
    for (const v of [0, .5, 1]) s += `<text x="${X(k, v)}" y="226" text-anchor="middle" class="ma">${100 * v}%</text>`;
    s += `<line x1="${X(k, S.share)}" x2="${X(k, S.share)}" y1="40" y2="206" class="mm"/>`;
    for (const [part, col] of [["habit", HABIT], ["map", MAP]]) { const c = T.curves[part][key], at = T.shares;
      s += `<path d="M${at.map((v, i) => `${X(k, v)} ${Y(Math.min(max, c[i][2]))}`).join("L")}L${at.map((v, i) => `${X(k, v)} ${Y(Math.max(0, c[i][1]))}`).reverse().join("L")}Z" fill="${col}" fill-opacity=".16"/><path d="M${at.map((v, i) => `${X(k, v)} ${Y(c[i][0])}`).join("L")}" fill="none" stroke="${col}" stroke-width="2.5" stroke-linejoin="round"/>`;
      at.forEach((v, i) => s += `<circle cx="${X(k, v)}" cy="${Y(c[i][0])}" r="4.5" fill="${col}" class="mp"><title>${part === "map" ? "map" : "habit"} damage ${100 * v}%: ${c[i][0].toFixed(1)}% [${c[i][1].toFixed(1)}, ${c[i][2].toFixed(1)}]</title></circle>`); }
    return `<svg viewBox="0 0 312 250" role="img" aria-label="${title} against the share of cells silenced">${s}<text x="${X(k, .5)}" y="246" text-anchor="middle" class="ma">share of cells silenced</text></svg>`; }).join("");
}

export function medicineSection(D, T, get) {
  const S = { part: "map", share: .2, draw: 0, k: 0 }, cache = {}, bins = {}, bin = f => bins[f] ??= get(f, "arrayBuffer"), cv = $("md-room"), slider = $("md-share"); let last = null, job = 0;
  const cond = () => ({ seed: SEEDS[S.k % 4], where: PLACES[Math.floor(S.k / 4) % 4][0], goal: PLACES[Math.floor(S.k / 4) % 4][1], part: S.part, share: S.share, draw: S.draw });
  function draw() {
    if (!last) return; const w = cv.clientWidth; if (!w) return; const g = fit(cv, w, w), c = w / 10, R = last, n = R.eps.length;
    drawRoom(cv, R.room.walkable, {});
    g.fillStyle = "rgba(240,170,60,.55)"; for (const s of R.gone) if (R.room.walkable[Math.floor(s / 10)][s % 10]) g.fillRect((s % 10) * c, Math.floor(s / 10) * c, c - 1, c - 1);
    g.lineWidth = Math.max(1, c * .035); g.lineJoin = "round"; g.globalAlpha = .75;
    [...R.eps.keys()].sort((a, b) => R.eps[a].success - R.eps[b].success).forEach(i => { const e = R.eps[i], dx = ((i * 37 % n) / n - .5) * c * .66, dy = ((i * 61 % n) / n - .5) * c * .66; g.strokeStyle = e.success ? MAP : LOST; g.beginPath();
      e.path.forEach(([r, q], j) => g[j ? "lineTo" : "moveTo"](q * c + c / 2 + dx, r * c + c / 2 + dy)); g.stroke(); });
    g.globalAlpha = 1; g.beginPath(); for (let i = 0; i < 10; i++) { const a = i * Math.PI / 5 - Math.PI / 2, r = i % 2 ? c * .2 : c * .46; g.lineTo((R.goal[1] + .5) * c + Math.cos(a) * r, (R.goal[0] + .5) * c + Math.sin(a) * r); } g.closePath(); g.fillStyle = "#f2b705"; g.strokeStyle = "#222"; g.fill(); g.stroke();
    $("md-goals").textContent = `${R.ok} of ${n}`; $("md-back").textContent = `${R.back.toFixed(0)}%`;
  }
  async function run() {
    const my = ++job, c = cond(), key = JSON.stringify(c); $("md-pct").textContent = `${Math.round(100 * S.share)}%`; $("md-curve").innerHTML = curve(T, S);
    const r = cache[key] ??= await runDamage(D.E, D.C, D.W, bin, c); if (my !== job) return last;      // the slider has moved on
    last = r; $("md-cap").textContent = `Room ${c.seed - 999}, ${c.where === "unseen" ? "never seen in learning" : "where they learned"}, ${c.goal} goal. Three agents, 30 trials each, run in your browser now.`; draw(); return r;
  }
  segment($("md-part"), [["map", "the map"], ["habit", "the habit"]], S.part, v => { S.part = v; run(); });
  slider.oninput = () => { S.share = +slider.value / 100; run(); };
  $("md-new").onclick = () => { S.draw = (S.draw + 1) % 5; run(); }; $("md-next").onclick = () => { S.k = (S.k + 1) % 16; run(); };
  addEventListener("resize", draw); new ResizeObserver(draw).observe(cv);
  return { run, S, cond, get last() { return last; } };
}
