// "Checked against real brains": one reader for a rat's CA1 cells and for our circuit, what each system draws when only its geometry is kept,
// and how alike each one is to recorded hippocampus in rats and people. Data: data/brain.json (tools/build_site_brain.py); checked by site/test/brain.mjs.
import { $, h, segment } from "./dom.js";
const ARM = ["#d9a514", "#d77aa0", "#6aa84f", "#5b5f66"], MAP = "#a25ddc", RATS = "#c0392b", NAME = { CA1: "a rat's CA1 cells", "place map": "our place map", "Kenyon cells": "our habit cells", "human-trained": "human-choice network", PPO: "PPO", untrained: "untrained network", "rat-trained": "rat-choice network", camera: "camera pixels" };
export const armOf = k => Math.floor(k / 10) === 6 ? 3 : k % 10 === 2 ? 0 : k % 10 === 4 ? 1 : 2;
const svg = (w, hh, s, label) => `<svg viewBox="0 0 ${w} ${hh}" role="img" aria-label="${label}">${s}</svg>`;

// the 17 places as a system's geometry puts them: position predicted for each place from its similarity to all the others
export function drawing(keys, xy, label, w = 150) {
  const mx = Math.max(2.3, ...xy.map(p => Math.max(Math.abs(p[0] - 4), Math.abs(p[1] + 4)))), k0 = w * .45 / mx, X = p => w * .5 + (p[0] - 4) * k0, Y = p => w * .5 - (p[1] + 4) * k0, at = Object.fromEntries(keys.map((k, i) => [k, xy[i]])); let s = "";
  for (const k of keys) for (const d of [1, 10]) if (at[k + d] && (d === 10 || Math.floor(k / 10) === 6)) s += `<line x1="${X(at[k]).toFixed(1)}" y1="${Y(at[k]).toFixed(1)}" x2="${X(at[k + d]).toFixed(1)}" y2="${Y(at[k + d]).toFixed(1)}" stroke="#9aa0a8" stroke-width="${w * .016}"/>`;
  for (const k of keys) s += `<circle cx="${X(at[k]).toFixed(1)}" cy="${Y(at[k]).toFixed(1)}" r="${w * .042}" fill="${ARM[armOf(k)]}" stroke="#fff" stroke-width="${w * .01}"/>`;
  return svg(w, w, s, label);
}
export const truth = keys => keys.map(k => [k % 10, -Math.floor(k / 10)]);

function drawings(B) {
  const keys = B.example.keys, cell = (t, xy, r2) => { const f = h("figure", {}); f.innerHTML = `${drawing(keys, xy, t)}<b>${t}</b><span>${r2 == null ? "what the rats walked" : r2 < 0 ? "score below 0" : `score ${r2.toFixed(2)}`}</span>`; return f; };
  $("br-draw").replaceChildren(cell("the real track", truth(keys)), ...[["CA1", "seven rats' CA1 cells"], ["place map"], ["PPO"], ["Kenyon cells"], ["human-trained"]].map(([s, t]) => cell(t ?? NAME[s], B.group[s].xy, B.group[s].r2)));
}

// similarity to the recorded cells, one dot per animal or patient
export function simChart(S, title, sub, w = 470) {
  const rows = Object.entries(S.systems), X = v => 150 + Math.max(0, v + .2) * (w - 175) / 1.2, H = 46 + rows.length * 27; let s = `<text x="0" y="14" class="ml" style="font-weight:700">${title}</text><text x="0" y="30" class="ma">${sub}</text>`;
  for (const v of [0, .5, 1]) s += `<line x1="${X(v)}" x2="${X(v)}" y1="38" y2="${H}" class="mg"/><text x="${X(v)}" y="${H + 14}" text-anchor="middle" class="ma">${v}</text>`;
  s += `<line x1="${X(S.ceiling)}" x2="${X(S.ceiling)}" y1="38" y2="${H}" stroke="#222" stroke-width="1.5" stroke-dasharray="4 3"/><text x="${X(S.ceiling)}" y="30" text-anchor="middle" class="ma">the brain with itself</text>`;
  rows.forEach(([n, d], i) => { const y = 54 + i * 27, c = n === "place map" ? MAP : "#8c9098"; s += `<text x="140" y="${y + 4}" text-anchor="end" class="ml"${n === "place map" ? ` style="fill:${MAP};font-weight:700"` : ""}>${NAME[n]}</text>`
    + d.each.map(v => `<circle cx="${X(v).toFixed(1)}" cy="${y}" r="3.4" fill="${c}" fill-opacity=".35"/>`).join("") + `<line x1="${X(d.ci[1]).toFixed(1)}" x2="${X(d.ci[2]).toFixed(1)}" y1="${y}" y2="${y}" stroke="${c}" stroke-width="2.5"/><circle cx="${X(d.ci[0]).toFixed(1)}" cy="${y}" r="6" fill="${c}"/>`; });
  return svg(w, H + 20, s, title);
}

function readTable(B) {
  const A = [["arm", "which arm", 25], ["heading", "which way", 25], ["well", "reward near or far", 50]]; let s = "";
  A.forEach(([a, t, ch], i) => { const y = 24 + i * 58; s += `<text x="0" y="${y - 6}" class="ml" style="font-weight:700">${t}</text>`;
    [["CA1", "rat", RATS], ["circuit", "circuit", MAP]].forEach(([k, n, c], j) => { const v = B.read.rat[k][a][0]; s += `<rect x="62" y="${y + j * 18}" width="${v * 2.9}" height="14" rx="3" fill="${c}"/><text x="56" y="${y + 11 + j * 18}" text-anchor="end" class="ma">${n}</text><text x="${68 + v * 2.9}" y="${y + 12 + j * 18}" class="ml">${v.toFixed(0)}%</text>`; });
    s += `<line x1="${62 + ch * 2.9}" x2="${62 + ch * 2.9}" y1="${y - 3}" y2="${y + 35}" stroke="#222" stroke-width="1.5" stroke-dasharray="3 3"/>`; });
  $("br-read").innerHTML = svg(400, 200, s + `<text x="62" y="194" class="ma">dashed: chance</text>`, "Share read right, rat cells and circuit");
}

function replay(B) {
  const st = { trip: 0, k: 0, play: !matchMedia("(prefers-reduced-motion: reduce)").matches }, P = k => [30 + (k % 10 - 2) * 45, 30 + (Math.floor(k / 10) - 2) * 45], keys = B.example.keys, AT = Object.keys(B.sentences);
  const draw = () => { const T = B.trips[st.trip], k = st.k, [x, y] = P(T.cell[k]); let s = "";
    for (const q of keys) for (const d of [1, 10]) if (keys.includes(q + d) && (d === 10 || Math.floor(q / 10) === 6)) { const a = P(q), b = P(q + d); s += `<line x1="${a[0]}" y1="${a[1]}" x2="${b[0]}" y2="${b[1]}" stroke="${ARM[Math.floor(q / 10) === 6 ? 3 : armOf(q)]}" stroke-opacity=".28" stroke-width="22" stroke-linecap="round"/>`; }
    s += `<path d="M${T.cell.slice(0, k + 1).map(c => P(c).join(" ")).join("L")}" fill="none" stroke="${RATS}" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/><circle cx="${x}" cy="${y}" r="10" fill="${MAP}" stroke="#fff" stroke-width="3"/>`; $("br-track").innerHTML = svg(240, 240, s, "The rat on the track");
    const n = T.act[k].length, cols = 7; $("br-cells").innerHTML = svg(cols * 26, Math.ceil(n / cols) * 26, T.act[k].map((v, i) => `<circle cx="${(i % cols) * 26 + 13}" cy="${Math.floor(i / cols) * 26 + 13}" r="${4 + v * .85}" fill="${v ? RATS : "var(--line)"}" fill-opacity="${v ? .25 + v / 12 : 1}"/>`).join(""), `${n} CA1 cells, bigger is more active`);
    for (const [id, w] of [["br-rat", "CA1"], ["br-cir", "circuit"]]) $(id).replaceChildren(...AT.map(a => { const r = T[w][a][k], ok = r === T.truth[a][k]; return h("div", { class: `brs ${ok ? "ok" : "no"}` }, B.sentences[a][r], h("i", {}, ok ? "✓" : "✗")); }));
    $("br-step").textContent = `trip ${T.trip + 1} of the day · step ${k + 1} of ${T.cell.length}`; };
  const tick = () => { if (!st.play || document.hidden) return; st.k++; if (st.k >= B.trips[st.trip].cell.length) { st.k = 0; st.trip = (st.trip + 1) % B.trips.length; } draw(); };
  const btn = () => $("br-play").textContent = st.play ? "pause" : "play";
  $("br-play").onclick = () => { st.play = !st.play; btn(); }; $("br-next").onclick = () => { st.trip = (st.trip + 1) % B.trips.length; st.k = 0; draw(); }; $("br-back").onclick = () => { st.play = false; btn(); st.k = (st.k + 1) % B.trips[st.trip].cell.length; draw(); };
  btn(); draw(); let timer = null; new IntersectionObserver(([e]) => { clearInterval(timer); timer = e.isIntersecting ? setInterval(tick, 900) : null; }).observe($("br-track"));
}
export function brainSection(B) {
  replay(B); drawings(B); readTable(B); $("br-sim").innerHTML = simChart(B.sim.CA1, "Rats", "CA1 cells, 7 rats on a real track") + simChart(B.sim.hippocampus, "People", "hippocampus, 11 patients in virtual towns");
}
