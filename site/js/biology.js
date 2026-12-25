// Biology section: what each brain part adds, and one life with eight goals; plus the picture on each medicine card.
// Data: data/bio.json (tools/build_site_bio.py, registered records only); checked by site/test/bio.mjs.
import { fit, drawRoom, COL } from "./viz.js";
import { $, h, segment } from "./dom.js";
const MAP = "#a25ddc", PPO = "#00938a", LOST = "#8c9098", mean = v => v.reduce((a, b) => a + b, 0) / v.length, PROBE = ["new goal, trained room", "old goal, trained room", "new goal, unseen room", "old goal, unseen room"];
const svg = (w, hh, s, label) => `<svg viewBox="0 0 ${w} ${hh}" role="img" aria-label="${label}">${s}</svg>`;

export function kcGrid(B, cols = 64, r = 2.1, gap = 6) {                 // 2,048 cells, the ones that fire on this decision lit
  const on = new Set(B.kc.cells), rows = Math.ceil(B.kc.K / cols); let s = "";
  for (let i = 0; i < B.kc.K; i++) s += `<circle cx="${(i % cols) * gap + 3}" cy="${Math.floor(i / cols) * gap + 3}" r="${on.has(i) ? r * 1.35 : r * .62}" fill="${on.has(i) ? "#7d3c98" : "var(--line)"}"/>`;
  return svg(cols * gap, rows * gap, s, `${on.size} of ${B.kc.K} Kenyon cells fire`);
}
const heat = (a, walk, col) => { const m = Math.max(...a); let s = ""; for (let i = 0; i < 100; i++) { const x = (i % 10) * 20, y = Math.floor(i / 10) * 20; s += walk[y / 20][x / 20] ? `<rect x="${x}" y="${y}" width="18.6" height="18.6" rx="2" fill="${col}" fill-opacity="${(.06 + .94 * a[i] / m).toFixed(3)}"/>` : `<rect x="${x}" y="${y}" width="18.6" height="18.6" rx="2" fill="#39424e"/>`; } return s; };
function part(B, k) {                                                  // one picture per part, drawn from a real decision of the shipped circuit
  const W = B.kc.walk;
  if (k === 0) { let s = ""; const L = [5, 8, 8, 4]; const X = i => 22 + i * 52, Y = (i, j) => 100 + (j - (L[i] - 1) / 2) * 22; for (let i = 0; i < 3; i++) for (let a = 0; a < L[i]; a++) for (let b = 0; b < L[i + 1]; b++) s += `<line x1="${X(i)}" y1="${Y(i, a)}" x2="${X(i + 1)}" y2="${Y(i + 1, b)}" stroke="${PPO}" stroke-opacity=".28"/>`; L.forEach((n, i) => { for (let a = 0; a < n; a++) s += `<circle cx="${X(i)}" cy="${Y(i, a)}" r="6" fill="${PPO}"/>`; }); return svg(200, 200, s, "a dense network: every unit works on every step"); }
  if (k === 1) { let s = `<circle cx="34" cy="100" r="13" fill="#f2b705"/><path d="M47 100H92" stroke="#f2b705" stroke-width="5" stroke-dasharray="3 6"/>`; for (let i = 0; i < 7; i++) s += `<path d="M96 ${28 + i * 24}L166 ${58 + (i % 4) * 28}" stroke="${i % 3 ? "var(--line)" : "#7d3c98"}" stroke-width="${i % 3 ? 2 : 5}"/><circle cx="96" cy="${28 + i * 24}" r="7" fill="${i % 3 ? "var(--muted)" : "#7d3c98"}"/>`; for (let i = 0; i < 4; i++) s += `<circle cx="166" cy="${58 + i * 28}" r="9" fill="var(--fg)"/>`; return svg(200, 200, s, "dopamine strengthens only synapses that were just active"); }
  if (k === 2) return svg(200, 200, heat(B.kc.G, W, MAP), "the learned goal map: two remembered goals");
  if (k === 3) { const G = B.kc.G.map((g, i) => g * (1 - Math.exp(-((Math.floor(i / 10) - 5) ** 2 + (i % 10 - 6) ** 2) / 1.125))); return svg(200, 200, heat(G, W, MAP) + `<circle cx="129" cy="109" r="13" fill="none" stroke="#f2b705" stroke-width="4" stroke-dasharray="4 4"/>`, "a visited place without reward is crossed off for the trial"); }
  return kcGrid(B, 46, 2.6, 6.2);
}
const WHAT = ["every weight learns by backpropagation", "a synapse learns only if it was just active and dopamine arrives", "places that paid off are stored on a map, as in the rat hippocampus", "no reward here: cross this place off and go to the next", "each active cell sends a single spike"];

function ladder(B) {
  $("bio-ladder").replaceChildren(...B.ladder.map(([name, v], k) => { const m = mean(v), col = k ? MAP : PPO, e = h("figure", { class: "bl" });
    e.innerHTML = `<div class="blp">${part(B, k)}</div><b>${name}</b><span>${WHAT[k]}</span><strong style="color:${col}">${m.toFixed(0)}%</strong><div class="blb">${v.map((x, i) => `<i title="${PROBE[i]}: ${x}%"><u style="height:${x}%;background:${col}"></u></i>`).join("")}</div>`; return e; }));
}

// ---- pictures for the medicine cards
export function cardPictures(B) {
  const X = (v, a, b, max) => a + (b - a) * v / max, put = (id, s) => { const e = $(id); if (e) e.innerHTML = s; };
  { let s = `<line x1="14" x2="306" y1="82" y2="82" class="mg"/>`; for (const v of [0, 15, 30, 45]) s += `<text x="${X(v, 14, 306, 55)}" y="97" class="ma" text-anchor="middle">${v}%</text>`;
    for (const [sp, y, col] of [["human", 12, COL.human], ["rat", 33, COL.rat]]) { for (const v of B.back[sp]) s += `<circle cx="${X(v, 14, 306, 55)}" cy="${y}" r="4.4" fill="${col}" fill-opacity=".8"/>`; s += `<text x="${X(Math.max(...B.back[sp]), 14, 306, 55) + 9}" y="${y + 4}" class="ml">${sp === "human" ? "18 people" : "9 rats"}</text>`; }
    const at = [0, 3, 4, 5], d = at.map(i => X(B.damage_back[i], 14, 306, 55)); s += `<path d="M${d[0]} 68H${d.at(-1) - 6}" stroke="${MAP}" stroke-width="3"/>` + at.map((i, j) => `<circle cx="${d[j]}" cy="68" r="4.4" fill="${MAP}"/>`).join("") + `<text x="${d.at(-1) + 8}" y="60" text-anchor="end" class="ml">model, losing 0 to 40% of its map</text>`;
    put("mdp-0", svg(320, 100, s, "Moves that step back: people, rats and the model as its map is damaged")); }
  { let s = ""; [["human", 8, COL.human], ["rat", 170, COL.rat]].forEach(([sp, x0, col]) => { const d = [...B.rooms[sp]].sort((a, b) => b - a); s += `<line x1="${x0}" x2="${x0 + 142}" y1="66" y2="66" class="mg"/>`; d.forEach((v, i) => s += `<rect x="${x0 + i * 8.9}" y="${v > 0 ? 66 - v * 2.6 : 66}" width="7" height="${Math.max(1, Math.abs(v) * 2.6)}" rx="1.5" fill="${col}" fill-opacity="${v > 0 ? 1 : .45}"/>`); s += `<text x="${x0 + 142}" y="14" text-anchor="end" class="ml">${sp === "human" ? "copy people" : "copy rats"}: +${B.gain[sp][0]}</text>`; }); put("mdp-1", svg(320, 100, s + `<text x="8" y="97" class="ma">gain over random moves, per unseen room</text>`, "Gain from copying people and rats in 16 rooms")); }
  { const arrow = (d, x, col) => { const [dx, dy] = { right: [1, 0], left: [-1, 0], ahead: [0, -1], back: [0, 1] }[d], cx = x + 72, cy = 48, L = dy ? 24 : 34; return `<path d="M${cx + dx * 8} ${cy + dy * 8}L${cx + dx * L} ${cy + dy * L}" stroke="#fff" stroke-width="11" stroke-linecap="round"/><path d="M${cx + dx * 8} ${cy + dy * 8}L${cx + dx * L} ${cy + dy * L}" stroke="${col}" stroke-width="6" stroke-linecap="round"/><circle cx="${cx + dx * L}" cy="${cy + dy * L}" r="6" fill="${col}" stroke="#fff" stroke-width="2"/>`; }; let s = "";
    [[4, [B.choice.human.move], COL.human, "the expert's move"], [172, B.choice.human.legal, "#5b5f66", "any legal move"]].forEach(([x, m, col, t]) => { s += `<image href="${B.view}" x="${x}" y="2" width="144" height="81" preserveAspectRatio="none" style="image-rendering:pixelated"/>` + m.map(d => arrow(d, x, col)).join("") + `<text x="${x}" y="97" class="ml">${t}</text>`; }); put("mdp-2", svg(320, 100, s, "The same view with the person's move, or any legal move")); }
  put("mdp-3", `<svg viewBox="0 0 320 100" role="img" aria-label="71 of 2,048 Kenyon cells fire">${kcGrid(B, 64, 1.7, 5).replace("<svg ", `<svg width="196" height="98" x="0" y="0" `)}<text x="212" y="34" style="font-size:30px;font-weight:800;fill:#7d3c98">${B.kc.cells.length}</text><text x="212" y="52" class="ml">of 2,048 cells</text><text x="212" y="68" class="ml">fire for one choice</text></svg>`);
  { let s = ""; const W = B.flywall, top = Math.max(W.vision, W.map, W.blind, .1), all = ["vision", "map", "blind"].every(k => B.fly[k] === B.flyruns);      // every fly arrives, so the card shows what the eyes change: headings into a wall
    [["no wall sense", W.blind, "#8c9098"], ["its own eyes", W.vision, "#f08a12"], ["given the wall map", W.map, "#8c9098"]].forEach(([t, v, col], i) => { const y = 8 + i * 30, w = Math.max(2, v / top * 150); s += `<rect x="120" y="${y}" width="${w}" height="18" rx="4" fill="${col}"/><text x="112" y="${y + 14}" text-anchor="end" class="ml">${t}</text><text x="${126 + w}" y="${y + 14}" class="ml">${v.toFixed(1)}</text>`; });
    put("mdp-4", svg(320, 100, s + `<text x="8" y="98" class="ma">wall headings per 100 decisions${all ? `; all ${B.flyruns} goals reached` : ""}</text>`, "How often the fly heads into a wall: with its own eyes, given the wall map, and with no wall sense")); }
}

// ---- one life, eight goals
const ARMS = { curious: ["Brain-like circuit", MAP], ppo_replay: ["PPO with replay", PPO] };
function life(B) {
  const L = B.life, X = L.example, S = { arm: "curious", k: 7 }, cv = {}, host = $("life-rooms");
  const draw = () => { for (const a of Object.keys(ARMS)) cv[a].forEach((c, g) => { const w = c.clientWidth; if (!w) return; const q = fit(c, w, w), u = w / 10; drawRoom(c, X.walk, {}); const P = X.paths[a][g], E = X.goals[g], n = P.length; q.lineWidth = Math.max(.8, u * .07); q.lineJoin = "round"; q.globalAlpha = .8;
    P.map((p, i) => [p, i, p.at(-1)[0] === E[0] && p.at(-1)[1] === E[1]]).sort((x, y) => x[2] - y[2]).forEach(([p, i, ok]) => { const dx = ((i * 37 % n) / n - .5) * u * .6, dy = ((i * 61 % n) / n - .5) * u * .6; q.strokeStyle = ok ? ARMS[a][1] : LOST; q.beginPath(); p.forEach(([r, s], j) => q[j ? "lineTo" : "moveTo"]((s + .5) * u + dx, (r + .5) * u + dy)); q.stroke(); });
    q.globalAlpha = 1; q.beginPath(); for (let i = 0; i < 10; i++) { const t = i * Math.PI / 5 - Math.PI / 2, r = i % 2 ? u * .28 : u * .66; q.lineTo((E[1] + .5) * u + Math.cos(t) * r, (E[0] + .5) * u + Math.sin(t) * r); } q.closePath(); q.fillStyle = "#f2b705"; q.strokeStyle = "#222"; q.fill(); q.stroke(); }); };
  for (const a of Object.keys(ARMS)) { const r = h("div", { class: "lfrow" }); cv[a] = X.goals.map((_, g) => h("canvas", {})); r.append(h("b", { style: `color:${ARMS[a][1]}` }, ARMS[a][0]), ...cv[a].map((c, g) => h("div", {}, c, h("span", {}, `${X.success[a][7][g]}/30`)))); host.append(r); }
  requestAnimationFrame(draw); new ResizeObserver(draw).observe(host);
  const Y = v => 190 - 1.6 * v, XX = k => 40 + k * 52, cols = { curious: MAP, map: "#cda6ee", ppo_replay: PPO, ppo: "#8cc9c4" }, names = { curious: "with curiosity", map: "map only", ppo_replay: "PPO + replay", ppo: "PPO" }; let s = "";
  for (const v of [0, 50, 100]) s += `<line x1="40" x2="404" y1="${Y(v)}" y2="${Y(v)}" class="mg"/><text x="34" y="${Y(v) + 4}" text-anchor="end" class="ma">${v}%</text>`; for (let k = 0; k < 8; k++) s += `<text x="${XX(k)}" y="208" text-anchor="middle" class="ma">${k + 1}</text>`;
  const ends = Object.keys(cols).map(a => [a, Y(L.all[a][7][0])]).sort((p, q) => p[1] - q[1]); for (let i = 1; i < ends.length; i++) ends[i][1] = Math.max(ends[i][1], ends[i - 1][1] + 15);
  for (const a of ["ppo", "map", "ppo_replay", "curious"]) { const c = L.all[a]; s += `<path d="M${c.map((q, k) => `${XX(k)} ${Y(q[2])}`).join("L")}L${c.map((q, k) => `${XX(k)} ${Y(q[1])}`).reverse().join("L")}Z" fill="${cols[a]}" fill-opacity=".15"/><path d="M${c.map((q, k) => `${XX(k)} ${Y(q[0])}`).join("L")}" fill="none" stroke="${cols[a]}" stroke-width="${a === "curious" ? 3.5 : 2.2}"/>` + c.map((q, k) => `<circle cx="${XX(k)}" cy="${Y(q[0])}" r="4" fill="${cols[a]}" class="mp"><title>${names[a]}, after goal ${k + 1}: ${q[0]}% [${q[1]}, ${q[2]}]</title></circle>`).join(""); }
  for (const [a, y] of ends) s += `<text x="${XX(7) + 10}" y="${y + 4}" class="ml" style="fill:${cols[a]};font-weight:700">${names[a]} ${L.all[a][7][0].toFixed(0)}%</text>`;
  $("life-chart").innerHTML = svg(530, 230, s + `<text x="222" y="226" text-anchor="middle" class="ma">goals learned in one life</text>`, "Share of all goals so far still reached, after each new goal");
}
export function biologySection(B) { ladder(B); cardPictures(B); if (B.life) life(B); else $("life")?.remove(); return B; }
