// "What each layer knows" and "One missing wire": a linear reader per layer (descriptive), then the registered test of the wire it pointed to.
// Data: data/layers.json (tools/build_site_layers.py); checked by site/test/layers.mjs.
import { $ } from "./dom.js";
const NAME = { eye: "eye", place: "place filter", mlp1: "MLP 1", mlp2: "MLP 2", kenyon: "Kenyon cells", map: "goal map" }, ASK = { where: "Where am I?", wall: "Is the way blocked?", new: "The goal moved. Which way now?" };
const MAP = "#a25ddc", svg = (w, hh, s, label) => `<svg viewBox="0 0 ${w} ${hh}" role="img" aria-label="${label}">${s}</svg>`;

// one row per question, one cell per layer; shade runs from chance (white) to 100% (full)
export function heat(D, w = 760) {
  const x0 = 262, cw = (w - x0 - 70) / D.layers.length, rh = 46; let s = D.layers.map((l, i) => `<text x="${x0 + (i + .5) * cw}" y="16" text-anchor="middle" class="ml"${l === "map" ? ` style="fill:${MAP};font-weight:700"` : ""}>${NAME[l]}</text>`).join("") + `<text x="${w - 30}" y="16" text-anchor="middle" class="ma">chance</text>`;
  D.ask.forEach((q, r) => { const y = 26 + r * rh, ch = D.chance[q], best = Math.max(...D.read[q].map(v => v[0])); s += `<text x="${x0 - 12}" y="${y + rh / 2 + 3}" text-anchor="end" class="ml" style="font-weight:700">${ASK[q]}</text><text x="${w - 30}" y="${y + rh / 2 + 3}" text-anchor="middle" class="ma">${ch.toFixed(0)}%</text>`;
    D.read[q].forEach(([v], i) => { const t = Math.max(0, (v - ch) / (100 - ch)); s += `<rect x="${x0 + i * cw + 2}" y="${y + 2}" width="${cw - 4}" height="${rh - 4}" rx="6" fill="${MAP}" fill-opacity="${(.06 + t * .84).toFixed(2)}"${v === best ? ` stroke="var(--fg)" stroke-width="2"` : ""}/><text x="${x0 + (i + .5) * cw}" y="${y + rh / 2 + 5}" text-anchor="middle" class="mv" style="fill:${t > .55 ? "#fff" : "var(--fg)"}">${v.toFixed(0)}%</text>`; }); });
  return svg(w, 30 + D.ask.length * rh, s, "Share each layer's reader gets right, by question");
}

// wall bumps per trial: one dot per agent, bar = mean, line = 95% interval
export function wire(W, w = 760) {
  const R = [["none", "as shipped", "#8c9098"], ["wire", "eye wired to the map", MAP], ["truth", "told where the walls are", "#8c9098"], ["sham", "wired to the wrong views", "#8c9098"]], x0 = 215, X = v => x0 + v * (w - x0 - 60) / 7.5, rh = 34; let s = "";
  for (const v of [0, 2, 4, 6]) s += `<line x1="${X(v)}" x2="${X(v)}" y1="6" y2="${10 + R.length * rh}" class="mg"/><text x="${X(v)}" y="${26 + R.length * rh}" text-anchor="middle" class="ma">${v}</text>`;
  R.forEach(([k, t, c], i) => { const y = 12 + i * rh, [m, lo, hi] = W.bumps[k]; s += `<text x="${x0 - 12}" y="${y + 16}" text-anchor="end" class="ml"${k === "wire" ? ` style="fill:${MAP};font-weight:700"` : ""}>${t}</text><rect x="${x0}" y="${y}" width="${X(m) - x0}" height="24" rx="4" fill="${c}" fill-opacity="${k === "wire" ? .9 : .45}"/>`
    + W.each[k].map(v => `<circle cx="${X(v).toFixed(1)}" cy="${y + 12}" r="3" fill="var(--fg)" fill-opacity=".35"/>`).join("") + `<line x1="${X(lo)}" x2="${X(hi)}" y1="${y + 12}" y2="${y + 12}" stroke="var(--fg)" stroke-width="2"/><text x="${X(Math.max(hi, ...W.each[k])) + 8}" y="${y + 17}" class="ml" style="font-weight:700">${m.toFixed(2)}</text>`; });
  return svg(w, 34 + R.length * rh, s + `<text x="${x0 - 12}" y="${26 + R.length * rh}" text-anchor="end" class="ma">wall bumps per trial</text>`, "Wall bumps per trial with and without the wire");
}
export function layersSection(D) { $("lyr-heat").innerHTML = heat(D); $("lyr-wire").innerHTML = wire(D.wire); }
