// The level wall: sixteen real ARC-AGI-3 levels, one fly. A tile shows how often it solved the level; a click plays its walk in 3-D beside the official game, move by move.
// Recorded, nothing is simulated here. Data and films: tools/build_arc_wall.py, from the registered study in the embodiome repository.
import { $, h } from "./dom.js";

export function levelWall(D, base = "data/levels/") {
  const wall = $("lv-wall"), video = $("lv-video"), game = $("lv-game"), g = game.getContext("2d"), info = $("lv-info"); let now = null, shown = -1; const strips = {};
  const strip = id => strips[id] ??= new Promise((ok, no) => { const i = new Image(); i.onload = () => ok(i); i.onerror = no; i.src = `${base}${id}_game.png`; });
  const dots = v => h("span", { class: "lvdots", "aria-hidden": "true" }, ...v.moves.map(m => h("i", { class: m == null ? "" : "on" })));
  const tiles = D.levels.map(v => {
    const b = h("button", { type: "button", class: `lvtile${v.solved ? " ok" : ""}`, "aria-label": `${v.name}: solved ${v.solved} of ${v.runs} runs. ${v.what}` },
      h("img", { loading: "lazy", src: `${base}${v.id}.webp`, alt: "" }), h("span", { class: "lvname" }, v.name), h("span", { class: "lvcount" }, `${v.solved} of ${v.runs}`), dots(v));
    b.addEventListener("click", () => pick(v.id, true)); wall.append(b); return b;
  });
  async function pick(id, play) {
    const v = D.levels.find(q => q.id === id); now = v; shown = -1; tiles.forEach((b, i) => { const on = D.levels[i] === v; b.classList.toggle("sel", on); b.setAttribute("aria-pressed", on); });
    video.poster = `${base}${id}.jpg`; video.src = `${base}${id}.mp4`; if (play) video.play().catch(() => {});
    const best = v.fewest == null ? "" : v.fewest === v.best ? `best run ${v.fewest} moves, the fewest possible` : `best run ${v.fewest} moves, fewest possible ${v.best}`;
    info.replaceChildren(h("b", {}, v.name), h("span", {}, v.what), h("span", { class: v.solved ? "good" : "" }, `solved ${v.solved} of ${v.runs} runs${best ? `, ${best}` : `; fewest possible ${v.best} moves`}`), h("span", { id: "lv-move" }, ""));
    const s = await strip(id); if (now === v) frame(s, 0);
  }
  function frame(s, k) { if (k === shown) return; shown = k; g.imageSmoothingEnabled = false; g.clearRect(0, 0, 64, 64); g.drawImage(s, 0, 64 * k, 64, 64, 0, 0, 64, 64); const c = now.clip, m = $("lv-move"); if (m) m.textContent = `move ${k}`; }
  async function tick() {
    requestAnimationFrame(tick); if (!now || video.readyState < 2) return; const v = now, s = await strip(v.id); if (now !== v) return;
    const c = v.clip, i = Math.min(c.move.length - 1, Math.floor(video.currentTime * D.fps)); frame(s, Math.min(s.height / 64 - 1, c.move[i]));
  }
  $("lv-note").textContent = `Pre-registered: one set of settings chosen on made-up boards, ${D.levels[0].runs} runs a level, each judged live by the official engine; solved means that it goes on to the next level. The fly walks to the nearest smell and does not plan, which is where it fails. On levels with guards it pays them no attention: a version that kept away from them solved none of ${D.guards.runs} runs, against ${D.guards.ignoring}; we had expected the opposite, and at least six levels solved. Ours: the sugar and its smell on the tiles that still have to change the key, on food and in the goal.`;
  $("lv-sum").textContent = `${D.levels.filter(v => v.solved).length} of ${D.levels.length}`; pick(D.first, false); requestAnimationFrame(tick);
  if ("IntersectionObserver" in window) new IntersectionObserver(e => { if (e[0].isIntersecting) { if (!matchMedia("(prefers-reduced-motion: reduce)").matches) video.play().catch(() => {}); } else video.pause(); }, { threshold: .4 }).observe(video);
  return { pick, get level() { return now?.id; }, get move() { return shown; }, video };
}
