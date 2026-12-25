// Four hazy figures, one colour each: people, rats, biologically plausible (the insect brain and the fruit fly), AI. Used by the page and, as stills, by the poster (poster/haze.mjs).
// The brain is one dot for each of its 139,245 neurons (FlyWire v783), the fly is the scanned body (NeuroMechFly): tools/build_haze.py. The person and the rat are drawn here.
export const WHO = [
  { key: "people", label: "people", rgb: [27, 108, 168], lit: [104, 180, 236] },
  { key: "rats", label: "rats", rgb: [200, 64, 47], lit: [255, 124, 108] },
  { key: "bio", label: "biologically plausible", rgb: [125, 60, 152], lit: [198, 150, 242] },
  { key: "ai", label: "AI", rgb: [0, 147, 138], lit: [66, 214, 200] },
];
const TAU = Math.PI * 2, rnd = (i, k = 1) => { const h = Math.sin(i * 127.1 + k * 311.7) * 43758.5453; return h - Math.floor(h); }, fr = v => v - Math.floor(v);
const at = (a, ang, len) => [a[0] + Math.sin(ang) * len, a[1] - Math.cos(ang) * len];
const canvas = (w, h) => typeof OffscreenCanvas === "undefined" ? Object.assign(document.createElement("canvas"), { width: w, height: h }) : new OffscreenCanvas(w, h);

// ---- outlines, in units of the figure's height (y up, feet at 0)
function limb(g, a, b, ra, rb) {                                       // a tapered limb with round ends
  const d = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1e-6, an = Math.atan2(b[1] - a[1], b[0] - a[0]), q = Math.acos(Math.max(-1, Math.min(1, (ra - rb) / d)));
  g.beginPath(); g.arc(a[0], a[1], ra, an + q, an - q + TAU); g.arc(b[0], b[1], rb, an - q, an + q); g.closePath(); g.fill();
}
const hump = (p, c, w) => { const d = p - c - Math.round(p - c); return Math.exp(-d * d / (w * w)); }, OFF = .62, REACH = .172, SPEED = .60;
/** One leg of a walk to the right, hip at x = 0 and height hy. p: 0 heel lands in front, then the foot stays on the ground and passes back under the body, OFF toes leave, knee bends, leg comes forward. */
function step(p, hy) {
  p = fr(p); const q = (p - OFF) / (1 - OFF), back = REACH - SPEED * OFF, m = -SPEED * (1 - OFF), x = q < 0 ? REACH - SPEED * p : (2 * q ** 3 - 3 * q * q + 1) * back + (q ** 3 - 2 * q * q + q) * m + (3 * q * q - 2 * q ** 3) * REACH + (q ** 3 - q * q) * m;
  const pitch = .30 * hump(p, .985, .07) - .80 * hump(p, .645, .105), c = Math.cos(pitch), n = Math.sin(pitch), turn = (u, v) => [u * c - v * n, u * n + v * c], H = [-.014, -.012], T = [.070, -.020], heel = turn(...H), toe = turn(...T), [pin, at0] = pitch > 0 ? [heel, H] : [toe, T];      // it rolls over the heel, then over the toes
  const a = [x + at0[0] - pin[0], Math.max(.024 - heel[1], .014 - toe[1]) + (q > 0 ? .040 * Math.sin(Math.PI * q) ** 2 : 0)], dx = a[0], dy = a[1] - hy, d = Math.min(.4705, Math.hypot(dx, dy)), al = Math.atan2(dx, -dy) + Math.acos((d * d + .243 ** 2 - .228 ** 2) / (2 * d * .243));      // the knee points forward
  return { k: at([0, hy], al, .243), a, heel: [a[0] + heel[0], a[1] + heel[1]], toe: [a[0] + toe[0], a[1] + toe[1]] };
}
const hipAt = p => .4925 - .0095 * Math.cos(2 * TAU * (p - .03));      // highest over the standing leg
function person(g, t) {                                                // walking to the right
  const p = t * .58 - .28, f = TAU * (p + .29), hy = hipAt(p), bob = hy - .505, sh = [.018, .795 + bob];
  const leg = ({ k, a, heel, toe }) => { limb(g, [0, hy + .01], k, .061, .040); limb(g, k, a, .042, .023); limb(g, heel, toe, .024, .014); };
  const arm = s => { const w = .04 - .50 * Math.sin(f + s), bend = .30 + .36 * w, e = at([sh[0] - .004, sh[1] - .012], w, .150), h = at(e, w + bend, .135); limb(g, [sh[0] - .004, sh[1] - .012], e, .034, .026); limb(g, e, h, .026, .017); limb(g, h, at(h, w + bend, .030), .019, .014); };
  arm(Math.PI); leg(step(p + .5, hy)); leg(step(p, hy));
  g.beginPath(); g.moveTo(-.060, .500 + bob); g.bezierCurveTo(-.078, .58 + bob, -.046, .66 + bob, -.062, .755 + bob); g.bezierCurveTo(-.066, .815 + bob, -.030, .840 + bob, .012, .846 + bob); g.bezierCurveTo(.056, .842 + bob, .092, .815 + bob, .090, .750 + bob); g.bezierCurveTo(.088, .680 + bob, .062, .620 + bob, .070, .500 + bob); g.bezierCurveTo(.040, .462 + bob, -.034, .462 + bob, -.060, .500 + bob); g.fill();
  limb(g, [.018, .82 + bob], [.030, .880 + bob], .033, .029);
  g.beginPath(); g.ellipse(.040, .930 + bob, .054, .066, -.10, 0, TAU); g.fill(); g.beginPath(); g.ellipse(.086, .915 + bob, .016, .014, 0, 0, TAU); g.fill(); limb(g, [.060, .888 + bob], [.078, .884 + bob], .026, .016);
  arm(0);
}
function rat(g, t) {                                                   // trotting to the right
  const f = t * TAU * 1.25, b = .007 * Math.sin(2 * f), paw = (x, y, s, len, r) => { const h = .55 * Math.sin(f + s), foot = [x + Math.sin(h) * len, .012 + .035 * Math.max(0, Math.cos(f + s))]; limb(g, [x, y], [(x + foot[0]) / 2 - .015, (y + foot[1]) / 2], r, r * .55); limb(g, [(x + foot[0]) / 2 - .015, (y + foot[1]) / 2], foot, r * .55, .013); limb(g, foot, [foot[0] + .050, foot[1] - .003], .013, .009); };
  const tail = i => [-.46 - i * .105, .150 - .018 * i + .010 * i * Math.sin(t * 2.4 - i * .62)]; let p = [-.40, .185 + b]; for (let i = 0; i < 7; i++) { const q = tail(i); limb(g, p, q, .023 - .0028 * i, .0205 - .0028 * i); p = q; }
  paw(.235, .150, Math.PI, .100, .034); paw(-.215, .160, 0, .115, .056);
  g.beginPath(); g.moveTo(.585, .196 - b); g.bezierCurveTo(.545, .238 - b, .470, .285 - b, .400, .315 - b); g.bezierCurveTo(.330, .335 - b, .270, .322 - b, .215, .345 - b); g.bezierCurveTo(.110, .395, -.060, .440 + b, -.210, .400 + b); g.bezierCurveTo(-.345, .365 + b, -.420, .275 + b, -.420, .180 + b); g.bezierCurveTo(-.420, .105 + b, -.340, .070 + b, -.250, .075 + b); g.bezierCurveTo(-.090, .070, .060, .078, .180, .092 - b); g.bezierCurveTo(.260, .100 - b, .330, .130 - b, .395, .145 - b); g.bezierCurveTo(.470, .150 - b, .545, .160 - b, .585, .196 - b); g.fill();
  g.beginPath(); g.ellipse(.318, .352 - b, .050, .058, .45, 0, TAU); g.fill(); g.beginPath(); g.ellipse(.372, .350 - b, .034, .042, .35, 0, TAU); g.fill();
  paw(.265, .150, 0, .105, .036); paw(-.255, .165, Math.PI, .120, .062);
  g.lineWidth = .004; for (const [dy, dx] of [[.030, .060], [.004, .075], [-.022, .062]]) { g.beginPath(); g.moveTo(.545, .188 - b); g.lineTo(.545 + dx, .188 + dy - b + .004 * Math.sin(t * 9)); g.stroke(); }
}
const BOX = { people: [.44, 1.06, .02, .5], rats: [1.28, .52, .0, .22] };   // half width used left and right, height, foot margin, vertical centre
const LAYERS = [4, 6, 6, 3], NODE = LAYERS.flatMap((n, l) => Array.from({ length: n }, (_, i) => [-.60 + l * .40, (i - (n - 1) / 2) * .168, l])), EDGE = NODE.flatMap((a, i) => NODE.map((b, j) => b[2] === a[2] + 1 ? [i, j] : null).filter(Boolean));
const KEEP = {}, spr = rgb => KEEP[rgb] ??= (() => { const c = canvas(64, 64), g = c.getContext("2d"), q = g.createRadialGradient(32, 32, 0, 32, 32, 32); [[0, 1], [.3, .60], [.6, .18], [1, 0]].forEach(([s, a]) => q.addColorStop(s, `rgba(${rgb},${a})`)); g.fillStyle = q; g.fillRect(0, 0, 64, 64); return c; })();
const tint = (im, rgb) => KEEP[im.src + rgb] ??= (() => { const c = canvas(im.width, im.height), g = c.getContext("2d"); g.drawImage(im, 0, 0); g.globalCompositeOperation = "source-in"; g.fillStyle = `rgb(${rgb})`; g.fillRect(0, 0, c.width, c.height); return c; })();

export async function load(base = "data/haze/") {
  const pic = n => new Promise((ok, no) => { const i = new Image(); i.onload = () => ok(i); i.onerror = no; i.src = base + n; }), [brain, fly, wings, kc] = await Promise.all([pic("brain.png"), pic("fly.png"), pic("wings.png"), fetch(base + "kc.json").then(r => r.json())]);
  return { brain, fly, wings, kc };
}

/** Draws one figure, `size` pixels tall (the rat: long), centred on (x, y). dark: light on a dark ground; soft: how hazy its edge is; glow: colour around it; parts: both, brain or fly. */
export function draw(g, key, x, y, size, t, D, { alpha = 1, dark = false, soft = 1, glow = 1, motes = 1, parts = "both" } = {}) {
  const W = WHO.find(w => w.key === key), col = dark ? W.lit : W.rgb, S = spr(col), dot = (px, py, r, a) => { if (a > .004) { g.globalAlpha = Math.min(1, a) * alpha; g.drawImage(S, px - r, py - r, 2 * r, 2 * r); } };
  g.save(); g.imageSmoothingEnabled = true; g.imageSmoothingQuality = "high"; if (dark) g.globalCompositeOperation = "lighter";
  if (glow) { const br = 1 + .06 * Math.sin(t * .6); for (const [dx, dy, r, a] of key === "people" ? [[0, 0, .72, .34], [0, .22, .50, .16], [0, -.25, .42, .18]] : [[0, 0, .86, .30], [-.34, .06, .55, .16], [.34, -.04, .55, .16]]) dot(x + dx * size, y + dy * size, r * size * br, a * glow); }
  if (key === "people" || key === "rats") {
    const [hw, h, foot, mid] = BOX[key], k = key === "rats" ? size * .92 : size, paint = (res, a) => {                                        // drawn small and enlarged: a soft, even edge in every browser
      const w = Math.ceil(2 * hw * res), hh = Math.ceil((h + .24) * res), B = KEEP["b" + key + res + col] ??= canvas(w, hh), q = B.getContext("2d"); q.setTransform(1, 0, 0, 1, 0, 0); q.clearRect(0, 0, w, hh); q.setTransform(res, 0, 0, -res, hw * res, hh - .12 * res); q.fillStyle = q.strokeStyle = `rgb(${col})`; (key === "people" ? person : rat)(q, t); g.globalAlpha = a * alpha; const f = k / res; g.drawImage(B, x - hw * k, y + mid * k - (hh - .12 * res) * f, w * f, hh * f);
    };
    paint(Math.max(18, Math.round(26 / soft)), .40); paint(Math.max(60, Math.round(Math.min(size, 150 * Math.max(1, size / 420)) / soft)), .62);
    for (let i = 0; i < 90 * motes; i++) { const p = fr(t * (.07 + .07 * rnd(i, 3)) + rnd(i)), sx = key === "people" ? -.06 - .03 * rnd(i, 5) : -.40 + .55 * rnd(i, 5) * rnd(i, 8), sy = key === "people" ? .12 + .80 * rnd(i, 2) : .12 + .26 * rnd(i, 2), px = sx - p * (.16 + .34 * rnd(i, 4)), py = sy + p * .16 * (rnd(i, 6) - .25) + .012 * Math.sin(t * 1.4 + i); dot(x + px * k, y - (py - mid) * k, k * (.008 + .016 * rnd(i, 7)) * (1 + p), .55 * Math.sin(Math.PI * Math.min(1, p * 1.25 + .08)) ** 1.5 * (1 - p)); }      // it dissolves behind itself
  } else if (key === "ai") {
    const p = i => [x + NODE[i][0] * size, y + NODE[i][1] * size]; g.lineWidth = Math.max(.6, size * .0045); g.strokeStyle = `rgb(${col})`;
    for (const [i, j] of EDGE) { const [ax, ay] = p(i), [bx, by] = p(j), r = rnd(i, j + 1); g.globalAlpha = (.10 + .20 * r) * alpha; g.beginPath(); g.moveTo(ax, ay); g.lineTo(bx, by); g.stroke(); if (r > .5) { const q = fr(t * .26 + r * 9) * 1.5; if (q < 1) dot(ax + (bx - ax) * q, ay + (by - ay) * q, size * .030, .95 * Math.sin(Math.PI * q)); } }
    NODE.forEach((_, i) => { const [ax, ay] = p(i), a = .5 + .5 * Math.sin(t * 1.5 + i * 2.4); dot(ax, ay, size * .085, .30 + .25 * a); dot(ax, ay, size * .045, .75 + .25 * a); });
  } else if (D) {
    const both = parts === "both", bw = size * (both ? 1.62 : 1.9), bh = bw * D.brain.height / D.brain.width, bx = x - (both ? size * .16 : 0), by = y - (both ? size * .10 : 0);
    if (parts !== "fly") { g.globalAlpha = .92 * alpha; g.drawImage(tint(D.brain, col), bx - bw / 2, by - bh / 2, bw, bh); for (let i = 0; i < D.kc.length; i += 2) { const fire = Math.max(0, 1 - fr(t * .055 + rnd(i, 9)) * 22); if (fire) dot(bx + D.kc[i] * bw / 2, by + D.kc[i + 1] * bw / 2, size * .040 * (.5 + fire), fire); } }      // few Kenyon cells are active at once
    if (parts !== "brain") {
      const fs = size * (both ? .74 : 1), fx = x + (both ? size * .66 : 0) + size * .010 * Math.sin(t * .8), fy = y + (both ? size * .22 : 0) + size * .010 * Math.cos(t * 1.1); g.translate(fx, fy); g.rotate(.50 + .04 * Math.sin(t * .6)); if (both && !dark) { g.globalAlpha = .5 * alpha; g.globalCompositeOperation = "destination-out"; g.drawImage(D.fly, -fs * .53, -fs * .53, fs * 1.06, fs * 1.06); g.globalCompositeOperation = "source-over"; }
      g.globalAlpha = .34 * alpha; const fl = 1 + .05 * Math.sin(t * 24); g.drawImage(tint(D.wings, col), -fs / 2 * fl, -fs / 2, fs * fl, fs); g.globalAlpha = .95 * alpha; g.drawImage(tint(D.fly, col), -fs / 2, -fs / 2, fs, fs);
    }
  }
  g.restore();
}

// ---- on the page: a figure over each of the four agents in the header, and all four, large and faint, behind the page; the ones a section is about come forward
const FOCUS = { animals: ["people", "rats"], you: ["people"], fly: ["bio"], biology: ["bio", "ai"], medicine: ["bio"], memory: ["bio"], learn: ["bio", "ai"], brain: ["rats", "bio"], architecture: ["bio"] };
export async function mountHaze() {
  const back = document.getElementById("haze"), cells = [...document.querySelectorAll("#who canvas")]; if (!back) return;
  const D = await load(), still = matchMedia("(prefers-reduced-motion: reduce)").matches, small = innerWidth < 760, top = document.getElementById("top"); let dark = false, seen = null, inHero = true;
  // each large figure is a small layer of its own: the browser drifts and fades it by itself (css), here it is only repainted, one figure at a time
  const ASPECT = { people: .95, rats: 2.35, bio: 2.35, ai: 1.45 }, RES = small ? 130 : 240, figs = WHO.map(w => { const c = Object.assign(document.createElement("canvas"), { className: "hz " + w.key, height: RES, width: Math.round(RES * ASPECT[w.key]) }); back.append(c); return { ...w, c, g: c.getContext("2d") }; });
  const size = () => { for (const c of cells) { const q = Math.min(2, devicePixelRatio || 1), b = c.getBoundingClientRect(); c.width = Math.max(1, b.width * q); c.height = Math.max(1, b.height * q); } const v = getComputedStyle(document.body).backgroundColor.match(/\d+/g); dark = !!v && +v[0] < 90; back.classList.toggle("dark", dark); };
  const sections = [...document.querySelectorAll("section[id]")], where = () => { const m = innerHeight * .45, now = sections.find(s => { const b = s.getBoundingClientRect(); return b.top < m && b.bottom > m; })?.id ?? null; inHero = top.getBoundingClientRect().bottom > 0; if (now === seen && back.dataset.on) return; seen = now; back.dataset.on = 1; const F = FOCUS[seen]; for (const f of figs) f.c.style.setProperty("--w", !F ? .72 : F.includes(f.key) ? 1 : .38); };
  const large = (f, t) => { const { width: w, height: h } = f.c, s = f.key === "people" ? h * .90 : f.key === "ai" ? h * .86 : f.key === "rats" ? w * .60 : h * .74; f.g.clearRect(0, 0, w, h); draw(f.g, f.key, w * (f.key === "rats" ? .60 : f.key === "bio" ? .44 : .52), h * .5, s, t, D, { dark, glow: 0, soft: 1.3, motes: small ? .35 : .7 }); };
  const head = t => { for (const c of cells) { const q = c.getContext("2d"), k = c.dataset.who, h = c.height, w = c.width, s = k === "bio" ? Math.min(h * .72, w * .46) : k === "rats" ? Math.min(h * 1.7, w * .62) : k === "ai" ? Math.min(h * .82, w * .60) : h * .88; q.clearRect(0, 0, w, h); draw(q, k, w / 2 + (k === "rats" ? s * .16 : k === "people" ? s * .04 : 0), h * .52, s, t, D, { dark: true, glow: .50, soft: .9 }); } };
  const all = t => { head(t); figs.forEach(f => large(f, t)); };
  size(); where(); all(.7); addEventListener("resize", () => { size(); all(.7); }); addEventListener("scroll", where, { passive: true }); const again = () => { size(); all(.7); }; matchMedia("(prefers-color-scheme: dark)").addEventListener("change", again); new MutationObserver(again).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  if (still) return;
  let last = 0, turn = 0; const gapHero = small ? 90 : 50, gapBack = small ? 70 : 24, loop = ms => { requestAnimationFrame(loop); if (document.hidden || ms - last < (inHero ? gapHero : gapBack)) return; last = ms; const t = ms / 1000; if (inHero) head(t); else large(figs[turn++ % figs.length], t); }; requestAnimationFrame(loop);
}
