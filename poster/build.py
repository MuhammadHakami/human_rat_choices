"""The 48 x 24 in poster: poster/poster.html -> poster/poster.pdf and poster/poster.png.  python poster/build.py   (after data.py, rollouts.mjs and scenes.py)"""
import json, math, os, subprocess
from pathlib import Path
from PIL import Image
P = Path(__file__).resolve().parent; B = P / "build"; D = json.loads((B / "poster.json").read_text()); LES = json.loads((P.parent / "data/audit/v4n_map_damage_20261216/analysis.json").read_text()); DMG = json.loads((B / "damage.json").read_text()); BIO = json.loads((P.parent / "site/data/bio.json").read_text()); BRN = json.loads((P.parent / "site/data/brain.json").read_text())
HUM, RAT, PPO, FIRE, INK, MUT, DARK = "#1b6ca8", "#c8402f", "#00938a", "#f08a12", "#15181d", "#5b5f66", "#141920"
PUR, PURM, PURL = "#7d3c98", "#8e44b8", "#c792f0"                              # one meaning per colour: blue people, red rats, teal AI, purple biologically plausible (the insect brain, the fruit fly, our circuit); PURL on the dark panel. Orange is only for facets and neurons that fire

def eye_at():                                                                   # the fly's near eye in the big picture: the centre of the right-hand patch of red pixels
    import numpy as np; a = np.asarray(Image.open(B / "p_r_locksmith.png").convert("RGB").resize((900, 519)), int); m = (a[..., 0] > 90) & (a[..., 1] < .42 * a[..., 0]) & (a[..., 2] < .55 * a[..., 0]); x = np.nonzero(m)[1]; m[:, :int((x.min() + x.max()) / 2)] = False; r, c = np.nonzero(m); return c.mean() / 900, r.mean() / 519
LW, LM = "#f3f5f7", "#aab4c0"                                                  # inks on the dark panel
for n, w in (("r_locksmith", 3600), ("r_tueye1", 1500)): (lambda q: q.resize((w, round(w * q.height / q.width)), Image.LANCZOS))(Image.open(B / f"{n}.png").convert("RGBA")).save(B / f"p_{n}.png")
LS = json.loads((P.parent / "site/data/fly/ls20.json").read_text()); LB = {n: (lambda q: q.crop(q.getbbox()))(Image.open(B / f"r_ls_{n}.png").convert("RGBA")) for n in ("level", "full", "notaste", "nosmell", "blind")}
LV = json.loads((P.parent / "site/data/levels/levels.json").read_text()); LVL = LV["levels"]
for l in LVL: q = Image.open(B / f"r_lv_{l['id']}.png").convert("RGBA"); q = q.crop(q.getbbox()); big_ = l["id"] in ("ls20_4", "ls20_5"); w = 1300 if big_ else 420; q.resize((w, round(w * q.height / q.width)), Image.LANCZOS).save(B / f"p_lv_{l['id']}.png")
for n, q in LB.items(): w = 2100 if n == "level" else 640; q.resize((w, round(w * q.height / q.width)), Image.LANCZOS).save(B / f"p_ls_{n}.png")
AR = 1.2332; WR = json.loads((P.parent / "talk/build/film.json").read_text())["wire"]
TUF = ("alone", "memory", "fearoff", "both", "blind", "naive")
for n in TUF:
    if (B / f"r_tu_{n}.png").exists(): Image.open(B / f"r_tu_{n}.png").convert("RGBA").resize((750, 600), Image.LANCZOS).save(B / f"p_tu_{n}.png")
    else: print("DRAFT: no picture yet for", n)
for n in "people rats human legal ratbc ratlegal ppo goalmap dmg0 dmg20 dmg40 wire0 wire1".split(): (lambda im: im.crop(im.getbbox()))(Image.open(B / f"r_{n}.png").convert("RGBA")).resize((1700, round(1700 / AR)), Image.LANCZOS).save(B / f"p_{n}.png")
subprocess.run(["qrencode", "-t", "SVG", "-m", "0", "-l", "M", "--foreground=15181d", "--background=f7f5f000", "-o", B / "qr.svg", "https://muhammadhakami.github.io/human_rat_choices/"], check=True)
html = []; add = html.append
def box(x, y, w, h, inner, cls="", style=""): add(f'<div class="b {cls}" style="left:{x}in;top:{y}in;width:{w}in;height:{h}in;{style}">{inner}</div>')
def txt(x, y, w, s, pt, col=INK, wt=400, extra=""): add(f'<div class="b" style="left:{x}in;top:{y}in;width:{w}in;font-size:{pt}pt;color:{col};font-weight:{wt};{extra}">{s}</div>')
def img(x, y, w, h, f, alt, extra=""): add(f'<img class="b" src="build/{f}" alt="{alt}" style="left:{x}in;top:{y}in;width:{w}in;height:{h}in;{extra}">')
def svg(x, y, w, h, s): add(f'<svg class="b" style="left:{x}in;top:{y}in;width:{w}in;height:{h}in" viewBox="0 0 {w * 100:.0f} {h * 100:.0f}">{s}</svg>')      # 100 units = 1 in
def t(x, y, s, pt, col=INK, anchor="start", wt=400): return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{pt / .72:.1f}" fill="{col}" text-anchor="{anchor}" font-weight="{wt}">{s}</text>'
def ln(a, b, c, d, col, w, extra=""): return f'<line x1="{a:.1f}" y1="{b:.1f}" x2="{c:.1f}" y2="{d:.1f}" stroke="{col}" stroke-width="{w}" {extra}/>'
def dot(x, y, r, col, ring="#f7f5f0"): return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{col}" stroke="{ring}" stroke-width="2.5"/>'
def go(n, col): return f'<svg viewBox="0 0 60 40" style="width:.75in;height:.5in;vertical-align:-.12in;margin:0 .1in"><path d="M2 20H44" stroke="{col}" stroke-width="7"/><path d="M58 20L38 7V33Z" fill="{col}"/></svg><span class="n" style="background:{col};margin:0">{n}</span>'      # a bridge to the next act
def num(n, col): return f'<span class="n" style="background:{col}">{n}</span>'

# ------------------------------------------------------------------ the four figures, hazy, behind the parts they stand for (poster/haze.mjs, tools/build_haze.py; the page moves the same ones)
for n in ("brain", "brain_dark", "fly", "people", "rats", "ai", "people_key", "rats_key"): (lambda im: im.crop(im.getbbox()))(Image.open(B / f"haze_{n}.png").convert("RGBA")).save(B / f"p_haze_{n}.png")
HZ = {n: (lambda q: q[0] / q[1])(Image.open(B / f"p_haze_{n}.png").size) for n in ("brain", "brain_dark", "fly", "people", "rats", "ai", "people_key", "rats_key")}
def fig(n, cx, cy, h, op, extra=""): w = h * HZ[n]; img(round(cx - w / 2, 3), round(cy - h / 2, 3), round(w, 3), h, f"p_haze_{n}.png", "", f"opacity:{op};{extra}")
def glow(cx, cy, rx, ry, col, a): box(cx - rx, cy - ry, 2 * rx, 2 * ry, "", "", f"background:radial-gradient(closest-side,{col}{a:02x},{col}{a // 2:02x} 45%,{col}00)")
for g_ in ((3.6, 7.6, 6.2, 5.2, HUM, 58), (4.4, 15.6, 5.8, 5.2, HUM, 44), (13.2, 7.4, 6.0, 5.0, RAT, 52), (13.6, 15.6, 5.4, 5.0, RAT, 40), (23.6, 7.6, 6.0, 3.6, PPO, 58), (23.6, 12.4, 6.4, 3.8, PUR, 60), (24.2, 17.0, 6.0, 3.2, PUR, 40)): glow(*g_)
fig("people", 2.62, 7.2, 5.6, .22); fig("rats", 12.95, 7.32, 2.2, .27, "transform:scaleX(-1);"); fig("ai", 21.35, 7.25, 2.9, .26); fig("brain", 21.45, 12.62, 2.35, .40); fig("fly", 23.1, 13.62, 1.7, .46, "transform:rotate(24deg);")

# ------------------------------------------------------------------ title
txt(.9, .5, 26, "Same States, Different Choices", 114, INK, 800, "letter-spacing:-.012em;line-height:1;white-space:nowrap")
txt(.95, 2.22, 21, "Human Decisions Improve Same-Goal Maze Transfer and Shape Forgetting and Vision&ndash;Language&ndash;Action Geometry", 31, INK, 600, "line-height:1.1;white-space:nowrap")
txt(.95, 2.72, 25, "Three species, three lessons for a machine: <b>copy people&rsquo;s choices, borrow the rat&rsquo;s map, see with the fly&rsquo;s eyes.</b>", 27, "#33383f", 400, "line-height:1.1;white-space:nowrap")
txt(.95, 3.17, 24, "Muhammad Y. Hakami &nbsp;·&nbsp; Elm &nbsp;·&nbsp; Vision4Neuro workshop, WACV 2027 &nbsp; <span style=\"background:#15181d;color:#fff;border-radius:.3in;padding:.04in .2in;font-weight:700\">Talk today, 16:30 &nbsp;·&nbsp; paper 20</span>", 23, "#33383f", 500, "line-height:1.1;white-space:nowrap")
img(26.6, .42, 2.25, 2.25, "qr.svg", "QR code to the live page"); txt(22.35, .62, 4.0, "Run the agents live<br>on your phone&nbsp;&rarr;", 27, INK, 700, "line-height:1.12;text-align:right;white-space:nowrap")

# ------------------------------------------------------------------ act 1: the choices, one column per species
A = .9; top = 3.72; CX = (A, A + 9.05); CW = 8.35
KY = 3.17; key = lambda n, cx, h, **k: fig(n, cx, KY, h, .95, **k); lab_ = lambda x, a, c: txt(x, KY - .2, 4, a, 25, c, 700, "line-height:1.1;white-space:nowrap")      # the key: one colour, one meaning
key("people_key", 18.95, .92); lab_(19.26, "people", HUM); key("rats_key", 21.2, .54); lab_(22.24, "rats", RAT); key("ai", 23.55, .76); lab_(24.2, "AI", PPO); key("brain", 25.42, .68); fig("fly", 26.24, KY + .06, .76, .97, "transform:rotate(24deg);"); lab_(26.66, "biologically<br>plausible", PUR)
SP = (("human", "people", "People", "18 people,<br>in VR", HUM, "3.8%", ("human", "legal"), (22, 11)), ("rat", "rats", "Rats", "9 rats, in the<br>real maze", RAT, "14.4%", ("ratbc", "ratlegal"), (2, 2)))
txt(A, top, 18, num(1, HUM) + "Copy the choice: human decisions transfer, rat moves don&rsquo;t", 49, INK, 700, "line-height:1")
y = top + .76; RW, RH = 5.85, 5.85 / AR
for x, (_, f, _, who, col, v, _, _) in zip(CX, SP):
    img(x + 2.35, y, RW, RH, f"p_{f}.png", f"{who}: recorded paths in the same maze")
    txt(x, y + .2, 3.2, v, 78, col, 800, "line-height:.9;letter-spacing:-.02em"); txt(x, y + 1.25, 2.2, f"of moves<br>step back", 26, INK, 400, "line-height:1.15"); txt(x, y + 3.5, 2.1, f"<b>{who}</b>", 25, INK, 400, "line-height:1.12")
txt(A, y + 2.35, 2.3, "Dark squares:<br>floor taken out", 21, MUT, 400, "line-height:1.12;white-space:nowrap")
y = 9.1; W = 17.3; X = lambda v: 20 + (W * 100 - 60) * v / 25; s = ln(20, 112, W * 100 - 40, 112, "#b9b4a8", 2)      # every animal, one dot
for v in (0, 5, 10, 15, 20, 25): s += ln(X(v), 112, X(v), 120, "#b9b4a8", 2) + t(X(v), 148, f"{v}%", 20, MUT, "middle")
for sp, col in (("human", HUM), ("rat", RAT)):
    last = []
    for v in D["back"][sp]:
        lv = 0
        while any(abs(X(v) - X(u)) < 25 and l == lv for u, l in last): lv += 1
        last.append((v, lv)); s += dot(X(v), 96 - 25 * lv, 12, col)
s += t(X(25), 34, "Every person steps back less than every rat", 26, INK, "end", 700) + ln(X(5.4), 26, X(6.3), 26, INK, 9) + t(X(6.5), 35, "= one step back", 22, INK); svg(A, y, W, 1.6, s)

y = 10.72
txt(A, y, 18, "Same views, swapped moves: the animal&rsquo;s own or a random one", 40, INK, 700, "line-height:1;white-space:nowrap")
svg(15.6, y + .08, 2.7, .45, ln(50, 27, 90, 27, MUT, 8) + t(264, 34, "never arrives", 22, INK, "end"))
def arrow(d, col, L=78, w=8, h=20):                                             # one outlined arrow, pointing right, turned by direction
    r = {"right": 0, "back": 90, "left": 180, "ahead": 270}[d]; k = .72 if d in ("ahead", "back") else 1
    return f'<path transform="rotate({r})" d="M14 {-w}H{L * k - h}V{-h}L{L * k + 6} 0L{L * k - h} {h}V{w}H14Z" fill="{col}" stroke="#fff" stroke-width="4" stroke-linejoin="round"/>'
y = 11.45; VW, VH = 1.95, 1.097; BW, BH = 3.9, 3.9 / AR
for x0, (sp, _, name, _, col, _, fs, ns) in zip(CX, SP):
    C = D["choice"][sp]
    for k in (0, 1):
        x = x0 + k * 4.3; img(x, y, VW, VH, f"view_{sp}.png", "the agent's camera view at one recorded state", "image-rendering:pixelated;border-radius:.06in")
        svg(x, y, VW, VH, f'<g transform="translate(97 60) scale(.62)">{"".join(arrow(d, MUT if k else col) for d in (C["legal"] if k else [C["move"]]))}</g>')
        txt(x + VW + .14, y + .05, 2.25, f"what {('people', 'rats')[sp == 'rat']} saw,<br><b>{(('person', 'rat')[sp == 'rat'] + '&rsquo;s move') if k == 0 else 'any legal move'}</b><br><span style=\"font-size:20pt;color:{MUT}\">one room: {ns[k]} of 30</span>", 22, INK, 400, "line-height:1.12;white-space:nowrap")
        img(x, y + 1.15, BW, BH, f"p_{fs[k]}.png", f"30 agents in a new room"); c = MUT if k else col
        mean = sum(D["rooms"][f"{sp}_{'legal_uniform' if k else 'bc'}"]) / 16
        txt(x, y + 4.38, 4.1, f'{mean:.0f}%<span style="display:inline-block;font-size:22pt;font-weight:600;line-height:1.04;letter-spacing:0;margin-left:.12in">arrive, in<br>16 new rooms</span>', 66, c, 800, "line-height:.9;letter-spacing:-.02em;white-space:nowrap")
# all sixteen rooms: gain over random moves at the same states
y = 16.72; Y = lambda v: 222 - 8.6 * v; R = D["rooms"]; G = D["gain"]
for x0, (sp, _, name, _, col, _, _, _) in zip(CX, SP):
    d = sorted((a - b for a, b in zip(R[f"{sp}_bc"], R[f"{sp}_legal_uniform"])), reverse=True); up = sum(v > 0 for v in d); g = G[sp]; s = ""; xa, xb = 400, 825
    for v in (0, 10, 20): s += ln(xa, Y(v), xb, Y(v), "#8b8f96" if v == 0 else "#ddd8cc", 3 if v == 0 else 2) + t(xa - 10, Y(v) + 9, f"{v:+d}" if v else "0", 20, MUT, "end")
    for k, v in enumerate(d): x = xa + 8 + k * 26; s += f'<rect x="{x}" y="{min(Y(0), Y(v)):.1f}" width="20" height="{max(3, abs(Y(v) - Y(0))):.1f}" rx="3" fill="{col}" fill-opacity="{1 if v > 0 else .45}"/>'
    s += t(0, 100, f"+{g[0]:.1f}", 92, col, "start", 800) + t(0, 146, "points more goals", 25, INK, "start", 700) + t(0, 180, "than random moves", 25, INK, "start", 700) + t(0, 222, f"95%: {g[1]:.1f} to {g[2]:.1f}".replace("-", "−"), 22, MUT) + t(0, 254, "a clear gain" if g[1] > 0 else "no clear gain", 22, MUT)
    s += t(xb, 34, f"better in {up} of 16 new rooms", 25, INK, "end", 700); svg(x0, y, CW, 3.0, s)
txt(A, 19.42, 17.6, "But move the goal, and the gain shrinks to 2 points. A choice also needs a map." + go(2, RAT), 30, INK, 700, "line-height:1.1;white-space:nowrap")

# ------------------------------------------------------------------ act 2: the memory
M = 19.35; add(f'<div class="b" style="left:{M - .52}in;top:{top}in;width:.025in;height:16.05in;background:#d5d0c3"></div>')
txt(M, top, 10.2, num(2, RAT) + "Borrow the rat&rsquo;s map:<br>forget less, keep the old goal", 50, INK, 700, "line-height:1.12")
y = top + 1.72; RW, RH = 5.5, 5.5 / AR
for k, (f, n, who, col, cap) in enumerate((("ppo", 11, "PPO", PPO, "standard deep RL, no goal memory"), ("goalmap", 90, "Biologically<br>plausible circuit", PUR, "insect-brain cells on a rat&rsquo;s place map; each synapse learns on its own"))):
    yy = y + k * 4.62; img(M + 4.1, yy, RW, RH, f"p_{f}.png", f"{who.replace(chr(60) + 'br>', ' ')} asked for the old goal"); txt(M, yy + (.2, .02)[k], 4.4, who, (42, 39)[k], col, 800, "line-height:1;white-space:nowrap"); txt(M, yy + (.88, 1.2)[k], 3.9, cap, 24, INK, 400, "line-height:1.12")
    txt(M, yy + 2.5, 3.9, f'{n}<span style="font-size:40pt;font-weight:600"> of 90</span>', 84, col, 800, "line-height:.9;letter-spacing:-.02em"); txt(M, yy + 3.5, 3.9, "trials find the old goal", 24, INK, 400, "line-height:1.12")
    if k == 0: txt(M, yy + 3.93, 4.4, f"Raised on people&rsquo;s choices, it keeps<br>more: <b style=\"color:{HUM}\">{D['keep']['human_bc']:.0f}%</b>, random moves {D['keep']['human_legal_uniform']:.0f}%", 20, INK, 400, "line-height:1.12;white-space:nowrap")
svg(M, 14.5, 9.7, .5, f'<path d="{"M" + "L".join(f"{30 + (17 if i % 2 == 0 else 7) * math.sin(i * math.pi / 5):.1f} {24 - (17 if i % 2 == 0 else 7) * math.cos(i * math.pi / 5):.1f}" for i in range(10))}Z" fill="#f2b01e"/>' + t(58, 33, "old goal", 22, INK) + '<circle cx="215" cy="24" r="14" fill="none" stroke="#f2b01e" stroke-width="7"/>' + t(240, 33, "goal learned last", 22, INK) + ln(490, 24, 540, 24, MUT, 8) + t(552, 33, "never arrives", 22, INK))
y = 14.93; s = ""; KC = json.loads((B / "kc.json").read_text()); on = set(KC["cells"])                 # inside the circuit: one recorded decision
s += t(0, 30, "Inside our circuit, one decision", 26, INK, "start", 700)
kx, ky, kp = 172, 82, 3.85                                                       # 2,048 Kenyon cells, the ones that fired in red
s += f'<rect x="{kx - 8}" y="{ky - 8}" width="{64 * kp + 12:.0f}" height="{32 * kp + 12:.0f}" rx="8" fill="#fff" stroke="#d5d0c3" stroke-width="2"/>' + "".join(f'<circle cx="{kx + (i % 64) * kp:.1f}" cy="{ky + (i // 64) * kp:.1f}" r="{2.6 if i in on else 1.25}" fill="{PUR if i in on else "#cfc9bb"}"/>' for i in range(KC["K"]))
s += t(kx - 8, 64, "Insect brain: mushroom body", 23, PUR, "start", 700) + t(kx - 8, ky + 32 * kp + 32, f"{len(on)} of {KC['K']:,} cells fire", 21, INK)
ar = lambda x1_, y1_, x2_, y2_: ln(x1_, y1_, x2_, y2_, "#8b8f96", 5) + f'<path transform="translate({x2_} {y2_}) rotate({math.degrees(math.atan2(y2_ - y1_, x2_ - x1_)):.0f})" d="M5 0L-13 -10V10Z" fill="#8b8f96"/>'
gx, gy, gp = kx - 8, 288, 10.8; gm = max(KC["G"]); kr = kx + 64 * kp + 4            # the place map: one cell per place, the goal marked
for i, v in enumerate(KC["G"]):
    r_, c_ = divmod(i, 10); s += f'<rect x="{gx + c_ * gp:.1f}" y="{gy + r_ * gp:.1f}" width="{gp - 1.2:.1f}" height="{gp - 1.2:.1f}" rx="2" fill="{"#262b33" if not KC["walk"][r_][c_] else RAT}" fill-opacity="{1 if not KC["walk"][r_][c_] else .12 + .88 * (v / gm) ** .5:.2f}"/>'
tx = gx + 10 * gp + 16; s += t(tx, gy + 48, "Rat brain: place map", 23, RAT, "start", 700) + t(tx, gy + 76, "one cell per place;", 21, INK) + t(tx, gy + 102, "brightest at the goal", 21, INK)
s += t(0, 192, "camera", 21, INK, "start", 700) + ar(122, 206, gx - 8, 150) + ar(122, 262, gx - 8, 330) + t(462, 234, "move", 25, INK, "start", 700) + ar(kr + 6, 146, 474, 202) + ar(gx + 10 * gp + 6, gy + 12, 452, 238)
s += t(590, 30, "Which brain part does it?", 26, INK, "start", 700)              # the ladder: mean of the same four tests, one part added at a time
for k, ((_, v), lab) in enumerate(zip(BIO["ladder"], ("PPO", "dopamine habit", "+ place map", "+ dopamine dip", "+ one spike"))):
    v = sum(v) / 4; yy = 58 + k * 57; s += t(758, yy + 30, lab, 23, INK, "end") + f'<rect x="770" y="{yy}" width="{v * 1.9:.1f}" height="42" rx="6" fill="{PUR if k else PPO}"/>' + (t(770 + v * 1.9 - 10, yy + 31, f"{v:.0f}%", 25, "#fff", "end", 700) if v > 50 else t(770 + v * 1.9 + 10, yy + 31, f"{v:.0f}%", 25, INK, "start", 700))
s += t(590, 372, "mean of four tests, 90 runs each", 20, MUT)
svg(M, y, 9.9, 4.1, s); img(M, y + 2.02, 1.16, .6525, "view_human.png", "what the agent sees", "image-rendering:pixelated;border-radius:.05in")
L8 = BIO["life"]["all"]; XF = D["explore"]["far"]; txt(M, 19.0, 9.95, f"Goals far from any memory, 3 tries: {XF['shipped'][2]:.0f}% found, <b style=\"color:{PUR}\">{XF['explorer+wire'][2]:.0f}%</b> once it also searches.", 23, INK, 400, "line-height:1.1;white-space:nowrap")
KN = json.loads((P.parent / "talk/layers.json").read_text())["layers"]; assert round(KN["map"]["wall"][0]) <= 53 and KN["eye"]["wall"][0] > 99
txt(M, 19.42, 9.95, "But the map is blind to the gaps." + go(3, PURM), 30, INK, 700, "line-height:1.1;white-space:nowrap")

# ------------------------------------------------------------------ 4: the eye wired to the map
MED = PUR; by = 20.1; box(0, by, 12.65, 3.9, "", "", "background:#f4ecf8"); txt(A, by + .2, 12, num(4, INK) + "Wire the eye to the map", 36, INK, 700, "line-height:1;white-space:nowrap")
b = lambda n, col: f'<span class="n" style="background:{col};font-size:.8em;margin:0 .12em 0 .1em">{n}</span>'
txt(A, by + .78, 11.6, f"One agent now has people&rsquo;s choices {b(1, HUM)}, the rat&rsquo;s map {b(2, RAT)} and eyes that warn the map {b(3, PURM)}", 23, INK, 400, "line-height:1.1;white-space:nowrap")
for k, (f, lab, col) in enumerate((("wire0", "no wire: it bumps", MUT), ("wire1", "wired: it turns", PUR))): x = A + k * 2.36; img(x, by + 1.17, 2.24, 2.24 / AR, f"p_{f}.png", f"one trial, {lab}"); txt(x + .06, by + 3.14, 2.3, lab, 21, col, 700, "line-height:1;white-space:nowrap")
an = WR["an"]["means"]; n_, w_ = an["none"]["bumps"][0], an["wire"]["bumps"][0]; assert all(q < p_ for p_, q in zip(WR["agents"]["none"], WR["agents"]["wire"])) and len(WR["agents"]["wire"]) == 14
Y = lambda v: 212 - (v - 1.4) * 118; s = "".join(ln(70, Y(p_), 160, Y(q), "#b893d2", 3) + dot(70, Y(p_), 6.5, MUT, "#f4ecf8") + dot(160, Y(q), 6.5, PUR, "#f4ecf8") for p_, q in zip(WR["agents"]["none"], WR["agents"]["wire"]))
s += t(58, Y(n_) + 9, f"{n_:.1f}", 25, MUT, "end", 800) + t(173, Y(w_) + 9, f"{w_:.1f}", 30, PUR, "start", 800) + t(244, 78, f"−{100 * (1 - w_ / n_):.0f}%", 48, PUR, "start", 800) + t(246, 110, "bumps a trial", 21, INK, "start", 700) + t(246, 152, "14 of 14", 21, INK, "start", 700) + t(246, 179, "agents better", 21, INK) + t(62, 240, "no wire", 21, MUT, "middle") + t(168, 240, "wired", 21, PUR, "middle")
svg(5.36, by + 1.0, 4.2, 2.5, s)
DV = json.loads((P.parent / "talk/build/drive.json").read_text()); PH = D["photos"]; from PIL import ImageDraw      # a real photograph from the part of the drive the eye was not taught on: how blocked its cells say each direction is (bars), and the depth camera (dots)
im = Image.open(P.parent / f"talk/build/shot_drive/{DV['rest']:03d}.jpg").convert("RGB").resize((1600, 1200), Image.LANCZOS); q = ImageDraw.Draw(im, "RGBA")
for k, r in enumerate(DV["rows"][DV["rest"]]):
    if r: cx = 2.5 * ([0, 60, 120, 180, 240][k] + 200); hot = r[1]; q.rounded_rectangle((cx - 62, 720, cx + 62, 1150), 16, (13, 15, 20, 150)); q.rounded_rectangle((cx - 62, 1150 - 430 * r[0], cx + 62, 1150), 16, (252, 98, 85, 235) if r[0] > .72 else (131, 193, 103, 235)); q.ellipse((cx - 28, 634, cx + 28, 690), (252, 98, 85, 255) if hot else (131, 193, 103, 255), (255, 255, 255, 255), 5)
im.save(B / "p_photo.png"); img(9.56, by + 1.17, 2.6, 1.95, "p_photo.png", "A real photograph from a robot's drive: bars show how blocked the circuit's cells say five directions are, dots what the depth camera says", "border-radius:.08in")
txt(9.64, by + 1.24, 1.6, "real photos", 21, "#fff", 700, "background:#0d0f14cc;border-radius:.07in;padding:.04in .09in;line-height:1;white-space:nowrap;width:auto"); txt(9.56, by + 3.15, 2.95, f"<b style=\"color:{PUR}\">{PH['sparse']:.0f}% right</b>, plain unit {PH['linear']:.0f}%", 20, INK, 400, "line-height:1;white-space:nowrap")

# ------------------------------------------------------------------ 6: the same agent, its map damaged
C0 = 29.9; box(C0, by, 48 - C0, 3.9, "", "", "background:#ece7f3"); Q0 = C0 + .8; txt(Q0, by + .2, 17, num(6, MED) + "Damage the map: a biomedical testbed", 36, INK, 700, "line-height:1;white-space:nowrap")
for k, (sh, lab) in enumerate((("0", "map intact"), ("0.2", "20% silent"), ("0.4", "40% silent"))):
    x = Q0 + k * 3.12; d = DMG["shares"][sh]; img(x - .05, by + .84, 2.72, 2.72 / AR, f"p_dmg{round(float(sh) * 100)}.png", f"the same agents, {sh} of map cells silent")
    txt(x, by + 3.02, 3.1, f'{d["ok"]}<span style="font-size:21pt;font-weight:600;color:{INK}"> of {d["n"]}, {lab}</span>', 34, PUR, 800, "line-height:1;letter-spacing:-.01em;white-space:nowrap")
s = ""; X = lambda v: 208 + 166 * v; at = LES["shares"]; Y = lambda v: 200 - 2.5 * v      # steps back against the share of cells lost, all 12 test agents; people and rats beside the same axis
for v in (0, 30, 60): s += ln(56, Y(v), X(1), Y(v), "#cfc6de", 2) + t(50, Y(v) + 8, f"{v}%", 20, MUT, "end")
for vs, xx, col in ((D["back"]["human"], 88, HUM), (D["back"]["rat"], 158, RAT)): s += "".join(f'<circle cx="{xx}" cy="{Y(v):.1f}" r="8" fill="{col}" fill-opacity=".75"/>' for v in vs)
for part, col in (("habit", MUT), ("map", PUR)):
    c = LES["curves"][part]["steps_back"]; s += f'<path d="{"M" + "L".join(f"{X(v):.1f} {Y(q[2]):.1f}" for v, q in zip(at, c)) + "L" + "L".join(f"{X(v):.1f} {Y(max(0, q[1])):.1f}" for v, q in reversed(list(zip(at, c))))}Z" fill="{col}" fill-opacity=".18"/><path d="{"M" + "L".join(f"{X(v):.1f} {Y(q[0]):.1f}" for v, q in zip(at, c))}" fill="none" stroke="{col}" stroke-width="6" stroke-linejoin="round"/>' + "".join(dot(X(v), Y(q[0]), 6, col, "#ece7f3") for v, q in zip(at, c))
s += t(4, 28, "Moves that step back", 25, INK, "start", 700) + t(X(.37), Y(21), "map cells", 21, PUR, "start", 700) + t(X(.3), Y(11.5), "habit cells", 21, MUT, "start", 700) + t(88, 228, "people", 20, HUM, "middle", 700) + t(158, 228, "rats", 20, RAT, "middle", 700) + t(X(1), 228, "0 to 100% silent", 20, MUT, "end")
svg(Q0 + 9.25, by + .74, 3.9, 2.4, s)
X = lambda k: 58 + k * 26; Y = lambda v: 200 - 1.5 * v; s = t(0, 28, "Eight goals, one life", 25, INK, "start", 700)      # the life: goals move seven times, 24 lives
for v in (0, 50, 100): s += ln(X(0) - 6, Y(v), X(7) + 6, Y(v), "#cfc6de", 2) + t(X(0) - 12, Y(v) + 7, f"{v}", 20, MUT, "end")
for nm, col in (("ppo_replay", PPO), ("curious", PUR)):
    c = L8[nm]; s += f'<path d="{"M" + "L".join(f"{X(k):.1f} {Y(q[2]):.1f}" for k, q in enumerate(c)) + "L" + "L".join(f"{X(k):.1f} {Y(q[1]):.1f}" for k, q in reversed(list(enumerate(c))))}Z" fill="{col}" fill-opacity=".18"/><path d="{"M" + "L".join(f"{X(k):.1f} {Y(q[0]):.1f}" for k, q in enumerate(c))}" fill="none" stroke="{col}" stroke-width="6" stroke-linejoin="round"/>' + "".join(dot(X(k), Y(q[0]), 6, col, "#ece7f3") for k, q in enumerate(c)) + t(X(7) + 14, Y(c[7][0]) + 10, f"{c[7][0]:.0f}%", 28, col, "start", 800)
s += t(X(2.2), Y(65), "our circuit", 20, PUR, "start", 700) + t(X(.1), Y(9), "PPO with replay", 20, PPO, "start", 700) + t(X(3.5), 226, "goals learned, 1 to 8", 20, MUT, "middle"); svg(Q0 + 13.4, by + .74, 3.4, 2.4, s)
txt(Q0 + 9.4, by + 3.08, 7.4, "Could help: memory clinics, learning from experts, implants", 21.5, MED, 700, "line-height:1.1;white-space:nowrap")
txt(Q0, 23.6, 17, "<b>A computer model, not patients. No diagnosis, no chip yet.</b> 90 trials each, nothing retrained. Kawabata 2026, Segen 2025, Kim 2025.", 20, MUT, 400, "line-height:1;white-space:nowrap")

# ------------------------------------------------------------------ act 3: the body
F0 = 29.9; FH = 20.1; box(F0, 0, 48 - F0, FH, "", "", f"background:{DARK}"); FW = 48 - F0; HT = FW * 3000 / 5200; hy = -2.8; TU = D["tu93"]; AN = TU["analysis"]          # the empty wall above the fly is cropped
if not AN or TU["pending"]: print("DRAFT: study H finished:", bool(AN), "| level-1 walks pending:", TU["pending"])
img(F0, hy, FW, HT, "p_r_locksmith.png", "The scanned fly tasting a drop of sugar on the key tile of a real ARC-AGI-3 puzzle, its path behind it")
box(F0, 0, FW, 2.9, "", "", "background:linear-gradient(#141920 48%,#14192000)"); txt(F0 + .8, .6, 16.8, num(3, PURM) + "See, smell and taste like a fly: it solves real puzzles", 47, LW, 700, "line-height:1"); txt(F0 + .8, 1.5, 14, f"<b style=\"color:{PURL}\">Biologically plausible:</b> a scanned fruit fly, its whole scanned brain, stereo spiking vision", 26, LW, 400, "line-height:1")
ex, ey, er = 44.75, 4.5, 2.35; EA = eye_at(); fx, fy = F0 + FW * EA[0], hy + HT * EA[1]
svg(F0, 0, FW, 12, ln((fx - F0) * 100, fy * 100 - 48, (ex - F0) * 100 - 120, (ey - er) * 100 + 28, "#fff", 4) + ln((fx - F0) * 100, fy * 100 + 48, (ex - F0) * 100 - 120, (ey + er) * 100 - 28, "#fff", 4) + f'<circle cx="{(fx - F0) * 100}" cy="{fy * 100}" r="48" fill="none" stroke="#fff" stroke-width="5"/>')
box(ex - er, ey - er, 2 * er, 2 * er, "", "", "border-radius:50%;border:.06in solid #fff;background:#8d8f92 url(build/p_r_tueye1.png) 44% 50%/6.9in auto no-repeat;box-sizing:border-box")
bx, by_, br = F0 + 2.3, 5.28, 1.72; hx, hy_ = fx - .75, fy + .10                    # its brain, beside it: one dot for each neuron of the FlyWire scan
svg(F0, 0, FW, 12, ln((hx - F0) * 100 - 30, hy_ * 100 + 14, (bx - F0) * 100 + br * 78, by_ * 100 - br * 62, "#fff", 4))
box(bx - br, by_ - br, 2 * br, 2 * br, "", "", "border-radius:50%;border:.06in solid #fff;background:#0d1022;box-sizing:border-box"); img(bx - 1.66, by_ - 1.02, 3.32, 3.32 * 540 / 1000, "ls_brain.jpg", "Every neuron of the scanned brain at its place, lit where it fired while the fly tasted sugar", "border-radius:.8in")
txt(bx - 1.95, by_ + br - .40, 3.9, "insect brain: 139,000 neurons<br><span style=\"font-weight:400\"><b style=\"color:{FIRE}\">smelling</b> and <b style=\"color:#fff3cf\">tasting</b>, live</span>", 21, LW, 700, f"text-align:center;background:{DARK};border-radius:.24in;padding:.07in 0;line-height:1.12")
txt(ex - 2.1, ey + er - .28, 4.2, "two eyes, 721 facets each", 27, LW, 700, f"text-align:center;background:{DARK};border-radius:.3in;padding:.06in 0;line-height:1.1")

y = hy + HT + .38                                                               # what the eyes report
E = D["eye"]; s = ""; YY = E["yy"]; mn, mx = min(YY), max(YY)
def spikes(l):
    v = n = 0; I = 4 * (1 - l / 255)
    for _ in range(30):
        v += (I - v) / 10
        if v >= 1: n += 1; v = 0
    return n
mxs = max(spikes(v) for e in E["lum"] for v in e); EW, EH = 285, 285; SP = .9
for e in (0, 1):
    for k in range(721):
        x, yy, v = e * 315 + 12 + E["x"][k] * EW, 14 + (YY[k] - mn) / (mx - mn) * (EH - 20), E["lum"][e][k]; r = 6.6; n = spikes(v) / mxs; c = round(30 + v * 1.75)
        tint = (.55, .78, 1) if E["pale"][k] else (.86, 1, .5); fill = "rgb({},{},{})".format(*(round(255 * (c / 255) ** .62 * q) for q in tint)) if n < SP else FIRE       # blue-reading and green-reading facets
        s += f'<path d="{"M" + "L".join(f"{x + r * math.sin(a * math.pi / 3):.1f} {yy - r * math.cos(a * math.pi / 3):.1f}" for a in range(6))}Z" fill="{fill}"/>'
    s += t(e * 315 + 12 + EW / 2, 322, ("left", "right")[e] + " eye", 22, LM, "middle")
svg(41.1, y + 1.15, 6.3, 3.3, s); txt(41.1, y, 6.4, f"Stereo spiking vision<br><span style=\"font-size:23pt;font-weight:400;white-space:nowrap\"><b style=\"color:#dbff80\">Green</b> and <b style=\"color:#8cc7ff\">blue</b> facets; dark walls make them <b style=\"color:{FIRE}\">fire</b></span>", 30, LW, 700, "line-height:1.2")
s = ""; cx, cy = 150, 150                                                       # five wall neurons around the fly, seen from above
for k, a in enumerate((-90, -45, 0, 45, 90)):
    th = math.radians(90 + a); p = E["p"][k]; on = p > .5; s += ln(cx + 34 * math.cos(th), cy - 34 * math.sin(th), cx + 104 * math.cos(th), cy - 104 * math.sin(th), FIRE if on else "#4a5563", 13 if on else 6, 'stroke-linecap="round"') + f'<circle cx="{cx + 118 * math.cos(th):.1f}" cy="{cy - 118 * math.sin(th):.1f}" r="{17 if on else 10}" fill="{FIRE if on else "#4a5563"}"/>'
s += f'<ellipse cx="{cx}" cy="{cy}" rx="17" ry="28" fill="{LM}"/>' + t(cx, 208, "five wall neurons", 22, LM, "middle"); fl_ = AN["flies"] if AN else dict(both=dict(wall_headings_per10s=1.), blind=dict(wall_headings_per10s=1.)); wv, wb = fl_["both"]["wall_headings_per10s"], fl_["blind"]["wall_headings_per10s"]; wk = 234 / wb
s += t(290, 42, "headings into a wall, per 10 s", 20, LW)
for k, (lab, v, col) in enumerate((("no wall sense", wb, "#7d8794"), ("its own eyes", wv, PURL))): y0 = 56 + k * 48; s += f'<rect x="290" y="{y0}" width="{v * wk:.1f}" height="40" rx="6" fill="{col}"/>' + t(290 + v * wk + 10, y0 + 32, f"{v:.1f}", 32, LW if k == 0 else PURL, "start", 800) + (t(302, y0 + 28, lab, 21, "#10141a", "start", 700) if k == 0 else t(290 + v * wk + 96, y0 + 29, lab, 20, LW, "start", 700))
s += t(290, 196, f"{100 * (1 - wv / wb):.0f}% fewer", 40, PURL, "start", 800)
svg(41.1, y + 4.52, 6.5, 2.2, s)

won = {f: (sum(x[3] for x in TU["level1"][f]), len(TU["level1"][f])) for f in TUF}; GRN = "#59d84a"; LF = LS["flies"]; SUG = "#ffd65c"                       # solved: the official engine accepts the level
mh = 6.95; mw = mh * LB["level"].width / LB["level"].height; mx_ = F0 + 3.55; img(mx_, y - .12, mw, mh, "p_ls_level.png", "The first level of LS20 in 3-D with the fly's recorded walk: start, key tile, open gate, goal")
for k, (u_, v_, w_, lab, al) in enumerate(((.33, .925, 1.62, "smells sugar", "left"), (.02, .305, 1.95, "tastes it: eats", "left"), (.60, .115, 2.6, "gate opens", "left"))): txt(mx_ + u_ * mw, y - .12 + v_ * mh, w_ + .5, f'<span class="n" style="background:{SUG};color:#15181d;width:1.15em;height:1.15em;line-height:1.15em;margin:0 .07in 0 0">{k + 1}</span>{lab}', 24, LW, 700, f"line-height:1.1;white-space:nowrap")
img(F0 + .8, y + .05, 2.5, 2.5, "ls20_frame.png", "The level on the official game's own screen", "image-rendering:pixelated;border:.04in solid #aab4c0"); txt(F0 + .8, y + 2.66, 2.7, f"LS20, a real<br>ARC-AGI-3 puzzle:<br>step on the <b style=\"color:#fff\">cross</b>,<br>the key turns, then<br>enter the <b style=\"color:#3fa9ff\">goal</b>.", 23, LW, 400, "line-height:1.14")
txt(F0 + .8, y + 4.68, 3.2, f"{LF['full']['solved']} of {LF['full']['runs']}", 58, GRN, 800, "line-height:.9;white-space:nowrap"); txt(F0 + .8, y + 5.46, 2.8, f"runs solved. This<br>one: <b>{LS['shown']['moves']} moves</b>{', the' if LS['shown']['moves'] == LS['best'] else ''}<br>{'fewest possible' if LS['shown']['moves'] == LS['best'] else 'best ' + str(LS['best'])}.", 23, LW, 400, "line-height:1.14")

assert not TU["pending"] and LF["full"]["solved"] >= 8 and max(LF[q]["solved"] for q in ("notaste", "nosmell")) <= 2, "the text must hold"; DIM = "#8fa0b2"; BYL = {l["id"]: l for l in LVL}; nsol = sum(l["solved"] > 0 for l in LVL)
y = 14.72; txt(F0 + .8, y, 16.8, f"Sixteen real levels, one fly: {nsol} solved, even with springs and moving tiles", 33, LW, 700, "line-height:1;white-space:nowrap"); y += .55
for k, i in enumerate(("ls20_4", "ls20_5")):                                                # the two hard ones, large
    l = BYL[i]; q = Image.open(B / f"p_lv_{i}.png"); w = 3.55; hh = w * q.height / q.width; x = F0 + .8 + k * 3.72; img(x, y, w, hh, f"p_lv_{i}.png", f"{l['name']}: the fly's walk through the level"); txt(x, y + 3.32, 3.6, f"<b style=\"color:{GRN if l['solved'] else LM}\">{l['name'].replace(' · ', ' level ')}: {l['solved']} of {l['runs']}</b><br>{'best run ' + str(l['fewest']) + ' moves, fewest ' + str(l['best']) if l['solved'] else ''}", 20, LW, 400, "line-height:1.12;white-space:nowrap")
x0 = F0 + 8.35; tw = 1.13                                                                   # all sixteen
for k, l in enumerate(LVL):
    q = Image.open(B / f"p_lv_{l['id']}.png"); c, row = k % 8, k // 8; x, yy = x0 + c * tw, y + row * 1.52; ok_ = l["solved"] > 0; box(x, yy, tw - .07, 1.45, "", "", f"background:{'#7ddc6f22' if ok_ else '#ffffff0b'};border:.022in solid {'#59d84a' if ok_ else '#ffffff14'};border-radius:.1in"); w = min(.9, .9 * q.width / q.height); h_ = w * q.height / q.width; img(round(x + (tw - .07 - w) / 2, 3), round(yy + .06 + (.9 - h_) / 2, 3), round(w, 3), round(h_, 3), f"p_lv_{l['id']}.png", l["name"], "" if ok_ else "opacity:.45;filter:saturate(.3);"); txt(x, yy + 1.02, tw - .07, f"{l['solved']} of {l['runs']}", 20, GRN if ok_ else LM, 800, "text-align:center;line-height:1.1;white-space:nowrap")
yy = y + 3.12; mean_ = lambda v: round(sum(v) / len(v)); txt(x0, yy, 9.1, f"<b>Level 1, ten runs each:</b> smell and taste <b style=\"color:{GRN}\">{LF['full']['solved']}</b>, no taste <b>{LF['notaste']['solved']}</b>, no smell <b>{LF['nosmell']['solved']}</b>, no eyes <b>{LF['blind']['solved']}</b>.<br><b>Only sugar makes its brain say eat:</b> <b style=\"color:{SUG}\">{mean_(LS['brain']['sugar'])}</b> spikes a second, smell alone <b>{mean_(LS['brain']['smell'])}</b>.", 21, LW, 400, "line-height:1.22;white-space:nowrap")
txt(F0 + .8, 19.4, 17, "Solved: the official engine accepts it. The fly follows the nearest smell, it does not plan. Ours: sugar, smells, wall neurons, memory, stop-to-eat rule.", 20, LM, 400, "line-height:1;white-space:nowrap")
txt(F0 + .8, 19.71, 17, f"Body: NeuroMechFly &nbsp;·&nbsp; Brain: FlyWire, model of Shiu 2024 &nbsp;·&nbsp; Position: simulator &nbsp;·&nbsp; LS20 levels 1 to 7, TU93 levels 1 to 9 (its guards ignored): ARC Prize", 20, LM, 400, "white-space:nowrap")

# ------------------------------------------------------------------ checked against recorded brains
box(12.65, FH, F0 - 12.65, 3.9, "", "", "background:#efebe1"); N0 = 13.0; txt(N0, FH + .2, 17, num(5, INK) + "Vision, language, action: the view holds the move, the choice holds the route", 32, INK, 700, "line-height:1;white-space:nowrap")
VL = D["vla"]; s = ""                                                            # the paper's third claim: next move from one view in words; the route on views alone; which networks line up without pairs
yy = 0
for head, rows in (("One view, in words, gives the next move", (("best guess", VL["guess"], "#8b8f96"), ("one view", VL["read"], "#2e8b57"))), ("Views alone do not give the route", (("random moves", VL["random"], "#8b8f96"), ("views alone", VL["views"], "#4a5058"), ("own choices", VL["own"], HUM)))):
    s += t(0, yy + 24, head, 22, INK, "start", 700); yy += 33
    for nm, v, col in rows: s += t(172, yy + 20, nm, 20, INK, "end") + f'<rect x="181" y="{yy}" width="{2.7 * v:.1f}" height="25" rx="4" fill="{col}"/>' + t(190 + 2.7 * v, yy + 21, f"{v:.0f}%", 23, col, "start", 800); yy += 29
    yy += 6
s += t(0, yy + 20, f"Same choices line up: error {VL['same']:.2f}, chance 0.5", 19, INK)
svg(N0, FH + .82, 5.2, 2.6, s)
KS = BRN["example"]["keys"]; ARM = ("#d9a514", "#d77aa0", "#6aa84f", MUT); arm = lambda k: 3 if k // 10 == 6 else {2: 0, 4: 1, 6: 2}[k % 10]; true = [(k % 10, -(k // 10)) for k in KS]
def track(x, y, w, xy):                                                         # 17 places, put where a system's geometry says they are
    m = max(2.3, *(max(abs(a - 4), abs(b + 4)) for a, b in xy)); k0 = w * 45 / m; at = {k: (w * 50 + (a - 4) * k0, w * 50 - (b + 4) * k0) for k, (a, b) in zip(KS, xy)}
    svg(x, y, w, w, "".join(ln(*at[k], *at[k + d], "#a39d94", 5) for k in KS for d in (1, 10) if k + d in at and (d == 10 or k // 10 == 6)) + "".join(dot(*at[k], 8.5, ARM[arm(k)], "#fff") for k in KS))
for k, (lab, xy, sc) in enumerate((("real track", true, None), ("7 rats&rsquo; cells", *[BRN["group"]["CA1"][q] for q in ("xy", "r2")]), ("our map", *[BRN["group"]["place map"][q] for q in ("xy", "r2")]), ("our habits", *[BRN["group"]["Kenyon cells"][q] for q in ("xy", "r2")]))):
    x = N0 + 5.35 + k * 1.72; track(x, FH + 1.12, 1.5, xy); col = {1: RAT, 2: PUR}.get(k, MUT)
    txt(x - .08, FH + 2.66, 1.72, f"<b>{lab}</b>" + (f'<br><span style="font-size:26pt;font-weight:800">{sc:.2f}</span>' if sc is not None else "<br>they walked it"), 21, col, 400, "text-align:center;line-height:1.12;white-space:nowrap")
txt(N0 + 5.35, FH + .82, 7, "Is our map like a rat&rsquo;s? Rebuilt from cells alone", 23, INK, 700, "line-height:1;white-space:nowrap")
x = N0 + 12.55; txt(x, FH + .86, 4, "Rat cells, read in words", 25, INK, 700, "line-height:1;white-space:nowrap")
txt(x + 3.43, FH + .92, .9, "chance", 20, MUT, 400, "line-height:1;white-space:nowrap")
for k, (a, q, c) in enumerate((("arm", "It is in the left arm.", 25), ("heading", "It moves north.", 25), ("well", "The reward is close by.", 50))):
    yy = FH + 1.25 + k * .47; v = BRN["read"]["rat"]["CA1"][a][0]; assert q in BRN["sentences"][a]
    txt(x - .06, yy, 2.84, q, 21, INK, 400, "background:#fff;border-radius:.08in;padding:.06in .08in;line-height:1.1;white-space:nowrap"); txt(x + 2.84, yy + .03, 1.2, f'{v:.0f}%', 25, RAT, 800, "line-height:1.1"); txt(x + 3.5, yy + .085, .7, f"{c}%", 20, MUT, 400, "line-height:1.1")
txt(x, FH + 2.74, 4.1, "Linear probe on 100 moments,<br>tested on unseen trips.", 20, MUT, 400, "line-height:1.1")
Q1, Q2 = (BRN["sim"][b]["systems"] for b in ("CA1", "hippocampus")); txt(N0, 23.6, 16.6, f"Likeness to hippocampus, map / habits: rats {Q1['place map']['ci'][0]:.2f} / {Q1['Kenyon cells']['ci'][0]:.2f}, patients {Q2['place map']['ci'][0]:.2f} / {Q2['Kenyon cells']['ci'][0]:.2f}; an untrained net nearly ties in rats. Shin &amp; Jadhav; Seger 2023.", 20, MUT, 400, "line-height:1;white-space:nowrap")

txt(A, 23.6, 11.7, "Behaviour: de Cothi 2022. Chart: 14 agents. Photos: TUM RGB-D, CC BY 4.0: the blocked of two views.", 20, MUT, 400, "white-space:nowrap;line-height:1")

CSS = f'''@page{{size:48in 24in;margin:0}}*{{box-sizing:border-box}}html,body{{margin:0;width:48in;height:24in;background:#f7f5f0;font-family:"Fira Sans Condensed","Fira Sans",sans-serif;color:{INK};-webkit-print-color-adjust:exact;print-color-adjust:exact;overflow:hidden}}
.b{{position:absolute;display:block}}svg text{{font-family:"Fira Sans Condensed","Fira Sans",sans-serif}}.n{{display:inline-block;color:#fff;border-radius:50%;width:1.3em;height:1.3em;line-height:1.3em;text-align:center;font-size:.82em;margin-right:.35em;font-weight:800}}'''
(P / "poster.html").write_text(f'<!doctype html><html lang="en"><meta charset="utf-8"><title>Same States, Different Choices: Human Decisions Improve Same-Goal Maze Transfer and Shape Forgetting and Vision-Language-Action Geometry</title><style>{CSS}</style><body>{"".join(html)}</body></html>')
subprocess.run(["google-chrome-stable", "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--allow-file-access-from-files", f"--print-to-pdf={P / 'poster.pdf'}", (P / "poster.html").as_uri()], check=True, capture_output=True)
subprocess.run(["pdftoppm", "-r", "100", "-png", "-singlefile", P / "poster.pdf", P / "poster"], check=True)
