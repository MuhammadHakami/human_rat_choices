"""The 48 x 24 in poster: poster/poster.html -> poster/poster.pdf and poster/poster.png.  python poster/build.py   (after data.py, rollouts.mjs and scenes.py)"""
import json, math, subprocess
from pathlib import Path
from PIL import Image
P = Path(__file__).resolve().parent; B = P / "build"; D = json.loads((B / "poster.json").read_text()); LES = json.loads((P.parent / "data/audit/v4n_map_damage_20261216/analysis.json").read_text()); DMG = json.loads((B / "damage.json").read_text()); BIO = json.loads((P.parent / "site/data/bio.json").read_text()); BRN = json.loads((P.parent / "site/data/brain.json").read_text())
HUM, RAT, PPO, FLY, INK, MUT, DARK = "#1b6ca8", "#c8402f", "#00938a", "#f08a12", "#15181d", "#5b5f66", "#141920"
LW, LM = "#f3f5f7", "#aab4c0"                                                  # inks on the dark panel
for n, w in (("r_fly1", 3600), ("r_eye", 1500)): Image.open(B / f"{n}.png").convert("RGBA").resize((w, round(w * (3000 / 5200 if n == "r_fly1" else 2000 / 2400))), Image.LANCZOS).save(B / f"p_{n}.png")
for n in "people rats human legal ratbc ratlegal ppo goalmap dmg0 dmg20 dmg40".split(): (lambda im: im.crop(im.getbbox()))(Image.open(B / f"r_{n}.png").convert("RGBA")).resize((1700, 1361), Image.LANCZOS).save(B / f"p_{n}.png")
subprocess.run(["qrencode", "-t", "SVG", "-m", "0", "-l", "M", "--foreground=15181d", "--background=f7f5f000", "-o", B / "qr.svg", "https://muhammadhakami.github.io/human_rat_choices/"], check=True)
html = []; add = html.append
def box(x, y, w, h, inner, cls="", style=""): add(f'<div class="b {cls}" style="left:{x}in;top:{y}in;width:{w}in;height:{h}in;{style}">{inner}</div>')
def txt(x, y, w, s, pt, col=INK, wt=400, extra=""): add(f'<div class="b" style="left:{x}in;top:{y}in;width:{w}in;font-size:{pt}pt;color:{col};font-weight:{wt};{extra}">{s}</div>')
def img(x, y, w, h, f, alt, extra=""): add(f'<img class="b" src="build/{f}" alt="{alt}" style="left:{x}in;top:{y}in;width:{w}in;height:{h}in;{extra}">')
def svg(x, y, w, h, s): add(f'<svg class="b" style="left:{x}in;top:{y}in;width:{w}in;height:{h}in" viewBox="0 0 {w * 100:.0f} {h * 100:.0f}">{s}</svg>')      # 100 units = 1 in
def t(x, y, s, pt, col=INK, anchor="start", wt=400): return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{pt / .72:.1f}" fill="{col}" text-anchor="{anchor}" font-weight="{wt}">{s}</text>'
def ln(a, b, c, d, col, w, extra=""): return f'<line x1="{a:.1f}" y1="{b:.1f}" x2="{c:.1f}" y2="{d:.1f}" stroke="{col}" stroke-width="{w}" {extra}/>'
def dot(x, y, r, col, ring="#f7f5f0"): return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{col}" stroke="{ring}" stroke-width="2.5"/>'
def num(n, col): return f'<span class="n" style="background:{col}">{n}</span>'

# ------------------------------------------------------------------ title
txt(.9, .62, 26, "Same States, Different Choices", 121, INK, 800, "letter-spacing:-.012em;line-height:1;white-space:nowrap")
txt(.95, 2.3, 25, "Three species, three lessons for a machine: <b>copy people's choices, borrow the rat's map, see with the fly's eyes.</b>", 36, "#33383f", 400, "line-height:1.1;white-space:nowrap")
txt(.95, 3.0, 24, "Muhammad Y. Hakami &nbsp;·&nbsp; Independent Researcher", 25, MUT, 500, "line-height:1"); img(26.45, .72, 2.35, 2.35, "qr.svg", "QR code to the live page")

# ------------------------------------------------------------------ act 1: the choices, one column per species
A = .9; top = 3.72; CX = (A, A + 9.05); CW = 8.35
SP = (("human", "people", "People", "18 people,<br>in VR", HUM, "3.8%", ("human", "legal"), (22, 11)), ("rat", "rats", "Rats", "9 rats, in the<br>real maze", RAT, "14.4%", ("ratbc", "ratlegal"), (2, 2)))
txt(A, top, 18, num(1, HUM) + "Copy the choices: people help, rats don&rsquo;t", 54, INK, 700, "line-height:1")
y = top + .76; RW, RH = 5.85, 4.683
for x, (_, f, _, who, col, v, _, _) in zip(CX, SP):
    img(x + 2.35, y, RW, RH, f"p_{f}.png", f"{who}: recorded paths in the same maze")
    txt(x, y + .2, 3.2, v, 78, col, 800, "line-height:.9;letter-spacing:-.02em"); txt(x, y + 1.25, 2.2, f"of moves<br>step back", 26, INK, 400, "line-height:1.15"); txt(x, y + 3.5, 2.1, f"<b>{who}</b>", 25, INK, 400, "line-height:1.12")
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
txt(A, y, 18, "Same pictures. Copy the animal&rsquo;s move, or a random one.", 42, INK, 700, "line-height:1")
txt(A, y + .72, 17.5, "How many of 30 agents reach the goal in a new room? Grey paths never do. One example room, then all 16.", 27, INK, 400, "line-height:1")
def arrow(d, col, L=78, w=8, h=20):                                             # one outlined arrow, pointing right, turned by direction
    r = {"right": 0, "back": 90, "left": 180, "ahead": 270}[d]; k = .72 if d in ("ahead", "back") else 1
    return f'<path transform="rotate({r})" d="M14 {-w}H{L * k - h}V{-h}L{L * k + 6} 0L{L * k - h} {h}V{w}H14Z" fill="{col}" stroke="#fff" stroke-width="4" stroke-linejoin="round"/>'
y = 11.88; VW, VH = 1.95, 1.097; BW, BH = 4.05, 3.243
for x0, (sp, _, name, _, col, _, fs, ns) in zip(CX, SP):
    C = D["choice"][sp]
    for k in (0, 1):
        x = x0 + k * 4.3; img(x, y, VW, VH, f"view_{sp}.png", "the agent's camera view at one recorded state", "image-rendering:pixelated;border-radius:.06in")
        svg(x, y, VW, VH, f'<g transform="translate(97 60) scale(.62)">{"".join(arrow(d, MUT if k else col) for d in (C["legal"] if k else [C["move"]]))}</g>')
        txt(x + VW + .14, y + .12, 2.2, f"copy a<br><b>{('person', 'rat')[sp == 'rat']}&rsquo;s move</b>" if k == 0 else "copy a<br><b>random move</b>", 25, INK, 400, "line-height:1.12")
        img(x, y + 1.15, BW, BH, f"p_{fs[k]}.png", f"30 agents in a new room"); c = MUT if k else col
        txt(x, y + 3.86, 4.1, f'{ns[k]}<span style="font-size:34pt;font-weight:600"> of 30</span>', 70, c, 800, "line-height:.9;letter-spacing:-.02em")
# all sixteen rooms: gain over random moves at the same states
y = 16.62; Y = lambda v: 222 - 8.6 * v; R = D["rooms"]; G = D["gain"]
for x0, (sp, _, name, _, col, _, _, _) in zip(CX, SP):
    d = sorted((a - b for a, b in zip(R[f"{sp}_bc"], R[f"{sp}_legal_uniform"])), reverse=True); up = sum(v > 0 for v in d); g = G[sp]; s = ""; xa, xb = 400, 825
    for v in (0, 10, 20): s += ln(xa, Y(v), xb, Y(v), "#8b8f96" if v == 0 else "#ddd8cc", 3 if v == 0 else 2) + t(xa - 10, Y(v) + 9, f"{v:+d}" if v else "0", 20, MUT, "end")
    for k, v in enumerate(d): x = xa + 8 + k * 26; s += f'<rect x="{x}" y="{min(Y(0), Y(v)):.1f}" width="20" height="{max(3, abs(Y(v) - Y(0))):.1f}" rx="3" fill="{col}" fill-opacity="{1 if v > 0 else .45}"/>'
    s += t(0, 100, f"+{g[0]:.1f}", 92, col, "start", 800) + t(0, 146, "points more goals", 25, INK, "start", 700) + t(0, 180, "than random moves", 25, INK, "start", 700) + t(0, 222, f"95%: {g[1]:.1f} to {g[2]:.1f}".replace("-", "−"), 22, MUT) + t(0, 254, "a clear gain" if g[1] > 0 else "no clear gain", 22, MUT)
    s += t(xb, 34, f"better in {up} of 16 new rooms", 25, INK, "end", 700); svg(x0, y, CW, 3.0, s)
txt(A, 19.5, 17.6, "<b>The lesson is in the choice.</b> It holds for the trained goal. Move the goal and the gain shrinks to 2 points. That is what the map is for.", 23, INK, 400, "line-height:1.1")

# ------------------------------------------------------------------ act 2: the memory
M = 19.35; add(f'<div class="b" style="left:{M - .52}in;top:{top}in;width:.025in;height:16.05in;background:#d5d0c3"></div>')
txt(M, top, 10.2, num(2, RAT) + "Borrow the rat&rsquo;s map:<br>new goal in, old goal kept", 50, INK, 700, "line-height:1.12")
y = top + 1.72; RW, RH = 5.5, 4.404
for k, (f, n, who, col, cap) in enumerate((("ppo", 11, "PPO", PPO, "standard deep RL, no goal memory"), ("goalmap", 90, "Rat-style map", RAT, "modelled on the hippocampus; learns locally on a frozen visual network"))):
    yy = y + k * 4.62; img(M + 4.1, yy, RW, RH, f"p_{f}.png", f"{who} asked for the old goal"); txt(M, yy + .2, 4.2, who, 42, col, 800, "line-height:1"); txt(M, yy + .88, 3.9, cap, 24, INK, 400, "line-height:1.12")
    txt(M, yy + 2.5, 3.9, f'{n}<span style="font-size:40pt;font-weight:600"> of 90</span>', 84, col, 800, "line-height:.9;letter-spacing:-.02em"); txt(M, yy + 3.5, 3.9, "trials find the old goal", 24, INK, 400, "line-height:1.12")
svg(M, 14.5, 9.7, .5, f'<path d="{"M" + "L".join(f"{30 + (17 if i % 2 == 0 else 7) * math.sin(i * math.pi / 5):.1f} {24 - (17 if i % 2 == 0 else 7) * math.cos(i * math.pi / 5):.1f}" for i in range(10))}Z" fill="#f2b01e"/>' + t(58, 33, "old goal", 22, INK) + '<circle cx="215" cy="24" r="14" fill="none" stroke="#f2b01e" stroke-width="7"/>' + t(240, 33, "goal learned last", 22, INK) + ln(490, 24, 540, 24, MUT, 8) + t(552, 33, "never arrives", 22, INK))
y = 15.08; s = ""; x0, x1 = 190, 480; X = lambda v: x0 + (x1 - x0) * v / 100
for v in (0, 50, 100): s += ln(X(v), 60, X(v), 372, "#ddd8cc", 2) + t(X(v), 402, f"{v}%", 20, MUT, "middle")
s += t(0, 34, "Goals reached, 90 runs each", 26, INK, "start", 700)
for k, (key, a, b) in enumerate((("familiar_trained_room", "Old goal", "trained room"), ("moved_trained_room", "New goal", "trained room"), ("familiar_heldout_room", "Old goal", "unseen room"), ("moved_heldout_room", "New goal", "unseen room"))):
    yy = 94 + k * 80; p, q = D["memory"][key]; s += t(0, yy + 2, a, 24, INK, "start", 700) + t(0, yy + 32, b, 21, MUT) + ln(X(p), yy, X(q), yy, "#cfc9bb", 7) + dot(X(p), yy, 14, PPO) + dot(X(q), yy, 14, RAT) + t(X(p), yy + 40, f"{p:.0f}", 22, INK, "middle", 600) + t(X(q), yy + 40, f"{q:.0f}", 22, INK, "middle", 600)
s += t(560, 34, "Which brain part does it?", 26, INK, "start", 700)              # the ladder: mean of the same four tests, one part added at a time
for k, ((_, v), lab) in enumerate(zip(BIO["ladder"], ("PPO", "dopamine habit", "+ place map", "+ dopamine dip", "+ one spike"))):
    v = sum(v) / 4; yy = 58 + k * 57; s += t(728, yy + 30, lab, 23, INK, "end") + f'<rect x="740" y="{yy}" width="{v * 1.9:.1f}" height="42" rx="6" fill="{RAT if k else PPO}"/>' + (t(740 + v * 1.9 - 10, yy + 31, f"{v:.0f}%", 25, "#fff", "end", 700) if v > 50 else t(740 + v * 1.9 + 10, yy + 31, f"{v:.0f}%", 25, INK, "start", 700))
s += t(560, 372, "average of the four tests;", 20, MUT) + t(560, 398, "wall penalty only in the last step", 20, MUT)
svg(M, y, 9.9, 4.1, s)
L8 = BIO["life"]["all"]; txt(M, 19.2, 9.95, f'<b>One life, eight goals:</b> with curiosity <b style="color:{RAT}">{L8["curious"][7][0]:.0f}%</b> still reached, PPO with replay <b style="color:{PPO}">{L8["ppo_replay"][7][0]:.0f}%</b>.<br><b>Limits:</b> goals 4+ cells from memory, 3% (PPO 4%). No faster with age.', 23, INK, 400, "line-height:1.15")

# ------------------------------------------------------------------ what medicine can use: the same agent, its map damaged
MED = "#6b4fa0"; by = 20.1; box(0, by, 29.9, 3.9, "", "", "background:#ece7f3"); txt(A, by + .2, 12, "What medicine can use: damage the map, get lost", 38, INK, 700, "line-height:1;white-space:nowrap")
for k, (sh, lab) in enumerate((("0", "map<br>intact"), ("0.2", "20%<br>silent"), ("0.4", "40%<br>silent"))):
    x = A + k * 3.95; d = DMG["shares"][sh]; img(x + .95, by + .74, 2.9, 2.322, f"p_dmg{round(float(sh) * 100)}.png", f"the same agents, {sh} of map cells silent")
    txt(x, by + .95, 1.6, f'{d["ok"]}<span style="font-size:20pt;font-weight:600"><br>of {d["n"]}</span>', 50, RAT, 800, "line-height:.8;letter-spacing:-.02em"); txt(x, by + 2.2, 1.15, lab, 22, INK, 400, "line-height:1.08")
s = ""; X = lambda v: 60 + 330 * v; at = LES["shares"]                          # steps back against the share of cells lost, all 12 test agents
Y = lambda v: 200 - 2.5 * v
for v in (0, 30, 60): s += ln(X(0), Y(v), X(1), Y(v), "#cfc6de", 2) + t(X(0) - 8, Y(v) + 8, f"{v}%", 20, MUT, "end")
for part, col in (("habit", MUT), ("map", RAT)):
    c = LES["curves"][part]["steps_back"]; s += f'<path d="{"M" + "L".join(f"{X(v):.1f} {Y(q[2]):.1f}" for v, q in zip(at, c)) + "L" + "L".join(f"{X(v):.1f} {Y(max(0, q[1])):.1f}" for v, q in reversed(list(zip(at, c))))}Z" fill="{col}" fill-opacity=".18"/><path d="{"M" + "L".join(f"{X(v):.1f} {Y(q[0]):.1f}" for v, q in zip(at, c))}" fill="none" stroke="{col}" stroke-width="6" stroke-linejoin="round"/>' + "".join(dot(X(v), Y(q[0]), 7, col, "#ece7f3") for v, q in zip(at, c))
s += t(0, 22, "Moves that step back", 24, INK, "start", 700) + t(X(.44), Y(33), "map cells silent", 21, RAT, "start", 700) + t(X(.44), Y(13), "habit cells silent", 21, MUT, "start", 700) + "".join(t(X(v), 232, f"{100 * v:.0f}%", 20, MUT, "middle") for v in (0, .5, 1)) + t(X(.5), 257, "of cells silent, 12 agents", 20, MUT, "middle")
svg(12.95, by + .62, 4.4, 2.7, s)
def head(k, h, cap, ref): x = 17.65 + k * 4.05; txt(x, by + .24, 3.9, h, 25, MED, 700, "line-height:1.05;white-space:nowrap"); txt(x, by + .68, 3.8, cap, 21, INK, 400, "line-height:1.1;white-space:nowrap"); txt(x, by + 3.1, 3.9, ref, 20, MUT, 400, "line-height:1;white-space:nowrap"); return x
x = head(0, "Memory clinics", "One measure, steps back, for all", "Kawabata 2026, Segen 2025"); X = lambda v: 8 + 330 * v / 50; s = ln(8, 172, 340, 172, "#b9aecf", 2)
for v in (0, 20, 40): s += t(X(v), 200, f"{v}%", 20, MUT, "middle" if v else "start")
for vs, yy, col, lab, lx in ((D["back"]["human"], 22, HUM, "people", 9), (D["back"]["rat"], 78, RAT, "rats", 27)): s += "".join(f'<circle cx="{X(v):.1f}" cy="{yy}" r="9" fill="{col}" fill-opacity=".75"/>' for v in vs) + t(X(lx), yy + 9, lab, 22, col, "start", 700)
dv = [BIO["damage_back"][i] for i in (0, 3, 4, 5)]; s += ln(X(dv[0]), 142, X(dv[-1]), 142, MUT, 5) + "".join(dot(X(v), 142, 10, MUT, "#ece7f3") for v in dv) + t(X(dv[0]) + 8, 121, "model losing its map", 21, MUT, "start", 700); svg(x, by + 1.02, 3.7, 2.05, s)
x = head(1, "Learning from experts", "Same case. Whose decision?", "Kim 2025, surgical robot"); C = D["choice"]["human"]
for k, (mv, col, lab) in enumerate((([C["move"]], HUM, "the expert&rsquo;s"), (C["legal"], MUT, "any allowed"))):
    xx = x + k * 1.95; img(xx, by + 1.15, 1.8, 1.0125, "view_human.png", "the same view", "image-rendering:pixelated;border-radius:.06in"); svg(xx, by + 1.15, 1.8, 1.0125, f'<g transform="translate(90 55) scale(.56)">{"".join(arrow(d, col) for d in mv)}</g>'); txt(xx, by + 2.25, 1.85, lab, 22, col, 700, "line-height:1.1;white-space:nowrap")
x = head(2, "Implants, wearables", "Learn the new, keep the old", "Next: run it on a chip"); s = ""; Y = lambda v: 170 - 1.35 * v
for k, (key, lab) in enumerate((("moved_trained_room", "new goal"), ("familiar_trained_room", "old goal"))):
    for j, (v, col) in enumerate(zip(D["memory"][key], (PPO, RAT))): xx = k * 185 + j * 78 + 4; s += f'<rect x="{xx}" y="{Y(v):.1f}" width="70" height="{170 - Y(v):.1f}" rx="5" fill="{col}"/>' + t(xx + 35, Y(v) - 8, f"{v:.0f}%", 22, col, "middle", 700)
    s += t(k * 185 + 78, 198, lab, 21, INK, "middle")
svg(x, by + 1.02, 3.7, 2.05, s)

txt(A, by + 3.1, 12, "Purple: silent map cells. Grey: never arrives. 90 trials each, nothing retrained.", 20, INK, 400, "line-height:1;white-space:nowrap")

# ------------------------------------------------------------------ act 3: the body
F0 = 29.9; FH = 20.1; box(F0, 0, 48 - F0, FH, "", "", f"background:{DARK}"); FW = 48 - F0; HT = FW * 3000 / 5200; hy = -2.75          # the empty wall above the fly is cropped
img(F0, hy, FW, HT, "p_r_fly1.png", "The scanned fly beside a wall of the 3-D ARC-AGI-3 level")
box(F0, 0, FW, 2.9, "", "", "background:linear-gradient(#141920 48%,#14192000)"); txt(F0 + .8, .6, 16.8, num(3, FLY) + "See with the fly&rsquo;s eyes: a 3-D ARC-AGI-3 maze", 49, LW, 700, "line-height:1")
txt(F0 + .85, 1.62, 2.8, "New since the paper", 22, INK, 600, f"background:{FLY};border-radius:.2in;text-align:center;padding:.04in 0;line-height:1.15")
ex, ey, er = 44.75, 4.5, 2.35; fx, fy = F0 + FW * 0.2877, hy + HT * 0.7147
svg(F0, 0, FW, 12, ln((fx - F0) * 100, fy * 100 - 52, (ex - F0) * 100 - 120, (ey - er) * 100 + 28, "#fff", 4) + ln((fx - F0) * 100, fy * 100 + 52, (ex - F0) * 100 - 120, (ey + er) * 100 - 28, "#fff", 4) + f'<circle cx="{(fx - F0) * 100}" cy="{fy * 100}" r="52" fill="none" stroke="#fff" stroke-width="5"/>')
box(ex - er, ey - er, 2 * er, 2 * er, "", "", "border-radius:50%;border:.06in solid #fff;background:#8d8f92 url(build/p_r_eye.png) 64% 48%/6.5in auto no-repeat;box-sizing:border-box")
txt(ex - 2.1, ey + er - .28, 4.2, "721 facets per eye", 28, LW, 700, f"text-align:center;background:{DARK};border-radius:.3in;padding:.06in 0;line-height:1.1")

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
        fill = f"rgb({c},{c},{c})" if n < SP else FLY
        s += f'<path d="{"M" + "L".join(f"{x + r * math.sin(a * math.pi / 3):.1f} {yy - r * math.cos(a * math.pi / 3):.1f}" for a in range(6))}Z" fill="{fill}"/>'
    s += t(e * 315 + 12 + EW / 2, 322, ("left", "right")[e] + " eye", 22, LM, "middle")
svg(41.1, y + 1.15, 6.3, 3.3, s); txt(41.1, y, 6.4, f"What its eyes tell its brain<br><span style=\"font-size:24pt;font-weight:400\">Facets facing the dark wall <b style=\"color:{FLY}\">fire</b></span>", 30, LW, 700, "line-height:1.2")
s = ""; cx, cy = 150, 150                                                       # five wall neurons around the fly, seen from above
for k, a in enumerate((-90, -45, 0, 45, 90)):
    th = math.radians(90 + a); p = E["p"][k]; on = p > .5; s += ln(cx + 34 * math.cos(th), cy - 34 * math.sin(th), cx + 104 * math.cos(th), cy - 104 * math.sin(th), FLY if on else "#4a5563", 13 if on else 6, 'stroke-linecap="round"') + f'<circle cx="{cx + 118 * math.cos(th):.1f}" cy="{cy - 118 * math.sin(th):.1f}" r="{17 if on else 10}" fill="{FLY if on else "#4a5563"}"/>'
s += f'<ellipse cx="{cx}" cy="{cy}" rx="17" ry="28" fill="{LM}"/>' + t(300, 70, "Five wall neurons", 26, LW, "start", 700) + t(300, 106, "fire where the wall is:", 24, LW) + t(300, 142, f"{E['p'][0]:.2f} and {E['p'][1]:.2f}", 24, FLY, "start", 700); svg(41.1, y + 4.55, 6.5, 2.0, s)

mw = 9.15; mh = mw * 2265 / 3313; img(F0 + 1.75, y + .1, mw, mh, "t_arc.png", "The whole level in 3-D with the fly's recorded path")
img(F0 + .8, y + .05, 1.95, 1.95, "arc_frame.png", "The original ARC-AGI-3 frame", "image-rendering:pixelated;border:.05in solid #fff"); svg(F0 + .8, y + .05, 1.95, 1.95, '<rect x="5" y="15" width="141" height="95" fill="none" stroke="#f08a12" stroke-width="6"/>')
txt(F0 + .8, y + 2.1, 1.9, "The framed<br>part, built<br>in 3-D", 21, LW, 400, "line-height:1.14"); txt(F0 + .8, y + 5.05, 3.5, "<b>The task:</b> walk to the<br>star, not solve the<br>puzzle. Orange is the<br>fly&rsquo;s own path.", 24, LW, 400, "line-height:1.14")

y = 14.98; s = t(0, 34, "Thin the scent trail. Eyes keep it on the route.", 30, LW, "start", 700); Y = lambda v: 400 - (v - 40) * 17.5; xa, xb = 150, 560
a, b = D["fly"]["0.35"], D["fly"]["0.15"]
for k, (x, lab) in enumerate(((xa, "full scent"), (xb, "thin scent"))): s += ln(x, 95, x, 400, "#39424e", 3) + t(x + 12 * k, 436, lab, 23, LM, "end" if k else "middle")
for key, col, w in (("blind", "#7d8794", 7), ("map", "#aab4c0", 7), ("vision", FLY, 13)): s += ln(xa, Y(a[key]), xb, Y(b[key]), col, w, 'stroke-linecap="round"') + dot(xa, Y(a[key]), 12, col, DARK) + dot(xb, Y(b[key]), 15 if key == "vision" else 12, col, DARK)
s += t(xa - 26, Y(55.7) + 10, "55–56", 26, LW, "end", 700) + t(xb + 34, Y(55) + 16, f"{b['vision']} of 69", 44, FLY, "start", 800) + t(xb + 34, Y(55) + 56, "goals with its own eyes", 25, LW) + t(xb + 34, Y(46) + 2, f"{b['map']}", 28, LW, "start", 700) + t(xb + 82, Y(46) + 2, "given the wall map", 24, LM) + t(xb + 34, Y(45) + 22, f"{b['blind']}", 28, LW, "start", 700) + t(xb + 82, Y(45) + 22, "no wall sense", 24, LM)
s += t(xb + 34, 396, "Eyes beat the map by 13 points", 22, LM) + t(xb + 34, 428, "95% interval 4 to 23", 22, LM); svg(F0 + .8, y, 10.4, 4.6, s)
txt(41.1, y - .02, 6.2, "Where it fails", 30, LW, 700)
s = ""                                                                          # 21 far-goal trials
for i in range(21): s += f'<circle cx="{16 + (i % 11) * 43}" cy="{16 + (i // 11) * 43}" r="14" fill="{FLY if i < D["far"]["results"]["0.35"]["episodes_solved"]["vision"] else "none"}" stroke="{FLY if i < 3 else "#5d6875"}" stroke-width="3"/>'
svg(41.1, y + .8, 5, .9, s); txt(41.1, y + 1.7, 6.2, "<b>Far goals: 3 of 21 runs,</b> 1 of 7 levels. The best trained controllers reach 2 of 7.", 24, LW, 400, "line-height:1.16")
txt(41.1, y + 3.1, 6.3, "23 unseen levels, 3 runs each. Position comes from the simulator. Wall neurons are our model. Colours and facets are drawn for you: the fly saw dark walls.", 20, LM, 400, "line-height:1.2")

# ------------------------------------------------------------------ checked against recorded brains
box(F0, FH, FW, 3.9, "", "", "background:#fae8e2"); N0 = F0 + .8; txt(N0, FH + .2, 17, "Check it against real brains: the borrowed map holds up", 38, INK, 700, "line-height:1;white-space:nowrap")
KS = BRN["example"]["keys"]; ARM = (HUM, "#7d3c98", FLY, MUT); arm = lambda k: 3 if k // 10 == 6 else {2: 0, 4: 1, 6: 2}[k % 10]; true = [(k % 10, -(k // 10)) for k in KS]
def track(x, y, w, xy):                                                         # 17 places, put where a system's geometry says they are
    m = max(2.3, *(max(abs(a - 4), abs(b + 4)) for a, b in xy)); k0 = w * 45 / m; at = {k: (w * 50 + (a - 4) * k0, w * 50 - (b + 4) * k0) for k, (a, b) in zip(KS, xy)}
    svg(x, y, w, w, "".join(ln(*at[k], *at[k + d], "#a39d94", 5) for k in KS for d in (1, 10) if k + d in at and (d == 10 or k // 10 == 6)) + "".join(dot(*at[k], 8.5, ARM[arm(k)], "#fff") for k in KS))
for k, (lab, xy, sc) in enumerate((("real track", true, None), ("7 rats&rsquo; cells", *[BRN["group"]["CA1"][q] for q in ("xy", "r2")]), ("our map", *[BRN["group"]["place map"][q] for q in ("xy", "r2")]), ("PPO", *[BRN["group"]["PPO"][q] for q in ("xy", "r2")]), ("our habits", *[BRN["group"]["Kenyon cells"][q] for q in ("xy", "r2")]))):
    x = N0 + k * 1.78; track(x, FH + .88, 1.62, xy); col = {1: INK, 2: RAT, 3: PPO}.get(k, MUT)
    txt(x - .08, FH + 2.56, 1.78, f"<b>{lab}</b>" + (f'<br><span style="font-size:27pt;font-weight:800">{sc:.2f}</span>' if sc is not None else "<br>they walked it"), 21, col, 400, "text-align:center;line-height:1.12;white-space:nowrap")
x = N0 + 9.2; txt(x, FH + .86, 4, "Rat cells, read in words", 25, INK, 700, "line-height:1;white-space:nowrap")
for k, (a, q, c) in enumerate((("arm", "It is in the left arm.", 25), ("heading", "It moves north.", 25), ("well", "The reward is close by.", 50))):
    yy = FH + 1.25 + k * .47; v = BRN["read"]["rat"]["CA1"][a][0]; assert q in BRN["sentences"][a]
    txt(x - .06, yy, 2.84, q, 21, INK, 400, "background:#fff;border-radius:.08in;padding:.06in .08in;line-height:1.1;white-space:nowrap"); txt(x + 2.84, yy + .03, 1.2, f'{v:.0f}%', 25, RAT, 800, "line-height:1.1"); txt(x + 3.46, yy + .085, .7, f"({c})", 20, MUT, 400, "line-height:1.1")
txt(x, FH + 2.74, 4.1, "Right on unseen trips (chance).<br>Same reader as for our agents.", 20, MUT, 400, "line-height:1.1")
x = N0 + 13.55; s = t(0, 30, "Like the hippocampus?", 25, INK, "start", 700); X = lambda v: 4 + 330 * v
for k, (b, who) in enumerate((("CA1", "7 rats"), ("hippocampus", "11 patients"))):
    yy = 74 + k * 100; s += t(0, yy, who, 21, INK, "start", 700); Q = BRN["sim"][b]["systems"]
    for j, (n, lab, col) in enumerate((("place map", "map", RAT), ("Kenyon cells", "habits", "#8b8f96"))): v = Q[n]["ci"][0]; s += f'<rect x="4" y="{yy + 8 + j * 29}" width="{330 * v:.1f}" height="25" rx="4" fill="{col}"/>' + t(X(v) + 8, yy + 28 + j * 29, f"{v:.2f} {lab}", 20, INK)
svg(x, FH + .2, 3.4, 2.5, s); txt(x, FH + 2.74, 3.5, "In rats, an untrained network<br>ties with the map (0.47).", 20, MUT, 400, "line-height:1.1;white-space:nowrap")
txt(N0, FH + 3.4, 16.8, "Score: 17 places put back from similarity alone, all averaged. We built the map by hand. Shin &amp; Jadhav, Seger 2023. New since the paper.", 20, MUT, 400, "line-height:1;white-space:nowrap")

txt(A, 23.5, 28.6, "<b>Damage is in a model, not in patients; not a diagnosis.</b> New since the paper. &nbsp;·&nbsp; Vision4Neuro, WACV 2027, paper 20 &nbsp;·&nbsp; Behaviour: de Cothi et al. 2022; people in VR, rats in a real maze &nbsp;·&nbsp; Percentages: all mazes. Rooms drawn: single examples, replayed.", 20, MUT, 400, "white-space:nowrap;line-height:1")
txt(F0 + .8, 19.66, 17, "Body: NeuroMechFly &nbsp;·&nbsp; Levels: ARC-AGI-3, ARC Prize Foundation &nbsp;·&nbsp; Every path is a recorded run.", 20, LM, 400, "white-space:nowrap")

CSS = f'''@page{{size:48in 24in;margin:0}}*{{box-sizing:border-box}}html,body{{margin:0;width:48in;height:24in;background:#f7f5f0;font-family:"Fira Sans Condensed","Fira Sans",sans-serif;color:{INK};-webkit-print-color-adjust:exact;print-color-adjust:exact;overflow:hidden}}
.b{{position:absolute;display:block}}svg text{{font-family:"Fira Sans Condensed","Fira Sans",sans-serif}}.n{{display:inline-block;color:#fff;border-radius:50%;width:1.3em;height:1.3em;line-height:1.3em;text-align:center;font-size:.82em;margin-right:.35em;font-weight:800}}'''
(P / "poster.html").write_text(f'<!doctype html><html lang="en"><meta charset="utf-8"><title>Same States, Different Choices: poster</title><style>{CSS}</style><body>{"".join(html)}</body></html>')
subprocess.run(["google-chrome-stable", "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--allow-file-access-from-files", f"--print-to-pdf={P / 'poster.pdf'}", (P / "poster.html").as_uri()], check=True, capture_output=True)
subprocess.run(["pdftoppm", "-r", "100", "-png", "-singlefile", P / "poster.pdf", P / "poster"], check=True)
