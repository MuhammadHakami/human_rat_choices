"""The 15-minute talk: talk/talk.pptx, 16:9, editable, native charts, speaker notes with timing.
  python talk/build.py    needs python-pptx; reads only site/data/bio.json, poster/build and the registered map-damage record (bun talk/shots.mjs URL talk/build first)"""
import json, re, subprocess
from pathlib import Path
from PIL import Image, ImageDraw
from lxml import etree
from pptx import Presentation
from pptx.chart.data import CategoryChartData, XyChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE as CT, XL_LABEL_POSITION as LP, XL_MARKER_STYLE as MK, XL_TICK_LABEL_POSITION as TL, XL_TICK_MARK as TM
from pptx.enum.dml import MSO_THEME_COLOR as TC, MSO_LINE
from pptx.enum.shapes import MSO_SHAPE as SH
from pptx.enum.text import MSO_ANCHOR as AN, PP_ALIGN as AL
from pptx.oxml.ns import qn
from pptx.util import Inches as I, Pt
R = Path(__file__).resolve().parents[1]; T = R / "talk/build"; B = R / "poster/build"; T.mkdir(exist_ok=True)
J = lambda p: json.loads(Path(p).read_text()); BIO = J(R / "site/data/bio.json"); PO = J(B / "poster.json"); DMG = J(B / "damage.json"); LES = J(R / "data/audit/v4n_map_damage_20261216/analysis.json")
INK, WHITE, DARK, PANEL, HUM, RAT, PPO, FLY, MED, MUT = TC.TEXT_1, TC.BACKGROUND_1, TC.TEXT_2, TC.BACKGROUND_2, TC.ACCENT_1, TC.ACCENT_2, TC.ACCENT_3, TC.ACCENT_4, TC.ACCENT_5, TC.ACCENT_6
THEME = dict(dk1="15181D", lt1="FFFFFF", dk2="141920", lt2="F1F3F5", accent1="1B6CA8", accent2="C8402F", accent3="00938A", accent4="F08A12", accent5="6B4FA0", accent6="5B5F66", hlink="1B6CA8", folHlink="6B4FA0")

p = Presentation(); p.slide_width, p.slide_height = I(13.333), I(7.5)
master = p.slide_masters[0]; tp = next(r.target_part for r in master.part.rels.values() if r.reltype.endswith("/theme")); x = etree.fromstring(tp.blob); A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
x.set("name", "Three species"); sc = x.find(f".//{A}clrScheme"); sc.set("name", "Three species")
for k, v in THEME.items(): e = sc.find(A + k); [e.remove(c) for c in list(e)]; etree.SubElement(e, A + "srgbClr").set("val", v)
for f in ("majorFont", "minorFont"): x.find(f".//{A}{f}/{A}latin").set("typeface", "Arial")
tp._blob = etree.tostring(x, xml_declaration=True, encoding="UTF-8", standalone=True)
LAY = p.slide_layouts[5]; LAY.name = "Title and picture"                         # one layout: the title; everything else is the slide's own picture
for lay in [l for l in p.slide_layouts if l is not LAY]: p.slide_layouts.remove(lay)
for holder in (master, LAY):
    for s in list(holder.placeholders):
        if s.placeholder_format.type in (1, 3): s.left, s.top, s.width, s.height = I(.6), I(.38), I(12.13), I(.8)
        elif holder is LAY or s.placeholder_format.type in (13, 15, 16): s._element.getparent().remove(s._element)
        else: s.left, s.top, s.width, s.height = I(.6), I(1.4), I(12.13), I(5.4)
ts = master._element.find(qn("p:txStyles")).find(qn("p:titleStyle")).find(qn("a:lvl1pPr")); ts.set("algn", "l"); d = ts.find(qn("a:defRPr")); d.set("sz", "3600"); d.set("b", "1")
bp = next(s for s in master.placeholders if s.placeholder_format.type in (1, 3))._element.txBody.find(qn("a:bodyPr")); bp.set("lIns", "0"); bp.set("anchor", "ctr"); [bp.remove(c) for c in list(bp)]

def color(f, c): f.solid(); f.fore_color.theme_color = c
def slide(title, notes, dark=False, n=None, ncol=None):
    s = p.slides.add_slide(LAY); t = s.shapes.title; t.text_frame.text = title
    if dark: color(s.background.fill, DARK); t.text_frame.paragraphs[0].runs[0].font.color.theme_color = WHITE
    if n: t.left, t.top, t.width, t.height = I(1.35), I(.38), I(11.38), I(.8); box(s, .6, .5, .56, .56, ncol, SH.OVAL, str(n), 20, WHITE, True)
    s.notes_slide.notes_text_frame.text = notes.strip(); return s
def box(s, x, y, w, h, col, shape=SH.RECTANGLE, text=None, size=14, tc=INK, bold=False):
    b = s.shapes.add_shape(shape, I(x), I(y), I(w), I(h)); [b._element.remove(e) for e in b._element.findall(qn("p:style"))]; b.line.fill.background()
    if col is None: b.fill.background()
    else: color(b.fill, col)
    if text: f = b.text_frame; f.margin_left = f.margin_right = f.margin_top = f.margin_bottom = 0; f.vertical_anchor = AN.MIDDLE; q = f.paragraphs[0]; q.alignment = AL.CENTER; r = q.add_run(); r.text = text; r.font.size = Pt(size); r.font.bold = bold; r.font.color.theme_color = tc
    return b
def text(s, x, y, w, h, lines, size=18, col=INK, bold=False, align=AL.LEFT, anchor=AN.TOP):   # lines: str or [(text, size, color, bold), ...] one paragraph each
    b = s.shapes.add_textbox(I(x), I(y), I(w), I(h)); f = b.text_frame; f.word_wrap = True; f.margin_left = f.margin_right = f.margin_top = f.margin_bottom = 0; f.vertical_anchor = anchor
    for k, l in enumerate([lines] if isinstance(lines, str) else lines):
        l = (l, size, col, bold) if isinstance(l, str) else l; q = f.paragraphs[0] if k == 0 else f.add_paragraph(); q.alignment = align; r = q.add_run(); r.text = l[0]; r.font.size = Pt(l[1]); r.font.color.theme_color = l[2]; r.font.bold = l[3]
    return b
def big(s, x, y, w, n, unit, col, size=66, usize=18, ucol=INK): return text(s, x, y, w, size / 72 * 1.15 + .35 * (1 + unit.count("\n")), [(n, size, col, True)] + [(u, usize, ucol, False) for u in unit.split("\n")])
def pic(s, f, x, y, w=None, h=None, alt="", px=1400):
    im = Image.open(f); k = px / max(im.size); im2 = im if k >= 1 else im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS); jpg = im.mode == "RGB" and im.width > 1500; q = T / f"s_{Path(f).stem}.{'jpg' if jpg else 'png'}"
    im2.save(q, quality=92) if jpg else im2.save(q, optimize=True)
    if w and h: k = min(w / im.width, h / im.height); x, y, w, h = x + (w - im.width * k) / 2, y + (h - im.height * k) / 2, im.width * k, im.height * k
    r = s.shapes.add_picture(str(q), I(x), I(y), I(w) if w else None, I(h) if h else None); r._element.nvPicPr.cNvPr.set("descr", alt); return r
def alt(shape, s): shape._element.xpath(".//p:cNvPr")[0].set("descr", s); return shape
def style(ch, lo=None, hi=None, step=None, fmt='0"%"', val=True, size=14, tc=INK, xtitle=None):
    ch.has_legend = False; ch.has_title = False; ch.font.size = Pt(size); ch.font.color.theme_color = tc; v, c = ch.value_axis, ch.category_axis
    if lo is not None: v.minimum_scale, v.maximum_scale = lo, hi
    if step: v.major_unit = step
    v.has_major_gridlines = val; v.visible = val; v.format.line.fill.background(); v.major_tick_mark = c.major_tick_mark = TM.NONE; v.tick_labels.number_format, v.tick_labels.number_format_is_linked = fmt, False
    if val: v.major_gridlines.format.line.color.theme_color = MUT; v.major_gridlines.format.line.color.brightness = .75; v.major_gridlines.format.line.width = Pt(.75)
    c.format.line.color.theme_color = MUT; c.has_major_gridlines = False
    if xtitle: c.has_title = True; r = c.axis_title.text_frame.paragraphs[0].add_run(); r.text = xtitle; r.font.size = Pt(size); r.font.bold = False; r.font.color.theme_color = tc
def bars(s, x, y, w, h, cats, vals, cols, lo, hi, fmt='0"%"', labels=True, gap=45, size=16, tc=INK, desc="", kind=CT.COLUMN_CLUSTERED):
    d = CategoryChartData(); d.categories = cats; d.add_series("value", vals); g = s.shapes.add_chart(kind, I(x), I(y), I(w), I(h), d); ch = g.chart; style(ch, lo, hi, val=False, size=size, tc=tc); pl = ch.plots[0]; pl.gap_width = gap; se = pl.series[0]; se.invert_if_negative = False
    for k, c in enumerate(cols): q = se.points[k].format.fill; q.solid(); q.fore_color.theme_color = c if not isinstance(c, tuple) else c[0]; q.fore_color.brightness = c[1] if isinstance(c, tuple) else 0
    if labels: pl.has_data_labels = True; l = pl.data_labels; l.number_format, l.number_format_is_linked = fmt, False; l.position = LP.OUTSIDE_END; l.font.size = Pt(size + 2); l.font.bold = True; l.font.color.theme_color = tc; l.show_value = True
    alt(g, desc); return ch
def lines(s, x, y, w, h, cats, series, lo, hi, step, xtitle, desc, size=14, tc=INK):
    d = CategoryChartData(); d.categories = cats; [d.add_series(n, v) for n, v, _, _ in series]; g = s.shapes.add_chart(CT.LINE_MARKERS, I(x), I(y), I(w), I(h), d); style(g.chart, lo, hi, step, size=size, tc=tc, xtitle=xtitle)
    for se, (_, _, c, wd) in zip(g.chart.plots[0].series, series):
        se.smooth = False; se.format.line.width = Pt(wd); se.marker.style = MK.CIRCLE; se.marker.size = 9; br = c[1] if isinstance(c, tuple) else 0; c = c[0] if isinstance(c, tuple) else c
        for f in (se.format.line.color,): f.theme_color = c; f.brightness = br
        se.marker.format.fill.solid(); se.marker.format.fill.fore_color.theme_color = c; se.marker.format.fill.fore_color.brightness = br; se.marker.format.line.color.theme_color = WHITE
    alt(g, desc); return g.chart
def arrow(s, x, y, d, col, L=.5):                                                  # a fat white-edged arrow from the centre of a camera view
    a = box(s, x - L / 2, y - .15, L, .3, col, SH.RIGHT_ARROW); a.rotation = {"right": 0, "back": 90, "left": 180, "ahead": 270}[d]; dx, dy = {"right": (1, 0), "back": (0, 1), "left": (-1, 0), "ahead": (0, -1)}[d]; k = .42 if dx else .36; a.left += I(dx * k); a.top += I(dy * k); a.line.color.theme_color = WHITE; a.line.width = Pt(1.5); return a

# crops used below
Image.open(B / "r_eye.png").convert("RGB").crop((820, 520, 2020, 1720)).save(T / "eye.png"); Image.open(B / "r_eye.png").convert("RGB").save(T / "eye_wide.png")
h = Image.open(B / "r_fly1.png").convert("RGB").crop((0, 75, 5200, 3000)).resize((2600, 1462), Image.LANCZOS); a = Image.new("L", (1, 1462)); a.putdata([int(255 * min(1, max(0, (620 - y) / 260))) for y in range(1462)]); h.paste(Image.new("RGB", h.size, (20, 25, 32)), (0, 0), a.resize(h.size)); h.save(T / "hero.png")
subprocess.run(["qrencode", "-s", "20", "-m", "1", "-o", T / "qr.png", "https://muhammadhakami.github.io/human_rat_choices/"], check=True)
# ---------------------------------------------------------------- 1 title
s = slide("Same States, Different Choices", """
(0:30) Good afternoon. This fly is a body scanned from a real one, walking through a maze. I will come back to it.
The question of this talk is simple. What should a learning machine take from biology? We put people, rats and a fly on comparable navigation problems, and each one taught the machine something different.
From people, take the choices. From the rat, take the map. From the fly, take the eyes.""", dark=True)
pic(s, T / "hero.png", 0, 0, w=13.333, alt="A scanned fly walking beside a maze wall, its past path in orange", px=2600)
t = s.shapes.title; t.left, t.top, t.width, t.height = I(.6), I(.5), I(12.13), I(.95); t.text_frame.paragraphs[0].runs[0].font.size = Pt(48); s.shapes._spTree.append(t._element)
text(s, .6, 1.5, 12.1, .5, "What people, rats and a fly teach a learning machine", 24, WHITE); text(s, .6, 2.05, 12.1, .4, "Muhammad Y. Hakami · Vision4Neuro, WACV 2027", 16, WHITE)

# ---------------------------------------------------------------- 2 the fact
s = slide("People rarely step back. Rats do", """
(0:55) Start with the same mazes given to two species. Eighteen people walked them in virtual reality. Nine rats ran them in a real arena. The data are public.
Every line is a recorded path. The black stubs are places where somebody turned straight back.
Over all the mazes, people step back on 3.8 percent of their moves, rats on 14.4 percent. The two groups do not overlap: every single person steps back less than every single rat.
One caution. People were in VR and rats in a real maze, so this is a difference between two datasets, not proof of a difference between two brains.
Does that matter to a machine that learns from them?""", n=1, ncol=HUM)
for x, f, v, who, c in ((.6, "p_people", "3.8%", "18 people, in VR", HUM), (6.9, "p_rats", "14.4%", "9 rats, in the real maze", RAT)):
    pic(s, B / f"{f}.png", x + .15, 1.45, w=5.6, alt=f"Recorded paths of {who} in the same maze"); big(s, x, 5.85, 2.6, v, "", c, 60); text(s, x + 2.55, 6.02, 3.3, .8, ["of moves step back", who], 18)

# ---------------------------------------------------------------- 3 the swap
C = PO["choice"]["human"]; s = slide("Same view, different choice", """
(1:15) Here is the test behind the title. We keep a recorded picture exactly as it was and change only the move that goes with it.
On the left, the network learns the move the person actually made. On the right, it learns a random legal move from the same spot. Same views, same amount of data.
Then both go into a room they have never seen. In this example room, 22 of 30 agents that copied people arrive. With random moves it is 11 of 30. Grey paths never arrive.
So what helped was not seeing the right places. It was the decision made there.
Over sixteen unseen rooms, copying people gains 9.9 points and every room goes up. Copying rats gains 0.9, no clear gain. And if the goal moves, the human gain shrinks to two points. Copying a habit is not enough. So what does the rat have to offer?""", n=1, ncol=HUM)
for x, f, n, c, cap, mv in ((.6, "p_human", "22", HUM, "copy the person's move", [C["move"]]), (6.9, "p_legal", "11", MUT, "copy a random move", C["legal"])):
    pic(s, B / "view_human.png", x, 1.45, w=2.0, h=1.125, alt="The agent's camera view"); [arrow(s, x + 1.0, 2.01, d, c, .42) for d in mv]
    text(s, x + 2.2, 1.45, 3.6, 1.125, cap, 20, INK, True, anchor=AN.MIDDLE); pic(s, B / f"{f}.png", x + 1.3, 2.75, w=4.55, alt=f"30 agents in a new room after learning to {cap}"); big(s, x, 4.1, 1.5, n, "of 30\narrive", c, 60)
text(s, .6, 6.62, 12.1, .6, [("All 16 unseen rooms: copying people +9.9 points, copying rats +0.9 and no clear gain", 18, INK, True), ("Mazes: one example room, never seen in training. Grey paths never arrive.", 14, MUT, False)])

# ---------------------------------------------------------------- 5 the map
s = slide("Move the goal, and only the map remembers", """
(1:05) The second lesson is the rat's. The hippocampus keeps a map of places. We built a small version, modelled on that biology. It is not fitted to the rats you just saw.
Both agents first learned the old goal, the star. Then the goal moved to the ring and both learned it. Now we ask for the old one again.
On the left is PPO, the standard deep reinforcement learning method. 11 of 90 trials find the star. On the right the agent with the map: 90 of 90.
Across all rooms the map reaches the old goal 99 percent of the time and PPO 28. The new goal is 99 against 55.
The map agent learns on the spot with local rules. No backpropagation is used while it learns the goals.""", n=2, ncol=RAT)
m = PO["memory"]["familiar_trained_room"]
for x, f, n, c, who, q in ((.6, "p_ppo", "11", PPO, "PPO, standard deep RL", m[0]), (6.9, "p_goalmap", "90", RAT, "Rat-style map", m[1])):
    pic(s, B / f"{f}.png", x + .3, 1.4, w=5.3, alt=f"{who}, asked for the old goal"); big(s, x, 5.7, 1.5, n, "", c, 60); text(s, x + 1.4, 5.83, 4.5, .9, [("of 90 find the old goal", 18, INK, False), (who, 18, INK, True)]); 
text(s, .6, 6.75, 12.1, .35, f"Star: old goal. Ring: goal learned last. All trained rooms, 90 runs each: {m[0]:.0f}% against {m[1]:.0f}%.", 14, MUT)

# ---------------------------------------------------------------- 6 the parts
L = BIO["ladder"]; avg = [sum(v) / 4 for _, v in L]; s = slide("Which brain part does the work?", """
(1:15) Why does it work? We added the parts one at a time. The height is the average over four tests: new goal and old goal, in trained and in unseen rooms.
PPO: 33 percent. A habit that learns only with dopamine: 35. So a local rule alone matches backpropagation here, but does not beat it.
Add a place map that stores where reward was found. That is the jump, to 87. Add a dip in dopamine when a remembered place turns out empty, so the agent tries the next one: 96. Last, let each active cell send one single spike. Nothing is lost.
To be exact about the claim: the visual front end was trained by imitation with backpropagation and then frozen. Everything learned after that is local.""", n=2, ncol=RAT)
for k in range(5): pic(s, T / f"part{k + 1}.png", .75 + k * 2.42, 1.4, 2.1, 1.53, alt=L[k][0])
bars(s, .5, 2.95, 12.3, 3.65, ["Backpropagation\n(PPO)", "Dopamine\nhabit", "+ place\nmap", "+ dopamine\ndip", "+ one spike\nper cell"], [round(v) for v in avg], [PPO, RAT, RAT, RAT, RAT], 0, 112, size=16, gap=90, desc="Average goals reached as brain parts are added: " + ", ".join(f"{n} {v:.0f}%" for (n, _), v in zip(L, avg)))
text(s, .6, 6.72, 12.1, .4, "Goals reached, average of four tests, 90 runs per bar. The last step also had a small wall penalty in training.", 14, MUT)

# ---------------------------------------------------------------- 7 one life
F = BIO["life"]; X = F["example"]; al = F["all"]; s = slide("One life, eight goals", """
(1:15) Two goals is easy. So we let each agent live one long life in one room. The goal moves seven times, and nobody tells the agent. At the end we ask for all eight.
Top row, our circuit. Bottom row, PPO with a replay memory, a fair defence against forgetting. Colour means the agent arrives.
Over 24 lives, our circuit still reaches 81 percent of the eight goals. PPO with replay reaches 34.
One part was added for this. In pilot runs the map alone stopped finding goals far from its memories. So we added curiosity: a novelty signal that fades as a place becomes familiar. Then we wrote down the prediction and ran it.""", n=2, ncol=RAT)
for r, (a_, nm, c) in enumerate((("curious", "Brain-like\ncircuit", RAT), ("ppo_replay", "PPO with\nreplay", PPO))):
    y = 1.4 + r * 1.62; text(s, .6, y, 1.6, 1.2, [(q, 18, c, True) for q in nm.split("\n")], anchor=AN.MIDDLE)
    for g_ in range(8): xx = 2.25 + g_ * 1.32; pic(s, T / f"life{r + 1}_{g_ + 1}.png", xx, y, w=1.2, alt=f"{nm} asked for goal {g_ + 1} at the end of life: {X['success'][a_][7][g_]} of 30 arrive", px=700); text(s, xx, y + 1.22, 1.2, .26, f"{X['success'][a_][7][g_]} of 30", 14, MUT, align=AL.CENTER)
for k, (a_, c, nm) in enumerate((("curious", RAT, "of all goals, our circuit"), ("ppo_replay", PPO, "PPO with replay"))): big(s, .6, 4.75 + k * 1.0, 1.9, f"{al[a_][7][0]:.0f}%", "", c, 48); text(s, 2.4, 4.92 + k * 1.0, 2.6, .7, nm, 16)
lines(s, 5.2, 4.65, 7.6, 2.35, [str(k + 1) for k in range(8)], [("Brain-like circuit", [q[0] for q in al["curious"]], RAT, 3.5), ("PPO with replay", [q[0] for q in al["ppo_replay"]], PPO, 2.5)], 0, 100, 50, "goals learned so far; share of them still reached, 24 lives", "Share of goals so far still reached after each new goal: circuit 100 to 81 percent, PPO with replay 91 to 34 percent")
text(s, .6, 6.85, 4.5, .3, "Mazes: one life, closest to the average.", 14, MUT)

# ---------------------------------------------------------------- brains: geometry
BR = json.loads((R / "site/data/brain.json").read_text()); KS = BR["example"]["keys"]; CA = ((27, 108, 168), (125, 60, 152), (240, 138, 18), (91, 95, 102)); arm = lambda k: 3 if k // 10 == 6 else {2: 0, 4: 1, 6: 2}[k % 10]
def track(f, xy, W=900):                                                          # 17 places where a system's geometry puts them
    m = max(2.3, *(max(abs(a - 4), abs(b + 4)) for a, b in xy)); at = {k: (W / 2 + (a - 4) * W * .45 / m, W / 2 - (b + 4) * W * .45 / m) for k, (a, b) in zip(KS, xy)}; im = Image.new("RGBA", (W, W)); q = ImageDraw.Draw(im)
    for k in KS:
        for d in (1, 10):
            if k + d in at and (d == 10 or k // 10 == 6): q.line([at[k], at[k + d]], fill=(154, 160, 168, 255), width=16)
    for k in KS: x, y = at[k]; q.ellipse((x - 42, y - 42, x + 42, y + 42), fill=(255, 255, 255, 255)); q.ellipse((x - 34, y - 34, x + 34, y + 34), fill=(*CA[arm(k)], 255))
    im.save(T / f)
s = slide("Is our map like a real one? In shape, yes", """
(0:50) We borrowed the map from the rat, so we should check it against a rat. These are public recordings of hippocampal cells from seven rats running a real track with three arms.
Our agents retrace the same steps. Then we keep only one thing: how alike any two places look to the cells. From that alone we try to put the places back.
The rats' cells give the track back, at 0.85, where one is perfect. Our map gives 0.89. PPO gives half. The habit part of our own circuit gives almost nothing.
The bars show the likeness to the hippocampus itself. The map is ahead of the habits in rats, and in eleven patients too. One warning: in rats an untrained network nearly ties with the map. Looking like a brain is a check, not a proof.""", n=2, ncol=RAT)
for k, (key, lab, c) in enumerate(((None, "the real track", INK), ("CA1", "7 rats' cells", INK), ("place map", "our map", RAT), ("PPO", "PPO", PPO), ("Kenyon cells", "our habit cells", MUT))):
    g = BR["group"].get(key); x = .6 + k * 2.46; track(f"br{k}.png", g["xy"] if g else [(q % 10, -(q // 10)) for q in KS]); pic(s, T / f"br{k}.png", x, 1.4, w=2.2, alt=f"{lab}: 17 places" + (f" recovered with score {g['r2']}" if g else ""), px=900)
    text(s, x, 3.65, 2.2, .35, lab, 18, c, True, align=AL.CENTER); text(s, x, 3.98, 2.2, .5, f"{g['r2']:.2f}" if g else "they walked it", 28 if g else 18, c, bool(g), align=AL.CENTER)
for x, b, who in ((.6, "CA1", "Rats: likeness to CA1 cells"), (6.9, "hippocampus", "Patients: likeness to hippocampus")):
    Q = BR["sim"][b]["systems"]; text(s, x, 4.65, 5.8, .35, who, 18, INK, True); v = [Q[n]["ci"][0] for n in ("Kenyon cells", "PPO", "untrained", "place map")]
    ch = bars(s, x - .1, 4.95, 5.9, 1.75, ["our habit cells", "PPO", "untrained network", "our map"], [round(q, 2) for q in v], [MUT, MUT, MUT, RAT], 0, .7, fmt="0.00", size=14, gap=30, kind=CT.BAR_CLUSTERED, desc=who + ": " + ", ".join(f"{n} {q:.2f}" for n, q in zip(("habit cells", "PPO", "untrained", "map"), v))); ch.category_axis.format.line.fill.background()
text(s, .6, 6.72, 12.1, .6, ["Score: 1 is perfect, 0 is the middle of the track. Averages of 7 rats and 30 copies of each network. We built the map by hand.", "Recordings: Shin & Jadhav, DANDI 000978; Seger, Lega & Ekstrom 2023, 11 patients. Registered before the run."], 14, MUT)

# ---------------------------------------------------------------- brains: one reader
s = slide("One reader puts both minds into words", """
(0:45) Now we can ask what each one is thinking. We use one reader for both. It is a single linear map into a language model's space, the Platonic JEPA, fitted on one hundred labelled moments. The language model never saw a rat or an agent.
Here is one moment from a trip the reader never saw. The rat's cells light up on the left, and the reader turns them into sentences. This moment is typical: two of three are right.
Over seven rats, it reads the arm 61 percent of the time, where chance is 25. Our circuit is easier to read, because we see every one of its units, and only a small sample of the rat's.
We also hoped to read the rat's next turn, and to show that our circuit cannot know it. That prediction failed. It was too close to call.""", n=2, ncol=RAT)
Tm, kk = next((t_, j) for t_ in BR["trips"] for j in range(len(t_["cell"])) if sum(t_["CA1"][a][j] == t_["truth"][a][j] for a in BR["sentences"]) == 2)      # first exported moment with two of three right, the rat's average
im = Image.new("RGBA", (900, 900)); q = ImageDraw.Draw(im); at = {k: (150 + (k % 10 - 2) * 150, 150 + (k // 10 - 2) * 150) for k in KS}
for k in KS:
    for d in (1, 10):
        if k + d in at and (d == 10 or k // 10 == 6): q.line([at[k], at[k + d]], fill=tuple(int(255 - (255 - c) * .35) for c in CA[3 if k // 10 == 6 else arm(k)]) + (255,), width=70)
q.line([at[c] for c in Tm["cell"][:kk + 1]] or [at[Tm["cell"][0]]] * 2, fill=(200, 64, 47, 255), width=16, joint="curve"); x, y = at[Tm["cell"][kk]]; q.ellipse((x - 44, y - 44, x + 44, y + 44), fill=(255, 255, 255, 255)); q.ellipse((x - 34, y - 34, x + 34, y + 34), fill=(200, 64, 47, 255)); im.save(T / "br_rat.png")
text(s, .6, 1.4, 2.6, .35, "The rat, one moment", 18, INK, True); pic(s, T / "br_rat.png", .6, 1.75, w=2.5, alt="The rat's place on the track at this moment", px=900)
text(s, .6, 4.35, 2.8, .35, f"Its {BR['example']['units']} CA1 cells", 18, INK, True)
for i, v in enumerate(Tm["act"][kk]): z = .12 + v * .02; b = box(s, .78 + (i % 7) * .36 - z / 2, 4.95 + (i // 7) * .36 - z / 2, z, z, RAT if v else PANEL, SH.OVAL)
for j, (w_, who, c) in enumerate((("CA1", "The rat's cells say", RAT), ("circuit", "Our circuit says", MUT))):
    y0 = 1.4 + j * 2.6; text(s, 3.75, y0, 4, .35, who, 18, c, True)
    for i, a in enumerate(BR["sentences"]): ok = Tm[w_][a][kk] == Tm["truth"][a][kk]; box(s, 3.75, y0 + .42 + i * .66, 4.1, .55, PANEL, SH.RECTANGLE); text(s, 3.9, y0 + .42 + i * .66, 3.5, .55, BR["sentences"][a][Tm[w_][a][kk]], 18, INK, anchor=AN.MIDDLE); text(s, 7.35, y0 + .42 + i * .66, .45, .55, "✓" if ok else "✗", 20, INK if ok else RAT, True, anchor=AN.MIDDLE)
RD = BR["read"]["rat"]; d = CategoryChartData(); d.categories = ["which arm", "which way", "reward near"]; d.add_series("chance", [25, 25, 50]); d.add_series("rat cells", [round(RD["CA1"][a][0]) for a in BR["sentences"]]); d.add_series("our circuit", [round(RD["circuit"][a][0]) for a in BR["sentences"]])
text(s, 8.4, 1.4, 4.4, .35, "Read right, trips never seen", 18, INK, True); g = s.shapes.add_chart(CT.COLUMN_CLUSTERED, I(8.25), I(1.8), I(4.6), I(4.1), d); ch = g.chart; style(ch, 0, 112, val=False, size=14); pl = ch.plots[0]; pl.gap_width = 50; pl.overlap = -5; pl.has_data_labels = True; l = pl.data_labels; l.number_format, l.number_format_is_linked, l.position, l.show_value = '0"%"', False, LP.OUTSIDE_END, True; l.font.size = Pt(14); l.font.bold = True
alt(g, "Read right: arm, chance 25, rat 61, circuit 98 percent; direction 25, 52, 92; reward near or far 50, 73, 87")
for se, (cc, br) in zip(pl.series, ((MUT, .6), (RAT, 0), (MUT, 0))): se.format.fill.solid(); se.format.fill.fore_color.theme_color = cc; se.format.fill.fore_color.brightness = br
for k, (nm, cc, br) in enumerate((("chance", MUT, .6), ("rat cells", RAT, 0), ("our circuit", MUT, 0))): b = box(s, 8.5 + k * 1.4, 6.02, .16, .16, cc, SH.OVAL); b.fill.fore_color.brightness = br; text(s, 8.73 + k * 1.4, 5.96, 1.3, .3, nm, 14)
text(s, .6, 6.72, 12.1, .6, ["One linear reader, fitted on 100 labelled moments, into the text space of the Platonic JEPA (Balestriero & LeCun 2026). Seven rats.", "The patients' recordings could not be read this way. The rat's next turn: 55% against our circuit's 52%, too close to call."], 14, MUT)

# ---------------------------------------------------------------- 8 the fly
V = PO["fly"]; s = slide("See with the fly's eyes", """
(1:20) The third lesson is the body. This is NeuroMechFly, a fly built from a scan of a real animal, walking with real physics in a 3D version of an ARC-AGI-3 level.
Nobody gives it a map of the walls. Each eye has 721 facets. Spiking neurons behind the eyes report where the walls are, and its scent memory follows the wiring of a scanned fly brain.
The task is to walk to the goal. It is not solving the ARC puzzle itself.
With a strong scent trail, eyes make no difference: 55 or 56 of 69, whatever the fly knows about walls. Thin out the scent and the others drop to 46 and 45. The fly that uses its own eyes stays at 55.
That is 13 points better than being handed the wall map. This part is new since the paper.""", dark=True, n=3, ncol=FLY)
v = s.shapes.add_movie(str(T / "fly_talk.mp4"), I(.6), I(1.45), I(7.65), I(3.8), poster_frame_image=str(T / "fly_poster.png"), mime_type="video/mp4"); alt(v, "A recorded run: the fly's path through the ARC-AGI-3 level, what its eyes see, its wall neurons and its walking body")
pic(s, T / "eye.png", 8.65, 1.45, w=1.75, alt="The fly's compound eye, 721 facets"); text(s, 10.6, 1.45, 2.3, 1.75, [("721", 44, FLY, True), ("facets per eye", 18, WHITE, False)], anchor=AN.MIDDLE)
text(s, 8.65, 3.5, 4.1, .35, "Goals of 69, thin scent", 18, WHITE, True); a = V["0.15"]
ch = bars(s, 8.5, 3.85, 4.35, 2.1, ["no wall sense", "given the map", "its own eyes"], [a["blind"], a["map"], a["vision"]], [MUT, MUT, FLY], 0, 69, fmt="0", size=16, gap=35, tc=WHITE, kind=CT.BAR_CLUSTERED, desc="Goals reached of 69 with a thin scent: own eyes 55, given the wall map 46, no wall sense 45"); ch.category_axis.format.line.fill.background()
text(s, .6, 5.45, 7.6, 1.2, ["One recorded run, sped up. Star: the goal.", "23 unseen levels, 3 runs each. The task is to walk to the goal, not to solve the puzzle.", "Position comes from the simulator.", "Body: NeuroMechFly. Levels: ARC-AGI-3, ARC Prize Foundation."], 14, WHITE)

# ---------------------------------------------------------------- 9 damage
s = slide("Damage the map, and it gets lost", """
(1:05) This workshop is about biomedical discovery, so we asked what happens when such a memory is damaged.
Take the same trained agent and silence some of its map cells. Nothing is retrained. With the map intact, 90 of 90 trials arrive. With a fifth of the cells silent, 76. With two fifths, 23.
On the right is the number we started with: moves that step back. It climbs as the map is lost, and even 5 percent damage moves it. Silence the habit cells instead and it hardly changes.
So one behavioural number reads people, rats and a damaged model.
One caution. We silenced cells at random. That is not how Alzheimer's disease spreads, and no patient was tested.""", n=2, ncol=RAT)
for k, (sh, lab) in enumerate((("0", "map intact"), ("0.2", "20% silent"), ("0.4", "40% silent"))):
    x = .6 + k * 2.45; d = DMG["shares"][sh]; pic(s, B / f"p_dmg{round(float(sh) * 100)}.png", x, 1.7, w=2.3, alt=f"The same agents, {lab}: {d['ok']} of {d['n']} arrive"); big(s, x, 3.75, 2.3, str(d["ok"]), f"of {d['n']} arrive", RAT, 54); text(s, x, 5.1, 2.3, .4, lab, 18, INK, True)
at = LES["shares"]; cv = {k: [round(c[0], 1) for c in LES["curves"][k]["steps_back"]] for k in ("map", "habit")}
text(s, 8.2, 1.45, 4.6, .35, "Moves that step back", 18, INK, True); lines(s, 7.95, 1.8, 4.85, 4.3, [f"{100 * a:.0f}" for a in at], [("map cells silent", cv["map"], RAT, 3.5), ("habit cells silent", cv["habit"], MUT, 2.5)], 0, 60, 20, "% of cells silent", "Moves that step back as map cells or habit cells are silenced")
text(s, 9.1, 2.2, 2.0, .3, "map cells", 16, RAT, True); text(s, 10.6, 4.2, 2.2, .3, "habit cells", 16, MUT, True)
text(s, .6, 6.5, 12.1, .6, ["Mazes: one example room, 90 trials each. Curve: 12 agents, all test rooms. Purple squares are silent cells.", "A model only. Cells are silenced at random, which is not how disease spreads."], 14, MUT)

# ---------------------------------------------------------------- 10 medicine
s = slide("Three places this could help medicine", """
(1:10) Where could this be useful? Three places, and for each I show you the evidence we have and what is missing.
First, memory clinics. Getting lost is an early sign of Alzheimer's disease. A study this year linked path integration errors in healthy adults to faster cortical thinning a year later. Our measure, steps back, needs only a path. Next comes testing it on patients.
Second, learning from clinicians. Surgical robots already learn from demonstrations. Our swap test keeps the cases and changes the decisions, so it shows whether the machine learned from the expert or just from the cases.
Third, implants and wearables. They need to learn one patient without losing what they already know. Our circuit learns the new goal and keeps the old one, with few spikes. We have not run it on a chip and we have not measured energy.""")
for k, (h, f) in enumerate((("Memory clinics", "Next: test it in patients"), ("Learning from experts", "Next: swap clinical decisions"), ("Implants and wearables", "Next: run it on a chip"))):
    x = .6 + k * 4.18; box(s, x, 1.45, 3.77, 5.0, PANEL, SH.RECTANGLE); text(s, x + .25, 1.65, 3.4, .4, h, 20, MED, True); text(s, x + .25, 5.85, 3.4, .4, f, 16, INK, True)
d = XyChartData(); bk = BIO["back"]; db = [BIO["damage_back"][i] for i in (0, 3, 4, 5)]
for n, vs, yv in (("people", bk["human"], 3), ("rats", bk["rat"], 2), ("model", db, 1)): q = d.add_series(n); [q.add_data_point(a, yv) for a in vs]
g = s.shapes.add_chart(CT.XY_SCATTER, I(.7), I(2.75), I(3.6), I(2.45), d); ch = g.chart; ch.has_legend = False; ch.has_title = False; ch.font.size = Pt(14); ch.value_axis.minimum_scale, ch.value_axis.maximum_scale = .5, 3.5; ch.value_axis.visible = False; ch.value_axis.has_major_gridlines = False; c = ch.category_axis; c.minimum_scale, c.maximum_scale, c.major_unit = 0, 60, 20; c.has_major_gridlines = False; c.tick_labels.number_format, c.tick_labels.number_format_is_linked = '0"%"', False; alt(g, "Steps back: people below 7%, rats 9 to 25%, the model 8% intact to 46% with 40% of its map silent")
for se, cc in zip(ch.plots[0].series, (HUM, RAT, MUT)): se.format.line.fill.background(); se.marker.style = MK.CIRCLE; se.marker.size = 10; se.marker.format.fill.solid(); se.marker.format.fill.fore_color.theme_color = cc; se.marker.format.line.color.theme_color = WHITE
for yy, tt, cc, xx in ((2.95, "people", HUM, 1.65), (3.6, "rats", RAT, 2.6), (4.02, "model losing its map", MUT, 1.75)): text(s, xx, yy, 2.5, .3, tt, 14, cc, True)
text(s, .85, 2.15, 3.4, .55, "Moves that step back", 16); text(s, 5.03, 2.15, 3.4, .55, "Same case, whose decision?", 16)
for k, (mv, cc, cap) in enumerate((([C["move"]], HUM, "the expert's"), (C["legal"], MUT, "any allowed one"))):
    y = 2.65 + k * 1.33; pic(s, B / "view_human.png", 5.03, y, w=2.0, h=1.125, alt="The same camera view"); [arrow(s, 6.03, y + .56, dd, cc, .42) for dd in mv]; text(s, 7.15, y, 1.35, 1.125, cap, 16, INK, True, anchor=AN.MIDDLE)
text(s, 9.21, 2.15, 3.4, .55, "After learning a new goal", 16); mm = PO["memory"]
d = CategoryChartData(); d.categories = ["new goal", "old goal"]; d.add_series("PPO", [round(mm["moved_trained_room"][0]), round(mm["familiar_trained_room"][0])]); d.add_series("Map, one spike per cell", [round(mm["moved_trained_room"][1]), round(mm["familiar_trained_room"][1])])
g = s.shapes.add_chart(CT.COLUMN_CLUSTERED, I(9.05), I(2.6), I(3.6), I(2.6), d); ch = g.chart; style(ch, 0, 118, val=False, size=14); ch.plots[0].gap_width = 60; ch.plots[0].overlap = -8; ch.plots[0].has_data_labels = True; l = ch.plots[0].data_labels; l.number_format, l.number_format_is_linked, l.position, l.show_value = '0"%"', False, LP.OUTSIDE_END, True; l.font.size = Pt(16); l.font.bold = True; alt(g, "New goal and old goal reached: PPO 55 and 28 percent, spiking map 99 and 99 percent")
for se, cc in zip(ch.plots[0].series, (PPO, RAT)): se.format.fill.solid(); se.format.fill.fore_color.theme_color = cc
for k, (nm, cc) in enumerate((("PPO", PPO), ("spiking map", RAT))): box(s, 9.21 + k * 1.15, 5.35, .16, .16, cc, SH.OVAL); text(s, 9.45 + k * 1.15, 5.29, 1.6, .3, nm, 14)
text(s, .85, 5.4, 3.4, .3, "Kawabata 2026, Segen 2025", 14, MUT); text(s, 5.03, 5.4, 3.4, .3, "Kim 2025, surgical robot", 14, MUT)
text(s, .6, 6.65, 12.1, .4, "Candidates, not products. Not tested on patients, no diagnosis, no chip yet.", 16, INK, True)

# ---------------------------------------------------------------- 11 limits
s = slide("Where it still fails", """
(0:50) Here is where it breaks, because that is where the next work is.
Put the goal four or more cells from any place it remembers, and the map agent arrives 3 percent of the time. PPO gets 4. A memory cannot point at a place it never met. And in the long life, the later goals took longer to learn, not shorter: about 1,900 moves against 1,300. So this system keeps learning, but it does not yet learn how to learn.
The fly has the same trouble with far goals: 3 of 21 runs.
So the next agent has to go and look, not only remember, and it has to reuse what it learned before.""")
far = PO["far"]["results"]["0.35"]["episodes_solved"]["vision"]
for k, (h, n, c, cap) in enumerate((("Far from every memory", 3, RAT, "of 100 trials"), ("Beyond the scent", far, FLY, "of 21 runs, fly"))):
    x = .6 + k * 4.2; text(s, x, 1.45, 3.8, .4, h, 20, INK, True); N, nc = ((100, 10), (21, 7))[k]; sz = (.2, .36)[k]; st = (.27, .51)[k]
    for i in range(N): b = box(s, x + (i % nc) * st, 2.1 + (i // nc) * st, sz, sz, c if i < n else PANEL, SH.OVAL)
    big(s, x, 5.05, 1, str(n), "", c, 60); text(s, x + .8, 5.35, 3, .5, cap, 18)
sp_ = [v[0] for v in F["speed"]["curious"]]; e_, l_ = sum(sp_[1:4]) / 3, sum(sp_[5:8]) / 3; text(s, 9.0, 1.45, 3.9, .4, "No faster with age", 20, INK, True); bars(s, 8.85, 1.95, 3.9, 3.0, ["goals 2 to 4", "goals 6 to 8"], [round(e_, -1), round(l_, -1)], [(RAT, .5), RAT], 0, 2300, fmt="#,##0", size=16, gap=70, desc="Moves needed to learn a new goal rise from about 1,340 to 1,880"); text(s, 9.0, 5.35, 3.8, .5, "moves to learn a new goal", 18)
text(s, .6, 6.2, 12.1, .9, ["Left: goals at least four cells from any remembered place; PPO reaches 4 of 100. Rates drawn as 100 dots.", "Middle: seven layouts, three runs each. The best trained controllers solve 2 of the 7 layouts, the fly 1.", "Right: 24 lives. We tested for faster learning with age. It was slower by 545 moves, 95% interval 237 to 853."], 14, MUT)

# ---------------------------------------------------------------- 12 close
s = slide("Copy the choices, keep a map, use the senses", """
(0:50) So, three species and three lessons. Copy people's choices, not just their views. Keep a map, as the rat does, so learning something new does not erase the old. And use the senses, as the fly does, when memory runs out.
Where does this go? Today we have an agent that keeps learning through eight goals in one room. The next step is one agent with all three parts, in many rooms, learning for much longer. We want a system that keeps learning without forgetting, and then learns faster the more it knows. The first part is under way. The second we tested, and it is not there yet. Now we can measure it every time we change the circuit.
Everything is open, and it runs live in your browser. Please scan the code and try to break it. Thank you.""", dark=True)
for k, (f, n, c, h, q) in enumerate((("p_human", 1, HUM, "People: the choices", f"+{BIO['gain']['human'][0]} points in unseen rooms"), ("p_goalmap", 2, RAT, "Rat: the map", f"{m[1]:.0f}% still find the old goal"), ("eye_wide", 3, FLY, "Fly: the eyes", f"{a['vision']} of 69 goals, thin scent"))):
    x = .6 + k * 3.3; pic(s, (T if f == "eye_wide" else B) / f"{f}.png", x, 1.55, 3.0, 2.4, alt=h); box(s, x, 4.2, .42, .42, c, SH.OVAL, str(n), 16, WHITE, True); text(s, x + .55, 4.2, 2.6, .42, h, 18, WHITE, True, anchor=AN.MIDDLE); text(s, x, 4.75, 3.0, .7, q, 16, WHITE)
text(s, .6, 5.75, 9.4, .5, "Next: one agent with all three, many rooms, a longer life", 22, WHITE, True); text(s, .6, 6.3, 9.4, .7, ["Goal: a system that learns faster the more it has learned.", "We tested that. Not yet."], 16, WHITE)
box(s, 10.55, 1.55, 2.2, 2.2, WHITE); pic(s, T / "qr.png", 10.7, 1.7, w=1.9, alt="QR code to the live page"); text(s, 10.3, 3.9, 2.7, .9, ["Run it live", "muhammadhakami.github.io/ human_rat_choices"], 14, WHITE)

# ---------------------------------------------------------------- backup: sixteen rooms
s = slide("Backup: all sixteen unseen rooms", """
(Backup) One room is a story, so here are all sixteen. Each dot is one unseen room. Its height is how many points the real choices gain over random moves in the same states.
Copying people gains 9.9 points on average, with a 95 percent interval from 6.9 to 12.9, and every room goes up. Copying rats gains 0.9 points, and the interval crosses zero.
This does not say rats navigate badly. It says their moves, copied step by step, did not help this learner.
There is a limit. This holds for the goal the network was trained on. When the goal moves, the human gain shrinks to about two points.""", n=1, ncol=HUM)
for x, sp, c, who in ((.6, "human", HUM, "copying people"), (6.9, "rat", RAT, "copying rats")):
    v = sorted(BIO["rooms"][sp], reverse=True); g = BIO["gain"][sp]; big(s, x, 1.4, 2.6, f"+{g[0]}", "", c, 60); text(s, x + 2.5, 1.5, 3.4, 1, [(f"points, {who}", 18, INK, True), (f"95% interval {g[1]} to {g[2]}".replace("-", "−"), 16, MUT, False)])
    d = XyChartData(); q_ = d.add_series("points over random moves"); [q_.add_data_point(k + 1, q) for k, q in enumerate(v)]
    f = s.shapes.add_chart(CT.XY_SCATTER, I(x), I(2.5), I(5.8), I(4.0), d); ch = f.chart; style(ch, -10, 25, 5, fmt="+0;−0;0"); ch.value_axis.major_unit = 10; ch.category_axis.minimum_scale, ch.category_axis.maximum_scale = 0, 17; ch.category_axis.tick_label_position = TL.NONE; alt(f, f"Gain from {who} in each of 16 unseen rooms")
    se = ch.plots[0].series[0]; se.format.line.fill.background()
    for k, q in enumerate(v): mk = se.points[k].marker; mk.style = MK.CIRCLE; mk.size = 15; mk.format.fill.solid(); mk.format.fill.fore_color.theme_color = c; mk.format.fill.fore_color.brightness = 0 if q > 0 else .5; mk.format.line.color.theme_color = WHITE
text(s, .6, 6.65, 12, .4, "Points more goals reached than with random moves. One dot per unseen room, best to worst. Pale dots: no better.", 14, MUT)

# ---------------------------------------------------------------- backup
s = slide("Backup: every number, with its interval", """
(Backup, for questions) All intervals are 95 percent. The answer sheet has sources for the medical questions.""")
cL = LES["contrasts"] if "contrasts" in LES else {}
rows = [("Claim", "Result", "95% interval", "n"), ("Copy people over random moves, unseen rooms", "+9.9 points", "6.9 to 12.9", "16 rooms"), ("Copy rats over random moves, unseen rooms", "+0.9 points", "−2.7 to 4.4", "16 rooms"), ("Old goal kept, spiking map over PPO", "+70.8 points", "65.3 to 76.4", "90 runs"), ("New goal learned, spiking map over PPO", "+43.6 points", "36.9 to 50.3", "90 runs"), ("Own eyes over wall map, thin scent", "+13 points", "4 to 23", "23 levels"), ("Goals lost with the whole map silent", "−81.4 points", "−89.3 to −73.5", "12 agents"), ("Steps back with 5% of the map silent", "+2.6 points", "1.7 to 3.5", "12 agents")]
if "life" in BIO: c = BIO["life"]["contrasts"]["P0"]["units"]; rows.append(("All eight goals at the end of life, circuit over PPO with replay", f"{c[0]:+.1f} points".replace("-", "−"), f"{c[1]:.1f} to {c[2]:.1f}".replace("-", "−"), "24 lives"))
for lab, b, n_ in (("Likeness to rat CA1: our map over our habit cells", "CA1", "7 rats"), ("Likeness to patients' hippocampus: the same", "hippocampus", "11 patients")): c = BR["sim"][b]["systems"]["Kenyon cells"]["gap"]; rows.append((lab, f"+{c[0]:.2f}", f"{c[1]:.2f} to {c[2]:.2f}", n_))
g = s.shapes.add_table(len(rows), 4, I(.6), I(1.45), I(12.13), I(.5 * len(rows))); tb = g.table; g._element.graphic.graphicData.tbl.tblPr.find(qn("a:tableStyleId")).text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"
for j, wd in enumerate((6.6, 2.0, 2.2, 1.33)): tb.columns[j].width = I(wd)
for i, r in enumerate(rows):
    for j, v in enumerate(r): ce = tb.cell(i, j); ce.text = v; q = ce.text_frame.paragraphs[0].runs[0].font; q.size = Pt(16); q.bold = i == 0 or j == 1; q.color.theme_color = WHITE if i == 0 else INK; ce.vertical_anchor = AN.MIDDLE; ce.fill.solid(); ce.fill.fore_color.theme_color = DARK if i == 0 else (PANEL if i % 2 == 0 else WHITE)
p.core_properties.title = "Same States, Different Choices"; p.core_properties.author = "Muhammad Y. Hakami"; p.core_properties.subject = "Vision4Neuro, WACV 2027"
p.save(R / "talk/talk.pptx")
w = [len(re.findall(r"\w+", s.notes_slide.notes_text_frame.text)) for s in p.slides]; print(len(w), "slides; words per slide", w, "total", sum(w), f"= {sum(w) / 135:.1f} min at 135 words a minute")
