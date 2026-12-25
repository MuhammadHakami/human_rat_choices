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
from rows import rows as table
R = Path(__file__).resolve().parents[1]; T = R / "talk/build"; B = R / "poster/build"; T.mkdir(exist_ok=True)
J = lambda p: json.loads(Path(p).read_text()); BIO = J(R / "site/data/bio.json"); PO = J(B / "poster.json"); DMG = J(B / "damage.json"); LES = J(R / "data/audit/v4n_map_damage_20261216/analysis.json")
INK, WHITE, DARK, PANEL, HUM, RAT, PPO, FLY, MED, MUT = TC.TEXT_1, TC.BACKGROUND_1, TC.TEXT_2, TC.BACKGROUND_2, TC.ACCENT_1, TC.ACCENT_2, TC.ACCENT_3, TC.ACCENT_4, TC.ACCENT_5, TC.ACCENT_6
THEME = dict(dk1="15181D", lt1="FFFFFF", dk2="141920", lt2="F1F3F5", accent1="1B6CA8", accent2="C8402F", accent3="00938A", accent4="8E44B8", accent5="6B4FA0", accent6="5B5F66", hlink="1B6CA8", folHlink="6B4FA0")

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
_e = Image.open(B / "r_tueye1.png").convert("RGB").resize((2400, 2000), Image.LANCZOS); _e.crop((460, 330, 1760, 1630)).save(T / "eye.png"); _e.save(T / "eye_wide.png")
h = Image.open(B / "r_tufly1.png").convert("RGB").resize((2600, 1500), Image.LANCZOS).crop((0, 38, 2600, 1500)); a = Image.new("L", (1, 1462)); a.putdata([int(255 * min(1, max(0, (620 - y) / 260))) for y in range(1462)]); h.paste(Image.new("RGB", h.size, (20, 25, 32)), (0, 0), a.resize(h.size)); h.save(T / "hero.png")
subprocess.run(["qrencode", "-s", "20", "-m", "1", "-o", T / "qr.png", "https://muhammadhakami.github.io/human_rat_choices/"], check=True)
# ---------------------------------------------------------------- 1 title
s = slide("Same States, Different Choices", """
(0:30) Good afternoon. This fly is a body scanned from a real one, walking through a maze. I will come back to it.
The question of this talk is simple. What should a learning machine take from biology? We put people, rats and a fly on comparable navigation problems, and each one taught the machine something different.
From people, take the choices. From the rat, take the map. From the fly, take the eyes.""", dark=True)
pic(s, T / "hero.png", 0, 0, w=13.333, alt="A scanned fly walking down a marble corridor of a maze", px=2600)
t = s.shapes.title; t.left, t.top, t.width, t.height = I(.6), I(.5), I(12.13), I(.95); t.text_frame.paragraphs[0].runs[0].font.size = Pt(48); s.shapes._spTree.append(t._element)
text(s, .6, 1.4, 12.1, .4, "Human Decisions Improve Same-Goal Maze Transfer and Shape Forgetting and Vision–Language–Action Geometry", 15, WHITE, True); text(s, .6, 1.75, 12.1, .4, "What people, rats and a fly teach a learning machine", 18, WHITE); text(s, .6, 2.15, 12.1, .4, "Muhammad Y. Hakami · Elm · Vision4Neuro, WACV 2027", 16, WHITE)

# ---------------------------------------------------------------- 2 the fact
s = slide("People rarely step back. Rats do", """
(0:50) Start with the same mazes given to two species. Eighteen people walked them in virtual reality. Nine rats ran them in a real arena. The data are public.
Every line is a recorded path. The black stubs are places where somebody turned straight back.
Over all the mazes, people step back on 3.8 percent of their moves, rats on 14.4 percent. Every single person steps back less than every single rat.
One caution. People were in VR and rats in a real maze, so this is a difference between two datasets, not proof of a difference between two brains.
Does that matter to a machine that learns from them?""", n=1, ncol=HUM)
for x, f, v, who, c in ((.6, "p_people", "3.8%", "18 people, in VR", HUM), (6.9, "p_rats", "14.4%", "9 rats, in the real maze", RAT)):
    pic(s, B / f"{f}.png", x + .15, 1.45, w=5.6, alt=f"Recorded paths of {who} in the same maze"); big(s, x, 5.85, 2.6, v, "", c, 60); text(s, x + 2.55, 6.02, 3.3, .8, ["of moves step back", who], 18)

# ---------------------------------------------------------------- 3 the swap
C = PO["choice"]["human"]; s = slide("Same view, different choice", """
(1:05) Here is the test behind the title. We keep each recorded picture and change only the move that goes with it.
On the left, the network learns the move the person made. On the right, a random legal move from the same spot. Same views, same amount of data.
Then both go into a room they have never seen. In this one, 22 of 30 agents that copied people arrive. With random moves, 11 of 30.
So what helped was not seeing the right places. It was the decision made there.
Over sixteen unseen rooms, copying people gains 9.9 points and every room goes up. Copying rats gains 0.9, no clear gain. And if the goal moves, the human gain shrinks to two points. Copying a habit is not enough. So what does the rat have to offer?""", n=1, ncol=HUM)
for x, f, n, c, cap, mv in ((.6, "p_human", "22", HUM, "copy the person's move", [C["move"]]), (6.9, "p_legal", "11", MUT, "copy a random move", C["legal"])):
    pic(s, B / "view_human.png", x, 1.45, w=2.0, h=1.125, alt="The agent's camera view"); [arrow(s, x + 1.0, 2.01, d, c, .42) for d in mv]
    text(s, x + 2.2, 1.45, 3.6, 1.125, cap, 20, INK, True, anchor=AN.MIDDLE); pic(s, B / f"{f}.png", x + 1.3, 2.75, w=4.55, alt=f"30 agents in a new room after learning to {cap}"); big(s, x, 4.1, 1.5, n, "of 30\narrive", c, 60)
text(s, .6, 6.62, 12.1, .6, [("All 16 unseen rooms: copying people +9.9 points, copying rats +0.9 and no clear gain", 18, INK, True), ("Mazes: one example room, never seen in training. Grey paths never arrive.", 14, MUT, False)])

# ---------------------------------------------------------------- 5 the map
s = slide("Move the goal, and only the map remembers", """
(1:00) The second lesson is the rat's. The hippocampus keeps a map of places. We built a small version, modelled on that biology. It is not fitted to the rats you just saw.
Both agents learned the old goal, the star. Then the goal moved to the ring. Now we ask for the old one again.
On the left is PPO, standard deep reinforcement learning: 11 of 90 trials find the star. On the right, the agent with the map: 90 of 90.
Across all rooms the map reaches the old goal 99 percent of the time and PPO 28. The choices matter here too: raised on people's choices, PPO keeps 32 percent of the old goal, on random moves 19. The new goal is 99 against 55.
The map agent learns on the spot with local rules. No backpropagation is used while it learns the goals.""", n=2, ncol=RAT)
m = PO["memory"]["familiar_trained_room"]
for x, f, n, c, who, q in ((.6, "p_ppo", "11", PPO, "PPO, standard deep RL", m[0]), (6.9, "p_goalmap", "90", FLY, "Biologically plausible: insect cells, rat-style map", m[1])):
    pic(s, B / f"{f}.png", x + .3, 1.4, w=5.3, alt=f"{who}, asked for the old goal"); big(s, x, 5.7, 1.5, n, "", c, 60); text(s, x + 1.4, 5.83, 4.5, .9, [("of 90 find the old goal", 18, INK, False), (who, 18, INK, True)]); 
text(s, .6, 6.75, 12.1, .35, f"Star: old goal. Ring: goal learned last. All trained rooms, 90 runs each: {m[0]:.0f}% against {m[1]:.0f}%.", 14, MUT)

# ---------------------------------------------------------------- 6 the parts
L = BIO["ladder"]; avg = [sum(v) / 4 for _, v in L]; s = slide("Which brain part does the work?", """
(0:55) Why does it work? We added the parts one at a time. The height is the average over four tests: new goal and old goal, in trained and in unseen rooms.
PPO: 33 percent. A habit that learns only with dopamine: 35. So a local rule alone matches backpropagation here, but does not beat it.
Add a place map that stores where reward was found. That is the jump, to 87. Add a dip in dopamine when a remembered place turns out empty, so the agent tries the next one: 96. Last, let each active cell send one single spike. Nothing is lost; that bar also had a small wall penalty in training.
To be exact about the claim: the visual front end was trained by imitation with backpropagation and then frozen. Everything learned after that is local.""", n=2, ncol=RAT)
for k in range(5): pic(s, T / f"part{k + 1}.png", .75 + k * 2.42, 1.4, 2.1, 1.53, alt=L[k][0])
bars(s, .5, 2.95, 12.3, 3.65, ["Backpropagation\n(PPO)", "Dopamine\nhabit", "+ place\nmap", "+ dopamine\ndip", "+ one spike\nper cell"], [round(v) for v in avg], [PPO, FLY, FLY, FLY, FLY], 0, 112, size=16, gap=90, desc="Average goals reached as brain parts are added: " + ", ".join(f"{n} {v:.0f}%" for (n, _), v in zip(L, avg)))
text(s, .6, 6.72, 12.1, .4, "Goals reached, average of four tests, 90 runs per bar. The last step also had a small wall penalty in training.", 14, MUT)

# ---------------------------------------------------------------- 7 one life
F = BIO["life"]; X = F["example"]; al = F["all"]; s = slide("One life, eight goals", """
(0:45) Two goals is easy. So we let each agent live one long life in one room. The goal moves seven times, and nobody tells the agent. At the end we ask for all eight.
Top row, our circuit. Bottom row, PPO with a replay memory, a fair defence against forgetting. Colour means the agent arrives.
Over 24 lives, our circuit still reaches 81 percent of the eight goals. PPO with replay reaches 34.
One part was added for this. In pilot runs the map alone missed goals away from its memories. So we added curiosity: a novelty signal that fades as a place becomes familiar.
The map has a blind spot, though. It cannot see what blocks the way. The third animal can.""", n=2, ncol=RAT)
for r, (a_, nm, c) in enumerate((("curious", "Brain-like\ncircuit", FLY), ("ppo_replay", "PPO with\nreplay", PPO))):
    y = 1.4 + r * 1.62; text(s, .6, y, 1.6, 1.2, [(q, 18, c, True) for q in nm.split("\n")], anchor=AN.MIDDLE)
    for g_ in range(8): xx = 2.25 + g_ * 1.32; pic(s, T / f"life{r + 1}_{g_ + 1}.png", xx, y, w=1.2, alt=f"{nm} asked for goal {g_ + 1} at the end of life: {X['success'][a_][7][g_]} of 30 arrive", px=700); text(s, xx, y + 1.22, 1.2, .26, f"{X['success'][a_][7][g_]} of 30", 14, MUT, align=AL.CENTER)
for k, (a_, c, nm) in enumerate((("curious", FLY, "of all goals, our circuit"), ("ppo_replay", PPO, "PPO with replay"))): big(s, .6, 4.75 + k * 1.0, 1.9, f"{al[a_][7][0]:.0f}%", "", c, 48); text(s, 2.4, 4.92 + k * 1.0, 2.6, .7, nm, 16)
lines(s, 5.2, 4.65, 7.6, 2.35, [str(k + 1) for k in range(8)], [("Brain-like circuit", [q[0] for q in al["curious"]], FLY, 3.5), ("PPO with replay", [q[0] for q in al["ppo_replay"]], PPO, 2.5)], 0, 100, 50, "goals learned so far; share of them still reached, 24 lives", "Share of goals so far still reached after each new goal: circuit 100 to 81 percent, PPO with replay 91 to 34 percent")
text(s, .6, 6.85, 4.5, .3, "Mazes: one life, closest to the average.", 14, MUT)

# ---------------------------------------------------------------- 8 the fly
TU = PO["tu93"]; AN_ = TU["analysis"]; assert AN_ and not TU["pending"]; wv, wb = AN_["flies"]["both"]["wall_headings_per10s"], AN_["flies"]["blind"]["wall_headings_per10s"]; L1 = {f: sum(q[3] for q in v) for f, v in TU["level1"].items()}; assert L1["alone"] == L1["naive"] == 0 and L1["fearoff"] == 3; s = slide("The fly solves a real level", """
(1:10) The third lesson is the eyes. This is a real level of ARC-AGI-3: walk through a maze from blue to green. We built it in 3D. The body was scanned from a real fly, and so was the brain part that scores each smell. The legs obey real physics.
Orange facets fire, because something dark is close. Five wall neurons turn the fly away. It heads into a wall WV times every ten seconds, against WB without eyes.
Beside it, the official game plays the same moves, and says solved, in SHOWN moves. All three runs solve it.
One thing had to change: this brain avoids a second smell in the maze. With that fear on, it never gets out. With its learned smells erased, it never gets out either.
Ours, not from the scan: the smell at the exit, the wall neurons, and switching the fear off. The simulator tells it where it is. Later levels add moving guards. Those are not solved.""".replace("WV", f"{wv:.1f}").replace("WB", f"{wb:.1f}").replace("SHOWN", str(TU["shown"])), dark=True, n=3, ncol=FLY)
v = s.shapes.add_movie(str(T / "pack_fly.mp4"), I(.6), I(1.45), I(7.65), I(4.3), poster_frame_image=str(T / "film_fly.png"), mime_type="video/mp4"); alt(v, "The scanned fly walks through level 1 of TU93; the official game plays the same moves and reports the level solved; its eyes and wall neurons in step")
pic(s, T / "eye.png", 8.65, 1.45, w=1.75, alt="The fly's compound eye, 721 facets"); text(s, 10.6, 1.45, 2.3, 1.75, [("721", 44, FLY, True), ("facets per eye", 18, WHITE, False)], anchor=AN.MIDDLE)
text(s, 8.65, 3.4, 4.1, .6, [("3 of 3 runs solved, fear off", 18, WHITE, True), ("Headings into a wall, every 10 seconds, 9 mazes", 14, WHITE, False)])
ch = bars(s, 8.5, 4.0, 4.35, 1.95, ["its own eyes", "no wall sense"], [round(wv, 1), round(wb, 1)], [FLY, MUT], 0, round(wb * 1.2 + .5), fmt="0.0", size=16, gap=35, tc=WHITE, kind=CT.BAR_CLUSTERED, desc=f"Headings into a wall every 10 seconds: no wall sense {wb:.1f}, own eyes {wv:.1f}"); ch.category_axis.format.line.fill.background()
text(s, .6, 5.95, 12.1, 1.2, ["Solved: the body stands on the exit, and the official engine accepts the walk within its 50 moves. As scanned, with fear: 0 of 3. Learning erased: 0 of 3.", "Ours: the smell at the exit, the wall neurons, the fear switched off. Position comes from the simulator. Later levels add moving guards: not solved.", "Body: NeuroMechFly. Brain: FlyWire. Level 1 of TU93: ARC-AGI-3, ARC Prize Foundation."], 14, WHITE)

# ---------------------------------------------------------------- the locksmith: smell and taste
LK = json.loads((T.parents[1] / "site/data/fly/ls20.json").read_text()); LF = LK["flies"]; NS = sum(l["solved"] > 0 for l in json.loads((T.parents[1] / "site/data/levels/levels.json").read_text())["levels"]); assert NS == 5 and LF["full"]["solved"] == 10 and LF["notaste"]["solved"] == LF["nosmell"]["solved"] == 0 and LK["shown"]["moves"] == LK["best"], "the notes say so"; s = slide("It smells and tastes its way through a puzzle", """
(0:50) And this one is a puzzle. Another real ARC-AGI-3 game: first step on the tile that turns the key, only then does the goal open.
We put sugar on both, and now the whole scanned brain runs live, 139 thousand neurons. It smells the sugar. It tastes it, and taste reaches the motor neuron that pushes out its mouth, so it stops and eats. The gate opens, a new smell comes out, and it is solved in thirteen moves. No solution is shorter.
Ten of ten with smell and taste. None without taste, none without smell, nine without eyes. Shuffle the brain's wiring, and sugar does nothing.
The sugar, the wall neurons and a short smell memory are ours, and this is level one. On all sixteen levels of the two games the same fly solves five; it follows the nearest smell and does not plan.""", dark=True, n=3, ncol=FLY)
v = s.shapes.add_movie(str(T / "pack_lock.mp4"), I(.6), I(1.45), I(7.65), I(4.3), poster_frame_image=str(T / "film_lock.png"), mime_type="video/mp4"); alt(v, "The scanned fly solves the first level of LS20 in 3-D while its whole scanned brain lights up neuron by neuron and the official game plays the same moves")
text(s, 8.65, 1.45, 4.1, .4, "Puzzle solved, runs of 10", 18, WHITE, True); ch = bars(s, 8.5, 1.85, 4.35, 2.1, ["no eyes", "no smell", "no taste", "smell and taste"], [LF[q]["solved"] for q in ("blind", "nosmell", "notaste", "full")], [MUT, MUT, MUT, FLY], 0, 12, fmt="0", size=16, gap=35, tc=WHITE, kind=CT.BAR_CLUSTERED, desc="Runs solved out of 10: smell and taste 10, no taste 0, no smell 0, no eyes 9"); ch.category_axis.format.line.fill.background()
mv_ = lambda k: round(sum(LK["brain"][k]) / len(LK["brain"][k])); text(s, 8.65, 4.0, 4.1, .4, "Its feeding neuron, spikes/s", 18, WHITE, True); ch = bars(s, 8.5, 4.35, 4.35, 1.55, ["sugar, wiring shuffled", "smell alone", "sugar"], [mv_("sugar, wiring shuffled"), mv_("smell"), mv_("sugar")], [MUT, MUT, FLY], 0, 90, fmt="0", size=14, gap=35, tc=WHITE, kind=CT.BAR_CLUSTERED, desc=f"Spikes a second of the feeding motor neuron: sugar {mv_('sugar')}, smell alone 0, sugar with the brain's wiring shuffled 0"); ch.category_axis.format.line.fill.background()
text(s, .6, 5.95, 12.1, 1.2, [f"Solved: the official engine accepts the level. This is level 1; of all sixteen levels of LS20 and TU93 the same fly solves {NS}.", "Ours: the sugar and its smell, the wall neurons, a 0.9 s smell memory, standing still while that neuron fires. Position: simulator.", "Body: NeuroMechFly. Brain: FlyWire, with the published model of Shiu et al. 2024. LS20: ARC-AGI-3, ARC Prize Foundation."], 14, WHITE)

# ---------------------------------------------------------------- vision, language, action
VL, KP = PO["vla"], PO["keep"]
s = slide("The view holds the move, not the route", """
(0:50) That is the third part of the title: vision, language, action.
Describe one view in words and ask for the next move. Right 75 percent of the time, where the best guess gives 47. So the view holds the move.
Let an agent walk on that alone, and it finds the goal like random moves do, 13 percent. On its own choices, 45.
And two networks trained on the same people's choices line up without being told what matches. A view and a move do not.
So the view holds the move, and the choice holds the route. That is why it needs both, eyes and a map.""")
for k, (h, cats, vals, cols, hi, fmt, cap, desc) in enumerate((("One view, in words", ["best guess", "the view"], [round(VL["guess"]), round(VL["read"])], [MUT, HUM], 105, '0"%"', "next move right, unseen rooms", "Next move right: best guess 47 percent, one view in words 75 percent"),
        ("Walking on views alone", ["random moves", "views alone", "its own choices"], [round(VL["random"]), round(VL["views"]), round(VL["own"])], [MUT, DARK, HUM], 60, '0"%"', "goal reached, the same rooms", "Goal reached: random moves 13, views alone 13, own choices 45 percent"),
        ("Two networks, no pairs given", ["view, move", "people, rats", "people twice"], [round(VL["view_act"], 2), round(VL["rats"], 2), round(VL["same"], 2)], [MUT, RAT, HUM], .75, "0.00", "mismatch when lined up, chance 0.5", "Mismatch: view and move 0.50, people and rat networks 0.59, two people networks 0.06"))):
    x = .6 + k * 4.15; text(s, x, 1.45, 3.9, .4, h, 20, INK, True); bars(s, x - .1, 1.95, 3.9, 3.35, cats, vals, cols, 0, hi, fmt=fmt, size=14, gap=50, desc=desc); text(s, x, 5.4, 3.9, .4, cap, 16)
text(s, .6, 6.25, 12.1, .7, ["Averages over networks trained on people, rats, random legal moves and from scratch (left); networks trained on people (middle). From the paper, Sec. 3.4."], 14, MUT)

# ---------------------------------------------------------------- brains: geometry
BR = json.loads((R / "site/data/brain.json").read_text()); KS = BR["example"]["keys"]; CA = ((217, 165, 20), (215, 122, 160), (106, 168, 79), (91, 95, 102)); arm = lambda k: 3 if k // 10 == 6 else {2: 0, 4: 1, 6: 2}[k % 10]
def track(f, xy, W=900):                                                          # 17 places where a system's geometry puts them
    m = max(2.3, *(max(abs(a - 4), abs(b + 4)) for a, b in xy)); at = {k: (W / 2 + (a - 4) * W * .45 / m, W / 2 - (b + 4) * W * .45 / m) for k, (a, b) in zip(KS, xy)}; im = Image.new("RGBA", (W, W)); q = ImageDraw.Draw(im)
    for k in KS:
        for d in (1, 10):
            if k + d in at and (d == 10 or k // 10 == 6): q.line([at[k], at[k + d]], fill=(154, 160, 168, 255), width=16)
    for k in KS: x, y = at[k]; q.ellipse((x - 42, y - 42, x + 42, y + 42), fill=(255, 255, 255, 255)); q.ellipse((x - 34, y - 34, x + 34, y + 34), fill=(*CA[arm(k)], 255))
    im.save(T / f)
s = slide("Is our map like a real one? In shape, yes", """
(1:00) Three lessons. Now, is the borrowed map anything like a real one? We borrowed it from the rat, so we check it against a rat. These are public recordings of hippocampal cells from seven rats running a real track with three arms.
Our agents retrace the same steps. Then we keep only one thing: how alike any two places look to the cells. From that alone we try to put the places back.
The rats' cells give the track back, at 0.85, where one is perfect. Our map gives 0.89. PPO gives half. The habit part of our own circuit gives almost nothing.
The bars show the likeness to the hippocampus itself. The map is ahead of the habits in rats, and in eleven patients too. One warning: in rats an untrained network nearly ties with the map. Looking like a brain is a check, not a proof.""", n=2, ncol=RAT)
for k, (key, lab, c) in enumerate(((None, "the real track", INK), ("CA1", "7 rats' cells", RAT), ("place map", "our map", FLY), ("PPO", "PPO", PPO), ("Kenyon cells", "our habit cells", MUT))):
    g = BR["group"].get(key); x = .6 + k * 2.46; track(f"br{k}.png", g["xy"] if g else [(q % 10, -(q // 10)) for q in KS]); pic(s, T / f"br{k}.png", x, 1.4, w=2.2, alt=f"{lab}: 17 places" + (f" recovered with score {g['r2']}" if g else ""), px=900)
    text(s, x, 3.65, 2.2, .35, lab, 18, c, True, align=AL.CENTER); text(s, x, 3.98, 2.2, .5, f"{g['r2']:.2f}" if g else "they walked it", 28 if g else 18, c, bool(g), align=AL.CENTER)
for x, b, who in ((.6, "CA1", "Rats: likeness to CA1 cells"), (6.9, "hippocampus", "Patients: likeness to hippocampus")):
    Q = BR["sim"][b]["systems"]; text(s, x, 4.65, 5.8, .35, who, 18, INK, True); v = [Q[n]["ci"][0] for n in ("Kenyon cells", "untrained", "place map")]
    ch = bars(s, x - .1, 4.95, 5.9, 1.75, ["our habit cells", "untrained network", "our map"], [round(q, 2) for q in v], [MUT, MUT, FLY], 0, .7, fmt="0.00", size=14, gap=30, kind=CT.BAR_CLUSTERED, desc=who + ": " + ", ".join(f"{n} {q:.2f}" for n, q in zip(("habit cells", "untrained", "map"), v))); ch.category_axis.format.line.fill.background()
text(s, .6, 6.72, 12.1, .6, ["Score: 1 is perfect, 0 is the middle of the track. Averages of 7 rats and 30 copies of each network. We built the map by hand.", "Recordings: Shin & Jadhav, DANDI 000978; Seger, Lega & Ekstrom 2023, 11 patients. Registered before the run."], 14, MUT)

# ---------------------------------------------------------------- brains: one reader
s = slide("One reader puts both minds into words", """
(1:00) Now we can ask what each one is thinking. We use one reader for both. It is one linear map into the text space of the Platonic JEPA, fitted on one hundred labelled moments.
Here is one moment from a trip the reader never saw. The rat's cells light up on the left, and the reader turns them into sentences. This moment is typical: two of three are right.
Over seven rats, it reads the arm 61 percent of the time, where chance is 25. Our circuit is easier to read, because we see every one of its units, and only a small sample of the rat's.
We also tried to read the rat's next turn. That failed.""", n=2, ncol=RAT)
Tm, kk = next((t_, j) for t_ in BR["trips"] for j in range(len(t_["cell"])) if sum(t_["CA1"][a][j] == t_["truth"][a][j] for a in BR["sentences"]) == 2)      # first exported moment with two of three right, the rat's average
im = Image.new("RGBA", (900, 900)); q = ImageDraw.Draw(im); at = {k: (150 + (k % 10 - 2) * 150, 150 + (k // 10 - 2) * 150) for k in KS}
for k in KS:
    for d in (1, 10):
        if k + d in at and (d == 10 or k // 10 == 6): q.line([at[k], at[k + d]], fill=tuple(int(255 - (255 - c) * .35) for c in CA[3 if k // 10 == 6 else arm(k)]) + (255,), width=70)
q.line([at[c] for c in Tm["cell"][:kk + 1]] or [at[Tm["cell"][0]]] * 2, fill=(200, 64, 47, 255), width=16, joint="curve"); x, y = at[Tm["cell"][kk]]; q.ellipse((x - 44, y - 44, x + 44, y + 44), fill=(255, 255, 255, 255)); q.ellipse((x - 34, y - 34, x + 34, y + 34), fill=(200, 64, 47, 255)); im.save(T / "br_rat.png")
text(s, .6, 1.4, 2.6, .35, "The rat, one moment", 18, INK, True); pic(s, T / "br_rat.png", .6, 1.75, w=2.5, alt="The rat's place on the track at this moment", px=900)
text(s, .6, 4.35, 2.8, .35, f"Its {BR['example']['units']} CA1 cells", 18, INK, True)
for i, v in enumerate(Tm["act"][kk]): z = .12 + v * .02; b = box(s, .78 + (i % 7) * .36 - z / 2, 4.95 + (i // 7) * .36 - z / 2, z, z, RAT if v else PANEL, SH.OVAL)
for j, (w_, who, c) in enumerate((("CA1", "The rat's cells say", RAT), ("circuit", "Our circuit says", FLY))):
    y0 = 1.4 + j * 2.6; text(s, 3.75, y0, 4, .35, who, 18, c, True)
    for i, a in enumerate(BR["sentences"]): ok = Tm[w_][a][kk] == Tm["truth"][a][kk]; box(s, 3.75, y0 + .42 + i * .66, 4.1, .55, PANEL, SH.RECTANGLE); text(s, 3.9, y0 + .42 + i * .66, 3.5, .55, BR["sentences"][a][Tm[w_][a][kk]], 18, INK, anchor=AN.MIDDLE); text(s, 7.35, y0 + .42 + i * .66, .45, .55, "✓" if ok else "✗", 20, INK if ok else RAT, True, anchor=AN.MIDDLE)
RD = BR["read"]["rat"]; d = CategoryChartData(); d.categories = ["which arm", "which way", "reward near"]; d.add_series("chance", [25, 25, 50]); d.add_series("rat cells", [round(RD["CA1"][a][0]) for a in BR["sentences"]]); d.add_series("our circuit", [round(RD["circuit"][a][0]) for a in BR["sentences"]])
text(s, 8.4, 1.4, 4.4, .35, "Read right, trips never seen", 18, INK, True); g = s.shapes.add_chart(CT.COLUMN_CLUSTERED, I(8.25), I(1.8), I(4.6), I(4.1), d); ch = g.chart; style(ch, 0, 112, val=False, size=14); pl = ch.plots[0]; pl.gap_width = 50; pl.overlap = -5; pl.has_data_labels = True; l = pl.data_labels; l.number_format, l.number_format_is_linked, l.position, l.show_value = '0"%"', False, LP.OUTSIDE_END, True; l.font.size = Pt(14); l.font.bold = True
alt(g, "Read right: arm, chance 25, rat 61, circuit 98 percent; direction 25, 52, 92; reward near or far 50, 73, 87")
for se, (cc, br) in zip(pl.series, ((MUT, .6), (RAT, 0), (FLY, 0))): se.format.fill.solid(); se.format.fill.fore_color.theme_color = cc; se.format.fill.fore_color.brightness = br
for k, (nm, cc, br) in enumerate((("chance", MUT, .6), ("rat cells", RAT, 0), ("our circuit", FLY, 0))): b = box(s, 8.5 + k * 1.4, 6.02, .16, .16, cc, SH.OVAL); b.fill.fore_color.brightness = br; text(s, 8.73 + k * 1.4, 5.96, 1.3, .3, nm, 14)
text(s, .6, 6.72, 12.1, .6, ["One linear reader, fitted on 100 labelled moments, into the text space of the Platonic JEPA (Balestriero & LeCun 2026). Seven rats.", "The patients' recordings could not be read this way. The rat's next turn: 55% against our circuit's 52%, too close to call."], 14, MUT)

# ---------------------------------------------------------------- 9 damage
s = slide("Damage the map, and it gets lost", """
(0:55) This workshop is about biomedical discovery, so we asked what happens when such a memory is damaged.
Take the same trained agent and silence some of its map cells. Nothing is retrained. With the map intact, 90 of 90 trials arrive. With a fifth of the cells silent, 76. With two fifths, 23.
On the right is the number we started with: moves that step back. It climbs as the map is lost, and even 5 percent damage moves it. Silence the habit cells instead and it hardly changes.
So one behavioural number reads people, rats and a damaged model.
One caution. We silenced cells at random. That is not how Alzheimer's disease spreads, and no patient was tested.""", n=2, ncol=RAT)
for k, (sh, lab) in enumerate((("0", "map intact"), ("0.2", "20% silent"), ("0.4", "40% silent"))):
    x = .6 + k * 2.45; d = DMG["shares"][sh]; pic(s, B / f"p_dmg{round(float(sh) * 100)}.png", x, 1.7, w=2.3, alt=f"The same agents, {lab}: {d['ok']} of {d['n']} arrive"); big(s, x, 3.75, 2.3, str(d["ok"]), f"of {d['n']} arrive", FLY, 54); text(s, x, 5.1, 2.3, .4, lab, 18, INK, True)
at = LES["shares"]; cv = {k: [round(c[0], 1) for c in LES["curves"][k]["steps_back"]] for k in ("map", "habit")}
text(s, 8.2, 1.45, 4.6, .35, "Moves that step back", 18, INK, True); lines(s, 7.95, 1.8, 4.85, 4.3, [f"{100 * a:.0f}" for a in at], [("map cells silent", cv["map"], FLY, 3.5), ("habit cells silent", cv["habit"], MUT, 2.5)], 0, 60, 20, "% of cells silent", "Moves that step back as map cells or habit cells are silenced")
text(s, 9.1, 2.2, 2.0, .3, "map cells", 16, FLY, True); text(s, 10.6, 4.2, 2.2, .3, "habit cells", 16, MUT, True)
text(s, .6, 6.5, 12.1, .6, ["Mazes: one example room, 90 trials each. Curve: 12 agents, all test rooms. Grey-blue squares are silent cells.", "A model only. Cells are silenced at random, which is not how disease spreads."], 14, MUT)

# ---------------------------------------------------------------- 10 medicine
s = slide("Three places this could help medicine", """
(1:00) Where could this be useful? Three places.
First, memory clinics. A study this year linked path integration errors in healthy adults to faster cortical thinning a year later. Our measure, steps back, needs only a path. Next: test it on patients.
Second, learning from clinicians. Our swap test keeps the cases and changes the decisions, so it shows whether the machine learned from the expert or just from the cases.
Third, implants and wearables. They need to learn one patient without losing what they already know. Our circuit learns the new goal and keeps the old one, with few spikes. We have not run it on a chip and we have not measured energy.""")
for k, (h, f) in enumerate((("Memory clinics", "Next: test it in patients"), ("Learning from experts", "Next: swap clinical decisions"), ("Implants and wearables", "Next: run it on a chip"))):
    x = .6 + k * 4.18; box(s, x, 1.45, 3.77, 5.0, PANEL, SH.RECTANGLE); text(s, x + .25, 1.65, 3.4, .4, h, 20, MED, True); text(s, x + .25, 5.85, 3.4, .4, f, 16, INK, True)
d = XyChartData(); bk = BIO["back"]; db = [BIO["damage_back"][i] for i in (0, 3, 4, 5)]
for n, vs, yv in (("people", bk["human"], 3), ("rats", bk["rat"], 2), ("model", db, 1)): q = d.add_series(n); [q.add_data_point(a, yv) for a in vs]
g = s.shapes.add_chart(CT.XY_SCATTER, I(.7), I(2.75), I(3.6), I(2.45), d); ch = g.chart; ch.has_legend = False; ch.has_title = False; ch.font.size = Pt(14); ch.value_axis.minimum_scale, ch.value_axis.maximum_scale = .5, 3.5; ch.value_axis.visible = False; ch.value_axis.has_major_gridlines = False; c = ch.category_axis; c.minimum_scale, c.maximum_scale, c.major_unit = 0, 60, 20; c.has_major_gridlines = False; c.tick_labels.number_format, c.tick_labels.number_format_is_linked = '0"%"', False; alt(g, "Steps back: people below 7%, rats 9 to 25%, the model 8% intact to 46% with 40% of its map silent")
for se, cc in zip(ch.plots[0].series, (HUM, RAT, FLY)): se.format.line.fill.background(); se.marker.style = MK.CIRCLE; se.marker.size = 10; se.marker.format.fill.solid(); se.marker.format.fill.fore_color.theme_color = cc; se.marker.format.line.color.theme_color = WHITE
for yy, tt, cc, xx in ((2.95, "people", HUM, 1.65), (3.6, "rats", RAT, 2.6), (4.02, "model: intact → 40% silent", FLY, 1.5)): text(s, xx, yy, 2.5, .3, tt, 14, cc, True)
text(s, .85, 2.15, 3.4, .55, "Moves that step back", 16); text(s, 5.03, 2.15, 3.4, .55, "Same case, whose decision?", 16)
for k, (mv, cc, cap) in enumerate((([C["move"]], HUM, "the expert's"), (C["legal"], MUT, "any allowed one"))):
    y = 2.65 + k * 1.33; pic(s, B / "view_human.png", 5.03, y, w=2.0, h=1.125, alt="The same camera view"); [arrow(s, 6.03, y + .56, dd, cc, .42) for dd in mv]; text(s, 7.15, y, 1.35, 1.125, cap, 16, INK, True, anchor=AN.MIDDLE)
text(s, 9.21, 2.15, 3.4, .55, "After learning a new goal", 16); mm = PO["memory"]
d = CategoryChartData(); d.categories = ["new goal", "old goal"]; d.add_series("PPO", [round(mm["moved_trained_room"][0]), round(mm["familiar_trained_room"][0])]); d.add_series("Map, one spike per cell", [round(mm["moved_trained_room"][1]), round(mm["familiar_trained_room"][1])])
g = s.shapes.add_chart(CT.COLUMN_CLUSTERED, I(9.05), I(2.6), I(3.6), I(2.6), d); ch = g.chart; style(ch, 0, 118, val=False, size=14); ch.plots[0].gap_width = 60; ch.plots[0].overlap = -8; ch.plots[0].has_data_labels = True; l = ch.plots[0].data_labels; l.number_format, l.number_format_is_linked, l.position, l.show_value = '0"%"', False, LP.OUTSIDE_END, True; l.font.size = Pt(16); l.font.bold = True; alt(g, "New goal and old goal reached: PPO 55 and 28 percent, spiking map 99 and 99 percent")
for se, cc in zip(ch.plots[0].series, (PPO, FLY)): se.format.fill.solid(); se.format.fill.fore_color.theme_color = cc
for k, (nm, cc) in enumerate((("PPO", PPO), ("spiking map", FLY))): box(s, 9.21 + k * 1.15, 5.35, .16, .16, cc, SH.OVAL); text(s, 9.45 + k * 1.15, 5.29, 1.6, .3, nm, 14)
text(s, .85, 5.4, 3.4, .3, "Kawabata 2026, Segen 2025", 14, MUT); text(s, 5.03, 5.4, 3.4, .3, "Kim 2025, surgical robot", 14, MUT)
text(s, .6, 6.65, 12.1, .4, "Candidates, not products. Not tested on patients, no diagnosis, no chip yet.", 16, INK, True)

# ---------------------------------------------------------------- 11 limits
EX, PH = PO["explore"], PO["photos"]; f3 = {a: v[2] for a, v in EX["far"].items()}
s = slide("What was missing, and what we did", """
(1:00) Three things were missing.
A goal far from any memory. The map cannot point at a place it never met, and it found F0 percent in three tries. Now, when memory fails, it goes where it has not been: F1 percent. We also proved in Lean that this search cannot miss a goal it can reach, if the agent knows where it is.
Growing old. Late goals took almost twice the moves of early ones. Now the agent learns when to stop checking old places, and they take fewer.
Real photographs. A robot drove through a real hall. A plain unit on our circuit's eye picks the blocked view PL percent of the time, near a guess. With the insect brain's sparse cells it is PS. One hall, one robot, and it only looks.""".replace("F0", f"{f3['shipped']:.0f}").replace("F1", f"{f3['explorer+wire']:.0f}").replace("PL", f"{PH['linear']:.0f}").replace("PS", f"{PH['sparse']:.0f}"))
for k, (h, cats, vals, hi, fmt, cap, desc) in enumerate((("Goals far from any memory", ["memory only", "it also searches"], [round(f3["shipped"]), round(f3["explorer+wire"])], 105, '0"%"', "found in 3 tries, 14 agents", f"Goals far from memory found in 3 tries: memory only {f3['shipped']:.0f} percent, with search {f3['explorer+wire']:.0f} percent"),
        ("Late goals against early", ["before", "after"], [round(EX["ratio"]["room"], 2), round(EX["ratio"]["room+trust"], 2)], 2.3, '0.00"×"', "moves, late over early goals, 14 agents", "Moves for late goals over early ones: 1.9 before, 0.84 after"),
        ("Real photographs", ["plain unit", "Kenyon cells"], [round(PH["linear"]), round(PH["sparse"])], 105, '0"%"', f"blocked view picked, guess 50%, {PH['views']:,} views", f"Blocked view picked: plain unit {PH['linear']:.0f} percent, Kenyon cells {PH['sparse']:.0f} percent"))):
    x = .6 + k * 4.15; text(s, x, 1.45, 3.9, .4, h, 20, INK, True); bars(s, x - .1, 1.95, 3.9, 3.35, cats, vals, [(MUT, .3), (FLY, FLY, FLY)[k]], 0, hi, fmt=fmt, size=16, gap=60, desc=desc); text(s, x, 5.4, 3.9, .4, cap, 16)
text(s, .6, 6.15, 12.1, .9, [f"All three tests were registered before they ran. Left: goals four or more cells from any remembered place, tries of 45 moves, unseen rooms.", "Middle: one room, eight goals, goals 6 to 8 over 2 to 4 by moves. Right: TUM RGB-D (CC BY 4.0), the unseen end of one robot's drive, taught by its depth camera."], 14, MUT)

# ---------------------------------------------------------------- 12 close
s = slide("Copy the choices, keep a map, use the senses", """
(1:00) So, three species and three lessons. Copy people's choices, not just their views. Keep a map, as the rat does, so learning something new does not erase the old. And use the senses, as the fly does, when memory runs out.
Where does this go? Moving guards, many rooms, and a real robot.
It runs live in your browser. Please scan the code and try to break it. Thank you.""", dark=True)
for k, (f, n, c, h, q) in enumerate((("p_human", 1, HUM, "People: the choices", f"+{BIO['gain']['human'][0]} points in unseen rooms"), ("p_goalmap", 2, RAT, "Rat: the map", f"{m[1]:.0f}% still find the old goal"), ("eye_wide", 3, FLY, "Fly: the eyes", "solves a real ARC-AGI-3 level"))):
    x = .6 + k * 3.3; pic(s, (T if f == "eye_wide" else B) / f"{f}.png", x, 1.55, 3.0, 2.4, alt=h); box(s, x, 4.2, .42, .42, c, SH.OVAL, str(n), 16, WHITE, True); text(s, x + .55, 4.2, 2.6, .42, h, 18, WHITE, True, anchor=AN.MIDDLE); text(s, x, 4.75, 3.0, .7, q, 16, WHITE)
text(s, .6, 5.75, 9.4, .5, "Next: moving guards, many rooms, a real robot", 22, WHITE, True); text(s, .6, 6.3, 9.4, .7, [f"Later goals already take fewer moves than early ones: {EX['ratio']['room+trust']:.2f} times."], 16, WHITE)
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
(Backup, for questions) All intervals are 95 percent. The answer sheet has sources for the medical questions. The fly has three additions of ours outside the scan: the smell at the exit, five wall neurons, and the fear of a second smell switched off. We also tried a short smell memory. On the real level it was not needed: without it 3 of 3 runs are solved, with it BOTH of 3. A PPO network in the fly's place, with the same inputs and outputs and the wall map, solves PPOL of 3.""".replace("BOTH", str(L1["both"])).replace("PPOL", str(L1["ppo"])))
rows = table()
g = s.shapes.add_table(len(rows), 4, I(.6), I(1.45), I(12.13), I(5.75)); tb = g.table; g._element.graphic.graphicData.tbl.tblPr.find(qn("a:tableStyleId")).text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"
for j, wd in enumerate((6.6, 2.0, 2.2, 1.33)): tb.columns[j].width = I(wd)
for i, r in enumerate(rows):
    tb.rows[i].height = I(5.75 / len(rows))
    for j, v in enumerate(r): ce = tb.cell(i, j); ce.text = v; q = ce.text_frame.paragraphs[0].runs[0].font; q.size = Pt(14); ce.margin_top = ce.margin_bottom = I(.02); q.bold = i == 0 or j == 1; q.color.theme_color = WHITE if i == 0 else INK; ce.vertical_anchor = AN.MIDDLE; ce.fill.solid(); ce.fill.fore_color.theme_color = DARK if i == 0 else (PANEL if i % 2 == 0 else WHITE)
ids = p.slides._sldIdLst; W_ = next(k for k, q in enumerate(p.slides) if q.shapes.title is not None and q.shapes.title.text.startswith("One reader puts")); el = list(ids)[W_]; ids.remove(el); ids.append(el); nt = p.slides[len(ids) - 1].notes_slide.notes_text_frame; nt.text = "(Backup) " + nt.text
p.core_properties.title = "Same States, Different Choices: Human Decisions Improve Same-Goal Maze Transfer and Shape Forgetting and Vision-Language-Action Geometry"; p.core_properties.author = "Muhammad Y. Hakami"; p.core_properties.subject = "Vision4Neuro, WACV 2027"
p.save(R / "talk/talk.pptx")
w = [len(re.findall(r"\w+", s.notes_slide.notes_text_frame.text)) for s in p.slides]; print(len(w), "slides; words per slide", w, "talk", sum(w[:13]), f"= {sum(w[:13]) / 135:.1f} min at 135 words a minute, then {len(w) - 13} backup slides")
