"""talk/story.pptx: the film as slides. One scene per slide, each plays by itself and rests on its last frame; two native backup slides.
python talk/deck.py     needs python-pptx and the films of talk/scenes.py. Also writes talk/story.mp4 (all scenes in one file) and talk/story.pdf (the last frames)."""
import json, re, subprocess
from pathlib import Path
from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor as C
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_TICK_LABEL_POSITION
from pptx.util import Inches as I, Pt
from rows import rows
HERE = Path(__file__).parent; T = HERE / "build"; D = json.loads((T / "film.json").read_text()); BG, INK, GREY, HUM, RAT, PANEL = (C.from_string(q) for q in ("0D0F14", "F2F2F2", "9AA3AF", "58C4DD", "FC6255", "171B22"))

# scene, title, alt text, what to say
TU = D["tu93"]; m_ = TU["analysis"]["flies"]["memory"]; OTHER = f" On the real level the fear matters because that smell lies on the way out. In the game's other eight mazes, without their guards, the fearful fly came within a step of the exit in {m_['exits']} of {m_['runs'] - 3} runs."; assert sum(q[1] for q in TU["level1"]["memory"]) == 0; SHOWN = f"{TU['shown']} moves" + (", and no walk is shorter. We proved that in Lean." if TU["shown"] == TU["best"] else f"; the shortest is {TU['best']}.")
TALK = [
    ('open_', 'Same States, Different Choices', 'The camera flies down into a floating maze with missing floor squares, lands on what the agent sees, and shows four arrows: ahead, right, back, left. Then the title.', """
You are standing in a maze. The dark squares are missing floor. Nobody can cross them. The star is the goal, but from inside you cannot see it.
Let us go down. This is all the agent sees, 64 by 36 pixels. It can go ahead, right, left, or turn back. Same view, four possible moves. Which one?
We asked people, rats and a fly, and then built a machine that learns from them. Remember this picture. At the end, the machine will have an answer."""),
    ('species', 'Ask two species', 'Recorded paths of 18 people and 9 rats in the same maze layout. People step back on 3.8 percent of moves, rats on 14.4 percent.', """
So let us ask. Eighteen people walked these mazes in virtual reality. Nine rats ran them in a real arena. The data are public. Every line is a recorded path.
Yellow is somebody stepping back onto their own path. People do it on 3.8 percent of their moves, rats on 14.4, and every person does it less than every rat.
One caution: VR against a real maze, so this compares two datasets, not two brains.
But does that difference matter to a machine?"""),
    ('swap', 'Keep the view. Swap the move.', "The training rule, then two copies of one view: one with the person's move, one with any allowed move. 22 of 30 arrive against 11 of 30.", """
Here is the test behind the title. A network learns to predict the move from the view. We keep every view exactly as it was, and change only the move, the yellow symbol.
On the left, the person's real move. On the right, any allowed move. Then both walk a room they have never seen: 22 of 30 arrive against 11.
So what helped was not seeing the right places. It was the decision made there. Over sixteen rooms, people's choices add 9.9 points. Rats' choices add 0.9, no clear gain.
That is the first part of our title, transfer to new rooms with the same goal, and the first lesson: copy the choice. So what does the network do with it?"""),
    ('network_', 'What is inside?', 'The whole network, layer by layer, with real activations: camera, eye, place filter, two MLP layers, 2,048 Kenyon cells, goal map and four actions.', """
Let us open it. Every value is from one real trial.
The eye averages the picture down to 144 numbers, like a pooling layer with nothing learned. The place filter, a recurrent state-space filter built by hand, turns that into a guess over one hundred places.
Then two ordinary MLP layers, learned by imitation and frozen. Then something from the fly and its mushroom body: 2,048 Kenyon cells, and only 71 fire, one spike each. Below, the goal map, a recurrent max-pooling layer that plans. Red parts learn on the spot with local rules, no backpropagation.
No learned CNN, no Mamba, no transformer. So let us ask each layer what it knows."""),
    ('layers', 'What does each layer know?', 'A table of three questions by six layers. Place filter knows place, 98 percent. Eye knows walls, 100 percent. Only the goal map follows a moved goal, 74 percent.', """
We put the same simple linear reader on every layer and ask three questions, in rooms the reader never saw.
Where am I? The place filter knows, 98 percent. It fades through the MLP.
Is the way ahead blocked? The eye knows, 100 percent. But look at the last column: the map has no idea.
Now we move the goal and give one reward. Which way now? Only the map follows, at 74. Every other layer is at 50 or below.
Different parts know different things. Let us see why that matters."""),
    ('forget', 'Move the goal. Then ask for the old one.', 'Ninety runs each. PPO finds the old goal in 11 of 90, our circuit in 90 of 90.', """
Both agents learn the star. Then the goal moves to the ring, and both learn that too. Now we ask for the star again.
PPO, standard deep reinforcement learning, keeps the goal in its weights. Every update writes over the last one. Our circuit, like a hippocampus, writes the new goal next to the old one, on a map.
PPO: 11 of 90. The map: 90 of 90. Over all rooms, 28 percent against 99.
The choices matter here too: raised on people's choices, PPO keeps 32 percent of the old goal, on random moves 19.
That is forgetting, the second part of the title, and the second lesson, the rat's: keep a map. But how can a map tell you where to walk?"""),
    ('write', 'Write it on a map. Let it spread.', 'Value spreads from two remembered goals over a ten by ten map, the agent walks uphill, and bars rise from 33 to 97 percent as parts are added.', """
One line of mathematics. A reward writes a small bump. Then each place takes the best value of its neighbours, a little smaller. It spreads like a wave, and the agent walks uphill.
There is a second bright spot, a goal from its old room. The agent tries that too.
Now build the circuit one part at a time. PPO, 33 percent. Dopamine habits alone, 35, so a local rule by itself is not the trick. Add the map: 87. Add a dopamine dip when a remembered place is empty: 96. One spike per cell loses nothing.
So the map remembers. But it has a blind spot: it cannot see what blocks the way. Who is good at that?"""),
    ('fly', 'The fly solves a real level', 'A scanned fruit fly walks through level 1 of TU93, a real ARC-AGI-3 game, built in 3-D; beside it the official game plays the same moves and reports the level solved, and both compound eyes show which facets fire.', """
This is a real level of ARC-AGI-3, a benchmark of small games. The task: walk from blue to green. We built the 2D game in 3D, cell for cell, and put a fly in.
The body was scanned from a real fly, and its legs obey real physics.
On the right is its stereo spiking vision, two eyes with 721 facets each. Orange means a neuron fires, because something dark is close. Five wall neurons, our addition, turn it away. That is the third lesson, the fly's: use the eyes.
In the middle, the official 2D game plays the same moves, and it gives the same verdict: solved. """ + SHOWN + """
We put a smell at the exit, and the simulator tells the fly where it is."""),
    ('lock', 'It smells and tastes its way through a puzzle', 'The scanned fly in the first level of LS20, a real ARC-AGI-3 puzzle, built in 3-D: it follows a smell to the key tile, tastes sugar and eats, the gate opens, it follows a second smell to the goal. Beside it the whole scanned brain lights up neuron by neuron, and the official game plays the same moves. Then the runs solved by four flies.', """
And this one is a puzzle, another real ARC-AGI-3 game. First step on the tile that turns the key. Only then does the goal open.
We put sugar on both, and now the whole scanned brain runs live, 139 thousand neurons.
It smells the sugar. It tastes it: see the white lights. Taste reaches the neuron that pushes out its mouth, so it stops and eats. Smell alone does not make it eat.
The gate opens, a new smell comes out, and it is solved, in thirteen moves. No solution is shorter.
LOCKRESULT
The sugar, the wall neurons and a short smell memory are ours. That was level one."""),
    ('levels', 'Harder real levels, same fly', 'Two harder levels of LS20 play side by side in 3-D, one with eight springs, one with a tile that moves. Below them all sixteen real levels with the number of runs solved: five of sixteen levels solved.', """
Here are the harder ones. Same fly, same settings, five runs each. Springs throw it around, one tile moves, and it has to reshape and repaint the key.
Level four: LV4 of 5. Level five: LV5 of 5. Of sixteen real levels, it solves LVN.
And we know why not more. It follows the nearest smell. It does not plan. Now, what can our own network take from this fly?"""),
    ('wire', 'One missing wire', 'The eye knows the way is blocked, the map does not. A learned wire between them cuts wall bumps from 2.53 to 1.94 per trial in 14 agents.', """
Here is our picture from the start. The eye knows the way is blocked, 100 percent. The map is at a coin flip. And the goal from its old room sits right there, in the gap. So the agent walks into it.
Our network has no wire from the eye to the map. So we added one. The agent's own bumps teach it what blocked looks like, without backpropagation. Same view, now it turns.
In a registered test, fourteen agents in rooms they never saw: bumps fall from 2.53 to 1.94, every agent improves, and arrivals stay the same.
So this agent now carries all three lessons. But what does each part hold?"""),
    ('vla', 'Vision, language, action', 'Three charts: one view in words gives the next move 75 percent of the time against 47 by guessing; agents walking on views alone reach the goal 13 percent of the time, like random moves, and 45 percent on their own choices; two networks trained on the same people line up, a view and a move do not.', """
That is the third part of our title: vision, language, action.
Describe one view in words and ask for the next move. Right 75 percent of the time, where the best guess gives 47. So the view holds the move.
Now let an agent walk on that alone. It finds the goal like random moves do, 13 percent. On its own choices, 45.
And two networks trained on the same people's choices line up without being told what matches. A view and a move do not.
So the view holds the move, and the choice holds the route. That is why it needs both, eyes and a map. But is that map anything like a real one?"""),
    ('shape', 'Is it a real map?', 'A three-armed track is rebuilt from the activity of rat hippocampal cells, our map, PPO and our habit cells. Fits 0.85, 0.89, 0.48 and 0.03.', """
We can check. Seven rats ran this track while their hippocampus was recorded.
Keep only how alike two places look to the cells, and rebuild the track from that.
The rats' cells rebuild it at 0.85, where one is perfect. Our map, 0.89. PPO gets half. Our own habit cells get nothing.
Below is the likeness to the hippocampus itself, in rats and in eleven patients. The map is ahead. But an untrained network nearly ties in rats. So this is a check, not a proof."""),
    ('damage', 'Now damage the map', 'Silencing map cells: 90 of 90 arrive, then 76, then 23. Moves that step back climb with map damage and not with habit damage.', """
If it is a map, we can break it. Same trained agent, nothing retrained. We silence map cells, the purple squares.
Map intact, 90 of 90 arrive. A fifth silent, 76. Two fifths, 23.
Lost, it steps back onto its own path, the number we measured in people and rats at the start. It climbs when the map goes, and stays flat when the habit cells go.
One caution. We silenced cells at random, in a model. That is not how Alzheimer's disease spreads."""),
    ('medicine', 'Where medicine could use this', 'Three candidate uses: memory clinics, learning from experts, implants and wearables, each with its evidence and next step.', """
So where could this help? Three candidates.
Memory clinics. Getting lost is an early sign of Alzheimer's disease. Steps back needs nothing but a path.
Learning from experts. Our swap changes only the decisions, so it shows whether the machine learned the expert or just the cases.
Implants and wearables. They must learn one patient and keep what they knew.
No patient was tested, and nothing ran on a chip yet.
So what was still missing?"""),
    ('explore', 'So we let it look', 'The same lost goal searched for twice: with memory only it is never found in eight tries, with search added it is found on the third; beside it the share of lost goals found over eight tries for 14 agents.', """
First, a way to find a lost goal. On the left, memory only. Eight tries between the goals it knows, never the star.
On the right, one more rule: when memory fails, go where you have not been. Found on the third try.
Fourteen agents, with the test fixed before we ran it: 83 percent in three tries, 99.6 in eight.
And we proved it in Lean: if the agent knows where it is, this search cannot miss a goal it can reach.
It also stops slowing down with age, because it learns when to stop checking old places."""),
    ('photos', 'And on real photographs?', "Real photographs from a robot's drive through a hall, with the circuit's answer in five directions and the depth camera's truth; beside it a plain unit is right 60 percent of the time, the sparse Kenyon-cell layer 83 percent.", """
Second, real photographs. A robot drives through a real hall with a depth camera. Our circuit's eye learns from the first part of the drive, with a local rule. On the rest we ask: is this direction blocked? Bars are its answer, dots the truth.
A plain unit picks the blocked view 60 percent of the time, close to a guess. Add the insect brain's sparse layer, 2,048 cells where only 71 fire: 83 percent.
One hall, one robot, and it only looks. It does not drive yet."""),
    ('close', 'Same state. A different choice.', "The opening view again, now with the way ahead crossed out and the way back chosen. The camera pulls out and the agent's path runs to the goal. Three lessons, the next step and a QR code.", """
The same view. Four possible moves. The eye says the way ahead is blocked. The map knows another way. So it turns back, and there is the goal. Same state, a different choice.
From people: copy the choice. From the rat: keep a map. From the fly: use the eyes.
Next: moving guards, many rooms, a real robot.
It runs live in your browser. Please try to break it. Thank you."""),
    ('far', 'One smell keeps it in', 'Three recorded walks in the same level: the fly as scanned stays inside, with the fear of one smell switched off it reaches the exit, and with its learned smell values erased it does not.', """
(Backup) What did the work in the first maze? Three flies, the same level.
Left, the fly as scanned. There is a second smell in this maze, one its brain avoids. It never gets out.
Middle, one change: that fear is off. It walks out every time.
Right, the fear is off too, but we erased what its brain knows about smells. It never gets out.
So the scanned brain does the finding, and one fear can block it: in this level that smell lies right on the way out."""),
    ('life', 'One life, eight goals', 'Over 24 lives the circuit still reaches 81 percent of eight goals, PPO with replay 34 percent.', """
(Backup) One agent, one room, one long life. The goal moves seven times, and nobody tells the agent. Each ring is one goal.
The curve shows how many goals it can still reach. After eight, our circuit keeps 81 percent. PPO with a replay memory keeps 34."""),
    ('missing', 'What was still missing?', 'The network once more, coloured by what works, what holds it back and what was missing: real photos, ageing well, an explorer.', """
(Backup) Green works. It knows its place, the map keeps old goals, and the wire cuts bumps.
Orange holds it back. The eye only averages pixels, the MLP loses the place, and habits alone reach 35 percent.
Red was missing. It had never seen a real photo. Later goals took it almost twice the moves. And a goal far from any memory? 17 percent, in three tries.
The next two slides of the talk went after the red ones."""),
    ('words', 'One reader, two minds', "A rat's recorded cells and our circuit are read into words by one linear map, side by side, and checked against what was true.", """
(Backup) Can we read both the same way? One linear map, fitted on a hundred labelled moments, turns cells into words. The text space is the Platonic JEPA's.
Left, a real rat, on trips the reader never saw. Its cells fire, and the words follow. Here it is wrong about the reward. That is typical: about two of three are right.
Over seven rats, the arm is read at 61 percent, where chance is 25. Our circuit reads easier, because we see all its units.
We also tried to read the rat's next turn. That failed."""),
]
LVJ = json.loads((HERE.parent / "site/data/levels/levels.json").read_text())["levels"]; LVB = {l["id"]: l["solved"] for l in LVJ}; NUM = ("none", "one", "two", "three", "four", "five", "six", "seven")
TALK = [(k, a, b, n.replace("LV4", str(LVB["ls20_4"])).replace("LV5", str(LVB["ls20_5"])).replace("LVN", NUM[sum(v > 0 for v in LVB.values())])) for k, a, b, n in TALK]
LSJ = json.loads((HERE.parent / "site/data/fly/ls20.json").read_text())["flies"]; TALK = [(k, a, b, n.replace("LOCKRESULT", f"Smell and taste: {LSJ['full']['solved']} of {LSJ['full']['runs']}. Without taste, {LSJ['notaste']['solved']}. Without smell, {LSJ['nosmell']['solved']}. Without eyes, {LSJ['blind']['solved']}.")) for k, a, b, n in TALK]
won = {f: sum(q[3] for q in v) for f, v in TU["level1"].items()}; assert won["alone"] == won["naive"] == 0 and won["fearoff"] == len(TU["level1"]["fearoff"]), "the notes say: never, every time, never"
assert TU["analysis"] and not TU["pending"], "study H and every level-1 walk must be finished"
def pack(k):
    """The film without its render grain, at a third to a half of its size: the whole deck has to stay under GitHub's 100 MB a file."""
    a, b = T / f"film_{k}.mp4", T / f"pack_{k}.mp4"
    if not b.exists() or b.stat().st_mtime < a.stat().st_mtime: subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", a, "-vf", "hqdn3d=1.5:1.2:4:3", "-c:v", "libx264", "-threads", "4", "-preset", "slow", "-crf", "23.5", "-profile:v", "high", "-pix_fmt", "yuv420p", "-movflags", "+faststart", b], check=True)
from concurrent.futures import ThreadPoolExecutor
with ThreadPoolExecutor(4) as ex: list(ex.map(pack, [q[0] for q in TALK]))
for k, *_ in TALK: Image.open(T / f"film_{k}.png").convert("RGB").save(T / f"pack_{k}.jpg", quality=92)
ROWS = rows()

P = Presentation(); P.slide_width, P.slide_height = I(13.333), I(7.5); P.core_properties.title = "Same States, Different Choices: Human Decisions Improve Same-Goal Maze Transfer and Shape Forgetting and Vision-Language-Action Geometry"; P.core_properties.author = "Muhammad Y. Hakami"; LAY = P.slide_layouts[5]; NS = 'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"'
def autoplay(s, sid, ms):
    """The film appears and plays as the slide opens; the next click goes to the next slide."""
    for e in s._element.findall("{http://schemas.openxmlformats.org/presentationml/2006/main}timing"): s._element.remove(e)
    tgt = f'<p:tgtEl><p:spTgt spid="{sid}"/></p:tgtEl>'; par = lambda i, attrs, body, d="0": f'<p:par><p:cTn id="{i}" {attrs}fill="hold"><p:stCondLst><p:cond delay="{d}"/></p:stCondLst><p:childTnLst>{body}</p:childTnLst></p:cTn></p:par>'
    show = par(5, 'presetID="1" presetClass="entr" presetSubtype="0" ', f'<p:set><p:cBhvr><p:cTn id="6" dur="1" fill="hold"><p:stCondLst><p:cond delay="0"/></p:stCondLst></p:cTn>{tgt}<p:attrNameLst><p:attrName>style.visibility</p:attrName></p:attrNameLst></p:cBhvr><p:to><p:strVal val="visible"/></p:to></p:set>').replace('fill="hold"><p:stCondLst>', 'fill="hold" nodeType="afterEffect"><p:stCondLst>', 1)
    play = par(7, 'presetID="1" presetClass="mediacall" presetSubtype="0" ', f'<p:cmd type="call" cmd="playFrom(0.0)"><p:cBhvr><p:cTn id="8" dur="{ms}" fill="hold"/>{tgt}</p:cBhvr></p:cmd>').replace('fill="hold"><p:stCondLst>', 'fill="hold" nodeType="withEffect"><p:stCondLst>', 1)
    s._element.append(etree.fromstring(f'''<p:timing {NS}><p:tnLst><p:par><p:cTn id="1" dur="indefinite" restart="never" nodeType="tmRoot"><p:childTnLst><p:seq concurrent="1" nextAc="seek"><p:cTn id="2" dur="indefinite" nodeType="mainSeq"><p:childTnLst><p:par><p:cTn id="3" fill="hold"><p:stCondLst><p:cond delay="indefinite"/><p:cond evt="onBegin" delay="0"><p:tn val="2"/></p:cond></p:stCondLst><p:childTnLst>{par(4, "", show + play)}</p:childTnLst></p:cTn></p:par></p:childTnLst></p:cTn><p:prevCondLst><p:cond evt="onPrev" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:prevCondLst><p:nextCondLst><p:cond evt="onNext" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:nextCondLst></p:seq><p:video><p:cMediaNode vol="80000"><p:cTn id="9" fill="hold" display="0"><p:stCondLst><p:cond delay="indefinite"/></p:stCondLst></p:cTn>{tgt}</p:cMediaNode></p:video></p:childTnLst></p:cTn></p:par></p:tnLst></p:timing>'''))
def slide(title, notes, film=False):
    s = P.slides.add_slide(LAY); s.background.fill.solid(); s.background.fill.fore_color.rgb = BG; h = s.shapes.title; h.text = title; h.left, h.top, h.width, h.height = (I(.6), I(-1.2), I(12), I(.8)) if film else (I(.6), I(.35), I(12.1), I(.8)); q = h.text_frame.paragraphs[0].runs[0].font; q.size, q.name, q.color.rgb = Pt(36), "Cambria", INK; s.notes_slide.notes_text_frame.text = notes.strip(); return s

words = lambda q: len(re.findall(r"[\w'.]+", q)); say = [max(words(n) / 135 * 60, float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", T / f"pack_{k}.mp4"])) + 1) for k, _, _, n in TALK]; clock = 0; MAIN = [q[0] for q in TALK].index("close") + 1; run = sum(say[:MAIN])      # what follows the close is backup
for (k, title, desc, notes), sec in zip(TALK, say):
    ms = round(1000 * float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", T / f"pack_{k}.mp4"]))); s = slide(title, f"({int(sec // 60)}:{int(sec % 60):02d}, starts at {int(clock // 60)}:{int(clock % 60):02d})\n{notes.strip()}", True); clock += sec
    v = s.shapes.add_movie(str(T / f"pack_{k}.mp4"), 0, 0, P.slide_width, P.slide_height, poster_frame_image=str(T / f"pack_{k}.jpg"), mime_type="video/mp4"); v._element.xpath(".//p:cNvPr")[0].set("descr", desc); v.name = f"Film: {title}"; autoplay(s, v.shape_id, ms)
print(f"{MAIN} scenes and {len(TALK) - MAIN} backup film, {run / 60:.1f} min with every film finished, {sum(words(q[3]) for q in TALK[:MAIN])} words")

s = slide("Backup: all sixteen unseen rooms", "(Backup) Each pair of bars is one unseen room: points gained by real choices over any allowed move from the same states. Copying people gains 9.9 points, and every room goes up. Copying rats gains 0.9, and the interval crosses zero. This does not say rats navigate badly. It says their moves, copied step by step, did not help this learner. The human gain holds for the goal the network was trained on. When the goal moves it shrinks to about two points.")
R = D["swap"]["rooms"]; o = sorted(range(16), key=lambda i: -R["human"][i]); cd = CategoryChartData(); cd.categories = [str(i + 1) for i in range(16)]; cd.add_series("copying people: +9.9 points", [R["human"][i] for i in o]); cd.add_series("copying rats: +0.9 points", [R["rat"][i] for i in o])
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, I(.6), I(1.4), I(12.1), I(5.5), cd); gf._element.xpath(".//p:cNvPr")[0].set("descr", "Gain of copying real choices over any allowed move in each of sixteen unseen rooms, for people and for rats"); ch = gf.chart; ch.font.size, ch.font.color.rgb, ch.font.name = Pt(16), INK, "Calibri"; ch.has_legend, ch.has_title = True, False; ch.legend.position, ch.legend.include_in_layout = XL_LEGEND_POSITION.TOP, False; ch.legend.font.size, ch.legend.font.color.rgb = Pt(20), INK
for q, col in zip(ch.plots[0].series, (HUM, RAT)): q.format.fill.solid(); q.format.fill.fore_color.rgb = col; q.invert_if_negative = False
ch.plots[0].gap_width, ch.plots[0].overlap = 60, 0; va, ca = ch.value_axis, ch.category_axis; va.major_gridlines.format.line.color.rgb = C.from_string("2A303A"); va.format.line.fill.background(); va.has_title = True; va.axis_title.text_frame.text = "points gained"; ca.tick_label_position = XL_TICK_LABEL_POSITION.LOW; ca.has_title = True; ca.axis_title.text_frame.text = "sixteen rooms, largest human gain first"; ca.format.line.color.rgb = GREY
for ax in (va, ca): q = ax.axis_title.text_frame.paragraphs[0].runs[0].font; q.size, q.bold, q.color.rgb = Pt(16), False, GREY

s = slide("Backup: every number, with its interval", "(Backup, for questions) All intervals are 95 percent. The layer table in the talk is descriptive: five agents, a reader fitted in eight rooms and tested in eight others. The wire test was written down before it was run, on 14 agents from five training seeds. In the bar chart of parts, the last bar, one spike per cell, also had a small wall penalty in training. PPO's likeness to the hippocampus is 0.37 in rats and 0.11 in patients. The fly's ablation was registered before its 507 runs. Nothing added to the scanned fly: 67 of 69 near goals at 6.0 times the shortest path, and 0 of 21 far. A 0.9 second smell memory of ours: 69 near at 3.0 times, still 0 far. Decoy aversion off: 21 of 21 far. In this smell model some food is always smelled, so a switch that depends on food is the same as no aversion at all. When the food starts out of range the fly has to search: 21 of 21 with no aversion, 19 if it returns whenever the smell is lost. An early version walked in circles because of a steering bug of ours; we fixed it and ran every test again. The 28 percent of PPO on the old goal is from runs with a small wall penalty; the 32 and 19 percent by kind of choice are the paper’s runs without it." + OTHER)
tb = s.shapes.add_table(len(ROWS), 4, I(.6), I(1.3), I(12.1), I(5.8)); tb._element.xpath(".//p:cNvPr")[0].set("descr", "Every claim in the talk with its result, interval and sample size"); tb = tb.table
for j, q in enumerate((6.5, 2.1, 2.1, 1.4)): tb.columns[j].width = I(q)
for i, r in enumerate(ROWS):
    tb.rows[i].height = I(5.8 / len(ROWS))
    for j, q in enumerate(r): c = tb.cell(i, j); c.text = q; c.fill.solid(); c.fill.fore_color.rgb = PANEL if i % 2 else BG; c.margin_top = c.margin_bottom = I(.01); z = c.text_frame.paragraphs[0].runs[0].font; z.size, z.bold, z.name = Pt(14), i == 0, "Calibri"; z.color.rgb = GREY if i == 0 else INK
P.save(HERE / "story.pptx")

(T / "films.txt").write_text("".join(f"file 'pack_{k}.mp4'\n" for k, *_ in TALK[:MAIN])); subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-i", T / "films.txt", "-c", "copy", "-movflags", "+faststart", HERE / "story.mp4"], check=True)
F = [Image.open(T / f"film_{k}.png").convert("RGB") for k, *_ in TALK]; F[0].save(HERE / "story.pdf", save_all=True, append_images=F[1:], resolution=144, title="Same States, Different Choices: Human Decisions Improve Same-Goal Maze Transfer and Shape Forgetting and Vision-Language-Action Geometry", author="Muhammad Y. Hakami")
