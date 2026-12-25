"""The talk as one film, in scenes.  python talk/scenes.py all | NAME [NAME ...] | still NAME [seconds ...]     needs pycairo, numpy, LaTeX, ffmpeg, talk/build/film.json, moment.json, fly_eye.npz and the traced rooms and shots of talk/plates.py
Every path, activation and number comes from a record; nothing on screen is drawn by hand except the layout."""
import json, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from engine import *
import hill
D, M = json.loads((T / "film.json").read_text()), json.loads((T / "moment.json").read_text()); MOVES = [(1, 0), (-1, 0), (0, 1), (0, -1)]; NAMES = ["south", "north", "east", "west"]
VIEW = np.array(M["steps"][7]["img"]).reshape(36, 64)                              # the view that opens and closes the talk: step 7 of a real trial, a gap straight ahead
S = {}
LESSONS = ((HUM, "copy the choice"), (RAT, "keep a map"), (FLY, "use the eyes"))
def badge(c, k, x, y, r, a=1., on=1.):                                             # the numbered lessons of the poster, in its colours
    col = LESSONS[k][0]; disc(c, x, y, r, mix(PANEL, col, on), a); disc(c, x, y, r, mix(DIM, col, on), a, 2.5); label(c, rf"\sffamily\bfseries {k + 1}", x, y + 1, round(r * 1.25), None if on > .5 else GREY, a=a)
def thread(c, t, have, earn):                                                      # top left in every scene: the lessons so far; a new one lights up when it is earned
    for k in range(3): z = at(t, earn, .7) if earn and k == have else float(k < have); pop = math.sin(math.pi * z) * 9 if earn and k == have else 0; badge(c, k, 62 + 58 * k, 66, 20 + pop, 1., z)
    if earn: label(c, LESSONS[have][1], 42, 116, 34, LESSONS[have][0], ax=0, wipe=at(t, earn + .3, .9), bold=True)
def scene(dur, have=None, earn=None, tint="open"):
    def w(f): g = (lambda c, t: (f(c, t), thread(c, t, have, earn))) if have is not None else (lambda c, t: f(c, t)); g.tint = tint; S[f.__name__] = (g, dur); return f
    return w
def view(c, x, y, w, a=1., img=None): h = w * 36 / 64; rect(c, x - w / 2 - 3, y - h / 2 - 3, w + 6, h + 6, GREY, a * .8, 4); image(c, VIEW if img is None else img, x - w / 2, y - h / 2, w, h, a)
def four(c, x, y, r, t, a0, cols, gap=.35, w=10):                                  # ahead, right, back, left around a point
    for k, (dx, dy) in enumerate(((0, -1), (1, 0), (0, 1), (-1, 0))): arrow(c, x + dx * r * gap, y + dy * r * gap, x + dx * r, y + dy * r, cols[k], 1, w, w * 3.4, at(t, a0 + k * .25, .6))


@scene(23)
def open_(c, t):
    j = (t - 3.4) / 5 * 149; z = at(t, 8.6, .9); m = at(t, 16.2, 1.4); x, y, w = 960 - 480 * m, 540 - 10 * m, 1920 - 1140 * m
    if m < 1 and z < 1: shot(c, "in", j, 0, 0, W, at(t, .1, .9))
    if z > 0: view(c, x, y, w, z); four(c, x, y + .0 * w, 250 - 60 * m, t, 11, [YEL] * 4, w=20 - 8 * m)
    def cap(tx, a, yy=965): (rect(c, 960 - 520, yy - 52, 1040, 104, BG, .72 * a, 18), label(c, tx, 960, yy, 58, a=a))
    cap("You are standing here.", inout(t, 1, 4, .6)); cap("This is all it sees.", inout(t, 9.2, 11, .5)); cap("Four possible moves. Which one?", inout(t, 11.8, 15.9, .6))
    label(c, "Same States,", 930, 360, 104, ax=0, bold=True, wipe=at(t, 17.2, 1)); label(c, "Different Choices", 930, 484, 104, YEL, ax=0, bold=True, wipe=at(t, 17.9, 1.2))
    for k, who in enumerate(("people", "rats", "a fly")): q = at(t, 19.2 + .35 * k, .6); bx = (962, 1222, 1440)[k]; badge(c, k, bx, 625, 28, q); label(c, who, bx + 42, 625, 46, LESSONS[k][0], ax=0, a=q)
    [label(c, q, 934, 706 + 46 * k, 36, ax=0, a=at(t, 20.4 + .2 * k)) for k, q in enumerate(("Human Decisions Improve", "Same-Goal Maze Transfer and Shape Forgetting", "and Vision--Language--Action Geometry"))]; label(c, r"Muhammad Y.\ Hakami \quad Elm \quad Vision4Neuro, WACV 2027", 934, 872, 32, GREY, ax=0, a=at(t, 21))


@scene(22, 0, tint="people")
def species(c, t):
    title(c, t, "Ask two species"); A = D["animals"]
    for k, (sp, col, who, x) in enumerate((("human", HUM, "18 people, in VR", 310), ("rat", RAT, "9 rats, in the real maze", 1070))):
        a = at(t, .8 + k * .3); R = Room(A["walk"], x - 20, 176, 580); R.movie(c, ("people", "rats")[k], min(1, max(0, (t - 2.2) / 7.5)), a); label(c, who, x + 270, 152, 40, col, a=a)
    [label(c, q, 1800, 570 + 38 * k, 34, GREY, a=at(t, 1.6)) for k, q in enumerate(("dark: floor", "taken out"))]
    b = at(t, 11); y = 930; glass(c, 280, 762, 1360, 300, b); X = lambda v: 360 + v * 46; poly(c, [(X(0), y), (X(26), y)], GREY, b, 2.5); [(poly(c, [(X(v), y - 7), (X(v), y + 7)], GREY, b, 2.5), label(c, rf"{v}\%", X(v), y + 34, 34, GREY, a=b)) for v in (0, 5, 10, 15, 20, 25)]
    label(c, r"moves that step back onto your own path", X(13), y + 92, 40, YEL, a=b)
    for k, (sp, col, x0) in enumerate((("human", HUM, 580), ("rat", RAT, 1340))):
        for j, v in enumerate(sorted(D["back"][sp])): f = at(t, 12 + k * 1.2 + j * .06, 1.1); disc(c, x0 + (X(v) - x0) * f, 730 + (y - 24 - 730) * f, 10, col, .85 * min(1, f * 3))
        mean = sum(D["back"][sp]) / len(D["back"][sp]); number(c, mean * at(t, 14.5 + k, 1.2), X(mean), y - 98, 78, col, "%", at(t, 14.5 + k, .5), dec=1)


@scene(27, 0, 21.5, tint="people")
def swap(c, t):
    title(c, t, "Keep the view. Swap the move."); A = D["swap"]; CH = {"ahead": 0, "right": 1, "back": 2, "left": 3}; im = np.array(M["steps"][3]["img"]).reshape(36, 64)
    label(c, r"$\displaystyle\max_\theta\;\sum_t\,\log\,\pi_\theta\big(\,{\color{yel}a_t}\,\big|\,x_t\big)$", 960, 245, 70, wipe=at(t, 1.2, 1.4))
    for k, (arm, col, cap, x, n) in enumerate((("human", HUM, "the person's move", 250, 22), ("legal", GREY, "any allowed move", 1090, 11))):
        a = at(t, 4 + k * 2.2); va = a; view(c, x + 115, 440, 230, va, VIEWH); label(c, r"$x_t$", x - 36, 440, 50, a=a); mv = [A["choice"]["move"]] if arm == "human" else A["choice"]["legal"]
        for j, q in enumerate(mv): dx, dy = ((0, -1), (1, 0), (0, 1), (-1, 0))[CH[q]]; arrow(c, x + 115 + dx * 14, 440 + dy * 14, x + 115 + dx * 58, 440 + dy * 58, YEL if arm == "human" else WHITE, 1, 9, 26, at(t, 4.8 + k * 2.2 + j * .15, .5))
        label(c, r"${\color{yel}a_t}=$ " + cap, x + 250, 440, 44, col, ax=0, a=a); R = Room(A["walk"], x + 30, 528, 450); R.movie(c, arm, min(1, max(0, (t - 9) / 6.5)), at(t, 8))
        number(c, n * at(t, 16, 1.2), x + 604, 690, 120, HUM if arm == "human" else GREY, a=at(t, 16, .4)); label(c, "of 30 arrive", x + 604, 780, 38, a=at(t, 16.6))
    z = at(t, 19); label(c, r"16 unseen rooms \quad people {\color{hum}\bfseries +9.9 points}, 16 of 16 rooms \quad rats {\color{rat}\bfseries +0.9}, no clear gain", 960, 1018, 46, a=z)
from PIL import Image as _I
VIEWH = np.asarray(_I.open(T.parents[1] / "poster/build/view_human.png").convert("L").resize((64, 36), _I.BOX)) / 255.


# ---------------------------------------------------------------- the network, reused in four scenes
X = dict(eye=140, pool=410, place=410, mlp1=700, mlp2=870, kc=1215, act=1670, map=1215); Y1, Y2 = 385, 775; UP = 16
def grid(c, v, x, y, u, rows, cols, col, a=1., hi=None, lo=0.):
    v = np.asarray(v, float).reshape(rows, cols); hi = hi or max(1e-9, np.abs(v).max()); x0, y0 = x - cols * u / 2, y - rows * u / 2; rect(c, x0 - 4, y0 - 4, cols * u + 8, rows * u + 8, PANEL, a, 5)
    for r in range(rows):
        for k in range(cols): q = max(0, min(1, (v[r, k] - lo) / (hi - lo))); rect(c, x0 + k * u + 1, y0 + r * u + 1, u - 2, u - 2, mix(LINE, col, q ** .6), a, 2 if u > 9 else 0)
def units(c, v, x, y, a=1., col=HUM, p=UP, reveal=1.):                            # 64 tanh units, blue for positive and red for negative
    for i, q in enumerate(v): r, k = i // 4, i % 4; disc(c, x + (k - 1.5) * p, y + (r - 7.5) * p, p * .42, mix(LINE, HUM if q > 0 else WHITE, min(1, abs(q)) ** .7), a * at(reveal, i / 90, .2))
def wires(c, W1, x0, y0, n0, x1, y1, n1, a, v=None, keep=90):                      # the strongest real weights between two layers
    if a <= 0: return
    W1 = np.asarray(W1).reshape(n1, n0); ix = np.argsort(-np.abs(W1).ravel())[:keep]; m = np.abs(W1).max()
    for i in ix: j, q = divmod(int(i), n0); poly(c, [(x0(q), y0(q)), (x1(j), y1(j))], HUM if W1[j, q] > 0 else WHITE, a * .45 * abs(W1[j, q]) / m, 1.6)
def waveof(G, op, g, n):                                                           # n sweeps of the map's own rule
    v = np.array(G, float); o = np.array(op).reshape(100, 4); nx = np.array([[(r + a) * 10 + k + b if 0 <= r + a < 10 and 0 <= k + b < 10 else r * 10 + k for a, b in MOVES] for r in range(10) for k in range(10)])
    for _ in range(n): v = np.maximum(np.array(G), g * np.where(o > 0, v[nx], 0).max(1))
    return v
KC = [((i % 64 - 31.5) * 7, (i // 64 - 15.5) * 7) for i in range(2048)]
def network(c, s, a=lambda k: 1., names=True, dim=lambda k: 1.):
    """One real decision s on its way through every layer. a(k): how far layer k is revealed."""
    x = s["x"]; g_ = a; a = lambda k: g_(k) * dim(k); e = lambda k, *p, **q: arrow(c, *p, GREY, a(k) * .9, 3.5, 15, g_(k), **q)
    view(c, X["eye"], Y1, 210, a("eye"), np.array(s["img"]).reshape(36, 64)); e("pool", X["eye"] + 112, Y1, X["pool"] - 118, Y1); grid(c, np.array(x[:144]) * .5 + .5, X["pool"], Y1, 13.5, 9, 16, WHITE, a("pool"), 1.)
    e("place", X["pool"], Y1 + 72, X["place"], Y2 - 122); grid(c, x[150:250], X["place"], Y2, 22, 10, 10, YEL, a("place"), 1.); ml = lambda q, p=UP: (X["mlp1"] + (q % 4 - 1.5) * p, Y1 + (q // 4 - 7.5) * p); m2 = lambda q, p=UP: (X["mlp2"] + (q % 4 - 1.5) * p, Y1 + (q // 4 - 7.5) * p)
    e("mlp1", X["pool"] + 116, Y1, X["mlp1"] - 44, Y1); e("mlp1", X["place"] + 118, Y2 - 70, X["mlp1"] - 30, Y1 + 142); wires(c, M["W2"], lambda q: ml(q)[0], lambda q: ml(q)[1], 64, lambda q: m2(q)[0], lambda q: m2(q)[1], 64, a("mlp2")); units(c, s["h1"], X["mlp1"], Y1, a("mlp1")); units(c, s["h2"], X["mlp2"], Y1, a("mlp2"))
    e("kc", X["mlp2"] + 42, Y1, X["kc"] - 236, Y1); rect(c, X["kc"] - 230, Y1 - 118, 460, 236, PANEL, a("kc"), 5); on = set(s["kc"])
    if a("kc") > 0:
        rgba(c, LINE, a("kc")); [c.rectangle(X["kc"] + p - 1.5, Y1 + q - 1.5, 3, 3) for p, q in KC]; c.fill(); [(glow(c, X["kc"] + KC[i][0], Y1 + KC[i][1], 10, PUR, a("kc")), disc(c, X["kc"] + KC[i][0], Y1 + KC[i][1], 3.6, WHITE, a("kc"))) for i in on]
    e("map", X["place"] + 118, Y2, X["map"] - 122, Y2); v = np.array(s["v"]); grid(c, v / v.max(), X["map"], Y2, 22, 10, 10, FLY, a("map"), 1.); gx, gy = X["map"] - 110, Y2 - 110; q = int(np.argmax(x[150:250])); disc(c, gx + (q % 10 + .5) * 22, gy + (q // 10 + .5) * 22, 6, WHITE, a("map"))
    for i, (op, ii) in enumerate(zip(s["open"], range(400))):                         # links the map has closed after a bump (or a warning from the eye)
        r, k = (i // 4) // 10, (i // 4) % 10; dr, dk = MOVES[i % 4]
        if not op and 0 <= r + dr < 10 and 0 <= k + dk < 10: rect(c, gx + (k + dk) * 22 + 2, gy + (r + dr) * 22 + 2, 18, 18, YEL, a("map"), 3, 3)
    e("act", X["kc"] + 236, Y1, X["act"] - 70, 560); e("act", X["map"] + 122, Y2, X["act"] - 70, 620)
    for k, (nm, ar) in enumerate(zip(("S", "N", "E", "W"), ((0, 1), (0, -1), (1, 0), (-1, 0)))):
        yy = 470 + k * 80; p = s["p"][k]; disc(c, X["act"] - 20, yy, 28, mix(PANEL, YEL, p), a("act")); disc(c, X["act"] - 20, yy, 28, GREY, a("act"), 2); arrow(c, X["act"] - 20 - ar[0] * 13, yy - ar[1] * 13, X["act"] - 20 + ar[0] * 15, yy + ar[1] * 15, mix(WHITE, BG, p), a("act"), 4, 12); rect(c, X["act"] + 24, yy - 9, 150 * p, 18, YEL, a("act"), 0)
def frames(c, z):                                                                # how each layer got its weights
    for k in ("mlp1", "mlp2"): rect(c, X[k] - 44, Y1 - 140, 88, 280, HUM, z * .9, 10, 3)
    rect(c, X["kc"] - 236, Y1 - 124, 472, 248, FLY, z * .9, 10, 3); rect(c, X["map"] - 118, Y2 - 118, 236, 236, FLY, z * .9, 10, 3); rect(c, X["pool"] - 116, Y1 - 69, 232, 138, GREY, z * .9, 8, 3); rect(c, X["place"] - 118, Y2 - 118, 236, 236, GREY, z * .9, 8, 3)
LAYERS = dict(eye=("camera", r"$64\times 36$ pixels", None), pool=("eye", r"$2304\to 144$", "average pooling"), place=("place filter", r"$64+4\to 100$", "recurrent state-space filter"), mlp1=("MLP 1", r"$252\to 64$", "tanh"), mlp2=("MLP 2", r"$64\to 64$", "tanh"), kc=("Kenyon cells", r"$64\to 2048$, top 71 fire", "sparse layer, one spike each"), map=("goal map", r"$100\to 4$", "recurrent max-pooling: value iteration"), act=("action", r"$4$ moves, softmax", None))


@scene(34, 1, tint="machine")
def network_(c, t):
    title(c, t, "What is inside?"); T0 = dict(eye=1.2, pool=3, place=5.2, mlp1=8, mlp2=9.4, kc=11.6, map=14.6, act=17.6); a = lambda k: at(t, T0[k], 1.); i = 0 if t < 22 else min(7, int((t - 22) / .95)); s = M["steps"][i]; network(c, s, a)
    for k, (n, sh, op) in LAYERS.items():
        low = k in ("place", "map"); yy = Y2 + 140 if low else 800 if k == "act" else Y1 - 205 if k in ("mlp1", "mlp2", "kc") else Y1 - 170; x = X[k] + (30 if k == "act" else 0); b = at(t, T0[k] + .4)
        label(c, n, x, yy, 38, {"kc": PUR, "map": FLY, "place": YEL, "act": YEL}.get(k), a=b, bold=True); label(c, sh, x, yy + 37, 29, GREY, a=b)
        if op: label(c, op, x, yy + 70 if low else Y1 + {"pool": -98, "kc": 146}.get(k, 158), 29, WHITE, a=b)
    z = at(t, 19.4); frames(c, z)
    for x, col, tx in ((330, GREY, "built by hand, fixed"), (800, HUM, "backpropagation, then frozen"), (1380, FLY, "local rules, learns on the spot")): disc(c, x, 1050, 10, col, z); label(c, tx, x + 24, 1050, 34, col, ax=0, a=z)


# ---------------------------------------------------------------- act 2: where is the goal?
K = D["know"]; COLS = (("eye", "eye", None), ("place", "place filter", YEL), ("mlp1", "MLP 1", None), ("mlp2", "MLP 2", None), ("kenyon", "Kenyon cells", PUR), ("map", "goal map", FLY))
PEAK = dict(where="place", wall="eye", new="map")
def know(c, t, t0, rows=("where", "wall", "new"), a=1.):
    Q = dict(where="Where am I?", wall="Is the way blocked?", new="Goal moved. Which way?"); dim = 1 - .74 * at(t, 15.5, 1.2)
    for j, (_, n, col) in enumerate(COLS): label(c, n, 650 + j * 225, 205, 36, col, a=a * at(t, .8 + j * .12), bold=True)
    for i, q in enumerate(rows):
        y = 350 + i * 235; b = a * at(t, t0[i]); ch = K["chance"][q][0]; label(c, Q[q], 60, y - 18, 38, ax=0, a=b); label(c, rf"chance {ch:.0f}\%", 60, y + 32, 32, GREY, ax=0, a=b)
        for j, (k, _, _) in enumerate(COLS):
            v = K[k][q][0]; f = max(0, (v - ch) / (100 - ch)); g = a * at(t, t0[i] + .5 + j * .25); x = 650 + j * 225; blind = (q, k) == ("wall", "map"); g *= 1 if k == PEAK[q] or blind else dim
            rect(c, x - 92, y - 92, 184, 184, mix(PANEL, GRN, f ** 1.2 * .8), g, 14); rect(c, x - 92, y - 92, 184, 184, mix(LINE, GRN, f), g, 14, 2.5); number(c, v, x, y, 58, WHITE if f > .12 else GREY, "%", g)
            if k == PEAK[q] or blind: rect(c, x - 102, y - 102, 204, 204, FIRE if blind else YEL, a * at(t, 15.5 + .8 * blind), 18, 6)
@scene(24, 1, tint="machine")
def layers(c, t):
    title(c, t, "What does each layer know?"); know(c, t, (2, 6.5, 11.5)); label(c, r"Only the map follows a moved goal, after {\color{yel}one} reward. {\color{fly}It is blind to the gaps.}", 960, 1015, 48, a=at(t, 17)); label(c, "linear reader, unseen rooms, 5 agents", 960, 132, 32, GREY, a=at(t, 2))


@scene(24, 1, 20.5, tint="rat")
def forget(c, t):
    title(c, t, "Move the goal. Then ask for the old one."); A = D["old"]
    for k, (kind, col, who, x, n, eq, why) in enumerate((("ppo", PPO, "PPO: the goal lives in the weights", 240, 11, r"$W \leftarrow W + \Delta W$", "new overwrites old"), ("bl8s", FLY, "our circuit: the goal lives on a map", 1120, 90, r"$G(s) \leftarrow \max\big(G(s),\, \eta\,K(s, s_{\rm goal})\big)$", "new sits beside old"))):
        a = at(t, .8); R = Room(A["walk"], x, 205, 570); m = at(t, 3.5); R.movie(c, "plain", 0, a); R.movie(c, ("ppo", "goalmap")[k], min(1, max(0, (t - 10.5) / 7.3)), m); label(c, who, x + 280, 165, 40, col, a=a); gx, gy = R.xy(A["moved"], z=.34)
        label(c, eq, x + 280, 832, 46, a=at(t, 5 + k * 1.6)); label(c, why, x + 280, 890, 38, GREY, a=at(t, 5.8 + k * 1.6))
        for (px, py), w_, q in ((R.xy(A["goal"], z=.4), "old", at(t, 1.6)), ((gx, gy), "new", m)): rect(c, px - 106, py - 21, 72, 42, BG, q * .85, 8); label(c, w_, px - 70, py, 34, YEL, a=q)
        number(c, n * at(t, 18, 1.2), x + 150, 968, 96, col, a=at(t, 18, .4)); label(c, r"of 90 find the old goal", x + 240, 950, 38, ax=0, a=at(t, 18.6)); m4 = A["means"]["familiar_trained_room"][k]; label(c, rf"all rooms: {m4:.0f}\%", x + 240, 994, 34, GREY, ax=0, a=at(t, 19.4))
    label(c, rf"the choices matter here too: with PPO, people's choices keep {D['keep']['human_bc']:.0f}\% of the old goal, random moves {D['keep']['human_legal_uniform']:.0f}\%", 960, 1050, 32, HUM, a=at(t, 21))


@scene(27, 2, tint="rat")
def write(c, t):
    title(c, t, "Write it on a map. Let it spread."); R = Room(M["walk"], 100, 270, 620); R.movie(c, "hill", (min(t, 19.4) - 1.5) / 17.9, at(t, .5, .9)); h, _ = hill.state(M, min(t, 19.)); ox, oy = R.xy((5, 6), z=h[56] + .1); q = at(t, 7.4)
    rect(c, ox - 40, oy + 40, 262, 50, BG, q * .85, 8); label(c, "from its old room", ox + 91, oy + 65, 32, YEL, a=q); label(c, r"$v(s)\;=\;\max\Big(\,G(s),\;\;\gamma\max_{s'\sim s} v(s')\Big)$", 430, 178, 42, wipe=at(t, 3.4, 1.4)); glass(c, 838, 128, 1052, 880, at(t, 13))
    label(c, r"A reward writes a bump. It spreads. Walk uphill.", 430, 985, 36, GREY, a=at(t, 6)); x0, y0 = 900, 890; cols = [PPO, FLY, FLY, FLY, FLY]; names = (("PPO", "backprop"), ("habit cells", "dopamine"), ("+ goal", "map"), ("+ dopamine", "dip"), ("+ one spike", "per cell"))
    label(c, r"goals reached, average of four tests, 90 runs per bar", 1380, 170, 36, GREY, a=at(t, 13)); poly(c, [(x0 - 20, y0), (1860, y0)], GREY, at(t, 13), 2.5)
    for k, ((_, val), nm, col) in enumerate(zip(D["ladder"], names, cols)):
        b = at(t, 14 + k * 1.9, 1.2); x = x0 + 95 + k * 190; h = val * 6.2 * b; rect(c, x - 62, y0 - h, 124, h, col, 1 if b > 0 else 0, 4); number(c, val * b, x, y0 - h - 40, 58, col, "%", at(t, 14 + k * 1.9, .3)); [label(c, w, x, y0 + 36 + j * 38, 32, a=at(t, 14 + k * 1.9, .4)) for j, w in enumerate(nm)]


@scene(27, 2, tint="rat")
def life(c, t):
    title(c, t, "One life, eight goals"); A = D["life"]; R = Room(A["walk"], 120, 180, 575); g = min(7, max(0, int((t - 1.5) / 2))); u = min(1, max(0, (t - 1.5) / 2 - g)) if t < 17.5 else 1; glass(c, 850, 128, 1040, 640, at(t, 1)); glass(c, 80, 790, 1790, 250, at(t, 19))
    R.movie(c, "life", (g * 44 + 43 * min(1, u / .86)) / 351, at(t, .6))
    for k, q in enumerate(A["goals"]): b = at(t, 1.5 + 2 * k, .4) * (k != g); x, y = R.xy(q, z=.34); disc(c, x, y, 15, BG, b * .8); label(c, str(k + 1), x, y, 28, YEL, a=b)
    x0, x1, y0, y1 = 920, 1720, 660, 230; XX = lambda k: x0 + k * (x1 - x0) / 7; YY = lambda v: y0 + (y1 - y0) * v / 100; b = at(t, 1)
    for v in (0, 50, 100): poly(c, [(x0 - 30, YY(v)), (x1 + 30, YY(v))], LINE, b, 2); label(c, rf"{v}\%", x0 - 50, YY(v), 32, GREY, ax=1, a=b)
    for k in range(8): label(c, str(k + 1), XX(k), y0 + 36, 32, GREY, a=b)
    label(c, "goals learned so far", (x0 + x1) / 2, y0 + 78, 34, GREY, a=b); label(c, "share of them still reached, 24 lives", (x0 + x1) / 2, 170, 36, GREY, a=b); pr = min(1, max(0, (t - 3.2) / 14.2)); 
    for nm, col in (("ppo_replay", PPO), ("curious", FLY)):
        P = [(XX(k), YY(v)) for k, v in enumerate(A["curve"][nm])]; poly(c, P, col, 1, 6, pr + .001 * (t > 2)); [disc(c, *q, 9, col, at(pr, k / 7 - .01, .02)) for k, q in enumerate(P)]
    z = at(t, 18); number(c, A["curve"]["curious"][-1], 1806, YY(81), 60, FLY, "%", z); number(c, A["curve"]["ppo_replay"][-1], 1806, YY(34), 60, PPO, "%", z)
    for j, (nm, col, who) in enumerate((("curious", FLY, "our circuit"), ("ppo_replay", PPO, "PPO with replay"))):
        y = 900 + j * 105; label(c, who, 110, y, 38, col, ax=0, a=at(t, 19)); 
        for k, v in enumerate(A["end"][nm]): b = at(t, 19.4 + k * .18 + j * .5, .5); x = 560 + k * 165; disc(c, x, y, 38, LINE, b, 8); disc(c, x, y, 38, col, b * (v > 0), 8, v / 30 * b); label(c, str(v), x, y, 34, a=b)
    label(c, "goal", 560 - 80, 830, 30, GREY, ax=1, a=at(t, 19)); [label(c, str(k + 1), 560 + k * 165, 830, 30, GREY, a=at(t, 19)) for k in range(8)]; label(c, "of 30", 1815, 950, 34, GREY, a=at(t, 21))


VL = D["vla"]
@scene(29, 3, tint="brain")
def vla(c, t):
    title(c, t, "Vision, language, action"); base = 800
    def bars_(x0, rows, top, t0, fmt="%", dec=0, wd=130, gap=172):
        for k, (nm, v, col) in enumerate(rows): z = at(t, t0 + 1.1 * k, 1.); x = x0 + k * gap; h = 330 * v / top * z; rect(c, x, base - h, wd, h, col, 1, 8); number(c, v * z, x + wd / 2, base - h - 40, 58, col, fmt, z, dec=dec); [label(c, q, x + wd / 2, base + 34 + 34 * r, 31, col if col != GREY else None, a=at(t, t0 + 1.1 * k - .4)) for r, q in enumerate(nm.split("|"))]
        poly(c, [(x0 - 24, base), (x0 + gap * (len(rows) - 1) + wd + 24, base)], GREY, at(t, t0 - .5), 2.5)
    for k, (x, head, sub_, t0) in enumerate(((50, "one view, put into words", "gives the next move", .8), (665, "walking on views alone", "does not give the route", 8.6), (1280, "two networks, no pairs given", "same choices, same geometry", 16.6))): a = at(t, t0); glass(c, x, 140, 590, 760, a); label(c, head, x + 295, 190, 40, a=a); label(c, sub_, x + 295, 240, 36, YEL, a=at(t, t0 + 4.4))
    a = at(t, 1.2); view(c, 345, 345, 230, a); bars_(50 + 143, (("best|guess", VL["guess"], GREY), ("the view,|in words", VL["read"], GRN)), 100, 2.6); label(c, "next move right", 345, 435, 30, GREY, a=at(t, 2.2))
    label(c, "goal reached, the same rooms", 960, 320, 30, GREY, a=at(t, 9.2)); bars_(665 + 58, (("random|moves", VL["random"], GREY), ("views|and words", VL["views"], WHITE), ("its own|choices", VL["own"], HUM)), 60, 10)
    label(c, r"mismatch when lined up, 0.5 is chance", 1575, 320, 30, GREY, a=at(t, 17.2)); bars_(1280 + 58, (("view|and move", VL["view_act"], GREY), ("people's|and rats'", VL["rats"], RAT), ("people's,|twice", VL["same"], HUM)), .75, 18, "", 2)
    label(c, r"The view holds the move. {\color{hum}\bfseries The choice holds the route.}", 960, 985, 60, wipe=at(t, 23, 1.6))


# ---------------------------------------------------------------- act 3: is it a real map?
BR = D["brain"]; KY = BR["keys"]; arm = lambda k: 3 if k // 10 == 6 else {2: 0, 4: 1, 6: 2}[k % 10]; AC = (hexa("e0b341"), hexa("e58fb0"), hexa("7fbf6a"), GREY)
def track(c, xy, x, y, u, a=1., r=10, lw=4):
    at_ = {k: (x + (p - 4) * u, y - (q + 4) * u) for k, (p, q) in zip(KY, xy)}
    for k in KY:
        for d in (1, 10):
            if k + d in at_ and (d == 10 or k // 10 == 6): poly(c, [at_[k], at_[k + d]], DIM, a, lw)
    for k in KY: disc(c, *at_[k], r + 3, BG, a); disc(c, *at_[k], r, AC[arm(k)], a)
TRUE = [(k % 10, -(k // 10)) for k in KY]
@scene(25, 3, tint="brain")
def shape(c, t):
    title(c, t, "Is it a real map?"); m = at(t, 4.5, 1.5); g = at(t, 7, 3.5)
    label(c, "seven rats ran this track while their hippocampus was recorded", 960, 640, 42, GREY, a=at(t, 1.6) * (1 - at(t, 4.2, .5))); label(c, r"the track, rebuilt from neural similarity alone \quad {\color{w}$R^2$}", 960, 625, 40, GREY, a=at(t, 6))
    for k, (key, nm, col) in enumerate((("CA1", "rats' cells", RAT), ("place map", "our map", FLY), ("PPO", "PPO", PPO), ("Kenyon cells", "our habit cells", GREY))):
        G = BR["group"][key]; x = 960 + (270 + k * 460 - 960) * m; y = 360 - 5 * m; P = [(p[0] + (q[0] - p[0]) * g, p[1] + (q[1] - p[1]) * g) for p, q in zip(TRUE, G["xy"])]; track(c, P, x, y, 62 - 17 * m, at(t, .8) if k == 0 else m, 12, 4); label(c, nm, x, 168, 40, col, a=m); number(c, G["r2"] * at(t, 10.5, 1), x, 545, 70, col if col != WHITE else WHITE, a=at(t, 10.5, .4), dec=2)
    for j, (b, who) in enumerate((("CA1", "7 rats: likeness to hippocampus"), ("hippocampus", "11 patients: likeness to hippocampus"))):
        x = 420 + j * 900; z = at(t, 13 + j * 2.6); label(c, who, x - 270, 715, 38, ax=0, a=z)
        for i, (key, nm, col) in enumerate((("place map", "our map", FLY), ("untrained", "untrained net", GREY), ("Kenyon cells", "habit cells", GREY))): v = BR["sim"][b][key]; y = 788 + i * 72; q = at(t, 13.6 + j * 2.6 + i * .25); label(c, nm, x - 20, y, 34, col, ax=1, a=z); rect(c, x, y - 21, 700 * v * q, 42, col, 1, 3); number(c, v, x + 700 * v * q + 16, y, 36, col, a=q, ax=0, dec=2); (label(c, "nearly ties", x + 700 * v + 108, y, 34, YEL, ax=0, a=at(t, 20)) if (j, i) == (0, 1) else None)


SEQ = [(0, j) for j in range(len(BR["trips"][0]["cell"]))] + [(1, j) for j in range(len(BR["trips"][1]["cell"]))]; _e = next((i, j) for i, q in enumerate(BR["trips"]) for j in range(len(q["cell"])) if sum(q["CA1"][a][j] == q["truth"][a][j] for a in BR["sentences"]) == 2); SEQ += [(_e[0], j) for j in range(_e[1] + 1)]
@scene(26, 3, tint="brain")
def words(c, t):
    title(c, t, "One reader, two minds"); i, j = SEQ[min(len(SEQ) - 1, max(0, int((t - 3) / (14 / len(SEQ)))))]; q = BR["trips"][i]; a = at(t, .8); u = 74; P = {k: (330 + (k % 10 - 4) * u, 360 + (k // 10 - 4) * u) for k in KY}
    for k in KY:
        for d in (1, 10):
            if k + d in P and (d == 10 or k // 10 == 6): poly(c, [P[k], P[k + d]], mix(BG, AC[3 if k // 10 == 6 else arm(k)], .45), a, 40)
    poly(c, rounded([P[k] for k in q["cell"][:j + 1]]), WHITE, .9, 6); disc(c, *P[q["cell"][j]], 18, WHITE, a); label(c, "a rat, on trips the reader never saw", 330, 168, 34, GREY, a=a)
    label(c, rf"its {BR['units']} hippocampal cells", 330, 610, 36, WHITE, a=a)
    for k, v in enumerate(q["act"][j]): x, y = 330 + (k % 7 - 3) * 62, 675 + k // 7 * 62; disc(c, x, y, 6, LINE, a); (glow(c, x, y, 14 + 4 * v, YEL, a), disc(c, x, y, 7 + 2.4 * v, WHITE, a)) if v else None
    label(c, r"$\text{words}\;=\;A\,\cdot\,\text{cells}$", 1190, 175, 50, wipe=at(t, 1.6, 1.2)); label(c, "one linear map, fitted on 100 labelled moments", 1190, 238, 32, GREY, a=at(t, 2.4))
    short = lambda q_: q_.rstrip(".").replace("It is in the ", "").replace("It moves ", "").replace("The reward is ", "")
    for n, nm in enumerate(("arm", "heading", "reward")): label(c, nm, 925, 402 + n * 78, 38, GREY, ax=1, a=at(t, 3))
    for m, (w, who, col, x) in enumerate((("CA1", "the rat's cells", RAT, 960), ("circuit", "our circuit", FLY, 1420))):
        b = at(t, 3 + m * .6); label(c, who, x + 210, 325, 42, col, a=b)
        for n, s_ in enumerate(BR["sentences"]): ok = q[w][s_][j] == q["truth"][s_][j]; y = 402 + n * 78; rect(c, x, y - 33, 420, 66, PANEL, b, 8); label(c, short(BR["sentences"][s_][q[w][s_][j]]), x + 22, y, 40, ax=0, a=b); label(c, r"$\checkmark$" if ok else r"$\times$", x + 385, y, 46, GRN if ok else RAT, a=b)
    for n, (s_, nm, ch) in enumerate((("arm", "which arm", 25), ("heading", "which way", 25), ("well", "reward near", 50))):
        x = 880 + n * 370; z = at(t, 17.5 + n * .5); 
        for m, (v, col) in enumerate(((ch, DIM), (BR["read"]["CA1"][s_], RAT), (BR["read"]["circuit"][s_], FLY))): h = 2.7 * v * z; rect(c, x - 130 + m * 92, 985 - h, 80, h, col, 1, 4); number(c, v * z, x - 90 + m * 92, 985 - h - 26, 38, col if col != DIM else GREY, "%", z)
        label(c, nm, x, 1018, 36, a=z)
    label(c, "read right on unseen trips, 7 rats.  Grey: chance", 1250, 632, 34, GREY, a=at(t, 17.5))


@scene(25, 3, tint="medicine")
def damage(c, t):
    title(c, t, "Now damage the map"); A = D["damage"]
    for k, (s_, nm) in enumerate((("0", "map intact"), ("0.2", r"20\% silent"), ("0.4", r"40\% silent"))):
        d = A["runs"][s_]; x = 130 + k * 600; R = Room(A["walk"], x - 5, 160, 440); t0 = 1 + k * 4.2; a = at(t, t0); R.movie(c, ("dmg0", "dmg20", "dmg40")[k], min(1, max(0, (t - t0 - 1) / 2.8)), a); label(c, nm, x + 215, 632, 38, GREY if k else None, a=a); z = at(t, t0 + 3.4); number(c, d["ok"] * z, x + 150, 705, 92, FLY, a=z); label(c, "of 90 arrive", x + 220, 712, 36, ax=0, a=z)
    x0, x1, y0, y1 = 620, 1360, 1010, 800; XX = lambda v: x0 + v * (x1 - x0); YY = lambda v: y0 + (y1 - y0) * v / 60; b = at(t, 14.5); glass(c, 160, 768, 1720, 300, b)
    for v in (0, 30, 60): poly(c, [(x0, YY(v)), (x1, YY(v))], LINE, b, 2); label(c, rf"{v}\%", x0 - 16, YY(v), 30, GREY, ax=1, a=b)
    for nm, col in (("habit", GREY), ("map", FLY)): poly(c, [(XX(s_), YY(v)) for s_, v in zip(A["shares"], A["curve"][nm])], col, 1, 6, at(t, 15.5, 4))
    label(c, "moves that step back", 530, 905, 36, YEL, ax=1, a=b); label(c, "share of cells silenced", (x0 + x1) / 2, 1046, 32, GREY, a=b); label(c, "map cells", 1380, YY(53), 36, FLY, ax=0, a=at(t, 19)); label(c, "habit cells", 1380, YY(9), 36, GREY, ax=0, a=at(t, 19)); label(c, "silenced at random, in a model", 1380, 900, 32, GREY, ax=0, a=at(t, 20)); label(c, "not how disease spreads", 1380, 938, 32, GREY, ax=0, a=at(t, 20))


@scene(24, 3, tint="medicine")
def medicine(c, t):
    title(c, t, "Where medicine could use this")
    for k, (h, sub, nx) in enumerate((("Memory clinics", "one number: steps back", "next: test it in patients"), ("Learning from experts", "same case, whose decision?", "next: swap clinical decisions"), ("Implants and wearables", "learn the new, keep the old", "next: run it on a chip"))): x = 60 + k * 615; a = at(t, .8 + k * 5.5); rect(c, x, 160, 570, 780, PANEL, a, 16); label(c, h, x + 285, 212, 43, PUR, a=a, bold=True); label(c, sub, x + 285, 278, 38, a=at(t, 1.6 + k * 5.4)); label(c, nx, x + 285, 896, 38, YEL, a=at(t, 4.5 + k * 5.5))
    X0 = lambda v: 110 + v * 7.9; b = at(t, 1.6); poly(c, [(X0(0), 770), (X0(60), 770)], GREY, b, 2.5); [label(c, rf"{v}\%", X0(v), 806, 32, GREY, a=b) for v in (0, 20, 40, 60)]
    for j, (vs, col, nm, lx) in enumerate(((D["back"]["human"], HUM, "people", 190), (D["back"]["rat"], RAT, "rats", 320), ([D["damage"]["curve"]["map"][i] for i in (0, 3, 4, 5)], PUR, r"model: intact $\to$ 40\% silent", 160))): y = 400 + j * 135 + 30 * (j == 2); [disc(c, X0(v), y, 15, col, .85 * at(t, 2 + j * .6 + i * .05, .4)) for i, v in enumerate(vs)]; label(c, nm, lx, y - (0 if j < 2 else 58), 38 if j < 2 else 34, col, ax=0, a=at(t, 2.3 + j * .6)); (arrow(c, X0(vs[0]), y, X0(vs[-1]) + 62, y, col, at(t, 3.6, 1), 5, 24) if j == 2 else None)
    for j, (dirs, col, nm) in enumerate(((["right"], YEL, "the expert's"), (["ahead", "right", "back", "left"], WHITE, "any allowed one"))): y = 425 + j * 275; g = at(t, 7.5 + j * 1.4); view(c, 960, y, 350, g, VIEWH); [arrow(c, 960 + dx * 20, y + dy * 20, 960 + dx * 82, y + dy * 82, col, 1, 13, 36, g) for n, (dx, dy) in dict(ahead=(0, -1), right=(1, 0), back=(0, 1), left=(-1, 0)).items() if n in dirs]; label(c, nm, 960, y + 128, 36, col, a=g)
    e = at(t, 12.4); mm = D["old"]["means"]
    for j, (key, nm) in enumerate((("moved_trained_room", "new goal"), ("familiar_trained_room", "old goal"))):
        for m, col in enumerate((PPO, FLY)): v = mm[key][m]; z = at(t, 13 + j * .7 + m * .3); x = 1360 + j * 250 + m * 102; rect(c, x, 745 - 3.1 * v * z, 92, 3.1 * v * z, col, 1, 4); number(c, v * z, x + 46, 745 - 3.1 * v * z - 28, 42, col, "%", z)
        label(c, nm, 1457 + j * 250, 776, 36, a=e)
    label(c, r"{\color{ppo}PPO} \quad {\color{fly}our circuit}", 1575, 338, 36, a=e); label(c, r"71 of 2{,}048 cells fire a step", 1575, 838, 34, GREY, a=at(t, 15))
    label(c, r"Computer models only: no patients tested, no chip yet \quad {\color{dim}Kawabata 2026, Segen 2025, Kim 2025}", 960, 1005, 36, GREY, a=at(t, 18))


# ---------------------------------------------------------------- act 4: what is missing?
@lru_cache(8)
def jpg(p, w=None): return picture(p, w)
EY = {k: v for k, v in np.load(T / "fly_eye.npz").items()}; EY["y"] = (EY["y"] - EY["y"].min()) / (EY["y"].max() - EY["y"].min())
def compound(c, i, x, y, w, a=1.):
    """Both eyes at video frame i of the run: green-reading and blue-reading facets, orange where the neuron behind one fires."""
    for e in (0, 1):
        for k in range(721):
            v = ((30 + int(EY["lum"][i, e, k]) * 1.75) / 255) ** .62; col = FIRE if EY["fires"][i, e, k] else tuple(min(1, v * q) for q in ((.55, .78, 1) if EY["pale"][k] else (.86, 1, .5))); px, py = x + e * w * 1.09 + EY["x"][k] * w, y + EY["y"][k] * w * .94; r = w * .0236
            c.new_path(); [c.line_to(px + r * math.sin(q * math.pi / 3), py - r * math.cos(q * math.pi / 3)) for q in range(6)]; c.close_path(); rgba(c, col, a); c.fill()
def wallcells(c, p, x, y, k=1., a=1.):                                             # five wall neurons around the fly, seen from above
    for q, g in zip(p, (-90, -45, 0, 45, 90)):
        th = math.radians(90 + g); f = q > .5; dx, dy = math.cos(th), -math.sin(th); poly(c, [(x + 36 * k * dx, y + 36 * k * dy), (x + 98 * k * dx, y + 98 * k * dy)], FIRE if f else DIM, a, (12 if f else 5) * k); disc(c, x + 110 * k * dx, y + 110 * k * dy, (17 if f else 10) * k, FIRE if f else DIM, a)
    c.save(); c.translate(x, y); c.scale(1, 1.6); disc(c, 0, 0, 16 * k, GREY, a); c.restore()
def shade(c, y0, y1, a=1.): g = cairo.LinearGradient(0, y0, 0, y1); g.add_color_stop_rgba(0, *BG, .94 * a); g.add_color_stop_rgba(.55, *BG, .7 * a); g.add_color_stop_rgba(1, *BG, 0); c.set_source(g); c.rectangle(0, min(y0, y1), W, abs(y1 - y0)); c.fill()
TU = D["tu93"]
@lru_cache(64)
def game(k):
    """The official game's own screen after move k of the fly's walk."""
    v = EY["pal"][EY["game"][k]]; b = np.zeros((64, 64, 4), np.uint8); b[..., :3] = v[..., ::-1]; return cairo.ImageSurface.create_for_data(bytearray(b.tobytes()), cairo.FORMAT_RGB24, 64, 64)
def screen(c, k, x, y, w, a=1.):
    rect(c, x - 10, y - 10, w + 20, w + 20, (.02, .02, .03), a, 14); c.save(); c.translate(x, y); c.scale(w / 64, w / 64); c.set_source_surface(game(k), 0, 0); c.get_source().set_filter(cairo.FILTER_NEAREST); c.rectangle(0, 0, 64, 64); c.clip(); c.paint_with_alpha(a); c.restore(); rect(c, x - 10, y - 10, w + 20, w + 20, GREY, a * .8, 14, 2.5)
@scene(31, 2, 28, tint="fly")
def fly(c, t):
    m = at(t, 10.4, 1.1); F = frames_of("fly")
    if m < 1: shot(c, "fly", t * 30, 0, 0, W, at(t, .1, .7) * (1 - m)); shade(c, 0, 190, 1 - m); shade(c, H, H - 230, 1 - m)
    title(c, t, "The fly solves a real level"); 
    for tx, a in ((r"A real ARC-AGI-3 level: from {\color{hum}blue} to {\color{grn}green}.", inout(t, .7, 3.4, .4)), ("The body: scanned from a real fly.", inout(t, 3.7, 6., .4)), ("The brain part that scores smells: scanned too.", inout(t, 6.2, 8., .3)), (r"{\color{fly}\bfseries 721} facets per eye", inout(t, 8.2, 10.3, .3))): label(c, tx, 960, 985, 56, a=a)
    if m <= 0: return
    u = min(1, max(0, (t - 11.6) / 11)); n = len(frames_of("tu_fearoff")); i = min(len(EY["p"]) - 1, int(u * len(EY["p"]))); k = int((EY["t_of"] <= u + 1e-9).sum()) - 1; fire = (EY["p"] > .5).sum(1); k_ = int(np.argmax(np.where((fire >= 1) & (fire <= 3), EY["fires"].sum((1, 2)), 0))); near_ = t > 24.4; i = k_ if near_ else i; done = u >= 1
    shot(c, "tu_fearoff", u * (n - 1), -10, 128, 985, m); label(c, "the same level in 3-D, the fly walking", 470, 985, 40, FLY, a=m); label(c, "walls drawn low", 470, 1032, 30, GREY, a=m)
    glass(c, 962, 128, 430, 880, m); label(c, "the official 2-D game", 1177, 172, 38, a=m); screen(c, len(EY["game"]) - 1 if done else k, 1007, 212, 340, m); label(c, "playing the same moves", 1177, 596, 32, GREY, a=m); label(c, str(TU["shown"] if done else k), 1165, 700, 120, FLY, ax=1, a=m, bold=True); label(c, "moves", 1185, 718, 44, ax=0, a=m); z = at(t, 23, .6); rect(c, 1007, 782, 340, 84, GRN, .22 * z, 14); rect(c, 1007, 782, 340, 84, GRN, z, 14, 4); label(c, "LEVEL SOLVED", 1177, 825, 36, GRN, a=z, bold=True)
    w3 = [q for q in TU["level1"]["fearoff"] if q[3]]; label(c, f"best possible: {TU['best']}, allowed: {TU['allowed']}", 1177, 905, 29, GREY, a=at(t, 24)); label(c, f"{len(w3)} of {len(TU['level1']['fearoff'])} runs solved", 1177, 955, 38, a=at(t, 24.6))
    glass(c, 1412, 128, 490, 880, m); label(c, r"stereo spiking eyes: {\color{fire}orange fires}", 1657, 172, 32, a=m); compound(c, i, 1432, 212, 218, m); wallcells(c, EY["p"][i], 1657, 590, 1.05, m); label(c, "five wall neurons, ours", 1657, 640, 32, FLY if near_ else GREY, a=m)
    A = TU["analysis"]; z0 = at(t, 25); label(c, "headings into a wall", 1657, 720, 34, GREY, a=z0); label(c, "every 10 seconds, 9 mazes", 1657, 758, 30, GREY, a=z0); vb, ve = (A["flies"][q]["wall_headings_per10s"] for q in ("blind", "both")) if A else (2., 1.); label(c, "DRAFT", 1657, 960, 60, RAT, a=0. if A else 1.)
    for r, (nm, v, col) in enumerate((("no eyes", vb, GREY), ("eyes", ve, FLY))): z = at(t, 25.4 + r * .9); y = 796 + r * 82; label(c, nm, 1548, y + 30, 36, col if r else None, ax=1, a=z); rect(c, 1564, y, 190 * v / vb * z, 58, col, 1, 6); number(c, v * z, 1564 + 190 * v / vb * z + 12, y + 30, 46, col, a=z, ax=0, dec=1)


def _ls():                                                                          # the recorded run of the locksmith: talk/locksmith_data.py, poster/locksmith.py
    z = {k: v for k, v in np.load(T / "ls.npz").items()}; j = json.loads((T / "ls.json").read_text()); cam = json.loads((T / "ls_cam.json").read_text()); e, l = np.array(cam["eye"]), np.array(cam["look"]); f = (l - e) / np.linalg.norm(l - e); r = np.cross(f, [0, 0, 1.]); r /= np.linalg.norm(r); u = np.cross(r, f); tx = math.tan(math.radians(cam["fov"]) / 2); w, h = cam["w"], cam["h"]
    def pr(p): d = np.array(p, float) - e; k = d @ f; return (d @ r / k / tx + 1) / 2 * w, (1 - d @ u / k / (tx * h / w)) / 2 * h
    return z, j, pr, (w, h)
LS = _ls() if (T / "ls.npz").exists() and (T / "ls_cam.json").exists() else None
@lru_cache(64)
def lsgame(k): v = LS[0]["pal"][LS[0]["game"][k]]; b = np.zeros((64, 64, 4), np.uint8); b[..., :3] = v[..., ::-1]; return cairo.ImageSurface.create_for_data(bytearray(b.tobytes()), cairo.FORMAT_RGB24, 64, 64)
SWEET = hexa("ffd65c")
def scentcloud(c, i, x, y, k, t, a=1.):
    """The smell on every square at decision i, as the fly's nose gets it: exp(-squares / 4) from each drop that can be smelled."""
    z, _, pr, _ = LS; sp = LS[1]["result"]; occ = z["fields"][0] + z["fields"][1] > 0; r0, c0 = 9, 6; g = sum(z["fields"][q] * float(np.mean(z["smell_on"][max(0, i - 25):i + 1, q])) for q in (0, 1)); c.save(); c.set_operator(cairo.OPERATOR_SCREEN)
    for r, q in np.argwhere(g > .03):
        for n in (0, 1): dx, dy = .32 * math.sin(t * (.7 + .2 * n) + r * 1.7 + q + 3 * n), .32 * math.cos(t * (.6 + .3 * n) + q * 2.1 - r + 2 * n); px, py = pr(((q - c0 + dx) * 6, (r0 - r + dy) * 6, 1.2)); glow(c, x + k * px, y + k * py, k * (92 + 14 * math.sin(t * .8 + r + n)), SWEET, a * .50 * g[r, q] ** .8)
    c.restore()
@scene(44, 3, tint="fly")
def lock(c, t):
    z, J_, pr, (w, h) = LS; n, res = J_["n"], J_["result"]; T0 = 10.6; dur = 23.; u = min(1, max(0, (t - T0) / dur)); i = min(n - 1, int(u * n)); m = at(t, T0 - 1.2, 1.1); e1, e2 = (q / .03 for q in res["ate_at_s"]); fed = np.flatnonzero(z["feed"]); f1 = fed[0]; f2 = fed[fed > e1 + 5][0]; ti = lambda q: T0 + dur * q / n
    if m < 1: N = len(frames_of("ls_near")); shot(c, "ls_near", (t - 1.2) / 7.6 * N, 0, 0, W, at(t, .1, .7) * (1 - m)); shade(c, 0, 190, 1 - m); shade(c, H, H - 250, 1 - m)
    title(c, t, "The fly smells and tastes its way through a puzzle")
    for tx, a in (("A real ARC-AGI-3 puzzle: turn the key, then enter the goal.", inout(t, .7, 4.4, .4)), (r"Its guides: {\color{yel}smell} and {\color{yel}taste}, through its scanned brain.", inout(t, 4.8, 9.2, .4))): label(c, tx, 960, 980, 56, a=a * (1 - m))
    if m <= 0: return
    k = 815 / w; x, y = 20, 132; c.save(); c.set_operator(cairo.OPERATOR_LIGHTEN); shot(c, "ls_top", i, x, y, w * k, m); c.restore(); scentcloud(c, i, x, y, k, t, m * at(t, T0 - .4)); end = at(t, ti(n) + .4, .8)
    glass(c, 850, 128, 1046, 566, m); c.save(); c.rectangle(850, 176, 1046, 516); c.clip(); c.set_operator(cairo.OPERATOR_LIGHTEN); shot(c, "ls_brain", i, 873, 166, 1000, m); c.restore(); label(c, r"its scanned brain: every dot a neuron, {\color{fire}orange fires}", 1373, 160, 32, a=m)
    s_ = float(np.mean(z["smell"][max(0, i - 15):i + 1])); tast = float(np.mean(z["feed"][max(0, i - 3):i + 1])); label(c, "smell", 1040, 218, 34, FIRE, a=m * min(1, .25 + 2 * s_)); label(c, "taste", 1373, 640, 36, SWEET, a=m * max(.0, tast), bold=True); [disc(c, 873 + 1000 * a_, 166 + 540 * b_, 26, SWEET, m * tast, 3) for a_, b_ in J_["mn9_at"]]
    glass(c, 850, 710, 330, 340, m); kf = int(z["moves"][i]); label(c, "it goes on to level 2" if kf >= res["moves"] else "the official game", 1015, 736, 30, GRN if kf >= res["moves"] else None, a=m); c.save(); c.translate(882, 758); c.scale(266 / 64, 266 / 64); c.set_source_surface(lsgame(min(kf, len(z["game"]) - 1)), 0, 0); c.get_source().set_filter(cairo.FILTER_NEAREST); c.rectangle(0, 0, 64, 64); c.clip(); c.paint_with_alpha(m); c.restore()
    glass(c, 1196, 710, 700, 340, m); q = m * (1 - end)
    for r, (nm, v, col, top) in enumerate((("smell", np.convolve(np.minimum(1, z["smell"]), np.ones(12) / 12, "same"), FIRE, .8), ("sugar on mouth", z["sugar"].astype(float), YEL, 1.), ("feeding neuron", np.convolve(z["mn9"], np.ones(3) / 3, "same"), FLY, 5.))):
        yb = 806 + r * 92; label(c, nm, 1216, yb - 26, 30, col, ax=0, a=q); X_ = lambda j: 1420 + 456 * j / n; poly(c, [(X_(0), yb), (X_(n), yb)], DIM, q, 1.5); poly(c, [(X_(j), yb - 62 * min(1., v[j] / top)) for j in range(0, i + 1, 2)], col, q, 3)
    if q > 0: poly(c, [(1420 + 456 * i / n, 738), (1420 + 456 * i / n, 1000)], GREY, q * .7, 1.5); label(c, f"{i * .03:.0f} s", 1420 + 456 * i / n, 1024, 26, GREY, a=q)
    say = (("1. It smells sugar on the key tile.", T0, ti(f1) - .2), ("2. It tastes it. The feeding neuron fires: stop, eat.", ti(f1), ti(e1) + .2), ("3. The gate opens. A new smell comes out.", ti(e1) + .5, ti(f2) - .2), (rf"4. It tastes again. {{\color{{grn}}Solved in {res['moves']} moves.}}", ti(f2), 99))
    for tx, a0, a1 in say: label(c, tx, 432, 1032, 36, a=m * inout(t, a0, a1, .3))
    A_ = J_["analysis"]
    if A_ and end > 0:
        label(c, "puzzles solved, 10 runs each", 1546, 742, 32, GREY, a=end)
        for r, (f_, nm) in enumerate((("full", "smell and taste"), ("notaste", "no taste"), ("nosmell", "no smell"), ("blind", "no eyes"))): v = A_["flies"][f_]["solved"]; yy = 772 + r * 68; zz = at(t, ti(n) + .9 + r * .7); label(c, nm, 1444, yy + 26, 32, FLY if not r else None, ax=1, a=zz); rect(c, 1458, yy, 34 * v * zz, 50, FLY if not r else GREY, 1, 6); number(c, v * zz, 1458 + 34 * v * zz + 14, yy + 26, 46, FLY if not r else GREY, a=zz, ax=0)


LV = json.loads((T.parents[1] / "site/data/levels/levels.json").read_text()) if (T.parents[1] / "site/data/levels/levels.json").exists() else None
@scene(24, 3, tint="fly")
def levels(c, t):
    """Sixteen real levels: two hard ones play, all sixteen stand below with their counts. Films: poster/levels.py, counts: tools/build_arc_wall.py."""
    L = {l["id"]: l for l in LV["levels"]}; title(c, t, "Harder real levels, same fly")
    for k, (i, tx) in enumerate((("ls20_4", "eight springs"), ("ls20_5", "a tile that moves, 21 moves to a life"))):
        a = at(t, .6 + k * .5); x = 150 + k * 820; l = L[i]; glass(c, x, 124, 800, 600, a); F = frames_of(f"lv_{i}"); u = min(1, max(0, (t - 1.6) / 15)); c.save(); c.rectangle(x + 4, 128, 592, 592); c.clip(); c.set_operator(cairo.OPERATOR_LIGHTEN); shot(c, f"lv_{i}", u * (len(F) - 1), x + 4, 128, 592, a); c.restore(); z = at(t, 16.8)
        label(c, l["name"].replace(" · ", " level "), x + 606, 190, 28, ax=0, a=a, bold=True); m_ = l["clip"]["move"]; number(c, m_[min(len(m_) - 1, round(u * (len(m_) - 1)))], x + 612, 290, 84, FLY, a=a, ax=0); label(c, "moves", x + 612, 356, 32, GREY, ax=0, a=a); label(c, "fewest", x + 612, 420, 28, GREY, ax=0, a=a); label(c, f"possible: {l['best']}", x + 612, 454, 28, GREY, ax=0, a=a); label(c, rf"{{\bfseries {l['solved']}}} of {l['runs']}", x + 612, 580, 54, GRN, ax=0, a=z); label(c, "runs solved", x + 612, 632, 30, GRN, ax=0, a=z); label(c, tx, x + 300, 700, 30, GREY, a=a)
    for k, l in enumerate(LV["levels"]):
        a = at(t, 3 + k * .16); x = 60 + k * 113; ok_ = l["solved"] > 0; z = at(t, 17.4 + k * .06); rect(c, x, 762, 105, 168, GRN if ok_ else GREY, a * (.05 + .14 * z * ok_), 12); rect(c, x, 762, 105, 168, GRN if ok_ else DIM, a * (.35 + .65 * z * ok_), 12, 2.5); put(c, picture(str(T.parents[1] / f"site/data/levels/{l['id']}.webp"), 94), x + 5, 768, 0, 0, a * (1 if ok_ else .45)); label(c, f"{l['solved']} of {l['runs']}", x + 52, 900, 25, GRN if ok_ else GREY, a=z, bold=ok_)
    label(c, "LS20, levels 1 to 7", 60 + 3.5 * 113 - 4, 962, 30, GREY, a=at(t, 4)); label(c, "TU93, levels 1 to 9", 60 + 11.5 * 113 - 4, 962, 30, GREY, a=at(t, 4.6)); label(c, rf"{{\color{{grn}}\bfseries {sum(l['solved'] > 0 for l in LV['levels'])} of 16}} real levels solved. It follows the nearest smell; it does not plan yet.", 960, 1024, 40, a=at(t, 18.6))


@scene(26, 3, tint="fly")
def far(c, t):
    title(c, t, "One smell keeps it in"); L = TU["level1"]
    for k, (f, nm, sub_, t0) in enumerate((("alone", "as scanned", "it fears the orange smell", 1.), ("fearoff", "fear switched off", "nothing else changed", 8.2), ("naive", "fear off, learning erased", "its brain knows no smell", 14.6))):
        a = at(t, t0 - .5); x = 40 + k * 620; hot = k == 1; glass(c, x, 150, 600, 700, a); rect(c, x, 150, 600, 700, FLY, a * hot, 18, 4); F = frames_of(f"tu_{f}"); u = min(1, max(0, (t - t0) / 6)); shot(c, f"tu_{f}", u * (len(F) - 1), x + 10, 255, 580, a)
        label(c, nm, x + 300, 195, 44, FLY if hot else None, a=a, bold=True); label(c, sub_, x + 300, 240, 32, GREY, a=a); w = sum(q[3] for q in L[f]); z = at(t, t0 + 5.6); label(c, rf"{{\bfseries {w}}} of {len(L[f])} runs solved", x + 300, 790, 54, FLY if hot else GREY, a=z)
    label(c, r"{\color{hum}blue}: start \quad {\color{grn}green}: exit \quad {\color{fire}orange}: a smell this brain avoids", 960, 900, 36, GREY, a=at(t, 2)); z = at(t, 21.4); glass(c, 120, 945, 1680, 96, z); label(c, r"{\color{grn}\bfseries $\vdash$ proved in Lean:} a step closer to both smells scores worse exactly when the bad one is stronger", 960, 993, 36, a=z)


WR = D["wire"]
def bend(x0, y0, x1, y1, n=30): return [((1 - u) ** 2 * x0 + 2 * u * (1 - u) * x1 + u * u * x1, (1 - u) ** 2 * y0 + 2 * u * (1 - u) * y0 + u * u * y1) for u in np.linspace(0, 1, n)]
@scene(34, 3, tint="wire")
def wire(c, t):
    title(c, t, "One missing wire"); o = 1 - at(t, 14, 1); s = M["steps"][7]; s2 = M["wired"][7]
    if o > 0:
        c.push_group(); network(c, s2 if t > 11.5 else s, lambda k: at(t, .5), dim=lambda k: 1 if k in ("eye", "pool", "map", "place", "act") else .2); label(c, "eye", X["pool"], Y1 - 165, 40, bold=True); label(c, "goal map", X["map"], Y2 + 158, 40, FLY, bold=True)
        z = at(t, 2.5); rect(c, X["pool"] - 124, Y1 - 76, 248, 152, GRN, z, 10, 5); label(c, r"way blocked? {\color{grn}\bfseries 100\%}", X["pool"], Y1 - 112, 40, a=z); z = at(t, 4.2) * (1 - at(t, 11, .5)); rect(c, X["map"] - 128, Y2 - 128, 256, 256, FIRE, z, 12, 5); label(c, r"way blocked? {\color{fire}\bfseries 52\%}, a coin flip", X["map"], Y2 + 208, 40, a=at(t, 4.2) * (1 - at(t, 11, .5)))
        q = at(t, 6.2) * (1 - at(t, 11, .5)); label(c, "a goal from its old room", X["act"] + 20, 800, 36, YEL, a=q); label(c, "pulls it into the gap", X["act"] + 20, 846, 36, YEL, a=q); bx, by = X["map"] - 110 + 6.5 * 22, Y2 - 110 + 5.5 * 22; disc(c, bx, by, 17, YEL, q, 4); P = [(X["pool"] + 126, Y1 + 40), *[(530 + (960 - 530) * u, Y1 + 40 + (610 - Y1 - 40) * smooth(u)) for u in np.linspace(0, 1, 30)], (X["map"] - 40, 610), (X["map"], Y2 - 132)]; poly(c, rounded(P), YEL, at(t, 8.4, .3), 9, at(t, 8.4, 2)); label(c, "tell the map what the eye sees", 800, 665, 40, YEL, a=at(t, 9.4)); label(c, "now it turns", X["act"] + 20, 800, 38, GRN, a=at(t, 11.8)); c.pop_group_to_source(); c.paint_with_alpha(o)
    b = at(t, 14.6)
    if b > 0:
        for k, (key, nm, col, x) in enumerate((("steps", "without the wire", GREY, 60), ("wired", "with the wire", YEL, 565))):
            R = Room(M["walk"], x - 6, 240, 440, "old", 1.12); st = M[key]; u = min(len(st) - 1, max(0, (t - 15.6) / .5)); R.movie(c, ("wire0", "wire1")[k], u / (len(st) - 1), b); label(c, nm, x + 230, 195, 40, col, a=b)
            if key == "steps": bx, by = R.xy((5, 6)); q_ = at(u, 7.4, .4); rect(c, bx + 24, by - 24, 104, 54, BG, .8 * q_, 9); label(c, "bump", bx + 74, by + 4, 38, RAT, a=at(u, 7.4, .4), bold=True)
            label(c, f"{len(st) - 1} moves", x + 230, 765, 44, col, a=at(t, 22))
        x0, x1 = 1270, 1640; YY = lambda v: 820 - (v - 1) * 280; an = WR["an"]["means"]; z = at(t, 23.5); glass(c, 1040, 150, 850, 760, z); label(c, "bumps per trial, 14 agents, unseen rooms", 1440, 195, 34, GREY, a=z)
        for v in (1, 2, 3): poly(c, [(1110, YY(v)), (1800, YY(v))], LINE, z, 2); label(c, str(v), 1085, YY(v), 32, GREY, a=z)
        for j, (p, q) in enumerate(zip(WR["agents"]["none"], WR["agents"]["wire"])): g = at(t, 24.2 + j * .07, 1.2); poly(c, [(x0, YY(p)), (x1, YY(q))], YEL, .45 * (g > 0), 2.5, g); disc(c, x0, YY(p), 7, GREY, at(t, 24)); disc(c, x1, YY(q), 7, YEL, at(g, .9, .1))
        n_, w_ = an["none"]["bumps"][0], an["wire"]["bumps"][0]; number(c, n_, x0 - 30, YY(n_), 60, GREY, a=at(t, 24.4), ax=1, dec=2); number(c, w_, x1 + 90, YY(w_), 64, YEL, a=at(t, 26.4), dec=2); tr = an["truth"]["bumps"][0]; poly(c, [(1110, YY(tr)), (1800, YY(tr))], GRN, at(t, 27), 3, 1, [12, 10]); label(c, "if the eye were perfect", 1112, YY(tr) + 24, 30, GRN, ax=0, a=at(t, 27)); label(c, "without", x0, 862, 36, GREY, a=z); label(c, "with the wire", x1, 862, 36, YEL, a=z)
        assert all(q < p for p, q in zip(WR["agents"]["none"], WR["agents"]["wire"])) and len(WR["agents"]["wire"]) == 14 and round(100 * (1 - w_ / n_)) == 23; label(c, r"{\color{yel}\bfseries 23\% fewer bumps}, 14 of 14 agents \quad learned from its own bumps, no backpropagation", 960, 975, 42, a=at(t, 28.5))


@scene(27, 3, tint="machine")
def missing(c, t):
    title(c, t, "What was still missing?"); g, v1, v2, v3 = at(t, .8), at(t, 2.4), at(t, 9), at(t, 15.5); me, K_, tf = D["old"]["means"], D["know"], D["transformer"]; b = WR["an"]["means"]; less = 100 * (1 - b["wire"]["bumps"][0] / b["none"]["bumps"][0]); X_ = D["explore"]
    N = dict(eye=(330, 430), place=(330, 730), mlp=(770, 430), kc=(1210, 430), map=(1210, 730), act=(1610, 580)); bw, bh = 340, 176; glass(c, 30, 126, 1860, 912, g)
    for p, q in (("eye", "place"), ("eye", "mlp"), ("place", "mlp"), ("mlp", "kc"), ("place", "map"), ("kc", "act"), ("map", "act")):
        (x0, y0), (x1, y1) = N[p], N[q]; arrow(c, x0 + (0 if x0 == x1 else bw / 2), y0 + (bh / 2 if x0 == x1 else 0), x1 - (0 if x0 == x1 else (bw / 2 if q != "act" else 74) + 6), y1 - (bh / 2 + 6 if x0 == x1 else 0), GREY, g, 4, 18)
    poly(c, [(N["eye"][0] + bw / 2, 484), (N["map"][0] - bw / 2, 676)], YEL, g, 8)
    for k, nm, num, sub, col, v, z in (("place", "place filter", rf"{K_['place']['where'][0]:.0f}\%", "knows where it is", GRN, v1, 3), ("map", "goal map", rf"{me['familiar_trained_room'][1]:.0f}\%", "old goals kept", GRN, v1, 4.4), ("eye", "eye", "144", "fixed pixel averages", FIRE, v2, 9.6), ("mlp", "MLP", rf"{K_['mlp2']['where'][0]:.0f}\%", "still knows where it is", FIRE, v2, 11), ("kc", "habit cells", rf"{D['ladder'][1][1]}\%", "of goals, alone", FLY, v2, 12.6)):
        x, y = N[k]; rect(c, x - bw / 2, y - bh / 2, bw, bh, mix(PANEL, col, .22 * v), g, 18); rect(c, x - bw / 2, y - bh / 2, bw, bh, mix(GREY, col, v), g, 18, 4); q = at(t, z, .7); label(c, nm, x, y - 58 * q, 40, a=g); label(c, num, x, y + 4, 74, col, a=q, bold=True); label(c, sub, x, y + 60, 32, GREY, a=q)
    x, y = N["act"]; disc(c, x, y, 66, PANEL, g); disc(c, x, y, 66, GREY, g, 4); label(c, "move", x, y, 40, a=g); q = at(t, 5.8); rect(c, 770 - 212, 580 - 38, 424, 76, PANEL, q, 12); label(c, rf"wire: $-${less:.0f}\% bumps", 770, 580, 42, YEL, a=q, bold=True)
    for k, ((x, y), nm, num, sub, link) in enumerate((((330, 218), "real photos", "0", "seen so far", ((330, 293), (330, 336))), ((1210, 218), "ageing well", rf"{X_['ratio']['room']:.1f}$\times$", "slower on later goals", ((1210, 293), (1210, 336))), ((1210, 942), "an explorer", rf"{X_['far']['shipped'][2]:.0f}\%", "of lost goals, in 3 tries", ((1210, 867), (1210, 824))))):
        q = at(t, 16 + k * 1.7, .8); rect(c, x - 270, y - 70, 540, 140, mix(PANEL, RAT, .12), q, 16); c.set_dash([14, 10]); rect(c, x - 270, y - 70, 540, 140, RAT, q, 16, 4); c.set_dash([]); label(c, num, x - 172, y, 74, RAT, a=q, bold=True); label(c, nm, x - 76, y - 26, 40, RAT, ax=0, a=q); label(c, sub, x - 76, y + 26, 31, GREY, ax=0, a=q); arrow(c, *link[0], *link[1], RAT, q, 4, 18)
    for k, (tx, col, v) in enumerate((("works", GRN, v1), ("holds it back", FIRE, v2), ("missing", RAT, v3))): disc(c, 1580, 800 + k * 58, 13, col, v); label(c, tx, 1610, 800 + k * 58, 40, col, ax=0, a=v)
    label(c, rf"A transformer as the planner: {{\color{{w}}$-${abs(tf[0]):.0f} points}}", 480, 925, 34, GREY, a=at(t, 21.5)); label(c, "on new goals in unseen rooms", 480, 968, 31, GREY, a=at(t, 21.5))


EX = json.loads((T / "explore.json").read_text())
@scene(31, 3, tint="wire")
def explore(c, t):
    title(c, t, "So we let it look"); X_ = D["explore"]
    for k, (nm, cap, col, x, t0) in enumerate((("seek_old", "memory only", GREY, 60, 1.2), ("seek_new", "memory first, then new places", FLY, 660, 8.2))):
        a = at(t, t0 - .5); R = Room(EX["walk"], x, 215, 520); R.movie(c, nm, min(1, max(0, (t - t0) / 5.6)), a); label(c, cap, x + 262 + 20 * k, 170, 36, col if k else None, a=a, bold=bool(k)); z = at(t, t0 + 5.7); tr = EX["shipped" if not k else "explorer+wire"]
        label(c, rf"{len(tr)} tries, never found" if not k else rf"found on try {len(tr)}", x + 262, 838, 44, GRN if k else GREY, a=z, bold=True)
    label(c, "star: the goal, it is not told \\quad rings: goals it remembers", 610, 905, 32, GREY, a=at(t, 1.6)); q = at(t, 15.4); glass(c, 1240, 128, 640, 610, q); x0, x1, y0, y1 = 1346, 1712, 650, 260; XX = lambda k: x0 + (k - 1) * (x1 - x0) / 7; YY = lambda v: y0 + (y1 - y0) * v / 100
    label(c, "lost goals found, 14 agents", 1560, 180, 36, a=q)
    for v in (0, 50, 100): poly(c, [(x0 - 14, YY(v)), (x1 + 14, YY(v))], LINE, q, 2); label(c, rf"{v}\%", x0 - 26, YY(v), 30, GREY, ax=1, a=q)
    for k in (1, 3, 8): label(c, str(k), XX(k), y0 + 32, 32, GREY, a=q)
    label(c, "tries of 45 moves", (x0 + x1) / 2, y0 + 68, 32, GREY, a=q)
    for a_, col, nm in (("shipped", GREY, "memory"), ("explorer+wire", FLY, "explorer")): P = [(XX(k + 1), YY(v)) for k, v in enumerate(X_["far"][a_])]; pr = at(t, 16.2, 3.2); poly(c, P, col, 1, 6, pr); [disc(c, *p, 8, col, q * at(pr, i / 7 - .01, .02)) for i, p in enumerate(P) if pr > 0]; number(c, X_["far"][a_][-1], x1 + 22, YY(X_["far"][a_][-1]) - (16 if a_ == "ppo" else -12 if a_ == "shipped" else 0), 40, col, "%", at(t, 19.4), ax=0, dec=1 if a_ == "explorer+wire" else 0); label(c, nm, XX({"shipped": 5.2, "ppo": 5, "explorer+wire": 5.6}[a_]), YY(X_["far"][a_][4]) + {"shipped": 34, "ppo": -34, "explorer+wire": 40}[a_], 32, col, a=at(t, 19.4))
    z = at(t, 21.5); glass(c, 1240, 760, 640, 118, z); label(c, r"$\vdash$", 1290, 820, 60, GRN, a=z); label(c, "proved in Lean:", 1335, 797, 36, GRN, ax=0, a=z, bold=True); label(c, "it cannot miss a goal it can reach", 1335, 842, 34, ax=0, a=z)
    z = at(t, 24); glass(c, 60, 945, 1820, 100, z); r = X_["ratio"]; label(c, rf"And age: later goals took {{\color{{rat}}\bfseries {r['room']:.1f} times}} the moves, now {{\color{{grn}}\bfseries {r['room+trust']:.2f}}}. It learned when to stop checking old places.", 970, 996, 36, a=z)


DR = json.loads((T / "drive.json").read_text())
@scene(24, 3, tint="brain")
def photos(c, t):
    title(c, t, "And on real photographs?"); a = at(t, .6); n = len(DR["rows"]); k = max(0, int((t - 1.4) * 7)); k = k if k < n else DR["rest"]; x, y, w = 70, 150, 960; h = w * .75; r = DR["rows"][k]
    rect(c, x - 8, y - 8, w + 16, h + 16, (.02, .02, .03), a, 16); shot(c, "drive", k, x, y, w, a); rect(c, x - 8, y - 8, w + 16, h + 16, GREY, a * .7, 16, 2.5); u = w / 640
    for j, q in enumerate(r):                                                      # five viewing directions: what the cells say (bar), what the depth camera says (dot)
        cx = x + ([0, 60, 120, 180, 240][j] + 200) * u; b = at(t, 2.4); bw = 74
        if q is None: continue
        v, blocked = q; col = mix(GRN, RAT, min(1, max(0, (v - .55) / .35))); rect(c, cx - bw / 2, y + h - 34 - 230, bw, 230, BG, .55 * b, 10); rect(c, cx - bw / 2, y + h - 34 - 230 * v, bw, 230 * v, col, .92 * b, 10); disc(c, cx, y + h - 300, 15, RAT if blocked else GRN, b); disc(c, cx, y + h - 300, 15, WHITE, b, 2.5)
    label(c, r"bars: how blocked, say its cells \quad dots: the truth, from a depth camera", x + w / 2, 925, 34, GREY, a=at(t, 2.6)); label(c, "a robot's own drive through a real hall, the part it was not taught on", x + w / 2, 972, 32, GREY, a=at(t, 1.2)); label(c, "TUM RGB-D, CC BY 4.0", x + w / 2, 1018, 28, DIM, a=at(t, 1.2))
    q = at(t, 1.4 + n / 7, .5); rect(c, x + 14, y + 14, 520, 52, BG, .78 * q, 10); label(c, "paused on one where it is right", x + 274, y + 40, 32, a=q)
    z = at(t, 9); glass(c, 1090, 142, 780, 640, z); label(c, "which of two views is blocked?", 1480, 200, 42, a=z); label(c, rf"right answers, {DR['views']} unseen views", 1480, 250, 32, GREY, a=z); x0, y0 = 1180, 690; poly(c, [(x0 - 30, y0), (1800, y0)], GREY, z, 2.5); half = y0 - 50 * 3.9; poly(c, [(x0 - 30, half), (1800, half)], GREY, z * .8, 2, 1, [10, 10]); label(c, "guess", x0 - 22, half - 22, 28, GREY, ax=0, a=z)
    for i, (nm, sub, key, col) in enumerate((("plain unit", "144 numbers", "linear", GREY), ("Kenyon cells", "2,048, 71 fire", "sparse", PUR))): v = DR["score"][key][0]; g = at(t, 10 + 1.6 * i, 1.1); X_ = x0 + 60 + i * 300; rect(c, X_, y0 - 3.9 * v * g, 200, 3.9 * v * g, col, 1, 8); number(c, v * g, X_ + 100, y0 - 3.9 * v * g - 46, 74, col if i else WHITE, "%", g); label(c, nm, X_ + 100, y0 + 34, 36, col if i else None, a=z, bold=bool(i)); label(c, sub, X_ + 100, y0 + 70, 28, GREY, a=z)
    z = at(t, 14.5); glass(c, 1090, 806, 780, 220, z); label(c, "same eye, same local rule", 1480, 860, 42, YEL, a=z, bold=True); label(c, "the insect brain's sparse layer", 1480, 920, 38, a=z); label(c, rf"adds {DR['diff'][0]:.0f} points, 95\% interval {DR['diff'][1]:.0f} to {DR['diff'][2]:.0f}", 1480, 972, 36, a=z)


@scene(31, 3, tint="close")
def close(c, t):
    f = at(t, 9.6, .8); m = at(t, 17, 1.4); ch = at(t, 6.2)
    if f < 1:
        view(c, 960, 540, 1920, at(t, .1, .9)); r = 250
        for k, (dx, dy) in enumerate(((0, -1), (1, 0), (0, 1), (-1, 0))): col = mix(YEL, RAT if k == 0 else GRN if k == 2 else DIM, ch); arrow(c, 960 + dx * r * .35, 540 + dy * r * .35, 960 + dx * r * (1 + .15 * ch * (k == 2)), 540 + dy * r * (1 + .15 * ch * (k == 2)), col, 1 - .6 * ch * (k in (1, 3)) - .75 * ch * (k == 0), 20 + 6 * ch * (k == 2), 64, at(t, .9))
        if ch > 0: q, e = 540 - r * .68, 66; poly(c, [(960 - e, q - e), (960 + e, q + e)], RAT, ch, 22); poly(c, [(960 + e, q - e), (960 - e, q + e)], RAT, ch, 22)
        for tx, a in (("The same view.", inout(t, 1.2, 3.4, .5)), ("The eye says: blocked. The map knows another way.", inout(t, 4, 9.3, .5))): rect(c, 960 - 730, 965 - 52, 1460, 104, BG, .72 * a, 18); label(c, tx, 960, 965, 58, a=a)
    if f > 0:                                                                        # out of its eye, up, and along the path it then took
        n = len(frames_of("out")); k = 1 - .47 * m; shot(c, "out", (t - 9.8) / 6 * (n - 1), 40 * m, 170 * m, W * k, f)
    label(c, "Same state. A different choice.", 960, 66, 62, wipe=at(t, 15.2, 1.3))
    for k, (what, n) in enumerate((("copy the choice", "+9.9 points, same goal, unseen rooms"), ("keep a map", r"99\% still find the old goal"), ("use the eyes", rf"{sum(l['solved'] > 0 for l in LV['levels'])} of 16 real levels solved"))): y_ = 235 + k * 160; z = at(t, 18.2 + k * .9); badge(c, k, 1150, y_ + 22, 42, z); label(c, what, 1225, y_, 64, LESSONS[k][0], ax=0, a=z, bold=True); label(c, n, 1227, y_ + 58, 38, GREY, ax=0, a=z)
    label(c, "Next: moving guards, many rooms, a real robot.", 70, 830, 54, YEL, ax=0, wipe=at(t, 22, 1.4)); label(c, "The view gives the move. The choice gives the route.", 70, 900, 42, GREY, ax=0, a=at(t, 23.4)); z = at(t, 24.4); rect(c, 1590, 740, 260, 260, WHITE, z, 8); put(c, jpg(str(T / "qr.png"), 244), 1598, 748, 0, 0, z); label(c, "muhammadhakami.github.io/human\\_rat\\_choices", 1850, 1035, 34, GREY, ax=1, a=z); label(c, "Run it live. Try to break it.", 70, 985, 46, ax=0, a=z)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "still":
        f, d = S[a[1]]; [still(f, float(q), T / f"still_{a[1]}_{float(q):05.1f}.png") for q in (a[2:] or [d])]
    elif a[0] == "all":
        with ThreadPoolExecutor(6) as p: list(p.map(lambda n: subprocess.run([sys.executable, "-W", "ignore", __file__, n], check=True, timeout=500), S))
    else:
        for n in a: film(*S[n], T / f"film_{n}.mp4"); print(n, S[n][1], "s", round((T / f"film_{n}.mp4").stat().st_size / 1e6, 1), "MB", flush=True)
