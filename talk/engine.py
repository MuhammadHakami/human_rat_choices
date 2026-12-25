"""A small animation engine for the film: pycairo drawing, LaTeX type, one pure function of time per scene. No frame depends on another, so frames render in parallel."""
import hashlib, math, os, subprocess, tempfile
from functools import lru_cache
from pathlib import Path
import cairo
import numpy as np
from PIL import Image as PI
from camera import SIZE as PLATE, project
import backdrop
from backdrop import glass

T = Path(__file__).resolve().parent / "build"; TEX = T / "tex"; TEX.mkdir(parents=True, exist_ok=True)
W, H, FPS = 1920, 1080, 30
hexa = lambda h: tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
BG, WHITE, GREY, DIM, LINE, PANEL, BLOCK = map(hexa, ("0d0f14", "f2f2f2", "9aa3af", "5a626e", "2a303a", "171b22", "39424f"))
HUM, RAT, PPO, FLY, YEL, GRN, PUR, FIRE = map(hexa, ("58c4dd", "fc6255", "5cd0b3", "c08df5", "ffe066", "83c167", "c08df5", "ff9f43"))       # people, rats, AI, biologically plausible (the fly, its brain, our circuit), attention, good, the same purple, a facet or neuron that fires
mix = lambda a, b, t: tuple(x + (y - x) * t for x, y in zip(a, b))


def smooth(x): x = min(1., max(0., x)); return x * x * x * (10 - 15 * x + 6 * x * x)
def at(t, a, d=1.): return smooth((t - a) / d) if d else float(t >= a)          # 0 before a, 1 after a + d
def inout(t, a, b, d=.5): return at(t, a, d) * (1 - at(t, b, d))


# ---------------------------------------------------------------- type
def _compile(src, px):
    f = TEX / (hashlib.sha1(f"{src}|{px}|5".encode()).hexdigest()[:16] + ".png")
    if f.exists(): return f
    with tempfile.TemporaryDirectory() as d:
        Path(d, "a.tex").write_text(r"\documentclass[border=1pt]{standalone}\usepackage[T1]{fontenc}\usepackage{lmodern,amsmath,amssymb,bm,xcolor}" + "".join(r"\definecolor{%s}{rgb}{%.3f,%.3f,%.3f}" % (n, *c) for n, c in dict(hum=HUM, rat=RAT, ppo=PPO, fly=FLY, fire=FIRE, yel=YEL, grn=GRN, pur=PUR, grey=GREY, w=WHITE, dim=mix(GREY, BG, .12)).items()) + r"\begin{document}\color{w}" + src + r"\end{document}")
        r = subprocess.run(["pdflatex", "-interaction=batchmode", "-halt-on-error", "a.tex"], cwd=d, capture_output=True)
        if r.returncode: raise RuntimeError(src + "\n" + Path(d, "a.log").read_text()[-900:])
        subprocess.run(["pdftocairo", "-png", "-singlefile", "-transp", "-r", f"{px * 7.227:.3f}", "a.pdf", "a"], cwd=d, check=True); tmp = f.with_suffix(f".{os.getpid()}"); tmp.write_bytes(Path(d, "a.png").read_bytes()); os.replace(tmp, f)
    return f


@lru_cache(4096)
def tex(src, px=40): return cairo.ImageSurface.create_from_png(str(_compile(src, px)))


def put(c, s, x, y, ax=.5, ay=.5, a=1., wipe=1., k=1.):
    """Surface s with its anchor (ax, ay) at (x, y); wipe < 1 writes it from left to right."""
    if a <= .003 or wipe <= .003: return
    w, h = s.get_width() * k, s.get_height() * k; c.save(); c.translate(x - ax * w, y - ay * h); c.scale(k, k); c.set_source_surface(s, 0, 0); c.get_source().set_filter(cairo.FILTER_GOOD)
    if wipe < 1: e = s.get_width() * (wipe * 1.15); g = cairo.LinearGradient(e - s.get_width() * .15, 0, e, 0); g.add_color_stop_rgba(0, 0, 0, 0, a); g.add_color_stop_rgba(1, 0, 0, 0, 0); c.mask(g)
    else: c.paint_with_alpha(a)
    c.restore()


def label(c, src, x, y, px=40, col=None, ax=.5, ay=.5, a=1., wipe=1., bold=False, k=1.):
    n = {HUM: "hum", RAT: "rat", PPO: "ppo", FLY: "fly", FIRE: "fire", YEL: "yel", GRN: "grn", PUR: "pur", GREY: "grey", DIM: "dim"}.get(col); s = (r"\bfseries " if bold else "") + (r"\color{%s}" % n if n else "") + r"\vphantom{Ay}" + src; put(c, tex(s, px), x, y, ax, ay, a, wipe, k)


def title(c, t, src, a0=.2): label(c, src, W / 2, 66, 62, wipe=at(t, a0, 1.1))
def number(c, v, x, y, px, col, unit="", a=1., ax=.5, dec=0):                    # a counting number; digits are typeset one by one so no frame needs its own LaTeX run
    s = f"{v:.{dec}f}{unit}".replace("-", "−"); n = {HUM: "hum", RAT: "rat", PPO: "ppo", FLY: "fly", FIRE: "fire", YEL: "yel", GRN: "grn", PUR: "pur", GREY: "grey", WHITE: "w"}[col]
    g = [tex(r"\bfseries\color{%s}\vphantom{0}" % n + {"%": r"\%", "−": "$-$", "+": "+"}.get(q, q), px) for q in s]; w = sum(q.get_width() - px * .18 for q in g); x -= ax * w
    for q in g: put(c, q, x, y, 0, .5, a); x += q.get_width() - px * .18


# ---------------------------------------------------------------- shapes
def rgba(c, col, a=1.): c.set_source_rgba(*col, a)
def rect(c, x, y, w, h, col, a=1., r=0, line=None):
    if a <= 0 or min(w, h) <= .5: return
    r = min(r, w / 2, h / 2); c.new_path()
    if r: [c.arc(x + dx, y + dy, r, s, s + math.pi / 2) for dx, dy, s in ((w - r, r, -math.pi / 2), (w - r, h - r, 0), (r, h - r, math.pi / 2), (r, r, math.pi))]; c.close_path()
    else: c.rectangle(x, y, w, h)
    rgba(c, col, a)
    if line: c.set_line_width(line); c.stroke()
    else: c.fill()
def disc(c, x, y, r, col, a=1., line=None, frac=1.):
    if a <= 0 or r <= 0: return
    c.new_path(); c.arc(x, y, r, -math.pi / 2, -math.pi / 2 + 2 * math.pi * frac); rgba(c, col, a)
    if line: c.set_line_width(line); c.stroke()
    else: c.fill()
def glow(c, x, y, r, col, a=1.):
    g = cairo.RadialGradient(x, y, 0, x, y, r); g.add_color_stop_rgba(0, *col, .55 * a); g.add_color_stop_rgba(1, *col, 0); c.set_source(g); c.new_path(); c.arc(x, y, r, 0, 7); c.fill()
def poly(c, P, col, a=1., w=3., upto=1., dash=None):
    """A polyline drawn up to a share of its length."""
    if upto <= 0 or a <= 0 or len(P) < 2: return
    P = np.asarray(P, float); d = np.hypot(*np.diff(P, axis=0).T); s = upto * d.sum(); c.new_path(); c.move_to(*P[0])
    for p, q, l in zip(P, P[1:], d):
        if s >= l: c.line_to(*q); s -= l
        else: f = s / l if l else 0; c.line_to(*(p + (q - p) * f)); break
    c.set_line_cap(cairo.LINE_CAP_ROUND); c.set_line_join(cairo.LINE_JOIN_ROUND); c.set_dash(dash or []); rgba(c, col, a); c.set_line_width(w); c.stroke(); c.set_dash([])
def arrow(c, x0, y0, x1, y1, col, a=1., w=6., head=20., grow=1.):
    if grow <= .01 or a <= 0: return
    x1, y1 = x0 + (x1 - x0) * grow, y0 + (y1 - y0) * grow; th = math.atan2(y1 - y0, x1 - x0); h = min(head, math.hypot(x1 - x0, y1 - y0)); bx, by = x1 - h * .8 * math.cos(th), y1 - h * .8 * math.sin(th)
    poly(c, [(x0, y0), (bx, by)], col, a, w); c.new_path(); c.move_to(x1, y1); [c.line_to(x1 - h * math.cos(th + s * .45), y1 - h * math.sin(th + s * .45)) for s in (1, -1)]; c.close_path(); rgba(c, col, a); c.fill()
def star(c, x, y, r, col=YEL, a=1.):
    glow(c, x, y, r * 2.2, col, a * .7); c.new_path(); [c.line_to(x + (r if i % 2 == 0 else r * .45) * math.sin(i * math.pi / 5), y - (r if i % 2 == 0 else r * .45) * math.cos(i * math.pi / 5)) for i in range(10)]; c.close_path(); rgba(c, col, a); c.fill()


def image(c, arr, x, y, w, h, a=1., lo=0., hi=1., tint=WHITE, nearest=True):
    """A small array as an image (rows first)."""
    v = np.clip((np.asarray(arr, float) - lo) / (hi - lo), 0, 1); A = (v * 255).astype(np.uint8); s = cairo.ImageSurface(cairo.FORMAT_RGB24, v.shape[1], v.shape[0]); b = np.ndarray((v.shape[0], s.get_stride() // 4, 4), np.uint8, s.get_data())
    for k, q in enumerate(tint[::-1]): b[:, :v.shape[1], k] = (A * q).astype(np.uint8)
    s.mark_dirty(); c.save(); c.translate(x, y); c.scale(w / v.shape[1], h / v.shape[0]); c.set_source_surface(s, 0, 0); c.get_source().set_filter(cairo.FILTER_NEAREST if nearest else cairo.FILTER_GOOD); c.rectangle(0, 0, v.shape[1], v.shape[0]); c.clip(); c.paint_with_alpha(a); c.restore()


def rounded(P, k=2):
    for _ in range(k):
        if len(P) < 3: break
        Q = [P[0]]; [Q.extend(((.8 * a[0] + .2 * b[0], .8 * a[1] + .2 * b[1]), (.2 * a[0] + .8 * b[0], .2 * a[1] + .8 * b[1]))) for a, b in zip(P, P[1:])]; P = Q + [P[-1]]
    return P


def face(c, P, col, a=1., line=None):
    """A filled (or outlined) polygon."""
    if a <= 0: return
    c.new_path(); [c.line_to(*q) for q in P]; c.close_path(); rgba(c, col, a)
    if line: c.set_line_join(cairo.LINE_JOIN_ROUND); c.set_line_width(line); c.stroke()
    else: c.fill()


@lru_cache(12)
def picture(p, w=None):
    """A picture file as a cairo surface, transparency kept."""
    im = PI.open(p).convert("RGBA"); im = im.resize((w, round(im.height * w / im.width)), PI.LANCZOS) if w else im; v = np.asarray(im).astype(np.uint16); al = v[:, :, 3:]; b = np.empty(v.shape, np.uint8); b[:, :, :3] = (v[:, :, 2::-1] * al + 127) // 255; b[:, :, 3] = v[:, :, 3]
    s = cairo.ImageSurface.create_for_data(bytearray(b.tobytes()), cairo.FORMAT_ARGB32, im.width, im.height); return s
def shot(c, name, j, x=0, y=0, w=W, a=1.):
    """Frame j of a traced camera move (talk/plates.py), held at its first and last frame."""
    F = frames_of(name); s = picture(str(F[min(len(F) - 1, max(0, int(j)))])); put(c, s, x, y, 0, 0, a, 1., w / s.get_width())
@lru_cache(16)
def frames_of(name): F = sorted([*(T / f"shot_{name}").glob("*.jpg"), *(T / f"shot_{name}").glob("*.webp")]); assert F, f"no frames of shot {name}: run talk/plates.py"; return F


class Room:
    """A 10 x 10 room in 3-D: its traced picture, and cell (r, c) -> pixels through the same camera. A blocked square is a floor module taken out, as in the real maze."""
    def __init__(s, walk, x, y, size, plate="old", grow=1.2):
        s.w, s.size, s.plate = np.asarray(walk), size, plate; q = np.array([project(a, b, z) for a in (-.5, 9.5) for b in (.5, -9.5) for z in (0, -.5)]); lo, hi = q.min(0), q.max(0)
        s.k = grow * size / (hi[0] - lo[0]); s.ox, s.oy = x + size / 2 - s.k * (lo[0] + hi[0]) / 2, y + size / 2 - s.k * (lo[1] + hi[1]) / 2; s.u = math.dist(s.at(4, -4), s.at(5, -4))
    def at(s, x, y, z=.06): px, py = project(x, y, z); return s.ox + s.k * px, s.oy + s.k * py
    def xy(s, p, off=(0, 0), z=.06): return s.at(p[1] + off[0], -(p[0] + off[1]), z)
    def quad(s, r, k, m=.47, z=0.): return [s.at(k + i * m, -r + j * m, z) for i, j in ((-1, 1), (1, 1), (1, -1), (-1, -1))]
    def movie(s, c, name, u, a=1.):
        """Share u of a maze film (talk/mazes.py), laid exactly where at() and xy() point."""
        if a <= 0: return
        F = frames_of(name); q = picture(str(F[min(len(F) - 1, max(0, round(u * (len(F) - 1))))])); put(c, q, s.ox, s.oy, 0, 0, a, 1., s.k * PLATE[0] / q.get_width())
    def draw(s, c, a=1.): put(c, picture(str(T / f"plate_{s.plate}.png")), s.ox, s.oy, 0, 0, a, 1., s.k)
    def paths(s, c, ps, cols, u, a=.75, w=2.6, spread=.28, seed=0, head=True, back=None):
        """Every recorded trial up to share u of the longest one; each keeps its own small offset."""
        if u <= 0: return
        rg = np.random.default_rng(seed); n = len(ps); off = np.c_[rg.permutation(np.linspace(-spread, spread, n)), rg.permutation(np.linspace(-spread, spread, n))]; m = max(len(p) for p in ps) - 1; k = u * m
        for p, col, o in zip(ps, cols, off):
            q = [s.xy(v, o) for v in p[:int(k) + 1]]
            if int(k) + 1 < len(p): f = k - int(k); e = s.xy(p[int(k) + 1], o); q.append((q[-1][0] + (e[0] - q[-1][0]) * f, q[-1][1] + (e[1] - q[-1][1]) * f))
            Q = rounded(q); poly(c, Q, BG, a * .35, w * 2.4); poly(c, Q, col, a, w)
            if back:
                for j in range(1, min(len(p), int(k) + 1)):
                    if p[j] != p[j - 1] and p[j] in p[:j]: poly(c, [s.xy(p[j - 1], o), s.xy(p[j], o)], back, .95, w * 1.6)
            if head and k < len(p) - 1 and u > 0: disc(c, *q[-1], w * 1.7, col, 1)


# ---------------------------------------------------------------- rendering
def surface(f, t):
    s = cairo.ImageSurface(cairo.FORMAT_RGB24, W, H); c = cairo.Context(s); backdrop.paint(c, t, getattr(f, "tint", "open")); f(c, t); s.flush(); return s
def still(f, t, out): surface(f, t).write_to_png(str(out))
def film(f, dur, out):
    """Draw f(c, t) for t in [0, dur]; the last frame is the slide's resting picture. One plain process per film; the file only appears when it is whole."""
    out = Path(out); part = out.with_suffix(".part.mp4")
    e = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr0", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-threads", "2", "-preset", "slow", "-crf", "18", "-profile:v", "high", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(part)], stdin=subprocess.PIPE)
    for k in range(round(dur * FPS)): e.stdin.write(surface(f, k / FPS).get_data())
    e.stdin.close(); assert e.wait() == 0; os.replace(part, out); still(f, dur, out.with_suffix(".png"))
