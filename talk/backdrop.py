"""The film's background: slow colour, one tint per act, and the circuit's own 2,048 Kenyon cells as points of light; at every step of the recorded trial (talk/build/moment.json) the 71 cells that fired light up.
Drawn as a pure function of time, like every scene."""
import json, math
from functools import lru_cache
from pathlib import Path
import cairo
import numpy as np
T = Path(__file__).resolve().parent / "build"; W, H = 1920, 1080; STEP = 1.15
TINT = dict(open=((20, 58, 110), (64, 38, 110)), people=((16, 74, 128), (26, 44, 104)), machine=((12, 78, 92), (30, 48, 110)), rat=((104, 32, 44), (70, 34, 112)), fly=((84, 40, 128), (28, 48, 108)), wire=((108, 84, 18), (18, 62, 88)), brain=((74, 44, 128), (24, 58, 112)), medicine=((92, 40, 122), (22, 70, 104)), close=((20, 66, 116), (88, 44, 120)))
BASE = np.array([7, 10, 19], float)


@lru_cache(1)
def cells():
    """2,048 places on the screen, spread evenly but not on a grid; depth sets size and drift."""
    g = np.random.default_rng(7); n = 2048; P = np.empty((n, 2)); cand = g.random((n, 12, 2)); P[0] = cand[0, 0]
    for i in range(1, n): d = ((cand[i][:, None] - P[None, :i]) * [W / H, 1]); P[i] = cand[i][np.argmax((d ** 2).sum(-1).min(1))]
    return P * [W * 1.08, H * 1.08] - [W * .04, H * .04], .35 + .65 * g.random(n)
@lru_cache(1)
def spikes(): return [np.array(s["kc"]) for s in json.loads((T / "moment.json").read_text())["steps"] if "kc" in s]
@lru_cache(1)
def grain(): return (np.random.default_rng(3).random((H, W, 1)) - .5) * 1.6
@lru_cache(1)
def coords(): y, x = np.mgrid[0:135, 0:240]; return (x / 239 - .5) * W / H, y / 134 - .5


def paint(c, t, tint="open", k=1.):
    """Fill the frame. k: strength, 1 for a normal scene."""
    a, b = (np.array(q, float) for q in TINT[tint]); x, y = coords(); w = .32 * np.sin(2.1 * x + .11 * t + 1.3 * np.sin(1.7 * y - .07 * t)) + .22 * np.sin(3.3 * y - 1.9 * x + .09 * t)
    A = np.exp(-((x + .62 + .10 * math.sin(.09 * t)) ** 2 + (y + .42 + .3 * w) ** 2) / .34); B = np.exp(-((x - .66 + .12 * math.cos(.07 * t)) ** 2 + (y - .46 + .35 * w) ** 2) / .40); R = .16 * np.exp(-((y + .55 * x - .10 + .5 * w) ** 2) / .020)
    v = np.clip(1.12 - .62 * (x ** 2 * .55 + y ** 2 * 1.5), 0, 1)[..., None]; f = (BASE + k * (.62 * A[..., None] * a + .62 * B[..., None] * b + R[..., None] * (a + b) * .55)) * v
    yy, xx = np.linspace(0, 134, H), np.linspace(0, 239, W); i, j = np.minimum(yy.astype(int), 133), np.minimum(xx.astype(int), 238); fy, fx = (yy - i)[:, None, None], (xx - j)[None, :, None]
    row = f[i] * (1 - fy) + f[i + 1] * fy; full = row[:, j] * (1 - fx) + row[:, j + 1] * fx + grain(); q = np.empty((H, W, 4), np.uint8); q[..., :3] = np.clip(full[..., ::-1] + .5, 0, 255); q[..., 3] = 255
    s = cairo.ImageSurface.create_for_data(bytearray(q.tobytes()), cairo.FORMAT_RGB24, W, H); c.set_source_surface(s, 0, 0); c.paint()
    P, z = cells(); dx = 26 * math.sin(.05 * t); dy = 12 * math.cos(.043 * t); X, Y = P[:, 0] + dx * z, P[:, 1] + dy * z; c.set_source_rgba(.80, .87, 1, .13 * k)
    for m in range(len(z)): r = .55 + 1.15 * z[m]; c.rectangle(X[m], Y[m], r, r)
    c.fill(); S = spikes(); n = int(t // STEP)
    for u, amp in ((n, min(1., (t / STEP - n) / .22) * (1 - max(0., (t / STEP - n - .55) / .45) * .55)), (n - 1, .45 * max(0., 1 - (t / STEP - n) / .7))):
        if u < 0 or amp <= .02: continue
        on = S[u % len(S)]; o = on[np.argsort(X[on])]
        for p in o:
            r = 3.5 + 7.5 * z[p]; g = cairo.RadialGradient(X[p], Y[p], 0, X[p], Y[p], r); g.add_color_stop_rgba(0, .92, .95, 1, .62 * amp * k); g.add_color_stop_rgba(.25, .72, .80, 1, .26 * amp * k); g.add_color_stop_rgba(1, .6, .7, 1, 0); c.set_source(g); c.rectangle(X[p] - r, Y[p] - r, 2 * r, 2 * r); c.fill()
        c.set_line_width(1.1); c.set_source_rgba(.75, .84, 1, .085 * amp * k)                        # a faint thread from each firing cell to its nearest firing neighbour
        for p in o: d = np.hypot(X[on] - X[p], Y[on] - Y[p]); d[on == p] = 1e9; m = on[int(np.argmin(d))]; c.move_to(X[p], Y[p]); c.line_to(X[m], Y[m])
        c.stroke()
def glass(c, x, y, w, h, a=1., r=22):
    """A pane behind a chart: darker than the background, with a thin bright edge."""
    if a <= 0: return
    c.new_path(); [c.arc(x + dx, y + dy, r, s, s + math.pi / 2) for dx, dy, s in ((w - r, r, -math.pi / 2), (w - r, h - r, 0), (r, h - r, math.pi / 2), (r, r, math.pi))]; c.close_path(); c.set_source_rgba(.027, .037, .068, .58 * a); c.fill_preserve(); g = cairo.LinearGradient(x, y, x + w * .3, y + h); g.add_color_stop_rgba(0, 1, 1, 1, .26 * a); g.add_color_stop_rgba(.5, 1, 1, 1, .07 * a); g.add_color_stop_rgba(1, 1, 1, 1, .14 * a); c.set_source(g); c.set_line_width(1.6); c.stroke()
if __name__ == "__main__":
    import time
    for q in TINT:
        s = cairo.ImageSurface(cairo.FORMAT_RGB24, W, H); c = cairo.Context(s); t0 = time.time(); paint(c, 6.4, q); glass(c, 1050, 220, 760, 560); s.flush(); s.write_to_png(str(T / f"bg_{q}.png")); print(q, round(time.time() - t0, 2), "s")
