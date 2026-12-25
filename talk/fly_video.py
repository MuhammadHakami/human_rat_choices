"""talk/build/fly_talk.mp4: one scored run (wa30#7, own eyes, seed 2), drawn only from its recording: level and path, both eyes, five wall neurons, the walking body.  python talk/fly_video.py"""
import json, math, subprocess, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
R = Path(__file__).resolve().parents[1]; EMB = Path.home() / "Documents/papers/embodiome"; T = R / "talk/build"; sys.path.insert(0, str(EMB)); from arc_fly.arc_compile import compile_frames
z = dict(np.load(EMB / "data/audit/fly_arc_steer_20261218/rec/wa30_7-vision-s2/rec.npz").items()); D = json.loads((R / "poster/build/poster.json").read_text())["eye"]; pal = [tuple(int(c[i:i + 2], 16) for i in (1, 3, 5)) for c in json.loads((R / "site/data/fly/fly.json").read_text())["palette"]]
W, H, BG, FLY, GREY, INK = 1530, 760, (20, 25, 32), (240, 138, 18), (170, 180, 192), (243, 245, 247); F0 = ImageFont.truetype("/usr/share/fonts/liberation/LiberationSans-Bold.ttf", 30)
F = np.load(EMB / "data/arc_corpus/arc_all_levels.npz")["wa30#7"]; b = compile_frames(F)["bbox"]; occ, sp, go, cell = z["occ"], z["spawn"], z["goal"], float(z["cell_mm"]); HH, WW = occ.shape; pad = (HH - (b[1] - b[0] + 1)) // 2; s = 20
def spikes(l):                                                                    # the same OFF neuron as the poster and the study
    v = n = 0; I = 4 * (1 - l / 255)
    for _ in range(30):
        v += (I - v) / 10
        if v >= 1: n += 1; v = 0
    return n
TINT = [[tuple(round(255 * ((30 + v * 1.75) / 255) ** .62 * q) for q in ((.55, .78, 1) if b else (.86, 1, .5))) for v in range(129)] for b in (0, 1)]      # green-reading and blue-reading facets, as on the poster
S = np.array([spikes(v) for v in range(256)]); on = S[z["lum"]] >= .9 * S[int(z["lum"].min())]; xy = lambda i: ((z["xy"][i, 0] / cell + sp[1] + .5) * s, (sp[0] - z["xy"][i, 1] / cell + .5) * s)
base = Image.new("RGB", (W, H), BG); g = ImageDraw.Draw(base)
for r in range(HH):
    for c in range(WW):
        a, d = r - pad + b[0], c - pad + b[2]; inside = b[0] <= a <= b[1] and b[2] <= d <= b[3]; col = pal[F[0][a, d]] if inside else (38, 43, 51); g.rectangle((c * s, r * s, c * s + s - 1, r * s + s - 1), fill=tuple(max(v, 28) for v in col) if not occ[r, c] else tuple(min(236, v) for v in col))
gx, gy = (go[1] + .5) * s, (go[0] + .5) * s; g.polygon([(gx + (20 if i % 2 == 0 else 9) * math.sin(i * math.pi / 5), gy - (20 if i % 2 == 0 else 9) * math.cos(i * math.pi / 5)) for i in range(10)], fill=(242, 176, 30), outline=(21, 24, 29))
yy = np.array(D["yy"]); yy = (yy - yy.min()) / (yy.max() - yy.min()); xx = np.array(D["x"]); ew = 225
hexa = [[[(W - 2 * ew - 15 + e * (ew + 13) + xx[k] * ew + 5.3 * math.sin(a * math.pi / 3), 48 + yy[k] * (ew - 6) - 5.3 * math.cos(a * math.pi / 3)) for a in range(6)] for k in range(721)] for e in (0, 1)]
g.text((W - 2 * ew - 10, 6), "its eyes: orange fires", font=F0, fill=INK); g.text((W - 2 * ew - 10, 290), "five wall neurons", font=F0, fill=INK); 
N = len(z["frame"]); raw = subprocess.run(["ffmpeg", "-v", "error", "-i", R / "site/data/fly/wa30_7-vision-s2.mp4", "-vf", "crop=480:271:0:45,scale=460:260", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout; body = np.frombuffer(raw, np.uint8).reshape(-1, 260, 460, 3); assert abs(len(body) - N) <= 1, (len(body), N)
out = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "25", "-i", "-", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", T / "fly_talk.mp4"], stdin=subprocess.PIPE)
seq = list(range(min(N, len(body)))) + [min(N, len(body)) - 1] * 25                # every frame: the repaired run is half as long
mid = next(j for j in range(len(seq) // 2, len(seq)) if 1 <= (z["p"][int(z["frame"][seq[j]])] > .5).sum() <= 3 and on[seq[j]].sum() > 150)                  # a moment with a wall in view
for j, k in enumerate(seq):
    i = int(z["frame"][k]); im = base.copy(); g = ImageDraw.Draw(im); P = [xy(q) for q in range(0, i + 1, 2)] + [xy(i)]
    if len(P) > 1: g.line(P, fill=FLY, width=6, joint="curve")
    x, y = xy(i); h = float(z["hd"][i]); g.polygon([(x + 17 * (a * math.cos(h) - c * math.sin(h)), y - 17 * (a * math.sin(h) + c * math.cos(h))) for a, c in ((1.3, 0), (-.8, .75), (-.8, -.75))], fill=(21, 24, 29), outline=(255, 255, 255))
    for e in (0, 1):
        for q in range(721): g.polygon(hexa[e][q], fill=FLY if on[k, e, q] else TINT[D["pale"][q]][int(z["lum"][k, e, q])])
    cx, cy = W - ew - 10, 462; g.ellipse((cx - 15, cy - 26, cx + 15, cy + 26), fill=GREY)
    for q, a in enumerate((-90, -45, 0, 45, 90)): th = math.radians(90 + a); f = z["p"][i, q] > .5; col = FLY if f else (74, 85, 99); ex, ey = cx + 112 * math.cos(th), cy - 112 * math.sin(th); g.line((cx + 40 * math.cos(th), cy - 40 * math.sin(th), ex, ey), fill=col, width=13 if f else 6); r = 17 if f else 10; g.ellipse((ex - r, ey - r, ex + r, ey + r), fill=col)
    im.paste(Image.fromarray(body[k]), (W - 460, 500)); g.text((W - 448, 508), "its body, in physics", font=F0, fill=INK); out.stdin.write(im.tobytes())
    if j == mid: im.save(T / "fly_poster.png")
out.stdin.close(); out.wait(); print(len(seq) / 25, "s", (T / "fly_talk.mp4").stat().st_size)
