"""A small GPU path tracer (NVIDIA Warp) for the poster's 3-D pictures: triangles, soft sun + sky, gloss, thin wings, depth of field,
transparent background with a shadow catcher. Geometry comes from recorded data (poster/scenes.py); nothing here knows about it."""
import numpy as np, warp as wp
# optimization_level 2: level 3 miscompiles this kernel on CUDA (Warp 1.14, illegal memory access)
wp.config.log_level = wp.LOG_WARNING; wp.init(); wp.set_module_options({"enable_backward": False, "optimization_level": 2})
DIFFUSE, COAT, WING, GLOW = 0, 1, 2, 3
BOARD, STONE, SLATE, CLOTH, LAMP = 5, 6, 7, 8, 9                                    # painted fibreboard, the textured floor of the VR maze, cut slate, curtain cloth, a softly lit panel


class Scene:
    def __init__(self): self.V, self.N, self.F, self.C, self.M, self.n = [], [], [], [], [], 0
    def add(self, v, f, col, mat=DIFFUSE, normals=None):
        v, f = np.asarray(v, np.float32), np.asarray(f, np.int32); col = np.asarray(col, np.float32)
        if normals is None: v, f = v[f].reshape(-1, 3), np.arange(len(f) * 3, dtype=np.int32).reshape(-1, 3); t = v.reshape(-1, 3, 3); g = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); g /= np.linalg.norm(g, axis=1, keepdims=True) + 1e-12; normals = np.repeat(g, 3, 0)
        self.V.append(v); self.N.append(np.asarray(normals, np.float32)); self.F.append(f + self.n); self.n += len(v)
        self.C.append(np.broadcast_to(col, (len(f), 3)).astype(np.float32)); self.M.append(np.full(len(f), mat, np.int32))
    def box(self, lo, hi, col, mat=DIFFUSE, bevel=0.0):
        (x0, y0, z0), (x1, y1, z1) = lo, hi; b = bevel
        if b <= 0:
            v = np.array([[x, y, z] for z in (z0, z1) for y in (y0, y1) for x in (x0, x1)]); f = [[0, 2, 1], [1, 2, 3], [4, 5, 6], [5, 7, 6], [0, 1, 4], [1, 5, 4], [2, 6, 3], [3, 6, 7], [0, 4, 2], [2, 4, 6], [1, 3, 5], [3, 7, 5]]
            return self.add(v, f, col, mat)
        rings = [[(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)], [(x0, y0, z1 - b), (x1, y0, z1 - b), (x1, y1, z1 - b), (x0, y1, z1 - b)], [(x0 + b, y0 + b, z1), (x1 - b, y0 + b, z1), (x1 - b, y1 - b, z1), (x0 + b, y1 - b, z1)]]   # chamfered top edge
        v = np.array(rings).reshape(-1, 3); f = [[8, 9, 10], [8, 10, 11]]
        for r in (0, 4):
            for k in range(4): a, c = r + k, r + (k + 1) % 4; f += [[a, c, c + 4], [a, c + 4, a + 4]]
        self.add(v, f, col, mat)
    def tube(self, P, rad, col, mat=COAT, sides=10):
        P = np.asarray(P, float); keep = np.r_[True, np.linalg.norm(np.diff(P, axis=0), axis=1) > 1e-6]; P = P[keep]
        if len(P) < 2: return
        T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-12; a = np.linspace(0, 2 * np.pi, sides, endpoint=False); v, n = [], []
        for p, t in zip(P, T):
            u = np.cross(t, [0, 0, 1.0]); u = u / np.linalg.norm(u) if np.linalg.norm(u) > 1e-6 else np.array([1.0, 0, 0]); w = np.cross(t, u); d = np.cos(a)[:, None] * u + np.sin(a)[:, None] * w; v.append(p + rad * d); n.append(d)
        f = [[i * sides + j, i * sides + (j + 1) % sides, (i + 1) * sides + (j + 1) % sides] for i in range(len(P) - 1) for j in range(sides)] + [[i * sides + j, (i + 1) * sides + (j + 1) % sides, (i + 1) * sides + j] for i in range(len(P) - 1) for j in range(sides)]
        self.add(np.concatenate(v), f, col, mat, np.concatenate(n)); self.ball(P[0], rad, col, mat); self.ball(P[-1], rad, col, mat)
    def ball(self, c, r, col, mat=COAT, n=18, squash=1.0):
        th, ph = np.meshgrid(np.linspace(0, np.pi, n), np.linspace(0, 2 * np.pi, 2 * n)); d = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], -1).reshape(-1, 3); k = lambda i, j: i * n + j
        f = [[k(i, j), k(i, j + 1), k(i + 1, j + 1)] for i in range(2 * n - 1) for j in range(n - 1)] + [[k(i, j), k(i + 1, j + 1), k(i + 1, j)] for i in range(2 * n - 1) for j in range(n - 1)]
        self.add(np.asarray(c) + d * [r, r, r * squash], f, col, mat, d)
    def prism(self, poly, z0, z1, col, mat=COAT):
        """A star-shaped polygon (counter-clockwise, around its mean) extruded from z0 to z1."""
        P = np.asarray(poly, float); n = len(P); c = P.mean(0); v = np.concatenate([np.c_[P, np.full(n, z0)], np.c_[P, np.full(n, z1)], [[*c, z1]]]); f = []
        for i in range(n): j = (i + 1) % n; f += [[i, j, n + j], [i, n + j, n + i], [n + i, n + j, 2 * n]]
        self.add(v, f, col, mat)
    def star(self, x, y, r, z0, z1, col, rot=0.0):
        a = np.arange(10) * np.pi / 5 + np.pi / 2 + rot; q = np.where(np.arange(10) % 2, .42, 1.0) * r; self.prism(np.c_[x + q * np.cos(a), y + q * np.sin(a)], z0, z1, col)
    def ring(self, x, y, r, rad, z, col, mat=COAT): a = np.linspace(0, 2 * np.pi, 49); self.tube(np.c_[x + r * np.cos(a), y + r * np.sin(a), np.full(49, z)], rad, col, mat)


@wp.struct
class Cam:
    o: wp.vec3; r: wp.vec3; u: wp.vec3; f: wp.vec3; tanx: float; tany: float; lens: float; focus: float
    sun: wp.vec3; sun_col: wp.vec3; sun_r: float; zen: wp.vec3; hor: wp.vec3; catch_z: float; eye_l: wp.vec3; eye_r: wp.vec3; ax_l: wp.vec3; ax_r: wp.vec3; facet: float; tex: float


@wp.func
def sky(d: wp.vec3, c: Cam): t = wp.clamp(d[2] * 0.5 + 0.5, 0.0, 1.0); return c.hor * (1.0 - t) + c.zen * t

@wp.func
def onb(n: wp.vec3, l: wp.vec3):
    s = wp.where(n[2] >= 0.0, 1.0, -1.0); a = -1.0 / (s + n[2]); b = n[0] * n[1] * a
    return wp.normalize(wp.vec3(1.0 + s * n[0] * n[0] * a, s * b, -s * n[0]) * l[0] + wp.vec3(b, s + n[1] * n[1] * a, -n[1]) * l[1] + n * l[2])

@wp.func
def cosine(n: wp.vec3, s1: float, s2: float): r = wp.sqrt(s1); p = 6.2831853 * s2; return onb(n, wp.vec3(r * wp.cos(p), r * wp.sin(p), wp.sqrt(wp.max(0.0, 1.0 - s1))))

@wp.func
def sundir(c: Cam, s1: float, s2: float): r = c.sun_r * wp.sqrt(s1); p = 6.2831853 * s2; return onb(c.sun, wp.vec3(r * wp.cos(p), r * wp.sin(p), 1.0))

@wp.func
def lit(m: wp.uint64, mat: wp.array(dtype=wp.int32), p: wp.vec3, d: wp.vec3):
    """Transmission toward the sun: wings let most light through, everything else blocks it."""
    o = p; t = float(1.0)
    for i in range(4):
        q = wp.mesh_query_ray(m, o, d, 1.0e6)
        if not q.result: return t
        if mat[q.face] != 2: return 0.0
        t = t * 0.75; o = o + d * (q.t + 1.0e-3)
    return t

@wp.func
def fbm(p: wp.vec3, oct: int):
    """Smooth noise in several sizes, about -1 to 1."""
    a = float(0.55); v = float(0.0); q = p; st = wp.rand_init(7)
    for i in range(oct): v = v + a * wp.noise(st, q); q = q * 2.03 + wp.vec3(3.1, 1.7, 5.3); a = a * 0.5
    return v

@wp.func
def grain(p: wp.vec3, m: int, k: float):
    """Height of a surface's fine relief; its slope tilts the normal."""
    if m == 5: return 0.010 * fbm(p * (9.0 * k), 3) + 0.006 * fbm(p * (46.0 * k), 2)
    if m == 6: h = fbm(p * (3.1 * k), 5); return 0.050 * h + 0.045 * wp.abs(fbm(p * (1.7 * k) + wp.vec3(9.0, 2.0, 4.0), 4))
    if m == 7: return 0.022 * fbm(wp.vec3(p[0] * 5.0, p[1] * 5.0, p[2] * 17.0) * k, 4) + 0.008 * fbm(p * (40.0 * k), 2)
    if m == 8: return 0.006 * fbm(wp.vec3(p[0] * 3.0, p[1] * 3.0, p[2] * 0.7) * k, 3)
    return 0.0


@wp.kernel
def trace(m: wp.uint64, N: wp.array(dtype=wp.vec3), I: wp.array(dtype=wp.int32), C: wp.array(dtype=wp.vec3), M: wp.array(dtype=wp.int32), c: Cam, W: int, H: int, spp: int, seed: int, out: wp.array(dtype=wp.vec4)):
    tid = wp.tid(); px = tid % W; py = tid // W; acc = wp.vec3(0.0); al = float(0.0); rs = wp.rand_init(seed, tid)
    for s in range(spp):
        x = (2.0 * (float(px) + wp.randf(rs)) / float(W) - 1.0) * c.tanx; y = (1.0 - 2.0 * (float(py) + wp.randf(rs)) / float(H)) * c.tany
        d = wp.normalize(c.f + c.r * x + c.u * y); o = c.o
        if c.lens > 0.0:
            fp = c.o + d * (c.focus / wp.dot(d, c.f)); r = c.lens * wp.sqrt(wp.randf(rs)); a = 6.2831853 * wp.randf(rs); o = c.o + c.r * (r * wp.cos(a)) + c.u * (r * wp.sin(a)); d = wp.normalize(fp - o)
        th = wp.vec3(1.0); L = wp.vec3(0.0); hit_any = float(1.0)
        for b in range(7):
            q = wp.mesh_query_ray(m, o, d, 1.0e6)
            if b == 0:                                             # the page under the models catches their shadow only
                if not q.result or (c.catch_z > -1.0e5 and o[2] + d[2] * q.t < c.catch_z):
                    hit_any = 0.0
                    if c.catch_z > -1.0e5 and d[2] < -1.0e-4:
                        p = o + d * ((c.catch_z - o[2]) / d[2]); n = wp.vec3(0.0, 0.0, 1.0); sd = sundir(c, wp.randf(rs), wp.randf(rs)); kd = cosine(n, wp.randf(rs), wp.randf(rs)); k1 = lit(m, M, p + n * 1.0e-3, sd); qq = wp.mesh_query_ray(m, p + n * 1.0e-3, kd, 1.0e6); k2 = float(1.0)
                        if qq.result: k2 = 0.0
                        ws = c.sun_col[1] * c.sun[2]; wk = 0.5 * (c.zen[1] + c.hor[1]); hit_any = 0.62 * (1.0 - (ws * k1 + wk * k2) / (ws + wk))
                    break
            if not q.result: L = L + wp.cw_mul(th, sky(d, c)); break
            f = q.face; p = o + d * q.t; mt = M[f]; col = C[f]
            n = wp.normalize(N[I[3 * f]] * q.u + N[I[3 * f + 1]] * q.v + N[I[3 * f + 2]] * (1.0 - q.u - q.v)); g = q.normal
            if wp.dot(g, d) > 0.0: g = -g
            if wp.dot(n, g) < 0.0: n = -n
            if mt == 3: L = L + wp.cw_mul(th, col * 1.5); break
            if mt >= 5 and b < 2:                                                  # surfaces with a texture: colour and relief from the same noise, in the scene's own units
                kt = c.tex; h0 = grain(p, mt, kt); ep = 0.012 / kt; gr = wp.vec3(grain(p + wp.vec3(ep, 0.0, 0.0), mt, kt) - h0, grain(p + wp.vec3(0.0, ep, 0.0), mt, kt) - h0, grain(p + wp.vec3(0.0, 0.0, ep), mt, kt) - h0) / ep / kt; n = wp.normalize(n - (gr - n * wp.dot(gr, n)) * 0.9)
                if wp.dot(n, g) < 0.05: n = g
                if mt == 5: col = col * (1.0 + 0.16 * fbm(p * (2.3 * kt), 4) + 0.10 * fbm(p * (30.0 * kt), 2))
                if mt == 6: tv = fbm(p * (3.1 * kt), 5); tw = wp.abs(fbm(p * (1.7 * kt) + wp.vec3(9.0, 2.0, 4.0), 4)); col = col * (0.82 + 0.75 * tv + 0.20 * fbm(p * (24.0 * kt), 2)); col = col * (1.0 - 0.45 * wp.exp(-tw * 34.0))
                if mt == 7: tv = fbm(wp.vec3(p[0] * 3.0, p[1] * 3.0, p[2] * 14.0) * kt, 4); col = col * (0.86 + 0.75 * tv)
                if mt == 8: col = col * (0.94 + 0.12 * fbm(wp.vec3(p[0] * 4.0, p[1] * 4.0, p[2] * 0.6) * kt, 3))
                col = wp.vec3(wp.clamp(col[0], 0.004, 0.94), wp.clamp(col[1], 0.004, 0.94), wp.clamp(col[2], 0.004, 0.94))
            if mt == 9 and b == 0: L = L + wp.cw_mul(th, col * 1.15)
            if mt == 2:
                if wp.randf(rs) < 0.62: o = p + d * 1.0e-3; th = wp.cw_mul(th, wp.vec3(0.97, 0.96, 0.93)); continue
            fr = float(0.0); rough = float(0.0)
            if mt == 1 or mt == 2: k = wp.clamp(1.0 + wp.dot(d, n), 0.0, 1.0); fr = 0.045 + 0.6 * k * k * k * k * k; rough = 0.12
            if mt == 5 or mt == 6 or mt == 7 or mt == 9: k = wp.clamp(1.0 + wp.dot(d, n), 0.0, 1.0); fr = 0.035 + 0.5 * k * k * k * k * k; rough = wp.where(mt == 6, 0.16, 0.30)
            if mt == 4:                                                             # compound eye: facets on a hexagonal lattice (drawn, not measured)
                ec = c.eye_l; ax = c.ax_l
                if wp.length(p - c.eye_r) < wp.length(p - c.eye_l): ec = c.eye_r; ax = c.ax_r
                e = wp.normalize(p - ec); t1 = wp.normalize(wp.cross(wp.vec3(0.0, 0.0, 1.0), ax)); t2 = wp.cross(ax, t1); s3 = 1.7320508
                ex = wp.dot(e, t1); ey = wp.dot(e, t2); rr = wp.sqrt(ex * ex + ey * ey) + 1.0e-6; sc = wp.acos(wp.clamp(wp.dot(e, ax), -1.0, 1.0)) / rr / c.facet      # equidistant from the eye's own axis: even facets
                u = ex * sc; v = ey * sc; a1 = wp.vec2(u - wp.round(u), v - s3 * wp.round(v / s3)); a2 = wp.vec2(u - wp.floor(u) - 0.5, v - s3 * (wp.floor(v / s3) + 0.5)); h = a1
                if wp.dot(a2, a2) < wp.dot(a1, a1): h = a2
                edge = wp.max(wp.abs(h[0]), wp.max(wp.abs(0.5 * h[0] + 0.5 * s3 * h[1]), wp.abs(0.5 * h[0] - 0.5 * s3 * h[1])))
                tg = t1; bt = t2; n = wp.normalize(n + tg * (0.9 * h[0]) + bt * (0.9 * h[1]))
                if edge > 0.43: col = col * 0.22
                k = wp.clamp(1.0 + wp.dot(d, n), 0.0, 1.0); fr = 0.06 + 0.6 * k * k * k * k * k; rough = 0.08
            if wp.randf(rs) < fr:
                rd = d - n * (2.0 * wp.dot(d, n)); d = wp.normalize(rd + cosine(n, wp.randf(rs), wp.randf(rs)) * rough)
                if wp.dot(d, g) <= 0.0: d = wp.normalize(d - g * (2.0 * wp.dot(d, g)))
                sp = wp.dot(d, c.sun)
                if sp > 0.97: L = L + wp.cw_mul(th, c.sun_col) * (lit(m, M, p + g * 1.0e-3, c.sun) * 1.4)
                o = p + g * 1.0e-3; continue
            th = wp.cw_mul(th, col); sd = sundir(c, wp.randf(rs), wp.randf(rs)); nl = wp.dot(n, sd)
            if nl > 0.0 and wp.dot(g, sd) > 0.0: L = L + wp.cw_mul(th, c.sun_col) * (nl * lit(m, M, p + g * 1.0e-3, sd))
            d = cosine(n, wp.randf(rs), wp.randf(rs))
            if wp.dot(d, g) <= 0.0: d = wp.normalize(d - g * (2.0 * wp.dot(d, g)) + g * 1.0e-3)
            o = p + g * 1.0e-3
            if b > 2:
                k = wp.max(th[0], wp.max(th[1], th[2]))
                if wp.randf(rs) > k: break
                th = th / k
        lm = wp.max(L[0], wp.max(L[1], L[2]))
        if lm > 8.0: L = L * (8.0 / lm)
        acc = acc + L * hit_any * wp.where(hit_any >= 1.0, 1.0, 0.0); al = al + hit_any
    out[tid] = out[tid] + wp.vec4(acc[0], acc[1], acc[2], al)


def render(sc, path, W, H, eye, look, fov, spp=256, sun=(-.45, -.35, .82), sun_col=(2.3, 2.15, 1.9), sun_r=.10, zen=(.95, 1.0, 1.08), hor=(.72, .72, .74), lens=0.0, focus=None, catch_z=None, up=(0, 0, 1),
           eyes=None, facet=.0763, tex=1.0, exposure=1.0, bg=None, device="cuda:0"):
    """fov: horizontal, degrees. catch_z: height of the shadow catcher (None: no catcher). bg: fill colour behind (None: transparent)."""
    from PIL import Image
    nz = lambda v: np.asarray(v, float) / np.linalg.norm(v); e, f = np.asarray(eye, float), nz(np.asarray(look, float) - eye); r = nz(np.cross(f, up)); u = np.cross(r, f)
    c = Cam(); c.o, c.r, c.u, c.f = wp.vec3(*e), wp.vec3(*r), wp.vec3(*u), wp.vec3(*f); c.tanx = float(np.tan(np.radians(fov) / 2)); c.tany = c.tanx * H / W; c.lens = float(lens); c.focus = float(focus or np.linalg.norm(np.asarray(look) - e))
    c.sun, c.sun_col, c.sun_r, c.zen, c.hor = wp.vec3(*nz(sun)), wp.vec3(*sun_col), float(sun_r), wp.vec3(*zen), wp.vec3(*hor); c.catch_z = float(catch_z) if catch_z is not None else -1e6
    if eyes is not None: c.eye_l, c.ax_l, c.eye_r, c.ax_r = (wp.vec3(*map(float, v)) for v in eyes)      # sphere centre and axis of each eye
    c.facet = float(facet); c.tex = float(tex)
    V, N, F = np.concatenate(sc.V), np.concatenate(sc.N), np.concatenate(sc.F)
    with wp.ScopedDevice(device):
        idx = wp.array(F.ravel(), dtype=wp.int32); mesh = wp.Mesh(points=wp.array(V, dtype=wp.vec3), indices=idx, bvh_constructor="sah"); a = [wp.array(N, dtype=wp.vec3), idx, wp.array(np.concatenate(sc.C), dtype=wp.vec3), wp.array(np.concatenate(sc.M), dtype=wp.int32)]
        out = wp.zeros(W * H, dtype=wp.vec4); chunk = max(1, min(spp, int(6e7 // (W * H)) or 1)); done = 0
        while done < spp: wp.launch(trace, dim=W * H, inputs=[mesh.id, *a, c, W, H, chunk, 1000 + done, out]); wp.synchronize(); done += chunk
        im = out.numpy().reshape(H, W, 4) / done
    al = im[..., 3:]; rgb = im[..., :3] / np.maximum(al, 1e-6) * exposure * .62; al = np.where(al < .7, np.clip(al - .05, 0, 1) / .65 * .7, al)   # drop the faint far shadow
    rgb = np.where(rgb < .6, rgb, .6 + .4 * np.tanh((rgb - .6) / .4)); rgb = np.where(rgb <= .0031308, 12.92 * rgb, 1.055 * np.maximum(rgb, 1e-9) ** (1 / 2.4) - .055)
    if bg is not None: rgb = rgb * al + (1 - al) * np.asarray(bg); al = np.ones_like(al)
    Image.fromarray((np.clip(np.concatenate([rgb, al], -1), 0, 1) * 255 + .5).astype(np.uint8), "RGBA").save(path)
