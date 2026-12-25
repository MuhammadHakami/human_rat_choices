"""The value hill of "Write it on a map": what the map holds at film time t, for the tracer (talk/mazes.py) and for the labels (talk/scenes.py)."""
import numpy as np
MOVES = [(1, 0), (-1, 0), (0, 1), (0, -1)]; TOP = 3.4; T0, SWEEP, WALK, PACE = 5., .28, 11., .62
def smooth(x): x = min(1., max(0., x)); return x * x * x * (10 - 15 * x + 6 * x * x)
def waveof(G, op, g, n):
    v = np.array(G, float); o = np.array(op).reshape(100, 4); nx = np.array([[(r + a) * 10 + k + b if 0 <= r + a < 10 and 0 <= k + b < 10 else r * 10 + k for a, b in MOVES] for r in range(10) for k in range(10)])
    for _ in range(n): v = np.maximum(np.array(G), g * np.where(o > 0, v[nx], 0).max(1))
    return v
def state(M, t):
    """Heights of the 100 places (0 to TOP) and the walked path so far, [(row, column), ...]. It rests on step 9, when the empty old goal has sunk and the agent has turned back."""
    st, G = M["steps"], M["G"]; i = min(len(st) - 1, max(0, int((t - WALK) / PACE))) if t > WALK else 0; full = waveof(G, st[0]["open"], M["gamma"], 18); lo, hi = full.min(), full.max()
    if t < WALK: n = 0 if t < T0 else int((t - T0) / SWEEP); a, b = (waveof(G, st[0]["open"], M["gamma"], min(q, 18)) for q in (n, n + 1)); v = a + (b - a) * (min(1, (t - T0) / SWEEP - n) if t > T0 else 0)
    else: a, b = (np.array(st[min(q, 9)]["v"]) for q in (i, i + 1)); v = a + (b - a) * smooth((t - WALK) / PACE - i)
    P = [tuple(map(float, q["pos"])) for q in st[:i + 1]]
    if t > WALK and i < len(st) - 1: f = smooth((t - WALK) / PACE - i); e = st[i + 1]["pos"]; P.append((P[-1][0] + (e[0] - P[-1][0]) * f, P[-1][1] + (e[1] - P[-1][1]) * f))
    return TOP * np.maximum(0, (v - lo) / (hi - lo)) * smooth((t - 2) / 1.6), P
