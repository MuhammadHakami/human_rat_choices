"""The one camera that looks at every room of the film: talk/plates.py traces the empty room with it, talk/engine.py projects the recorded paths with it."""
import numpy as np
SIZE = (1500, 1200); CAM = dict(look=(4.5, -4.62, 0.), fov=22., dist=36., az=-80., el=57.)
def eye_of(): a, e = np.radians(CAM["az"]), np.radians(CAM["el"]); return np.asarray(CAM["look"]) + CAM["dist"] * np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)])
_e = eye_of(); _f = np.asarray(CAM["look"]) - _e; _f /= np.linalg.norm(_f); _r = np.cross(_f, (0, 0, 1)); _r /= np.linalg.norm(_r); _u = np.cross(_r, _f); _t = np.tan(np.radians(CAM["fov"]) / 2)
def project(x, y, z=0.):
    """World (x = column, y = -row, z up) to plate pixels."""
    d = np.array([x, y, z]) - _e; w = d @ _f; return SIZE[0] * (.5 + .5 * (d @ _r) / w / _t), SIZE[1] * (.5 - .5 * (d @ _u) / w / (_t * SIZE[1] / SIZE[0]))
