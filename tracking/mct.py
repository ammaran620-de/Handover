"""Multi-camera people tracking on a shared floor map.

boxes per camera -> floor position with uncertainty -> merge across cameras -> track
Units are centimetres. Works for any calibrated cameras; nothing here is learned.
"""
import glob, itertools, json, os, re
import numpy as np
from scipy.optimize import linear_sum_assignment

CAMS = ["CVLab1", "CVLab2", "CVLab3", "CVLab4", "IDIAP1", "IDIAP2", "IDIAP3"]
ROI = (-300.0, 900.0, -900.0, 2700.0)          # annotated floor area
W, H = 1920, 1080
HEAD = 172.0                                   # assumed head height


class Camera:
    def __init__(self, K, R, t):
        self.K, self.R, self.t = K, R, np.asarray(t, float).reshape(3)
        self.C = -R.T @ self.t
        self.Hinv = {z: np.linalg.inv(self._h(z)) for z in (0.0, HEAD)}

    def _h(self, z):
        return self.K @ np.stack([self.R[:, 0], self.R[:, 1], self.R[:, 2] * z + self.t], 1)

    def project(self, P):
        P = np.atleast_2d(np.asarray(P, float))
        c = P @ self.R.T + self.t
        uv = c @ self.K.T
        return uv[:, :2] / uv[:, 2:], c[:, 2]

    def floor(self, u, v, z=0.0):
        """Pixel to point on plane z, with the 2x2 Jacobian. None above the horizon."""
        M = self.Hinv[z]
        q = M @ np.array([u, v, 1.0])
        p = q[:2] / q[2]
        if self.project([[p[0], p[1], z]])[1][0] <= 0:
            return None, None
        return p, (M[:2, :2] - np.outer(p, M[2, :2])) / q[2]


def load_wildtrack_cams(root):
    import cv2
    out = []
    for n in CAMS:
        ip = glob.glob(f"{root}/**/intrinsic_zero/intr_{n}.xml", recursive=True)[0]
        ep = glob.glob(f"{root}/**/extrinsic/extr_{n}.xml", recursive=True)[0]
        m = re.search(r"<camera_matrix.*?<data>(.*?)</data>", open(ip).read(), re.S)
        K = np.array([float(x) for x in m.group(1).split()]).reshape(3, 3)
        txt = open(ep).read()
        num = lambda tag: np.array([float(x) for x in re.search(rf"<{tag}>(.*?)</{tag}>", txt, re.S).group(1).split()])
        out.append(Camera(K, cv2.Rodrigues(num("rvec"))[0], num("tvec")))
    return out


def load_wildtrack_gt(root, frames):
    d = os.path.dirname(glob.glob(f"{root}/**/annotations_positions/*.json", recursive=True)[0])
    gt = []
    for f in frames:
        a = json.load(open(f"{d}/{f * 5:08d}.json"))
        gt.append({int(p["personID"]): np.array([-300 + 2.5 * (p["positionID"] % 480),
                                                -900 + 2.5 * (p["positionID"] // 480)]) for p in a})
    return gt


def in_roi(p):
    return ROI[0] <= p[0] <= ROI[1] and ROI[2] <= p[1] <= ROI[3]


def to_floor(cams, dets, cfg):
    """dets: per camera array [x1,y1,x2,y2,score] -> list of (cam, xy, cov, score, box index)."""
    pts = []
    for c, D in enumerate(dets):
        for i, (x1, y1, x2, y2, s) in enumerate(D):
            h = y2 - y1
            if s < cfg["conf"] or h < cfg["min_h"]:
                continue
            cut = y2 >= H - 8                  # feet outside the picture: use the head instead
            if cut and y1 <= 8:
                continue
            p, J = cams[c].floor((x1 + x2) / 2, y1 if cut else y2, HEAD if cut else 0.0)
            if p is None or not (ROI[0] - 100 < p[0] < ROI[1] + 100 and ROI[2] - 100 < p[1] < ROI[3] + 100):
                continue
            su, sv = 2 + 0.03 * h, 2 + (0.05 if cut else 0.03) * h
            R = J @ np.diag([su ** 2, sv ** 2]) @ J.T + np.eye(2) * 15.0 ** 2
            if np.sqrt(np.linalg.eigvalsh(R)[-1]) > cfg["max_std"]:
                continue
            pts.append((c, p, R, float(s), i))
    return pts


def fuse(ms):
    I = [np.linalg.inv(m[2]) for m in ms]
    P = np.linalg.inv(sum(I))
    return P @ sum(i @ m[1] for i, m in zip(I, ms)), P


def merge_views(cams, pts, cfg):
    """Greedy merging, closest pair first. A person appears at most once per camera."""
    cl = [([m], m[1], m[2]) for m in pts]
    while len(cl) > 1:
        best, bi = np.inf, None
        X = np.array([c[1] for c in cl]); near = np.linalg.norm(X[:, None] - X[None], axis=2)
        for i, j in zip(*np.where(np.triu(near < cfg["merge_cm"], 1))):
            if {m[0] for m in cl[i][0]} & {m[0] for m in cl[j][0]}:
                continue
            d = cl[i][1] - cl[j][1]
            m2 = d @ np.linalg.solve(cl[i][2] + cl[j][2], d)
            if m2 < cfg["merge_chi"] and m2 < best:
                best, bi = m2, (i, j)
        if bi is None:
            break
        i, j = bi
        ms = cl[i][0] + cl[j][0]
        cl = [c for k, c in enumerate(cl) if k not in bi] + [(ms, *fuse(ms))]
    out = []
    for ms, p, P in cl:
        if not in_roi(p):
            continue
        seen = 0
        for cam in cams:
            uv, z = cam.project([[*p, 0.0], [*p, HEAD]])
            seen += bool((z > 0).all() and (uv[:, 0] > 20).all() and (uv[:, 0] < W - 20).all()
                         and uv[1, 1] > 0 and uv[0, 1] < H)
        score = 1 - np.prod([1 - m[3] for m in ms])
        if len(ms) / max(seen, len(ms)) < cfg["min_support"] and score < cfg["solo_conf"]:
            continue
        if score >= cfg["fused_conf"]:
            out.append((p, P, score, [(m[0], m[4]) for m in ms]))
    # two merged people closer than a body width are one person
    out.sort(key=lambda o: (-len(o[3]), -o[2]))
    keep = []
    for o in out:
        if all(np.linalg.norm(o[0] - k[0]) > cfg["nms_cm"] for k in keep):
            keep.append(o)
    return keep


class Track:
    def __init__(self, tid, p, P):
        self.id, self.hits, self.miss = tid, 1, 0
        self.x = np.r_[p, 0, 0]
        self.P = np.zeros((4, 4)); self.P[:2, :2] = P; self.P[2:, 2:] = np.eye(2) * 120.0 ** 2

    def predict(self, dt, acc):
        F = np.eye(4); F[0, 2] = F[1, 3] = dt
        G = np.vstack([np.eye(2) * dt * dt / 2, np.eye(2) * dt])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + G @ G.T * acc ** 2

    def update(self, p, R):
        S = self.P[:2, :2] + R
        K = self.P[:, :2] @ np.linalg.inv(S)
        self.x = self.x + K @ (p - self.x[:2])
        self.P = self.P - K @ S @ K.T
        self.hits += 1; self.miss = 0


def track(frames, cfg, dt=0.5):
    """frames: list of merge_views outputs -> list of {id: xy} per frame."""
    live, nid, out = [], itertools.count(1), []
    for obs in frames:
        for t in live:
            t.predict(dt, cfg["acc"])
        C = np.full((len(live), len(obs)), 1e6)
        for i, t in enumerate(live):
            for j, o in enumerate(obs):
                d = o[0] - t.x[:2]
                if np.linalg.norm(d) < cfg["gate_cm"] * (1 + 0.5 * t.miss):
                    S = t.P[:2, :2] + o[1]
                    C[i, j] = d @ np.linalg.solve(S, d) + np.log(np.linalg.det(S)) + 0.5 * t.miss
        r, c = linear_sum_assignment(C) if C.size else ([], [])
        used = set()
        for i, j in zip(r, c):
            if C[i, j] < 1e6:
                live[i].update(obs[j][0], obs[j][1]); used.add(j); live[i]._f = True
        for t in live:
            if not getattr(t, "_f", False):
                t.miss += 1
            t._f = False
        live = [t for t in live if t.miss <= cfg["max_miss"]]
        for j, o in enumerate(obs):
            if j not in used and o[2] >= cfg["birth_conf"]:
                live.append(Track(next(nid), o[0], o[1]))
        out.append({t.id: t.x[:2].copy() for t in live
                    if t.miss <= cfg["coast"] and t.hits >= cfg["min_hits"] and in_roi(t.x[:2])})
    return out


BASE = dict(conf=0.3, min_h=40, max_std=120.0, merge_cm=120.0, merge_chi=9.0, min_support=0.34, solo_conf=0.85,
            fused_conf=0.5, nms_cm=35.0, acc=120.0, gate_cm=150.0, max_miss=4, birth_conf=0.6, coast=0, min_hits=1)


def run(cams, all_dets, cfg):
    return track([merge_views(cams, to_floor(cams, d, cfg), cfg) for d in all_dets], cfg)


def evaluate(gt, hyp, thr=100.0):
    """Floor-plane MOTA and IDF1 with a 1 m match radius (the usual WILDTRACK protocol)."""
    tp = idsw = fp = fn = n = 0
    last, prev, co = {}, {}, {}
    ng, nh = {}, {}
    for g, h in zip(gt, hyp):
        gi, hi = list(g), list(h)
        n += len(gi)
        for i in gi: ng[i] = ng.get(i, 0) + 1
        for i in hi: nh[i] = nh.get(i, 0) + 1
        D = np.array([[np.linalg.norm(g[a] - h[b]) for b in hi] for a in gi]).reshape(len(gi), len(hi))
        for a, b in zip(*np.where(D <= thr)):
            k = (gi[a], hi[b]); co[k] = co.get(k, 0) + 1
        C = np.where(D <= thr, D, 1e6)
        for a in range(len(gi)):               # keep last frame's pairing while it is still valid
            for b in range(len(hi)):
                if prev.get(gi[a]) == hi[b] and D[a, b] <= thr:
                    C[a, b] = -1e3
        r, c = linear_sum_assignment(C) if C.size else ([], [])
        m = [(gi[a], hi[b]) for a, b in zip(r, c) if C[a, b] < 1e6]
        for a, b in m:
            idsw += a in last and last[a] != b
            last[a] = b
        prev = dict(m)
        tp += len(m); fn += len(gi) - len(m); fp += len(hi) - len(m)
    G, T = list(ng), list(nh)
    M = np.array([[co.get((a, b), 0) for b in T] for a in G]).reshape(len(G), len(T))
    r, c = linear_sum_assignment(-M) if M.size else ([], [])
    idtp = M[r, c].sum() if M.size else 0
    return dict(IDF1=200.0 * idtp / max(1, n + sum(nh.values())), MOTA=100.0 * (1 - (fn + fp + idsw) / max(1, n)),
                precision=100.0 * tp / max(1, tp + fp), recall=100.0 * tp / max(1, n), FP=fp, FN=fn, IDSW=int(idsw),
                GT=n, people=len(G), tracks=len(T))
