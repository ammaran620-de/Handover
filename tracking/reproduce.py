"""Recomputes the WILDTRACK score from the saved detections: DATA=<folder> python tracking/reproduce.py
Needs: WILDTRACK (calibrations + annotations_positions), trained_feats.npz, merge.json, tuned.json, mct.py, mct2.py, mct3.py
Everything learned or tuned here uses frames 0-359. Frames 360-399 are only scored."""
import json, os, sys, time, numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.ensemble import HistGradientBoostingClassifier
DATA = os.environ.get("DATA", "data"); HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import mct, mct2, mct3
find = lambda n: next(os.path.join(d, n) for d, _, fs in os.walk(DATA) if n in fs); ROOT = next(os.path.dirname(d) for d, _, _ in os.walk(DATA) if d.endswith("annotations_positions"))
cams = mct.load_wildtrack_cams(ROOT); gt = mct.load_wildtrack_gt(ROOT, range(400)); FOLD = [range(0, 120), range(120, 240), range(240, 360)]; Z = np.load(find("trained_feats.npz")); Z = {k: Z[k] for k in Z.files}
IX = [np.where(Z["frame"] == k)[0] for k in range(400)]; BX = [Z["box"][i] for i in IX]; FE = [mct2.prepare(cams, Z["box"][i].astype(float), Z["cam"][i], Z["reid"][i]) for i in IX]; TEST = range(360, 400)
LOW = {**mct2.BASE, "solo_conf": 0., "fused_conf": .1, "min_support": 0.}
def pairs(H, G):
    if not len(H) or not G: return []
    P = np.array(list(G.values())); C = np.linalg.norm(np.array([h[0] for h in H])[:, None] - P[None], axis=2); r, c = linear_sum_assignment(np.where(C < 100, C, 1e4)); return [i for i, j in zip(r, c) if C[i, j] < 100]
def feats_of(H, D, near):
    out = []
    for i, (p, S, s, mem, f) in enumerate(H):
        q = np.sort(D["s"][mem])[::-1]; vis = mct2.visible(cams, p); X = D["xy"][mem]; d = sorted(np.hypot(*(p - h[0])) for j, h in enumerate(H) if j != i)[:2] + [999, 999]
        out.append([p[0], p[1], s, len(mem), vis, len(mem) / max(1, vis), q[0], q[1] if len(q) > 1 else 0, q.mean(), q.sum(), np.sqrt(np.linalg.eigvalsh(S)[-1]), np.linalg.norm(X - p, axis=1).max(), min(p[0] - mct.ROI[0], mct.ROI[1] - p[0], p[1] - mct.ROI[2], mct.ROI[3] - p[1]), d[0], d[1]] + near(p))
    return np.array(out, float).reshape(-1, 17)
def build(m):
    H = [mct2.merge(cams, FE[k], {**LOW, **m}) for k in range(400)]
    def ctx(k):      # was someone detected at the same place one step before or after?
        N = [np.array([h[0] for h in H[q]]) if 0 <= q < 400 and (q < 360) == (k < 360) and len(H[q]) else None for q in (k - 1, k + 1)]
        return lambda p: [min(300., np.linalg.norm(a - p, axis=1).min()) if a is not None else 300. for a in N]
    X = [feats_of(H[k], FE[k], ctx(k)) for k in range(400)]; Y = [np.isin(np.arange(len(H[k])), pairs(H[k], gt[k])) for k in range(360)]; P = [None] * 400
    fit = lambda fr: [HistGradientBoostingClassifier(max_iter=200, learning_rate=.05, max_leaf_nodes=12, min_samples_leaf=40, l2_regularization=5., random_state=r).fit(np.concatenate([X[k] for k in fr]), np.concatenate([Y[k] for k in fr])) for r in range(3)]
    prob = lambda M, k: np.mean([q.predict_proba(X[k])[:, 1] for q in M], 0) if len(X[k]) else np.zeros(0)
    for h in FOLD:
        M = fit([k for k in range(360) if k < h[0] - 3 or k > h[-1] + 3])
        for k in h: P[k] = prob(M, k)
    M = fit(range(360))
    for k in range(360, 400): P[k] = prob(M, k)
    O = [[(h[0], h[1], float(p), h[3], h[4]) for h, p in zip(H[k], P[k])] for k in range(400)]
    s = np.concatenate(P[:360]); y = np.concatenate(Y); o = np.argsort(-s); tp = np.cumsum(y[o]); n = sum(len(g) for g in gt[:360]); return O, float((2 * tp / (np.arange(1, len(o) + 1) + n)).max())
CAND = []
for m in json.load(open(find("merge.json"))): CAND.append((m, build(m)[0]))
def tracks(ks, q, full=False):
    O = [[o for o in CAND[q["cand"]][1][k] if o[2] >= q["p_min"]] for k in ks]; D = [FE[k] for k in ks]; bx = [BX[k] for k in ks]
    if q["mode"] == "live":
        hyp, used = mct2.track(O, q); return (hyp, O, used) if full else hyp
    T = mct3.tracklets(O, D, bx, q, .5); J = mct3.join(T, q, .5); big = max(T, default=0) + 1; P = {}; pr = [{(int(d["cam"][o[3][0]]), int(d["i"][o[3][0]])): (o[2], j) for j, o in enumerate(x)} for x, d in zip(O, D)]
    for t, v in T.items():
        for k, (p, m) in v["at"].items(): P.setdefault(J[t] + big if t in J else t, {}).setdefault(k, []).append((len(m), p, m))
    hyp = [{} for _ in O]; used = [{} for _ in O]
    for n, at in P.items():
        if len(at) < q["min_len"] or np.mean([max(pr[k][l[2][0]][0] for l in L) for k, L in at.items()]) < q["p_track"]: continue
        X = {k: sum(w * p for w, p, _ in L) / sum(w for w, _, _ in L) for k, L in at.items()}; steps = sorted(X)
        for a, b in zip(steps, steps[1:]):
            if 1 < b - a <= q["fill"] + 1:
                for k in range(a + 1, b): X[k] = X[a] + (X[b] - X[a]) * (k - a) / (b - a)
        if q["ext"]:      # people do not appear from nowhere: extend each end by one step
            a, b = min(X), max(X); A = 2 * X[a] - X[a + 1] if a + 1 in X else X[a]; B = 2 * X[b] - X[b - 1] if b - 1 in X else X[b]
            if a > 0 and mct.in_roi(A): X[a - 1] = A
            if b < len(O) - 1 and mct.in_roi(B): X[b + 1] = B
        for k, p in X.items(): hyp[k][n] = p
        for k, L in at.items(): used[k][pr[k][max(L, key=lambda l: l[0])[2][0]][1]] = n
    return (hyp, O, used) if full else hyp
CFG = json.load(open(find("tuned.json"))); g40 = [gt[k] for k in TEST]; OUT = {}
for mode, name in (("after", "IDs finalised after the clip"), ("live", "live IDs")):
    h = tracks(TEST, CFG[mode]["config"]); e = mct.evaluate(g40, h); e.update(mct2.hota(g40, h)); OUT[mode] = {k: round(float(e[k]), 1) for k in ("IDF1", "MOTA", "HOTA", "FP", "FN", "IDSW", "GT")}; print(name, OUT[mode])
json.dump(OUT, open("reproduced.json", "w"))
