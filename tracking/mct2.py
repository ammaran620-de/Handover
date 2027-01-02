"""Multi-camera tracking, version 2: floor position plus appearance, with an optional site zone."""
import itertools
import numpy as np
from scipy.optimize import linear_sum_assignment
import mct

BASE = dict(conf=.2, max_std=200, merge_cm=100, merge_chi=9, wa=4.0, min_sim=0.0, min_support=.34, solo_conf=.8, fused_conf=.7, nms_cm=50,
            acc=120, gate_cm=120, wt=6.0, wid=3.0, max_miss=8, birth_conf=.85, coast=0, min_hits=1, ema=.8)
SPACE = dict(conf=[.1, .2, .3], max_std=[80, 120, 200], merge_cm=[60, 80, 100, 130], merge_chi=[6, 9, 14, 20], wa=[0, 2, 4, 8, 16], min_sim=[0., .2, .35], min_support=[.25, .34, .5],
             solo_conf=[.7, .8, .9, 1.1], fused_conf=[.5, .7, .8, .9], nms_cm=[30, 40, 50, 60], acc=[60, 120, 200], gate_cm=[80, 120, 160, 200], wt=[0, 3, 6, 12, 25], wid=[0, 3, 6],
             max_miss=[2, 4, 8, 16], birth_conf=[.7, .8, .9, .95], coast=[0, 1], min_hits=[1, 2], ema=[.6, .8, .9])


def prepare(cams, box, cam, feat, hidden=False, rel=0.):
    """All detections of one time step -> floor points with uncertainty, visibility and appearance.
    hidden: when a box is too short for a standing person, the legs may be hidden (forklift, shelf, table), so the
    true position is somewhere between the feet estimate and the head estimate. rel: extra error per metre of distance."""
    keep, xy, R, seen, alt, aR = [], [], [], [], [], []
    for i, (x1, y1, x2, y2, s) in enumerate(box):
        h = y2 - y1; cut = y2 >= mct.H - 8
        if h < 40 or (cut and y1 <= 8):
            continue
        p, J = cams[cam[i]].floor((x1 + x2) / 2, y1 if cut else y2, mct.HEAD if cut else 0.0)
        near_roi = lambda a: mct.ROI[0] - 100 < a[0] < mct.ROI[1] + 100 and mct.ROI[2] - 100 < a[1] < mct.ROI[3] + 100
        if p is None or not (hidden or near_roi(p)):
            continue
        o2, r2 = np.full(2, np.nan), np.eye(2)
        if hidden and not cut and y1 > 8:
            q, Jq = cams[cam[i]].floor((x1 + x2) / 2, y1, mct.HEAD); C = cams[cam[i]].C
            if q is not None:
                far, nearer = np.hypot(*(p - C[:2])), np.hypot(*(q - C[:2])); tall = C[2] - (C[2] - mct.HEAD) * far / max(nearer, 1.)
                if tall < .9 * mct.HEAD:       # too short to be standing: legs may be hidden, keep the head-based position too
                    u = (q - C[:2]) / max(nearer, 1.); s_h = 8. * nearer / max(C[2] - mct.HEAD, 20.); o2 = q; r2 = Jq @ np.diag([(2 + .03 * h) ** 2, 9.]) @ Jq.T + np.eye(2) * (225. + (rel * nearer) ** 2) + np.outer(u, u) * s_h ** 2
        r = J @ np.diag([(2 + .03 * h) ** 2, (2 + (.05 if cut else .03) * h) ** 2]) @ J.T + np.eye(2) * (225. + (rel * np.hypot(*(p - cams[cam[i]].C[:2]))) ** 2)
        sd = np.sqrt(np.linalg.eigvalsh(r)[-1])
        if np.isfinite(o2[0]) and not near_roi(o2):
            o2 = np.full(2, np.nan)
        if (sd <= 200 and near_roi(p)) or np.isfinite(o2[0]):
            keep.append(i); xy.append(p); R.append(r); seen.append(sd); alt.append(o2); aR.append(r2)
    k = np.array(keep, int)
    f = np.asarray(feat[k], np.float32) if len(k) else np.zeros((0, feat.shape[1]), np.float32)
    f = f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-6)
    return dict(i=k, cam=np.asarray(cam)[k].astype(int), s=np.asarray(box)[k, 4] if len(k) else np.zeros(0), xy=np.array(xy).reshape(-1, 2), R=np.array(R).reshape(-1, 2, 2), sd=np.array(seen), alt=np.array(alt).reshape(-1, 2), aR=np.array(aR).reshape(-1, 2, 2), f=f)


def visible(cams, p):
    n = 0
    for c in cams:
        uv, z = c.project([[*p, 0.], [*p, mct.HEAD]])
        n += bool((z > 0).all() and 20 < uv[0, 0] < mct.W - 20 and 20 < uv[1, 0] < mct.W - 20 and uv[1, 1] > 0 and uv[0, 1] < mct.H)
    return n


def merge(cams, D, g, zone=None):
    ok = (D["s"] >= g["conf"]) & ((D["sd"] <= g["max_std"]) | np.isfinite(D["alt"][:, 0])); n = int(ok.sum())
    if not n:
        return []
    ix = np.where(ok)[0]; X = D["xy"][ix].copy(); I = np.linalg.inv(D["R"][ix]); F = D["f"][ix].copy(); mask = 1 << D["cam"][ix]; mem = [[a] for a in ix]; S = np.linalg.inv(I); alive = np.ones(n, bool)

    def cost(a):
        d = X - X[a]; V = S + S[a]; det = V[:, 0, 0] * V[:, 1, 1] - V[:, 0, 1] ** 2
        m2 = (V[:, 1, 1] * d[:, 0] ** 2 - 2 * V[:, 0, 1] * d[:, 0] * d[:, 1] + V[:, 0, 0] * d[:, 1] ** 2) / det
        sim = (F @ F[a]) / (np.linalg.norm(F, axis=1) * np.linalg.norm(F[a]) + 1e-9)
        bad = ~alive | ((mask & mask[a]) != 0) | (np.hypot(d[:, 0], d[:, 1]) > g["merge_cm"]) | (m2 > g["merge_chi"]) | (sim < g["min_sim"])
        c = m2 + g["wa"] * (1 - sim); c[bad] = np.inf; c[a] = np.inf
        return c
    C = np.stack([cost(a) for a in range(n)])
    while True:
        k = int(C.argmin()); a, b = divmod(k, n)
        if not np.isfinite(C[a, b]):
            break
        P = np.linalg.inv(I[a] + I[b]); X[a] = P @ (I[a] @ X[a] + I[b] @ X[b]); I[a] = I[a] + I[b]; S[a] = P; F[a] += F[b]; mask[a] |= mask[b]; mem[a] += mem[b]; alive[b] = False
        C[b] = np.inf; C[:, b] = np.inf; c = cost(a); C[a] = c; C[:, a] = c
    if np.isfinite(D["alt"][ix]).any():        # second look: people whose legs may be hidden
        pos = lambda a: [(X[a], S[a])] + ([(D["alt"][mem[a][0]], D["aR"][mem[a][0]])] if len(mem[a]) == 1 and np.isfinite(D["alt"][mem[a][0]][0]) else [])
        while True:
            best = (np.inf,)
            for a in np.where(alive)[0]:
                if len(pos(a)) < 2: continue
                for b in np.where(alive)[0]:
                    if a == b or mask[a] & mask[b]: continue
                    sim = F[a] @ F[b] / (np.linalg.norm(F[a]) * np.linalg.norm(F[b]) + 1e-9)
                    if sim < max(g["min_sim"], .5): continue
                    for pb, Sb in pos(b):
                        pa, Sa = pos(a)[1]; d = pa - pb; m2 = d @ np.linalg.solve(Sa + Sb, d); c = m2 + g["wa"] * (1 - sim)
                        if np.hypot(*d) <= 1.5 * g["merge_cm"] and m2 <= g["merge_chi"] and c < best[0]: best = (c, a, b, pa, Sa, pb, Sb)
            if len(best) == 1: break
            _, a, b, pa, Sa, pb, Sb = best; Ia, Ib = np.linalg.inv(Sa), np.linalg.inv(Sb); S[a] = np.linalg.inv(Ia + Ib); X[a] = S[a] @ (Ia @ pa + Ib @ pb); I[a] = Ia + Ib; F[a] += F[b]; mask[a] |= mask[b]; mem[a] += mem[b]; alive[b] = False
    out = []
    for a in np.where(alive)[0]:
        p = X[a]
        if len(mem[a]) == 1 and D["sd"][mem[a][0]] > g["max_std"]:
            continue
        if not mct.in_roi(p) or (zone is not None and not zone(p)):
            continue
        s = 1 - np.prod(1 - D["s"][mem[a]]); m = len(mem[a])
        if s < g["fused_conf"] or (s < g["solo_conf"] and m / max(m, visible(cams, p)) < g["min_support"]):
            continue
        out.append((p.copy(), S[a], s, mem[a], F[a] / np.linalg.norm(F[a])))
    out.sort(key=lambda o: (-len(o[3]), -o[2])); keep = []
    for o in out:
        if all(np.hypot(*(o[0] - k[0])) > g["nms_cm"] for k in keep):
            keep.append(o)
    return keep


def track(obs, g, dt=.5):
    live, nid, out, why = [], itertools.count(1), [], []
    for O in obs:
        for t in live:
            t.predict(dt, g["acc"])
        C = np.full((len(live), len(O)), 1e6)
        for i, t in enumerate(live):
            for j, o in enumerate(O):
                d = o[0] - t.x[:2]
                if np.hypot(*d) < g["gate_cm"] * (1 + .4 * t.miss):
                    V = t.P[:2, :2] + o[1]; C[i, j] = d @ np.linalg.solve(V, d) + .5 * np.log(np.linalg.det(V)) + g["wt"] * (1 - t.f @ o[4]) + g["wid"] * .2 * t.miss
        used, hit = {}, set()
        for i, j in zip(*linear_sum_assignment(C)) if C.size else []:
            if C[i, j] < 1e6:
                t = live[i]; t.update(O[j][0], O[j][1]); t.f = g["ema"] * t.f + (1 - g["ema"]) * O[j][4]; t.f /= np.linalg.norm(t.f); used[j] = t.id; hit.add(i)
        for i, t in enumerate(live):
            t.miss += i not in hit
        live = [t for t in live if t.miss <= g["max_miss"]]
        for j, o in enumerate(O):
            if j not in used and o[2] >= g["birth_conf"]:
                t = mct.Track(next(nid), o[0], o[1]); t.f = o[4].copy(); live.append(t); used[j] = t.id
        out.append({t.id: t.x[:2].copy() for t in live if t.miss <= g["coast"] and t.hits >= g["min_hits"] and mct.in_roi(t.x[:2])}); why.append(used)
    return out, why


def run(cams, frames, g, zone=None, full=False):
    obs = [merge(cams, D, g, zone) for D in frames]; hyp, used = track(obs, g)
    return (hyp, obs, used) if full else hyp


def hota(gt, hyp, zero=200.):
    """HOTA on floor distance: similarity falls from 1 at 0 m to 0 at 2 m."""
    A = np.arange(.05, .99, .05); gi = {k: i for i, k in enumerate(sorted({k for g in gt for k in g}))}; hi = {k: i for i, k in enumerate(sorted({k for h in hyp for k in h}))}
    pot = np.zeros((len(gi), len(hi))); ng = np.zeros(len(gi)); nh = np.zeros(len(hi)); fr = []
    for g, h in zip(gt, hyp):
        a = np.array([gi[k] for k in g], int); b = np.array([hi[k] for k in h], int); ng[a] += 1; nh[b] += 1
        S = np.clip(1 - np.linalg.norm(np.array(list(g.values())).reshape(-1, 1, 2) - np.array(list(h.values())).reshape(1, -1, 2), axis=2) / zero, 0, 1) if len(a) and len(b) else np.zeros((len(a), len(b)))
        den = S.sum(0, keepdims=True) + S.sum(1, keepdims=True) - S; pot[np.ix_(a, b)] += np.where(den > 1e-9, S / np.maximum(den, 1e-9), 0); fr.append((a, b, S))
    glob = pot / np.maximum(ng[:, None] + nh[None] - pot, 1e-9); H = []; De = []; As = []
    for al in A:
        M = np.zeros_like(pot); tp = 0
        for a, b, S in fr:
            if not S.size: continue
            r, c = linear_sum_assignment(-(glob[np.ix_(a, b)] * S + 0)); m = S[r, c] >= al - 1e-9; r, c = r[m], c[m]; tp += len(r); np.add.at(M, (a[r], b[c]), 1)
        d = tp / max(1, ng.sum() + nh.sum() - tp); q = (M * M / np.maximum(ng[:, None] + nh[None] - M, 1)).sum() / max(1, tp); H.append((d * q) ** .5); De.append(d); As.append(q)
    return dict(HOTA=100 * np.mean(H), DetA=100 * np.mean(De), AssA=100 * np.mean(As))
