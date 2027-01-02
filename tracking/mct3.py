"""Step 3: short clean tracks first, then join the ones that show the same person.
Joining looks at the whole clip, so these are final IDs for a recorded clip, not live ones."""
import itertools
import numpy as np
from scipy.optimize import linear_sum_assignment
import mct


def clipped(b, m=8):
    return b[0] <= m or b[1] <= m or b[2] >= mct.W - m or b[3] >= mct.H - m


def tracklets(obs, D, boxes, g, dt):
    """Same tracker as before, but a track may never jump to someone who looks different, and it ends after a short gap."""
    live, done, nid = [], {}, itertools.count(1)
    for k, O in enumerate(obs):
        for t in live: t.predict(dt, g["acc"])
        C = np.full((len(live), len(O)), 1e6)
        for i, t in enumerate(live):
            for j, o in enumerate(O):
                d = o[0] - t.x[:2]; s = float(t.f @ o[4])
                if np.hypot(*d) < g["gate_cm"] and s > g["keep_sim"]:
                    V = t.P[:2, :2] + o[1]; C[i, j] = d @ np.linalg.solve(V, d) + g["wt"] * (1 - s)
        used, hit = {}, set()
        for i, j in zip(*linear_sum_assignment(C)) if C.size else []:
            if C[i, j] < 1e6:
                t = live[i]; t.update(O[j][0], O[j][1]); t.f = g["ema"] * t.f + (1 - g["ema"]) * O[j][4]; t.f /= np.linalg.norm(t.f); used[j] = t.id; hit.add(i)
        for i, t in enumerate(live): t.miss += i not in hit
        live = [t for t in live if t.miss <= g["max_miss"]]
        for j, o in enumerate(O):
            if j not in used: t = mct.Track(next(nid), o[0], o[1]); t.f = o[4].copy(); live.append(t); used[j] = t.id
        for j, t in used.items():
            T = done.setdefault(t, dict(at={}, f=0., w=0.)); o = O[j]; T["at"][k] = (o[0], [(int(D[k]["cam"][m]), int(D[k]["i"][m])) for m in o[3]])
            for m in o[3]:
                b = boxes[k][D[k]["i"][m]]; h = b[3] - b[1]
                if not clipped(b) and h > 90 and h > 1.5 * (b[2] - b[0]): T["f"] = T["f"] + D[k]["f"][m] * min(h, 400) / 400; T["w"] += 1
    return done


def join(T, g, dt):
    """Agglomerative joining on appearance. Two tracks can't be one person if one camera sees both at once, or if they are too far apart in too little time."""
    good = [t for t, v in T.items() if v["w"] >= g["min_views"]]; n = len(good); F = np.array([T[t]["f"] / np.linalg.norm(T[t]["f"]) for t in good]); W = np.array([T[t]["w"] for t in good])
    if not n: return {}
    no = np.zeros((n, n), bool); near = no.copy(); info = []
    for a, b in itertools.combinations(range(n), 2):
        A, B = T[good[a]]["at"], T[good[b]]["at"]; both = A.keys() & B.keys(); clash = sum(bool({c for c, _ in A[k][1]} & {c for c, _ in B[k][1]}) for k in both); far = sum(np.hypot(*(A[k][0] - B[k][0])) > g["apart_cm"] for k in both)
        if both:
            dist = np.median([np.hypot(*(A[k][0] - B[k][0])) for k in both]); no[a, b] = clash > max(2, g["clash"] * min(len(A), len(B))) or far > .5 * len(both)
            if clash <= 1 and len(both) >= 10 and dist < g["near_cm"]: near[a, b] = near[b, a] = True      # two cameras, same spot, same moment
            if F[a] @ F[b] > .6 and min(len(A), len(B)) >= 20: info.append((good[a], good[b], round(float(F[a] @ F[b]), 2), len(both), clash, round(float(dist)), bool(no[a, b])))
        else:
            (e, s) = (A, B) if max(A) < min(B) else (B, A)
            if max(e) < min(s): no[a, b] = np.hypot(*(s[min(s)][0] - e[max(e)][0])) > 300 + g["speed"] * dt * (min(s) - max(e))
        no[b, a] = no[a, b]
    g["info"] = info; G = F * W[:, None]; S = F @ F.T; alive = np.ones(n, bool); mem = [[i] for i in range(n)]
    while True:
        Q = np.where(no | ~alive[:, None] | ~alive[None], -1, S + g["near_bonus"] * near); np.fill_diagonal(Q, -1); a, b = divmod(int(Q.argmax()), n)
        if Q[a, b] < g["join_sim"]: break
        G[a] += G[b]; F[a] = G[a] / np.linalg.norm(G[a]); mem[a] += mem[b]; alive[b] = False; no[a] |= no[b]; no[:, a] |= no[:, b]; near[a] |= near[b]; near[:, a] |= near[:, b]; S[a] = F @ F[a]; S[:, a] = S[a]
    out = {}
    for a in np.where(alive)[0]:
        if len(set().union(*[T[good[i]]["at"].keys() for i in mem[a]])) >= g["min_steps"]:
            for i in mem[a]: out[good[i]] = int(a)
    return out


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0]); h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0: return 0.
    return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h)


def chains(rec, boxes, same_id, gap=2, least=.45):
    """Boxes of one camera that follow each other from step to step: the same body in the same place. Returns lists of positions in rec."""
    out = []
    for c in sorted({r[1] for r in rec}):
        at = {}
        for q, r in enumerate(rec):
            if r[1] == c: at.setdefault(r[0], []).append(q)
        live = []
        for k in sorted(at):
            live = [L for L in live if k - rec[L[-1]][0] <= gap]; opt = []
            for a, L in enumerate(live):
                for q in at[k]:
                    if same_id and rec[q][3] != rec[L[-1]][3]: continue
                    v = iou(boxes[rec[L[-1]][0]][rec[L[-1]][2]], boxes[k][rec[q][2]])
                    if v >= least: opt.append((v, a, q))
            ua, uq = set(), set()
            for v, a, q in sorted(opt, reverse=True):
                if a in ua or q in uq: continue
                live[a].append(q); ua.add(a); uq.add(q)
            for q in at[k]:
                if q not in uq: L = [q]; live.append(L); out.append(L)
    return out


def recheck(rec, D, boxes, margin=.05, low=.45, half=3):
    """Second look at every box. rec: [step, camera, box, person] with 0 = not identified.
    A box that looks more like someone else, over about half a second, goes to that person if they are free in that camera and close by; otherwise it turns grey."""
    row = [{int(i): a for a, i in enumerate(d["i"])} for d in D]; feat = lambda r: D[r[0]]["f"][row[r[0]][r[2]]]; xy = lambda r: D[r[0]]["xy"][row[r[0]][r[2]]]
    def fine(r): b = boxes[r[0]][r[2]]; h = b[3] - b[1]; return not clipped(b) and h > 70 and h > 1.5 * (b[2] - b[0])
    ok = [fine(r) for r in rec]; rec = [list(r) for r in rec]; log = []
    for _ in range(2):
        ids = sorted({r[3] for r in rec} - {0}); P = {n: 0. for n in ids}; where = {}
        for r, g in zip(rec, ok):
            if r[3] and g: b = boxes[r[0]][r[2]]; P[r[3]] = P[r[3]] + feat(r) * min(b[3] - b[1], 400) / 400
            if r[3]: where.setdefault((r[3], r[0]), []).append(xy(r))
        ids = [n for n in ids if np.ndim(P[n])]; M = np.array([P[n] / np.linalg.norm(P[n]) for n in ids]); taken = {(r[0], r[1], r[3]) for r in rec if r[3]}; change = []
        def close(n, k, p):
            A = [q for e in range(-10, 11) for q in where.get((n, k + e), [])]; return bool(A) and min(np.hypot(*(a - p)) for a in A) < 600
        for L in chains(rec, boxes, False):
            for a, q in enumerate(L):
                r = rec[q]
                if r[3] not in ids: continue
                W = [v for v in L[max(0, a - half):a + half + 1] if ok[v]]
                if not W: continue
                f = np.mean([feat(rec[v]) for v in W], 0); f = f / np.linalg.norm(f); s = M @ f; own = s[ids.index(r[3])]; b = int(s.argmax())
                if ids[b] != r[3] and s[b] - own > margin: change.append((q, ids[b] if s[b] > .55 and s[b] - own > 2 * margin and close(ids[b], r[0], xy(r)) else 0, own, s[b]))
                elif own < low: change.append((q, 0, own, s[b]))
        for q, n, own, oth in change:
            r = rec[q]; n = 0      # never guess a new number here; settle() may fill it in from the same body before and after
            log.append((r[0], r[1] + 1, r[3], n, round(float(own), 2), round(float(oth), 2))); taken.discard((r[0], r[1], r[3])); r[3] = n
            if n: taken.add((r[0], r[1], n))
        if not change: break
    return settle(rec, D, boxes, ok, feat, log), log


def settle(rec, D, boxes, ok, feat, log, longest=25):
    """A body followed from step to step is one person. Short stretches with another number, or none, between two stretches of the same number get that number.
    Very short stretches that stand alone turn grey, and so do short ones that look almost as much like someone else."""
    for _ in range(2):
        taken = {(r[0], r[1], r[3]) for r in rec if r[3]}
        for L in chains(rec, boxes, False, gap=4, least=.35):
            seg = []
            for q in L:
                if seg and rec[seg[-1][-1]][3] == rec[q][3]: seg[-1].append(q)
                else: seg.append([q])
            big = [(a, rec[S[0]][3]) for a, S in enumerate(seg) if rec[S[0]][3] and len(S) >= 3]
            for (a, m), (b, n) in zip(big, big[1:]):
                mid = [q for S in seg[a + 1:b] for q in S]
                if m != n or not mid or rec[seg[b][0]][0] - rec[seg[a][-1]][0] > longest: continue
                for q in mid:
                    r = rec[q]; old = r[3]; new = m if (r[0], r[1], m) not in taken else 0
                    if old == new: continue
                    taken.discard((r[0], r[1], old)); r[3] = new; log.append((r[0], r[1] + 1, old, new, -1, -1))
                    if new: taken.add((r[0], r[1], new))
    P = {}
    for r, g in zip(rec, ok):
        if r[3] and g: P[r[3]] = P.get(r[3], 0.) + feat(r)
    ids = sorted(P); M = np.array([P[n] / np.linalg.norm(P[n]) for n in ids])
    for L in chains(rec, boxes, True, gap=4, least=.35):
        n = rec[L[0]][3]
        if not n or len(L) > 12: continue
        W = [q for q in L if ok[q]] or L; f = np.mean([feat(rec[q]) for q in W], 0); s = M @ (f / np.linalg.norm(f)); own = s[ids.index(n)] if n in ids else -1; oth = max([v for v, i in zip(s, ids) if i != n], default=-1)
        if len(L) <= 2 or own - oth < .08:
            for q in L: log.append((rec[q][0], rec[q][1] + 1, n, 0, -2, -2)); rec[q][3] = 0
    return rec
