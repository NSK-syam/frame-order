"""Recover the original order of shuffled video frames.

1. Load every frame, shrink it, and measure how different each pair is.
2. Find the shortest path that visits every frame once (greedy edges + 2-opt / or-opt).
The direction of the path is not decided: no cue we tested was reliable (see NOTES.md).
"""
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

SIZE = 64   # long side of the thumbnail used for the all-pairs comparison
MID = 160   # long side of the sharper copy used to re-check likely neighbours
K = 10      # likely neighbours per frame


def shrink(im, side):
    w, h = im.size
    s = min(1.0, side / max(w, h))
    return np.asarray(im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BOX))


def load_one(path):
    with Image.open(path) as im:
        im = im.convert('RGB')
        return shrink(im, SIZE).astype(np.float32) / 255.0, shrink(im, MID)


def load(dirpath):
    names = sorted(f for f in os.listdir(dirpath) if f.lower().endswith('.png'))
    if not names:
        return names, None, None
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        loaded = list(pool.map(load_one, [os.path.join(dirpath, n) for n in names]))
    return names, np.stack([t for t, _ in loaded]), np.stack([m for _, m in loaded])


def distances(x):
    """Mean absolute pixel difference between every pair of frames."""
    n = len(x)
    f = x.reshape(n, -1)
    d = np.zeros((n, n), np.float32)

    def row(i):
        d[i, i + 1:] = np.abs(f[i + 1:] - f[i]).mean(1)

    with ThreadPoolExecutor(os.cpu_count()) as pool:
        list(pool.map(row, range(n)))
    return d + d.T


def refine(d, mids):
    """Let a frame also match a likely neighbour shifted by one pixel on a sharper copy, so slow
    pans and scrolls still look alike. A shifted match costs (1 + |dx| + |dy|) times its pixel
    difference, so it only wins when it is clearly better than the plain thumbnail distance."""
    n = len(d)
    k = min(K, n - 1)
    nb = np.argsort(d + np.diag(np.full(n, np.inf)), axis=1)[:, :k]
    m = mids.astype(np.float32) / 255.0
    h, w = m.shape[1:3]
    out = d.copy()
    if h < 3 or w < 3:
        return out
    core = m[:, 1:h - 1, 1:w - 1]
    shifts = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]

    def score(i):
        best = d[i, nb[i]].copy()
        for dy, dx in shifts:
            other = m[nb[i], 1 + dy:h - 1 + dy, 1 + dx:w - 1 + dx]
            diff = np.abs(other - core[i]).mean((1, 2, 3))
            best = np.minimum(best, (1 + abs(dx) + abs(dy)) * diff)
        return best

    with ThreadPoolExecutor(os.cpu_count()) as pool:
        bests = list(pool.map(score, range(n)))
    for i, best in enumerate(bests):
        out[i, nb[i]] = np.minimum(out[i, nb[i]], best)
        out[nb[i], i] = np.minimum(out[nb[i], i], best)
    return out


def greedy_path(d):
    """Join the cheapest edges first, never giving a frame more than two neighbours or closing a loop."""
    n = len(d)
    iu, ju = np.triu_indices(n, 1)
    order = np.argsort(d[iu, ju], kind='stable')
    deg = np.zeros(n, int)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    adj = [[] for _ in range(n)]
    added = 0
    for k in order:
        i, j = iu[k], ju[k]
        if deg[i] < 2 and deg[j] < 2:
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[ri] = rj
                deg[i] += 1
                deg[j] += 1
                adj[i].append(j)
                adj[j].append(i)
                added += 1
                if added == n - 1:
                    break
    start = next(i for i in range(n) if deg[i] < 2)
    path, prev, cur = [start], -1, start
    while len(path) < n:
        nxt = next(v for v in adj[cur] if v != prev)
        path.append(nxt)
        prev, cur = cur, nxt
    return path


def improve(d, path):
    """Local search on the open path: 2-opt (reverse a segment) and or-opt (move a segment of
    1-3 frames), trying only moves that join a frame to one of its K nearest neighbours."""
    n = len(path)
    if n < 4:
        return list(path)
    # A dummy node N, at distance 0 from everyone, turns the open path into a closed tour.
    N = n
    D = np.zeros((n + 1, n + 1), np.float64)
    D[:n, :n] = d
    nbrs = np.argsort(d + np.diag(np.full(n, np.inf)), axis=1)[:, :min(K, n - 1)].tolist()
    t = list(path) + [N]
    m = n + 1
    pos = [0] * m
    for i, v in enumerate(t):
        pos[v] = i

    def reverse(i, j):  # reverse t[i..j] (cyclic indices, i -> j going forward)
        L = (j - i) % m + 1
        for s in range(L // 2):
            a, b = (i + s) % m, (j - s) % m
            t[a], t[b] = t[b], t[a]
            pos[t[a]] = a
            pos[t[b]] = b

    improved = True
    while improved:
        improved = False
        for a in range(n):
            # 2-opt: edges (a, succ a) and (c, succ c) -> (a, c) and (succ a, succ c)
            for direction in (1, -1):
                i = pos[a]
                an = t[(i + direction) % m]
                dan = D[a, an]
                for c in nbrs[a]:
                    g = dan - D[a, c]
                    if g <= 1e-12:
                        break
                    j = pos[c]
                    cn = t[(j + direction) % m]
                    if cn == a or c == an:
                        continue
                    delta = D[a, c] + D[an, cn] - dan - D[c, cn]
                    if delta < -1e-12:
                        if direction == 1:
                            reverse((i + 1) % m, j)
                        else:
                            reverse(j, (i - 1) % m)
                        improved = True
                        break
            # or-opt: move segment starting at a (length L) between c and a neighbour of c
            for L in (1, 2, 3):
                i = pos[a]
                seg = [t[(i + s) % m] for s in range(L)]
                if N in seg:
                    continue
                p, q = t[(i - 1) % m], t[(i + L) % m]
                gain = D[p, seg[0]] + D[seg[-1], q] - D[p, q]
                if gain <= 1e-12:
                    continue
                best = None
                for end in (seg[0], seg[-1]):
                    for c in nbrs[end]:
                        if c in seg:
                            continue
                        jc = pos[c]
                        for cn in (t[(jc + 1) % m], t[(jc - 1) % m]):
                            if cn in seg:
                                continue
                            # insert seg between c and cn, with `end` next to c
                            other = seg[-1] if end == seg[0] else seg[0]
                            cost = D[c, end] + D[other, cn] - D[c, cn]
                            if gain - cost > 1e-12 and (best is None or gain - cost > best[0]):
                                best = (gain - cost, c, cn, end)
                if best:
                    _, c, cn, end = best
                    rest = [v for v in t if v not in seg]
                    jc = rest.index(c)
                    ins = seg if end == seg[0] else seg[::-1]
                    if rest[(jc + 1) % len(rest)] == cn:   # c then cn: put seg after c
                        rest[jc + 1:jc + 1] = ins
                    else:                                   # cn then c: put reversed seg before c
                        rest[jc:jc] = ins[::-1]
                    t[:] = rest
                    for idx, v in enumerate(t):
                        pos[v] = idx
                    improved = True
    i = pos[N]
    return t[i + 1:] + t[:i]


def main():
    dirpath = sys.argv[1] if len(sys.argv) > 1 else '/frames'
    names, x, mids = load(dirpath)
    n = len(names)
    if n <= 1:
        sys.stdout.write(''.join(name + '\n' for name in names))
        return
    d = refine(distances(x), mids)
    path = improve(d, greedy_path(d))
    sys.stdout.write(''.join(names[i] + '\n' for i in path))


if __name__ == '__main__':
    main()
