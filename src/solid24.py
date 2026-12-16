"""24x24 结果坐实：全网格基线、精确 2 步对照、手调权重、reads 扫描。

用法：
    python solid24.py base      # 四个贪心基线，全网格 16 格 x 5 种子
    python solid24.py exact     # 精确 2 步前瞻（穷举学性能量） vs OrderPos(S=2)
    python solid24.py hand      # 手调权重 / 纯价值权重 + order（对照学习权重）
    python solid24.py reads     # reads 30 / 100 / 300，order S=2..5
    python solid24.py all       # 全跑
"""
import argparse
import csv
import os

import backend
import budget_alloc as BA
import learn_pos as LP
import world
from phase_obs import episode

P_GRID = BA.P_GRID
Q_GRID = BA.Q_GRID
SEEDS = BA.SEEDS
QUICK_CELLS = [(0.2, 0.4), (0.55, 0.55), (0.75, 0.4), (0.75, 0.55)]
QUICK_SEEDS = SEEDS[:3]
N_PART, N_SLOT = 24, 24
BUDGET, H = 22.0, 2
WV, UV = BA.WV, BA.UV
VALUE_W = [0.0, 1.0] + [0.0] * 9  # 纯价值权重：只取第 2 维 p.value


def _fold(rows, out):
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    print("wrote", out)


def _mean_score(cells, seeds, name, S=2, reads=30, sweeps=600, wv=None, uv=None, b=None):
    out = []
    for p, q in cells:
        for sd in seeds:
            w = world.World(n_part=N_PART, n_slot=N_SLOT, seed=sd, p_stale=p, q_correct=q)
            if b is None:
                if name == "order":
                    be = BA.OrderPos(wv or WV, uv or UV, S=S, reads=reads, sweeps=sweeps)
                else:
                    be = backend.make(name)
            else:
                be = b
            out.append(episode(w, be, h=H, budget_s=BUDGET, seed=500 + sd)["score"])
    return round(sum(out) / len(out), 4), len(out)


def base():
    rows = []
    for p in P_GRID:
        for q in Q_GRID:
            for name in ("greedy", "greedy_safe", "greedy_tool", "risk"):
                sc, n = _mean_score([(p, q)], SEEDS, name)
                rows.append(dict(p_stale=p, q_correct=q, name=name, score=sc, n=n))
                print("base %.2f %.2f %-11s score=%.4f" % (p, q, name, sc), flush=True)
    _fold(rows, "../results/baseline_24_full.csv")
    return rows


class Exact2(backend.Backend):
    """S=2 时穷举所有互斥的两步序列、用学性能量取最小（QUBO 可行最优）。"""
    name = "exact2"

    def __init__(self, wv=None, uv=None):
        self.wv, self.uv = wv or WV, uv or UV

    def plan(self, w, T=6, h=2):
        acts = LP.actions(w)
        if not acts:
            return []
        if min(2, T) == 1:
            F = [LP.feats(w, acts, a, 0, h) for a in range(len(acts))]
            a = max(range(len(acts)), key=lambda i: sum(x * y for x, y in zip(self.wv, F[i])))
            return [acts[a][:2]]
        A = len(acts)
        F0 = [LP.feats(w, acts, a, 0, h) for a in range(A)]
        F1 = [LP.feats(w, acts, a, 1, h) for a in range(A)]
        u0 = [sum(x * y for x, y in zip(self.wv, F0[a])) for a in range(A)]
        u1 = [sum(x * y for x, y in zip(self.wv, F1[b])) for b in range(A)]
        best, bv = None, 1e18
        for a in range(A):
            pi, si = acts[a][0], acts[a][1]
            ea = -u0[a]
            for b in range(A):
                if b == a:
                    continue
                if acts[b][0] == pi or acts[b][1] == si:
                    continue
                p = LP.psi(acts, a, b)
                e = ea - u1[b] + self.uv[0] * p[0] + self.uv[1] * p[1]
                if e < bv:
                    bv = e
                    best = (a, b)
        if best is None:
            return [acts[0][:2]]
        return [acts[best[0]][:2], acts[best[1]][:2]]


def exact():
    rows = []
    for S, name, kw in ((2, "order", dict(reads=30, sweeps=600)),
                        (2, "exact2", {})):
        if name == "exact2":
            be = Exact2()
            sc, n = _mean_score(QUICK_CELLS, QUICK_SEEDS, "exact2", b=be)
        else:
            sc, n = _mean_score(QUICK_CELLS, QUICK_SEEDS, "order", S=S, **kw)
        rows.append(dict(name=name, S=S, score=sc, n=n))
        print("exact %-7s S=%d score=%.4f n=%d" % (name, S, sc, n), flush=True)
    _fold(rows, "../results/exact24.csv")
    return rows


def hand():
    rows = []
    cfgs = (("learned", WV, UV, 2), ("hand", LP.INIT_W, LP.INIT_U, 2),
            ("value", VALUE_W, [0.0, 0.0], 2),
            ("learned", WV, UV, 3), ("hand", LP.INIT_W, LP.INIT_U, 3),
            ("value", VALUE_W, [0.0, 0.0], 3))
    for tag, wv, uv, S in cfgs:
        sc, n = _mean_score(QUICK_CELLS, QUICK_SEEDS, "order", S=S,
                            wv=wv, uv=uv)
        rows.append(dict(weights=tag, S=S, score=sc, n=n,
                         w=[round(x, 3) for x in wv], u=[round(x, 3) for x in uv]))
        print("hand %-8s S=%d score=%.4f" % (tag, S, sc), flush=True)
    _fold(rows, "../results/hand24.csv")
    return rows


def reads():
    rows = []
    for rd in (30, 100, 300):
        for S in (2, 3, 4, 5):
            sc, n = _mean_score(QUICK_CELLS, QUICK_SEEDS, "order", S=S,
                                reads=rd, sweeps=600)
            rows.append(dict(reads=rd, S=S, score=sc, n=n))
            print("reads %3d S=%d score=%.4f" % (rd, S, sc), flush=True)
    _fold(rows, "../results/reads24.csv")
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("base", "exact", "hand", "reads", "all"),
                    default="all", nargs="?")
    a = ap.parse_args()
    if a.mode in ("base", "all"):
        base()
    if a.mode in ("exact", "all"):
        exact()
    if a.mode in ("hand", "all"):
        hand()
    if a.mode in ("reads", "all"):
        reads()
