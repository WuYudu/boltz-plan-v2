"""自旋预算分配对照（CPU 代理）。

同一份自旋预算 B（= QUBO 变量数，合法动作数 A × 规划步数 S，A≈48）下，
三种用法：
  order  —— 只排序：A×S 的序列 QUBO，SA reads=80 取最优
  sample —— 只采样：同一份 QUBO，只采一个样本（SA reads=1）当计划
  two    —— 两层：先用 A 个变量采一个"起手"首动作，再用 A×(S−1) 排序余下

五档预算：S = 1..5（变量数 48/96/144/192/240）。

用法：
    python budget_alloc.py            # 全网格
    python budget_alloc.py --quick    # 4 格 × 3 种子
"""
import argparse
import csv
import os

import dimod
import dwave.samplers as ds

import backend
import learn_pos as LP
import world
from phase_obs import episode

WV = [0.15, 0.261, -0.654, 0.15, -0.379, -0.636, 0.207, -0.538, 0.371, 0.374, 0.267]
UV = [0.193, -0.126]

P_GRID = (0.2, 0.4, 0.55, 0.75)
Q_GRID = (0.4, 0.55, 0.7, 0.85)
SEEDS = list(range(100, 105))


def _bqm(w, acts, S, wv, uv, h):
    q, _ = LP.qdict(w, acts, S, wv, uv, h)
    return dimod.BinaryQuadraticModel.from_qubo(q)


class OrderPos(backend.Backend):
    name = "order"

    def __init__(self, wv, uv, S=4, reads=80, sweeps=900, seed=0):
        self.wv, self.uv, self.S = wv, uv, S
        self.reads, self.sweeps, self.seed = reads, sweeps, seed

    def plan(self, w, T=6, h=2):
        acts = LP.actions(w)
        if not acts:
            return []
        return LP.solve(w, acts, min(self.S, T), self.wv, self.uv,
                        self.reads, self.sweeps, self.seed, h)


class SamplePos(backend.Backend):
    name = "sample"

    def __init__(self, wv, uv, S=4, sweeps=900, seed=0):
        self.wv, self.uv, self.S = wv, uv, S
        self.sweeps, self.seed = sweeps, seed

    def plan(self, w, T=6, h=2):
        acts = LP.actions(w)
        if not acts:
            return []
        S = min(self.S, T)
        bqm = _bqm(w, acts, S, self.wv, self.uv, h)
        ss = ds.SimulatedAnnealingSampler().sample(
            bqm, num_reads=1, num_sweeps=self.sweeps, seed=self.seed)
        sample = ss.first.sample
        return LP.decode(sample, acts, S)[:S]


class TwoLayerPos(backend.Backend):
    name = "two"

    def __init__(self, wv, uv, S=4, reads=80, sweeps=900, seed=0):
        self.wv, self.uv, self.S = wv, uv, S
        self.reads, self.sweeps, self.seed = reads, sweeps, seed

    def plan(self, w, T=6, h=2):
        acts = LP.actions(w)
        if not acts:
            return []
        S = min(self.S, T)
        bqm = _bqm(w, acts, 1, self.wv, self.uv, h)
        ss = ds.SimulatedAnnealingSampler().sample(
            bqm, num_reads=1, num_sweeps=self.sweeps, seed=self.seed)
        seq = LP.decode(ss.first.sample, acts, 1)
        if not seq:
            return LP.solve(w, acts, S, self.wv, self.uv,
                            self.reads, self.sweeps, self.seed, h)
        first = seq[0]
        if S == 1:
            return [first]
        acts2 = [a for a in acts if not (a[0] == first[0] or a[1] == first[1])]
        rest = []
        if acts2:
            rest = LP.solve(w, acts2, S - 1, self.wv, self.uv,
                            self.reads, self.sweeps, self.seed, h)
        return [first] + rest


def make(name, S, reads=80, sweeps=900):
    if name == "order":
        return OrderPos(WV, UV, S=S, reads=reads, sweeps=sweeps)
    if name == "sample":
        return SamplePos(WV, UV, S=S, sweeps=sweeps)
    return TwoLayerPos(WV, UV, S=S, reads=reads, sweeps=sweeps)


def one(w, b, sd, S, budget_s=18.0):
    return episode(w, b, h=min(2, S), budget_s=budget_s, seed=500 + sd)


def run(quick=False, n_part=12, n_slot=12, budget_s=18.0, cells=None, seeds=None,
        reads=80, sweeps=900):
    if cells is None:
        cells = ([(0.2, 0.4), (0.55, 0.55), (0.75, 0.4), (0.75, 0.55)]
                 if quick else [(p, q) for p in P_GRID for q in Q_GRID])
    if seeds is None:
        seeds = SEEDS[:3] if quick else SEEDS
    rows = []
    for p_stale, q_correct in cells:
        for S in range(1, 6):
            for name in ("order", "sample", "two"):
                b = make(name, S, reads=reads, sweeps=sweeps)
                rs = [one(world.World(n_part=n_part, n_slot=n_slot, seed=sd,
                                      p_stale=p_stale, q_correct=q_correct), b, sd, S, budget_s)
                      for sd in seeds]
                row = dict(
                    p_stale=p_stale, q_correct=q_correct, S=S, name=name,
                    score=round(sum(x["score"] for x in rs) / len(rs), 4),
                    placed=round(sum(x["placed"] for x in rs) / len(rs), 3),
                    spoiled=round(sum(x["spoiled"] for x in rs) / len(rs), 3),
                )
                rows.append(row)
                print("{:.2f} {:.2f} S={} {:6s} score={:.3f} placed={:.2f} spoiled={:.2f}".format(
                    p_stale, q_correct, S, name, row["score"], row["placed"], row["spoiled"]),
                    flush=True)
    out = os.environ.get("BA_OUT", "../results/budget_alloc.csv")
    with open(out, "w", newline="", encoding="utf-8") as fh:
        wtr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wtr.writeheader()
        for r in rows:
            wtr.writerow(r)
    print("wrote", out)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--npart", type=int, default=12)
    ap.add_argument("--nslot", type=int, default=12)
    ap.add_argument("--budget", type=float, default=18.0)
    ap.add_argument("--reads", type=int, default=80)
    ap.add_argument("--sweeps", type=int, default=900)
    ap.add_argument("--out", default="../results/budget_alloc.csv")
    ap.add_argument("--cells", default="")
    ap.add_argument("--nseed", type=int, default=0)
    args = ap.parse_args()
    cells = None
    if args.cells:
        out_cells = []
        for part in args.cells.split(","):
            p, q = part.split(":")
            out_cells.append((float(p), float(q)))
        cells = out_cells
    seeds = None
    if args.nseed:
        seeds = SEEDS[:args.nseed]
    os.environ["BA_OUT"] = args.out
    run(quick=args.quick, n_part=args.npart, n_slot=args.nslot,
        budget_s=args.budget, cells=cells, seeds=seeds,
        reads=args.reads, sweeps=args.sweeps)


if __name__ == "__main__":
    main()
