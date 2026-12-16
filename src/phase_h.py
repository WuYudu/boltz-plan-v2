"""承诺长度相图：p_stale x q_correct 网格上，每步重观测的保守贪心 vs 学到的能量。

用法：
    python phase_h.py            # 全网格，写 results/phase_h.csv
    python phase_h.py --quick    # 只跑两个参数切面
"""
import argparse
import csv
import os

import backend
import learn_energy as LE
import sim
import world

WV = [0.202, 0.459, -0.519, 0.202, -0.967]
UV = [-0.041, -0.178]
SEEDS = list(range(100, 105))


def one(p_stale, q_correct, h, name, sd):
    w = world.World(n_part=12, n_slot=8, seed=sd, p_stale=p_stale, q_correct=q_correct)
    if name == "learned":
        b = LE.LearnedSeq(WV, UV)
    else:
        b = backend.make(name)
    return sim.episode(w, b, h=h, budget_s=18.0, seed=500 + sd)


def run(quick=False):
    grid = [(p, q) for p in (0.2, 0.4, 0.55, 0.75) for q in (0.4, 0.55, 0.7, 0.85)]
    if quick:
        grid = [(p, 0.55) for p in (0.2, 0.4, 0.55, 0.75)] + [(0.55, q) for q in (0.4, 0.7, 0.85)]
    rows = []
    for p_stale, q_correct in grid:
        base = [one(p_stale, q_correct, 1, "greedy_safe", sd) for sd in SEEDS]
        rows.append(dict(p_stale=p_stale, q_correct=q_correct, h="-", backend="greedy_safe",
                         score=sum(r["score"] for r in base) / len(base),
                         spoiled=sum(r["spoiled"] for r in base) / len(base),
                         placed=sum(r["placed"] for r in base) / len(base)))
        for h in (1, 2, 3):
            res = [one(p_stale, q_correct, h, "learned", sd) for sd in SEEDS]
            rows.append(dict(p_stale=p_stale, q_correct=q_correct, h=h, backend="learned",
                             score=sum(r["score"] for r in res) / len(res),
                             spoiled=sum(r["spoiled"] for r in res) / len(res),
                             placed=sum(r["placed"] for r in res) / len(res)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    rows = run(args.quick)
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
    os.makedirs(out_dir, exist_ok=True)
    tag = "phase_h_quick" if args.quick else "phase_h"
    with open(os.path.join(out_dir, tag + ".csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("%-7s %-9s %-3s %-12s %8s %8s %8s" % ("p_stale", "q_correct", "h", "backend", "score", "spoiled", "placed"))
    for r in rows:
        print("%-7.2f %-9.2f %-3s %-12s %8.2f %8.2f %8.2f"
              % (r["p_stale"], r["q_correct"], r["h"], r["backend"], r["score"], r["spoiled"], r["placed"]))


if __name__ == "__main__":
    main()
