"""组奖励可达的相图：把槽位从 8 改成 12（每类 4 个槽），让 0.90 的整套奖励能触发。

与 phase_obs 同一张网格、同一批种子、同样的三种观察口径（none/start/plan）；
再加一条"每步重观测"的保守贪心 greedy_safe 作参照。

用法：
    python phase_group.py            # 全网格，写 results/phase_group.csv
    python phase_group.py --quick    # 只跑两个参数切面
"""
import argparse
import csv
import os

import backend
import learn_energy as LE
import world
from phase_obs import episode, WV, UV, SEEDS

N_SLOT = 12


def one(p_stale, q_correct, h, name, sd, obs="none"):
    w = world.World(n_part=12, n_slot=N_SLOT, seed=sd, p_stale=p_stale, q_correct=q_correct)
    if name == "learned":
        b = LE.LearnedSeq(WV, UV)
    else:
        b = backend.make(name)
    return episode(w, b, h=h, budget_s=18.0, seed=500 + sd, obs=obs)


def run(quick=False):
    grid = [(p, q) for p in (0.2, 0.4, 0.55, 0.75) for q in (0.4, 0.55, 0.7, 0.85)]
    if quick:
        grid = [(p, 0.55) for p in (0.2, 0.55, 0.75)] + [(0.75, q) for q in (0.4, 0.7, 0.85)]
    def groups(r):
        return (r["score"] - 0.10 * r["placed"] + 0.60 * r["spoiled"]) / 0.90

    rows = []
    for p_stale, q_correct in grid:
        base = [one(p_stale, q_correct, 1, "greedy_safe", sd) for sd in SEEDS]
        rows.append(dict(p_stale=p_stale, q_correct=q_correct, h="-", obs="none",
                         backend="greedy_safe",
                         score=sum(r["score"] for r in base) / len(base),
                         spoiled=sum(r["spoiled"] for r in base) / len(base),
                         placed=sum(r["placed"] for r in base) / len(base),
                         groups=sum(groups(r) for r in base) / len(base)))
        for h in (1, 2, 3):
            for mode in ("none", "start", "plan"):
                res = [one(p_stale, q_correct, h, "learned", sd, obs=mode) for sd in SEEDS]
                rows.append(dict(p_stale=p_stale, q_correct=q_correct, h=h, obs=mode,
                                 backend="learned",
                                 score=sum(r["score"] for r in res) / len(res),
                                 spoiled=sum(r["spoiled"] for r in res) / len(res),
                                 placed=sum(r["placed"] for r in res) / len(res),
                                 groups=sum(groups(r) for r in res) / len(res)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    rows = run(args.quick)
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
    os.makedirs(out_dir, exist_ok=True)
    tag = "phase_group_quick" if args.quick else "phase_group"
    with open(os.path.join(out_dir, tag + ".csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("%-7s %-9s %-3s %-5s %-12s %8s %8s %8s %6s"
          % ("p_stale", "q_correct", "h", "obs", "backend", "score", "spoiled", "placed", "groups"))
    for r in rows:
        print("%-7.2f %-9.2f %-3s %-5s %-12s %8.2f %8.2f %8.2f %6.2f"
              % (r["p_stale"], r["q_correct"], r["h"], r["obs"], r["backend"],
                 r["score"], r["spoiled"], r["placed"], r["groups"]))


if __name__ == "__main__":
    main()
