"""承诺长度相图 + 观察开关：给学到的能量加一个"观察 1 次"开关。

三种口径：
  none  —— phase_h 原样（窗口边界才观察，且要执行满 h 步才触发）
  start —— 开局先观察 1 次（花 0.25 s），之后照常
  plan  —— 每次规划前先观察 1 次（每轮花 0.25 s，等价于"每次承诺前先看一眼"）

用法：
    python phase_obs.py --quick   # 只跑高剂量角落
    python phase_obs.py           # 全网格，写 results/phase_obs.csv
"""
import argparse
import copy
import csv
import os
import random

import learn_energy as LE
import world

WV = [0.202, 0.459, -0.519, 0.202, -0.967]
UV = [-0.041, -0.178]
SEEDS = list(range(100, 105))


def episode(world, backend, h=2, budget_s=18.0, steps=40, seed=0, p_fix=0.55, obs="none"):
    rng = random.Random(seed)
    w = copy.deepcopy(world)
    plan, left, replans, obs_n = [], 0, 0, 0
    if obs == "start":
        w.observe(rng, p_fix)
        obs_n += 1
    while w.clock < budget_s and w.actions < steps:
        if left <= 0 or not plan:
            if obs == "plan":
                w.observe(rng, p_fix)
                obs_n += 1
            plan = backend.plan(w, T=6, h=h)
            left = h
            replans += 1
            if not plan:
                w.observe(rng, p_fix)
                obs_n += 1
                left = 0
                continue
        pi, si = plan.pop(0)
        left -= 1
        w.apply(pi, si)
        if left <= 0:
            w.observe(rng, p_fix)
            obs_n += 1
    s = w.summary()
    s["replans"] = replans
    s["h"] = h
    s["obs_n"] = obs_n
    return s


def one(p_stale, q_correct, h, sd, mode):
    w = world.World(n_part=12, n_slot=8, seed=sd, p_stale=p_stale, q_correct=q_correct)
    b = LE.LearnedSeq(WV, UV)
    return episode(w, b, h=h, budget_s=18.0, seed=500 + sd, obs=mode)


def run(quick=False):
    if quick:
        grid = [(0.75, 0.55), (0.75, 0.4), (0.55, 0.4), (0.55, 0.55), (0.35, 0.55), (0.2, 0.55)]
    else:
        grid = [(p, q) for p in (0.2, 0.4, 0.55, 0.75) for q in (0.4, 0.55, 0.7, 0.85)]
    rows = []
    for p_stale, q_correct in grid:
        for h in (1, 2, 3):
            for mode in ("none", "start", "plan"):
                res = [one(p_stale, q_correct, h, sd, mode) for sd in SEEDS]
                rows.append(dict(p_stale=p_stale, q_correct=q_correct, h=h, obs=mode,
                                 score=sum(r["score"] for r in res) / len(res),
                                 spoiled=sum(r["spoiled"] for r in res) / len(res),
                                 placed=sum(r["placed"] for r in res) / len(res),
                                 obs_n=sum(r["obs_n"] for r in res) / len(res)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    rows = run(args.quick)
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
    os.makedirs(out_dir, exist_ok=True)
    tag = "phase_obs_quick" if args.quick else "phase_obs"
    path = os.path.join(out_dir, tag + ".csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    print("saved", os.path.normpath(path))
    print("%-7s %-9s %-2s %-6s %7s %8s %8s %6s"
          % ("p_stale", "q_correct", "h", "obs", "score", "spoiled", "placed", "obs_n"))
    for r in rows:
        print("%-7.2f %-9.2f %-2d %-6s %7.2f %8.2f %8.2f %6.2f"
              % (r["p_stale"], r["q_correct"], r["h"], r["obs"], r["score"],
                 r["spoiled"], r["placed"], r["obs_n"]))


if __name__ == "__main__":
    main()
