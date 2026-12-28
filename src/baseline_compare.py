"""boltz-plan-v2 基线对比：Ours(dense QUBO) vs Greedy / 风险贪心 / SA / 禁忌搜索.

评估口径与 dense_ablation.py 相同（12x12：16 格 x 5 种子，h=2，预算 18s；
24x24：4 格 x 5 种子，h=2，S=2）。修正了一个评估细节：当计划长度小于 h 时，
执行完计划应立刻触发观察，而不是丢掉这次观察机会。
"""
import argparse
import copy
import csv
import json
import os
import random
import statistics as st
import time

import backend
import learn_dense as LD
import learn_pos as LP
import phase_obs as PO
import world
from tabu_search import TabuSearch, RISK_WV, RISK_UV

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
CELLS12 = [(p, q) for p in (0.2, 0.4, 0.55, 0.75)
           for q in (0.4, 0.55, 0.7, 0.85)]
SEEDS12 = [100, 101, 102, 103, 104]
CELLS24 = CELLS12
SEEDS24 = SEEDS12


def episode_fixed(world, backend, h=2, budget_s=18.0, steps=40, seed=0, p_fix=0.55):
    """与 phase_obs.episode 相同，但 short plan 执行完即触发观察。"""
    rng = random.Random(seed)
    w = copy.deepcopy(world)
    plan, left, replans, obs_n = [], 0, 0, 0
    while w.clock < budget_s and w.actions < steps:
        if left <= 0 or not plan:
            plan = backend.plan(w, T=6, h=h)
            left = min(h, len(plan)) if plan else 0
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


def load_dense(name="learn_dense.json"):
    with open(os.path.join(RES, name), encoding="utf-8") as fh:
        d = json.load(fh)
    return d["wv"], d["uv"]


def makers(S, dense20, dense60):
    return {
        "Ours-dense20": lambda: LD.LearnedDense(dense20[0], dense20[1], S=S),
        "Ours-dense60": lambda: LD.LearnedDense(dense60[0], dense60[1], S=S),
        "Greedy-tool": lambda: backend.GreedyTool(),
        "Risk-greedy": lambda: backend.RiskAware(),
        "SA-hand": lambda: LP.LearnedPos(RISK_WV, RISK_UV, S=S, reads=80, sweeps=900),
        "Tabu": lambda: TabuSearch(S=S),
    }


def evaluate(cells, seeds, n_part, S, out_csv, out_summary, quick=False,
             budget_s=18.0, only=None):
    if quick:
        cells = cells[:2]
        seeds = seeds[:2]
    d20 = load_dense("learn_dense.json")
    d60 = load_dense("learn_dense60.json")
    mks = makers(S, d20, d60)
    allrows = []
    summary = {}
    for name, mk in mks.items():
        if only and name not in only:
            continue
        t0 = time.time()
        rows = []
        for p, q in cells:
            for sd in seeds:
                w = world.World(n_part=n_part, n_slot=n_part, seed=sd,
                                p_stale=p, q_correct=q)
                r = episode_fixed(w, mk(), h=2, budget_s=budget_s, seed=500 + sd)
                row = dict(method=name, p_stale=p, q_correct=q, seed=sd,
                           score=r["score"], spoiled=r["spoiled"],
                           placed=r["placed"], replans=r["replans"])
                rows.append(row)
        allrows.extend(rows)
        vals = [r["score"] for r in rows]
        summary[name] = dict(mean=st.mean(vals),
                             min=min(vals), max=max(vals),
                             spoiled=st.mean(r["spoiled"] for r in rows),
                             placed=st.mean(r["placed"] for r in rows),
                             replans=st.mean(r["replans"] for r in rows),
                             seconds=round(time.time() - t0, 2))
        print("%-14s mean=%.4f min=%.2f max=%.2f spoiled=%.2f time=%.1fs"
              % (name, summary[name]["mean"], summary[name]["min"],
                 summary[name]["max"], summary[name]["spoiled"],
                 summary[name]["seconds"]))
    os.makedirs(RES, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(allrows[0].keys()))
        wr.writeheader()
        wr.writerows(allrows)
    with open(out_summary, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["12", "24"], default="12")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--S", type=int, default=0)
    ap.add_argument("--budget", type=float, default=0.0)
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()
    if args.suite == "12":
        S = args.S or 4
        budget = args.budget or 18.0
        cells, seeds, n = CELLS12, SEEDS12, 12
        out_csv = os.path.join(RES, "baseline_compare_12x12.csv")
        out_sum = os.path.join(RES, "baseline_compare_12x12_summary.json")
    else:
        S = args.S or 2
        budget = args.budget or 22.0
        cells, seeds, n = CELLS24, SEEDS24, 24
        out_csv = os.path.join(RES, "baseline_compare_24x24.csv")
        out_sum = os.path.join(RES, "baseline_compare_24x24_summary.json")
    print("suite", args.suite, "S", S, "budget", budget,
          "cells", len(cells), "seeds", len(seeds))
    if args.quick:
        out_csv = out_csv.replace(".csv", "_quick.csv")
        out_sum = out_sum.replace(".json", "_quick.json")
    evaluate(cells, seeds, n, S, out_csv, out_sum, quick=args.quick,
             budget_s=budget, only=args.only)
    print("saved", out_csv, out_sum)


if __name__ == "__main__":
    main()
