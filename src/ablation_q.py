"""二阶项消融初查：learned_pos 的 QUBO 中，可学习的二阶目标项（相邻步工具切换 uv）到底有没有用。

对照：
  full  : uv = 训练值 [0.193, -0.126]
  no_uv : uv = [0, 0]（只保留线性打分 + 约束罚项）

同时打印 24x24 世界不同规划步数 S 下 QUBO 稀疏度统计。
"""
import csv
import json
import os
import statistics as st

import eval_pos as EP
import learn_pos as LP
import world

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results", "ablation_q.csv")
SEEDS = [100, 101, 102, 103, 104]


def eval_cfg(wv, uv, cells, seeds, h=2):
    rows = []
    for p, q in cells:
        for sd in seeds:
            b = LP.LearnedPos(wv, uv)
            w = world.World(n_part=12, n_slot=12, seed=sd, p_stale=p, q_correct=q)
            r = EP.PO.episode(w, b, h=h, budget_s=18.0, seed=500 + sd)
            rows.append(dict(p_stale=p, q_correct=q, seed=sd, score=r["score"]))
    return rows


def main():
    wv = [0.15, 0.261, -0.654, 0.15, -0.379, -0.636, 0.207, -0.538, 0.371, 0.374, 0.267]
    uv = [0.193, -0.126]
    cells = [(p, q) for p in (0.2, 0.4, 0.55, 0.75) for q in (0.4, 0.55, 0.7, 0.85)]
    allrows = []
    for name, u in (("full", uv), ("no_uv", [0.0, 0.0])):
        rows = eval_cfg(wv, u, cells, SEEDS)
        for r in rows:
            allrows.append(dict(config=name, **r))
        byp = {}
        for r in rows:
            byp.setdefault(r["p_stale"], []).append(r["score"])
        print(name, "h=2 mean=%.4f" % st.mean(r["score"] for r in rows),
              {p: round(st.mean(v), 3) for p, v in byp.items()})

    with open(OUT, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["config", "p_stale", "q_correct", "seed", "score"])
        w.writeheader()
        w.writerows(allrows)

    # 24x24 世界的 QUBO 结构统计
    w24 = world.World(n_part=24, n_slot=24, seed=0, p_stale=0.55, q_correct=0.55)
    acts = LP.actions(w24)
    print("\n24x24 world: A=%d" % len(acts))
    for S in (1, 2, 3, 4, 5):
        q, _ = LP.qdict(w24, acts, S, wv, uv, h=2)
        N = len(acts) * S
        off = sum(1 for (i, j), v in q.items() if i != j and abs(v) > 1e-12)
        # 相邻步之间的项（psi）
        adj = sum(1 for (i, j), v in q.items()
                  if i != j and abs(v) > 1e-12 and abs(i % S - j % S) == 1)
        print("S=%d N=%d offdiag=%d density=%.3f adjacent_step=%d"
              % (S, N, off, off / (N * (N - 1) / 2), adj))


if __name__ == "__main__":
    main()
