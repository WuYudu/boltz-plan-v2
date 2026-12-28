"""稠密二阶项消融评估：在 12x12 台面世界、16 格 × 5 种子、h=2 下比较。

配置：
  old_full       : 旧 learn_pos（11 线性 + 2 维相邻步 uv）
  old_no_uv      : 旧 learn_pos 去掉 uv（纯一阶+约束）
  dense          : LearnedDense（11 线性 + 13 维全步对二阶）
  dense_no_pair  : 学到的 dense wv，但 uv=0
  dense_rand     : dense 学到的 wv，随机同尺度 uv（只增加耦合，信息是随机的）
  linear_greedy  : dense 学到的 wv，纯一阶贪心打分 + 外部约束解码
"""
import argparse
import csv
import json
import os
import random
import statistics as st

import eval_pos as EP
import learn_dense as LD
import learn_pos as LP
import phase_obs as PO
import world

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
CELLS = [(p, q) for p in (0.2, 0.4, 0.55, 0.75)
         for q in (0.4, 0.55, 0.7, 0.85)]
SEEDS = [100, 101, 102, 103, 104]


def load_dense():
    with open(os.path.join(RES, "learn_dense.json"), encoding="utf-8") as fh:
        d = json.load(fh)
    return d["wv"], d["uv"]


def eval_config(name, make_backend, cells=CELLS, seeds=SEEDS, h=2, quick=False):
    if quick:
        cells = cells[:2]
        seeds = seeds[:2]
    rows = []
    for p, q in cells:
        for sd in seeds:
            w = world.World(n_part=12, n_slot=12, seed=sd, p_stale=p, q_correct=q)
            b = make_backend()
            r = PO.episode(w, b, h=h, budget_s=18.0, seed=500 + sd)
            rows.append(dict(config=name, p_stale=p, q_correct=q, seed=sd,
                             score=r["score"], spoiled=r["spoiled"],
                             placed=r["placed"], replans=r["replans"]))
    mean = st.mean(r["score"] for r in rows)
    byp = {}
    for r in rows:
        byp.setdefault(r["p_stale"], []).append(r["score"])
    print("%-14s h=%d mean=%.4f  by_p=%s"
          % (name, h, mean, {p: round(st.mean(v), 3) for p, v in byp.items()}))
    return rows, mean


def old_baseline(name):
    path = os.path.join(RES, "ablation_q.csv")
    if not os.path.exists(path):
        return None
    # ablation_q.py 里旧配置名是 full / no_uv
    src = {"old_full": "full", "old_no_uv": "no_uv"}.get(name, name)
    rows = []
    with open(path, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["config"] == src:
                rows.append(dict(config=name, p_stale=float(r["p_stale"]),
                                 q_correct=float(r["q_correct"]),
                                 seed=int(r["seed"]), score=float(r["score"])))
    return st.mean(r["score"] for r in rows) if rows else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--configs", default="dense,dense_no_pair,dense_rand,linear_greedy")
    ap.add_argument("--out", default=os.path.join(RES, "dense_ablation.csv"))
    args = ap.parse_args()

    wv_d, uv_d = load_dense()
    rng = random.Random(7)
    var = sum(x * x for x in uv_d) / len(uv_d)
    scale = max(0.05, var ** 0.5)
    uv_rand = [rng.gauss(0.0, scale) for _ in uv_d]
    print("dense uv std=%.3f random uv[:4]=%s" % (scale, [round(x, 3) for x in uv_rand[:4]]))

    makers = {
        "dense": lambda: LD.LearnedDense(wv_d, uv_d),
        "dense_no_pair": lambda: LD.LearnedDense(wv_d, [0.0] * LD.D2),
        "dense_rand": lambda: LD.LearnedDense(wv_d, uv_rand),
        "linear_greedy": lambda: LD.LinearGreedy(wv_d),
        "old_full": lambda: LP.LearnedPos(LP.OLD_WV if hasattr(LP, "OLD_WV") else
                                          [0.15, 0.261, -0.654, 0.15, -0.379, -0.636,
                                           0.207, -0.538, 0.371, 0.374, 0.267],
                                          [0.193, -0.126]),
        "old_no_uv": lambda: LP.LearnedPos([0.15, 0.261, -0.654, 0.15, -0.379,
                                            -0.636, 0.207, -0.538, 0.371, 0.374, 0.267],
                                           [0.0, 0.0]),
    }
    wanted = [x.strip() for x in args.configs.split(",") if x.strip()]
    allrows = []
    means = {}
    # read old ablation results for old_full/old_no_uv
    for nm in ("old_full", "old_no_uv"):
        v = old_baseline(nm)
        if v is not None:
            print("%-14s h=2 mean=%.4f (from ablation_q.csv)" % (nm, v))
            means[nm] = v
    for nm in wanted:
        rows, mean = eval_config(nm, makers[nm], quick=args.quick)
        means[nm] = mean
        allrows.extend(rows)

    # write only newly-evaluated configs (old configs live in ablation_q.csv)
    field = ["config", "p_stale", "q_correct", "seed", "score", "spoiled", "placed", "replans"]
    os.makedirs(RES, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=field)
        wr.writeheader()
        wr.writerows(allrows)
    print("saved", os.path.normpath(args.out))
    print("SUMMARY", {k: round(v, 4) for k, v in means.items()})


if __name__ == "__main__":
    main()
