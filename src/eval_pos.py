"""在 16 格网格上评估 LearnedPos（以及基线对照）。"""
import argparse
import statistics as st

import backend
import learn_pos as LP
import phase_obs as PO
import world

P_GRID = (0.2, 0.4, 0.55, 0.75)
Q_GRID = (0.4, 0.55, 0.7, 0.85)
SEEDS = list(PO.SEEDS)


def run(weights, uv, h=2, name="learned_pos", seeds=None):
    seeds = list(SEEDS if seeds is None else seeds)
    scores = []
    rows = []
    for p in P_GRID:
        cells = []
        for q in Q_GRID:
            vals = []
            for sd in seeds:
                b = LP.LearnedPos(weights, uv)
                w = world.World(n_part=12, n_slot=12, seed=sd,
                                p_stale=p, q_correct=q)
                r = PO.episode(w, b, h=h, budget_s=18.0, seed=500 + sd)
                vals.append(r["score"])
            cells.append(round(st.mean(vals), 3))
            scores += vals
            rows.append((p, q, round(st.mean(vals), 3)))
        print("p=%.2f %s" % (p, cells))
    print("%s h=%d grid mean %.3f" % (name, h, st.mean(scores)))
    return st.mean(scores), rows


def run_baseline(name, h=2, seeds=None):
    seeds = list(SEEDS if seeds is None else seeds)
    b = backend.make(name)
    scores = []
    for p in P_GRID:
        cells = []
        for q in Q_GRID:
            vals = []
            for sd in seeds:
                w = world.World(n_part=12, n_slot=12, seed=sd,
                                p_stale=p, q_correct=q)
                r = PO.episode(w, b, h=h, budget_s=18.0, seed=500 + sd)
                vals.append(r["score"])
            cells.append(round(st.mean(vals), 3))
            scores += vals
        print("%s p=%.2f %s" % (name, p, cells))
    print("%s h=%d grid mean %.3f" % (name, h, st.mean(scores)))
    return st.mean(scores)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h", type=int, default=2)
    ap.add_argument("--which", default="trained")
    ap.add_argument("--seeds", default="")
    args = ap.parse_args()
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()] or None
    if args.which == "trained":
        wv = [0.15, 0.261, -0.654, 0.15, -0.379, -0.636, 0.207, -0.538, 0.371, 0.374, 0.267]
        uv = [0.193, -0.126]
        run(wv, uv, args.h, seeds=seeds)
    elif args.which == "hand":
        wv = [0.0, 1.0, 0.0, 0.0, 0.0, -0.3, 0.0, -0.2, 0.0, 0.0, -2.0]
        uv = [0.2, 0.0]
        run(wv, uv, args.h, "hand", seeds=seeds)
    elif args.which == "baseline":
        for name in ("greedy_tool", "risk"):
            run_baseline(name, args.h, seeds=seeds)


if __name__ == "__main__":
    main()
