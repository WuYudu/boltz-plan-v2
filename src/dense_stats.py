"""稠密二阶 QUBO 的矩阵统计：24x24 世界，S=1..5，比较 old vs dense。"""
import json
import os
import statistics as st

import learn_dense as LD
import learn_pos as LP
import world

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")


def pair_terms(w, acts, meta, S, uv, model):
    """返回 (learned_edge_count, coefs list) for the model's pair terms only."""
    A = len(acts)
    edges = 0
    vals = []
    if model == "old":
        for s in range(S - 1):
            for a in range(A):
                for b in range(A):
                    f = LP.psi(acts, a, b)
                    v = sum(x * y for x, y in zip(uv, f))
                    if abs(v) > 1e-12:
                        edges += 1
                        vals.append(v)
    else:
        for s in range(S):
            for t in range(s + 1, S):
                gap = t - s
                for a in range(A):
                    for b in range(A):
                        f = LD.pair_feats(acts, meta, a, b, gap)
                        v = sum(x * y for x, y in zip(uv, f))
                        if abs(v) > 1e-12:
                            edges += 1
                            vals.append(v)
    return edges, vals


def q_stats(q, N):
    off = 0
    for (i, j), v in q.items():
        if i != j and abs(v) > 1e-12:
            off += 1
    maxp = N * (N - 1) / 2
    diag = sum(1 for (i, j), v in q.items() if i == j and abs(v) > 1e-12)
    return off, off / maxp, diag


def main():
    with open(os.path.join(RES, "learn_dense.json"), encoding="utf-8") as fh:
        d = json.load(fh)
    wvd, uvd = d["wv"], d["uv"]
    wvo = [0.15, 0.261, -0.654, 0.15, -0.379, -0.636, 0.207, -0.538, 0.371, 0.374, 0.267]
    uvo = [0.193, -0.126]

    w = world.World(n_part=24, n_slot=24, seed=0, p_stale=0.55, q_correct=0.55)
    acts = LP.actions(w)
    meta = LD.action_meta(w, acts)
    A = len(acts)
    print("24x24 world: A=%d" % A)
    out = {"A": A, "S": {}}
    for S in (1, 2, 3, 4, 5):
        N = A * S
        row = {}
        for model, wv, uv in (("old", wvo, uvo), ("dense", wvd, uvd)):
            if model == "old":
                q, _ = LP.qdict(w, acts, S, wv, uv, h=2)
            else:
                q, _ = LD.qdict(w, acts, meta, S, wv, uv, h=2)
            off, dens, diag = q_stats(q, N)
            ledges, vals = pair_terms(w, acts, meta, S, uv, model)
            row[model] = dict(N=N, edges=off, density=round(dens, 4), diagonal=diag,
                              learned_edges=ledges,
                              learnable_frac=round(ledges / max(1, off), 4),
                              coef_min=round(min(vals), 4) if vals else 0.0,
                              coef_max=round(max(vals), 4) if vals else 0.0,
                              coef_mean_abs=round(st.mean(abs(v) for v in vals), 4) if vals else 0.0)
        out["S"][str(S)] = row
        for model in ("old", "dense"):
            r = row[model]
            print("S=%d %-5s N=%d edges=%d density=%.3f learned_edges=%d frac=%.3f coef=[%.3f,%.3f]"
                  % (S, model, r["N"], r["edges"], r["density"], r["learned_edges"],
                     r["learnable_frac"], r["coef_min"], r["coef_max"]))
    with open(os.path.join(RES, "dense_stats.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
    print("saved", os.path.normpath(os.path.join(RES, "dense_stats.json")))

    # quick invariant check on a random feasible greedy plan: q energy == energy(z)
    w2 = world.World(n_part=12, n_slot=12, seed=0, p_stale=0.4, q_correct=0.55)
    acts2 = LD.actions(w2)
    meta2 = LD.action_meta(w2, acts2)
    plan = LD.backend.GreedyTool().plan(w2, T=4)
    z = LD.zvec(plan, acts2, 4)
    q, F = LD.qdict(w2, acts2, meta2, 4, wvd, uvd, h=2)
    qe = sum(v for (i, j), v in q.items() if i in [a * 4 + s for (a, s) in z] and j in [a * 4 + s for (a, s) in z])
    en = LD.energy(z, wvd, uvd, F, acts2, meta2, 4)
    print("invariant check: q_energy=%.6f energy=%.6f diff=%.2e" % (qe, en, abs(qe - en)))


if __name__ == "__main__":
    main()
