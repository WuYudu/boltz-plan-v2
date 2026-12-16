"""方向 2：把 observe 写成 QUBO 的决策变量。

两阶段随机 QUBO：
  y         是否先观察一次（花掉一个动作位）
  x0[p]     不观察时选的方案 p（长度 <= S）
  xw[w,p]   观察到结果 w（哪些过期槽被清掉）之后选的方案 p（长度 <= S-1）
能量 = -(期望分数) + LAM * 约束。
"""
import csv
import os
import sys

import dimod
import dwave.samplers as ds

import observe_dp as ODP

S = ODP.S
P_FIX = ODP.P_FIX
LAM = 3.0


def add(q, i, j, v):
    if i > j:
        i, j = j, i
    q[(i, j)] = q.get((i, j), 0.0) + v


def build(sd):
    w, pool, true, st, m, base, delta = ODP.build(sd)
    npl = len(pool)
    plen = [len(p) for p in pool]
    nmask = 1 << m
    P = [0.0] * nmask
    for mk in range(nmask):
        c = bin(mk).count("1")
        P[mk] = (P_FIX ** c) * ((1 - P_FIX) ** (m - c))
    plans0 = [p for p in range(npl) if plen[p] <= S]
    plans1 = [p for p in range(npl) if plen[p] <= S - 1]

    q = {}
    y = "y"
    # 目标
    for p in plans0:
        add(q, f"x0_{p}", f"x0_{p}", -base[p])
    for mk in range(nmask):
        for p in plans1:
            c = base[p] + sum(delta[p][j] for j in range(m) if (mk >> j) & 1)
            add(q, f"xw_{mk}_{p}", f"xw_{mk}_{p}", -P[mk] * c)

    # 约束 1: sum x0 + y = 1 -> 2*sum_{i<j} xi xj - sum xi
    names0 = [f"x0_{p}" for p in plans0] + [y]
    for i in range(len(names0)):
        add(q, names0[i], names0[i], -LAM)
        for j in range(i + 1, len(names0)):
            add(q, names0[i], names0[j], 2 * LAM)

    # 约束 2: 每个结果 w: sum_p xw[w,p] = y
    for mk in range(nmask):
        xs = [f"xw_{mk}_{p}" for p in plans1]
        for x in xs:
            add(q, x, x, LAM)
        for i in range(len(xs)):
            for j in range(i + 1, len(xs)):
                add(q, xs[i], xs[j], 2 * LAM)
        for x in xs:
            add(q, y, x, -2 * LAM)
        add(q, y, y, LAM)

    bqm = dimod.BinaryQuadraticModel.from_qubo(q)
    return bqm, w, pool, true, base, delta, m, nmask, P, plans0, plans1


def c_w(base, delta, p, mk, m):
    return base[p] + sum(delta[p][j] for j in range(m) if (mk >> j) & 1)


def solve(sd, reads=80, sweeps=800, seed=0):
    bqm, w, pool, true, base, delta, m, nmask, P, plans0, plans1 = build(sd)
    ss = ds.SimulatedAnnealingSampler().sample(bqm, num_reads=reads, num_sweeps=sweeps, seed=seed)
    s = min(ss.data(["sample", "energy"]), key=lambda r: r.energy).sample
    y = int(s.get("y", 0))
    if y:
        val_true = 0.0
        for mk in range(nmask):
            k = max(plans1, key=lambda p: s.get(f"xw_{mk}_{p}", 0))
            val_true += P[mk] * true[k]
    else:
        k = max(plans0, key=lambda p: s.get(f"x0_{p}", 0))
        val_true = true[k]

    # 闭式最优（QUBO 在给定 y 下按结果块可分离）
    best0 = max(base[p] for p in plans0) if plans0 else -1e9
    best1 = 0.0
    for mk in range(nmask):
        bp = max(plans1, key=lambda p: c_w(base, delta, p, mk, m))
        best1 += P[mk] * c_w(base, delta, bp, mk, m)
    # 闭式期望真分
    y_opt = 1 if best1 > best0 else 0
    if y_opt:
        vt_opt = 0.0
        for mk in range(nmask):
            bp = max(plans1, key=lambda p: c_w(base, delta, p, mk, m))
            vt_opt += P[mk] * true[bp]
    else:
        vt_opt = true[max(plans0, key=lambda p: base[p])]
    k0 = true[max(plans0, key=lambda p: base[p])]
    k1 = 0.0
    for mk in range(nmask):
        bp = max(plans1, key=lambda p: c_w(base, delta, p, mk, m))
        k1 += P[mk] * true[bp]
    return dict(sd=sd, m=m, nvars=len(bqm), y=y, val_true=val_true,
                y_opt=y_opt, vt_opt=vt_opt, k0=k0, k1=k1, oracle=max(true))


if __name__ == "__main__":
    ns = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    rows = [solve(sd) for sd in range(ns)]
    B = sum(r["oracle"] for r in rows)
    print("两阶段 QUBO（observe 是决策变量）")
    print(" SA 解保真度        %.0f%%" % (100 * sum(r["val_true"] for r in rows) / B))
    print(" 闭式最优保真度     %.0f%%   (y=1 实例 %d/%d)" % (
        100 * sum(r["vt_opt"] for r in rows) / B, sum(r["y_opt"] for r in rows), ns))
    print(" 参照 k=0 %.0f%%  k=1 %.0f%%" % (
        100 * sum(r["k0"] for r in rows) / B, 100 * sum(r["k1"] for r in rows) / B))
    for r in rows:
        print("sd=%2d m=%2d nvars=%4d SA:y=%d %.3f | opt:y=%d %.3f | k0 %.3f k1 %.3f or %.3f" % (
            r["sd"], r["m"], r["nvars"], r["y"], r["val_true"], r["y_opt"], r["vt_opt"],
            r["k0"], r["k1"], r["oracle"]))
    path = os.path.join("..", "results", "observe_q.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["seed", "m", "nvars", "y_sa", "val_sa", "y_opt", "val_opt", "k0", "k1", "oracle"])
        for r in rows:
            wr.writerow([r["sd"], r["m"], r["nvars"], r["y"], round(r["val_true"], 4),
                         r["y_opt"], round(r["vt_opt"], 4), round(r["k0"], 4),
                         round(r["k1"], 4), round(r["oracle"], 4)])
    print("saved", path)
