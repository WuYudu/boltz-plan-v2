"""稠密 QUBO 的定点量化闸门 + 开物/Kaiwu Ising 矩阵导出。

两件事：
1) gate：在候选计划池上，比较原始 QUBO 的 argmin 与经过
   (a) QUBO 系数 m 位定点归一化， (b) Kaiwu 转换后的 Ising 矩阵 8 位有符号整数
   量化之后的 argmin 是否仍是同一条计划。
   对象是 `learn_dense.py` 的 13 维全步对 QUBO（默认 results/learn_dense.json）。
2) export：把 24x24、S=5（960 个逻辑变量，转 Ising 后 961 个自旋）的实例
   导出成 .npy/.json 文件，可直接交给开物 SDK 使用。

Kaiwu 1.4.4 的 qubo_matrix_to_ising_matrix 规则（纯 numpy 复刻）：
    Qs = (Q + Q.T) / 8
    diag = diag(Qs); off = Qs with diag=0
    J[:-1,:-1] = off; J[-1,:-1] = J[:-1,-1] = off.sum(0) + diag
    bias = off.sum() + 2*diag.sum()
    return -J, bias
它把线性项转成一颗辅助自旋（最后一维）。自旋取 s_i in {-1,+1}，
x_i = (s_i + 1)/2；辅助自旋固定 +1 时 E_qubo = -s^T J s + bias。
"""
import argparse
import copy
import csv
import json
import math
import os
import random

import numpy as np

import learn_dense as LD
import learn_pos as LP
import world

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.normpath(os.path.join(HERE, "..", "results"))
P_GRID = (0.2, 0.4, 0.55, 0.75)
Q_GRID = (0.4, 0.55, 0.7, 0.85)
DEFAULT_BITS = [4, 5, 6, 7, 8, 10, 12, 14]
INT8_LV = 127


def load_weights(path):
    with open(path, encoding="utf-8") as fh:
        d = json.load(fh)
    return d["wv"], d["uv"]


def exec_plan(w, plan):
    g = copy.deepcopy(w)
    for pi, si in plan:
        g.apply(pi, si)
    return g.score()


def q_energy(q, z, S):
    """QUBO 字典 q 在 z 上的能量（q 只存 i<=j）。"""
    inds = sorted(a * S + s for (a, s) in z)
    e = 0.0
    for ii, i in enumerate(inds):
        e += q.get((i, i), 0.0)
        for j in inds[ii + 1:]:
            e += q.get((i, j), 0.0)
    return e


def qubo_to_ising(Q):
    """与 kaiwu.core.qubo_matrix_to_ising_matrix 相同的纯 numpy 实现。"""
    Q = np.asarray(Q, dtype=np.float64)
    n = Q.shape[0]
    qm = (Q + Q.T) / 8.0
    diag = np.diagonal(qm).copy()
    qm = qm.copy()
    np.fill_diagonal(qm, 0.0)
    J = np.zeros((n + 1, n + 1), dtype=np.float64)
    J[:-1, :-1] = qm
    lin = qm.sum(axis=0) + diag
    J[-1, :-1] = lin
    J[:-1, -1] = lin
    bias = float(qm.sum() + diag.sum() * 2.0)
    return -J, bias


def qubo_matrix(q, N):
    Q = np.zeros((N, N), dtype=np.float64)
    for (i, j), v in q.items():
        Q[i, j] = v
    return Q


def spin_vec(z, S, N):
    s = -np.ones(N + 1, dtype=np.float64)
    for (a, ss) in z:
        s[a * S + ss] = 1.0
    s[N] = 1.0  # 辅助自旋固定 +1（全局翻转对称下等价）
    return s


def ising_energy(J, z, S, N, bias=0.0):
    s = spin_vec(z, S, N)
    return float(-s @ (J @ s) + bias)


def _min_gap(vals):
    v0 = min(vals)
    gaps = sorted(abs(x - v0) for x in vals if abs(x - v0) > 1e-9)
    return gaps[0] if gaps else 0.0


def _need_bits(min_gap):
    if min_gap <= 0:
        return 1
    return max(4, int(round(1 + math.log2(2.0 / min_gap))))


def run_gate(args):
    wv, uv = load_weights(args.weights)
    tags = "dense%s" % (os.path.basename(args.weights).replace(".json", ""))
    tag = args.tag or f"{tags}_{args.npart}x{args.nslot}_S{args.S}"
    qubo_rows, ising_rows = [], []

    kw_check = None
    try:
        import kaiwu as kw  # type: ignore
        kw_check = kw
    except Exception:
        kw_check = None

    for k, sd in enumerate(args.seeds):
        p_stale = P_GRID[k % len(P_GRID)]
        q_correct = Q_GRID[(k // len(P_GRID)) % len(Q_GRID)]
        w = world.World(n_part=args.npart, n_slot=args.nslot, seed=sd,
                        p_stale=p_stale, q_correct=q_correct)
        acts = LD.actions(w)
        meta = LD.action_meta(w, acts)
        q, F = LD.qdict(w, acts, meta, args.S, wv, uv, h=2)
        N = len(acts) * args.S
        rng = random.Random(1000 + sd)
        pool, _ = LP.candidates(w, args.S, rng)
        if len(pool) < 2:
            continue
        zs = [LD.zvec(pl, acts, args.S) for pl in pool]
        true = [exec_plan(w, pl) for pl in pool]
        best_pool = max(true)

        scale = max(abs(v) for v in q.values())
        qn = {key: v / scale for key, v in q.items()}
        e_norm = [q_energy(qn, z, args.S) for z in zs]
        i_raw = min(range(len(zs)), key=lambda i: e_norm[i])
        min_gap = _min_gap(e_norm)
        need_bits = _need_bits(min_gap)
        base_score = true[i_raw]

        qubo_rows.append(dict(
            seed=sd, bits="inf", kind="qubo", n_plans=len(pool), N=N,
            scale=round(scale, 6), min_gap=round(min_gap, 8),
            need_bits=need_bits, same=1.0, sel_score=base_score,
            pool_best=best_pool, base_score=base_score, loss=0.0, worse=0.0,
        ))
        for bits in args.bits:
            lv = 2 ** (bits - 1) - 1
            qb = {key: round(v * lv) / lv for key, v in qn.items()}
            eb = [q_energy(qb, z, args.S) for z in zs]
            ib = min(range(len(zs)), key=lambda i: eb[i])
            loss = max(0.0, base_score - true[ib])
            qubo_rows.append(dict(
                seed=sd, bits=bits, kind="qubo", n_plans=len(pool), N=N,
                scale=round(scale, 6), min_gap=round(min_gap, 8),
                need_bits=need_bits, same=1.0 if ib == i_raw else 0.0,
                sel_score=true[ib], pool_best=best_pool, base_score=base_score,
                loss=round(loss, 6), worse=1.0 if loss > 1e-9 else 0.0,
            ))

        # --- Ising int8 gate ---
        Q = qubo_matrix(q, N)
        J, bias = qubo_to_ising(Q)
        Jmax = float(np.max(np.abs(J)))
        J_int = np.rint(J / Jmax * INT8_LV).astype(np.int64)
        Jq = J_int.astype(np.float64) * (Jmax / INT8_LV)
        e_ising = [ising_energy(J, z, args.S, N, 0.0) for z in zs]
        i_ising = min(range(len(zs)), key=lambda i: e_ising[i])
        e_ising_q = [ising_energy(Jq, z, args.S, N, 0.0) for z in zs]
        i_ising_q = min(range(len(zs)), key=lambda i: e_ising_q[i])
        # exact algebraic check: -s^T J s + bias should equal QUBO energy
        err = max(abs(ising_energy(J, z, args.S, N, bias) - q_energy(q, z, args.S))
                  for z in zs)
        mj = float(np.min(np.abs(J[np.abs(J) > 1e-12]))) if np.any(np.abs(J) > 1e-12) else 0.0
        gap_j = _min_gap([e / Jmax for e in e_ising])
        need_bits_j = _need_bits(gap_j)
        ig_loss = max(0.0, base_score - true[i_ising_q])
        ising_rows.append(dict(
            seed=sd, p_stale=p_stale, q_correct=q_correct, n_plans=len(pool),
            N=N, n_spins=N + 1, scale_j=round(Jmax / INT8_LV, 8),
            max_abs_j=round(Jmax, 8), min_nonzero_abs_j=round(mj, 10),
            exact_same_q=1.0 if i_ising == i_raw else 0.0,
            same=int(i_ising_q == i_raw), sel_score=true[i_ising_q],
            pool_best=best_pool, base_score=base_score,
            loss=round(ig_loss, 6), worse=1.0 if ig_loss > 1e-9 else 0.0,
            max_err_vs_qubo=round(float(err), 12),
            min_gap_j_norm=round(gap_j, 8), need_bits_j=need_bits_j,
            max_quant_j_dev=round(float(np.max(np.abs(Jq - J))), 10),
        ))
        if k == 0 and kw_check is not None:
            Jk, bk = kw_check.core.qubo_matrix_to_ising_matrix(Q)
            diff = float(np.max(np.abs(Jk - J)))
            print("  kaiwu conversion check: max diff=%.3e bias diff=%.3e" % (diff, abs(bk - bias)))

    qubo_path = os.path.join(RES, tag + "_qubo.csv")
    ising_path = os.path.join(RES, tag + "_ising.csv")
    with open(qubo_path, "w", newline="", encoding="utf-8") as fh:
        wcsv = csv.DictWriter(fh, fieldnames=list(qubo_rows[0].keys()))
        wcsv.writeheader()
        wcsv.writerows(qubo_rows)
    with open(ising_path, "w", newline="", encoding="utf-8") as fh:
        wcsv = csv.DictWriter(fh, fieldnames=list(ising_rows[0].keys()))
        wcsv.writeheader()
        wcsv.writerows(ising_rows)

    summary = {"tag": tag, "model": args.weights, "n_seeds": len(args.seeds),
               "npart": args.npart, "nslot": args.nslot, "S": args.S,
               "qubo": {}, "ising": {}}
    bits_vals = ["inf"] + list(args.bits)
    for b in bits_vals:
        rows = [r for r in qubo_rows if str(r["bits"]) == str(b)]
        summary["qubo"][str(b)] = {
            "same_rate": round(sum(r["same"] for r in rows) / len(rows), 4),
            "sel_score": round(sum(r["sel_score"] for r in rows) / len(rows), 4),
            "pool_best": round(sum(r["pool_best"] for r in rows) / len(rows), 4),
            "worse_rate": round(sum(r["worse"] for r in rows) / len(rows), 4),
            "mean_loss": round(sum(r["loss"] for r in rows) / len(rows), 4),
            "max_loss": round(max(r["loss"] for r in rows), 4),
        }
    # need_bits in qubo rows is repeated per bit; read from inf rows
    inf_rows = [r for r in qubo_rows if r["bits"] == "inf"]
    summary["qubo"]["need_bits_median"] = sorted(r["need_bits"] for r in inf_rows)[len(inf_rows)//2]
    summary["qubo"]["need_bits_min"] = min(r["need_bits"] for r in inf_rows)
    summary["qubo"]["need_bits_max"] = max(r["need_bits"] for r in inf_rows)
    summary["ising"] = {
        "same_rate_int8": round(sum(r["same"] for r in ising_rows) / len(ising_rows), 4),
        "exact_energy_check_maxerr": max(r["max_err_vs_qubo"] for r in ising_rows),
        "sel_score": round(sum(r["sel_score"] for r in ising_rows) / len(ising_rows), 4),
        "pool_best": round(sum(r["pool_best"] for r in ising_rows) / len(ising_rows), 4),
        "base_score": round(sum(r["base_score"] for r in ising_rows) / len(ising_rows), 4),
        "worse_rate": round(sum(r["worse"] for r in ising_rows) / len(ising_rows), 4),
        "mean_loss": round(sum(r["loss"] for r in ising_rows) / len(ising_rows), 4),
        "max_loss": round(max(r["loss"] for r in ising_rows), 4),
        "need_bits_j_median": sorted(r["need_bits_j"] for r in ising_rows)[len(ising_rows)//2],
        "need_bits_j_max": max(r["need_bits_j"] for r in ising_rows),
        "min_gap_j_norm_median": sorted(r["min_gap_j_norm"] for r in ising_rows)[len(ising_rows)//2],
    }
    sum_path = os.path.join(RES, tag + "_summary.json")
    with open(sum_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    print("\n=== %s (n=%d, %dx%d, S=%d, seeds=%s) ===" % (tag, len(args.seeds), args.npart, args.nslot, args.S, args.seeds[:2]))
    print("%-6s %8s %8s %10s %10s" % ("QUBO bits", "same", "worse", "sel_score", "pool_best"))
    for b in bits_vals:
        s = summary["qubo"][str(b)]
        print("%-6s %7.0f%% %7.0f%% %10.3f %10.3f" % (
            b, 100*s["same_rate"], 100*s["worse_rate"], s["sel_score"], s["pool_best"]))
    print("need_bits_QUBO: median=%d range=[%d,%d]" % (summary["qubo"]["need_bits_median"], summary["qubo"]["need_bits_min"], summary["qubo"]["need_bits_max"]))
    si = summary["ising"]
    print("ISING int8: same=%.0f%%  worse=%.0f%%  sel_score=%.3f  base_score=%.3f  pool_best=%.3f  max_err_vs_qubo=%.2e" % (
        100*si["same_rate_int8"], 100*si["worse_rate"], si["sel_score"],
        si["base_score"], si["pool_best"], si["exact_energy_check_maxerr"]))
    print("need_bits_Ising: median=%d max=%d  min_gap_j_norm_median=%.5f" % (
        si["need_bits_j_median"], si["need_bits_j_max"], si["min_gap_j_norm_median"]))
    print("wrote", qubo_path, ising_path, sum_path)


def export_instance(args):
    wv, uv = load_weights(args.weights)
    w = world.World(n_part=args.npart, n_slot=args.nslot, seed=args.seed,
                    p_stale=args.p_stale, q_correct=args.q_correct)
    acts = LD.actions(w)
    meta = LD.action_meta(w, acts)
    q, F = LD.qdict(w, acts, meta, args.S, wv, uv, h=2)
    N = len(acts) * args.S
    Q = qubo_matrix(q, N)
    J, bias = qubo_to_ising(Q)
    Jmax = float(np.max(np.abs(J)))
    J_int = np.rint(J / Jmax * INT8_LV).astype(np.int8)
    out = args.out_dir or os.path.join(RES, "cim_export")
    os.makedirs(out, exist_ok=True)
    np.save(os.path.join(out, "qubo_upper.npy"), Q)
    np.save(os.path.join(out, "ising_float.npy"), J)
    np.save(os.path.join(out, "ising_int8.npy"), J_int)
    meta_out = {
        "seed": args.seed, "n_part": args.npart, "n_slot": args.nslot,
        "p_stale": args.p_stale, "q_correct": args.q_correct, "S": args.S,
        "h": 2, "n_actions": len(acts), "n_vars": N, "n_spins": N + 1,
        "aux_spin_index": N,
        "variable_index": "a*S + s (a action index, s step 0..S-1); x=1 means selected",
        "actions": [{"a": a, "part": int(act[0]), "slot": int(act[1]),
                     "value": round(float(act[2]), 6), "tool": str(act[3]),
                     "stale": bool(act[4])} for a, act in enumerate(acts)],
        "weights": args.weights,
        "qubo_energy": "E(x) = sum_i Q_ii x_i + sum_{i<j} Q_ij x_i x_j",
        "ising_energy": "E(x) = -s^T J s + bias, s_i=2x_i-1, aux spin s_N=+1",
        "ising_matrix_convention": "L[0,127] int8, L=max|J|/127; read int8 then multiply by L",
        "ising_scale": float(Jmax / INT8_LV), "max_abs_j": Jmax,
        "bias": bias,
        "files": {"qubo_upper": "qubo_upper.npy", "ising_float": "ising_float.npy",
                  "ising_int8": "ising_int8.npy"},
    }
    with open(os.path.join(out, "meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta_out, fh, ensure_ascii=False, indent=2)
    # optional official conversion check
    try:
        import kaiwu as kw  # type: ignore
        Jk, bk = kw.core.qubo_matrix_to_ising_matrix(Q)
        check = dict(max_diff_j=float(np.max(np.abs(Jk - J))), bias_diff=float(abs(bk - bias)))
    except Exception:
        check = None
    if check:
        meta_out["kaiwu_conversion_check"] = check
        with open(os.path.join(out, "meta.json"), "w", encoding="utf-8") as fh:
            json.dump(meta_out, fh, ensure_ascii=False, indent=2)
        print("kaiwu conversion check:", check)
    print("exported: N=%d vars -> %d spins; Q nnz=%d; J max=%.4g; dir=%s" % (
        N, N + 1, int(np.count_nonzero(np.abs(Q) > 1e-12)), Jmax, out))


def _parse_seeds(s):
    parts = s.split(",")
    out = []
    for p in parts:
        p = p.strip()
        if "-" in p:
            a, b = p.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        elif p:
            out.append(int(p))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=os.path.join(RES, "learn_dense.json"))
    ap.add_argument("--tag", default=None)
    ap.add_argument("--seeds", default="200-219")
    ap.add_argument("--npart", type=int, default=12)
    ap.add_argument("--nslot", type=int, default=12)
    ap.add_argument("--S", type=int, default=4)
    ap.add_argument("--bits", default="4,5,6,7,8,10,12,14")
    ap.add_argument("--gate", action="store_true")
    ap.add_argument("--export", action="store_true")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--p-stale", type=float, default=0.55)
    ap.add_argument("--q-correct", type=float, default=0.55)
    args = ap.parse_args()
    args.bits = [int(b) for b in args.bits.split(",") if b.strip()]
    args.seeds = _parse_seeds(args.seeds)
    if not args.gate and not args.export:
        args.gate = True
        args.export = True
    if args.gate:
        run_gate(args)
    if args.export:
        if not os.path.exists(args.weights):
            raise SystemExit("weights missing: " + args.weights)
        export_instance(args)


if __name__ == "__main__":
    main()
