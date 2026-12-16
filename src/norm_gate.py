"""M2 闸门：把 QUBO 归一化 + 量化到 CIM 的表示精度，问"排序会不会被吃掉"。

只看量化本身：先取一批可行序列（同一实例），算它们在原始系数下的能量，
再算在 m 位定点系数下的能量，比较 argmin 是否改变、真实得分掉多少。
这样把采样噪声完全排除，量到的是纯精度损失。
"""
import csv
import os

import learn_energy as LE
import world

WV = [0.202, 0.459, -0.519, 0.202, -0.967]
UV = [-0.041, -0.178]
S = 4
SEEDS = list(range(200, 220))
BITS = [4, 5, 6, 7, 8, 10, 12, 14]


def quantize(q, bits):
    lv = 2.0 ** (bits - 1) - 1
    return {k: round(v * lv) / lv for k, v in q.items()}


def energy_of(q, z, S):
    e = 0.0
    for (i, j), v in q.items():
        ai, si = divmod(i, S)
        aj, sj = divmod(j, S)
        if i == j:
            if z.get((ai, si)):
                e += v
        elif z.get((ai, si)) and z.get((aj, sj)):
            e += v
    return e

def main():
    rows = []
    for sd in SEEDS:
        w = world.World(n_part=12, n_slot=8, seed=sd, p_stale=0.55, q_correct=0.55)
        acts = LE.actions(w)
        q, _ = LE.qdict(w, acts, S, WV, UV)
        scale = max(abs(v) for v in q.values())
        qn = {k: v / scale for k, v in q.items()}
        pool, _ = LE.candidates(w, S, __import__("random").Random(1000 + sd))
        plans = pool
        zs = [LE.zvec(pl, acts, S) for pl in plans]
        true = [LE.exec_plan(w, pl) for pl in plans]
        e_raw = [energy_of(qn, z, S) for z in zs]
        i_raw = min(range(len(plans)), key=lambda i: e_raw[i])
        best_true = max(true)
        gaps = sorted(abs(e_raw[i] - e_raw[i_raw]) for i in range(len(plans)) if i != i_raw)
        min_gap = next((g for g in gaps if g > 1e-9), 0.0)
        need_bits = 1 if min_gap <= 0 else max(4, int(round(1 + __import__("math").log2(2.0 / min_gap))))
        rows.append(dict(seed=sd, bits="inf", score_of_argmin=true[i_raw], best_in_pool=best_true,
                         same=1.0, min_gap=min_gap, need_bits=need_bits, scale=scale))
        for bits in BITS:
            qq = quantize(qn, bits)
            e_q = [energy_of(qq, z, S) for z in zs]
            i_q = min(range(len(plans)), key=lambda i: e_q[i])
            rows.append(dict(seed=sd, bits=bits, score_of_argmin=true[i_q], best_in_pool=best_true,
                             same=1.0 if i_q == i_raw else 0.0, min_gap=min_gap,
                             need_bits=need_bits, scale=scale))

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "norm_gate.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print("归一化除数（最大|系数|）= %.2f；系数范围 %+.2f … %+.2f"
          % (rows[0]["scale"], min(r["min_gap"] for r in rows), max(r["min_gap"] for r in rows)))
    print("相邻候选的最小能量差（归一化后）：中位 %.4f，最小 %.4f"
          % (sorted(r["min_gap"] for r in rows if r["bits"] == "inf")[len(SEEDS) // 2],
             min(r["min_gap"] for r in rows if r["bits"] == "inf")))
    print("按此推算所需位数：中位 %d 位" % sorted(r["need_bits"] for r in rows if r["bits"] == "inf")[len(SEEDS) // 2])
    print()
    print("%-6s %10s %10s %8s" % ("bits", "选中解真分", "池内最优", "argmin 不变"))
    for bits in ["inf"] + BITS:
        sel = [r for r in rows if str(r["bits"]) == str(bits)]
        print("%-6s %10.3f %10.3f %7.0f%%" % (
            bits, sum(r["score_of_argmin"] for r in sel) / len(sel),
            sum(r["best_in_pool"] for r in sel) / len(sel),
            100 * sum(r["same"] for r in sel) / len(sel)))


if __name__ == "__main__":
    main()