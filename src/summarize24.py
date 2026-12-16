"""把 solid24/embed_budget 的结果汇总成报告用的 Markdown 片段。"""
import csv
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")


def ms(xs):
    m = sum(xs) / len(xs)
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / max(1, len(xs) - 1)) if len(xs) > 1 else 0.0
    return m, sd


def main():
    # 1) 全网格预算对照
    with open(os.path.join(RES, "budget_alloc_24_full.csv"), encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    agg = {}
    for r in rows:
        agg.setdefault((int(r["S"]), r["name"]), []).append(float(r["score"]))
    print("### 全网格预算对照（16 格 x 5 种子，均值 ± 跨格标准差）\n")
    print("| 用法 | S=1 (192) | S=2 (384) | S=3 (576) | S=4 (768) | S=5 (960) |")
    print("|---|---|---|---|---|---|")
    for nm in ("order", "two", "sample"):
        cells = []
        for S in range(1, 6):
            m, sd = ms(agg[(S, nm)])
            cells.append("%.2f ± %.2f" % (m, sd))
        print("| %s | %s |" % (nm, " | ".join(cells)))
    print()
    # 2) 基线
    with open(os.path.join(RES, "baseline_24_full.csv"), encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    bl = {}
    for r in rows:
        bl.setdefault(r["name"], []).append(float(r["score"]))
    print("### 贪心基线（同网格 16 格 x 5 种子）\n")
    print("| 基线 | 均值 | 最小 | 最大 |")
    print("|---|---|---|---|")
    for nm in ("greedy", "greedy_safe", "greedy_tool", "risk"):
        xs = bl[nm]
        print("| %s | %.3f | %.2f | %.2f |" % (nm, sum(xs) / len(xs), min(xs), max(xs)))
    print()
    # 3) 三个对照
    for fn, label in (("exact24.csv", "exact2 vs order"), ("hand24.csv", "权重对照"),
                      ("reads24.csv", "reads 扫描")):
        p = os.path.join(RES, fn)
        if os.path.exists(p):
            print("### " + label + "\n")
            with open(p, encoding="utf-8") as fh:
                for r in csv.DictReader(fh):
                    if fn == "hand24.csv":
                        print("- %s S=%s: %s" % (r["weights"], r["S"], r["score"]))
                    elif fn == "reads24.csv":
                        print("- reads=%s S=%s: %s" % (r["reads"], r["S"], r["score"]))
                    else:
                        print("- %s S=%s: %s (n=%s)" % (r["name"], r["S"], r["score"], r["n"]))
            print()
    p = os.path.join(RES, "embed_budget.json")
    if os.path.exists(p):
        d = json.load(open(p, encoding="utf-8"))
        print("### 960 比特嵌入\n")
        print("动作数 A=%d；目标图：Chimera960 %s，中性原子960 %s" %
              (d["A"], d["targets"]["chimera"], d["targets"]["neutral"]))
        for r in d["source"]:
            print("- S=%s: 节点 %s 边 %s 最小度 %s 最大度 %s 每步团 K_%s"
                  % (r["S"], r["n"], r["edges"], r["mindeg"], r["maxdeg"], r["clique_every_step"]))
        print("- 实际嵌入尝试:", d.get("try"))


if __name__ == "__main__":
    main()
