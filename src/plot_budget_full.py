"""全网格预算分配曲线（16 格 x 5 种子），带误差棒与贪心基线。

读 results/budget_alloc_24_full.csv 与 results/baseline_24_full.csv，
输出 figures/budget_alloc_full.png。
"""
import csv
import math
import os

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "figures", "budget_alloc_full.png")
FONT = r"C:\Windows\Fonts\msyh.ttc"
INK, GREY = (32, 32, 32), (120, 120, 120)
COL = {"order": (31, 119, 180), "two": (44, 160, 44), "sample": (214, 39, 40)}
NAME = {"order": "只排序（读 30 次取 argmin）", "two": "两层（采样首动作 + 排序余下）",
        "sample": "只采样（读 1 次当计划）"}


def font(s):
    return ImageFont.truetype(FONT, s)


def load_main():
    path = os.path.join(ROOT, "results", "budget_alloc_24_full.csv")
    with open(path, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    agg = {}
    for r in rows:
        k = (int(r["S"]), r["name"])
        agg.setdefault(k, []).append(float(r["score"]))
    out = {}
    for k, v in agg.items():
        m = sum(v) / len(v)
        sd = math.sqrt(sum((x - m) ** 2 for x in v) / max(1, len(v) - 1))
        out[k] = (m, sd, len(v))
    return out


def load_base():
    path = os.path.join(ROOT, "results", "baseline_24_full.csv")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    agg = {}
    for r in rows:
        agg.setdefault(r["name"], []).append(float(r["score"]))
    return {k: sum(v) / len(v) for k, v in agg.items()}


def main():
    agg = load_main()
    base = load_base()
    img = Image.new("RGB", (1180, 760), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.text((40, 22), "同一份自旋预算下三种用法的得分（24 零件 x 24 槽，A=192，16 格 x 5 种子）",
           font=font(23), fill=INK)
    box = (110, 100, 1130, 560)
    d.rectangle(box, outline=(190, 196, 204))
    hi = 4.0

    def ypos(v):
        return box[3] - max(0.0, min(hi, v)) / hi * (box[3] - box[1])

    for t in (0, 1, 2, 3, 4):
        y = ypos(t)
        d.line([(box[0], y), (box[2], y)], fill=(228, 232, 238))
        d.text((box[0] - 12, y), str(t), font=font(16), fill=GREY, anchor="rm")
    d.text((box[0] - 74, box[1] - 26), "得分", font=font(17), fill=GREY)

    lines = []
    if "greedy_tool" in base:
        lines.append((base["greedy_tool"], "greedy_tool"))
    if "risk" in base:
        lines.append((base["risk"], "risk"))
    if "greedy_safe" in base:
        lines.append((base["greedy_safe"], "greedy_safe"))
    if "greedy" in base:
        lines.append((base["greedy"], "greedy"))
    seen = set()
    for v, label in lines:
        if round(v, 2) in seen:
            continue
        seen.add(round(v, 2))
        y = ypos(v)
        d.line([(box[0], y), (box[2], y)], fill=(200, 200, 200))
        d.text((box[0] + 8, y - 4), "%s %.2f" % (label, v), font=font(14), fill=GREY, anchor="lb")

    xs = {}
    for i, S in enumerate(range(1, 6)):
        x = box[0] + (box[2] - box[0]) * (i + 0.5) / 5
        xs[S] = x
        d.text((x, box[3] + 12), "%d（%d 变量）" % (S, 192 * S), font=font(15), fill=GREY, anchor="ma")
    for nm in ("order", "two", "sample"):
        pts = [(xs[S], ypos(agg[(S, nm)][0])) for S in range(1, 6)]
        d.line(pts, fill=COL[nm], width=3)
        for S, (x, y) in zip(range(1, 6), pts):
            m, sd, _n = agg[(S, nm)]
            lo, hg = ypos(m + sd), ypos(m - sd)
            d.line([(x, lo), (x, hg)], fill=COL[nm], width=1)
            d.line([(x - 4, lo), (x + 4, lo)], fill=COL[nm], width=1)
            d.line([(x - 4, hg), (x + 4, hg)], fill=COL[nm], width=1)
            d.ellipse([x - 5, y - 5, x + 5, y + 5], fill=COL[nm])
    for k, nm in enumerate(("order", "two", "sample")):
        S = 2 if nm == "order" else 5
        x, y = xs[S], ypos(agg[(S, nm)][0])
        if nm == "order":
            d.text((x + 10, y - 18), "%.2f" % agg[(S, nm)][0], font=font(15), fill=COL[nm])
        else:
            d.text((x - 10, y - 16), "%.2f" % agg[(S, nm)][0], font=font(15), fill=COL[nm], anchor="ra")
    lx = 110
    for nm in ("order", "two", "sample"):
        d.rectangle([lx, 640, lx + 22, 652], fill=COL[nm])
        d.text((lx + 30, 636), NAME[nm], font=font(16), fill=INK)
        lx += 340
    d.text((40, 692), "误差棒 = 跨 16 格 x 5 种子的标准差；预算 22 s、h=2、SA reads=30 / sweeps=600。",
           font=font(14), fill=GREY)
    d.text((40, 718), "横轴 S = 规划步数（变量数 = 192 x S，从 192 到 960）。",
           font=font(14), fill=GREY)
    img.save(OUT)
    print("wrote", OUT)
    for nm in ("order", "two", "sample"):
        print(nm, " ".join("S%d=%.3f±%.3f" % ((S,) + agg[(S, nm)][:2]) for S in range(1, 6)))


if __name__ == "__main__":
    main()
