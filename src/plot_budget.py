"""Draw the budget allocation curve from results/budget_alloc_24.csv."""
import csv
import os

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "figures", "budget_alloc.png")
FONT = r"C:\Windows\Fonts\msyh.ttc"
INK, GREY = (32, 32, 32), (120, 120, 120)
COL = {"order": (31, 119, 180), "two": (44, 160, 44), "sample": (214, 39, 40)}
NAME = {"order": "只排序（读 30 次取 argmin）", "two": "两层（采样首动作 + 排序余下）",
        "sample": "只采样（读 1 次当计划）"}
BASE = [(0, 0.167, "greedy"), (0, 1.100, "greedy_safe"),
        (0, 2.000, "greedy_tool / risk")]


def font(s):
    return ImageFont.truetype(FONT, s)


def load():
    with open(os.path.join(ROOT, "results", "budget_alloc_24.csv"), encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    agg = {}
    for r in rows:
        k = (int(r["S"]), r["name"])
        agg.setdefault(k, []).append(float(r["score"]))
    return {k: sum(v) / len(v) for k, v in agg.items()}


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    agg = load()
    names = ("order", "two", "sample")
    img = Image.new("RGB", (1180, 700), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.text((40, 24), "同一份自旋预算下三种用法的得分（24 零件 x 24 槽，A=192）", font=font(26), fill=INK)
    box = (110, 110, 1130, 540)
    d.rectangle(box, outline=(190, 196, 204))
    hi = 4.0
    def ypos(v):
        return box[3] - v / hi * (box[3] - box[1])
    for t in (0, 1, 2, 3, 4):
        y = ypos(t)
        d.line([(box[0], y), (box[2], y)], fill=(228, 232, 238))
        d.text((box[0] - 12, y), str(t), font=font(16), fill=GREY, anchor="rm")
    d.text((box[0] - 70, box[1] - 28), "得分", font=font(17), fill=GREY)
    for _, v, label in BASE:
        y = ypos(v)
        d.line([(box[0], y), (box[2], y)], fill=(200, 200, 200))
        d.text((box[2] - 8, y - 4), label, font=font(14), fill=GREY, anchor="rb")
    xs = {}
    for i, S in enumerate(range(1, 6)):
        x = box[0] + (box[2] - box[0]) * (i + 0.5) / 5
        xs[S] = x
        d.text((x, box[3] + 12), "%d（%d 变量）" % (S, 192 * S), font=font(15), fill=GREY, anchor="ma")
    for nm in names:
        pts = [(xs[S], ypos(agg[(S, nm)])) for S in range(1, 6)]
        d.line(pts, fill=COL[nm], width=3)
        for x, y in pts:
            d.ellipse([x - 5, y - 5, x + 5, y + 5], fill=COL[nm])
    for k, nm in enumerate(names):
        S = 2 if nm == "order" else 5
        x, y = xs[S], ypos(agg[(S, nm)])
        d.text((x + 8, y + 8), "%.2f" % agg[(S, nm)], font=font(15), fill=COL[nm])
    lx = 110
    for nm in names:
        d.rectangle([lx, 620, lx + 22, 632], fill=COL[nm])
        d.text((lx + 30, 616), NAME[nm], font=font(16), fill=INK)
        lx += 330
    d.text((40, 666), "4 格 x 3 种子均分；预算 22 s、h=2、SA reads=30 / sweeps=600。横轴 S=规划步数（=变量数/192）。",
           font=font(14), fill=GREY)
    img.save(OUT)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
