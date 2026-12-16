"""固定候选池 + 五个初值重训：把"池的生成方式"这个混淆变量钉死。

池子一律用原始五维特征 feats5 生成（与之前 61% 那批一致）；
评估时再用四维特征重算（feats4），比较不同初值下能否稳定复现。
"""
import math
import random
import learn_energy as LE
import risk_energy as R
import world

N, K, S = 40, 12, 6
TAU, L2 = 0.35, 1e-3


def feats5(w, acts, a):
    pi, si, v, t, stale = acts[a]
    p, s = w.parts[pi], w.slots[si]
    return [1.0, p.value, p.value * (1.0 if p.kind == s.belief else 0.0),
            (1.0 if s.stale else 0.0), p.value * (1.0 if s.stale else 0.0)]


def feats4(w, acts, a):
    pi, si, v, t, stale = acts[a]
    p, s = w.parts[pi], w.slots[si]
    st = 1.0 if s.stale else 0.0
    return [1.0, p.value, st, p.value * st]


LE.feats = feats5
DATA = []
for sd in range(12):
    w = world.World(n_part=N, n_slot=K, seed=sd, p_stale=0.55, q_correct=0.55)
    acts = LE.actions(w)
    pool, _ = LE.candidates(w, S, random.Random(1000 + sd), reads=40, sweeps=600)
    seen = set(tuple(x) for x in pool)
    for e in R.enrich(w, acts, S):
        if tuple(e) not in seen:
            seen.add(tuple(e)); pool.append(e)
    zs = [LE.zvec(pl, acts, S) for pl in pool]
    true = [LE.exec_plan(w, pl) for pl in pool]
    DATA.append(dict(w=w, acts=acts, pool=pool, zs=zs, true=true,
                     F5=[feats5(w, acts, a) for a in range(len(acts))],
                     F4=[feats4(w, acts, a) for a in range(len(acts))]))


def e5(z, wv, uv, F, acts):
    e = 0.0
    for (a, s) in z:
        e -= sum(x * y for x, y in zip(wv, F[a]))
    for (a, s) in z:
        for (b, t) in z:
            if t == s + 1:
                p = LE.psi(acts, a, b)
                e += uv[0] * p[0] + uv[1] * p[1]
    return e


def fid5(wv, uv):
    A = B = 0.0
    for d in DATA:
        es = [e5(z, wv, uv, d["F5"], d["acts"]) for z in d["zs"]]
        i = min(range(len(es)), key=lambda k: es[k])
        j = max(range(len(d["true"])), key=lambda k: d["true"][k])
        A += d["true"][i]; B += d["true"][j]
    return 100 * A / B


print("原 learned 权重在固定池上(五维) 保真度 %.0f%%" % fid5([0.087, 0.552, -0.409, -0.310, -0.191], [-0.06, -0.07]))


def train4(init, epochs=60, lr=0.05):
    p = list(init)
    m1 = [0.0] * 6; m2 = [0.0] * 6
    step = 0
    pairs = []
    for d in DATA:
        pairs.append([(i, j) for i in range(len(d["true"])) for j in range(len(d["true"]))
                      if d["true"][i] > d["true"][j] + 1e-9])
    for ep in range(epochs):
        g = [0.0] * 6
        n = 0
        for d, pr in zip(DATA, pairs):
            wv, uv, F, acts, zs = p[:4], p[4:6], d["F4"], d["acts"], d["zs"]
            es = [e5(z, wv, uv, F, acts) for z in zs]
            for i, j in pr:
                x = (es[j] - es[i]) / TAU
                c = -(1.0 / (1.0 + math.exp(min(30.0, x)))) / TAU
                n += 1
                for (a, s) in zs[j]:
                    for k in range(4):
                        g[k] += c * (-F[a][k])
                for (a, s) in zs[i]:
                    for k in range(4):
                        g[k] -= c * (-F[a][k])
                for zz, sgn in ((zs[j], 1.0), (zs[i], -1.0)):
                    for (a, s) in zz:
                        for (b, t) in zz:
                            if t == s + 1:
                                ps = LE.psi(acts, a, b)
                                g[4] += sgn * c * ps[0]
                                g[5] += sgn * c * ps[1]
        g = [x / max(1, n) + L2 * p[i] for i, x in enumerate(g)]
        gn = math.sqrt(sum(x * x for x in g)) + 1e-12
        if gn > 5.0:
            g = [x * 5.0 / gn for x in g]
        step += 1
        for i in range(6):
            m1[i] = 0.9 * m1[i] + 0.1 * g[i]
            m2[i] = 0.999 * m2[i] + 0.001 * g[i] * g[i]
            p[i] -= lr * (m1[i] / (1 - 0.9 ** step)) / (math.sqrt(m2[i] / (1 - 0.999 ** step)) + 1e-8)
    return p


def fid4(p):
    A = B = 0.0
    for d in DATA:
        es = [e5(z, p[:4], p[4:6], d["F4"], d["acts"]) for z in d["zs"]]
        i = min(range(len(es)), key=lambda k: es[k])
        j = max(range(len(d["true"])), key=lambda k: d["true"][k])
        A += d["true"][i]; B += d["true"][j]
    return 100 * A / B


inits = [
    ("0,0.3,0,0", [0.0, 0.3, 0.0, 0.0, 0.0, 0.0]),
    ("0,1,0,0", [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]),
    ("0,0.5,-0.5,0", [0.0, 0.5, -0.5, 0.0, 0.0, 0.0]),
    ("0,1,-0.3,0", [0.0, 1.0, -0.3, 0.0, 0.0, 0.0]),
    ("随机种子3", None),
]
res = []
for name, init in inits:
    if init is None:
        rng = random.Random(3)
        init = [rng.uniform(-0.5, 0.5) for _ in range(6)]
        init[1] = abs(init[1]) + 0.3
    p = train4(init)
    f = fid4(p)
    res.append(f)
    print("%-12s → 保真度 %5.0f%%  w=%s u=%s" % (name, f, [round(x, 3) for x in p[:4]], [round(x, 3) for x in p[4:6]]))
print("五组均值 %.0f%%  最小 %.0f%%  最大 %.0f%%  极差 %.0f" % (sum(res) / len(res), min(res), max(res), max(res) - min(res)))