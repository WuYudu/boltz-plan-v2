"""K=6 稀缺槽：把 wcap 也开放为可学参数，四维 w + wcap + u(2) 联合训练。

E(z) = -Σ z[a,s]·w·F4(a) + wcap·Σ z[a,s]·stale(a)·(S-1-s) + Σ 相邻工具项
"""
import math, random
import learn_energy as LE, risk_energy as R, world

N, K, S = 40, 6, 6
TAU, L2 = 0.35, 1e-3
LE.feats = lambda w, acts, a: [1.0, w.parts[acts[a][0]].value,
                              1.0 if w.slots[acts[a][1]].stale else 0.0,
                              w.parts[acts[a][0]].value * (1.0 if w.slots[acts[a][1]].stale else 0.0)]

DATA = []
for sd in range(12):
    w = world.World(n_part=N, n_slot=K, seed=sd, p_stale=0.55, q_correct=0.55)
    acts = LE.actions(w)
    if not acts:
        continue
    pool, _ = LE.candidates(w, S, random.Random(1000 + sd), reads=40, sweeps=600)
    seen = set(tuple(x) for x in pool)
    for e in R.enrich(w, acts, S):
        if tuple(e) not in seen:
            seen.add(tuple(e)); pool.append(e)
    zs = [LE.zvec(pl, acts, S) for pl in pool]
    true = [LE.exec_plan(w, pl) for pl in pool]
    DATA.append(dict(w=w, acts=acts, pool=pool, zs=zs, true=true,
                     F=[[1.0, w.parts[a[0]].value, 1.0 if w.slots[a[1]].stale else 0.0,
                         w.parts[a[0]].value * (1.0 if w.slots[a[1]].stale else 0.0)]
                        for a in acts]))
print("实例 %d" % len(DATA))


def energy(z, p, F, acts):
    wv, wcap, uv = p[:4], p[4], p[5:7]
    e = 0.0
    for (a, s) in z:
        e -= sum(x * y for x, y in zip(wv, F[a]))
        e += wcap * F[a][2] * (S - 1 - s)
    for (a, s) in z:
        for (b, t) in z:
            if t == s + 1:
                ps = LE.psi(acts, a, b)
                e += uv[0] * ps[0] + uv[1] * ps[1]
    return e


def fid(p):
    A = B = 0.0
    for d in DATA:
        es = [energy(z, p, d["F"], d["acts"]) for z in d["zs"]]
        i = min(range(len(es)), key=lambda k: es[k])
        j = max(range(len(d["true"])), key=lambda k: d["true"][k])
        A += d["true"][i]; B += d["true"][j]
    return 100 * A / B


PAIRS = [[(i, j) for i in range(len(d["true"])) for j in range(len(d["true"]))
          if d["true"][i] > d["true"][j] + 1e-9] for d in DATA]


def train(init, epochs=60, lr=0.05):
    p = list(init); m1 = [0.0] * 7; m2 = [0.0] * 7; step = 0
    for ep in range(epochs):
        g = [0.0] * 7; n = 0
        for d, pr in zip(DATA, PAIRS):
            F, acts, zs = d["F"], d["acts"], d["zs"]
            es = [energy(z, p, F, acts) for z in zs]
            for i, j in pr:
                x = (es[j] - es[i]) / TAU
                c = -(1.0 / (1.0 + math.exp(min(30.0, x)))) / TAU
                n += 1
                for zz, sgn in ((zs[j], 1.0), (zs[i], -1.0)):
                    for (a, s) in zz:
                        for k in range(4):
                            g[k] += sgn * c * (-F[a][k])
                        g[4] += sgn * c * (F[a][2] * (S - 1 - s))
                    for (a, s) in zz:
                        for (b, t) in zz:
                            if t == s + 1:
                                ps = LE.psi(acts, a, b)
                                g[5] += sgn * c * ps[0]
                                g[6] += sgn * c * ps[1]
        g = [x / max(1, n) + L2 * p[i] for i, x in enumerate(g)]
        gn = math.sqrt(sum(x * x for x in g)) + 1e-12
        if gn > 5.0:
            g = [x * 5.0 / gn for x in g]
        step += 1
        for i in range(7):
            m1[i] = 0.9 * m1[i] + 0.1 * g[i]
            m2[i] = 0.999 * m2[i] + 0.001 * g[i] * g[i]
            p[i] -= lr * (m1[i] / (1 - 0.9 ** step)) / (math.sqrt(m2[i] / (1 - 0.999 ** step)) + 1e-8)
    return p


inits = {
    "wcap=0": [0.0, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0],
    "wcap=-0.2": [0.0, 0.3, 0.0, 0.0, -0.2, 0.0, 0.0],
    "value=1": [0.0, 1.0, -0.3, 0.0, 0.0, 0.0, 0.0],
    "随机": [-0.2, 0.6, -0.2, -0.2, -0.1, 0.0, 0.0],
    "随机2": [0.1, 0.2, -0.5, 0.1, 0.1, -0.05, -0.05],
}
out = []
for name, init in inits.items():
    p = train(init)
    f = fid(p)
    out.append(f)
    print("%-10s 保真度 %5.0f%%  w=%s wcap=%.3f u=%s" % (
        name, f, [round(x, 3) for x in p[:4]], p[4], [round(x, 3) for x in p[5:7]]))
print("均值 %.0f%%  最小 %.0f%%  最大 %.0f%%  极差 %.0f" % (sum(out) / len(out), min(out), max(out), max(out) - min(out)))