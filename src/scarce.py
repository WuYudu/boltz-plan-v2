"""槽位稀缺(K=S)时，槽位报废才真的吃掉未来容量。
固定池重复同一实验，看缺口和显式项的作用有没有变化。"""
import math, random
import learn_energy as LE, risk_energy as R, world

N, S = 40, 6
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


def run(K):
    LE.feats = feats5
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
                         F5=[feats5(w, acts, a) for a in range(len(acts))],
                         F4=[feats4(w, acts, a) for a in range(len(acts))]))
    return DATA


def e5(z, wv, uv, F, acts, wcap=0.0):
    e = 0.0
    for (a, s) in z:
        e -= sum(x * y for x, y in zip(wv, F[a]))
        if wcap:
            e -= wcap * F[a][2] * (S - 1 - s)
    for (a, s) in z:
        for (b, t) in z:
            if t == s + 1:
                p = LE.psi(acts, a, b)
                e += uv[0] * p[0] + uv[1] * p[1]
    return e


def fid(DATA, wv, uv, Fkey, wcap=0.0):
    A = B = 0.0
    for d in DATA:
        es = [e5(z, wv, uv, d[Fkey], d["acts"], wcap) for z in d["zs"]]
        i = min(range(len(es)), key=lambda k: es[k])
        j = max(range(len(d["true"])), key=lambda k: d["true"][k])
        A += d["true"][i]; B += d["true"][j]
    return 100 * A / B


def train4(DATA, init, epochs=60, lr=0.05):
    p = list(init)
    m1 = [0.0] * 6; m2 = [0.0] * 6; step = 0
    pairs = [[(i, j) for i in range(len(d["true"])) for j in range(len(d["true"]))
              if d["true"][i] > d["true"][j] + 1e-9] for d in DATA]
    for ep in range(epochs):
        g = [0.0] * 6; n = 0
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
                                g[4] += sgn * c * ps[0]; g[5] += sgn * c * ps[1]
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


for K in (12, 6):
    DATA = run(K)
    print("=== K = %d（槽位数），%d 实例 ===" % (K, len(DATA)))
    print("  旧五维权重           %.0f%%" % fid(DATA, [0.087, 0.552, -0.409, -0.310, -0.191], [-0.06, -0.07], "F5"))
    for name, init in (("init 0,0.3,0,0", [0.0, 0.3, 0.0, 0.0, 0.0, 0.0]),
                       ("init 0,1,0,0", [0.0, 1.0, 0.0, 0.0, 0.0, 0.0])):
        p = train4(DATA, init)
        print("  %-16s %5.0f%%  w=%s" % (name, fid(DATA, p[:4], p[4:6], "F4"),
                                          [round(x, 3) for x in p[:4]]))
    # 显式阶梯项 wcap 的敏感性（用固定权重不重训）
    wv = [0.05, 0.174, -0.275, -0.219]; uv = [-0.053, -0.069]
    vals = ["%.0f%%" % fid(DATA, wv, uv, "F4", wc) for wc in (0.0, 0.1, 0.3, 0.6, 1.0, -0.2)]
    print("  wcap 扫描(0/0.1/0.3/0.6/1.0/-0.2):", " ".join(vals))