"""把退化的 fit 特征删掉，用 [1, value, stale, value*stale] 四维重训，看 61% 是不是不动点。"""
import math
import random
import learn_energy as LE
import risk_energy as R
import world


def feats4(w, acts, a):
    pi, si, v, t, stale = acts[a]
    p, s = w.parts[pi], w.slots[si]
    st = 1.0 if s.stale else 0.0
    return [1.0, p.value, st, p.value * st]


LE.feats = feats4
N, K, S = 40, 12, 6
TAU, L2 = 0.35, 1e-3


def build():
    data = []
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
        data.append(dict(w=w, acts=acts,
                         F=[feats4(w, acts, a) for a in range(len(acts))],
                         zs=zs, true=true,
                         pairs=[(i, j) for i in range(len(pool)) for j in range(len(pool))
                                if true[i] > true[j] + 1e-9]))
    return data


def epair(z, wv, uv, g, F, acts, sk):
    """只看线性部分 + 工具项 + 组队项的简化能量（不用完整 QUBO 罚项，比较 argmin 用）。"""
    e = 0.0
    for (a, s) in z:
        e -= sum(x * y for x, y in zip(wv, F[a]))
    for (a, s) in z:
        for (b, t) in z:
            if t == s + 1:
                e += uv[0] * LE.psi(acts, a, b)[0] + uv[1] * LE.psi(acts, a, b)[1]
    return e


def train(data, epochs=60, lr=0.05, init=None):
    p = list(init) if init else [0.0, 0.3, 0.0, 0.0, 0.0, 0.0]
    m1 = [0.0] * len(p); m2 = [0.0] * len(p)
    step = 0
    for ep in range(epochs):
        g = [0.0] * len(p)
        n = 0
        for d in data:
            wv, uv = p[:4], p[4:6]
            zs, F, acts = d["zs"], d["F"], d["acts"]
            es = [epair(z, wv, uv, 0.0, F, acts, []) for z in zs]
            for i, j in d["pairs"]:
                x = (es[j] - es[i]) / TAU
                c = -(1.0 / (1.0 + math.exp(min(30.0, x)))) / TAU
                n += 1
                for (a, s) in zs[j]:
                    for k in range(4):
                        g[k] += c * (-F[a][k])
                for (a, s) in zs[i]:
                    for k in range(4):
                        g[k] -= c * (-F[a][k])
                for (a, s) in zs[j]:
                    for (b, t) in zs[j]:
                        if t == s + 1:
                            ps = LE.psi(acts, a, b)
                            g[4] += c * ps[0]; g[5] += c * ps[1]
                for (a, s) in zs[i]:
                    for (b, t) in zs[i]:
                        if t == s + 1:
                            ps = LE.psi(acts, a, b)
                            g[4] -= c * ps[0]; g[5] -= c * ps[1]
        g = [x / max(1, n) + L2 * p[i] for i, x in enumerate(g)]
        gn = math.sqrt(sum(x * x for x in g)) + 1e-12
        if gn > 5.0:
            g = [x * 5.0 / gn for x in g]
        step += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for i in range(len(p)):
            m1[i] = b1 * m1[i] + (1 - b1) * g[i]
            m2[i] = b2 * m2[i] + (1 - b2) * g[i] * g[i]
            p[i] -= lr * (m1[i] / (1 - b1 ** step)) / (math.sqrt(m2[i] / (1 - b2 ** step)) + eps)
        if ep % 20 == 19:
            print("ep %2d  w=%s u=%s" % (ep + 1, [round(x, 3) for x in p[:4]], [round(x, 3) for x in p[4:6]]))
    return p


def fid(data, p):
    wv, uv = p[:4], p[4:6]
    A = B = 0.0
    for d in data:
        es = [epair(z, wv, uv, 0.0, d["F"], d["acts"], []) for z in d["zs"]]
        i = min(range(len(es)), key=lambda k: es[k])
        j = max(range(len(d["true"])), key=lambda k: d["true"][k])
        A += d["true"][i]; B += d["true"][j]
    return 100 * A / B, A / len(data), B / len(data)


data = build()
init = [0.087, 0.143, -0.310, -0.191, 0.0, 0.0]
print("旧模型等效四维初值 保真度 %.0f%%" % fid(data, init)[0])
p = train(data, init=init)
f, A, B = fid(data, p)
print("从旧模型等效初值重训 保真度 %.0f%%  argmin %.3f / 最优 %.3f" % (f, A, B))
print("学到的 w(4) =", [round(x, 3) for x in p[:4]])
# 与旧 five-dim 的有效参数对比
old = [0.087, 0.143, 0.0, -0.310, -0.191]
print("旧模型有效参数(截距, value, 0, stale, value*stale) =", old)