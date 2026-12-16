"""换建模：不再用成对 logistic 学线性打分，而是直接回归方案的真实分数。

每个方案聚合出一组"计划级"特征（件数、价值、过期件数、工具切换数……加二次项），
最小二乘拟合真分，再按预测分数选方案，看能不能超过线性模型的 56%。"""
import copy, math, random
import numpy as np
import learn_energy as LE, risk_energy as R, world

N, K, S = 40, 12, 6


def feats5(w, acts, a):
    pi, si, v, t, stale = acts[a]
    p, s = w.parts[pi], w.slots[si]
    return [1.0, p.value, p.value * (1.0 if p.kind == s.belief else 0.0),
            (1.0 if s.stale else 0.0), p.value * (1.0 if s.stale else 0.0)]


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
    true = [LE.exec_plan(w, pl) for pl in pool]
    DATA.append(dict(w=w, acts=acts, pool=pool, true=true))


def plan_feats(w, acts, pl):
    f = [0.0] * 9
    prev_tool = None
    for s, (pi, si) in enumerate(pl):
        p, sl = w.parts[pi], w.slots[si]
        st = 1.0 if sl.stale else 0.0
        f[0] += 1.0
        f[1] += p.value
        f[2] += st
        f[3] += p.value * st
        f[4] += (1.0 - st) * p.value
        f[5] += st * (S - 1 - s)
        if prev_tool is not None and p.tool != prev_tool:
            f[6] += 1.0
        prev_tool = p.tool
    f[7] = f[2] * f[2]          # n_stale^2
    f[8] = f[2] * f[1]          # n_stale * sum_v
    return f


rows = []
for d in DATA:
    for pl, tv in zip(d["pool"], d["true"]):
        rows.append(plan_feats(d["w"], d["acts"], pl) + [tv])
A = np.array(rows, dtype=float)
X, y = A[:, :-1], A[:, -1]
print("样本数 %d  特征 %d" % (len(rows), X.shape[1]))


def fit(sel):
    Xs = np.hstack([np.ones((len(X), 1)), X[:, sel]])
    beta, *_ = np.linalg.lstsq(Xs, y, rcond=None)
    return beta


def fid(beta, sel):
    Xs = np.hstack([np.ones((len(X), 1)), X[:, sel]])
    pred = Xs @ beta
    A_ = B_ = 0.0
    pos = 0
    for d in DATA:
        m = len(d["true"])
        pr = pred[pos:pos + m]; tv = np.array(d["true"])
        i = int(np.argmax(pr)); j = int(np.argmax(tv))
        A_ += tv[i]; B_ += tv[j]
        pos += m
    return 100 * A_ / B_


base = list(range(7))
print("线性(9特征)        保真度 %.0f%%" % fid(fit(list(range(9))), list(range(9))))
print("线性(仅前7)        保真度 %.0f%%" % fid(fit(base), base))
print("线性(前5: n,sumv,stale,vstale,fresh_v) %.0f%%" % fid(fit(list(range(5))), list(range(5))))
beta = fit(list(range(9)))
print("系数 =", [round(float(b), 3) for b in beta])