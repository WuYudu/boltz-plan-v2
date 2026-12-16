"""决策论期望打分：不用真实分数训练，用观测信息算每个方案的期望分数。"""
import random, numpy as np
import learn_energy as LE, risk_energy as R, world

N, K, S = 40, 12, 6

def feats5(w, acts, a):
    pi, si, v, t, stale = acts[a]
    p, s = w.parts[pi], w.slots[si]
    return [1.0, p.value, p.value * (1.0 if p.kind == s.belief else 0.0),
            (1.0 if s.stale else 0.0), p.value * (1.0 if s.stale else 0.0)]
LE.feats = feats5

def contrib(w, step_pair):
    pi, si = step_pair
    p, s = w.parts[pi], w.slots[si]
    fit = (p.kind == s.belief); st = s.stale
    if not st and fit: return 0.10
    if not st and not fit: return -0.60
    if st and fit: return 0.55 * 0.10 - 0.45 * 0.60
    return 0.225 * 0.10 - 0.775 * 0.60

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

def bayes_fid():
    A = B = 0.0
    for d in DATA:
        exp = [sum(contrib(d["w"], a) for a in pl) for pl in d["pool"]]
        i = int(np.argmax(exp)); j = int(np.argmax(d["true"]))
        A += d["true"][i]; B += d["true"][j]
    return 100 * A / B

print("期望打分（贝叶斯最优排序）保真度 %.0f%%" % bayes_fid())

rows, ys = [], []
for d in DATA:
    for pl in d["pool"]:
        f = [0.0, 0.0, 0.0, 0.0]
        for (pi, si) in pl:
            p, s = d["w"].parts[pi], d["w"].slots[si]
            fit = 1.0 if p.kind == s.belief else 0.0
            st = 1.0 if s.stale else 0.0
            f[0] += fit; f[1] += st; f[2] += fit * st; f[3] += 1.0
        rows.append(f); ys.append(sum(contrib(d["w"], a) for a in pl))
X = np.array(rows, dtype=float); y = np.array(ys)
b = np.linalg.lstsq(X, y, rcond=None)[0]
print("线性回归系数 [fit, stale, fit*stale, 1] =", np.round(b, 3))
A = B = 0.0; pos = 0
for d in DATA:
    m = len(d["pool"]); s = X[pos:pos+m] @ b
    i = int(np.argmax(s)); j = int(np.argmax(d["true"]))
    A += d["true"][i]; B += d["true"][j]; pos += m
print("四维线性（拟合期望分数）保真度 %.0f%%" % (100 * A / B))