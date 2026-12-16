"""方向 1：把 observe 动作放进决策空间。

之前只有"放置"决策，过期槽的不确定性只能靠打分模型猜。
现在允许计划里花一个动作位去观察（observe，0.25s，55% 概率把一个过期槽的 stale 标记消掉并给出真值），
看它能不能把"选方案"的保真度推过 66%。
"""
import copy, random, numpy as np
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

def exp_score(w, pl):
    return sum(contrib(w, a) for a in pl)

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
    DATA.append(dict(w=w, pool=pool, true=true))

def bayes_pick(w, pool, max_len=None):
    best, bi = -1e9, 0
    for i, pl in enumerate(pool):
        if max_len is not None and len(pl) > max_len:
            continue
        e = exp_score(w, pl)
        if e > best:
            best, bi = e, i
    return bi

A0 = A0_5 = A1 = A2 = B = 0.0
for d in DATA:
    w, pool, true = d["w"], d["pool"], d["true"]
    B += max(true)
    A0 += true[bayes_pick(w, pool)]
    A0_5 += true[bayes_pick(w, pool, max_len=S - 1)]
    # k=1：一次观察（消耗一个动作位），观察后按新的信念重新选 5 步方案
    vals = []
    for dr in range(30):
        w2 = copy.deepcopy(w)
        w2.observe(random.Random(7000 + dr))
        vals.append(true[bayes_pick(w2, pool, max_len=S - 1)])
    A1 += sum(vals) / len(vals)
    # k=2：两次观察，剩 4 步
    vals = []
    for dr in range(30):
        w2 = copy.deepcopy(w)
        rng = random.Random(8000 + dr)
        w2.observe(rng); w2.observe(rng)
        vals.append(true[bayes_pick(w2, pool, max_len=S - 2)])
    A2 += sum(vals) / len(vals)

print("池内最优（oracle）             %.3f" % (B / len(DATA)))
print("不观察、6 步（Bayes）   %.3f  (%.0f%%)" % (A0 / len(DATA), 100 * A0 / B))
print("不观察、限 5 步（对照）  %.3f  (%.0f%%)" % (A0_5 / len(DATA), 100 * A0_5 / B))
print("观察 1 次 + 5 步        %.3f  (%.0f%%)" % (A1 / len(DATA), 100 * A1 / B))
print("观察 2 次 + 4 步        %.3f  (%.0f%%)" % (A2 / len(DATA), 100 * A2 / B))