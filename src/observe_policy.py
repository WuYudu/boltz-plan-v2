"""方向 1 继续：观察次数 k 的最优策略。

对每个实例，算 k=0..5 次观察（观察消耗一个动作位，剩 S-k 步放置）时的期望真分，
看“该观察几次”这件事本身能不能变成一个可决策的量，以及实例间是否有差异。"""
import copy, random, numpy as np
import learn_energy as LE, risk_energy as R, world

N, K, S = 40, 12, 6

def feats5(w, acts, a):
    pi, si, v, t, stale = acts[a]
    p, s = w.parts[pi], w.slots[si]
    return [1.0, p.value, p.value * (1.0 if p.kind == s.belief else 0.0),
            (1.0 if s.stale else 0.0), p.value * (1.0 if s.stale else 0.0)]
LE.feats = feats5

def contrib(w, pair):
    pi, si = pair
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
    DATA.append(dict(w=w, pool=pool, true=true, n_stale=sum(1 for s in w.slots if s.stale)))

def bayes_pick(w, pool, max_len):
    best, bi = -1e9, None
    for i, pl in enumerate(pool):
        if len(pl) > max_len:
            continue
        e = exp_score(w, pl)
        if e > best:
            best, bi = e, i
    return bi

def eval_k(d, k, draws=30):
    w, pool = d["w"], d["pool"]
    if k == 0:
        i = bayes_pick(w, pool, S)
        return d["true"][i]
    vals = []
    for dr in range(draws):
        w2 = copy.deepcopy(w)
        rng = random.Random(9000 + dr * 17 + k * 3)
        for _ in range(k):
            w2.observe(rng)
        i = bayes_pick(w2, pool, S - k)
        if i is not None:
            vals.append(d["true"][i])
    return sum(vals) / len(vals) if vals else None

print("k | 平均真分 | 相对 oracle | 各实例最佳 k")
B = sum(max(d["true"]) for d in DATA) / len(DATA)
table = {}
for k in range(S):
    col = [eval_k(d, k) for d in DATA]
    table[k] = col
    ok = [c for c in col if c is not None]
    if ok:
        print("%d | %.3f | %.0f%%" % (k, sum(ok) / len(ok), 100 * sum(ok) / (B * len(DATA))))
    else:
        print("%d | 无可行方案（剩余步数放不下池里的方案）" % k)
best = []
for i in range(len(DATA)):
    ks = [k for k in range(S) if table[k][i] is not None]
    best.append(max(ks, key=lambda k: table[k][i]))
print("每实例最优 k:", best)
print("最优 k 的均值 %.3f" % (sum(table[k][i] for i, k in enumerate(best)) / len(DATA)))
print("各实例 n_stale:", [d["n_stale"] for d in DATA])