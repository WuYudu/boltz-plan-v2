"""方向 1（续）：自适应观察策略——每步比较“现在放”和“再观察一次”的期望收益。"""
import copy, random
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

def best_idx(w, pool, max_len):
    best, bi = -1e9, None
    for i, pl in enumerate(pool):
        if len(pl) > max_len:
            continue
        e = exp_score(w, pl)
        if e > best:
            best, bi = e, i
    return bi, best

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

def policy(w0, pool, seed=0, draws=30):
    w = copy.deepcopy(w0)
    steps = S
    n_obs = 0
    rng = random.Random(seed)
    while steps > 1 and any(s.stale for s in w.slots):
        i, v_now = best_idx(w, pool, steps)
        vals = []
        for d in range(draws):
            w2 = copy.deepcopy(w)
            w2.observe(random.Random(seed * 7919 + d * 13 + n_obs))
            i2, v2 = best_idx(w2, pool, steps - 1)
            vals.append(v2 if i2 is not None else -1e9)
        v_obs = sum(vals) / len(vals)
        if v_obs > v_now + 1e-9 and max(vals) > -1e8:
            w.observe(rng)
            steps -= 1
            n_obs += 1
        else:
            break
    i, v = best_idx(w, pool, steps)
    plan = pool[i] if i is not None else []
    return LE.exec_plan(w0, plan), n_obs

A = B = 0.0
obs = []
for d in DATA:
    s, k = policy(d["w"], d["pool"], seed=17)
    A += s; obs.append(k)
    B += max(d["true"])
print("自适应观察策略：平均真分 %.3f  相对 oracle %.0f%%  平均观察次数 %.1f" % (A / 12, 100 * A / B, sum(obs) / 12))
print("每实例观察次数:", obs)