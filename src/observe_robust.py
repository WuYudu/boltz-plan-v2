"""方向 1（续）：30 个实例上重复 k=0 vs k=1 观察的对比，看 66%→80% 是否稳定。"""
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

def pick(w, pool, max_len):
    best, bi = -1e9, None
    for i, pl in enumerate(pool):
        if len(pl) > max_len: continue
        e = exp_score(w, pl)
        if e > best: best, bi = e, i
    return bi

A0 = A1 = B = 0.0
wins = 0
for sd in range(30):
    w = world.World(n_part=N, n_slot=K, seed=sd, p_stale=0.55, q_correct=0.55)
    acts = LE.actions(w)
    pool, _ = LE.candidates(w, S, random.Random(1000 + sd), reads=40, sweeps=600)
    seen = set(tuple(x) for x in pool)
    for e in R.enrich(w, acts, S):
        if tuple(e) not in seen:
            seen.add(tuple(e)); pool.append(e)
    true = [LE.exec_plan(w, pl) for pl in pool]
    B += max(true)
    A0 += true[pick(w, pool, S)]
    vals = []
    for dr in range(20):
        w2 = copy.deepcopy(w)
        w2.observe(random.Random(5000 + dr * 31 + sd))
        i = pick(w2, pool, S - 1)
        if i is not None:
            vals.append(true[i])
    m = sum(vals) / max(1, len(vals))
    A1 += m
print("30 个实例：k=0 平均 %.3f (%.0f%% of oracle)   k=1 平均 %.3f (%.0f%% of oracle)" %
      (A0 / 30, 100 * A0 / B, A1 / 30, 100 * A1 / B))