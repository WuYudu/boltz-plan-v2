"""方向 1（续）：k=1 的精确期望（枚举观察结果的全部 2^m 种翻转），替换 MC 估计。"""
import copy, itertools, random
import learn_energy as LE, risk_energy as R, world

N, K, S = 40, 12, 6
P_FIX = 0.55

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

A0 = A1 = B = 0.0
for sd in range(12):
    w = world.World(n_part=N, n_slot=K, seed=sd, p_stale=0.55, q_correct=0.55)
    acts = LE.actions(w)
    pool, _ = LE.candidates(w, S, random.Random(1000 + sd), reads=40, sweeps=600)
    seen = set(tuple(x) for x in pool)
    for e in R.enrich(w, acts, S):
        if tuple(e) not in seen:
            seen.add(tuple(e)); pool.append(e)
    true = [LE.exec_plan(w, pl) for pl in pool]
    B += max(true)
    # k=0
    i0 = max(range(len(pool)), key=lambda i: exp_score(w, pool[i]))
    A0 += true[i0]
    # k=1 exact
    st = [s for s in w.slots if s.stale]
    m = len(st)
    e1 = 0.0
    for bits in itertools.product((0, 1), repeat=m):
        prob = 1.0
        w2 = copy.deepcopy(w)
        for s, b in zip(st, bits):
            if b:
                prob *= P_FIX
                s2 = w2.slots[s.i]; s2.stale = False; s2.belief = s2.kind
            else:
                prob *= (1 - P_FIX)
        if prob == 0: continue
        cands = [i for i in range(len(pool)) if len(pool[i]) <= S - 1]
        i1 = max(cands, key=lambda i: exp_score(w2, pool[i]))
        e1 += prob * true[i1]
    A1 += e1
print("12 实例精确期望：k=0 %.3f (%.0f%%)   k=1 %.3f (%.0f%%)" %
      (A0 / 12, 100 * A0 / B, A1 / 12, 100 * A1 / B))