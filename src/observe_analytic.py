"""方向 1 精确化：观察后最优方案 = 按 (stale,fit) 闭式结构在"翻转后的 stale 集合"上选 plan。
解析求 E[V_after_obs] —— 不用枚举 2^m 全部翻转，逐个 stale 槽独立给贡献期望。"""
import copy, random
import learn_energy as LE, risk_energy as R, world

N, K, S = 40, 12, 6
P_FIX = 0.55

def feats5(w, acts, a):
    pi, si, v, t, stale = acts[a]
    p, s = w.parts[pi], w.slots[si]
    return [1.0, p.value, p.value * (1.0 if p.kind == s.belief else 0.0),
            (1.0 if s.stale else 0.0), p.value * (1.0 if s.stale else 0.0)]
LE.feats = feats5

# 观察后的最优方案只取决于每个槽"观察后 stale 与否"，我们直接用精确枚举做对照验证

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

# ---------- 自适应精确期望策略：V(w, steps) = max(放, 观察后继续) ----------
from functools import lru_cache

def V_exact(w, pool, true, steps):
    """精确期望：在状态 w 用 <=steps 步，可任意次观察（每观察有 2^m 分支）。"""
    m = sum(1 for s in w.slots if s.stale)
    if steps <= 0 or m == 0:
        cands = [i for i in range(len(pool)) if len(pool[i]) <= steps]
        if not cands: return 0.0
        # 放：最优方案真分（此处用 true）
        return true[max(cands, key=lambda i: exp_score(w, pool[i]))]
    # 观察：期望值 = Σ P(outcome) V(w2, steps-1)
    # 为避免指数爆炸，只在 m<=12 时精确；否则近似贪心
    import itertools
    st = [s for s in w.slots if s.stale]
    if len(st) > 12:
        return true[max([i for i in range(len(pool)) if len(pool[i]) <= steps],
                        key=lambda i: exp_score(w, pool[i]))]
    tot = 0.0
    for bits in itertools.product((0, 1), repeat=len(st)):
        prob = 1.0
        w2 = copy.deepcopy(w)
        for s, b in zip(st, bits):
            if b:
                prob *= P_FIX
                s2 = w2.slots[s.i]; s2.stale = False; s2.belief = s2.kind
            else:
                prob *= 1 - P_FIX
        if prob > 1e-9:
            tot += prob * V_exact(w2, pool, true, steps - 1)
    return tot

# 只对 12 实例、steps=5 做（观察消耗一步）对照 "放 6 步"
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
    A0 += true[max(range(len(pool)), key=lambda i: exp_score(w, pool[i]))]
    # 观察后精确期望（等价于 V_exact(w, 5)）
    A1 += V_exact(w, pool, true, 5)
print("精确期望对照：不观察 6 步 %.3f (%.0f%%)   观察一次后最优(5 步) %.3f (%.0f%%)" %
      (A0 / 12, 100 * A0 / B, A1 / 12, 100 * A1 / B))