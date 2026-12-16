"""方向 1（续）：observe 当决策变量的最优自适应策略，精确 DP。

状态 = 已被观察清掉的过期槽集合（mask），t = 剩余动作位（0..6）。
一步可选：①放一个方案（长度<=t）②观察（花 1 个动作位，每个未清过期槽独立以 0.55 概率清掉）。
与 k=1 固定口径一致：不提供"停手"选项，放就放期望分最高的方案。
输出：oracle / k=0（66%）/ k=1 固定（81%）/ DP 最优自适应。
"""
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


def contrib(w, pair):
    pi, si = pair
    p, s = w.parts[pi], w.slots[si]
    fit = (p.kind == s.belief)
    st = s.stale
    if not st and fit:
        return 0.10
    if not st and not fit:
        return -0.60
    if st and fit:
        return 0.55 * 0.10 - 0.45 * 0.60
    return 0.225 * 0.10 - 0.775 * 0.60


def exp_score(w, pl):
    return sum(contrib(w, a) for a in pl)


def build(sd):
    w = world.World(n_part=N, n_slot=K, seed=sd, p_stale=0.55, q_correct=0.55)
    acts = LE.actions(w)
    pool, _ = LE.candidates(w, S, random.Random(1000 + sd), reads=40, sweeps=600)
    seen = set(tuple(x) for x in pool)
    for e in R.enrich(w, acts, S):
        if tuple(e) not in seen:
            seen.add(tuple(e)); pool.append(e)
    true = [LE.exec_plan(w, pl) for pl in pool]
    st = [s for s in w.slots if s.stale]
    m = len(st)
    idx = {s.i: j for j, s in enumerate(st)}
    base = []
    delta = []
    for pl in pool:
        b = 0.0
        d = [0.0] * m
        for (pi, si) in pl:
            b += contrib(w, (pi, si))
            if si in idx:
                p = w.parts[pi]
                s_ = w.slots[si]
                c_clear = 0.10 if (p.kind == s_.kind) else -0.60
                d[idx[si]] += c_clear - contrib(w, (pi, si))
        base.append(b)
        delta.append(d)
    return w, pool, true, st, m, base, delta


def solve_instance(sd):
    w, pool, true, st, m, base, delta = build(sd)
    npl = len(pool)
    plen = [len(p) for p in pool]
    nmask = 1 << m
    score = []
    for pi in range(npl):
        arr = [0.0] * nmask
        arr[0] = base[pi]
        for mask in range(1, nmask):
            lb = mask & -mask
            j = lb.bit_length() - 1
            arr[mask] = arr[mask ^ lb] + delta[pi][j]
        score.append(arr)

    place_best = [[None] * (S + 1) for _ in range(nmask)]
    place_val = [[None] * (S + 1) for _ in range(nmask)]
    for mask in range(nmask):
        for t in range(1, S + 1):
            bi, bv = -1, None
            for pi in range(npl):
                if plen[pi] <= t:
                    v = score[pi][mask]
                    if bv is None or v > bv:
                        bv, bi = v, pi
            place_best[mask][t] = bi
            place_val[mask][t] = bv

    V = [[0.0] * (S + 1) for _ in range(nmask)]
    choice = [[None] * (S + 1) for _ in range(nmask)]  # ("place", pi) or ("obs", None)
    for t in range(1, S + 1):
        prev = [V[mask][t - 1] for mask in range(nmask)]
        g = prev[:]
        for i in range(m):
            bit = 1 << i
            for mask in range(nmask):
                if mask & bit == 0:
                    g[mask] = P_FIX * g[mask | bit] + (1 - P_FIX) * g[mask]
        for mask in range(nmask):
            if place_val[mask][t] is not None and (
                    place_val[mask][t] >= g[mask] or t == 0):
                V[mask][t] = place_val[mask][t]
                choice[mask][t] = ("place", place_best[mask][t])
            else:
                V[mask][t] = g[mask]
                choice[mask][t] = ("obs", None)

    # 用真实分数评估 DP 策略（观察结果枚举，期望）
    memo = {}
    memo_obs = {}

    def policy_true(mask, t):
        if t <= 0:
            return 0.0, 0.0
        key = (mask, t)
        if key in memo:
            return memo[key]
        kind, bi = choice[mask][t]
        if kind == "place":
            v, o = (true[bi] if bi >= 0 else 0.0), 0.0
        elif t == 0:
            v, o = 0.0, 0.0
        else:
            rem = [i for i in range(m) if not (mask >> i) & 1]
            v = 0.0
            o = 1.0
            for bits in range(1 << len(rem)):
                prob = 1.0
                nm = mask
                for k, i in enumerate(rem):
                    if (bits >> k) & 1:
                        prob *= P_FIX
                        nm |= 1 << i
                    else:
                        prob *= 1 - P_FIX
                vv, oo = policy_true(nm, t - 1)
                v += prob * vv
                o += prob * oo
        memo[key] = (v, o)
        return v, o

    oracle = max(true)
    bi0 = -1; bv0 = None
    for pi in range(npl):
        if bv0 is None or score[pi][0] > bv0:
            bv0, bi0 = score[pi][0], pi
    k0 = true[bi0]
    k1 = 0.0
    for mask in range(nmask):
        c = bin(mask).count("1")
        prob = (P_FIX ** c) * ((1 - P_FIX) ** (m - c))
        bi = place_best[mask][S - 1]
        k1 += prob * (true[bi] if bi >= 0 else 0.0)
    dp, dp_obs = policy_true(0, S)
    return dict(oracle=oracle, k0=k0, k1=k1, dp=dp, m=m, dp_obs=dp_obs)


if __name__ == "__main__":
    import sys
    ns = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    rows = [solve_instance(sd) for sd in range(ns)]
    B = sum(r["oracle"] for r in rows)
    for key, name in (("k0", "k=0 不观察 6 步"), ("k1", "k=1 观察 1 次+5 步"),
                      ("dp", "DP 最优自适应")):
        s = sum(r[key] for r in rows)
        print("%-16s %6.3f  (%3.0f%%)" % (name, s / ns, 100 * s / B))
    print("DP 平均观察次数 %.2f" % (sum(r["dp_obs"] for r in rows) / ns))
    print()
    for sd, r in enumerate(rows):
        print("sd=%2d m=%2d k0 %.3f k1 %.3f dp %.3f oracle %.3f" %
              (sd, r["m"], r["k0"], r["k1"], r["dp"], r["oracle"]))
