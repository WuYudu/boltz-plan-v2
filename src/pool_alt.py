"""方向 2：换候选池的生成方式。

原来的池子来自 LE.candidates（用学习特征做退火）+ R.enrich。
这里换成"没人教过"的生成法：随机合法序列 + 启发式，看 66% 的保真度是不是池子造成的。"""
import copy, random, numpy as np
import learn_energy as LE, world

N, K, S = 40, 12, 6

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

def legal_pool(w, rng, n_random=40, n_heur=20):
    """随机合法序列 + 贪心启发式，不依赖任何学习特征。"""
    parts = list(range(len(w.parts)))
    slots = list(range(len(w.slots)))
    pool = []
    for _ in range(n_random):
        rng.shuffle(parts); rng.shuffle(slots)
        up, us, seq = set(), set(), []
        for pi, si in zip(parts, slots):
            if pi in up or si in us:
                continue
            up.add(pi); us.add(si)
            seq.append((pi, si))
            if len(seq) >= S:
                break
        if seq: pool.append(seq)
    for _ in range(n_heur):
        # 启发式：每步在"当前可放"里按 exp 贡献挑
        seq, up, us = [], set(), set()
        for _s in range(S):
            cands = [(pi, si) for pi in range(len(w.parts)) for si in range(len(w.slots))
                     if pi not in up and si not in us]
            if not cands: break
            pi, si = max(cands, key=lambda x: (contrib(w, x), rng.random()))
            up.add(pi); us.add(si)
            seq.append((pi, si))
        if seq: pool.append(seq)
    uniq, seen = [], set()
    for pl in pool:
        k = tuple(pl)
        if k not in seen:
            seen.add(k); uniq.append(pl)
    return uniq

A = B = 0.0
sizes = []
for sd in range(12):
    w = world.World(n_part=N, n_slot=K, seed=sd, p_stale=0.55, q_correct=0.55)
    rng = random.Random(1000 + sd)
    pool = legal_pool(w, rng)
    sizes.append(len(pool))
    true = [LE.exec_plan(w, pl) for pl in pool]
    exps = [exp_score(w, pl) for pl in pool]
    i = int(np.argmax(exps)); j = int(np.argmax(true))
    A += true[i]; B += true[j]
print("新池（随机合法 + 启发式，共 %d 个/实例）上：Bayes 保真度 %.0f%%" % (sum(sizes)/len(sizes), 100 * A / B))
print("实例明细池大小:", sizes)