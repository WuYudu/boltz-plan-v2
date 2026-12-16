"""方向 3：换任务族——不确定性来源从"槽位过期"换成"抓取失败"。

场景：槽位类别完全已知（没有 stale），每个零件的抓取失败率 f_p 由其表面属性决定且可观测。
执行时按 f_p 掷骰：失败则报废（object spoiled），成功则按类别匹配记分。
检验：同样的"贝叶斯期望 vs 事后最优"保真度上限现象是否复现。
"""
import copy, random, numpy as np
import world as W

class WorldFail(W.World):
    def __init__(self, n_part=40, n_slot=12, seed=0, p_fail_hi=0.35):
        super().__init__(n_part=n_part, n_slot=n_slot, seed=seed, p_stale=0.0, q_correct=1.0)
        rng = random.Random(seed * 7919 + 11)
        self.fail = [p_fail_hi if rng.random() < 0.5 else 0.10 for _ in range(n_part)]
    def apply(self, pi, si):
        p = self.parts[pi]; s = self.slots[si]
        if p.state != "bin" or s.filled or s.spoiled:
            return "invalid"
        self.actions += 1
        self.clock += W.T_ACTION
        if p.tool != self.tool:
            self.clock += W.T_TOOL; self.tool = p.tool
        if random.Random(self.seed_roll + pi * 13 + si).random() < self.fail[pi]:
            s.spoiled = True; p.state = "wasted"; self.spoiled += 1; return "spoiled"
        if p.kind == s.kind:
            s.filled = True; p.state = "placed"; self.placed.append(pi)
            self.done[p.kind] = self.done.get(p.kind, 0) + 1; return "ok"
        s.spoiled = True; p.state = "wasted"; self.spoiled += 1; return "spoiled"

def contrib_fail(w, step_pair):
    pi, si = step_pair
    p, s = w.parts[pi], w.slots[si]
    f = w.fail[pi]
    if p.kind != s.belief:
        return -0.60
    return (1.0 - f) * 0.10 - f * 0.60

def exp_score(w, pl):
    return sum(contrib_fail(w, a) for a in pl)

def pool(w, rng, n=60):
    parts = list(range(len(w.parts))); slots = list(range(len(w.slots)))
    out, seen = [], set()
    for _ in range(n):
        rng.shuffle(parts); rng.shuffle(slots)
        up, us, seq = set(), set(), []
        for pi, si in zip(parts, slots):
            if pi in up or si in us: continue
            up.add(pi); us.add(si); seq.append((pi, si))
            if len(seq) >= 6: break
        if seq and tuple(seq) not in seen:
            seen.add(tuple(seq)); out.append(seq)
    return out

A = B = 0.0
for sd in range(12):
    w = WorldFail(seed=sd)
    rng = random.Random(1000 + sd)
    pl = pool(w, rng)
    # 对每个方案跑 50 次取期望真分（抓取失败是随机的）
    def true_mean(plan):
        vals = []
        for t in range(50):
            g = copy.deepcopy(w); g.seed_roll = t * 100000 + 7
            for pi, si in plan: g.apply(pi, si)
            vals.append(g.score())
        return sum(vals) / len(vals)
    true = [true_mean(p) for p in pl]
    exps = [exp_score(w, p) for p in pl]
    i = int(np.argmax(exps)); j = int(np.argmax(true))
    A += true[i]; B += true[j]
print("抓取失败新任务族：Bayes 保真度 %.0f%%（oracle 均分 %.3f）" % (100 * A / B, B / 12))