"""带位置相关特征的学习能量（v3）。

φ 里除组完成度/陈旧度/工具外，还加了两项只在特定位置有意义的特征：
- sw0  : 只在计划第 0 步计"从当前工具切走"
- early: 只在计划前 h 步计"陈旧"（先执行、观察之前的那几步）
训练标签用"执行计划前 h 步 + 观察 + greedy_tool 续跑"的闭环得分。
"""
import copy
import math
import random

import dimod
import dwave.samplers as ds

import backend
import world

LAM = 3.0
D = 11


def actions(w):
    out = []
    for pi, si, v, t, stale, ok in backend._pairs(w):
        if ok:
            out.append((pi, si, v, t, stale))
    return out


def feats(w, acts, a, s, h):
    pi, si, v, t, stale = acts[a]
    p, sl = w.parts[pi], w.slots[si]
    fit = 1.0 if p.kind == sl.belief else 0.0
    st = 1.0 if sl.stale else 0.0
    rem = w.groups[p.kind] - w.done.get(p.kind, 0)
    close = 1.0 if rem <= 1 else 0.0
    share = fit / max(1, rem)
    sw0 = 1.0 if (s == 0 and t != w.tool) else 0.0
    early = st if s < h else 0.0
    return [1.0, p.value, p.value * fit, fit, p.value * st, st, close,
            sw0, rem / 4.0, share * (1.0 - 0.45 * st), early]


def psi(acts, a, b):
    return [1.0 if acts[a][3] != acts[b][3] else 0.0,
            1.0 if acts[a][3] == acts[b][3] else 0.0]


def qdict(w, acts, S, wv, uv, h=2):
    A = len(acts)
    q = {}
    F = [[feats(w, acts, a, s, h) for a in range(A)] for s in range(S)]

    def add(i, j, v):
        if i > j:
            i, j = j, i
        q[(i, j)] = q.get((i, j), 0.0) + v

    for s in range(S):
        for a in range(A):
            sc = sum(x * y for x, y in zip(wv, F[s][a]))
            add(a * S + s, a * S + s, -sc)
    for a in range(A):
        for s in range(S):
            for t in range(s + 1, S):
                add(a * S + s, a * S + t, LAM)
    for s in range(S):
        for a in range(A):
            for b in range(a + 1, A):
                if acts[a][0] == acts[b][0] or acts[a][1] == acts[b][1]:
                    add(a * S + s, b * S + s, LAM)
                else:
                    add(a * S + s, b * S + s, 2.0 * LAM)
    for s in range(S - 1):
        for a in range(A):
            for b in range(A):
                p = psi(acts, a, b)
                v = uv[0] * p[0] + uv[1] * p[1]
                if v:
                    add(a * S + s, b * S + s + 1, v)
    return q, F


def zvec(plan, acts, S):
    idx = {(a[0], a[1]): i for i, a in enumerate(acts)}
    z = {}
    for s, (pi, si) in enumerate(plan[:S]):
        a = idx.get((pi, si))
        if a is not None:
            z[(a, s)] = 1
    return z


def energy(z, wv, uv, F, acts, S):
    e = 0.0
    for (a, s) in z:
        e -= sum(x * y for x, y in zip(wv, F[s][a]))
    for (a, s) in z:
        for (b, t) in z:
            if t == s + 1:
                p = psi(acts, a, b)
                e += uv[0] * p[0] + uv[1] * p[1]
    return e


def decode(sample, acts, S):
    used_p, used_s, seq = set(), set(), []
    for s in range(S):
        for a in range(len(acts)):
            if not sample.get(a * S + s, 0):
                continue
            pi, si = acts[a][0], acts[a][1]
            if pi in used_p or si in used_s:
                continue
            used_p.add(pi)
            used_s.add(si)
            seq.append((pi, si))
    return seq


def solve(w, acts, S, wv, uv, reads=80, sweeps=900, seed=0, h=2):
    q, F = qdict(w, acts, S, wv, uv, h)
    bqm = dimod.BinaryQuadraticModel.from_qubo(q)
    ss = ds.SimulatedAnnealingSampler().sample(bqm, num_reads=reads,
                                               num_sweeps=sweeps, seed=seed)
    best, bv = [], 1e18
    for sample, _e in ss.data(["sample", "energy"]):
        seq = decode(sample, acts, S)
        if not seq:
            continue
        z = zvec(seq, acts, S)
        v = energy(z, wv, uv, F, acts, S)
        if v < bv:
            best, bv = seq, v
    return best


def rollout_label(st, plan, h=2, budget=18.0, seed=0, p_fix=0.55):
    """执行 plan 前 h 步，观察后交给 greedy_tool 续跑，返回最终得分。"""
    rng = random.Random(seed)
    g = copy.deepcopy(st)
    for i in range(min(h, len(plan))):
        if g.clock >= budget:
            break
        g.apply(*plan[i])
    if g.clock < budget:
        g.observe(rng, p_fix)
    gt = backend.GreedyTool()
    while g.clock < budget and g.actions < 40:
        pl = gt.plan(g, T=6, h=h)
        if not pl:
            g.observe(rng, p_fix)
            continue
        for j in range(min(h, len(pl))):
            if g.clock >= budget:
                break
            g.apply(*pl[j])
        g.observe(rng, p_fix)
    return g.score()


def candidates(st, S, rng):
    """便宜的计划候选池：贪心、打乱、随机。"""
    acts = actions(st)
    if not acts:
        return [], acts
    pos = {a: (acts[a][0], acts[a][1]) for a in range(len(acts))}
    pool = []

    def greedy_plan():
        gt = backend.GreedyTool()
        pl = gt.plan(st, T=S)
        return pl

    gp = greedy_plan()
    if gp:
        pool.append(gp[:S])
        for _ in range(3):
            q = list(gp)
            rng.shuffle(q)
            pool.append(q[:max(1, len(q) - rng.randint(0, 1))])
    for _ in range(6):
        idx = list(range(len(acts)))
        rng.shuffle(idx)
        seq, up, us = [], set(), set()
        for a in idx:
            pi, si = pos[a]
            if pi in up or si in us:
                continue
            up.add(pi)
            us.add(si)
            seq.append((pi, si))
            if len(seq) >= S:
                break
        if seq:
            pool.append(seq)
    uniq, seen = [], set()
    for pl in pool:
        key = tuple(pl)
        if key and key not in seen:
            seen.add(key)
            uniq.append(pl)
    return uniq, acts


def make_data(seeds, S=4, h=2, p_grid=(0.2, 0.4, 0.55, 0.75),
              q_grid=(0.4, 0.55, 0.7, 0.85)):
    data = []
    for k, sd in enumerate(seeds):
        p_stale = p_grid[k % len(p_grid)]
        q_correct = q_grid[(k // len(p_grid)) % len(q_grid)]
        rng = random.Random(1000 + sd)
        w = world.World(n_part=12, n_slot=12, seed=sd,
                        p_stale=p_stale, q_correct=q_correct)
        states = [copy.deepcopy(w)]
        g = copy.deepcopy(w)
        pol = backend.GreedyTool()
        for step in range(6):
            pl = pol.plan(g, T=4)
            if not pl:
                break
            g.apply(*pl[0])
            if step % 2 == 1:
                g.observe(rng, 0.55)
            states.append(copy.deepcopy(g))
        for st in states:
            pool, acts = candidates(st, S, rng)
            if len(pool) < 3:
                continue
            F = [[feats(st, acts, a, s, h) for a in range(len(acts))]
                 for s in range(S)]
            true = [rollout_label(st, pl, h) for pl in pool]
            pairs = [(i, j) for i in range(len(pool)) for j in range(len(pool))
                     if true[i] > true[j] + 1e-9]
            if not pairs:
                continue
            data.append(dict(acts=acts, F=F, S=S,
                             zs=[zvec(pl, acts, S) for pl in pool],
                             pairs=pairs))
    return data


def softplus(x):
    return x if x > 30 else math.log1p(math.exp(x)) if x > -30 else math.exp(x)


INIT_W = [0.0, 1.0, 0.0, 0.0, 0.0, -0.30, 0.0, -0.20, 0.0, 0.0, 1.5]
INIT_U = [0.2, 0.0]


def train(seeds, S=4, h=2, epochs=40, lr=0.05, tau=0.35, l2=1e-3,
          verbose=True, data=None):
    if data is None:
        data = make_data(seeds, S, h)
    params = list(INIT_W) + list(INIT_U)
    m1 = [0.0] * len(params)
    m2 = [0.0] * len(params)
    b1, b2, eps = 0.9, 0.999, 1e-8
    step = 0
    for ep in range(epochs):
        gw = [0.0] * D
        gu = [0.0] * 2
        tot = 0.0
        npair = 0
        for d in data:
            wv, uv = params[:D], params[D:]
            F, acts, Sd, zs = d["F"], d["acts"], d["S"], d["zs"]
            es = [energy(z, wv, uv, F, acts, Sd) for z in zs]
            for i, j in d["pairs"]:
                x = (es[j] - es[i]) / tau
                tot += softplus(-x)
                npair += 1
                g = -(1.0 / (1.0 + math.exp(min(30.0, x)))) / tau
                zi, zj = zs[i], zs[j]
                for (a, s) in zj:
                    for k in range(D):
                        gw[k] += g * (-F[s][a][k])
                for (a, s) in zi:
                    for k in range(D):
                        gw[k] -= g * (-F[s][a][k])
                for (a, s) in zj:
                    for (b, t) in zj:
                        if t == s + 1:
                            p = psi(acts, a, b)
                            gu[0] += g * p[0]
                            gu[1] += g * p[1]
                for (a, s) in zi:
                    for (b, t) in zi:
                        if t == s + 1:
                            p = psi(acts, a, b)
                            gu[0] -= g * p[0]
                            gu[1] -= g * p[1]
        g = gw + gu
        g = [x / max(1, npair) for x in g]
        g = [x + l2 * params[i] for i, x in enumerate(g)]
        gn = math.sqrt(sum(x * x for x in g)) + 1e-12
        if gn > 5.0:
            g = [x * 5.0 / gn for x in g]
        step += 1
        for i in range(len(params)):
            m1[i] = b1 * m1[i] + (1 - b1) * g[i]
            m2[i] = b2 * m2[i] + (1 - b2) * g[i] * g[i]
            mh = m1[i] / (1 - b1 ** step)
            vh = m2[i] / (1 - b2 ** step)
            params[i] -= lr * mh / (math.sqrt(vh) + eps)
        if verbose and ep % 10 == 9:
            acc = tot_p = 0
            for d in data:
                wv, uv = params[:D], params[D:]
                es = [energy(z, wv, uv, d["F"], d["acts"], d["S"])
                      for z in d["zs"]]
                for i, j in d["pairs"]:
                    tot_p += 1
                    if es[i] < es[j]:
                        acc += 1
            print("ep %2d  loss %.4f  acc %.3f  w=%s u=%s"
                  % (ep + 1, tot / max(1, npair), acc / max(1, tot_p),
                     [round(x, 3) for x in params[:D]],
                     [round(x, 3) for x in params[D:]]))
    return params[:D], params[D:]


class LearnedPos(backend.Backend):
    name = "learned_pos"

    def __init__(self, wv, uv, S=4, reads=80, sweeps=900, seed=0):
        self.wv, self.uv, self.S = wv, uv, S
        self.reads, self.sweeps, self.seed = reads, sweeps, seed

    def plan(self, w, T=6, h=2):
        acts = actions(w)
        if not acts:
            return []
        return solve(w, acts, min(self.S, T), self.wv, self.uv,
                     self.reads, self.sweeps, self.seed, h)


if __name__ == "__main__":
    wv, uv = train(list(range(20)), S=4, h=2, epochs=40, verbose=True)
    print("W =", [round(x, 3) for x in wv], "U =", [round(x, 3) for x in uv])
