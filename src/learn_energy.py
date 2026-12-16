"""M1：把 QUBO 的打分项交给数据学，约束项保持手设（可行性不变）。

编码与 seq.py 相同：变量 z[动作, 步]。
约束（每步一个动作、每个零件/槽位至多用一次）沿用固定罚 LAM；
只有"哪步放哪个"的打分项与换工具项由 listwise 目标学出来。
"""
import copy
import math
import random

import dimod
import dwave.samplers as ds

import backend
import seq
import sim
import world

LAM = 3.0


def actions(w):
    out = []
    for pi, si, v, t, stale, ok in backend._pairs(w):
        if ok:
            out.append((pi, si, v, t, stale))
    return out


def feats(w, acts, a):
    pi, si, v, t, stale = acts[a]
    p, s = w.parts[pi], w.slots[si]
    fit = 1.0 if p.kind == s.belief else 0.0
    st = 1.0 if s.stale else 0.0
    return [1.0, p.value, p.value * fit, fit, p.value * st]


def psi(acts, a, b):
    return [1.0 if acts[a][3] != acts[b][3] else 0.0,
            1.0 if acts[a][3] == acts[b][3] else 0.0]


def qdict(w, acts, S, wv, uv):
    A = len(acts)
    q = {}
    F = [feats(w, acts, a) for a in range(A)]

    def add(i, j, v):
        if i > j:
            i, j = j, i
        q[(i, j)] = q.get((i, j), 0.0) + v

    for a in range(A):
        sc = sum(x * y for x, y in zip(wv, F[a]))
        for s in range(S):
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
                v = uv[0] * psi(acts, a, b)[0] + uv[1] * psi(acts, a, b)[1]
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
        e -= sum(x * y for x, y in zip(wv, F[a]))
    for (a, s) in z:
        for (b, t) in z:
            if t == s + 1:
                e += uv[0] * psi(acts, a, b)[0] + uv[1] * psi(acts, a, b)[1]
    return e


def decode(sample, acts, S, wv):
    used_p, used_s, seq, tools = set(), set(), [], []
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
            tools.append(acts[a][3])
    return seq


def solve(w, acts, S, wv, uv, reads=80, sweeps=900, seed=0):
    q, F = qdict(w, acts, S, wv, uv)
    bqm = dimod.BinaryQuadraticModel.from_qubo(q)
    ss = ds.SimulatedAnnealingSampler().sample(bqm, num_reads=reads, num_sweeps=sweeps, seed=seed)
    best, bv = [], 1e18
    for sample, e in ss.data(["sample", "energy"]):
        seq = decode(sample, acts, S, wv)
        if not seq:
            continue
        z = zvec(seq, acts, S)
        v = energy(z, wv, uv, F, acts, S)
        if v < bv:
            best, bv = seq, v
    return best


def exec_plan(w, plan):
    g = copy.deepcopy(w)
    for pi, si in plan:
        g.apply(pi, si)
    return g.score()


def candidates(w, S, rng, reads=120, sweeps=1200):
    acts = actions(w)
    if not acts:
        return [], acts
    pool = []
    base = solve(w, acts, S, [0.0, 1.0, 0.0, 0.0, -0.5], [0.29, -0.06], reads=reads, sweeps=sweeps)
    if base:
        pool.append(base)
    for _ in range(6):
        pert = list(base)
        rng.shuffle(pert)
        pool.append(pert[:max(1, len(pert) - rng.randint(0, 2))])
    for _ in range(3):
        idx = list(range(len(acts)))
        rng.shuffle(idx)
        seq, up, us = [], set(), set()
        for a in idx:
            pi, si = acts[a][0], acts[a][1]
            if pi in up or si in us:
                continue
            up.add(pi)
            us.add(si)
            seq.append((pi, si))
            if len(seq) >= S:
                break
        pool.append(seq)
    uniq, seen = [], set()
    for pl in pool:
        key = tuple(pl)
        if key and key not in seen:
            seen.add(key)
            uniq.append(pl)
    return uniq, acts


def softplus(x):
    return x if x > 30 else math.log1p(math.exp(x)) if x > -30 else math.exp(x)


def make_data(seeds, S):
    data = []
    for sd in seeds:
        rng = random.Random(1000 + sd)
        w = world.World(n_part=12, n_slot=8, seed=sd, p_stale=0.55, q_correct=0.55)
        pool, acts = candidates(w, S, rng)
        if len(pool) < 3:
            continue
        F = [feats(w, acts, a) for a in range(len(acts))]
        true = [exec_plan(w, pl) for pl in pool]
        pairs = [(i, j) for i in range(len(pool)) for j in range(len(pool))
                 if true[i] > true[j] + 1e-9]
        data.append(dict(w=w, acts=acts, F=F, S=S,
                         zs=[zvec(pl, acts, S) for pl in pool], pairs=pairs))
    return data


def train(seeds, S=4, epochs=60, lr=0.05, tau=0.35, l2=1e-3, verbose=True):
    data = make_data(seeds, S)
    params = [0.0, 1.0, 0.0, 0.0, -0.5, 0.29, -0.06]
    m1 = [0.0] * len(params)
    m2 = [0.0] * len(params)
    b1, b2, eps = 0.9, 0.999, 1e-8
    step = 0
    for ep in range(epochs):
        gw = [0.0] * 5
        gu = [0.0] * 2
        tot = 0.0
        npair = 0
        for d in data:
            wv, uv = params[:5], params[5:]
            F, acts, Sd, zs = d["F"], d["acts"], d["S"], d["zs"]
            es = [energy(z, wv, uv, F, acts, Sd) for z in zs]
            for i, j in d["pairs"]:
                x = (es[j] - es[i]) / tau
                tot += softplus(-x)
                npair += 1
                g = -(1.0 / (1.0 + math.exp(min(30.0, x)))) / tau
                zi, zj = zs[i], zs[j]
                for (a, s) in zj:
                    for k in range(5):
                        gw[k] += g * (-F[a][k])
                for (a, s) in zi:
                    for k in range(5):
                        gw[k] -= g * (-F[a][k])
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
        if verbose and ep % 15 == 14:
            acc = 0
            tot_p = 0
            for d in data:
                wv, uv = params[:5], params[5:]
                es = [energy(z, wv, uv, d["F"], d["acts"], d["S"]) for z in d["zs"]]
                for i, j in d["pairs"]:
                    tot_p += 1
                    if es[i] < es[j]:
                        acc += 1
            print("ep %2d  loss/pair %.4f  rank-acc %.3f  w=%s u=%s"
                  % (ep + 1, tot / max(1, npair), acc / max(1, tot_p),
                     [round(x, 3) for x in params[:5]], [round(x, 3) for x in params[5:]]))
    return params[:5], params[5:]

class LearnedSeq(backend.Backend):
    name = "learned"

    def __init__(self, wv, uv, S=4, reads=80, sweeps=900, seed=0):
        self.wv, self.uv, self.S, self.reads, self.sweeps, self.seed = wv, uv, S, reads, sweeps, seed

    def plan(self, w, T=6, h=2):
        acts = actions(w)
        if not acts:
            return []
        return solve(w, acts, min(self.S, T), self.wv, self.uv, self.reads, self.sweeps, self.seed)


def main():
    print("训练集 20 个实例 …")
    wv, uv = train(seeds=list(range(20)), S=4, epochs=60)
    print("学到的打分权重 w =", [round(x, 3) for x in wv], " 工具项 u =", [round(x, 3) for x in uv])
    print()
    print("%-8s %-14s %8s %8s %8s" % ("h", "backend", "score", "spoiled", "placed"))
    for h in (1, 2, 3):
        for name in ("greedy_safe", "seq", "learned"):
            sc, sp, pl = [], [], []
            for sd in range(100, 110):
                w = world.World(n_part=12, n_slot=8, seed=sd, p_stale=0.55, q_correct=0.55)
                if name == "learned":
                    b = LearnedSeq(wv, uv)
                elif name == "seq":
                    b = seq.SeqAnneal()
                else:
                    b = backend.make(name)
                r = sim.episode(w, b, h=h, budget_s=18.0, seed=500 + sd)
                sc.append(r["score"])
                sp.append(r["spoiled"])
                pl.append(r["placed"])
            print("%-8d %-14s %8.2f %8.2f %8.2f"
                  % (h, name, sum(sc) / len(sc), sum(sp) / len(sp), sum(pl) / len(pl)))


if __name__ == "__main__":
    main()