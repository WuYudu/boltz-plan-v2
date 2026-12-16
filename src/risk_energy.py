"""把"同类组队奖励"写成二次项，并让它的系数自己从数据里学出来。

原来五个线性特征里没有 world.score() 的 W_GROUP（某类零件全部放完才给 0.9），
所以规划器看不见"凑齐"这回事。这里加一个同类动作对奖励项 −g（g 可学），
用同一套成对 logistic 训练，然后看 argmin 是否更接近真实最优。
"""
import math
import random

import learn_energy as LE
import sim
import world

S = 4
SEEDS = list(range(200, 220))
TAU = 0.35
L2 = 1e-3


def same_kind_pairs(w, acts):
    return [(a, b) for a in range(len(acts)) for b in range(a + 1, len(acts))
            if acts[a][0] != acts[b][0] and acts[a][1] != acts[b][1]
            and w.parts[acts[a][0]].kind == w.parts[acts[b][0]].kind]


def qdict(w, acts, Sd, wv, uv, g, sk):
    A = len(acts)
    q = {}
    F = [LE.feats(w, acts, a) for a in range(A)]

    def add(i, j, v):
        if i > j:
            i, j = j, i
        q[(i, j)] = q.get((i, j), 0.0) + v

    for a in range(A):
        sc = sum(x * y for x, y in zip(wv, F[a]))
        for s in range(Sd):
            add(a * Sd + s, a * Sd + s, -sc)
    for a in range(A):
        for s in range(Sd):
            for t in range(s + 1, Sd):
                add(a * Sd + s, a * Sd + t, LE.LAM)
    for s in range(Sd):
        for a in range(A):
            for b in range(a + 1, A):
                if acts[a][0] == acts[b][0] or acts[a][1] == acts[b][1]:
                    add(a * Sd + s, b * Sd + s, LE.LAM)
                else:
                    add(a * Sd + s, b * Sd + s, 2.0 * LE.LAM)
    for s in range(Sd - 1):
        for a in range(A):
            for b in range(A):
                v = uv[0] * LE.psi(acts, a, b)[0] + uv[1] * LE.psi(acts, a, b)[1]
                if v:
                    add(a * Sd + s, b * Sd + s + 1, v)
    if g:
        for s in range(Sd):
            for t in range(s + 1, Sd):
                for a, b in sk:
                    add(a * Sd + s, b * Sd + t, -g)
    return q, F


def energy(z, wv, uv, g, F, acts, Sd, sk):
    e = 0.0
    for (a, s) in z:
        e -= sum(x * y for x, y in zip(wv, F[a]))
    for (a, s) in z:
        for (b, t) in z:
            if t == s + 1:
                e += uv[0] * LE.psi(acts, a, b)[0] + uv[1] * LE.psi(acts, a, b)[1]
    if g:
        e -= g * sum(1 for a, b in sk for s in range(Sd) for t in range(s + 1, Sd)
                     if z.get((a, s)) and z.get((b, t)))
    return e


def enrich(w, acts, Sd):
    """补两类候选：按类聚齐、每类只抓一个。让"同类对数"这一维有变化。"""
    out = []
    by_kind = {}
    for pi, si, v, t, st in acts:
        by_kind.setdefault(w.parts[pi].kind, []).append((v, pi, si))
    for k, lst in by_kind.items():
        lst.sort(reverse=True)
        up, us, pl = set(), set(), []
        for v, pi, si in lst:
            if pi in up or si in us:
                continue
            up.add(pi)
            us.add(si)
            pl.append((pi, si))
            if len(pl) >= Sd:
                break
        if pl:
            out.append(pl)
    up, us, pl = set(), set(), []
    for k, lst in by_kind.items():
        for v, pi, si in lst:
            if pi in up or si in us:
                continue
            up.add(pi)
            us.add(si)
            pl.append((pi, si))
            break
    if pl:
        out.append(pl)
    return out


def softplus(x):
    return x if x > 30 else (math.log1p(math.exp(x)) if x > -30 else math.exp(x))


def make_data(seeds):
    data = []
    for sd in seeds:
        w = world.World(n_part=12, n_slot=8, seed=sd, p_stale=0.55, q_correct=0.55)
        acts = LE.actions(w)
        pool, _ = LE.candidates(w, S, random.Random(1000 + sd))
        seen = set(tuple(x) for x in pool)
        for extra in enrich(w, acts, S):
            if tuple(extra) not in seen:
                seen.add(tuple(extra))
                pool.append(extra)
        true = [LE.exec_plan(w, pl) for pl in pool]
        data.append(dict(w=w, acts=acts, sk=same_kind_pairs(w, acts), F=[LE.feats(w, acts, a) for a in range(len(acts))],
                         zs=[LE.zvec(pl, acts, S) for pl in pool], true=true,
                         pairs=[(i, j) for i in range(len(pool)) for j in range(len(pool))
                                if true[i] > true[j] + 1e-9]))
    return data


def train(data, epochs=60, lr=0.05):
    p = [0.202, 0.459, -0.519, 0.202, -0.967, -0.041, -0.178, 0.0]
    m1 = [0.0] * len(p)
    m2 = [0.0] * len(p)
    step = 0
    for ep in range(epochs):
        g = [0.0] * len(p)
        n = 0
        for d in data:
            wv, uv, gg = p[:5], p[5:7], p[7]
            zs, F, acts, sk = d["zs"], d["F"], d["acts"], d["sk"]
            es = [energy(z, wv, uv, gg, F, acts, S, sk) for z in zs]
            for i, j in d["pairs"]:
                x = (es[j] - es[i]) / TAU
                c = -(1.0 / (1.0 + math.exp(min(30.0, x)))) / TAU
                n += 1
                for (a, s) in zs[j]:
                    for k in range(5):
                        g[k] += c * (-F[a][k])
                for (a, s) in zs[i]:
                    for k in range(5):
                        g[k] -= c * (-F[a][k])
                dz = 0.0
                for (a, s) in zs[j]:
                    for (b, t) in zs[j]:
                        if t == s + 1:
                            ps = LE.psi(acts, a, b)
                            g[5] += c * ps[0]
                            g[6] += c * ps[1]
                for (a, s) in zs[i]:
                    for (b, t) in zs[i]:
                        if t == s + 1:
                            ps = LE.psi(acts, a, b)
                            g[5] -= c * ps[0]
                            g[6] -= c * ps[1]
                cj = sum(1 for a, b in sk for s in range(S) for t in range(s + 1, S)
                         if zs[j].get((a, s)) and zs[j].get((b, t)))
                ci = sum(1 for a, b in sk for s in range(S) for t in range(s + 1, S)
                         if zs[i].get((a, s)) and zs[i].get((b, t)))
                dz += c * (ci - cj)
                g[7] += dz
        g = [x / max(1, n) + L2 * p[i] for i, x in enumerate(g)]
        gn = math.sqrt(sum(x * x for x in g)) + 1e-12
        if gn > 5.0:
            g = [x * 5.0 / gn for x in g]
        step += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for i in range(len(p)):
            m1[i] = b1 * m1[i] + (1 - b1) * g[i]
            m2[i] = b2 * m2[i] + (1 - b2) * g[i] * g[i]
            p[i] -= lr * (m1[i] / (1 - b1 ** step)) / (math.sqrt(m2[i] / (1 - b2 ** step)) + eps)
        if ep % 20 == 19:
            print("ep %2d  w=%s u=%s g=%.3f" % (ep + 1, [round(x, 2) for x in p[:5]],
                                                [round(x, 2) for x in p[5:7]], p[7]))
    return p


def main():
    print("训练 20 个实例（含同类组队二次项）…")
    data = make_data(list(range(20)))
    p = train(data)
    wv, uv, g = p[:5], p[5:7], p[7]
    print()
    print("学到的 g（同类对奖励）= %.3f" % g)
    print("%-10s %12s %12s" % ("系数", "argmin 真分", "池内最优"))
    for tag, gi in (("不含组队项", 0.0), ("含组队项", g)):
        sa, sb = [], []
        for d in data:
            es = [energy(z, wv, uv, gi, d["F"], d["acts"], S, d["sk"]) for z in d["zs"]]
            i = min(range(len(es)), key=lambda k: es[k])
            sa.append(d["true"][i])
            sb.append(max(d["true"]))
        print("%-10s %12.3f %12.3f" % (tag, sum(sa) / len(sa), sum(sb) / len(sb)))

    class Risk(LE.LearnedSeq):
        name = "learned+group"

        def plan(self, w, T=6, h=2):
            acts = LE.actions(w)
            if not acts:
                return []
            skk = same_kind_pairs(w, acts)
            q, _ = qdict(w, acts, min(self.S, T), self.wv, self.uv, gi, skk)
            import dimod
            import dwave.samplers as ds
            bqm = dimod.BinaryQuadraticModel.from_qubo(q)
            ss = ds.SimulatedAnnealingSampler().sample(bqm, num_reads=self.reads,
                                                      num_sweeps=self.sweeps, seed=self.seed)
            best, bv = [], 1e18
            F = [LE.feats(w, acts, a) for a in range(len(acts))]
            for sample, e in ss.data(["sample", "energy"]):
                sq = LE.decode(sample, acts, min(self.S, T), self.wv)
                if not sq:
                    continue
                z = LE.zvec(sq, acts, min(self.S, T))
                v = energy(z, wv, uv, gi, F, acts, min(self.S, T), skk)
                if v < bv:
                    best, bv = sq, v
            return best

    gi = g
    print()
    print("%-6s %-16s %8s %8s" % ("h", "backend", "score", "spoiled"))
    for h in (1, 2, 3):
        for name in ("greedy_safe", "learned", "learned+group"):
            sc, sp = [], []
            for sd in range(100, 110):
                w = world.World(n_part=12, n_slot=8, seed=sd, p_stale=0.55, q_correct=0.55)
                if name == "learned":
                    b = LE.LearnedSeq(wv, uv)
                elif name == "learned+group":
                    b = Risk(wv, uv)
                else:
                    import backend
                    b = backend.make(name)
                r = sim.episode(w, b, h=h, budget_s=18.0, seed=500 + sd)
                sc.append(r["score"])
                sp.append(r["spoiled"])
            print("%-6d %-16s %8.2f %8.2f" % (h, name, sum(sc) / len(sc), sum(sp) / len(sp)))


if __name__ == "__main__":
    main()