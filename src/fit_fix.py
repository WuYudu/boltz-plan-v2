"""减法实验：不动特征，直接改权重，看保真度回到多少。

learned 权重不变，只把 fit 项的符号/大小、stale 罚的校准值改一改，
在同一批 12 个实例上重算保真度。"""
import random
import learn_energy as LE, risk_energy as R, world


def feats5(w, acts, a):
    pi, si, v, t, stale = acts[a]
    p, s = w.parts[pi], w.slots[si]
    return [1.0, p.value, p.value * (1.0 if p.kind == s.belief else 0.0),
            (1.0 if s.stale else 0.0), p.value * (1.0 if s.stale else 0.0)]


LE.feats = feats5
N, K, S = 40, 12, 6


def build(p_stale):
    data = []
    for sd in range(12):
        w = world.World(n_part=N, n_slot=K, seed=sd, p_stale=p_stale, q_correct=0.55)
        acts = LE.actions(w)
        sk = R.same_kind_pairs(w, acts)
        pool, _ = LE.candidates(w, S, random.Random(1000 + sd), reads=40, sweeps=600)
        seen = set(tuple(x) for x in pool)
        for e in R.enrich(w, acts, S):
            if tuple(e) not in seen:
                seen.add(tuple(e)); pool.append(e)
        zs = [LE.zvec(pl, acts, S) for pl in pool]
        true = [LE.exec_plan(w, pl) for pl in pool]
        data.append(dict(w=w, acts=acts, sk=sk,
                         F=[LE.feats(w, acts, a) for a in range(len(acts))],
                         zs=zs, true=true))
    return data


def fid(data, wv, uv, g):
    A = B = 0.0
    for d in data:
        es = [R.energy(z, wv, uv, g, d["F"], d["acts"], S, d["sk"]) for z in d["zs"]]
        i = min(range(len(es)), key=lambda k: es[k])
        j = max(range(len(d["true"])), key=lambda k: d["true"][k])
        A += d["true"][i]; B += d["true"][j]
    return 100 * A / B, A / len(data), B / len(data)


learned = [0.087, 0.552, -0.409, -0.310, -0.191]
u0 = [-0.06, -0.07]
cands = [
    ("learned（基线）", learned, u0, -0.059),
    ("fit 置 0", [0.087, 0.552, 0.0, -0.310, -0.191], u0, -0.059),
    ("fit 置 +0.409", [0.087, 0.552, 0.409, -0.310, -0.191], u0, -0.059),
    ("fit 置 +0.409, g 置 0", [0.087, 0.552, 0.409, -0.310, -0.191], [0.0, 0.0], 0.0),
    ("手写校准 [0,1,0,-0.6,0]", [0.0, 1.0, 0.0, -0.6, 0.0], [0.0, 0.0], 0.0),
    ("手写校准 [0,1,+0.2,-0.6,0]", [0.0, 1.0, 0.2, -0.6, 0.0], [0.0, 0.0], 0.0),
    ("手写校准 [0,1,-0.2,-0.6,0]", [0.0, 1.0, -0.2, -0.6, 0.0], [0.0, 0.0], 0.0),
    ("手写 [0,1,0,0,0]（只认价值）", [0.0, 1.0, 0.0, 0.0, 0.0], [0.0, 0.0], 0.0),
]
for ps in (0.55, 0.25):
    data = build(ps)
    print("p_stale = %.2f" % ps)
    for name, wv, uv, g in cands:
        f, A, B = fid(data, wv, uv, g)
        print("  %-30s 保真度 %5.0f%%   argmin %.3f / 最优 %.3f" % (name, f, A, B))