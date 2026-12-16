"""步级报废风险项：把第 4 个特征从 fit 换成 stale。

score(a) = w·[1, value, value·fit, stale, value·stale]
其中 stale 项就是"这步必炸"的固定损失（W_SPOIL），value·stale 是连带损失。
参数仍是 5+2+1 个，不增加规模，只换特征。
"""
import random
import learn_energy as LE
import risk_energy as R
import world

_orig = LE.feats


def feats5(w, acts, a):
    pi, si, v, t, stale = acts[a]
    p, s = w.parts[pi], w.slots[si]
    fit = 1.0 if p.kind == s.belief else 0.0
    st = 1.0 if s.stale else 0.0
    return [1.0, p.value, p.value * fit, st, p.value * st]


LE.feats = feats5

N, K, S = 40, 12, 6
SEEDS = list(range(12))


def data_for(p_stale):
    out = []
    for sd in SEEDS:
        w = world.World(n_part=N, n_slot=K, seed=sd, p_stale=p_stale, q_correct=0.55)
        acts = LE.actions(w)
        sk = R.same_kind_pairs(w, acts)
        pool, _ = LE.candidates(w, S, random.Random(1000 + sd), reads=40, sweeps=600)
        seen = set(tuple(x) for x in pool)
        for e in R.enrich(w, acts, S):
            if tuple(e) not in seen:
                seen.add(tuple(e))
                pool.append(e)
        zs = [LE.zvec(pl, acts, S) for pl in pool]
        true = [LE.exec_plan(w, pl) for pl in pool]
        out.append(dict(w=w, acts=acts, sk=sk, F=[LE.feats(w, acts, a) for a in range(len(acts))],
                        zs=zs, true=true,
                        pairs=[(i, j) for i in range(len(pool)) for j in range(len(pool))
                               if true[i] > true[j] + 1e-9]))
    return out


print("配置 %d/%d/S=%d，特征已换成含 stale 项的版本" % (N, K, S))
print("%-8s %-9s %-9s %-9s %-8s" % ("p_stale", "argmin真分", "池内最优", "保真度", "学到 w[3]"))
for p_stale in (0.55, 0.25):
    data = data_for(p_stale)
    p = R.train(data, epochs=40)
    wv, uv, g = p[:5], p[5:7], p[7]
    sa, sb = [], []
    for d in data:
        es = [R.energy(z, wv, uv, g, d["F"], d["acts"], S, d["sk"]) for z in d["zs"]]
        i = min(range(len(es)), key=lambda k: es[k])
        sa.append(d["true"][i])
        sb.append(max(d["true"]))
    A, B = sum(sa) / len(sa), sum(sb) / len(sb)
    print("%-8.2f %9.3f %9.3f %8.0f%% %8.3f" % (p_stale, A, B, 100 * A / B, wv[3]))