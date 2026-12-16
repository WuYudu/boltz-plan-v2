import random
import learn_energy as LE
import risk_energy as R
import world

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
        cnt = [sum(1 for a, b in sk for s in range(S) for u in range(s + 1, S)
                   if z.get((a, s)) and z.get((b, u))) for z in zs]
        out.append(dict(w=w, acts=acts, sk=sk, F=[LE.feats(w, acts, a) for a in range(len(acts))],
                        zs=zs, true=true, cnt=cnt,
                        pairs=[(i, j) for i in range(len(pool)) for j in range(len(pool))
                               if true[i] > true[j] + 1e-9]))
    return out


print("配置：%d 零件 / %d 槽 / S=%d" % (N, K, S))
w0 = world.World(n_part=N, n_slot=K, seed=0, p_stale=0.55, q_correct=0.55)
a0 = LE.actions(w0)
q0, _ = R.qdict(w0, a0, S, [0.2, 0.46, -0.52, 0.2, -0.97], [-0.04, -0.18], 0.0, R.same_kind_pairs(w0, a0))
print("可行动作 %d，逻辑变量 %d，QUBO 非零项 %d（含对角）" % (len(a0), len(a0) * S, len(q0)))
print()
print("%-8s %-9s %-9s %-9s %-8s %-9s" % ("p_stale", "相关", "argmin真分", "池内最优", "学到 g", "保真度"))
for p_stale in (0.55, 0.25, 0.05):
    data = data_for(p_stale)
    allc = [c for d in data for c in d["cnt"]]
    allt = [t for d in data for t in d["true"]]
    mc, mt = sum(allc) / len(allc), sum(allt) / len(allt)
    num = sum((c - mc) * (t - mt) for c, t in zip(allc, allt))
    den = (sum((c - mc) ** 2 for c in allc) * sum((t - mt) ** 2 for t in allt)) ** 0.5 + 1e-12
    p = R.train(data, epochs=40)
    wv, uv, g = p[:5], p[5:7], p[7]
    sa, sb = [], []
    for d in data:
        es = [R.energy(z, wv, uv, g, d["F"], d["acts"], S, d["sk"]) for z in d["zs"]]
        i = min(range(len(es)), key=lambda k: es[k])
        sa.append(d["true"][i])
        sb.append(max(d["true"]))
    A, B = sum(sa) / len(sa), sum(sb) / len(sb)
    print("%-8.2f %+9.3f %9.3f %9.3f %8.3f %8.0f%%"
          % (p_stale, num / den, A, B, g, 100 * A / B if B > 0 else 0))