import random
import learn_energy as LE
import risk_energy as R
import world

S = 4

def data_for(p_stale, seeds=range(20)):
    out = []
    for sd in seeds:
        w = world.World(n_part=12, n_slot=8, seed=sd, p_stale=p_stale, q_correct=0.55)
        acts = LE.actions(w)
        sk = R.same_kind_pairs(w, acts)
        pool, _ = LE.candidates(w, S, random.Random(1000 + sd))
        seen = set(tuple(x) for x in pool)
        for e in R.enrich(w, acts, S):
            if tuple(e) not in seen:
                seen.add(tuple(e))
                pool.append(e)
        zs = [LE.zvec(pl, acts, S) for pl in pool]
        true = [LE.exec_plan(w, pl) for pl in pool]
        cnt = [sum(1 for a, b in sk for s in range(S) for u in range(s + 1, S) if z.get((a, s)) and z.get((b, u))) for z in zs]
        out.append(dict(w=w, acts=acts, sk=sk, F=[LE.feats(w, acts, a) for a in range(len(acts))],
                        zs=zs, true=true, cnt=cnt,
                        pairs=[(i, j) for i in range(len(pool)) for j in range(len(pool))
                               if true[i] > true[j] + 1e-9]))
    return out

for p_stale in (0.55, 0.25, 0.05):
    data = data_for(p_stale)
    allc = [c for d in data for c in d["cnt"]]
    allt = [t for d in data for t in d["true"]]
    mc = sum(allc) / len(allc)
    mt = sum(allt) / len(allt)
    num = sum((c - mc) * (t - mt) for c, t in zip(allc, allt))
    den = (sum((c - mc) ** 2 for c in allc) * sum((t - mt) ** 2 for t in allt)) ** 0.5 + 1e-12
    hi = [t for c, t in zip(allc, allt) if c >= 2]
    lo = [t for c, t in zip(allc, allt) if c == 0]
    print("p_stale=%.2f  同类对数与真分相关 %+.3f  | 对数>=2 平均真分 %.3f (n=%d)  对数=0 %.3f (n=%d)"
          % (p_stale, num / den, sum(hi) / max(1, len(hi)), len(hi), sum(lo) / max(1, len(lo)), len(lo)))
    p = R.train(data, epochs=40)
    wv, uv, g = p[:5], p[5:7], p[7]
    sa, sb = [], []
    for d in data:
        es = [R.energy(z, wv, uv, g, d["F"], d["acts"], S, d["sk"]) for z in d["zs"]]
        i = min(range(len(es)), key=lambda k: es[k])
        sa.append(d["true"][i])
        sb.append(max(d["true"]))
    print("              学到 g=%.3f   argmin 真分 %.3f  池内最优 %.3f"
          % (g, sum(sa) / len(sa), sum(sb) / len(sb)))