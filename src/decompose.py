"""拆开 42% 缺口：argmin 方案 vs 池内最优方案，差在哪儿。"""
import copy, random
import learn_energy as LE, risk_energy as R, world


def feats5(w, acts, a):
    pi, si, v, t, stale = acts[a]
    p, s = w.parts[pi], w.slots[si]
    return [1.0, p.value, p.value * (1.0 if p.kind == s.belief else 0.0),
            (1.0 if s.stale else 0.0), p.value * (1.0 if s.stale else 0.0)]


LE.feats = feats5
N, K, S = 40, 12, 6
data = []
for sd in range(12):
    w = world.World(n_part=N, n_slot=K, seed=sd, p_stale=0.55, q_correct=0.55)
    acts = LE.actions(w)
    sk = R.same_kind_pairs(w, acts)
    pool, _ = LE.candidates(w, S, random.Random(1000 + sd), reads=40, sweeps=600)
    seen = set(tuple(x) for x in pool)
    for e in R.enrich(w, acts, S):
        if tuple(e) not in seen:
            seen.add(tuple(e)); pool.append(e)
    zs = [LE.zvec(pl, acts, S) for pl in pool]
    true = [LE.exec_plan(w, pl) for pl in pool]
    data.append(dict(w=w, acts=acts, sk=sk, pool=pool,
                     F=[LE.feats(w, acts, a) for a in range(len(acts))],
                     zs=zs, true=true,
                     pairs=[(i, j) for i in range(len(pool)) for j in range(len(pool))
                            if true[i] > true[j] + 1e-9]))
p = R.train(data, epochs=40)
wv, uv, g = p[:5], p[5:7], p[7]
print("w=", [round(x, 3) for x in wv], "g=", round(g, 3))


def stats(w, pl):
    g2 = copy.deepcopy(w)
    for pi, si in pl:
        g2.apply(pi, si)
    placed = sum(1 for q in g2.parts if q.state == "placed")
    return placed, g2.spoiled, len(pl)


agg = {"argmin": [0, 0, 0], "best": [0, 0, 0]}
for d in data:
    es = [R.energy(z, wv, uv, g, d["F"], d["acts"], S, d["sk"]) for z in d["zs"]]
    i = min(range(len(es)), key=lambda k: es[k])
    j = max(range(len(d["true"])), key=lambda k: d["true"][k])
    for name, idx in (("argmin", i), ("best", j)):
        pl = d["pool"][idx]
        st = stats(d["w"], pl)
        agg[name][0] += st[0]; agg[name][1] += st[1]; agg[name][2] += st[2]
for k, v in agg.items():
    print(k, "平均放置 %.2f 报废 %.2f 步数 %.2f" % (v[0] / 12, v[1] / 12, v[2] / 12))