"""把"同类凑齐"奖励关掉，看剩余失真是不是全由它引起。

如果 W_GROUP=0 时保真度回到接近 100%，说明那 42% 确实来自组的联合失效，
辅助自旋就是对的靶子；如果不是，缺口在"槽位/步数被永久占掉"。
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


def run(p_stale, w_group, seeds=range(12)):
    world.W_GROUP = w_group
    data = []
    for sd in seeds:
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
        data.append(dict(w=w, acts=acts, sk=sk, F=[LE.feats(w, acts, a) for a in range(len(acts))],
                         zs=zs, true=true,
                         pairs=[(i, j) for i in range(len(pool)) for j in range(len(pool))
                                if true[i] > true[j] + 1e-9]))
    p = R.train(data, epochs=40)
    wv, uv, g = p[:5], p[5:7], p[7]
    sa, sb = [], []
    for d in data:
        es = [R.energy(z, wv, uv, g, d["F"], d["acts"], S, d["sk"]) for z in d["zs"]]
        i = min(range(len(es)), key=lambda k: es[k])
        sa.append(d["true"][i])
        sb.append(max(d["true"]))
    A, B = sum(sa) / len(sa), sum(sb) / len(sb)
    return A, B, (100 * A / B if B > 0 else 0), g


print("%-10s %-10s %-9s %-9s %-8s %-8s" % ("p_stale", "W_GROUP", "argmin真分", "池内最优", "保真度", "学到 g"))
for ps in (0.55, 0.25):
    for wg in (0.90, 0.00):
        A, B, fid, g = run(ps, wg)
        print("%-10.2f %-10.2f %9.3f %9.3f %7.0f%% %8.3f" % (ps, wg, A, B, fid, g))