"""wcap 一维扫描：固定其余权重，分别看训练 loss 与保真度随 wcap 的变化。
若 loss 的最低点不在保真度高的区间，问题在目标函数而不在优化器。"""
import math, random
import learn_energy as LE, risk_energy as R, world

N, K, S = 40, 6, 6
TAU = 0.35
LE.feats = lambda w, acts, a: [1.0, w.parts[acts[a][0]].value,
                              1.0 if w.slots[acts[a][1]].stale else 0.0,
                              w.parts[acts[a][0]].value * (1.0 if w.slots[acts[a][1]].stale else 0.0)]

DATA = []
for sd in range(12):
    w = world.World(n_part=N, n_slot=K, seed=sd, p_stale=0.55, q_correct=0.55)
    acts = LE.actions(w)
    if not acts:
        continue
    pool, _ = LE.candidates(w, S, random.Random(1000 + sd), reads=40, sweeps=600)
    seen = set(tuple(x) for x in pool)
    for e in R.enrich(w, acts, S):
        if tuple(e) not in seen:
            seen.add(tuple(e)); pool.append(e)
    zs = [LE.zvec(pl, acts, S) for pl in pool]
    true = [LE.exec_plan(w, pl) for pl in pool]
    DATA.append(dict(acts=acts, zs=zs, true=true,
                     F=[[1.0, w.parts[a[0]].value, 1.0 if w.slots[a[1]].stale else 0.0,
                         w.parts[a[0]].value * (1.0 if w.slots[a[1]].stale else 0.0)] for a in acts]))
PAIRS = [[(i, j) for i in range(len(d["true"])) for j in range(len(d["true"]))
          if d["true"][i] > d["true"][j] + 1e-9] for d in DATA]
print("实例 %d  总配对数 %d" % (len(DATA), sum(len(x) for x in PAIRS)))


def energy(z, wv, wcap, uv, F, acts):
    e = 0.0
    for (a, s) in z:
        e -= sum(x * y for x, y in zip(wv, F[a]))
        e += wcap * F[a][2] * (S - 1 - s)
    for (a, s) in z:
        for (b, t) in z:
            if t == s + 1:
                ps = LE.psi(acts, a, b)
                e += uv[0] * ps[0] + uv[1] * ps[1]
    return e


def sp(x):
    return x if x > 30 else math.log1p(math.exp(x)) if x > -30 else math.exp(x)


def scan(wv, uv, wcaps):
    print("%8s %12s %10s %10s" % ("wcap", "train_loss", "rank_acc", "fid"))
    for wc in wcaps:
        loss = 0.0; n = 0; acc = 0; tot = 0
        A = B = 0.0
        for d, pr in zip(DATA, PAIRS):
            es = [energy(z, wv, wc, uv, d["F"], d["acts"]) for z in d["zs"]]
            for i, j in pr:
                loss += sp(-(es[j] - es[i]) / TAU); n += 1
                tot += 1
                if es[i] < es[j]:
                    acc += 1
            k = min(range(len(es)), key=lambda q: es[q])
            l = max(range(len(d["true"])), key=lambda q: d["true"][q])
            A += d["true"][k]; B += d["true"][l]
        print("%8.2f %12.4f %10.3f %9.0f%%" % (wc, loss / max(1, n), acc / max(1, tot), 100 * A / B))


wv = [0.037, 0.255, -0.259, -0.443]; uv = [-0.005, -0.055]
print("用联合训练 value=1 那组的权重，扫 wcap：")
scan(wv, uv, [-0.8, -0.6, -0.4, -0.3, -0.2, -0.15, -0.1, -0.05, 0.0, 0.05, 0.1, 0.2])
print()
print("用旧 K=12 那组 w=[0.05,0.174,-0.275,-0.219] u=[-0.053,-0.069] 再扫一遍：")
scan([0.05, 0.174, -0.275, -0.219], [-0.053, -0.069],
     [-0.8, -0.6, -0.4, -0.3, -0.2, -0.15, -0.1, -0.05, 0.0, 0.05, 0.1, 0.2])