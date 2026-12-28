"""boltz-plan-v2 的稠密可学习二阶 QUBO 能量（DensePair）。

相对 learn_pos.py 的增量：
- 一阶项不变：11 维 φ(a,s) 的线性打分；
- 二阶项 ψ 从 2 维（只相邻步的工具切换）扩展到 13 维；
- 二阶项覆盖所有步对 s<t（不只是相邻步），含相邻/远距、零件组类、
  价值、陈旧度及其交叉项；
- 支持联合训练 wv 与 uv、固定 wv 仅训 uv；训练目标仍是成对
  Bradley-Terry（softplus(-ΔE/τ)）。
- 与 learn_pos.py 保持同样的 QUBO 约束罚项（同动作跨步罚、同步约束罚）。

变量索引与 learn_pos.qdict 一致：a*S+s，其中 a 是动作索引（acts），s 是步。
"""
import copy
import math
import random

import dimod
import dwave.samplers as ds

import backend
import world
import learn_pos as LP

LAM = LP.LAM
D = LP.D
D2 = 13

PAIR_NAMES = [
    "adj_tool_diff",      # gap=1 且换工具
    "adj_tool_same",      # gap=1 且同工具
    "far_tool_diff",      # gap>1 且换工具
    "far_tool_same",      # gap>1 且同工具
    "kind_same",          # 两个动作的阶段/零件类别相同
    "kind_same_diff_tool",  # 同类且换工具
    "value_prod",         # v_a * v_b
    "stale_a",            # 先行动作槽位陈旧
    "stale_b",            # 后行动作槽位陈旧
    "stale_prod",         # 两者都陈旧
    "stale_a_value_b",    # 先陈旧 * 后价值
    "stale_b_value_a",    # 后陈旧 * 先价值
    "kind_same_stale",    # 同类动作且任一方陈旧
]

# 学到的 11 维线性权重（来自 learn_pos.py 旧训练）与旧 2 维 uv
OLD_WV = [0.15, 0.261, -0.654, 0.15, -0.379, -0.636, 0.207, -0.538, 0.371, 0.374, 0.267]
OLD_UV = [0.193, -0.126]

# 训练初值：前两维对应旧的相邻步工具特征
INIT_WV = list(OLD_WV)
INIT_UV = [OLD_UV[0], OLD_UV[1]] + [0.0] * (D2 - 2)


def actions(w):
    """可执行动作：(pi, si, value, tool, stale)。与 learn_pos.actions 同口径。"""
    return LP.actions(w)


def action_meta(w, acts):
    """每个动作对应的零件类别（用于二阶特征）。"""
    return [w.parts[a[0]].kind for a in acts]


def pair_feats(acts, meta, a, b, gap):
    """有序动作对 (a 在较早步，b 在较晚步) 的 13 维二阶特征。"""
    pa, sa, va, ta, sta = acts[a]
    pb, sb, vb, tb, stb = acts[b]
    same_tool = 1.0 if ta == tb else 0.0
    same_kind = 1.0 if meta[a] == meta[b] else 0.0
    adj = 1.0 if gap == 1 else 0.0
    far = 1.0 if gap > 1 else 0.0
    return [
        adj * (1.0 - same_tool),
        adj * same_tool,
        far * (1.0 - same_tool),
        far * same_tool,
        same_kind,
        same_kind * (1.0 - same_tool),
        va * vb,
        1.0 if sta else 0.0,
        1.0 if stb else 0.0,
        (1.0 if sta else 0.0) * (1.0 if stb else 0.0),
        (1.0 if sta else 0.0) * vb,
        (1.0 if stb else 0.0) * va,
        same_kind * ((1.0 if sta else 0.0) + (1.0 if stb else 0.0)),
    ]


def pair_sum(z, acts, meta, S):
    """一条 z 中所有 s<t 动作对的二阶特征和（用于能量/梯度）。"""
    items = sorted(z.keys(), key=lambda x: x[1])
    out = [0.0] * D2
    for i, (a, s) in enumerate(items):
        for b, t in items[i + 1:]:
            if t <= s:
                continue
            f = pair_feats(acts, meta, a, b, t - s)
            for k in range(D2):
                out[k] += f[k]
    return out


def qdict(w, acts, meta, S, wv, uv, h=2):
    """构建稠密二阶梯度的 QUBO 字典 q{(i,j): Q_ij}。"""
    A = len(acts)
    q = {}
    F = [[LP.feats(w, acts, a, s, h) for a in range(A)] for s in range(S)]

    def add(i, j, v):
        if abs(v) < 1e-15:
            return
        if i > j:
            i, j = j, i
        q[(i, j)] = q.get((i, j), 0.0) + v

    # 一阶项
    for s in range(S):
        for a in range(A):
            sc = sum(x * y for x, y in zip(wv, F[s][a]))
            add(a * S + s, a * S + s, -sc)
    # 同动作跨步罚
    for a in range(A):
        for s in range(S):
            for t in range(s + 1, S):
                add(a * S + s, a * S + t, LAM)
    # 同一步内冲突罚（共享零件或槽位）
    for s in range(S):
        for a in range(A):
            for b in range(a + 1, A):
                if acts[a][0] == acts[b][0] or acts[a][1] == acts[b][1]:
                    add(a * S + s, b * S + s, LAM)
                else:
                    add(a * S + s, b * S + s, 2.0 * LAM)
    # 全步对可学习二阶项
    for s in range(S):
        for t in range(s + 1, S):
            gap = t - s
            for a in range(A):
                for b in range(A):
                    f = pair_feats(acts, meta, a, b, gap)
                    v = sum(u * x for u, x in zip(uv, f))
                    if abs(v) < 1e-15:
                        continue
                    add(a * S + s, b * S + t, v)
    return q, F


def zvec(plan, acts, S):
    idx = {(a[0], a[1]): i for i, a in enumerate(acts)}
    z = {}
    for s, (pi, si) in enumerate(plan[:S]):
        a = idx.get((pi, si))
        if a is not None:
            z[(a, s)] = 1
    return z


def energy(z, wv, uv, F, acts, meta, S):
    e = 0.0
    for (a, s) in z:
        e -= sum(x * y for x, y in zip(wv, F[s][a]))
    ps = pair_sum(z, acts, meta, S)
    e += sum(u * x for u, x in zip(uv, ps))
    return e


def decode(sample, acts, S):
    return LP.decode(sample, acts, S)


def solve(w, acts, meta, S, wv, uv, reads=80, sweeps=900, seed=0, h=2):
    q, F = qdict(w, acts, meta, S, wv, uv, h)
    bqm = dimod.BinaryQuadraticModel.from_qubo(q)
    ss = ds.SimulatedAnnealingSampler().sample(
        bqm, num_reads=reads, num_sweeps=sweeps, seed=seed)
    best, bv = [], 1e18
    for sample, _e in ss.data(["sample", "energy"]):
        seq = decode(sample, acts, S)
        if not seq:
            continue
        z = zvec(seq, acts, S)
        v = energy(z, wv, uv, F, acts, meta, S)
        if v < bv:
            best, bv = seq, v
    return best


def make_data(seeds, S=4, h=2, p_grid=(0.2, 0.4, 0.55, 0.75),
              q_grid=(0.4, 0.55, 0.7, 0.85)):
    """生成与 learn_pos.make_data 同口径的训练数据，并记录零件类别。"""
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
            pool, acts = LP.candidates(st, S, rng)
            if len(pool) < 3:
                continue
            meta = action_meta(st, acts)
            F = [[LP.feats(st, acts, a, s, h) for a in range(len(acts))]
                 for s in range(S)]
            true = [LP.rollout_label(st, pl, h) for pl in pool]
            pairs = [(i, j) for i in range(len(pool)) for j in range(len(pool))
                     if true[i] > true[j] + 1e-9]
            if not pairs:
                continue
            data.append(dict(acts=acts, meta=meta, F=F, S=S,
                             zs=[zvec(pl, acts, S) for pl in pool],
                             pairs=pairs))
    return data


def _prep_feats(data):
    """为每个候选 z 预计算线性特征和、二阶特征和，训练时复用。"""
    for d in data:
        if "lin" in d:
            continue
        lin, ps = [], []
        F, acts, meta, S = d["F"], d["acts"], d["meta"], d["S"]
        for z in d["zs"]:
            lv = [0.0] * D
            for (a, s) in z:
                f = F[s][a]
                for k in range(D):
                    lv[k] += f[k]
            lin.append(lv)
            ps.append(pair_sum(z, acts, meta, S))
        d["lin"] = lin
        d["ps"] = ps


def softplus(x):
    return x if x > 30 else math.log1p(math.exp(x)) if x > -30 else math.exp(x)


def train(seeds=list(range(20)), S=4, h=2, epochs=40, lr=0.05, tau=0.35,
          l2=1e-3, verbose=True, data=None, init_w=None, init_u=None,
          fixed_w=False, seed=0):
    if data is None:
        data = make_data(seeds, S, h)
    _prep_feats(data)
    w0 = INIT_WV if init_w is None else list(init_w)
    u0 = INIT_UV if init_u is None else list(init_u)
    params = list(w0) + list(u0)
    npar = len(params)
    m1 = [0.0] * npar
    m2 = [0.0] * npar
    b1, b2, eps = 0.9, 0.999, 1e-8
    step = 0
    for ep in range(epochs):
        gw = [0.0] * D
        gu = [0.0] * D2
        tot = 0.0
        npair = 0
        for d in data:
            lin_all, ps_all = d["lin"], d["ps"]
            es = []
            for lv, pv in zip(lin_all, ps_all):
                e = -sum(w0i * fi for w0i, fi in zip(params[:D], lv))
                e += sum(ui * pi for ui, pi in zip(params[D:], pv))
                es.append(e)
            for i, j in d["pairs"]:
                x = (es[j] - es[i]) / tau
                tot += softplus(-x)
                npair += 1
                g = -(1.0 / (1.0 + math.exp(min(30.0, x)))) / tau
                li, lj = lin_all[i], lin_all[j]
                pi_, pj_ = ps_all[i], ps_all[j]
                for k in range(D):
                    gw[k] += g * (li[k] - lj[k])
                for k in range(D2):
                    gu[k] += g * (pj_[k] - pi_[k])
        g = gw + gu
        g = [x / max(1, npair) for x in g]
        g = [x + l2 * params[i] for i, x in enumerate(g)]
        if fixed_w:
            for k in range(D):
                g[k] = 0.0
        gn = math.sqrt(sum(x * x for x in g)) + 1e-12
        if gn > 5.0:
            g = [x * 5.0 / gn for x in g]
        step += 1
        for i in range(npar):
            m1[i] = b1 * m1[i] + (1 - b1) * g[i]
            m2[i] = b2 * m2[i] + (1 - b2) * g[i] * g[i]
            mh = m1[i] / (1 - b1 ** step)
            vh = m2[i] / (1 - b2 ** step)
            params[i] -= lr * mh / (math.sqrt(vh) + eps)
        if verbose and (ep % 10 == 9 or ep == epochs - 1):
            acc = tot_p = 0
            for d in data:
                es = []
                for lv, pv in zip(d["lin"], d["ps"]):
                    e = -sum(x * y for x, y in zip(params[:D], lv))
                    e += sum(x * y for x, y in zip(params[D:], pv))
                    es.append(e)
                for i, j in d["pairs"]:
                    tot_p += 1
                    if es[i] < es[j]:
                        acc += 1
            print("ep %2d loss %.4f acc %.3f w=%s u=%s" % (
                ep + 1, tot / max(1, npair), acc / max(1, tot_p),
                [round(x, 3) for x in params[:D]],
                [round(x, 3) for x in params[D:]]))
    return params[:D], params[D:]


class LearnedDense(backend.Backend):
    name = "learned_dense"

    def __init__(self, wv, uv, S=4, reads=80, sweeps=900, seed=0):
        self.wv, self.uv, self.S = wv, uv, S
        self.reads, self.sweeps, self.seed = reads, sweeps, seed

    def plan(self, w, T=6, h=2):
        acts = actions(w)
        if not acts:
            return []
        meta = action_meta(w, acts)
        return solve(w, acts, meta, min(self.S, T), self.wv, self.uv,
                     self.reads, self.sweeps, self.seed, h)


class LinearGreedy(backend.Backend):
    """纯一阶打分 + 外部约束解码（无二阶项）。"""
    name = "linear_greedy"

    def __init__(self, wv, h=2):
        self.wv = list(wv)
        self.h = h

    def plan(self, w, T=6, h=2):
        acts = actions(w)
        if not acts:
            return []
        used_p, used_s, seq = set(), set(), []
        for s in range(T):
            best, best_v = None, -1e18
            for a, (pi, si, v, t, stale) in enumerate(acts):
                if pi in used_p or si in used_s:
                    continue
                f = LP.feats(w, acts, a, s, h)
                sc = sum(x * y for x, y in zip(self.wv, f))
                if sc > best_v:
                    best, best_v = a, sc
            if best is None:
                break
            pi, si = acts[best][0], acts[best][1]
            seq.append((pi, si))
            used_p.add(pi)
            used_s.add(si)
        return seq


if __name__ == "__main__":
    import json
    import os
    wv, uv = train(list(range(20)), S=4, h=2, epochs=40, verbose=True)
    here = os.path.dirname(os.path.abspath(__file__))
    out = os.path.join(here, "..", "results", "learn_dense.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(dict(wv=wv, uv=uv, pair_names=PAIR_NAMES), fh, ensure_ascii=False, indent=2)
    print("W =", [round(x, 3) for x in wv])
    print("U =", [round(x, 4) for x in uv])
    print("saved", os.path.normpath(out))
