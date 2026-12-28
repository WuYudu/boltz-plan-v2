"""禁忌搜索基线（Tabu Search）：在手调风险感知目标上搜索动作序列。

目标函数与 backend.RiskAware 的手调一阶打分一致（不学权重）：
    J(seq) = sum_s [ value(s) - 0.27*stale(s) - 0.9*value(s)*stale(s) ]
             - 0.20 * (start_tool_switch + adjacent_tool_switches)
这里的特征顺序沿用 learn_pos.feats 的 11 维向量，所以可以直接复用。

搜索在合法动作序列上做局部搜索：
  - 邻域：替换某个位置的动作、交换两个位置的动作；
  - 禁忌表：记录被移出的 (位置, 动作) 对，tenure 步内禁止回填；
  - 特赦：若候选优于历史最优则无视禁忌。
不做 QUBO 求解，也不做权重学习；它是与 greedy / SA 同级别的经典对照。
"""
import random

import backend
import learn_pos as LP

# 与 backend.RiskAware(p_wrong=0.45, lam=0.20, spoil=0.60) 等价的 11 维线性权重：
# stale gain = 0.55*v - 0.45*(0.60 + v) = 0.10*v - 0.27  -> value*st + (-0.9*value*st)
# 再减去 stale 常数与换工具代价。
RISK_WV = [0.0, 1.0, 0.0, 0.0, -0.9, -0.27, 0.0, -0.20, 0.0, 0.0, 0.0]
RISK_UV = [0.20, 0.0]


class TabuSearch(backend.Backend):
    name = "tabu"

    def __init__(self, S=4, iters=80, tenure=5, patience=25, seed=0):
        self.S = S
        self.iters = iters
        self.tenure = tenure
        self.patience = patience
        self.seed = seed

    def plan(self, w, T=6, h=2):
        acts = LP.actions(w)
        if not acts:
            return []
        A = len(acts)
        L = min(self.S, T, A)
        if L <= 0:
            return []
        # 首先生成或直接用 RiskAware 贪心做初值
        init = backend.RiskAware().plan(w, T=L, h=h)
        idx = {(a[0], a[1]): i for i, a in enumerate(acts)}
        seq = [idx[k] for k in init if k in idx]
        if not seq:
            # 随机合法初始序列
            seq = []
            used_p, used_s = set(), set()
            for i, a in enumerate(acts):
                if a[0] in used_p or a[1] in used_s:
                    continue
                used_p.add(a[0])
                used_s.add(a[1])
                seq.append(i)
                if len(seq) >= L:
                    break
        if not seq:
            return []

        F = [[LP.feats(w, acts, a, s, h) for a in range(A)] for s in range(L)]
        u = [[sum(wv * x for wv, x in zip(RISK_WV, F[s][a])) for a in range(A)]
             for s in range(L)]
        tool = [a[3] for a in acts]
        part = [a[0] for a in acts]
        slot = [a[1] for a in acts]
        switch = RISK_UV[0]

        def obj(seq_):
            v = 0.0
            for s, a in enumerate(seq_):
                v += u[s][a]
                if s > 0 and tool[a] != tool[seq_[s - 1]]:
                    v -= switch
            return v

        def delta_replace(seq_, i, a_new):
            a_old = seq_[i]
            if a_new == a_old:
                return -1e18
            # 位置 i 上与邻居的切换项变化；u 是位置相关项
            d = u[i][a_new] - u[i][a_old]
            if i > 0:
                prev = tool[seq_[i - 1]]
                d -= switch * ((1 if tool[a_new] != prev else 0) -
                               (1 if tool[a_old] != prev else 0))
            if i + 1 < len(seq_):
                nxt = tool[seq_[i + 1]]
                d -= switch * ((1 if tool[a_new] != nxt else 0) -
                               (1 if tool[a_old] != nxt else 0))
            return d

        cur_seq = list(seq)
        cur_obj = obj(cur_seq)
        best_seq = list(cur_seq)
        best_obj = cur_obj
        rng = random.Random(self.seed)
        tabu = {}
        last_improve = 0

        for it in range(self.iters):
            # 找最佳允许/特赦候选
            best_move = None
            best_val = -1e18
            best_delta = -1e18
            # 1) replacements
            for i in range(len(cur_seq)):
                used_p = {part[cur_seq[j]] for j in range(len(cur_seq)) if j != i}
                used_s = {slot[cur_seq[j]] for j in range(len(cur_seq)) if j != i}
                for a in range(A):
                    if a == cur_seq[i]:
                        continue
                    if part[a] in used_p or slot[a] in used_s:
                        continue
                    d = delta_replace(cur_seq, i, a)
                    val = cur_obj + d
                    is_tabu = tabu.get((i, a), -1) > it
                    if is_tabu and val <= best_obj + 1e-12:
                        continue
                    if val > best_val + 1e-12 or (
                            abs(val - best_val) <= 1e-12 and rng.random() < 0.15):
                        best_val = val
                        best_delta = d
                        best_move = ("replace", i, a)
            # 2) swaps
            for i in range(len(cur_seq)):
                for j in range(i + 1, len(cur_seq)):
                    a_i, a_j = cur_seq[i], cur_seq[j]
                    if a_i == a_j:
                        continue
                    # 交换后检查冲突（同零件/同槽位）
                    if part[a_j] == part[a_i] or slot[a_j] == slot[a_i]:
                        continue
                    s2 = list(cur_seq)
                    s2[i], s2[j] = a_j, a_i
                    val = obj(s2)
                    # 禁忌：回填到原位置 (i,a_i),(j,a_j)
                    is_tabu = tabu.get((i, a_i), -1) > it or tabu.get((j, a_j), -1) > it
                    if is_tabu and val <= best_obj + 1e-12:
                        continue
                    if val > best_val + 1e-12:
                        best_val = val
                        best_move = ("swap", i, j)
            if best_move is None:
                # 全部被禁：清空禁忌表重来一步（简单防死锁）
                tabu.clear()
                continue

            old = list(cur_seq)
            if best_move[0] == "replace":
                _, i, a = best_move
                tabu[(i, cur_seq[i])] = it + self.tenure
                cur_seq[i] = a
            else:
                _, i, j = best_move
                tabu[(i, cur_seq[i])] = it + self.tenure
                tabu[(j, cur_seq[j])] = it + self.tenure
                cur_seq[i], cur_seq[j] = cur_seq[j], cur_seq[i]
            cur_obj = obj(cur_seq)
            if cur_obj > best_obj + 1e-12:
                best_obj = cur_obj
                best_seq = list(cur_seq)
                last_improve = it
            if it - last_improve >= self.patience:
                break

        # 注意：不能把序列截得比 h 短；episode 的观察只在执行满 h 步后触发。
        return [(acts[a][0], acts[a][1]) for a in best_seq]
