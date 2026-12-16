"""24x24 预算对照的 QUBO 图，能装进 960 物理比特吗。

源图：S=1..5 的 budget_alloc qdict（A=192 动作；同一步对任意两动作都有罚边，
所以每一步是一个 K_192 完全图，相邻步之间是几乎完全二分图）。
目标图：Chimera 960（5x24x2x4）与中性原子 960（32x30 栅格、半径 2.0）。
"""
import itertools
import json
import sys

sys.path.insert(0, "../../_libs")
import networkx as nx

import learn_pos as LP
import world
from budget_alloc import UV, WV

ROWS, COLS, K, O = 5, 24, 2, 4


def chimera(rows=ROWS, cols=COLS, k=K, o=O):
    G = nx.Graph()
    for u in range(rows):
        for w in range(cols):
            cell = [(u, w, kk, oo) for kk in range(k) for oo in range(o)]
            G.add_nodes_from(cell)
            for a in cell:
                for b in cell:
                    if a[2] != b[2]:
                        G.add_edge(a, b)
    for u, w, kk, oo in list(G.nodes):
        for v in range(u + 1, rows):
            G.add_edge((u, w, kk, oo), (v, w, kk, oo))
        for x in range(w + 1, cols):
            G.add_edge((u, w, kk, oo), (u, x, kk, oo))
    return G


def neutral_atom(side_x=32, side_y=30, radius=2.0):
    G = nx.Graph()
    pts = [(x, y) for x in range(side_x) for y in range(side_y)]
    G.add_nodes_from(pts)
    r2 = radius * radius
    for a, b in itertools.combinations(pts, 2):
        if (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 <= r2 + 1e-9:
            G.add_edge(a, b)
    return G


def source_graph(w, acts, S, wv=WV, uv=UV, h=2):
    q, F = LP.qdict(w, acts, S, wv, uv, h)
    G = nx.Graph()
    n = len(acts) * S
    G.add_nodes_from(range(n))
    for (i, j), v in q.items():
        if i != j and abs(v) > 0:
            G.add_edge(i, j)
    return G


def max_clique_ub(G):
    """贪心下界（Bron–Kerbosch 在 960 节点上太贵，给足够说明问题的下界即可）。"""
    return max(dict(G.degree()).values()) + 1


def main():
    w = world.World(n_part=24, n_slot=24, seed=100, p_stale=0.2, q_correct=0.4)
    acts = LP.actions(w)
    A = len(acts)
    chim, na = chimera(), neutral_atom()
    print("动作数 A = %d；Chimera960: %d 节点 %d 边；中性原子960: %d 节点 %d 边"
          % (A, chim.number_of_nodes(), chim.number_of_edges(),
             na.number_of_nodes(), na.number_of_edges()))
    out = dict(A=A, targets=dict(chimera=[chim.number_of_nodes(), chim.number_of_edges()],
                                 neutral=[na.number_of_nodes(), na.number_of_edges()]),
               source=[])
    for S in range(1, 6):
        G = source_graph(w, acts, S)
        deg = dict(G.degree())
        row = dict(S=S, n=G.number_of_nodes(), edges=G.number_of_edges(),
                   maxdeg=max(deg.values()), mindeg=min(deg.values()))
        # 同一步内的团大小（= A）说明不可嵌入
        row["clique_every_step"] = A
        out["source"].append(row)
        print("S=%d  节点 %4d  边 %6d  最小度 %3d  最大度 %3d  每步团 K_%d"
              % (S, row["n"], row["edges"], row["mindeg"], row["maxdeg"], A))
    # 小 S 实际试着嵌入（timeout 很短，必然失败）
    import minorminer
    for name, T in (("chimera", chim), ("neutral", na)):
        G = source_graph(w, acts, 1)
        try:
            emb = minorminer.find_embedding(list(G.edges), list(T.edges),
                                            random_seed=0, tries=1, timeout=6)
            ok = bool(emb)
        except Exception as exc:  # noqa: BLE001
            ok = "exc: %s" % exc
        print("minorminer S=1 -> %s: %r" % (name, ok))
        out.setdefault("try", {})[name] = str(ok)
    with open("../results/embed_budget.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print("wrote ../results/embed_budget.json")


if __name__ == "__main__":
    main()
