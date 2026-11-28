"""多花色规则矩阵测试（受控用例，不依赖随机牌局）。

用途：证明"4 花色胜率低"是**策略**问题而不是**规则**问题。每个用例都手工构造
局面，覆盖 1/2/4 花色共用的规则分支：

- 同花 K..A 收台 / 异花 K..A 不收台
- 收台后翻开下方暗牌
- 异花相邻点数可接、同花非相邻不可接
- 同花连续段可整段搬运、混合花色段不可整段搬运
- 空列接收任意（含整段）
- 死局判定：无动作且无库存
- 有库存时空列禁止发牌（微软规则）
- 发牌凑成 K..A 后立即收台

运行：``python tests/test_rule_matrix.py``（不依赖 pytest）
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from marcospider import cards
from marcospider.game import Move, SpiderGame

FAILED = []


def C(r, s, up=True):
    return cards.make_card(r, s, up)


def gc(cols, suits=4, stock=None):
    """把不足 10 列的构造补空列后建局。"""
    padded = [list(c) for c in cols] + [[] for _ in range(10 - len(cols))]
    g = SpiderGame.from_columns(padded, num_suits=suits)
    if stock is not None:
        g.stock = stock
    return g


def check(name, cond, extra=""):
    if cond:
        print(f"  [OK]   {name}")
    else:
        print(f"  [FAIL] {name} {extra}")
        FAILED.append(name)


def col_of(ranks, suit, up=True):
    return [C(r, suit, up) for r in ranks]


def test_collect():
    print("收台结算：")
    g = gc([col_of(range(13, 0, -1), 3)])                      # 13..1 同花
    check("4 花色 同花 K..A 收台", g.completed == 1, f"completed={g.completed}")

    mixed = [C(r, i % 4, True) for i, r in enumerate(range(13, 0, -1))]
    g2 = gc([mixed])
    check("4 花色 异花 K..A 不收台", g2.completed == 0, f"completed={g2.completed}")

    g3 = gc([[C(5, 0, False)] + col_of(range(13, 0, -1), 0)])
    ok3 = g3.completed == 1 and g3.cols[0] and cards.is_up(g3.cols[0][-1])
    check("收台后翻开下方暗牌", bool(ok3),
          f"completed={g3.completed} top={cards.card_str(g3.cols[0][-1]) if g3.cols[0] else '空'}")


def test_move_legality():
    print("移动合法性：")
    g = gc([[C(5, 0)], [C(6, 1)]])
    check("异花 5♠ -> 6♥ 合法", g.is_legal(Move(0, 1, 1)))

    g = gc([[C(5, 0)], [C(7, 0)]])
    check("同花 5♠ -> 7♠ 非法", not g.is_legal(Move(0, 1, 1)))

    seg = [C(9, 2), C(8, 2), C(7, 2)]
    g = gc([seg, [C(10, 1)]])
    check("同花 7-8-9 整段搬到 10", g.is_legal(Move(0, 1, 3)))

    seg2 = [C(9, 2), C(8, 1), C(7, 2)]
    g = gc([seg2, [C(8, 1)]])
    check("混合花色段不可整段搬",
          (not g.is_legal(Move(0, 1, 3))) and g.is_legal(Move(0, 1, 1)))

    g = gc([seg, []])
    check("空列接收整段同花牌", g.is_legal(Move(0, 1, 3)))


def test_stuck_and_deal():
    print("死局与发牌限制：")
    flat = [[C(5, 0)] for _ in range(10)]        # 10 列非空、顶牌点数相同 -> 无合法移动
    g = gc(flat, stock=[])
    check("无动作 + 无库存 => 死局", g.is_stuck() and not g.legal_moves())

    g = gc(flat, stock=[C(9, 0, False)] * 10)
    check("有库存 + 无可动牌 => 不算死局", (not g.is_stuck()) and g.can_deal())

    g = gc([[C(5, 0)], []], stock=[C(9, 0, False)] * 10)
    check("存在空列 => 禁止发牌（微软规则）", not g.can_deal())

    cols = [[] for _ in range(10)]
    cols[0] = col_of(range(13, 1, -1), 0)        # K..2，等一张 A
    for i in range(1, 10):
        cols[i] = [C(9, 0, False)]               # 其余列必须有牌才能发牌
    g = gc(cols, suits=1)
    g.stock = [C(1, 0, False)] + [C(9, 0, False)] * 9
    g.do_deal()
    check("发牌凑成 K..A 后立即收台", g.completed == 1, f"completed={g.completed}")


def main():
    test_collect()
    test_move_legality()
    test_stuck_and_deal()
    print()
    if FAILED:
        print(f"失败 {len(FAILED)} 项：" + ", ".join(FAILED))
        return 1
    print("全部用例通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
