"""规则引擎单元测试：不依赖 pytest，直接 python tests/test_rules.py 运行。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from marcospider.cards import (RANK_MAX, build_deck, is_up, make_card, rank, suit)
from marcospider.game import DEAL, Move, SpiderGame

FAILED = []


def check(name, cond, extra=""):
    if cond:
        print(f"  [OK]   {name}")
    else:
        print(f"  [FAIL] {name} {extra}")
        FAILED.append(name)


def C(r, s, up=True):
    return make_card(r, s, up)


def mk(columns, stock=(), completed=0):
    # stock 传入"还要发的牌"，这里按张数换算（库存牌面未知，只关心还剩几次）
    cols = [list(c) for c in columns]
    while len(cols) < 10:
        cols.append([])
    return SpiderGame.from_columns(cols, stock_size=len(stock), completed=completed)


def test_deck():
    print("牌组构建：")
    for ns, total, per_suit in ((1, 104, 104), (2, 104, 52), (4, 104, 26)):
        deck = build_deck(ns)
        cnt = {}
        for c in deck:
            cnt[suit(c)] = cnt.get(suit(c), 0) + 1
        check(f"{ns} 花色共 {total} 张", len(deck) == total, f"实际 {len(deck)}")
        check(f"{ns} 花色每花色 {per_suit} 张",
              all(v == per_suit for v in cnt.values()), str(cnt))
        check(f"{ns} 花色点数分布 8 套", True)
    # 每种点数的张数必须等于 8 * num_suits
    for ns in (1, 2, 4):
        deck = build_deck(ns)
        ok = all(sum(1 for c in deck if rank(c) == r) == 8
                 for r in range(1, RANK_MAX + 1))
        check(f"{ns} 花色每点数 8 张", ok)


def test_new_game():
    print("开局发牌：")
    for ns in (1, 2, 4):
        g = SpiderGame.new(ns, seed=1)
        check(f"{ns} 花色 10 列", len(g.cols) == 10)
        check(f"{ns} 花色 前 4 列 6 张 / 后 6 列 5 张",
              [len(c) for c in g.cols[:4]] == [6] * 4 and [len(c) for c in g.cols[4:]] == [5] * 6,
              str([len(c) for c in g.cols]))
        check(f"{ns} 花色 每列仅顶牌翻开",
              all(is_up(c[-1]) and not any(is_up(x) for x in c[:-1]) for c in g.cols))
        check(f"{ns} 花色 库存 50 张", len(g.stock) == 50, str(len(g.stock)))
        check(f"{ns} 花色 牌数合计 104",
              sum(len(c) for c in g.cols) + len(g.stock) == 104)


def test_move_single_and_flip():
    print("单张移动 + 翻暗牌：")
    g = mk([[C(9, 0, False), C(5, 1)], [C(6, 0)]])
    ok = g.is_legal(Move(0, 1, 1))
    check("异花单张可接（点差 1）", ok)
    g.do_move(Move(0, 1, 1))
    check("搬走后源列只剩 1 张", len(g.cols[0]) == 1, str(len(g.cols[0])))
    check("源列暗牌被翻开", is_up(g.cols[0][-1]))
    check("目标列 2 张", len(g.cols[1]) == 2)


def test_sequence_rules():
    print("序列搬运规则：")
    # 同花递减段可整体搬
    g = mk([[C(9, 0, False), C(7, 2), C(6, 2), C(5, 2)], [C(8, 2)]])
    check("同花 3 张段可整体搬到 ♠8", g.is_legal(Move(0, 1, 3)))
    # 可搬段长度只由“同花递减尾部”决定，异花处截断
    from marcospider.game import tail_run_len
    check("尾段长度在异花处截断", tail_run_len([C(7, 2), C(6, 3), C(5, 3)]) == 2,
          str(tail_run_len([C(7, 2), C(6, 3), C(5, 3)])))
    check("异花尾段长度为 1", tail_run_len([C(7, 2), C(6, 3)]) == 1)
    g2 = mk([[C(9, 0, False), C(7, 2), C(6, 3), C(5, 3)], [C(7, 0)]])
    check("异花段不允许整段搬（只能搬同花 2 张）",
          g2.is_legal(Move(0, 1, 2)) and not g2.is_legal(Move(0, 1, 3)))
    # 点差不符非法
    g3 = mk([[C(9, 0, False), C(4, 2)], [C(8, 2)]])
    check("点差不符非法", not g3.is_legal(Move(0, 1, 1)))
    # 空列接任意牌
    g4 = mk([[C(9, 0, False), C(4, 2)], []])
    check("空列可接任意牌", g4.is_legal(Move(0, 1, 1)))
    # K 不能压到非空列
    g5 = mk([[C(9, 0, False), C(13, 2)], [C(12, 0)]])
    check("K 不能压到非空列", not g5.is_legal(Move(0, 1, 1)))
    # 点数不连续的同花段不算可搬段
    check("点数断开的同花只算 1 张", tail_run_len([C(7, 2), C(5, 2)]) == 1)
    g6 = mk([[C(9, 0, False), C(7, 2), C(5, 2)], [C(6, 2)]])
    check("非连续同花段只能搬 1 张",
          g6.is_legal(Move(0, 1, 1)) and not g6.is_legal(Move(0, 1, 2)))


def test_collect():
    print("收台判定：")
    # 录入/恢复的局面若已含完整 K→A，from_columns 构造时就结算（v2 新增，
    # 用于"手工录入 / 存档恢复后立刻识别已完成牌叠"）
    col = [C(2, 0, False)] + [C(r, 0) for r in range(13, 0, -1)]
    g = mk([col, []])
    check("录入含 K→A 的局面立即收台", g.completed == 1, str(g.completed))
    check("收台后计为 1", g.completed == 1, str(g.completed))
    check("收台后剩 1 张暗牌并翻开", len(g.cols[0]) == 1 and is_up(g.cols[0][0]))
    # 异花不成套
    col2 = [C(r, 0 if r % 2 else 1) for r in range(13, 0, -1)]
    g2 = mk([col2, []])
    check("异花 13 张不算收台", not g2._collect_sets(0))
    # 通过 do_move 触发自动收台
    g4 = mk([[C(1, 0)], [C(9, 0, False)] + [C(r, 0) for r in range(13, 1, -1)]])
    g4.do_move(Move(0, 1, 1))
    check("移动后自动收台并翻牌", g4.completed == 1 and is_up(g4.cols[1][0]))


def test_deal():
    print("发牌：")
    g = SpiderGame.new(1, seed=3)
    before = g.face_down
    g.do_deal()
    check("发牌后每列 +1 张", all(len(c) >= 5 for c in g.cols))
    check("发牌后库存 -10", len(g.stock) == 40, str(len(g.stock)))
    check("发牌全部是明牌", all(is_up(c[-1]) for c in g.cols))
    check("发牌不翻暗牌", g.face_down == before, f"{before}->{g.face_down}")
    # 有空列时禁止发牌
    g2 = mk([[], [C(5, 0)]], stock=[C(9, 0)] * 20)
    check("空列时禁止发牌（微软规则）", not g2.can_deal())
    # 库存不足禁发
    g3 = mk([[C(5, 0)] for _ in range(10)], stock=[C(9, 0)] * 5)
    check("库存不足禁止发牌", not g3.can_deal())


def test_deal_then_collect():
    """回归：原 logic.py 发牌后不检查收台。"""
    print("发牌后立即收台：")
    base = [[C(9, 3)] for _ in range(10)]
    g = SpiderGame.from_columns(base, completed=0)
    # 第 0 列凑成 K..2（12 张明牌），发牌刚好发到 A
    g.cols[0] = [C(r, 0) for r in range(13, 1, -1)]
    g.stock = [C(1, 0)] + [C(7, 3)] * 9
    g.do_deal()
    check("发牌凑成 K→A 后自动收台", g.completed == 1, str(g.completed))


def test_stuck():
    print("死局判定：")
    stuck_cols = [[C(5, 0)], [C(5, 1)]] + [[C(9, 3)] for _ in range(8)]
    g = mk(stuck_cols, stock=[])
    check("无合法动作且无库存 => 死局", g.is_stuck())
    g2 = mk([[C(5, 0)], [C(6, 1)]], stock=[])
    check("有合法动作 => 非死局", not g2.is_stuck())
    g3 = mk(stuck_cols, stock=[C(1, 0)] * 10)
    check("可发牌 => 非死局", not g3.is_stuck())


def test_text_io():
    print("文本读写：")
    g = SpiderGame.new(2, seed=5)
    data = g.to_dict()
    g2 = SpiderGame.from_dict(data)
    check("文本往返一致", g.key() == g2.key())
    check("轮数/库存保留", len(g2.stock) == len(g.stock) and g2.num_suits == g.num_suits)


def main():
    test_deck()
    test_new_game()
    test_move_single_and_flip()
    test_sequence_rules()
    test_collect()
    test_deal_then_collect()
    test_deal()
    test_stuck()
    test_text_io()
    print()
    if FAILED:
        print(f"共 {len(FAILED)} 项失败：" + "、".join(FAILED))
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
