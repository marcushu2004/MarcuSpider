"""牌的基础表示与文本解析。

设计要点（相对原项目 logic.py 的改进）：
- 牌面携带花色：单花色/双花色/四花色模式共用同一套表示，花色不再是恒为 0 的常量。
- 每张牌用一个 int 编码，clone / 哈希 / 比较都很便宜，满足求解器对速度的要求：

      bit 0-3 : rank  (1..13, A=1 ... K=13)
      bit 4-5 : suit  (0..3)
      bit 6   : face-up 标志

编码方式使 ``rank()`` / ``suit()`` / ``is_up()`` 都是位运算，避免对 dict 取键。
"""

from __future__ import annotations

from typing import Iterable, List, Sequence

RANK_MIN = 1
RANK_MAX = 13
SUIT_COUNT = 4
UP_BIT = 1 << 6

RANK_CHARS = {
    1: "A", 2: "2", 3: "3", 4: "4", 5: "5", 6: "6", 7: "7",
    8: "8", 9: "9", 10: "10", 11: "J", 12: "Q", 13: "K",
}

SUIT_CHARS = ("S", "H", "D", "C")            # 黑桃 红桃 方块 梅花
SUIT_SYMBOLS = ("\u2660", "\u2665", "\u2666", "\u2663")
SUIT_NAMES_CN = ("黑桃", "红桃", "方块", "梅花")

# 微软蜘蛛纸牌的三种难度对应的花色集合：
#   1 花色 -> 只用黑桃；2 花色 -> 黑桃+红桃；4 花色 -> 四种花色
SUIT_SETS = {1: (0,), 2: (0, 1), 4: (0, 1, 2, 3)}


def make_card(rank: int, suit: int, face_up: bool = False) -> int:
    if not (RANK_MIN <= rank <= RANK_MAX):
        raise ValueError(f"rank 越界: {rank}")
    if not (0 <= suit < SUIT_COUNT):
        raise ValueError(f"suit 越界: {suit}")
    return rank | (suit << 4) | (UP_BIT if face_up else 0)


def rank(card: int) -> int:
    return card & 0x0F


def suit(card: int) -> int:
    return (card >> 4) & 0x03


def is_up(card: int) -> bool:
    return bool(card & UP_BIT)


def flipped(card: int) -> int:
    """翻到正面（幂等）。"""
    return card | UP_BIT


def card_str(card: int, show_suit: bool = True) -> str:
    if not is_up(card):
        return "[##]"
    r = RANK_CHARS[rank(card)]
    if not show_suit:
        return r
    return f"{SUIT_SYMBOLS[suit(card)]}{r}"


def build_deck(num_suits: int, rng=None, shuffle: bool = True) -> List[int]:
    """生成 104 张牌。

    1 花色：8 副黑桃；2 花色：黑桃/红桃各 4 副；4 花色：每种花色 2 副。
    每副牌 13 张（A..K），保证每种花色出现的次数与微软规则一致。
    """
    if num_suits not in SUIT_SETS:
        raise ValueError("num_suits 只支持 1 / 2 / 4")
    suits = SUIT_SETS[num_suits]
    copies = 8 // len(suits)          # 1 花色->8 副, 2 花色->4 副, 4 花色->2 副
    deck: List[int] = []
    for s in suits:
        for _ in range(copies):
            for r in range(RANK_MIN, RANK_MAX + 1):
                deck.append(make_card(r, s, False))
    assert len(deck) == 104, len(deck)
    if shuffle:
        if rng is None:
            import random
            rng = random.Random()
        rng.shuffle(deck)
    return deck


# ---------------------------------------------------------------- 文本解析

def parse_rank(text: str) -> int:
    """'A' / '10' / 'T' / 'J' / 'Q' / 'K' / '1'..'13' -> 1..13"""
    t = text.strip().upper()
    special = {"A": 1, "T": 10, "J": 11, "Q": 12, "K": 13}
    if t in special:
        return special[t]
    if t.isdigit():
        v = int(t)
        if 1 <= v <= 13:
            return v
        if v == 10:
            return 10
    raise ValueError(f"无法识别的点数: {text}")


def parse_card(text: str, default_suit: int | None = None) -> int:
    """解析一张正面向上的牌。

    支持：'S10' / 'H1' / 'D' + 'K' / 'sQ' / '10' / '♠K'
    未写花色时使用 default_suit（单花色模式下可省略花色）。
    """
    t = text.strip()
    if not t:
        raise ValueError("空牌面")
    src = t[0]
    suit_idx = None
    for i, sym in enumerate(SUIT_SYMBOLS):
        if src == sym:
            suit_idx, t = i, t[1:]
            break
    if suit_idx is None:
        head = src.upper()
        if head in SUIT_CHARS:
            suit_idx, t = SUIT_CHARS.index(head), t[1:]
    if suit_idx is None:
        if default_suit is None:
            raise ValueError(f"牌 '{text}' 缺少花色，且当前没有默认花色")
        suit_idx = default_suit
    return make_card(parse_rank(t), suit_idx, True)


def parse_column(text: str, default_suit: int | None = None) -> List[int]:
    """解析一整列。

    语法：
      - 空格分隔的牌：``S10 S9 S8``
      - ``#n`` 表示 n 张背面朝上的未知牌（n 省略时视为 1 张）
      - ``#`` 单独出现等价于 ``#1``
    例：``#5 S10 S9 S8`` = 5 张暗牌 + 三张明牌。
    """
    out: List[int] = []
    for token in text.replace(",", " ").split():
        if token.startswith("#"):
            num = token[1:]
            if num == "":
                count = 1
            elif num.isdigit():
                count = int(num)
            else:
                raise ValueError(f"无法解析暗牌数量: {token}")
            if count < 0:
                raise ValueError("暗牌数量不能为负")
            # 暗牌点数未知，用 0 号位占位；棋盘逻辑只关心“它是一张暗牌”。
            out.extend(make_card(1, default_suit or 0, False) for _ in range(count))
            continue
        out.append(parse_card(token, default_suit))
    return out


def compact(cards: Sequence[int], show_suit: bool = True) -> str:
    """一列的紧凑文本表示，例如 ``#5 S10 S9``。"""
    parts: List[str] = []
    down = 0
    for c in cards:
        if not is_up(c):
            down += 1
            continue
        if down:
            parts.append(f"#{down}")
            down = 0
        parts.append(card_str(c, show_suit))
    if down:
        parts.append(f"#{down}")
    return " ".join(parts)


def cards_to_text(columns: Iterable[Sequence[int]], show_suit: bool = True) -> str:
    lines = []
    for i, col in enumerate(columns):
        lines.append(f"{i}: {compact(col, show_suit)}")
    return "\n".join(lines)
