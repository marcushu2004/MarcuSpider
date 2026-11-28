# -*- coding: utf-8 -*-
"""从"微软纸牌"窗口的 UIA 自动化树直接读出牌局（只读，不点击不输入）。

结构（2026-11-28 在 Solitaire & Casual Games / Spider / 1 花色实测）：

    GroupControl 'Face Down'   -> Pile_FaceDown_<id>   Name='Face down N'
        无子节点；N 是列号。暗牌张数只能由控件高度反推。
    GroupControl 'Tableau'     -> Pile_Tableau_<id>    Name='Stack N'
        子节点是明牌 CustomControl，Name 形如 'Three of Spades'。
    GroupControl 'Stock'       -> Pile_Stock_<id>      Name='Stock, 5 deals left.'
    GroupControl 'Foundation'  -> Pile_Foundation_<id> Name='Suit stack 3, empty.'

暗牌张数反推：单张牌高 CARD_HEIGHT=187px，每多压一张，牌堆高度 +OFFSET≈22px。
列数、暗牌总数还要和 104 张做全局核对（明牌 + 暗牌 + 库存 + 已收台*13 = 104），
对不上就换一个 offset 重算，仍对不上则报警告而不是硬写。

这个模块只负责"读"，不下结论、不动窗口。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .cards import make_card

CARD_HEIGHT = 187          # 单张牌高度（px，随窗口缩放会变，取 Tableau 牌控件自校准）
PILE_OFFSET = 22           # 每叠一张牌，牌堆高度增加多少 px
DECK_TOTAL = 104
DEAL_SIZE = 10
SUIT_STACK_SIZE = 13

RANK_WORDS = {
    "ace": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "jack": 11, "queen": 12, "king": 13,
    "a": 1, "j": 11, "q": 12, "k": 13,
}
SUIT_WORDS = {"spades": 0, "hearts": 1, "diamonds": 2, "clubs": 3}

_STOCK_RE = re.compile(r"(\d+)\s+deals?\s+left", re.IGNORECASE)
_STACK_NO_RE = re.compile(r"Stack\s+(\d+)", re.IGNORECASE)
_FACE_DOWN_NO_RE = re.compile(r"Face\s+down\s+(\d+)", re.IGNORECASE)


def parse_card_name(name: str) -> Optional[Tuple[int, int]]:
    """'Three of Spades' -> (3, 0)。认不出返回 None。"""
    if not name:
        return None
    text = name.strip().lower()
    if " of " not in text:
        return None
    rank_part, _, suit_part = text.partition(" of ")
    rank_part = rank_part.strip()
    suit_part = suit_part.strip()
    if rank_part.isdigit():
        rank = int(rank_part)
    else:
        rank = RANK_WORDS.get(rank_part, 0)
    if not 1 <= rank <= 13:
        return None
    if suit_part not in SUIT_WORDS:
        return None
    return rank, SUIT_WORDS[suit_part]


@dataclass
class Board:
    """一局牌的只读快照。columns 的每个元素按"顶牌在前"排列，暗牌用 None 占位张数。"""

    columns: List[List[int]] = field(default_factory=list)
    face_down: List[int] = field(default_factory=list)
    stock_deals: int = 5
    completed: int = 0
    num_suits: int = 1
    warnings: List[str] = field(default_factory=list)
    total_cards: int = 0

    def all_visible(self) -> List[int]:
        return [c for col in self.columns for c in col]

    def summary(self) -> str:
        visible = len(self.all_visible())
        return ("明牌 {0} 张 | 暗牌 {1} 张 | 库存 {2} 次 | 已收台 {3} | 合计 {4}/104"
                .format(visible, sum(self.face_down), self.stock_deals,
                        self.completed, self.total_cards))


def _rect(ctrl):
    """uiautomation 的 Rect 只有 left/top/right/bottom 属性，width()/height() 是方法。"""
    try:
        r = ctrl.BoundingRectangle
        left, top = int(r.left), int(r.top)
        return (left, top, int(r.right) - left, int(r.bottom) - top)
    except Exception:
        return None


def _name(ctrl) -> str:
    try:
        return ctrl.Name or ""
    except Exception:
        return ""


def _auto_id(ctrl) -> str:
    try:
        return ctrl.AutomationId or ""
    except Exception:
        return ""


def collect_piles(win, max_depth: int = 12) -> List[Tuple[str, object, tuple]]:
    """收集 Pile_* 控件（不在 pile 内部继续下钻），返回 (automation_id, ctrl, rect)。"""
    found: List[Tuple[str, object, tuple]] = []
    stack = [(win, 0)]
    while stack:
        ctrl, depth = stack.pop()
        aid = _auto_id(ctrl)
        rect = _rect(ctrl)
        if aid.startswith("Pile_"):
            if rect:
                found.append((aid, ctrl, rect))
            continue
        if depth >= max_depth:
            continue
        try:
            children = ctrl.GetChildren()
        except Exception:
            continue
        for child in children:
            stack.append((child, depth + 1))
    return found


def _visible_cards(pile) -> List[Tuple[int, str, Tuple[int, int]]]:
    """pile 下的明牌：返回 [(top, name, (rank, suit))]，按 top 升序（顶牌在前）。"""
    out = []
    try:
        children = pile.GetChildren()
    except Exception:
        children = []
    for child in children:
        rect = _rect(child)
        parsed = parse_card_name(_name(child))
        if rect is None or parsed is None:
            continue
        out.append((rect[1], _name(child), parsed))
    out.sort(key=lambda item: item[0])
    return out


def _face_down_count(height: int, card_height: int, offset: int) -> int:
    if height < card_height * 0.8:
        return 0
    steps = (height - card_height) / float(offset)
    return 1 + int(round(steps))


def read_board(win, offset: int = PILE_OFFSET, verbose: bool = False) -> Board:
    """读取窗口内的蜘蛛牌局。失败时抛 ValueError（不返回半成品）。"""
    piles = collect_piles(win)
    tableau = [(aid, ctrl, rect) for aid, ctrl, rect in piles if aid.startswith("Pile_Tableau_")]
    face_down = [(aid, ctrl, rect) for aid, ctrl, rect in piles if aid.startswith("Pile_FaceDown_")]
    stock = [(aid, ctrl, rect) for aid, ctrl, rect in piles if aid.startswith("Pile_Stock_")]
    foundation = [(aid, ctrl, rect) for aid, ctrl, rect in piles if aid.startswith("Pile_Foundation_")]

    if len(tableau) != 10:
        raise ValueError("Tableau 列数 {0}，不是 10；先用 --tree 看结构".format(len(tableau)))
    if len(face_down) not in (0, 10):
        raise ValueError("FaceDown 堆数 {0}，既不是 10 也不是 0".format(len(face_down)))

    warnings: List[str] = []
    tableau.sort(key=lambda item: item[2][0])

    # 单张牌高度用真实明牌控件自校准（窗口缩放时会变）
    heights = [item[2][3] for item in tableau if item[2][3] > 0]
    card_height = min(heights) if heights else CARD_HEIGHT
    if card_height != CARD_HEIGHT and verbose:
        warnings.append("单张牌高度按实测用 {0}px（假设 {1}px）".format(card_height, CARD_HEIGHT))

    columns: List[List[int]] = []
    names_per_col: List[str] = []
    for _aid, ctrl, _rect_t in tableau:
        cards = _visible_cards(ctrl)
        columns.append([make_card(rank, suit, True) for _top, _n, (rank, suit) in cards])
        names_per_col.append(" ".join(n for _t, n, _p in cards))

    # FaceDown 按左边界对齐到列
    fd_by_col: Dict[int, int] = {}
    for _aid, ctrl, rect in face_down:
        idx = min(range(len(tableau)), key=lambda i: abs(tableau[i][2][0] - rect[0]))
        fd_by_col[idx] = rect[3]
    geometry = [_face_down_count(fd_by_col.get(i, 0), card_height, offset) for i in range(len(tableau))]

    stock_deals = 5
    if stock:
        match = _STOCK_RE.search(_name(stock[0][1]))
        if match:
            stock_deals = int(match.group(1))
        else:
            low = _name(stock[0][1]).lower()
            stock_deals = 0 if ("empty" in low or "no deals" in low) else 5
    completed = 0
    for _aid, ctrl, _rect_f in foundation:
        if "empty" not in _name(ctrl).lower():
            completed += 1

    visible_total = sum(len(col) for col in columns)
    expect_fd = DECK_TOTAL - visible_total - stock_deals * DEAL_SIZE - completed * SUIT_STACK_SIZE
    if expect_fd < 0:
        warnings.append("库存/收台数与明牌数矛盾（应得暗牌 {0} 张），按几何值处理".format(expect_fd))
        expect_fd = None

    face_down_counts = geometry
    total = visible_total + sum(geometry) + stock_deals * DEAL_SIZE + completed * SUIT_STACK_SIZE

    # 全局核对：offset 猜错会让暗牌总数对不上，扫一遍邻近 offset 找一个自洽的
    if expect_fd is not None and sum(geometry) != expect_fd:
        solved = None
        for cand in (offset, 21, 22, 23, 24, 20, 25, 26):
            trial = [_face_down_count(fd_by_col.get(i, 0), card_height, cand) for i in range(len(tableau))]
            if sum(trial) == expect_fd:
                solved = (cand, trial)
                break
        if solved:
            offset, face_down_counts = solved
            warnings.append("几何反推占地不符，已用 offset={0}px 校准暗牌张数".format(offset))
        else:
            warnings.append("暗牌张数反推合计 {0} 张，与账面应有 {1} 张不符，结果可能错位"
                            .format(sum(geometry), expect_fd))

    total = visible_total + sum(face_down_counts) + stock_deals * DEAL_SIZE + completed * SUIT_STACK_SIZE

    # 明牌全同花色 -> 1 花色；两种 -> 2；其余 4
    suits = {card >> 4 & 0x03 for col in columns for card in col}
    num_suits = 1 if len(suits) <= 1 else (2 if len(suits) == 2 else 4)

    board = Board(columns=columns, face_down=face_down_counts, stock_deals=stock_deals,
                  completed=completed, num_suits=num_suits, warnings=warnings, total_cards=total)
    if verbose:
        for idx, names in enumerate(names_per_col, 1):
            print("  列{0}: 暗{1} + [{2}]".format(idx, face_down_counts[idx - 1], names))
    return board


def to_game(board: Board):
    """转成 SpiderGame。

    顺序约定：``SpiderGame.cols[i][-1]`` 是顶牌（render 从列表末尾往前打印），
    而 ``Board.columns[i]`` 是"顶牌在前"。所以这里翻一次序；
    暗牌垫在列表最前面（最底层）。暗牌点数未知，用 A 占位，只看张数。
    """
    from .game import SpiderGame

    cols: List[List[int]] = []
    for col, fd in zip(board.columns, board.face_down):
        hidden = [make_card(1, 0, False) for _ in range(fd)]
        cols.append(hidden + list(reversed(col)))
    return SpiderGame.from_columns(
        cols,
        num_suits=board.num_suits,
        stock_size=board.stock_deals * DEAL_SIZE,
        completed=board.completed,
    )
