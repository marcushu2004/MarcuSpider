"""探测微软纸牌的 UI Automation 树，判断能否直接从界面读到牌面。

背景：读微软蜘蛛纸牌的牌面有三条路，本脚本负责其中成本最低的一条的**前置验证**。

  1. 读存档 spider.sgi：只能读到花色数/种子/历史走法，**没有牌面**（已实测）；
  2. UI 自动化：微软纸牌是 UWP/XAML 应用，牌控件若带可读名称就有戏——本脚本验证；
  3. 截图模板匹配：需要牌面模板与分辨率标定，见 capture.py。

本脚本只读，不点击、不拖拽、不发牌，不影响正在进行的牌局。

用法（项目根目录）：
    python tools/uia_probe.py --tree             先看控件树结构
    python tools/uia_probe.py                    统计能解析出点数的牌
    python tools/uia_probe.py --names            只打印去重后的控件名
    python tools/uia_probe.py --save board.json  把识别结果写成 cli 可载入的牌局
    python -m marcospider.cli --load board.json --hint

依赖：pip install uiautomation
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from marcospider.cards import SUIT_SYMBOLS, compact, make_card, parse_card, parse_rank
from marcospider.cards import is_up as card_is_up
from marcospider.cards import rank as card_rank
from marcospider.cards import suit as card_suit

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

WINDOW_KEYWORDS = ("solitaire", "纸牌", "蜘蛛", "spider solitaire")
# 浏览器/编辑器标题里也会出现 solitaire（搜过攻略的都懂），按类名排掉。
WINDOW_EXCLUDE_CLASSES = (
    "mozilla", "chrome", "msedge", "firefox", "notepad", "vscode",
    "windowsterminal", "powershell", "cmd", "explorer",
)

RANK_WORDS = {
    "ace": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "jack": 11,
    "queen": 12, "king": 13,
}
SUIT_WORDS = {
    "spade": 0, "spades": 0, "heart": 1, "hearts": 1,
    "diamond": 2, "diamonds": 2, "club": 3, "clubs": 3,
    "黑桃": 0, "红桃": 1, "方块": 2, "梅花": 3,
}
SUIT_SYMBOL_MAP = {sym: i for i, sym in enumerate(SUIT_SYMBOLS)}


def parse_card_name(name, default_suit=None):
    """从控件名解析一张明牌，失败返回 None。故意不猜：读错一张，后面全错。"""
    if not name:
        return None
    text = str(name).strip()
    if not text:
        return None
    # 先把中文花色词与花色符号从正文里剥掉，剩下的才当点数候选，
    # 否则 "黑桃A" 这种连写形式拆不出点数。
    core = text
    for word in SUIT_WORDS:
        if any("\u4e00" <= ch <= "\u9fff" for ch in word):
            core = core.replace(word, " ")
    for sym in SUIT_SYMBOLS:
        core = core.replace(sym, " ")
    tokens = core.lower().replace(",", " ").replace("-", " ").replace("_", " ").split()

    suit = None
    for sym, idx in SUIT_SYMBOL_MAP.items():
        if sym in text:
            suit = idx
            break
    if suit is None:
        for word, idx in SUIT_WORDS.items():
            if word in text:
                suit = idx
                break
    if suit is None:
        for w in tokens:
            if w in SUIT_WORDS:
                suit = SUIT_WORDS[w]
                break
    if suit is None:
        for w in tokens:
            bare = w.strip("".join(SUIT_SYMBOLS))
            if bare in SUIT_WORDS:
                suit = SUIT_WORDS[bare]
                break

    rank = None
    for w in tokens:
        if w in RANK_WORDS:
            rank = RANK_WORDS[w]
            break
    if rank is None:
        for w in tokens:
            bare = w.strip("".join(SUIT_SYMBOLS))
            if bare.isdigit() and 1 <= int(bare) <= 13:
                rank = int(bare)
                break
    if rank is None:
        for w in tokens:
            bare = w.strip("".join(SUIT_SYMBOLS))
            if bare in ("a", "j", "q", "k", "t"):
                rank = parse_rank(bare)
                break
    if rank is None or suit is None:
        # 兜底交给 cards.parse_card，覆盖 "S10" 这类紧凑写法（首字符即花色）。
        try:
            return parse_card(text, default_suit)
        except Exception:
            return None
    return make_card(rank, suit, True)


# ---------------------------------------------------------------- UIA 遍历

def rect_of(ctrl):
    try:
        r = ctrl.BoundingRectangle
    except Exception:
        return None
    if r is None:
        return None
    try:
        left, top = int(r.left), int(r.top)
        width, height = int(r.width()), int(r.height())
    except Exception:
        return None
    if width <= 0 or height <= 0:
        return None
    return (left, top, width, height)


def describe(ctrl, depth):
    rec = {"depth": depth, "name": "", "type": "", "auto_id": "", "class": "", "rect": rect_of(ctrl)}
    for key, attr in (("name", "Name"), ("type", "ControlTypeName"),
                      ("auto_id", "AutomationId"), ("class", "ClassName")):
        try:
            rec[key] = str(getattr(ctrl, attr) or "")
        except Exception:
            rec[key] = ""
    return rec


def walk(ctrl, depth, max_depth, out):
    try:
        children = ctrl.GetChildren()
    except Exception:
        return
    for child in children:
        rec = describe(child, depth)
        rec["ctrl"] = child
        out.append(rec)
        if depth < max_depth:
            walk(child, depth + 1, max_depth, out)


def list_windows(limit=20):
    """打印当前所有可见窗口，--window 找不到目标时用它挑。"""
    import uiautomation as auto
    rows = []
    for win in auto.GetRootControl().GetChildren():
        try:
            title = (win.Name or "").strip()
            cls = (win.ClassName or "").strip()
            pid = win.ProcessId
        except Exception:
            continue
        if title:
            rows.append((pid, cls, title[:70]))
    return rows[:limit]


def find_window(match=None, pid=None):
    """按进程号 > 标题关键字找纸牌窗口，并排除浏览器等无关窗口。"""
    import uiautomation as auto
    for win in auto.GetRootControl().GetChildren():
        try:
            title = win.Name or ""
            cls = win.ClassName or ""
            win_pid = win.ProcessId
        except Exception:
            continue
        if pid is not None and win_pid != pid:
            continue
        cls_low = cls.lower()
        if any(bad in cls_low for bad in WINDOW_EXCLUDE_CLASSES):
            continue
        haystack = (title + " " + cls).lower()
        if match:
            if match.lower() not in haystack:
                continue
            return win, "{0} [pid={1}]".format(title.strip(), win_pid)
        for kw in WINDOW_KEYWORDS:
            if kw in haystack:
                return win, "{0} [pid={1}]".format(title.strip(), win_pid)
    return None, ""


def detect_suits(records):
    """从牌面里出现过的花色推断难度：只看出现过的花色数，不许猜。"""
    seen = set()
    for rec in records:
        card = rec.get("card")
        if card is not None:
            from marcospider.cards import suit as suit_of
            seen.add(suit_of(card))
    if not seen:
        return None
    if seen <= {0}:
        return 1
    if seen <= {0, 1}:
        return 2
    return 4


def cluster_columns(cards, gap_ratio=0.5, min_gap=40):
    """按 x 聚类成 10 列：同列的牌 x 基本重合，列与列之间有稳定间距。"""
    if not cards:
        return []
    ordered = sorted(cards, key=lambda r: r["rect"][0] + r["rect"][2] / 2.0)
    centers = [r["rect"][0] + r["rect"][2] / 2.0 for r in ordered]
    widths = sorted(r["rect"][2] for r in ordered)
    median_w = widths[len(widths) // 2]
    gap = max(median_w * gap_ratio, min_gap)

    groups: List[List[dict]] = [[ordered[0]]]
    for idx in range(1, len(ordered)):
        if centers[idx] - centers[idx - 1] > gap:
            groups.append([])
        groups[-1].append(ordered[idx])
    for g in groups:
        g.sort(key=lambda r: r["rect"][1])
    return groups


def print_records(records):
    for rec in records:
        box = rec["rect"] or (0, 0, 0, 0)
        rect_text = "{0},{1},{2},{3}".format(*box)
        print("{indent}[{type}] {name!r} id={aid!r} class={cls!r} rect=({rect})".format(
            indent="  " * rec["depth"], type=rec["type"], name=rec["name"],
            aid=rec["auto_id"], cls=rec["class"], rect=rect_text))


# ---------------------------------------------------------------- 自检

def self_test():
    """不依赖真实牌局的自检：名称解析、列切分、导出往返。

    这条带 --self-test 的路径是让 `python tools/uia_probe.py --self-test` 不进 CI
    也能证明"解析/分列/落盘"三段逻辑没坏，真窗口没开时才敢只怀疑 UIA 本身。
    """
    fails: List[str] = []

    def expect(name, cond, extra=""):
        print(("  [OK]   " if cond else "  [FAIL] ") + name + (" " + extra if not cond else ""))
        if not cond:
            fails.append(name)

    print("1) 牌面名称解析")
    cases = [
        ("Ace of Spades", 1, 0), ("King of Hearts", 13, 1), ("10 of Clubs", 10, 3),
        ("\u2660K", 13, 0), ("S10", 10, 0), ("10\u2660", 10, 0),
        ("\u9ed1\u6843A", 1, 0), ("\u65b9\u5757K", 13, 2), ("Queen of Diamonds", 12, 2),
    ]
    for text, want_rank, want_suit in cases:
        card = parse_card_name(text)
        ok = card is not None and card_rank(card) == want_rank and card_suit(card) == want_suit
        shown = compact([card], True) if card is not None else "None"
        expect("{0!r} -> {1}".format(text, shown), ok)
    for text in ("", "Spider", "Deal Cards", "New Game", "0 of Spades"):
        expect("拒绝非牌名 {0!r}".format(text), parse_card_name(text) is None)

    print("2) 列切分（10 列 x 5 张，暗牌在列底）")
    cards = []
    for i in range(10):
        for k in range(5):
            card = make_card(13 - k, 0, k > 0)
            cards.append({"name": compact([card], True),
                          "rect": (100 + i * 80, 200 + k * 30, 70, 96),
                          "card": card})
    groups = cluster_columns(cards)
    expect("切成 10 列", len(groups) == 10, "实际 {0} 列".format(len(groups)))
    expect("每列 5 张", all(len(g) == 5 for g in groups),
           "实际 {0}".format([len(g) for g in groups]))
    if groups:
        first = groups[0]
        expect("列底是暗牌", not card_is_up(first[0]["card"]), "首张应为背面")
        tops = [g[-1]["card"] for g in groups]
        expect("列顶是明牌", all(card_is_up(c) for c in tops))
        expect("列顶点数按发牌顺序为 9", all(card_rank(c) == 9 for c in tops))
    expect("花色数推断为 1", detect_suits(cards) == 1, "实际 {0}".format(detect_suits(cards)))

    print("3) 导出与回读")
    from marcospider.game import SpiderGame
    columns = [[r["card"] for r in g] for g in groups] if groups else []
    if len(columns) == 10:
        game = SpiderGame.from_columns(columns, num_suits=1, stock_size=50, completed=0)
        import tempfile
        path = os.path.join(tempfile.gettempdir(), "uia_probe_selftest.json")
        game.save(path)
        back = SpiderGame.load(path)
        expect("回读列数一致", len(back.cols) == 10)
        expect("回读暗牌数一致", back.face_down == game.face_down,
               "{0} vs {1}".format(back.face_down, game.face_down))
        expect("回读发牌次数一致", back.deals_left == 5)
        os.remove(path)
    else:
        expect("导出与回读", False, "列数不是 10，跳过")

    print("")
    if fails:
        print("自检失败 {0} 项: {1}".format(len(fails), fails))
        return 1
    print("自检全部通过")
    return 0


# ---------------------------------------------------------------- 主流程

def main(argv=None):
    ap = argparse.ArgumentParser(description="探测微软纸牌 UIA 树，看能不能直接读到牌面")
    ap.add_argument("--tree", action="store_true", help="打印完整控件树（先用它看结构）")
    ap.add_argument("--names", action="store_true", help="只打印去重后的控件名")
    ap.add_argument("--save", metavar="PATH", help="把识别结果写成 cli 可载入的牌局 JSON")
    ap.add_argument("--max-depth", type=int, default=12, help="控件树遍历深度上限")
    ap.add_argument("--suits", type=int, choices=(1, 2, 4), help="强制指定花色数，默认按识别结果推断")
    ap.add_argument("--deals-left", type=int, default=5, help="剩余发牌次数，默认 5（全新牌局）")
    ap.add_argument("--completed", type=int, default=0, help="已收台套数，默认 0")
    ap.add_argument("--window", metavar="TEXT", help="按标题子串指定窗口，默认自动找纸牌")
    ap.add_argument("--pid", type=int, help="按进程号指定窗口，最精确")
    ap.add_argument("--list", action="store_true", help="列出当前窗口，辅助定位纸牌窗口")
    ap.add_argument("--self-test", action="store_true", help="不依赖窗口的自检：解析/分列/导出往返")
    ap.add_argument("--structured", action="store_true",
                    help="按 Pile_* 结构读牌（推荐）：带暗牌张数、库存次数、收台数")
    args = ap.parse_args(argv)

    if args.self_test:
        return self_test()

    try:
        import uiautomation as auto  # noqa: F401
    except ImportError:
        print("缺少依赖：pip install uiautomation")
        return 2

    if args.list:
        for pid, cls, title in list_windows():
            print("pid={0:<7} class={1:<32} {2}".format(pid, cls[:32], title))
        return 0

    win, win_name = find_window(match=args.window, pid=args.pid)
    if win is None:
        print("没找到纸牌窗口。请先把微软纸牌开到前台并进入牌局；")
        print("若标题不含 solitaire/纸牌，用 --list 查窗口再 --pid 或 --window 指定。")
        print("")
        print("当前窗口：")
        for pid, cls, title in list_windows():
            print("  pid={0:<7} class={1:<28} {2}".format(pid, cls[:28], title))
        return 1
    print("窗口: {0}".format(win_name))

    if args.structured:
        from marcospider.uia_board import read_board, to_game

        print("[结构化读取] 按 Pile_* 分组解析")
        board = read_board(win, verbose=True)
        print("")
        print(board.summary())
        for item in board.warnings:
            print("  警告: {0}".format(item))
        game = to_game(board)
        print("")
        print(game.render())
        if args.save:
            game.save(args.save)
            print("")
            print("已写入 {0}".format(args.save))
            print("下一步: python -m marcospider.cli --load {0} --hint".format(args.save))
        return 0

    records: List[dict] = []
    walk(win, 0, args.max_depth, records)
    print("控件节点数: {0}".format(len(records)))

    if args.tree:
        print_records(records)
        return 0

    if args.names:
        seen = []
        for rec in records:
            name = rec["name"].strip()
            if name and name not in seen:
                seen.append(name)
        for name in seen:
            print(name)
        print("去重名称数: {0}".format(len(seen)))
        return 0

    cards, unknown = [], []
    for rec in records:
        card = parse_card_name(rec["name"]) if rec["rect"] else None
        if card is None:
            if rec["rect"] and ("card" in (rec["type"] or "").lower()
                                or "card" in (rec["auto_id"] or "").lower()):
                unknown.append(rec)
            continue
        rec["card"] = card
        cards.append(rec)

    print("解析出牌面: {0} 张 | 疑似牌控件但读不出点数: {1} 个".format(len(cards), len(unknown)))
    for rec in cards[:5]:
        print("  样例 {0!r} -> {1}".format(rec["name"], compact([rec["card"]], True)))

    if not cards:
        print("")
        print("结论：UIA 读不到牌面，这条路线不通。请改走截图模板匹配（capture.py），")
        print("或者用 --tree 确认牌控件是否暴露了别的属性（如 HelpText / LocalizedControlType）。")
        return 1

    groups = cluster_columns(cards)
    if len(groups) > 10:
        groups = sorted(groups, key=lambda g: len(g), reverse=True)[:10]
        groups.sort(key=lambda g: g[0]["rect"][0])
    print("识别到列数: {0}".format(len(groups)))
    for idx, group in enumerate(groups, 1):
        print("  列{0}: {1} 张  {2}".format(
            idx, len(group), " ".join(str(r["name"])[:12] for r in group[:4])))

    if len(groups) != 10:
        print("列数不是 10，牌局结构对不上，不写文件。先用 --tree 看坐标是否符合预期。")
        return 1

    num_suits = args.suits or detect_suits(cards)
    if num_suits is None:
        print("推断不出花色数，请用 --suits 指定。")
        return 1

    from marcospider.game import SpiderGame

    columns = []
    for group in groups:
        col = []
        for rec in group:
            col.append(rec["card"])
        columns.append(col)
    if unknown:
        print("提示：有 {0} 个牌控件读不出点数，已跳过。若数量不等于暗牌数，牌局会错位。".format(len(unknown)))

    game = SpiderGame.from_columns(
        columns,
        num_suits=num_suits,
        stock_size=args.deals_left * 10,
        completed=args.completed,
    )
    print("")
    print("[UIA 识别结果] 花色数 {0}".format(num_suits))
    print(game.render())

    if args.save:
        game.save(args.save)
        print("")
        print("已写入 {0}".format(args.save))
        print("下一步: python -m marcospider.cli --load {0} --hint".format(args.save))
    return 0


if __name__ == "__main__":
    sys.exit(main())
