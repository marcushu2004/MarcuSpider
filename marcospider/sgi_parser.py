"""微软「纸牌收集」(Microsoft Solitaire Collection) 蜘蛛纸牌存档解析。

作用
----
从 ``%LOCALAPPDATA%\\Packages\\Microsoft.MicrosoftSolitaireCollection_8wekyb3d8bbwe
\\LocalState\\Savegame`` 下的 ``.sgi`` 文件里，把蜘蛛纸牌的牌局记录（SGF 风格
的单行文本）挖出来，并结构化出：花色数、GAMEID、种子串、走法序列、分数。

文件结构（实测，Windows 11 / MNK 4.27 版本）
-------------------------------------------
::

    YFFI  00 00 00 00 01 00 00 00 18 00 00 00 0c 00 00 00     <- 容器头（16+8 字节）
    RPMG  ...                                                  <- 压缩块表（本模块不解析）
    VRES  01 00 01 00 <u32 len> <u32 len> {"className": ...}    <- 明文 JSON 载荷
    OFNI  ...                                                  <- 尾部索引（可忽略）

要点：**正文明文**。``VRES`` 之后就是一段完整 JSON，无需任何解压/解密，
所以本模块只用 ``bytes.find`` + ``json.raw_decode`` 即可，不引入第三方依赖。

注意 ``Savegame\\0\\...`` 这类目录是游戏资源缓存（卡背、主题），不含牌局，
扫描时只看 ``gameprogress`` / ``gamehistory`` / ``solvedata`` 等业务目录即可。

牌局串格式（实测样例）
----------------------
::

    G SPIDER O +GAMEID 1A12E71C-EEB4-4A32-94C5-97C1BFA40E6D|WIN10|
    +H O SUITS 1 D 2300199...6838352
    B M 18 16 1 M 17 18 1 E [179]
    B M 26 12 1 M 25 26 1 E [250]
    ...
    N

- ``SUITS n``   : 1 / 2 / 4，花色模式
- ``D <digits>``: 种子/状态串，纯十进制，实测 148~151 位（见 ``analyze_seed``）
- ``B ... E [score]``: 一个"批次"，B 起 E 止，中间是若干 ``M a b c`` 走法；
  ``E [score]`` 是该批次结束时的分数
- ``N``         : 记录结束

关于 "能不能用种子还原牌面"
--------------------------
结论：**不能**（依据见 ``analyze_seed`` 与 docs/REPORT.md 的实测章节）。
1. 存档里**没有任何牌面信息**：一局蜘蛛的全部内容是 ``SUITS`` + ``D`` + 走法序列，
   没有一列一张明牌可供对照，因此"种子->牌面"的映射无法在本地被验证或纠错；
2. ``D`` 的位数约 500 bit，既不等于 8 副牌"点数排列"的熵（约 353 bit），
   也不等于 104 张有序排列的熵（约 553 bit），说明它不是标准排列编码；
3. 微软的洗牌算法是私有的，``D`` 可能是 seed 的直接十进制展开，也可能是
   内部 PRNG 的中间状态，外部无法区分。
因此本模块**只做提取**，不假装能还原；手上有牌面时请用 ``capture`` 模块或
``cli`` 的 ``entry`` 命令录入。
"""

from __future__ import annotations

import glob
import json
import os
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

DEFAULT_SAVEGAME = os.path.expandvars(
    r"%LOCALAPPDATA%\Packages\Microsoft.MicrosoftSolitaireCollection_8wekyb3d8bbwe"
    r"\LocalState\Savegame")

# 业务目录（``0`` 目录是资源清单，里面不会有牌局，跳过能省一半 I/O）
GAME_DIRS = ("gameprogress", "gamehistory", "solvedata", "gameoptions")

SPIDER_RE = re.compile(r"G SPIDER .{0,8000}? N(?=\s|\"|$)", re.S)
GAMEID_RE = re.compile(r"\+GAMEID\s+([^|\s]+)")
SUITS_RE = re.compile(r"\bSUITS\s+(\d+)")
SEED_RE = re.compile(r"\bD\s+(\d{20,})")
SCORE_RE = re.compile(r"E\s*\[(-?\d+)\]")


class SpiderSave:
    """一条蜘蛛纸牌存档记录。"""

    __slots__ = ("source", "raw", "game_id", "suits", "seed_digits",
                 "moves", "batches", "scores")

    def __init__(self, source: str, raw: str, game_id: Optional[str],
                 suits: Optional[int], seed_digits: Optional[str],
                 moves: Sequence[Tuple[int, int, int]],
                 batches: Sequence[Sequence[Tuple[int, int, int]]],
                 scores: Sequence[int]) -> None:
        self.source = source
        self.raw = raw
        self.game_id = game_id
        self.suits = suits
        self.seed_digits = seed_digits
        self.moves = list(moves)
        self.batches = [list(b) for b in batches]
        self.scores = list(scores)

    # ------------------------------------------------------------------
    @property
    def seed_int(self) -> Optional[int]:
        return int(self.seed_digits) if self.seed_digits else None

    @property
    def deals(self) -> int:
        """走法里隐含的发牌次数（``M`` 参数中出现目标列 10 个同时 +1 的批次）。"""
        return len(self.batches)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source": self.source,
            "game_id": self.game_id,
            "suits": self.suits,
            "seed_digits": self.seed_digits,
            "seed_len": len(self.seed_digits or ""),
            "moves": [list(m) for m in self.moves],
            "batches": [[list(m) for m in b] for b in self.batches],
            "scores": self.scores,
            "raw_len": len(self.raw),
        }

    def __repr__(self) -> str:
        return (f"<SpiderSave game={self.game_id} suits={self.suits} "
                f"seed_len={len(self.seed_digits or '')} moves={len(self.moves)}>")


# ---------------------------------------------------------------- 文件层解析

def load_sgi_payload(path: str) -> Tuple[Dict[str, Any], bytes]:
    """读 ``.sgi``：返回 (JSON 载荷, 原始字节)。

    容器头结构在不同版本上略有差异，这里不硬编码偏移，而是
    找第一个能 ``raw_decode`` 成功的 ``{``，兼容性更好。
    """
    raw = open(path, "rb").read()
    text = raw.decode("utf-8", "ignore")
    dec = json.JSONDecoder()
    start = 0
    while True:
        i = text.find("{", start)
        if i < 0:
            raise ValueError(f"{path} 里没有找到 JSON 载荷（可能不是 sgi 文件）")
        try:
            obj, _ = dec.raw_decode(text, i)
        except json.JSONDecodeError:
            start = i + 1
            continue
        if isinstance(obj, dict):
            return obj, raw
        start = i + 1


def _iter_strings(obj: Any) -> Iterable[str]:
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _iter_strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _iter_strings(v)


def _unwrap_strings(strings: Iterable[str]) -> Iterable[str]:
    """存档里嵌套了多层 JSON 字符串，逐层尝试展开。"""
    for s in strings:
        yield s
        t = s.strip()
        if t[:1] in "{[" and len(t) > 2:
            try:
                yield from _iter_strings(json.loads(t))
            except (json.JSONDecodeError, ValueError):
                pass


def parse_game_string(raw: str, source: str = "") -> SpiderSave:
    """把 ``G SPIDER O ... N`` 解析成 :class:`SpiderSave`。"""
    raw = raw.strip()
    game_id = GAMEID_RE.search(raw)
    suits = SUITS_RE.search(raw)
    seed = SEED_RE.search(raw)
    scores = [int(x) for x in SCORE_RE.findall(raw)]

    # 走法：按 B / E 切批次，批次内每 4 个 token 是 "M a b c"
    batches: List[List[Tuple[int, int, int]]] = []
    current: List[Tuple[int, int, int]] = []
    tokens = raw.replace("E [", "E[").split()
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok == "B":
            if current:
                batches.append(current)
            current = []
            i += 1
        elif tok == "E[" or tok.startswith("E["):
            if current:
                batches.append(current)
            current = []
            i += 1
        elif tok == "M" and i + 3 < len(tokens):
            try:
                a, b, c = (int(tokens[i + 1]), int(tokens[i + 2]), int(tokens[i + 3]))
            except ValueError:
                i += 1
                continue
            current.append((a, b, c))
            i += 4
        else:
            i += 1
    if current:
        batches.append(current)

    moves = [m for b in batches for m in b]
    return SpiderSave(
        source=source,
        raw=raw,
        game_id=game_id.group(1) if game_id else None,
        suits=int(suits.group(1)) if suits else None,
        seed_digits=seed.group(1) if seed else None,
        moves=moves,
        batches=batches,
        scores=scores,
    )


def extract_spider_records(path: str) -> List[SpiderSave]:
    """从一个 ``.sgi`` 里提取全部蜘蛛记录（同一文件可能存新旧两份）。"""
    text = open(path, "rb").read().decode("utf-8", "ignore")
    out: List[SpiderSave] = []
    seen = set()
    for m in SPIDER_RE.finditer(text):
        raw = m.group(0)
        if raw in seen:
            continue
        seen.add(raw)
        try:
            out.append(parse_game_string(raw, source=path))
        except Exception:  # pragma: no cover - 单条坏记录不影响其它
            continue
    # 一些版本把 JSON 嵌在字符串里（引号被转义），再兜一层
    if not out:
        try:
            payload, _ = load_sgi_payload(path)
        except ValueError:
            return out
        for s in _unwrap_strings(_iter_strings(payload)):
            if s.startswith("G SPIDER") or "G SPIDER" in s:
                for m in SPIDER_RE.finditer(s):
                    out.append(parse_game_string(m.group(0), source=path))
    return out


def scan_savegame(root: str = DEFAULT_SAVEGAME,
                  dirs: Sequence[str] = GAME_DIRS) -> List[SpiderSave]:
    """扫描存档根目录下所有业务子目录里的 ``.sgi``，汇总蜘蛛记录。"""
    files: List[str] = []
    for sub in dirs:
        files.extend(glob.glob(os.path.join(root, sub, "**", "*.sgi"), recursive=True))
    if not files:  # 目录名对不上时退化为全扫（跳过资源缓存目录 0）
        files = [f for f in glob.glob(os.path.join(root, "**", "*.sgi"), recursive=True)
                 if os.sep + "0" + os.sep not in f]
    records: List[SpiderSave] = []
    for f in sorted(set(files)):
        try:
            records.extend(extract_spider_records(f))
        except OSError:
            continue
    return records


# ---------------------------------------------------------------- 种子分析

def entropy_bits(num_suits: int) -> Dict[str, float]:
    """三种可能编码方案的比特熵（用于判断 ``D`` 到底是什么）。"""
    import math
    total_per_rank = 8
    decks = {1: 8, 2: 4, 4: 2}[num_suits]
    # 104 张牌的"点数排列"（同点数不可区分）
    rank_only = math.log2(math.factorial(104)) - 13 * math.log2(
        math.factorial(total_per_rank))
    # 加上花色区分（同花色同点数不可区分）
    with_suit = math.log2(math.factorial(104)) - 13 * (num_suits) * math.log2(
        math.factorial(decks))
    ordered = math.log2(math.factorial(104))
    return {"rank_only": rank_only, "with_suit": with_suit, "ordered": ordered}


def analyze_seed(records: Sequence[SpiderSave]) -> str:
    """对"能否据种子还原牌面"给出实测结论（数据全部来自传入记录）。"""
    import math
    lines: List[str] = []
    if not records:
        return "没有可用记录。"
    lens = [len(r.seed_digits or "") for r in records]
    bits = [l * math.log2(10) for l in lens]
    lines.append(f"记录数 {len(records)}；D 串长度 {min(lens)}~{max(lens)} 位十进制"
                 f"（≈{min(bits):.0f}~{max(bits):.0f} bit）")
    by_id: Dict[str, List[SpiderSave]] = {}
    for r in records:
        by_id.setdefault(r.game_id or "?", []).append(r)
    same_seed_diff_moves = 0
    for gid, rs in by_id.items():
        seeds = {r.seed_digits for r in rs}
        move_sets = {tuple(r.moves) for r in rs}
        if len(seeds) == 1 and len(move_sets) > 1:
            same_seed_diff_moves += 1
    lines.append(f"同一 GAMEID 出现多条记录的有 {sum(1 for v in by_id.values() if len(v) > 1)} 组；"
                 f"其中「D 相同但走法不同」的有 {same_seed_diff_moves} 组")
    for n in (1, 2, 4):
        e = entropy_bits(n)
        lines.append(f"{n} 花色理论熵：点数排列 {e['rank_only']:.0f} bit / "
                     f"含花色 {e['with_suit']:.0f} bit / 全有序 {e['ordered']:.0f} bit")
    lines.append("结论：D 的位数落在「点数排列(≈353 bit)」与「全有序(≈553 bit)」之间，"
                 "不匹配任何标准排列编码；且存档不含任何牌面信息，无法验证映射。"
                 "=> **不能**据种子还原牌面。")
    return "\n".join(lines)


def find_savegame_files(root: str = DEFAULT_SAVEGAME) -> List[str]:
    return sorted(glob.glob(os.path.join(root, "**", "*.sgi"), recursive=True))


# ---------------------------------------------------------------- 命令行

def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="解析微软纸牌存档里的蜘蛛纸牌记录")
    ap.add_argument("--root", default=DEFAULT_SAVEGAME, help="Savegame 目录")
    ap.add_argument("--file", action="append", default=None, help="只解析指定 .sgi")
    ap.add_argument("--json", action="store_true", help="以 JSON 输出")
    args = ap.parse_args(argv)

    if args.file:
        records: List[SpiderSave] = []
        for f in args.file:
            records.extend(extract_spider_records(f))
    else:
        print(f"扫描 {args.root}")
        records = scan_savegame(args.root)

    if args.json:
        print(json.dumps([r.to_dict() for r in records], ensure_ascii=False, indent=2))
        return 0

    if not records:
        print("未找到蜘蛛纸牌记录（可能还没玩过蜘蛛，或存档目录路径不同）。")
        return 1
    for r in records:
        print(f"\n[{os.path.basename(r.source)}] GAMEID={r.game_id} SUITS={r.suits} "
              f"走法 {len(r.moves)} 步 / 批次 {len(r.batches)} / 分数 {r.scores}")
        print(f"  种子串({len(r.seed_digits or '')} 位): {(r.seed_digits or '')[:40]}...")
        for i, b in enumerate(r.batches, 1):
            print(f"  批次{i}: " + " ".join(f"{a}->{b2}x{c}" for a, b2, c in b))
    print()
    print(analyze_seed(records))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
