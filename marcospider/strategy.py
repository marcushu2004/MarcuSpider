"""MarcuSpider v2.1 决策引擎：静态评估 + 有限宽度/深度前瞻 + 滑动窗口去重 + 同局重启。

设计动机（v2.0 的实测教训）
--------------------------
v2.0 的 ``autoplay.play_game`` 用**全历史状态去重**（``seen`` 集合记录本局出现过
的所有局面）来防死循环。这在单花色下勉强能用（胜率 35%），但在 2/4 花色下是
致命的：

* 多花色必须"临时腾挪"——先把 ♥Q 搬到别处，腾出位置接 ♦J，再把 ♥Q 搬回来。
  这种走法一定会回到"看起来差不多"的局面，全历史去重直接把这类唯一出路判为
  非法，于是策略只剩"发牌"，发完 5 次就死。
* 实测 v2.0 死局率 28% / 75% / 93%（1/2/4 花色），胜率 35% / 3% / 0%。

v2.1 的四处改动
---------------
1. **滑动窗口去重**：只禁止"最近 ``window`` 步内出现过"的局面，外加每个局面的
   出现次数上限 ``repeat_cap``。既能挡住 A->B->A 这类短循环，又允许跨越窗口
   的回溯腾挪。
2. **前瞻搜索**：每个候选动作先算 1-ply 静态增量，再对前 ``search_candidates``
   个动作做**定宽 beam**（宽度 ``width``、深度 ``depth``、每层分支 ``branch``）
   滚动到若干层之后的局面，用叶子评估修正动作价值。全程受 ``step_budget``
   约束，实测单步 P95 远低于 1 秒。
3. **评分显式区分同花/异花接续**：同花相邻递减按段长递增计分（``w_same_adj`` +
   ``w_same_slope``），异花相邻只给很小的分（``w_cross_adj``），并额外惩罚同一
   花色散落在过多列（``w_frag``）。
4. **空列在 stock 归零前后不同价**：还有库存时空列只值 ``w_empty_stock``（而且
   有空列时按微软规则根本不能发牌，所以囤空列反而拖慢节奏）；库存耗尽后空列是
   唯一能"装配" K..A 的位置，价值提到 ``w_empty_stock0``。
5. **同局重启**：同一牌局用不同平局扰动（``noise``）重打 ``restarts`` 次，取最好
   结果。这是提升胜率最直接的手段——蜘蛛纸牌的启发式平局极多，换一个平局打破
   顺序常常就是"能赢/不能赢"的差别。
"""

from __future__ import annotations

import multiprocessing as mp
import random
import time
from collections import Counter, deque
from dataclasses import asdict, dataclass, replace
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .cards import RANK_MAX, is_up, rank, suit
from .game import COLUMNS, DEAL, SETS_TO_WIN, Move, SpiderGame, tail_run_len

WIN_SCORE = 1e7


def _pruned_moves(game: SpiderGame) -> List[Move]:
    """搜索内层用的精简动作集：每个 (src,dst) 只保留"整段"与"单张"两种搬法。

    ``legal_moves`` 会为后缀长度 1..run 都生成动作，展开到搜索里代价翻倍而这些
    中间长度极少是最优解，因此内层只用两个端点；根节点仍用完整集合。
    """
    cols = game.cols
    tops = [rank(c[-1]) if c else 0 for c in cols]
    moves: List[Move] = []
    for s in range(COLUMNS):
        col = cols[s]
        if not col or not is_up(col[-1]):
            continue
        run = tail_run_len(col)
        counts = (run,) if run == 1 else (run, 1)
        for count in counts:
            head = rank(col[-count]) + 1
            for d in range(COLUMNS):
                if d == s:
                    continue
                if cols[d]:
                    if tops[d] == head:
                        moves.append(Move(s, d, count))
                else:
                    moves.append(Move(s, d, count))
    return moves


# ---------------------------------------------------------------- 配置

@dataclass(frozen=True)
class StrategyConfig:
    """策略超参。所有权重集中在此，便于用基准脚本做网格对比。"""

    # ---- 静态评估权重
    w_completed: float = 3000.0     # 每收一叠（13 张）
    w_face_down: float = 12.0       # 每张未翻开的暗牌
    w_empty_stock: float = 3.0      # 还有库存时，一个空列的价值（很低）
    w_empty_stock0: float = 45.0    # 库存耗尽后，一个空列的价值（装配位）
    w_same_adj: float = 8.0         # 同花相邻递减（真正的"接续"）
    w_same_slope: float = 2.5       # 同花段每多一张的递增权重
    w_cross_adj: float = 1.0        # 异花相邻递减（能搬但不成套，只给很小分）
    w_anchor_k: float = 10.0        # 同花段以 K 开头（离收台最近）
    w_frag: float = 2.0             # 同一花色每多散落一列的罚分
    w_buried: float = 7.0           # 暗牌上方每多一段"要单独搬走"的断点的罚分
    w_run: float = 4.0              # 每列最长同花递减段的每张价值（单花色）
    w_run_hi: float = 8.0           # 段长超过 5 之后每张的额外价值（凑叠需要长段）
    # 多花色下"长同花段"的额外奖励系数。实测（2 花色 4 局对照）：w_run/w_run_hi
    # 全开会让引擎为了拼长段把暗牌柱压死，翻牌数从 22.8 掉到 17.8、收台从 0.25 掉到 0；
    # 因为多花色里长段本身已有 w_same_adj/w_same_slope/w_anchor_k 计价，额外凸奖励
    # 的边际收益被"压死暗牌"的代价吃掉了。所以多花色下默认关闭这层凸奖励。
    w_run_multi_scale: float = 0.0
    w_move_extra: float = 0.6       # 多搬一张的微罚，抑制无意义整段游走

    # ---- 前瞻搜索
    root_candidates: int = 10       # 1-ply 之后保留的候选数
    search_candidates: int = 3      # 进入 beam 前瞻的候选数
    width: int = 3                  # beam 宽度
    depth: int = 2                  # 前瞻层数（更深的部分交给 find_plan）
    branch: int = 3                 # 每层每个状态展开的分支数
    step_budget: float = 0.06       # 浅层前瞻预算（秒）
    search_gap: float = 12.0        # 首选领先次选超过该值时跳过前瞻（结论已明确）
    # ---- "挖掘规划"（BFS 找"若干步内能翻牌/收台"的最短走法序列）
    plan_nodes: int = 5000          # 单次规划的节点预算
    plan_depth: int = 20            # 规划的最大步数（多花色挖牌动辄需要 10+ 步）
    plan_budget: float = 0.30       # 单次规划的时间预算（秒），仍远低于 1s 上限
    plan_cooldown: int = 1          # 规划失败后至少间隔几步再试，避免每步都烧预算
    # 残局（库存发完）时挖牌/凑叠是唯一出路，值得给更大预算；仍远小于 1s 上限
    endgame_nodes: int = 16000
    endgame_depth: int = 32
    endgame_budget: float = 0.60

    # ---- 去重（替代 v2.0 的全历史去重）
    window: int = 24                # 滑动窗口长度（步）
    repeat_cap: int = 2             # 同一局面最多被进入几次

    # ---- 发牌 / 死局
    deal_stall: int = 6             # 兼容字段：v2.0 的"停滞 N 步才发牌"阈值（v2.1 不再使用）
    deal_threshold: float = 0.0     # 兼容字段：视为"无正收益"的分数线
    no_progress_cap: int = 60       # 库存为空时，连续多少步没有翻牌/收台就判死局

    # ---- 同局重启
    restarts: int = 3
    noise: float = 12.0             # 重启时的平局扰动幅度
    seed: int = 20261127
    max_steps: int = 1200


DEFAULT_CONFIG = StrategyConfig()


# ---------------------------------------------------------------- 静态评估

# 单列评估缓存：列内容 -> (列内接续得分, 出现花色的位掩码, 暗牌张数)。
# beam 搜索中每步只改动 2 列，缓存命中率通常在 70% 以上，是整个引擎能进
# "单步百毫秒内"的关键。缓存键只含列内容，不含任何权重，因此对所有配置通用；
# 权重在 evaluate 里乘——为了避免把权重写进缓存，_col_info 只返回"计数型"特征。
_COL_CACHE: Dict[Tuple[int, ...], Tuple] = {}
_COL_CACHE_LIMIT = 150_000


def _col_info(col: Sequence[int]) -> Tuple:
    """一列的原始特征（与权重无关，可跨配置缓存）。

    返回 ``(same_pairs, same_len_weighted, cross_pairs, anchor_len, mask, face_down,
    immovable)``：
    * ``same_pairs``：同花相邻递减的对数；
    * ``same_len_weighted``：sum(段内同花对数 * 该对所处的段内序号)，用来实现"段越长越值钱"；
    * ``cross_pairs``：异花相邻递减的对数；
    * ``anchor_len``：列底以 K 起头的同花递减段长度（<3 记 0）；
    * ``mask``：该列出现过的花色位掩码（只统计正面牌）；
    * ``face_down``：暗牌张数；
    * ``immovable``：暗牌上方那叠正面牌被切成几段同花递减段，段数减一（0 表示
      "一次就能整段搬走"）。它就是挖出这根列暗牌的代价，多花色下这个值一高，
      这根列的暗牌基本等于永久压死。
    """
    key = tuple(col)
    hit = _COL_CACHE.get(key)
    if hit is not None:
        return hit

    same_pairs = 0
    same_len_weighted = 0
    cross_pairs = 0
    mask = 0
    face_down = 0
    run = 0
    longest_run = 0
    prev = None
    for card in col:
        if not is_up(card):
            face_down += 1
            run = 0
            prev = None
            continue
        mask |= 1 << suit(card)
        if prev is not None and rank(prev) == rank(card) + 1:
            if suit(prev) == suit(card):
                run += 1
                same_pairs += 1
                same_len_weighted += run
                if run > longest_run:
                    longest_run = run
            else:
                cross_pairs += 1
                run = 0
        else:
            run = 0
        prev = card

    # 暗牌上方的正面牌：只有整段都是同花递减时才能一次搬走（=还有挖牌希望）
    n_col = len(col)
    above_down = 0
    for i in range(n_col - 1, -1, -1):
        if is_up(col[i]):
            above_down += 1
        else:
            break
    tail_same = 1 if above_down else 0
    for i in range(n_col - 1, n_col - above_down, -1):
        if suit(col[i]) == suit(col[i - 1]) and rank(col[i - 1]) == rank(col[i]) + 1:
            tail_same += 1
        else:
            break
    # 暗牌上方那叠正面牌被切成了几段"同花递减段"——每段要一次搬走，
    # 段数就是"挖出这根列暗牌"的代价（多花色下动辄 3~5 段，几乎等于压死）。
    segs = 1 if above_down else 0
    for i in range(n_col - above_down + 1, n_col):
        if not (suit(col[i]) == suit(col[i - 1]) and rank(col[i - 1]) == rank(col[i]) + 1):
            segs += 1
    immovable = max(0, segs - 1)

    # 列底以 K 起头的同花递减段
    anchor_len = 0
    if col and is_up(col[0]) and rank(col[0]) == RANK_MAX:
        anchor_len = 1
        for i in range(1, len(col)):
            a, b = col[i - 1], col[i]
            if is_up(a) and is_up(b) and suit(a) == suit(b) and rank(a) == rank(b) + 1:
                anchor_len += 1
            else:
                break
        if anchor_len < 3:
            anchor_len = 0

    info = (same_pairs, same_len_weighted, cross_pairs, anchor_len, mask, face_down,
            immovable, longest_run)
    if len(_COL_CACHE) > _COL_CACHE_LIMIT:
        _COL_CACHE.clear()
    _COL_CACHE[key] = info
    return info


def evaluate(game: SpiderGame, cfg: StrategyConfig = DEFAULT_CONFIG) -> float:
    """静态局面评估。

    评分构成（顺序即重要性）：
    1. 已收台叠数（胜利进度，绝对主导）；
    2. 暗牌张数（翻开暗牌是唯一不可逆的进度）；
    3. 空列（**按库存是否耗尽取不同权重**）；
    4. 列内相邻接续（**同花高权重 + 段长递增，异花只给极小分**）；
       以及每列最长同花递减段的长度（``w_run`` / ``w_run_hi``）；
    5. 同花色分散度（同花色散落在越多列，越难拼成 K..A）。
    """
    if game.completed >= SETS_TO_WIN:
        return WIN_SCORE

    w_same = cfg.w_same_adj
    w_slope = cfg.w_same_slope
    w_cross = cfg.w_cross_adj
    w_anchor = cfg.w_anchor_k

    score = cfg.w_completed * game.completed
    run_scale = 1.0 if game.num_suits <= 1 else cfg.w_run_multi_scale
    empty = 0
    down = 0
    buried = 0
    s0 = s1 = s2 = s3 = 0
    for col in game.cols:
        if not col:
            empty += 1
            continue
        (same_pairs, same_len, cross_pairs, anchor_len, mask, fd, immovable,
         longest_run) = _col_info(col)
        score += same_pairs * w_same + same_len * w_slope + cross_pairs * w_cross
        if anchor_len:
            score += w_anchor + w_slope * anchor_len
        # 最长同花递减段：凑成一整叠 K..A 必须靠长段，所以对长段给"凸"奖励
        # （多花色下按 w_run_multi_scale 缩水，见 StrategyConfig 的说明）
        if run_scale:
            score += run_scale * (cfg.w_run * longest_run
                                  + cfg.w_run_hi * max(0, longest_run - 5))
        down += fd
        buried += immovable
        if mask & 1:
            s0 += 1
        if mask & 2:
            s1 += 1
        if mask & 4:
            s2 += 1
        if mask & 8:
            s3 += 1

    score -= cfg.w_face_down * down + cfg.w_buried * buried
    score -= cfg.w_frag * ((s0 - 1 if s0 else 0) + (s1 - 1 if s1 else 0)
                           + (s2 - 1 if s2 else 0) + (s3 - 1 if s3 else 0))
    score += (cfg.w_empty_stock0 if not game.stock else cfg.w_empty_stock) * empty
    return score


# ---------------------------------------------------------------- 动作特征

def move_features(game: SpiderGame, move: Move) -> Dict[str, object]:
    """动作的语义特征，用于给建议配文字说明（不参与打分）。"""
    s, d, n = move
    src = game.cols[s]
    dst = game.cols[d]
    col_after = len(src) - n
    feats: Dict[str, object] = {
        "count": n,
        "flip": col_after > 0 and not is_up(src[col_after - 1]),
        "empty_src": col_after == 0,
        "empty_dst": not dst,
        "same_suit": bool(dst) and suit(dst[-1]) == suit(src[len(src) - n]),
        "rank": rank(src[len(src) - n]),
        "suit": suit(src[len(src) - n]),
    }
    # 是否直接收台：目标列尾补成 K..A
    if len(dst) + n >= 13 and rank(src[-1]) == 1:
        the_suit = suit(src[-1])
        ok = True
        for i in range(13):
            if i < n:
                card = src[len(src) - 1 - i]
            else:
                j = i - n
                if j >= len(dst):
                    ok = False
                    break
                card = dst[len(dst) - 1 - j]
            if rank(card) != i + 1 or suit(card) != the_suit or not is_up(card):
                ok = False
                break
        feats["collects"] = ok
    else:
        feats["collects"] = False
    return feats


def feature_note(feats: Dict[str, object]) -> str:
    parts: List[str] = []
    if feats.get("collects"):
        parts.append("直接收台")
    if feats.get("flip"):
        parts.append("翻开暗牌")
    if feats.get("empty_src"):
        parts.append("腾出空列")
    if feats.get("empty_dst"):
        parts.append("占用空列")
    elif feats.get("same_suit"):
        parts.append("同花接续")
    else:
        parts.append("异花接续")
    return "、".join(parts)


# ---------------------------------------------------------------- 策略

class Candidate:
    """一个候选动作及其分析结果（评分、文字说明、是否带来真实进度）。"""

    __slots__ = ("score", "delta", "move", "note", "gain", "keys")

    def __init__(self, score: float, move: Move, note: str, gain: bool) -> None:
        self.score = score
        self.delta = score      # 1-ply 静态增量（不含前瞻修正）
        self.move = move
        self.note = note
        self.gain = gain        # 立即或前瞻内能收台/翻牌（真实进度）
        self.keys: List[Tuple] = []

    def __repr__(self) -> str:  # pragma: no cover
        return f"<Cand {self.move} {self.score:.1f} gain={self.gain}>"


class Policy:
    """打分 + 前瞻的决策器（无状态，可被多局复用）。"""

    def __init__(self, cfg: StrategyConfig = DEFAULT_CONFIG,
                 rng: Optional[random.Random] = None) -> None:
        self.cfg = cfg
        self.rng = rng or random.Random(cfg.seed)

    # -------------------------------------------------- 候选分析

    def analyze(self, game: SpiderGame, deadline: Optional[float] = None,
                noise: float = 0.0, with_search: bool = True) -> List[Candidate]:
        """对所有合法动作做 1-ply 打分，并对靠前的候选做浅层 beam 前瞻。

        分工（v2.1 的设计）
        ------------------
        * **本函数**：给"能翻牌/收台"的走法排序，选出当下最好的一步（成本毫秒级）；
        * **``find_plan``**：当没有任何走法能立刻翻牌时，用 BFS 找"若干步腾挪后
          能翻牌/收台"的最短序列 —— 这是 v2.0 缺的那一半能力。v2.0 只知道贪心
          和"停滞就发牌"，所以会在布局阶段烧光 5 次发牌机会，把死局率推到
          28%/75%/93%。

        ``gain`` 表示"这一步（或浅层前瞻可见的 1~2 步内）能翻开暗牌 / 收走一叠"。
        """
        cfg = self.cfg
        base = evaluate(game, cfg)
        base_down = game.face_down
        base_done = game.completed
        cands: List[Candidate] = []
        for m in game.legal_moves():
            child = game.clone()
            child.do_move(m)
            delta = evaluate(child, cfg) - base - cfg.w_move_extra * (m.count - 1)
            gain = child.completed > base_done or child.face_down < base_down
            cands.append(Candidate(delta, m, feature_note(move_features(game, m)), gain))
        if not cands:
            return []
        if noise:
            for c in cands:
                c.score += self.rng.random() * noise
        cands.sort(key=lambda c: -c.score)

        if not (with_search and deadline is not None and len(cands) > 1):
            return cands

        # ---- 浅层前瞻：首选明显领先时跳过
        decisive = cands[0].score >= cfg.w_completed or \
            (cands[0].score - cands[1].score) >= cfg.search_gap
        if not decisive:
            for c in cands[: cfg.search_candidates]:
                if time.perf_counter() >= deadline:
                    break
                child = game.clone()
                child.do_move(c.move)
                leaf_eval, leaf_down, leaf_done = self._beam(child, deadline)
                # 1-ply 增量与前瞻叶子增益混合：前者确定，后者代表潜力
                c.score = c.delta * 0.4 + (leaf_eval - base)
                if leaf_done > base_done or leaf_down < base_down:
                    c.gain = True
            cands.sort(key=lambda c: -c.score)

        return cands

    def rank_moves(self, game: SpiderGame, deadline: Optional[float] = None,
                   noise: float = 0.0,
                   with_search: bool = True) -> List[Tuple[float, Move, str]]:
        """``analyze`` 的轻量视图：``(score, move, note)`` 降序，供 CLI/求解器使用。"""
        return [(c.score, c.move, c.note) for c in
                self.analyze(game, deadline, noise, with_search)]

    # -------------------------------------------------- beam 前瞻

    def _beam(self, game: SpiderGame, deadline: float,
              depth: Optional[int] = None, width: Optional[int] = None,
              branch: Optional[int] = None) -> Tuple[float, int, int]:
        """从 ``game`` 出发做定宽 beam 搜索。

        返回最优叶子上的 ``(评估分, 暗牌张数, 已收台数)``。纯 beam、无回溯、
        无置换表，成本严格受 ``depth * width * branch`` 与 ``deadline`` 双重约束；
        每层展开前先用 1-ply 静态分粗排，只保留前 ``branch`` 个分支。
        """
        cfg = self.cfg
        depth = cfg.depth if depth is None else depth
        width = cfg.width if width is None else width
        branch = cfg.branch if branch is None else branch
        beam: List[Tuple[float, SpiderGame]] = [(evaluate(game, cfg), game)]
        best = (beam[0][0], game.face_down, game.completed)
        for _ in range(depth):
            nxt: List[Tuple[float, SpiderGame]] = []
            for _, g in beam:
                if time.perf_counter() >= deadline:
                    break
                for m in _pruned_moves(g):
                    c = g.clone()
                    c.do_move(m)
                    nxt.append((evaluate(c, cfg), c))
            if not nxt:
                break
            nxt.sort(key=lambda x: -x[0])
            beam = nxt[:width]
            v, g = beam[0]
            if v > best[0]:
                best = (v, g.face_down, g.completed)
            elif v >= WIN_SCORE:
                best = (v, g.face_down, g.completed)
                break
        return best

    # -------------------------------------------------- 单步决策

    def decide(self, game: SpiderGame, cands: Sequence[Candidate],
               stall: int = 0) -> Tuple[str, Optional[Move], float]:
        """在已分析好的候选里做最终决策，返回 ``(kind, move, score)``。

        规则（相对 v2.0 的关键改动）：
        1. 有"真实进度"的候选（收台 / 翻牌，或前瞻 ``depth`` 层内能做到）→ 走最优那个；
        2. 没有真实进度但还能发牌 → **直接发牌**，而不是继续无意义腾挪；
           v2.0 是"停滞 N 步后发牌"，实战中会先把自己摆烂几十步；
        3. 库存已空 → 只能靠腾挪，取最优（是否死局由外层步数与窗口去重共同判定）。
        """
        if not cands:
            return ("deal", None, 0.0) if game.can_deal() else ("stuck", None, 0.0)
        gains = [c for c in cands if c.gain]
        if gains:
            best = gains[0]
            return "move", best.move, best.score
        if game.can_deal():
            return "deal", None, cands[0].score
        return "move", cands[0].move, cands[0].score


# ---------------------------------------------------------------- 状态指纹

def state_key(game: SpiderGame) -> Tuple:
    """对局内状态指纹：列内容 + 库存张数 + 收台数（不做列排序，保留位置信息）。

    暗牌的真实点数不影响任何规则（永远不可见、不参与收台判定），统一抹成 0，
    这样"暗牌点数未知"的手录局面与真实局面也不会被误判成不同状态。
    """
    return (
        tuple(tuple(c if is_up(c) else 0 for c in col) for col in game.cols),
        len(game.stock),
        game.completed,
    )


# ---------------------------------------------------------------- 对局循环

def find_plan(game: SpiderGame, cfg: StrategyConfig = DEFAULT_CONFIG,
              deadline: Optional[float] = None,
              nodes: Optional[int] = None, depth: Optional[int] = None,
              rng: Optional[random.Random] = None,
              goal: str = "progress") -> Optional[List[Move]]:
    """BFS 搜索"最短走法序列"，目标是**翻出一张暗牌或收走一叠**。

    为什么需要它
    ------------
    beam 前瞻只能回答"未来 k 层哪条线评分最高"，而牌局里真正的问题是"哪几步
    能把压住暗牌的那叠牌挪走"——这是一个**最短路径**问题，BFS 比 beam 合适得多：
    它保证找到的是步数最少的翻牌方案，且天然带状态去重。

    ``goal`` 两种取值：

    * ``"progress"``（默认）：目标是翻出暗牌或收走一叠；
    * ``"empty"``：目标是**腾出一个空列**。多花色里空列是凑 K..A 的唯一装配位
      （收台才会产生空列，而收台又需要装配位，是个鸡生蛋问题），所以单独把
      "清空一根短列"当成一个可搜索的子目标 —— 先挖到底、再把残余牌接走，是
      人类玩家的标准起手，也是 v2.2 给 2/4 花色补的那一环。

    实现细节：逐层 BFS，每层内按 1-ply 静态增量排序（先试看起来更好的走法，
    更快撞到目标），用 ``state_key`` 去重，受节点/深度/时间三重预算约束。
    找不到就返回 ``None``，由调用方退回"发牌 / 贪心腾挪"。
    """
    cfg = cfg or DEFAULT_CONFIG
    nodes = cfg.plan_nodes if nodes is None else nodes
    depth = cfg.plan_depth if depth is None else depth
    deadline = deadline or (time.perf_counter() + cfg.plan_budget)
    rng = rng or random.Random(cfg.seed)

    base_down = game.face_down
    base_done = game.completed
    base_empty = sum(1 for c in game.cols if not c)
    want_empty = goal == "empty"
    # 快速指纹：BFS 每层要建几千个，用 state_key（含暗牌抹零的逐张判断）太贵，
    # 这里直接用列内容的元组——规划只做"可达性"，不需要抹平暗牌。
    def _key(g: SpiderGame) -> Tuple:
        return (tuple(map(tuple, g.cols)), len(g.stock), g.completed)

    seen = {_key(game)}
    frontier: List[Tuple[SpiderGame, List[Move]]] = [(game, [])]
    visited = 1

    for _ in range(depth):
        if not frontier or visited >= nodes or time.perf_counter() >= deadline:
            break
        nxt: List[Tuple[float, SpiderGame, List[Move]]] = []
        for g, path in frontier:
            scored = []
            for m in _pruned_moves(g):
                c = g.clone()
                c.do_move(m)
                if want_empty:
                    if base_empty == 0 and any(not col for col in c.cols):
                        return path + [m]
                elif c.completed > base_done or c.face_down < base_down:
                    return path + [m]
                scored.append((evaluate(c, cfg), c, m))
            scored.sort(key=lambda x: -x[0])
            for sc, c, m in scored:
                k = _key(c)
                if k in seen:
                    continue
                seen.add(k)
                visited += 1
                nxt.append((sc, c, path + [m]))
                if visited >= nodes or time.perf_counter() >= deadline:
                    break
            if visited >= nodes or time.perf_counter() >= deadline:
                break
        nxt.sort(key=lambda x: -x[0])
        frontier = [(c, p) for _, c, p in nxt]
    return None


def play_game(game: SpiderGame, cfg: StrategyConfig = DEFAULT_CONFIG,
              max_steps: Optional[int] = None,
              policy: Optional[Policy] = None,
              rng: Optional[random.Random] = None,
              noise: float = 0.0,
              window: Optional[int] = None,
              repeat_cap: Optional[int] = None,
              verbose: bool = False) -> Dict[str, object]:
    """用 v2.1 策略把一局打完，返回可直接 JSON 化的对局记录。

    决策循环（按优先级）
    -------------------
    1. **执行未完成的挖掘计划**（``find_plan`` 输出的走法序列逐条执行）；
    2. 有"真实进度"候选（能翻牌 / 收台）→ 取最优；
    3. 运行 BFS 挖掘规划，找到"若干步内能翻牌"的最短序列 → 缓存并执行第一步；
    4. 仍无进展且允许发牌 → 发牌；
    5. 库存已空 → 贪心腾挪（受窗口去重与无进展上限约束）。

    去重策略（v2.0 -> v2.1 的核心差异）
    ----------------------------------
    v2.0 用 ``seen`` 记录本局所有出现过的局面并永久禁止重入，等价于"把回溯腾挪
    写成非法动作"，2/4 花色下几乎必然死局。v2.1 改成
    **滑动窗口 + 重复次数上限**：

    * ``recent`` 只保留最近 ``window`` 步（默认 24）的状态指纹 —— 挡 A→B→A 短循环；
    * ``counts`` 限制同一指纹整局最多进入 ``repeat_cap`` 次（默认 2）—— 挡长周期绕圈；
    * 两者都拦不住时先尝试"只受重复上限约束"的回溯（计入 ``backtracks``）。
    """
    cfg = cfg or DEFAULT_CONFIG
    policy = policy or Policy(cfg, rng or random.Random(cfg.seed))
    rng = rng or policy.rng
    max_steps = cfg.max_steps if max_steps is None else max_steps
    window_len = cfg.window if window is None else window
    cap = cfg.repeat_cap if repeat_cap is None else repeat_cap

    t0 = time.perf_counter()
    recent: deque = deque(maxlen=max(1, window_len))
    counts: Counter = Counter()
    key0 = state_key(game)
    recent.append(key0)
    counts[key0] = 1

    steps = 0
    deals_used = 0
    slowest = 0.0
    backtrack = 0
    since_progress = 0
    plan: List[Move] = []
    plans_found = 0
    plan_blocked = 0        # 冷却计数：>0 时本步不做 BFS 规划

    def _state_key_after(mv: Move) -> Tuple:
        child = game.clone()
        child.do_move(mv)
        return state_key(child)

    while steps < max_steps and not game.won:
        t_start = time.perf_counter()
        deadline = t_start + cfg.step_budget
        legal = {(m.src, m.dst, m.count): m for m in game.legal_moves()}

        def accept(mv: Move, level: int = 0) -> bool:
            """level 0=窗口+次数上限；1=只查次数上限（允许跨窗口回溯）；2=不再去重。"""
            if (mv.src, mv.dst, mv.count) not in legal:
                return False
            if level >= 2:
                return True
            k = _state_key_after(mv)
            if level == 0 and k in recent:
                return False
            return counts[k] < cap

        chosen: Optional[Move] = None

        # 1) 继续执行既有计划
        if plan:
            if accept(plan[0]):
                chosen = plan.pop(0)
            else:
                plan.clear()

        if chosen is None:
            cands = policy.analyze(game, deadline, noise=noise)
            usable = [c for c in cands if accept(c.move)]
            if not usable and cands:
                # 窗口内全是已访问局面：放宽窗口约束（仍受重复次数上限约束），允许跨窗口回溯
                usable = [c for c in cands if accept(c.move, 1)]
                if usable:
                    backtrack += 1
            if not usable and cands:
                # 连重复上限都拦死了：宁可重复一个旧局面，也不能空转（v2.0 就在这里死局）
                usable = [c for c in cands if accept(c.move, 2)]
                if usable:
                    backtrack += 1
            # 2) 有"真实进度"（翻牌 / 收台）的走法优先
            gains = [c for c in usable if c.gain]
            if gains:
                chosen = max(gains, key=lambda c: c.score).move
            else:
                # 3) 没有立即可翻牌的走法：先花最多 plan_budget 找"腾挪若干步后能翻牌"
                #    的序列。**必须在发牌之前做**——v2.0/v2.1 早期版本在这里先发牌，
                #    结果 5 次发牌机会在十几步内被烧光，等库存空了再想挖牌已经晚了。
                found = None
                if plan_blocked > 0:
                    plan_blocked -= 1
                else:
                    if game.stock:
                        pcfg, pbudget = cfg, cfg.plan_budget
                    else:
                        # 残局：牌全明，胜负只剩"能不能凑出 K..A"，给更深的搜索
                        pcfg = replace(cfg, plan_nodes=cfg.endgame_nodes,
                                       plan_depth=cfg.endgame_depth)
                        pbudget = cfg.endgame_budget
                    pd = time.perf_counter() + pbudget
                    found = find_plan(game, pcfg, deadline=pd, rng=rng)
                    if found is None:
                        plan_blocked = cfg.plan_cooldown
                if found:
                    plans_found += 1
                    plan = list(found)
                    first = plan.pop(0)
                    chosen = first if accept(first) else None
                    if chosen is None:
                        plan.clear()
                if chosen is None and not plan:
                    # 3.5) 挖不出翻牌方案时，试试"腾空一根列"——多花色下空列是
                    #      凑叠的唯一装配位，值一次额外的短搜索（预算减半）。
                    # 单花色里"同花长段"本身就够用，空列计划反而会打断挖牌节奏
                    # （实测 1 花色平均收台从 6.25 掉到 4.75），所以只对多花色启用。
                    if game.num_suits > 1 and not any(not col for col in game.cols):
                        ed = time.perf_counter() + max(0.08, pbudget * 0.5)
                        empty_plan = find_plan(
                            game, replace(pcfg, plan_nodes=max(600, cfg.plan_nodes // 3),
                                          plan_depth=min(8, cfg.plan_depth)),
                            deadline=ed, rng=rng, goal="empty")
                        if empty_plan:
                            plans_found += 1
                            plan = list(empty_plan)
                            first = plan.pop(0)
                            chosen = first if accept(first) else None
                            if chosen is None:
                                plan.clear()
                if chosen is None and not plan:
                    # 4) 挖不出来且还能发牌 -> 发牌
                    if game.can_deal():
                        if not game.do_deal():
                            break
                        deals_used += 1
                        steps += 1
                        since_progress = 0
                        plan.clear()
                        k = state_key(game)
                        recent.append(k)
                        counts[k] += 1
                        slowest = max(slowest, time.perf_counter() - t_start)
                        continue
                    # 5) 库存已空：只能腾挪，取评分最优
                    if usable:
                        chosen = max(usable, key=lambda c: c.score).move

        if chosen is None:
            break

        down_before, done_before = game.face_down, game.completed
        game.do_move(chosen)
        steps += 1
        progressed = game.face_down < down_before or game.completed > done_before
        since_progress = 0 if progressed else since_progress + 1
        k = state_key(game)
        recent.append(k)
        counts[k] += 1
        slowest = max(slowest, time.perf_counter() - t_start)
        if verbose:
            print(f"[{steps:4d}] {chosen} down={game.face_down} comp={game.completed} "
                  f"deal={game.deals_left} plan={len(plan)}")
        # 看门狗：连续 no_progress_cap 步没有实质进展（不翻牌也不收台）时，
        # 有库存就强制发牌换牌面，没库存才判定为死局。v2.1 早期版本只在
        # stock==0 时才看这个计数器，结果 1 花色会出现 1200 步 / 170 秒的空转。
        if since_progress >= cfg.no_progress_cap:
            if game.can_deal():
                if not game.do_deal():
                    break
                deals_used += 1
                steps += 1
                since_progress = 0
                plan.clear()
                k = state_key(game)
                recent.append(k)
                counts[k] += 1
                continue
            break

    elapsed = time.perf_counter() - t0
    if game.won:
        result = "win"
    elif steps >= max_steps:
        result = "timeout"
    else:
        result = "stuck"
    return {
        "result": result,
        "steps": steps,
        "completed": game.completed,
        "face_down": game.face_down,
        "deals_left": game.deals_left,
        "deals_used": deals_used,
        "elapsed": elapsed,
        "ms_per_step": elapsed / max(1, steps) * 1000,
        "slowest_step_ms": slowest * 1000,
        "backtracks": backtrack,
        "plans": plans_found,
        "distinct_states": len(counts),
    }


def _record_rank(rec: Dict[str, object]) -> Tuple:
    """比较两次重启结果谁更好：先看胜负，再看收台数，再看待翻暗牌数。"""
    return (
        1 if rec["result"] == "win" else 0,
        int(rec["completed"]),
        -int(rec["face_down"]),
        int(rec["deals_left"]),
    )


def play_same_deal(num_suits: int, seed: Optional[int], cfg: StrategyConfig = DEFAULT_CONFIG,
                   restarts: Optional[int] = None,
                   max_steps: Optional[int] = None) -> Dict[str, object]:
    """同一牌局重启 ``restarts`` 次，取最好结果（遇到胜利立即停止）。"""
    cfg = cfg or DEFAULT_CONFIG
    restarts = cfg.restarts if restarts is None else restarts
    best: Optional[Dict[str, object]] = None
    attempts: List[str] = []
    for r in range(max(1, restarts)):
        game = SpiderGame.new(num_suits, seed=seed)
        rng = random.Random((cfg.seed + (seed or 0) * 7919 + r * 104729) & 0x7FFFFFFF)
        rec = play_game(game, cfg, max_steps=max_steps, rng=rng,
                        noise=0.0 if r == 0 else cfg.noise * (0.4 + 0.6 * r))
        rec["restart"] = r
        attempts.append(rec["result"])
        if best is None or _record_rank(rec) > _record_rank(best):
            best = rec
        if rec["result"] == "win":
            break
    out = dict(best or {})
    out["attempts"] = len(attempts)
    out["attempt_results"] = attempts
    out["suits"] = num_suits
    out["seed"] = seed
    return out


# ---------------------------------------------------------------- 批量基准

_WORKER_CFG: Optional[StrategyConfig] = None
_WORKER_RESTARTS: Optional[int] = None
_WORKER_MAX_STEPS: Optional[int] = None


def _init_worker(cfg_dict: dict, restarts: Optional[int], max_steps: Optional[int]) -> None:
    global _WORKER_CFG, _WORKER_RESTARTS, _WORKER_MAX_STEPS
    _WORKER_CFG = StrategyConfig(**cfg_dict)
    _WORKER_RESTARTS = restarts
    _WORKER_MAX_STEPS = max_steps


def _worker_run(task: Tuple[int, int]) -> Dict[str, object]:
    suits, seed = task
    return play_same_deal(suits, seed, _WORKER_CFG, restarts=_WORKER_RESTARTS,
                          max_steps=_WORKER_MAX_STEPS)


def run_batch(num_suits: int, games: int, seed0: int = 1000, seed_step: int = 7,
              cfg: StrategyConfig = DEFAULT_CONFIG,
              restarts: Optional[int] = None,
              max_steps: Optional[int] = None,
              workers: int = 1) -> Dict[str, object]:
    """跑 ``games`` 局（每局含 ``restarts`` 次同局重启），汇总统计。"""
    cfg = cfg or DEFAULT_CONFIG
    restarts = cfg.restarts if restarts is None else restarts
    tasks = [(num_suits, seed0 + i * seed_step) for i in range(games)]
    if workers and workers > 1:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=workers, initializer=_init_worker,
                      initargs=(asdict(cfg), restarts, max_steps)) as pool:
            recs = pool.map(_worker_run, tasks, chunksize=max(1, games // (workers * 4)))
    else:
        recs = [play_same_deal(num_suits, seed, cfg, restarts=restarts,
                               max_steps=max_steps) for _, seed in tasks]

    n = len(recs)
    wins = sum(1 for r in recs if r["result"] == "win")
    stuck = sum(1 for r in recs if r["result"] == "stuck")
    timeout = sum(1 for r in recs if r["result"] == "timeout")
    return {
        "suits": num_suits,
        "games": n,
        "restarts": restarts,
        "wins": wins,
        "win_rate": wins / n,
        "stuck": stuck,
        "timeout": timeout,
        "stuck_rate": stuck / n,
        "avg_completed": sum(r["completed"] for r in recs) / n,
        "avg_steps": sum(r["steps"] for r in recs) / n,
        "avg_deals_left": sum(r["deals_left"] for r in recs) / n,
        "avg_deals_used": sum(r["deals_used"] for r in recs) / n,
        "avg_backtracks": sum(r["backtracks"] for r in recs) / n,
        "avg_attempts": sum(r["attempts"] for r in recs) / n,
        "avg_ms_per_step": sum(r["ms_per_step"] for r in recs) / n,
        "max_slowest_step_ms": max(r["slowest_step_ms"] for r in recs),
        "total_seconds": sum(r["elapsed"] for r in recs),
        "games_detail": recs,
    }
