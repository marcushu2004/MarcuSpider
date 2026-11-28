"""不依赖 torch / PPO 的规则 + 搜索求解器。

思路：**局部规则打分 + 带时间预算的随机滚动搜索（rollout）**。
- 第一步用 O(1) 的局部启发式给所有合法动作（含“搬几张”的每个 count）打分并排序；
- 再对前 k 个候选做若干次贪心 rollout（同一局面用不同随机种子打破平手），
  以“走到终局/步数上限时的局面评估”作为该动作的长期价值；
- 全程受 ``time_budget`` 约束，CPU 单步默认 0.8s（实测 P95 < 1s，见 README）。

求解器不偷看库存牌面，也不依赖任何训练权重，纯 CPU 即可给出下一步与备选。
"""

from __future__ import annotations

import random
import time
from typing import Dict, List, Optional, Sequence, Tuple

from .cards import RANK_MAX, is_up, rank, suit
from .game import DEAL, COLUMNS, Move, SpiderGame, tail_run_len

WIN_SCORE = 1e6


# ---------------------------------------------------------------- 局面评估

def evaluate(game: SpiderGame) -> float:
    """静态评估：收台数 >> 翻牌 > 空列 > 同花连接质量。"""
    if game.won:
        return WIN_SCORE
    score = game.completed * 400.0
    score -= game.face_down * 5.0
    score += game.empty_columns * 22.0

    cols = game.cols
    for col in cols:
        if not col:
            continue
        # 相邻同花递减对 + 同花连续段的长度奖励（收敛成长序列是收台的前提）
        run = 1
        for i in range(len(col) - 1, 0, -1):
            cur, prev = col[i], col[i - 1]
            if is_up(cur) and is_up(prev) and rank(cur) + 1 == rank(prev):
                if suit(cur) == suit(prev):
                    run += 1
                    score += 2.0
                else:
                    score -= 0.5      # 跨花色可接但不同花，属于“将就”
                    run = 1
            else:
                run = 1
            if run > 1:
                score += 1.2 * run    # 长同花段额外奖励
        # 顶牌点数越大越容易被接上（K 顶只能接 Q，A 顶只能接 2）
        if is_up(col[-1]) and rank(col[-1]) == 1:
            score += 1.5
    # 库存还没发完时，发牌是一种“资源”，保留它略优于立刻消耗
    score += len(game.stock) * 0.15
    return score


# ---------------------------------------------------------------- 局部动作打分

def _same_suit_tail_len(col: Sequence[int], the_suit: int) -> int:
    """列尾“同花色且点数连续递减”的张数（用于衡量同花资产的厚度）。"""
    if not col:
        return 0
    n = 1
    i = len(col) - 1
    while i > 0:
        prev, cur = col[i - 1], col[i]
        if (is_up(prev) and is_up(cur) and suit(prev) == the_suit
                and suit(cur) == the_suit and rank(prev) == rank(cur) + 1):
            n += 1
            i -= 1
        else:
            break
    return n


def _would_collect(dst: Sequence[int], src: Sequence[int], n: int) -> bool:
    """移动后目标列尾是否会凑成整叠 K..A（同花）。纯索引访问，避免构造临时列表。"""
    total = len(dst) + n
    if total < 13:
        return False

    # 合并后序列 = dst + src 尾 n 张；从末尾往前数，i < n 落在 src 里，否则落在 dst 里
    if rank(src[len(src) - 1]) != 1:
        return False
    the_suit = suit(src[len(src) - 1])
    for i in range(13):
        if i < n:
            card = src[len(src) - 1 - i]
        else:
            j = i - n
            if j >= len(dst):
                return False
            card = dst[len(dst) - 1 - j]
        if rank(card) != i + 1 or suit(card) != the_suit or not is_up(card):
            return False
    return True


# 打分权重（集中在此便于调参与说明，数值来自对 1/2/4 花色的实测网格搜索）
W_COLLECT = 600.0        # 直接收台
W_FLIP = 110.0           # 翻开一张暗牌（只推进局面的三类动作之一）
W_EMPTY_SRC = 40.0       # 把源列彻底搬空
W_MERGE_BASE = 16.0      # 同花接续基础分
W_MERGE_PER = 4.5        # 同花接续每增加一段长度的额外分
W_MERGE_LONG = 12.0      # 接续后长段（>=6）的额外奖励
P_CROSS_BASE = 10.0      # 异花接续基础罚分
P_CROSS_PER = 2.0        # 目标原有同花段被打断的每张罚分
P_EMPTY_TARGET = 14.0    # 无收益时占用空列的罚分
P_BREAK = 40.0           # 拆散源列同花段的罚分（能翻牌时大幅减免）
W_HEAD_SMALL = 0.5       # 顶牌点数越小越容易再被接上
FORBID = -1e9            # 硬禁止动作的分数哨兵
PROGRESS_SCORE = 5.0     # 高于该分数视为“真正推进了局面”


def move_priority(game: SpiderGame, move: Move) -> Tuple[float, str]:
    """不执行动作、仅用局部信息给动作打分（供排序与贪心策略使用）。

    打分要点（对应蜘蛛纸牌的实战经验）：
    1. 收台 > 翻暗牌 > 腾空列，三者是唯一能真正推进局面的动作；
    2. 同花接续优先于异花接续，且“接得越长越好”（收敛成长序列是收台前提）；
    3. 拆散已有的同花段代价很高，除非能立刻翻牌；
    4. 空列是稀缺资源，只有能翻牌/收台时动用才划算。
    """
    s, d, n = move
    src = game.cols[s]
    dst = game.cols[d]
    remains = len(src) - n
    # 硬约束：把整列原样搬到另一个空列 = 纯平移，零收益且是死循环的主要来源
    if remains == 0 and not dst:
        return FORBID + 0.0, "纯平移（禁止）"
    run = tail_run_len(src)
    head = src[len(src) - n]
    head_rank, head_suit = rank(head), suit(head)
    score = 0.0
    notes: List[str] = []

    # 1) 直接收台
    if _would_collect(dst, src, n):
        score += W_COLLECT
        notes.append("直接收台")

    # 2) 翻暗牌 / 腾空列
    flip = remains > 0 and not is_up(src[remains - 1])
    if flip:
        score += W_FLIP
        notes.append("翻开暗牌")
    if remains == 0:
        score += W_EMPTY_SRC if not dst else 5.0
        notes.append("腾出空列")

    # 3) 目标列结构
    if dst:
        if suit(dst[-1]) == head_suit:
            tail_len = _same_suit_tail_len(dst, head_suit) + n
            # 关键：只有“合并后段变长”才是真收益；把同花段整体搬到另一个同花段上
            # 若总长没增加（纯平移），不应拿到与合并同等的奖励，否则会诱发
            # “整段在几列之间来回搬”的死循环。
            gain = tail_len - run
            score += W_MERGE_BASE + W_MERGE_PER * max(0, gain)
            notes.append("同花合并" if gain > 0 else "同花接续")
            if tail_len >= 6:
                score += W_MERGE_LONG
        else:
            # 异花接续会打断目标列原本的同花段，代价随段长增加
            broken = _same_suit_tail_len(dst, suit(dst[-1]))
            score -= P_CROSS_BASE + P_CROSS_PER * min(broken, 8)
            notes.append("异花接续")
    else:
        # 空列只在“K 开场”或能翻牌时值得占用，其余情况是纯无收益平移
        if head_rank == RANK_MAX:
            score += 22.0
            notes.append("空列开新花")
        elif flip:
            score += 6.0
            notes.append("空列+翻牌")
        else:
            score -= P_EMPTY_TARGET * 3.0
            notes.append("无收益占用空列")

    # 4) 拆散源列的同花段：把已连好的同花段劈开几乎总是亏的，除非能立刻翻牌
    if n < run and not flip:
        # 重罚而非硬禁止：拆段通常是坏棋，但当它是唯一出路时必须仍然可选，
        # 否则会被迫提前发牌（原版 logic.py 的典型失误）。
        score -= 60.0
        notes.append("拆散同花段")

    # 5) 小点数牌更适合做“可接的顶牌”，K 例外（K 只接空列）
    if head_rank != RANK_MAX:
        score += (RANK_MAX - head_rank) * W_HEAD_SMALL
    # 6) 偏好短段搬运，减少无谓整段游走
    score -= (n - 1) * 1.2
    return score, "、".join(notes) if notes else "常规整理"


# ---------------------------------------------------------------- 贪心 rollout

def quick_key(game: SpiderGame) -> Tuple:
    """轻量状态指纹（不做列排序），用于 rollout 内部的“回到旧局面”检测。"""
    return (tuple(tuple(c) for c in game.cols), len(game.stock), game.completed)


def choose_move(game: SpiderGame, rng: Optional[random.Random] = None,
                noise: float = 0.0,
                recent: Optional[Sequence[Move]] = None,
                avoid: Optional[set] = None,
                probe: int = 3) -> Tuple[Optional[Move], float]:
    """基础策略：返回 (动作, 分数)。``None`` 表示“只能发牌或确实无处可动”。

    - 禁止与上一步互为反向（A->B 后立刻 B->A）；
    - 惩罚最近若干步出现过的 (源,目标) 组合，抑制 A->B->C->A 的循环搬运；
    - ``avoid`` 给定时，对得分最高的前 ``probe`` 个候选做一次真实执行探测，
      若执行后落在 ``avoid`` 中（回到旧局面）则跳过，从而跳出死循环。
    - 分数 < 0 表示“这步没有实质收益”，调用方据此决定是否发牌。
    """
    moves = game.legal_moves()
    if not moves:
        return None, -1e9
    last = recent[-1] if recent else None
    hist = set()
    if recent:
        for m in recent[-6:]:
            hist.add((m.src, m.dst))
            hist.add((m.dst, m.src))   # 互为反向同样视作绕圈
    scored: List[Tuple[float, Move]] = []
    banned: List[Tuple[float, Move]] = []
    for m in moves:
        if last is not None and m.src == last.dst and m.dst == last.src:
            continue
        sc = move_priority(game, m)[0]
        if (m.src, m.dst) in hist:
            sc -= 14.0
        if noise and rng is not None:
            sc += rng.random() * noise
        if sc <= FORBID * 0.999:
            banned.append((sc, m))     # 硬禁止动作只作兜底，不参与正常挑选
        else:
            scored.append((sc, m))
    if not scored:
        # 全部动作都被规则判为“无收益”：退化为选其中最不差的一个，
        # 让调用方仍能推进局面（发牌与否由调用方按分数决定）。
        if not banned:
            return None, -1e9
        banned.sort(key=lambda x: x[0], reverse=True)
        # 返回“无收益”分数，促使调用方优先考虑发牌
        return banned[0][1], -999.0
    scored.sort(key=lambda x: x[0], reverse=True)
    if avoid:
        for sc, m in scored[:probe]:
            child = game.clone()
            child.do_move(m)
            if quick_key(child) not in avoid:
                return m, sc
        # 前 probe 个都会回到旧局面：退化为取最高分
        return scored[0][1], scored[0][0]
    return scored[0][1], scored[0][0]


def _playout(game: SpiderGame, rng: random.Random, max_steps: int,
             noise: float, deal_bias: float) -> Tuple[float, int, bool]:
    """从给定局面出发的贪心模拟。返回 (终局评分, 步数, 是否胜利)。

    终止条件：胜利 / 无动作可做 / 步数上限 / **长时间无进展**。
    内部维护已访问局面集合，避免在几个局面间来回打转（这是纯贪心在蜘蛛纸牌上
    最常见的失败模式），从而让模拟能真正推进到深处。
    """
    g = game.clone()
    recent: List[Move] = []
    seen = {quick_key(g)}
    steps = 0
    stall = 0
    progress = (g.completed, g.face_down, len(g.stock))
    for _ in range(max_steps):
        if g.won:
            return WIN_SCORE + len(g.stock), steps, True
        move, score = choose_move(g, rng, noise, recent, seen, probe=1)
        if g.can_deal() and (move is None or score < 0.0 + deal_bias):
            g.do_deal()
            recent.clear()
            seen = {quick_key(g)}
            steps += 1
            stall = 0
            progress = (g.completed, g.face_down, len(g.stock))
            continue
        if move is None:
            break
        g.do_move(move)
        recent.append(move)
        if len(recent) > 8:
            recent.pop(0)
        steps += 1
        k = quick_key(g)
        new_progress = k[2], g.face_down, k[1]
        if new_progress != progress:
            progress = new_progress
            stall = 0
        else:
            stall += 1
        if k in seen:
            stall += 4
        else:
            if len(seen) < 4000:
                seen.add(k)
        if stall > 80:
            break
    return evaluate(g), steps, g.won


# ---------------------------------------------------------------- 对外结果

class Suggestion:
    __slots__ = ("move", "score", "reason", "alternatives", "stuck", "elapsed",
                 "rollouts", "predict")

    def __init__(self, move: Optional[Move], score: float, reason: str,
                 alternatives: Sequence[Tuple[Move, float, str]], stuck: bool,
                 elapsed: float, rollouts: int, predict: str = "") -> None:
        self.move = move
        self.score = score
        self.reason = reason
        self.alternatives = list(alternatives)
        self.stuck = stuck
        self.elapsed = elapsed
        self.rollouts = rollouts
        self.predict = predict

    def __repr__(self) -> str:
        return f"<Suggestion {self.move} score={self.score:.1f}>"


class Solver:
    """规则 + 搜索求解器。

    参数
    ----
    time_budget : 单次建议的时间上限（秒），默认 0.8，保证 CPU 单步 < 1s。
    top_k       : 进入 rollout 的候选动作数。
    rollouts    : 每个候选的模拟局数（时间允许时会多跑）。
    """

    def __init__(self, time_budget: float = 0.8, top_k: int = 6,
                 rollouts: int = 3, max_steps: int = 60,
                 noise: float = 4.0, deal_bias: float = 0.0,
                 seed: int = 20240501,
                 engine: str = "strategy", cfg=None) -> None:
        self.time_budget = time_budget
        self.top_k = top_k
        self.rollouts = rollouts
        # 单次模拟只做“短期后果”推演，60 步足够区分动作好坏，
        # 同时把单步决策成本压在 1s 预算内（实测约 0.10~0.15s）。
        self.max_steps = max_steps
        self.noise = noise
        self.deal_bias = deal_bias
        self.seed = seed
        # engine:
        #   "strategy"（默认，v2.3）：复用 strategy.py 的规则+规划内核。
        #        与 tools/benchmark.py 实测胜率用的是**同一套决策逻辑**，
        #        保证“CLI 给的建议”与“基准跑出来的胜率”一致。
        #        v2.2 及之前 CLI 走的是 solver.py 自带的 move_priority + rollout，
        #        与基准内核不同，导致建议质量低于实测胜率所代表的水平。
        #   "classic"：保留 v2.0 的 move_priority + 短程 rollout 实现，仅供对照。
        self.engine = engine
        self.cfg = cfg

    # -------------------------------------------------------------

    def _suggest_strategy(self, game: SpiderGame, budget: float,
                          t0: float) -> Suggestion:
        """用 ``strategy.py`` 内核给出下一步建议（v2.3 默认）。

        决策顺序与 ``strategy.play_game`` **完全一致**，这是刻意为之：
        只有两者共用同一套判断，"CLI 建议"才是"基准胜率"的真实代表。

        1. 有能立刻翻暗牌 / 收台的走法 → 走评分最高的那个；
        2. 否则先 ``find_plan`` 找"若干步腾挪后能翻牌/收台"的序列，
           取序列首步；多花色下若没有空列，再试"腾出一个空列"的计划；
        3. 都挖不出来且能发牌 → 建议发牌；
        4. 库存已空 → 退化为最优腾挪。
        """
        from dataclasses import replace

        from .strategy import DEFAULT_CONFIG, Policy, find_plan

        cfg = self.cfg or DEFAULT_CONFIG
        rng = random.Random(self.seed + game.move_count * 131)
        deadline = t0 + budget
        policy = Policy(cfg, rng)
        cands = policy.analyze(game, deadline, noise=0.0, with_search=True)
        can_deal = game.can_deal()

        def alts_and_elapsed():
            return time.perf_counter() - t0

        if not cands and not can_deal:
            return Suggestion(None, 0.0, "无合法动作且无法发牌：死局", [], True,
                              alts_and_elapsed(), 0, "失败")

        def build(best_move: Move, best_score: float, reason: str,
                  predict: str = "") -> Suggestion:
            alts = [(c.move, c.score, c.note) for c in cands
                    if c.move != best_move][:3]
            return Suggestion(best_move, best_score, reason, alts, False,
                              alts_and_elapsed(), len(cands), predict)

        # 1) 立即可翻牌 / 收台
        gains = [c for c in cands if c.gain]
        if gains:
            best = max(gains, key=lambda c: c.score)
            return build(best.move, best.score, best.note)

        # 2) 规划：先找"能翻牌/收台"的最短序列
        if game.stock:
            pcfg, pbudget = cfg, cfg.plan_budget
        else:
            pcfg = replace(cfg, plan_nodes=cfg.endgame_nodes,
                           plan_depth=cfg.endgame_depth)
            pbudget = cfg.endgame_budget
        pd = min(deadline, time.perf_counter() + pbudget)
        found = find_plan(game, pcfg, deadline=pd, rng=rng)
        goal_note = "翻暗牌 / 收台"

        # 2.5) 多花色且当前没有空列：把"腾出空列"当作子目标（装配位的值）
        if found is None and game.num_suits > 1 \
                and not any(not col for col in game.cols):
            ed = min(deadline, time.perf_counter() + max(0.08, pbudget * 0.5))
            found = find_plan(
                game,
                replace(pcfg, plan_nodes=max(600, cfg.plan_nodes // 3),
                        plan_depth=min(8, cfg.plan_depth)),
                deadline=ed, rng=rng, goal="empty")
            goal_note = "腾出一个空列当装配位"

        if found:
            seq = "，".join(_short_move(m) for m in found[:8])
            more = "…" if len(found) > 8 else ""
            reason = (f"{len(found)} 步计划的第 1 步，目标是{goal_note}"
                      f"（后续：{seq}{more}）")
            return build(found[0], float(cands[0].score if cands else 0.0),
                         reason, predict=f"{len(found)}步计划")

        # 3) 挖不出来：能发牌就发牌（继续硬腾挪只会把局面摆烂）
        if can_deal:
            return Suggestion(DEAL, 0.0,
                              "没有能翻牌/收台的走法，也挖不出可行的腾挪计划：建议发牌",
                              [(c.move, c.score, c.note) for c in cands[:3]],
                              False, alts_and_elapsed(), len(cands), "")

        # 4) 库存已空：只能取最优腾挪
        best = cands[0]
        return build(best.move, best.score, best.note)

    def suggest(self, game: SpiderGame, time_budget: Optional[float] = None) -> Suggestion:
        t0 = time.perf_counter()
        budget = self.time_budget if time_budget is None else time_budget
        if game.won:
            return Suggestion(None, WIN_SCORE, "牌局已完成", [], False, 0.0, 0, "胜利")
        if self.engine != "classic":
            return self._suggest_strategy(game, budget, t0)

        moves: List[Move] = game.legal_moves()
        can_deal = game.can_deal()
        if not moves and not can_deal:
            return Suggestion(None, 0.0, "无合法动作且无法发牌：死局", [], True,
                              time.perf_counter() - t0, 0, "失败")

        ranked: List[Tuple[float, Move, str]] = []
        for m in moves:
            sc, note = move_priority(game, m)
            ranked.append((sc, m, note))
        if can_deal:
            probe = game.clone()
            probe.do_deal()
            deal_gain = evaluate(probe) - evaluate(game)
            ranked.append((deal_gain * 0.35 - 10.0 + self.deal_bias, DEAL, "发一行牌"))
        ranked.sort(key=lambda x: -x[0])

        if not ranked:
            return Suggestion(None, 0.0, "无可行动作", [], True,
                              time.perf_counter() - t0, 0, "失败")

        # 静态最优先兜底，任何时间预算下都能立即返回
        best_static = ranked[0]
        if budget <= 0.005 or len(ranked) == 1:
            return self._pack(best_static, ranked[1:4], game, t0,
                              "按规则评分直接选择（时间预算过低，未做模拟）", 0)

        candidates = ranked[: self.top_k]
        rng = random.Random(self.seed + game.move_count * 131)
        totals: Dict[Move, List[float]] = {m: [] for _, m, _ in candidates}
        notes: Dict[Move, str] = {m: note for _, m, note in candidates}
        static: Dict[Move, float] = {m: sc for sc, m, _ in candidates}
        rollouts_done = 0
        deadline = t0 + budget
        round_idx = 0
        while round_idx < max(1, self.rollouts) and time.perf_counter() < deadline:
            for _, m, _ in candidates:
                if time.perf_counter() >= deadline:
                    break
                child = game.clone()
                if m == DEAL:
                    child.do_deal()
                else:
                    child.do_move(m)
                # 每轮换一次随机噪声，形成“多次采样”的稳定估计
                score, _, won = _playout(child, rng, self.max_steps,
                                         noise=self.noise * (1.0 if round_idx else 0.3),
                                         deal_bias=self.deal_bias)
                score += (static[m] * 0.15)  # 静态偏好作为弱先验
                totals[m].append(score)
                rollouts_done += 1
                if won:
                    totals[m].append(WIN_SCORE)
            round_idx += 1

        def avg(m: Move) -> float:
            vals = totals.get(m) or []
            if not vals:
                return static[m]
            return sum(vals) / len(vals)

        # 冠军只能从"规则评分前 3"里产生：短程 rollout 噪声大，如果允许静态
        # 排名靠后的动作（例如"拆散已经连好的同花段"）靠随机模拟翻上来，给出的
        # 建议会明显违背基本棋理。rollout 的职责是在可信候选间做细选，而不是
        # 推翻规则层判断。
        # 资格线：静态分不得比最优静态分低 40 以上（"拆散同花段""无收益占空列"
        # 这类明显违背棋理的动作为此被挡在冠军之外），线内再按 rollout 分细选。
        best_static_sc = candidates[0][0]
        elite = [c for c in candidates if c[0] >= best_static_sc - 40.0] or candidates[:1]
        best_pick = max(elite, key=lambda c: (avg(c[1]), c[0]))
        best_move, best_note = best_pick[1], notes[best_pick[1]]
        # 备选只列"同样合格"的候选，避免出现"备选分比主选高却落选"的困惑；
        # 名额不足时再用被规则否决的动作补齐，并在理由前标注。
        rest = sorted((c for c in elite if c[1] != best_move),
                      key=lambda c: (-avg(c[1]), -c[0]))
        vetoed = sorted((c for c in candidates
                         if c[1] != best_move and c not in elite),
                        key=lambda c: (-avg(c[1]), -c[0]))
        rest = rest[:3]
        rest += vetoed[: max(0, 3 - len(rest))]
        # 主选与备选统一使用 rollout 融合分，避免"主选 -66 分、备选 512 分"
        # 这种量纲不一致造成的困惑。
        elite_ids = {id(c) for c in elite}
        alts = [(c[1], avg(c[1]),
                 ("[规则否决] " if id(c) not in elite_ids else "") + notes[c[1]])
                for c in rest]
        return self._pack((avg(best_move), best_move, best_note), alts, game, t0,
                          best_note, rollouts_done)

    # -------------------------------------------------------------

    def _pack(self, best: Tuple[float, Move, str],
              alts: Sequence[Tuple], game: SpiderGame, t0: float,
              reason: str, rollouts: int) -> Suggestion:
        sc, move, note = best
        alt_list: List[Tuple[Move, float, str]] = []
        for item in alts:
            if len(item) == 3:
                m, s, n = item  # type: ignore[misc]
            else:
                m, s = item  # type: ignore[misc]
                n = move_priority(game, m)[1]
            alt_list.append((m, s, n))
        predict = ""
        if move == DEAL:
            predict = "发牌后每列各得一张明牌，需重新评估可接的牌"
        else:
            head = game.cols[move.src][len(game.cols[move.src]) - move.count]
            predict = (f"把第 {move.src} 列的 {move.count} 张（顶牌 "
                       f"{rank(head)}）压到第 {move.dst} 列")
        return Suggestion(move, sc, reason, alt_list, False,
                          time.perf_counter() - t0, rollouts, predict)


def choose_action(game: SpiderGame, rng: Optional[random.Random] = None,
                  noise: float = 0.0,
                  recent: Optional[Sequence[Move]] = None,
                  avoid: Optional[set] = None,
                  probe: int = 3,
                  stall: int = 0,
                  stall_limit: int = 8) -> Tuple[Optional[Move], str]:
    """统一的“走一步”决策：把“发牌时机”这件最容易做错的事集中到一处。

    蜘蛛纸牌里发牌会让桌面更长、可用列更拥挤，所以**发牌永远是最后手段**：
    - 有收台 / 翻暗牌 / 同花合并这类真正推进局面的动作 -> 立刻做；
    - 没有实质进展、且连续 ``stall_limit`` 步都在原地打转 -> 才发牌；
    - 完全无合法动作 -> 发牌，发不出则为死局。

    返回 ``(动作, 类型)``，类型取值 ``move`` / ``deal`` / ``stuck``。
    ``动作`` 为 ``None`` 时表示应当发牌或已死局。
    """
    move, score = choose_move(game, rng, noise, recent, avoid, probe)
    if move is None:
        return None, "deal" if game.can_deal() else "stuck"
    # 分数 >= PROGRESS_SCORE 视为“真进展”：收台、翻暗牌、合并使同花段变长
    if game.can_deal() and score < PROGRESS_SCORE and stall >= stall_limit:
        return None, "deal"
    return move, "move"


def describe_move(game: SpiderGame, move: Move) -> str:
    """把动作翻译成用户看得懂的中文。"""
    if move == DEAL:
        return f"发牌（每列一张，剩余 {game.deals_left} 次）"
    s, d, n = move
    col = game.cols[s]
    head = col[len(col) - n]
    from .cards import SUIT_SYMBOLS
    head_txt = f"{SUIT_SYMBOLS[suit(head)]}{rank(head)}"
    dest_txt = "空列" if not game.cols[d] else (
        f"{SUIT_SYMBOLS[suit(game.cols[d][-1])]}{rank(game.cols[d][-1])}")
    return f"第 {s} 列 → 第 {d} 列，搬 {n} 张（顶牌 {head_txt} 接 {dest_txt}）"


# ---------------------------------------------------------------- 小工具

def _short_move(move: Move) -> str:
    """把动作压成便于放进一句话里的短文本（列号按人习惯从 1 开始）。"""
    if move == DEAL:
        return "发牌"
    return f"第{move.src + 1}列→第{move.dst + 1}列"
