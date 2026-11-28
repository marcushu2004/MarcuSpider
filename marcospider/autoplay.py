"""兼容层：v2.0 的 ``autoplay`` 入口，现在全部转发到 :mod:`marcospider.strategy`。

为什么保留这一层
----------------
v2.0 的 ``autoplay.play_game`` 是"规则打分 + **全历史状态去重**"的实现：它把本局
出现过的所有局面记在 ``seen`` 里，任何回到旧局面的走法都被判为非法。看起来是
"防死循环"，实际效果是把蜘蛛纸牌唯一有效的腾挪手段——**临时把牌搬回去**——
彻底禁掉了，于是：

* 单花色还能硬推（牌少、接续机会多），死局率 28%；
* 双花色必须靠反复腾挪给暗牌让位，禁回溯后死局率 75%；
* 四花色直接 93% 死局，平均收台 0 叠。

所以 v2.1 把对局引擎整体搬到 :mod:`marcospider.strategy`：滑动窗口去重（只禁最近
``repeat_window`` 步内的循环）+ 状态重复次数上限（同一个局面最多再进 ``repeat_cap``
次）+ 有限宽度/深度的前瞻搜索（beam + 带预算的 BFS 规划）+ same-deal 多次重启。

本模块只保留**旧名字 -> 新实现**的转发，避免历史调用方（CLI、脚本、测试）失效；
新代码请直接 ``from marcospider.strategy import play_game``。
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from .game import SpiderGame
from .strategy import (                     # noqa: F401  (re-export)
    DEFAULT_CONFIG,
    StrategyConfig,
    play_game as _play_game,
    play_same_deal,
    run_batch,
    state_key,
)


def play_game(game: SpiderGame, probe: int = 6, stall_limit: int = 5,
              max_steps: int = 800,
              cfg: Optional[StrategyConfig] = None) -> Dict[str, Any]:
    """旧签名兼容：``probe`` / ``stall_limit`` 已由前瞻搜索取代，仅保留占位。

    v2.0 的 ``probe``（只探测前几个候选）和 ``stall_limit``（连续多少步没进展就
    发牌）都是"贪心 + 猜"的产物；v2.1 由 ``StrategyConfig`` 里的
    ``search_candidates`` / ``no_progress_cap`` 承担同样职责。
    """
    cfg = cfg or DEFAULT_CONFIG
    if stall_limit != 5 and cfg.no_progress_cap == 60:
        from dataclasses import replace
        cfg = replace(cfg, no_progress_cap=max(10, stall_limit * 4))
    return _play_game(game, cfg, max_steps=max_steps)


def format_record(rec: Dict[str, Any]) -> str:
    """把一次对局记录压成一行人读文本。"""
    return (f"花色={rec.get('suits')} 结果={rec.get('result')} "
            f"收台={rec.get('completed')}/8 步数={rec.get('steps')} "
            f"暗牌余={rec.get('face_down')} 发牌用={rec.get('deals_used')}/{rec.get('deals_used', 0) + rec.get('deals_left', 0)} "
            f"回溯={rec.get('backtracks')} 规划={rec.get('plans')} "
            f"单步均={rec.get('ms_per_step', 0):.1f}ms")
