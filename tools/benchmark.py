"""可复现基准：1/2/4 花色胜率 + 求解器单步耗时。

用法::

    python -m tools.benchmark                 # 默认每种花色 100 局
    python -m tools.benchmark --games 30      # 快速跑
    python -m tools.benchmark --json docs/bench_results.json

输出
----
- 控制台：Markdown 表格（可直接贴进 README / 报告）
- 文件：``--json`` 指定的路径（默认 ``docs/bench_results.json``）

说明
----
对局用的是 ``autoplay.play_game``（规则打分 + 状态去重），**不是**每步 rollout 的
慢速求解器——后者单步 100~400 ms，跑 100 局要几十分钟，不适合做基准。慢速求解器
的耗时单独测（``--solver-timing``），两者职责不同：

- ``play_game``      ：近似"求解器推荐的落子方向"下的胜率，衡量**规则**强弱
- ``Solver.suggest`` ：用户真正看到的"下一步建议"，衡量**交互延迟**
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from typing import Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from marcospider.autoplay import play_game, run_batch          # noqa: E402
from marcospider.game import SpiderGame                        # noqa: E402
from marcospider.solver import Solver                          # noqa: E402


def solver_timing(suits: int, samples: int = 10, seed0: int = 5000,
                  seed_step: int = 11, timer_budget: float = 0.8) -> Dict[str, float]:
    """测 ``Solver.suggest`` 的单次耗时分布（毫秒），默认用求解器出厂预算 0.8s。"""
    solver = Solver(time_budget=timer_budget)
    times: List[float] = []
    for i in range(samples):
        game = SpiderGame.new(suits, seed=seed0 + i * seed_step)
        # 先随机推几步，避免所有样本都是"开局同形状"
        for _ in range(min(8, len(game.legal_moves()))):
            mv = game.legal_moves()
            if not mv:
                break
            game.do_move(mv[i % len(mv)])
        t0 = time.perf_counter()
        solver.suggest(game)
        times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    return {
        "samples": len(times),
        "mean_ms": statistics.mean(times),
        "p50_ms": times[len(times) // 2],
        "p95_ms": times[min(len(times) - 1, int(len(times) * 0.95))],
        "max_ms": times[-1],
    }


def bench(suits_list=(1, 2, 4), games: int = 100, solver_samples: int = 10,
          restarts: Optional[int] = None, workers: int = 1) -> Dict:
    from marcospider.strategy import DEFAULT_CONFIG
    restarts = DEFAULT_CONFIG.restarts if restarts is None else restarts
    out: Dict[str, object] = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                              "strategy": "v2.2 rule+planning+same-deal restarts",
                              "games_per_suit": games,
                              "restarts": restarts,
                              "workers": workers}
    rows = []
    for s in suits_list:
        print(f"  ... {s} 花色 {games} 局（同局重启 {restarts} 次）", flush=True)
        t0 = time.perf_counter()
        res = run_batch(s, games, restarts=restarts, workers=workers)
        res["wall_seconds"] = time.perf_counter() - t0
        res["solver"] = solver_timing(s, solver_samples)
        rows.append(res)
    out["results"] = rows
    return out


def to_markdown(results) -> str:
    head = ("| 花色 | 局数 | 重启 | 胜率 | 平均收台 | 平均步数 | 僵局 | 超步 | "
            "单步(ms) | 最慢步(ms) | 建议耗时均值/P95(ms) |\n"
            "|---|---|---|---|---|---|---|---|---|---|---|")
    lines = [head]
    for r in results:
        sv = r["solver"]
        lines.append(
            f"| {r['suits']} | {r['games']} | {r.get('restarts', 1)} | "
            f"{r['win_rate']*100:.1f}% | "
            f"{r['avg_completed']:.2f}/8 | {r['avg_steps']:.1f} | {r['stuck']} | "
            f"{r['timeout']} | {r['avg_ms_per_step']:.2f} | "
            f"{r['max_slowest_step_ms']:.1f} | {sv['mean_ms']:.0f}/{sv['p95_ms']:.0f} |")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="MarcuSpider v2 基准测试")
    ap.add_argument("--games", type=int, default=100, help="每种花色跑多少局")
    ap.add_argument("--suits", default="1,2,4")
    ap.add_argument("--solver-samples", type=int, default=10)
    ap.add_argument("--restarts", type=int, default=3, help="同一牌局重启次数（取最好结果）")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 1),
                    help="并行进程数")
    ap.add_argument("--json", default=os.path.join("docs", "bench_results.json"))
    args = ap.parse_args(argv)

    suits = [int(x) for x in args.suits.split(",") if x.strip()]
    print("开始基准：", ", ".join(f"{s} 花色" for s in suits), f"（每种 {args.games} 局）")
    data = bench(suits, args.games, args.solver_samples,
                 restarts=args.restarts, workers=args.workers)
    table = to_markdown(data["results"])
    print()
    print(table)

    if args.json:
        os.makedirs(os.path.dirname(args.json) or ".", exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=2)
        print(f"\n结果已写入 {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
