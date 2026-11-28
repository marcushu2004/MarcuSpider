"""MarcuSpider v2 的强化学习环境封装（替代原项目 logic.py）。

与原 ``logic.py`` 的差异（原版缺陷逐条对应修正，详见 docs/defects.md）：

1. **花色真正生效**：原版 ``SpiderEnv(num_suits=...)`` 的参数从未被使用，牌组永远
   只生成单花色。这里 ``num_suits`` 会真正传入 :func:`build_deck`，
   1/2/4 花色分别生成 8/4/2 副牌。
2. **观测包含花色**：每张牌 3 个通道（点数 / 花色 / 明暗），并附带全局统计。
   原版 ``obs[i, j, 0] = val`` 只写点数，花色信息整个丢失，4 花色模式下
   策略根本无法区分 ♠K 和 ♥K。
3. **动作能表达"搬几张"**：原版动作空间是 100 个 ``src*10+dst``，只能表达
   "搬一张"，导致任何多张连续序列都无法作为单一动作表达。这里动作空间为
   ``10*10*13 + 1``，第 3 维是搬运张数，可以用一个动作完成整段搬运。
4. **发牌后结算收台**：原版 ``do_deal`` 只发牌不检查是否凑满 K..A，导致
   "发牌瞬间完成一叠"这种真实会发生的情况被漏掉。这里发牌后对 10 列统一结算。
5. **死局判定**：原版没有 ``is_stuck``，"没有合法动作且不能发牌"时仍会返回
   非法动作。这里 ``action_masks()`` 全 False 即代表死局，``step`` 返回
   ``terminated=True``。
6. **观测不再截断**：原版固定 ``(10, 30, 2)``，列长超过 30 张会被静默截断。
   这里用 ``MAX_COL_LEN = 60`` 并在超长时截断尾部的**暗牌**而不是明牌
   （明牌才是决策依据）。

依赖：``numpy`` 用于观测/掩码数组（训练必需，缺失时给出明确报错，
核心规则与求解器本身不依赖 numpy）；``gymnasium`` / ``gym`` / ``sb3-contrib``
任一可选，缺失时本环境退化为普通 Python 类，仍可被自定义训练循环驱动。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

try:
    import numpy as np
except Exception:  # pragma: no cover - 训练时需要 numpy，纯规则使用不需要
    np = None  # type: ignore[assignment]

from .cards import RANK_MAX, is_up, rank, suit
from .game import DEAL, COLUMNS, DEAL_SIZE, Move, SpiderGame

MAX_COL_LEN = 60
MAX_MOVE_COUNT = 13                      # 一次最多搬 13 张（K..A 整叠）
NUM_ACTIONS = COLUMNS * COLUMNS * MAX_MOVE_COUNT + 1   # 1301，最后一个是发牌
DEAL_ACTION = NUM_ACTIONS - 1
OBS_SIZE = COLUMNS * MAX_COL_LEN * 3 + 16

try:  # pragma: no cover - 取决于运行环境
    import gymnasium as gym

    _BaseEnv = gym.Env
    _GYM_VERSION = "gymnasium"
except Exception:  # pragma: no cover
    try:
        import gym

        _BaseEnv = gym.Env
        _GYM_VERSION = "gym"
    except Exception:
        _BaseEnv = object
        _GYM_VERSION = None


def encode_action(move: Move) -> int:
    """Move -> 离散动作编号。"""
    if move == DEAL:
        return DEAL_ACTION
    return move.src * (COLUMNS * MAX_MOVE_COUNT) + move.dst * MAX_MOVE_COUNT + (move.count - 1)


def decode_action(action: int) -> Move:
    if action == DEAL_ACTION or action >= DEAL_ACTION:
        return DEAL
    body = int(action)
    count_idx = body % MAX_MOVE_COUNT
    body //= MAX_MOVE_COUNT
    dst = body % COLUMNS
    src = body // COLUMNS
    return Move(src, dst, count_idx + 1)


def observation_space_spec() -> Tuple[int]:
    return (OBS_SIZE,)


class SpiderEnv(_BaseEnv):
    """蜘蛛纸牌环境（1/2/4 花色通用）。

    参数
    ----
    num_suits : 1 / 2 / 4，决定牌组花色数量。
    seed      : 洗牌种子；``None`` 表示每局随机。
    reward_*: 奖励系数，默认为"收台 >> 翻牌 > 存活"的稀疏+塑形混合。
    max_steps: 单局步数上限（含发牌），超出视为平局终止。
    """

    metadata = {"render_modes": ["human", "ansi"]}

    def __init__(self, num_suits: int = 1, seed: Optional[int] = None,
                 reward_collect: float = 100.0, reward_flip: float = 3.0,
                 reward_deal: float = -1.0, reward_win: float = 1000.0,
                 reward_illegal: float = -5.0, max_steps: int = 1200,
                 render_mode: Optional[str] = None) -> None:
        self.num_suits = num_suits
        self.base_seed = seed
        self._rng = np.random.default_rng(seed)
        self.reward_collect = reward_collect
        self.reward_flip = reward_flip
        self.reward_deal = reward_deal
        self.reward_win = reward_win
        self.reward_illegal = reward_illegal
        self.max_steps = max_steps
        self.render_mode = render_mode

        self.game: SpiderGame = SpiderGame.new(num_suits, seed=seed)
        self._steps = 0

        if _GYM_VERSION == "gymnasium":  # pragma: no cover
            from gymnasium import spaces
            self.action_space = spaces.Discrete(NUM_ACTIONS)
            self.observation_space = spaces.Box(low=-1.0, high=1.0,
                                                shape=(OBS_SIZE,), dtype=np.float32)
        elif _GYM_VERSION == "gym":  # pragma: no cover
            from gym import spaces
            self.action_space = spaces.Discrete(NUM_ACTIONS)
            self.observation_space = spaces.Box(low=-1.0, high=1.0,
                                                shape=(OBS_SIZE,), dtype=np.float32)

    # ---------------------------------------------------------------- 观测

    def _obs(self) -> "np.ndarray":
        if np is None:  # pragma: no cover
            raise RuntimeError("观测编码需要 numpy，请先 pip install numpy")
        obs = np.zeros(OBS_SIZE, dtype=np.float32)
        i = 0
        for col in self.game.cols:
            # 超长列优先保留明牌：从列头开始填，超过 MAX_COL_LEN 后丢弃尾部暗牌
            shown = col[-MAX_COL_LEN:] if len(col) > MAX_COL_LEN else col
            for j in range(MAX_COL_LEN):
                if j < len(shown):
                    card = shown[j]
                    obs[i + 0] = rank(card) / RANK_MAX          # 点数 0..1
                    obs[i + 1] = suit(card) / 3.0 if is_up(card) else 1.0
                    obs[i + 2] = 1.0 if is_up(card) else 0.0
                i += 3
        g = self.game
        globals_ = [
            g.completed / 8.0,
            g.deals_left / 5.0,
            g.face_down / 104.0,
            g.empty_columns / COLUMNS,
            1.0 if g.can_deal() else 0.0,
            1.0 if g.is_stuck() else 0.0,
        ]
        globals_ += [len(c) / 60.0 for c in g.cols]
        obs[i:i + len(globals_)] = globals_
        return obs

    def reset(self, *, seed: Optional[int] = None,
              options: Optional[Dict[str, Any]] = None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
            self.base_seed = seed
        shuffle_seed = None if self.base_seed is None else int(
            self._rng.integers(0, 2 ** 31 - 1))
        self.game = SpiderGame.new(self.num_suits, seed=shuffle_seed)
        self._steps = 0
        obs = self._obs()
        # 统一返回 (obs, info)：没装 gymnasium/gym 时调用方仍可用同一解包写法
        return obs, {"suits": self.num_suits, "seed": shuffle_seed}

    # ---------------------------------------------------------------- 动作

    def action_masks(self) -> "np.ndarray":
        """给 MaskablePPO 用的合法动作掩码（每个合法的"搬几张"各占一位）。"""
        if np is None:  # pragma: no cover
            raise RuntimeError("动作掩码需要 numpy，请先 pip install numpy")
        mask = np.zeros(NUM_ACTIONS, dtype=bool)
        for m in self.game.legal_moves():
            mask[encode_action(m)] = True
        if self.game.can_deal():
            mask[DEAL_ACTION] = True
        return mask

    def legal_actions(self) -> List[int]:
        return [int(i) for i in np.nonzero(self.action_masks())[0]]

    def step(self, action: int):
        move = decode_action(int(action))
        before = (self.game.completed, self.game.face_down)
        reward = 0.0
        illegal = False
        if move == DEAL:
            if not self.game.do_deal():
                reward += self.reward_illegal
                illegal = True
            else:
                reward += self.reward_deal
        else:
            if not self.game.apply(move):
                reward += self.reward_illegal
                illegal = True
        self._steps += 1

        gained = self.game.completed - before[0]
        flipped = max(0, before[1] - self.game.face_down)
        if gained:
            reward += self.reward_collect * gained
        if flipped:
            reward += self.reward_flip * flipped

        terminated = self.game.won or self.game.is_stuck()
        truncated = self._steps >= self.max_steps and not terminated
        if self.game.won:
            reward += self.reward_win
        obs = self._obs()
        info = {
            "illegal": illegal,
            "completed": self.game.completed,
            "deals_left": self.game.deals_left,
            "won": self.game.won,
            "stuck": self.game.is_stuck(),
        }
        if _GYM_VERSION == "gymnasium":
            return obs, reward, terminated, truncated, info
        return obs, reward, terminated or truncated, info

    # ---------------------------------------------------------------- 其它

    def render(self):  # pragma: no cover - 交互调试
        if self.render_mode == "ansi":
            return self.game.render()
        print(self.game.render())

    def close(self) -> None:  # pragma: no cover
        pass


# ---------------------------------------------------------------- 自检

if __name__ == "__main__":  # pragma: no cover
    for suits in (1, 2, 4):
        env = SpiderEnv(suits)
        for _ in range(3):
            env.reset(seed=42)
            total = 0.0
            steps = 0
            while True:
                mask = env.action_masks()
                assert mask.any(), "死局时应当 terminated 而不是无动作"
                action = int(np.random.choice(np.nonzero(mask)[0]))
                ret = env.step(action)
                if len(ret) == 5:
                    obs, reward, term, trunc, info = ret
                else:
                    obs, reward, term, info = ret
                    trunc = False
                total += reward
                steps += 1
                if term or trunc:
                    break
            print(f"{suits} 花色：{steps} 步，累计奖励 {total:.1f}，"
                  f"收台 {info['completed']}，剩余发牌 {info['deals_left']}")
