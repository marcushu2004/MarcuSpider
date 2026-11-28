"""MarcuSpider v2 —— 支持 1/2/4 花色的蜘蛛纸牌核心库。

模块划分：
- cards      牌编码与文本解析
- game       规则引擎（合法动作含"搬几张"、发牌结算、死局判定、可序列化）
- solver     规则 + 搜索求解器（无 torch）
- logic_v2   Gym 环境封装（供 PPO 训练，gymnasium/numpy 可选）
- cli        命令行 / 文本交互
- ms_savegame 微软纸牌存档（.sgi / YFFI）解析
- capture    截图捕捉（cv2 + mss）
"""

__version__ = "2.0.0"

from .game import DEAL, Move, SpiderGame  # noqa: F401
from .solver import Solver, Suggestion  # noqa: F401
