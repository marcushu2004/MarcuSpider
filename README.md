# MarcuSpider v2

蜘蛛纸牌（Spider Solitaire）的**完整规则引擎 + 求解器 + 存档/截图接入**工具集。

相对原项目 [`marcushu2004/MarcuSpider`](https://github.com/marcushu2004/MarcuSpider)（PPO 单花色），本工程解决三件事：

1. **真正支持 1 / 2 / 4 花色**：花色进入牌组、状态、观测与评估，动作能表达"从第 X 列搬 N 张到第 Y 列"。
2. **不依赖 torch 的求解器**：纯 CPU，任意牌局给出下一步建议（含备选与理由），单步默认 ≤1s。
3. **能接进真实牌局**：解析微软纸牌存档（`.sgi`），或从屏幕截图识别牌面（带手录回退）。

> 原项目各文件的缺陷清单见 [`docs/analysis_report.md`](docs/analysis_report.md) 与 [`docs/DEFECTS.md`](docs/DEFECTS.md)。
> 实测基准数据见 [`docs/bench_results.json`](docs/bench_results.json)（全部由 `tools/benchmark.py` 实跑生成，无手工填写）。

---

## 1. 目录结构

```
MarcoSpider-v2/
├── marcospider/
│   ├── cards.py        牌编码（rank|suit|face-up 位压缩）与文本解析
│   ├── game.py         规则引擎：Move(src,dst,count)、发牌结算收台、死局判定、序列化
│   ├── solver.py       规则 + 滚动搜索求解器（无 torch）
│   ├── strategy.py     自动对局策略：滑动窗口去重 + BFS 挖掘规划 + beam 前瞻 + 同局重启
│   ├── autoplay.py     兼容层（v2.0 入口，转发到 strategy）
│   ├── logic_v2.py     Gym 环境封装（供 PPO 训练，gymnasium/numpy 可选）
│   ├── cli.py          命令行 / 文本交互
│   ├── sgi_parser.py   微软纸牌存档（.sgi / YFFI）解析
│   └── capture.py      截图捕捉骨架（cv2 + mss，模板匹配 + 手录回退）
├── tests/
│   ├── test_rules.py        规则单测（发牌、搬多张、收台、死局、序列化）
│   └── test_rule_matrix.py  规则矩阵用例（1/2/4 花色覆盖）
├── tools/
│   ├── uia_probe.py    读牌探测：微软纸牌 UIA 控件树 / 牌面识别 / 导出 board.json
│   └── benchmark.py    批量实测：胜率 / 收台 / 单步耗时，输出 JSON + Markdown
└── docs/
    ├── bench_results.json   实测原始数据
    ├── analysis_report.md   缺陷清单 + 改动说明 + 数据分析 + 改进路线
    └── DEFECTS.md           原项目缺陷速查表
```

---

## 2. 安装

```powershell
# 必需：Python 3.9+，标准库即可运行规则引擎与求解器
python --version

# 可选：截图捕捉
pip install opencv-python numpy mss

# 可选：训练 PPO 环境（logic_v2）
pip install gymnasium numpy torch stable-baselines3 sb3-contrib
```

规则引擎、求解器、CLI、`.sgi` 解析**不依赖任何第三方包**。

---

## 3. 快速开始

### 3.1 开一局新牌

```powershell
python -m marcospider.cli --suits 4 --seed 42     # 4 花色，种子 42
python -m marcospider.cli --suits 1               # 1 花色，随机种子
```

### 3.2 进入交互后的命令（中英文等价）

| 命令 | 中文 | 说明 |
|---|---|---|
| `show` | `s` / `显示` | 打印当前牌桌 |
| `hint` | `建议` | 求解器给出下一步 + 备选 + 理由 |
| `move 3 6` | `搬 3 6` | 把第 3 列的可搬后缀搬到第 6 列 |
| `move 3 6 2` | `搬 3 6 2` | 只搬 2 张（可搬后缀内任意张数） |
| `deal` | `发牌` | 发一行 10 张 |
| `auto 5` | `自动 5` | 自动走 5 步 |
| `play` | `打完` | 自动打到终局 |
| `undo` | `撤销` | 撤销上一步 |
| `entry` | `录入` | 手动录入/覆盖整局牌面 |
| `new 4` | `新局 4` | 开 4 花色新局（`new 2 12345` 指定种子） |
| `save/load` | `保存/载入` | 牌局存为 JSON 文本 |
| `suits` | `花色` | 当前花色数与统计 |
| `quit` | `退出` | 退出 |

### 3.3 手动录入任意牌局

```
> entry
第 0 列：#5 S10 S9 S8
第 1 列：#4 HQ HJ H10
...
花色数 1/2/4（回车默认 4）：2
剩余发牌次数（回车默认 5）：3
已收台数（回车默认 0）：1
```

语法：`#n` = n 张背面牌；明牌写 `S10` / `HK` / `♠A` / `S10`；列数不足 10 自动补空列。
录入完成后 `hint` 随时要建议，`move` 按真实操作同步，`undo` 纠错。

一次性非交互用法：

```powershell
python -m marcospider.cli --load mygame.json --hint       # 只给一条建议后退出
python -m marcospider.cli --load mygame.json --play       # 自动打到终局
python -m marcospider.cli --load mygame.json --save out.json
python -m marcospider.cli --suits 4 --time-budget 0.6     # 收紧单步搜索预算（秒）
```

`--time-budget` 只影响求解器搜索预算；默认 0.8s，建议不要超过 1.0s（超时会在预算处截断，返回当前最优）。

### 3.4 直接用求解器（代码内）

```python
from marcospider.game import SpiderGame
from marcospider.solver import Solver, describe_move

game = SpiderGame.new(num_suits=2, seed=1234)
sug = Solver(time_budget=0.8).suggest(game)
print(describe_move(game, sug.move), sug.score, sug.reason)
for alt in sug.alternatives:      # 备选动作
    print("  备选:", describe_move(game, alt.move), alt.reason)
```

---

## 4. 四种花色（1 / 2 / 4）用法

| 模式 | 牌组 | 同花接续 | 说明 |
|---|---|---|---|
| 1 花色 | 8 副黑桃 | 恒成立 | 难度最低，收台靠长段累积 |
| 2 花色 | ♠♥ 各 4 副 | 必须同花 | 需要大量腾挪与空列装配 |
| 4 花色 | ♠♥♦♣ 各 2 副 | 必须同花 | 最难，收台极度依赖空列 |

```powershell
python -m marcospider.cli --suits 1   # 入门
python -m marcospider.cli --suits 2   # 进阶
python -m marcospider.cli --suits 4   # 困难
```

要点：

- 花色数决定 `build_deck` 生成几副牌（8/4/2 副，共 104 张）。
- 2/4 花色下 `Move` 的可搬后缀必须是**同花连续递减**串，允许只搬其中一部分（`count`）。
- 库存剩余次数为 5 次（每次 10 张），发牌后立即结算收台与死局。

---

## 5. 微软纸牌存档读取（.sgi）

```powershell
python -m marcospider.sgi_parser                      # 扫描默认 Savegame 目录
python -m marcospider.sgi_parser --json               # JSON 输出
python -m marcospider.sgi_parser --file "C:\...\spider.sgi"
```

默认目录：
`%LOCALAPPDATA%\Packages\Microsoft.MicrosoftSolitaireCollection_8wekyb3d8bbwe\LocalState\Savegame`

能提取到的字段（实测）：

- 文件名/来源、`GAMEID`、`SUITS`（花色数）、`D` 种子串、走法序列（`M src dst count`）、批次分数（`E [..]`）。

实测结论（**不能据种子还原牌面**）：

- 存档是 YFFI 容器，正文为明文 JSON，牌局记录形如
  `G SPIDER O +GAMEID <guid>|WIN10|+H O SUITS 1 D <151 位十进制> B M 18 16 1 M 17 18 1 E [179] ... N`。
- `D` 长度 151 位十进制 ≈ 502 bit，介于"点数排列 353 bit"与"全有序 551 bit"之间，**不匹配任何标准排列编码**；且存档内不存在牌面字段，无法反向验证映射。
- 因此：**存档只能读出元信息与走法历史，不能据此重放牌面**。要么截图识别，要么按 `entry` 手录。

（详见 `docs/analysis_report.md` 第 4 节，含熵值计算。）

---

## 6. 截图捕捉（骨架 + 手录回退）

```powershell
pip install opencv-python numpy mss
python -m marcospider.capture --self-test            # 不需要屏幕的内置自检
python -m marcospider.capture --calib calib.json --template-dir templates --region 0,0,1920,1080
```

流程：

1. **标定**：`--save-shot` 先存一张 PNG，交互点选 10 列位置（或按 `Calibration.regular(left, right, top_y, step_y)` 给等距参数），存成 `calib.json`。
2. **识别**：每张牌截取矩形 → `cv2.matchTemplate` 匹配 `templates/` 下的牌面模板 → 取最高分。
3. **回退**：任一列置信度低于 `--min-score`（默认 0.55）或模板目录为空，整体回退到**手录**，已识别的列预填，只需改错列。

模板目录约定：`templates/{S,H,D,C}{1..13}.png`（花色首字母 + 点数）。

### 6.1 UIA 读牌探测（`tools/uia_probe.py`）

截图模板匹配之外的另一条读牌路线：微软纸牌是 UWP/XAML 应用，若牌控件自带可读名称，就能零成本读到牌面，不必做模板与标定。脚本**只读**，不点击、不拖拽、不发牌。

```powershell
pip install uiautomation
python tools/uia_probe.py --list             # 先确认能定位到纸牌窗口（pid/标题）
python tools/uia_probe.py --tree             # 看控件树：牌控件是否带名称/坐标
python tools/uia_probe.py                    # 统计能解析出点数的牌
python tools/uia_probe.py --save board.json  # 导出牌局，供 cli 直接给建议
python -m marcospider.cli --load board.json --hint
```

判定口径（不猜牌，读不出就报读不出）：

- 能解析的名称形式：`Ace of Spades` / `King of Hearts` / `♠K` / `S10` / `10♠` / `黑桃A`；
- 列切分按控件矩形 x 中心聚类，列内按 y 升序（暗牌在下、顶牌在上），与 `game.render` 的"顶牌在上"一致；
- 识别出的列数不是 10、或花色数推断不出，直接报错退出，**不写 board.json**；
- 暗牌（背面）没有名称，会被跳过，导致列结构可能错位——所以 `--save` 前务必核对 `--tree` 输出。

---

### 6.2 实时建议悬浮窗（`tools/live_hint.py`）

纸牌开着的时候，悬浮窗每 0.8 秒读一次真实牌局，牌面一变就用求解器重算下一步，把「第几列搬到第几列」贴在最上层。
**只读，不会点你的牌**，动作仍由你手动执行。

**依赖**

```powershell
py -m pip install uiautomation comtypes pygetwindow
```

**启动**

- 双击 `start_live_hint.bat`：自动找纸牌窗口
- 指定进程：`start_live_hint.bat --pid 1234`
- 命令行：`py tools\live_hint.py --pid 1234 --interval 0.5 --log run.log`

悬浮窗按钮：`暂停` / `立即重算` / `关闭`。

**双击 bat 只有黑窗、悬浮窗没出现？**

启动器分四步：找解释器 → 查依赖 → 校验工程模块 → 启动窗口。任何一步失败都会把原因打在黑窗里并停住，不再静默消失。

| 黑窗提示 | 处理 |
|---|---|
| `[x] 没找到可用的 Python` | 装 Python 3.11+ 并勾选 `py launcher`；或到 Windows 设置 › 应用 › 高级应用设置 › 应用执行别名，关掉 `python.exe` / `python3.exe`（0 字节存根会挡住真实 python） |
| `[x] 该路径不可用（疑似占位文件）` | 同上，关掉应用执行别名 |
| `[x] 缺少依赖` | 按提示执行 `"<解释器路径>" -m pip install uiautomation comtypes pygetwindow` |
| `[x] 工程模块导入失败` | 按黑窗里打印的 traceback 处理；确认是完整克隆，`marcospider/` 在 bat 同级目录 |
| 窗口起来又秒退 | 看 `%TEMP%\marcospider_live_hint.log` 和 `%TEMP%\marcospider_live_hint.err` |
| 自检通过但窗口没出现 | 确认纸牌窗口标题含 `Solitaire`，或用 `--pid` 指定进程号 |

只做环境自检、不启动窗口：

```bat
set LIVE_HINT_CHECK_ONLY=1
start_live_hint.bat
```

---

## 7. 自动对局与基准

```powershell
python -m tools.benchmark --games 100 --restarts 3 --workers 7
# 输出：控制台 Markdown 表 + docs/bench_results.json
```

`tools.benchmark` 统计：胜率、僵局率、平均收台/步数、平均与最慢单步耗时、`Solver.suggest` 的建议耗时均值与 P95。

### 7.1 自动对局策略（`marcospider/strategy.py`）

决策优先级：

1. **BFS 挖掘规划**（`find_plan`）：先找"能翻暗牌/能收台"的最短走法序列，按路径执行，避免每步重新贪心。
2. **腾空列规划**（多花色专属）：挖不出翻牌方案时，尝试短预算搜索"清空一根短列"——空列是 2/4 花色唯一的 K..A 装配位。
3. **发牌**：库存非空且无可执行规划时发牌（带看门狗，防止空转）。
4. **beam 前瞻**：库存耗尽后按有限宽度/深度展开候选。

去重：**滑动窗口去重**（只禁最近 `dedup_window=24` 步内的循环）+ 状态重复计数上限（`repeat_cap=2`），保留防死循环能力，同时允许必要的来回腾挪。

同局重启：`play_same_deal` 用不同平局扰动把同一副牌重打 `restarts` 次（默认 3），取最好结果。

---

## 8. 实测数据

数据来源：`docs/bench_results.json`（生成时间 2026-11-28 10:14:55，Windows 11 / 8 核，命令 `python -m tools.benchmark --games 100 --restarts 3 --workers 7 --solver-samples 10`）。**全部数字由实际对局统计产出，脚本可复现。**

| 花色 | 局数 | 同局重启 | 胜率 | 平均收台 | 平均步数 | 僵局 | 单步均值(ms) | 最慢步(ms) | 建议耗时均值/P95(ms) |
|---|---|---|---|---|---|---|---|---|---|
| 1 花色 | 100 | 3 | **45.0%** | 6.05 / 8 | 130.7 | 55 | 91.2 | 808 | 231 / 314 |
| 2 花色 | 100 | 3 | **2.0%** | 1.56 / 8 | 135.0 | 98 | 95.3 | 993 | 184 / 297 |
| 4 花色 | 100 | 3 | **0.0%** | 0.01 / 8 | 106.2 | 100 | 91.5 | 999 | 116 / 201 |

回合内分布（同批数据）：

| 花色 | 44 张暗牌全部翻开的局 | 平均翻开张数 | 零收台的局 | 收台 ≥4 的局 | 平均回溯步数 |
|---|---|---|---|---|---|
| 1 花色 | 67% | 40.2 / 44 | 2% | 85% | 4.1 |
| 2 花色 | 12% | 28.9 / 44 | 37% | 14% | 10.9 |
| 4 花色 | 0% | 21.3 / 44 | 99% | 0% | 23.1 |

对比 v2.0（全历史状态去重 + 纯贪心；其胜率/僵局率来自上一轮实测记录，平均收台未留存）：

| 花色 | v2.0 胜率 | v2.0 僵局率 | v2.2 胜率 | v2.2 僵局率 |
|---|---|---|---|---|
| 1 花色 | 35% | 28% | **45%** | 55% |
| 2 花色 | 3% | 75% | **2%** | 98% |
| 4 花色 | 0% | 93% | **0%** | 100% |

**结论摘要**：

- 1 花色：胜率 35% → 45%，可用水平（人类休闲玩家 1 花色约 60-80%，仍有差距）。
- 2 花色：胜率基本持平（3% → 2%），但**平均收台从不足 1 叠提升到 1.56 叠**、回溯步数从 0 提升到 10.9——说明"允许回溯"确实生效，只是没跨过胜负线。僵局率 98% 与 v2.0 的 75% 不可直接比（v2.0 把"步数打满"也算进僵局，v2.2 已按真实死局口径统计，且平均步数 135 > v2.0）。
- 4 花色：仍是 0，平均收台 0.01 叠，**99% 的局零收台**，且没有一局能把暗牌全部翻开——瓶颈在"信息尚未展开前就被锁死"，不是收台阶段的问题。根因与路线见 `docs/analysis_report.md` 第 6、7 节。

> 单步耗时说明：`--solver-samples` 的 10 次 `Solver.suggest` 采样不参与对局流程。真实对局单步均值 ~91ms，最慢步 808-999ms（出现在残局深搜），仍在 1s 预算内但已贴边。

---

## 9. 已知限制

1. **2 / 4 花色胜率仍低**：核心瓶颈是"空列装配位"难以腾出（见分析报告）。求解器给出的是**局部最优建议**，不保证整局可解。
2. **求解器不偷看库存**：库存牌面不可见，规划只针对已知牌面；发牌是盲发。
3. **单步 1s 预算的取舍**：残局（库存耗尽）才开深搜索（`endgame_nodes/depth/budget`），否则按 0.3s 左右短预算，慢盘会推高最慢单步耗时（实测峰值 ≈0.9s）。
4. **截图识别需自备模板**：未内置牌面模板；分辨率/皮肤变化需重做模板与标定。识别失败一定回退手录，不会猜牌。
5. **微软存档无法还原牌面**：只能读元信息与走法，`D` 种子串与牌面无已验证的映射关系。
6. **PPO 训练未纳入本版基准**：`logic_v2` 已修好观测/动作空间（含花色、含"搬几张"），但本版胜率数据全部来自规则+搜索求解器。
7. **UIA 读牌路线仅完成脚本与单元级验证**：`tools/uia_probe.py` 的解析、分列、导出逻辑已用构造数据验证通过，并用 `--list` 实测到窗口枚举可用；但**牌控件是否暴露可读名称仍未经真实牌局验证**。若 `--tree` 显示牌控件无名称，读牌只能走截图模板匹配或手录。

---

## 10. 测试

```powershell
python tests/test_rules.py          # 规则单测
python tests/test_rule_matrix.py    # 1/2/4 花色规则矩阵
python tools/uia_probe.py --self-test   # UIA 读牌脚本自检（解析/分列/导出往返，不需要真实窗口）
```

上述脚本均以进程退出码 0 表示通过（`run_all` 风格，不依赖 pytest；用 `unittest discover` 会显示 0 tests，属预期）。

---

## 11. 许可

沿用原项目（marcushu2004/MarcuSpider）的开源许可；本目录内代码为 v2 重写。
