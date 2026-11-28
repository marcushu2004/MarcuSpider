"""基于截图的牌局捕捉骨架（模板匹配版）。

设计目标
--------
真实场景里最快的入局方式是"看着屏幕抄牌"，而抄牌最容易抄错顺序。本模块提供
一个**可运行、可替换**的骨架：

1. **标定**：用户手动点 3~5 个参考点（或直接给出 10 列的左上角坐标与牌间距），
   程序把每张牌的位置换算成像素矩形；
2. **识别**：对每个矩形做模板匹配（``cv2.matchTemplate``），取最高分模板；
3. **回退**：任何一列置信度低于阈值，或模板目录为空，就整体退回**手录**
   （把已识别的列预填好，用户只改错的那几列）。

依赖：``cv2`` / ``numpy`` / ``mss``（前两者本机已装）。**不需要 PIL**。
模板要求：``<suit>_<rank>.png``，例如 ``H_11.png``（S=0/C=1/D=2/H=3，rank 1~13），
尺寸统一 60x90 左右即可，程序内部会自动缩放到标定尺寸。

为什么会"骨架"
--------------
微软蜘蛛的牌面包含大量美术主题（卡背、季节皮肤），一套模板不可能覆盖所有皮肤；
模板匹配的准确率也受缩放/抗锯齿影响。这里刻意把"识别"与"决策"解耦：
本模块只负责**产出与 ``cli`` 的 ``entry`` 输入同格式的 10 列文本**，识别不准时
人眼扫一遍改两个数字，比反复调参更快。要升级成深度学习识别（如 YOLO/CRNN），
只需替换 ``recognize_columns()``。
"""

from __future__ import annotations

import json
import os
import re
from typing import Dict, List, Optional, Sequence, Tuple

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None

try:
    import numpy as np
except Exception:  # pragma: no cover
    np = None

try:
    from .cards import SUIT_CHARS
except ImportError:                      # 单独运行本文件时
    from cards import SUIT_CHARS          # type: ignore[no-redef]

# 必须与 cards.py 完全一致：0=♠S 1=♥H 2=♦D 3=♣C
# （早期骨架里写成 "SCDH" 会让导出的 entry 文本把 ♥/♣ 读反，已在 v2 修正）
SUIT_LETTERS = SUIT_CHARS
COLS = 10


# ---------------------------------------------------------------- 标定

class Calibration:
    """列坐标标定结果。

    ``col_x``   : 10 列的左上角 x
    ``top_y``   : 第一张（最上层，即栈顶可见）的 y
    ``step_y``  : 相邻两张牌的纵向间距（负值表示牌向下堆叠，通常为正）
    ``card_w/h``: 单张牌宽高（用于模板比对）
    """

    def __init__(self, col_x: Sequence[int], top_y: int, step_y: int,
                 card_w: int, card_h: int) -> None:
        if len(col_x) != COLS:
            raise ValueError(f"需要 {COLS} 个列坐标，收到 {len(col_x)} 个")
        self.col_x = [int(round(v)) for v in col_x]
        self.top_y = int(top_y)
        self.step_y = int(step_y)
        self.card_w = int(card_w)
        self.card_h = int(card_h)

    # --------------------------------------------------------------
    @classmethod
    def regular(cls, left: int, right: int, top_y: int, step_y: int,
                card_w: int = 72, card_h: int = 100) -> "Calibration":
        """等距 10 列（最常见的布局），按左右边界自动均分。"""
        span = (right - left) / (COLS - 1)
        return cls([left + i * span for i in range(COLS)], top_y, step_y,
                   card_w, card_h)

    def rect(self, col: int, row: int) -> Tuple[int, int, int, int]:
        x = self.col_x[col]
        y = self.top_y + row * self.step_y
        return x, y, self.card_w, self.card_h

    def to_dict(self) -> Dict[str, object]:
        return {"col_x": self.col_x, "top_y": self.top_y, "step_y": self.step_y,
                "card_w": self.card_w, "card_h": self.card_h}

    @classmethod
    def from_dict(cls, d: Dict[str, object]) -> "Calibration":
        return cls(d["col_x"], d["top_y"], d["step_y"], d["card_w"], d["card_h"])

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str) -> "Calibration":
        with open(path, encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))

    def calibrate_interactive(self, image) -> "Calibration":
        """在截图上点选列坐标（可选功能，需要 GUI 后端）。

        依次点击第 1 列的**牌左上角**、第 10 列的牌左上角、第 1 列第二张牌
        左上角，即可换算出完整标定。按 Esc 取消。
        """
        pts: List[Tuple[int, int]] = []

        def on_mouse(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 3:
                pts.append((x, y))
                cv2.circle(image, (x, y), 6, (0, 0, 255), -1)
                cv2.imshow("calibrate", image)

        cv2.imshow("calibrate", image)
        cv2.setMouseCallback("calibrate", on_mouse)
        while len(pts) < 3:
            if cv2.waitKey(50) & 0xFF == 27:
                break
        cv2.destroyWindow("calibrate")
        if len(pts) < 3:
            raise RuntimeError("标定被取消")
        (x0, y0), (x1, _), (_, y1) = pts
        return Calibration.regular(x0, x1, y0, max(1, y1 - y0),
                                   self.card_w, self.card_h)


# ---------------------------------------------------------------- 截屏

def grab_screen(region: Optional[Tuple[int, int, int, int]] = None):
    """截屏并返回 BGR ndarray。``region`` = (left, top, width, height)。"""
    try:
        import mss
    except Exception:  # pragma: no cover
        raise RuntimeError("未安装 mss：pip install mss")
    with mss.mss() as sct:
        monitor = sct.monitors[1] if region is None else {
            "left": region[0], "top": region[1],
            "width": region[2], "height": region[3]}
        shot = np.array(sct.grab(monitor))
    return shot[:, :, :3].copy()   # BGRA -> BGR


# ---------------------------------------------------------------- 模板

def load_templates(template_dir: str, size: Tuple[int, int]
                   ) -> Dict[Tuple[int, int], "np.ndarray"]:
    """读取 ``<S|C|D|H>_<rank>.png``，返回 {(suit, rank): 灰度图}。"""
    if cv2 is None:
        raise RuntimeError("未安装 opencv-python：pip install opencv-python")
    out: Dict[Tuple[int, int], "np.ndarray"] = {}
    if not os.path.isdir(template_dir):
        return out
    pat = re.compile(r"^([SCDHscdh])_(\d{1,2})\.(png|jpg|jpeg|bmp)$")
    for name in sorted(os.listdir(template_dir)):
        m = pat.match(name)
        if not m:
            continue
        suit = SUIT_LETTERS.index(m.group(1).upper())
        rank = int(m.group(2))
        if not 1 <= rank <= 13:
            continue
        img = cv2.imread(os.path.join(template_dir, name), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        out[(suit, rank)] = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    return out


def _edge(gray):
    return cv2.Canny(gray, 60, 160)


def _prep(gray, size):
    return cv2.resize(gray, size, interpolation=cv2.INTER_AREA)


def identify_card(patch_gray, templates, min_score: float = 0.55,
                  vis_h: Optional[int] = None):
    """单张牌识别。返回 (suit, rank, score)；不达标返回 (None, None, score)。

    ``vis_h`` 是"这张牌在屏幕上实际露出的高度"。蜘蛛牌桌里除最后一张外，每张牌
    都被下一张压住，只露出顶部一条；因此模板也必须裁成同样高度再比对，否则
    拿整张牌去比条带必然失配。
    """
    probe = patch_gray if patch_gray.dtype == np.uint8 else patch_gray.astype(np.uint8)
    ph, pw = probe.shape[:2]
    pool = {}
    for k, tpl in templates.items():
        t = tpl[:ph] if tpl.shape[0] >= ph else tpl
        if t.shape[:2] != (ph, pw):
            t = cv2.resize(t, (pw, ph), interpolation=cv2.INTER_AREA)
        pool[k] = t
    templates = pool
    probe_e = _edge(probe)
    best = (None, None, -1.0)
    for (suit, rank), tpl in templates.items():
        # 灰度相关性 + 边缘相关性取较大者：卡面偏白时灰度分布相近，边缘更稳
        r1 = cv2.matchTemplate(probe, tpl, cv2.TM_CCOEFF_NORMED).max()
        r2 = cv2.matchTemplate(probe_e, _edge(tpl), cv2.TM_CCOEFF_NORMED).max()
        score = max(float(r1), float(r2))
        if score > best[2]:
            best = (suit, rank, score)
    if best[2] < min_score:
        return None, None, best[2]
    return best


def recognize_columns(image_bgr, calib: Calibration, templates,
                      max_rows: int = 20, min_score: float = 0.55
                      ) -> Tuple[List[List[Tuple[int, int]]], List[float]]:
    """识别每一列的可见牌。

    返回 ``(columns, conf)``：
    - ``columns[i]`` 是第 i 列自上而下的 [(suit, rank), ...]，识别失败的点位被跳过；
    - ``conf[i]`` 是该列的最低置信度，用于判断是否需要人工复核。

    说明：屏幕上的牌"向下堆叠、只露出顶部一截"，所以按 ``step_y`` 逐行取样即可；
    遇到空白（无牌）时该行熵很低，直接判定为列尾。
    """
    if cv2 is None:
        raise RuntimeError("未安装 opencv-python：pip install opencv-python")
    gray_full = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    size = next(iter(templates.values())).shape[::-1] if templates else (calib.card_w, calib.card_h)
    columns: List[List[Tuple[int, int]]] = []
    confs: List[float] = []
    vis_h = max(8, min(calib.step_y, calib.card_h))
    for col in range(COLS):
        cards: List[Tuple[int, int]] = []
        worst = 1.0
        for row in range(max_rows):
            x, y, w, h = calib.rect(col, row)
            y2 = y + vis_h
            if y2 > gray_full.shape[0] or x + w > gray_full.shape[1] or x < 0 or y < 0:
                break
            patch = gray_full[y:y2, x:x + w]
            if patch.std() < 6.0:          # 纯色（桌面背景/空白）=> 该列结束
                break
            suit, rank, score = identify_card(patch, templates, min_score, vis_h)
            worst = min(worst, score)
            if suit is None:
                break                       # 置信度不足，交给人工复核
            cards.append((suit, rank))
        columns.append(cards)
        confs.append(worst)
    return columns, confs


# ---------------------------------------------------------------- 手录回退

def columns_to_entry_text(columns: Sequence[Sequence[Tuple[int, int]]]) -> str:
    """转成 ``cli entry`` 接受的文本：每列一行，形如 ``S5 S4 D3``（左上为空间）。"""
    lines = []
    for col in columns:
        lines.append(" ".join(f"{SUIT_LETTERS[s]}{r}" for s, r in col))
    return "\n".join(lines)


def manual_fix_dialog(columns: List[List[Tuple[int, int]]],
                      confs: Sequence[float], threshold: float = 0.55) -> str:
    """把识别结果打印出来，标出低置信度的列，让用户直接改。"""
    out = ["\n识别结果（* 表示置信度低，建议人工核对）:"]
    for i, (col, c) in enumerate(zip(columns, confs)):
        flag = "*" if c < threshold else " "
        text = " ".join(f"{SUIT_LETTERS[s]}{r}" for s, r in col) or "(空)"
        out.append(f"  列{i:>2}{flag} 置信 {c:.2f}  {text}")
    out.append("")
    out.append("把上面每列的内容改成正确牌面后，粘贴给 cli 的 entry 命令；")
    out.append("格式：每列一行，牌自下而上用 'S5 S4 D3' 表示（S♠ C♣ D♦ H♥，1=A 13=K）。")
    return "\n".join(out)


# ---------------------------------------------------------------- 自检

def render_card(suit: int, rank: int, w: int, h: int):
    """渲染一张"牌"（白底 + 黑框 + 左上角花色字母），仅用于自检。"""
    img = np.full((h, w, 3), 20, dtype=np.uint8)
    cv2.rectangle(img, (0, 0), (w - 1, h - 1), (245, 245, 245), -1)
    cv2.rectangle(img, (0, 0), (w - 1, h - 1), (30, 30, 30), 2)
    label = f"{SUIT_LETTERS[suit]}{rank}"
    # 注意：真实牌桌上每张牌只露出顶部约 25~30 px，点数和花色必须画在这一条里，
    # 否则截图里根本看不到（这也是"骨架"要提醒用户的第一个坑）。
    cv2.putText(img, label, (4, min(h - 4, 20)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(img, label, (4, h - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2, cv2.LINE_AA)
    return img


def make_synthetic_scene(cols: Sequence[Sequence[Tuple[int, int]]],
                         calib: Calibration):
    """生成一张"假的牌桌"用于自检：纯色背景 + 每张牌一个矩形 + 花色字母。"""
    pad = 40
    h = calib.top_y + calib.step_y * 22 + calib.card_h + pad
    w = max(calib.col_x) + calib.card_w + pad
    img = np.full((h, w, 3), 20, dtype=np.uint8)
    gray_chars = {}
    for ci, col in enumerate(cols):
        for ri, (suit, rank) in enumerate(col):
            x, y, cw, ch = calib.rect(ci, ri)
            card = render_card(suit, rank, cw, ch)
            img[y:y + ch, x:x + cw] = card
            gray_chars[f"{SUIT_LETTERS[suit]}{rank}"] = (x, y)
    return img


def self_test(card_w: int = 72, card_h: int = 100) -> bool:
    """不依赖真实屏幕的自检：合成场景 -> 切模板 -> 回识别 -> 比对。

    该自检只验证"标定 + 模板匹配 + 列解析"这条链路的连通性，
    不代表真实牌面的识别率（真实牌面有纹理与抗锯齿）。
    """
    import tempfile
    calib = Calibration.regular(left=60, right=60 + 9 * 84, top_y=100,
                                step_y=26, card_w=card_w, card_h=card_h)
    truth = [
        [(0, 7), (0, 6), (0, 5)],
        [(3, 12), (3, 11)],
        [(1, 13), (1, 12), (1, 11), (0, 1)],
        [(2, 4)],
        [], [(0, 9)],
        [(3, 3), (3, 2)],
        [(1, 6)],
        [(2, 10), (2, 9), (2, 8)],
        [(0, 13)],
    ]
    scene = make_synthetic_scene(truth, calib)
    tmp = tempfile.mkdtemp(prefix="mscap_")
    for s in range(4):
        for r in range(1, 14):
            name = f"{SUIT_LETTERS[s]}_{r}.png"
            cv2.imwrite(os.path.join(tmp, name),
                        render_card(s, r, card_w, card_h))
    templates = load_templates(tmp, (card_w, card_h))
    if len(templates) != 52:
        print(f"  [FAIL] 模板加载 {len(templates)}/52")
        return False
    cols, confs = recognize_columns(scene, calib, templates, max_rows=20)
    ok_struct = [len(c) for c in cols] == [len(t) for t in truth]
    print(f"  [{'OK' if ok_struct else 'FAIL'}] 列结构: {[len(c) for c in cols]} vs {[len(t) for t in truth]}")
    ok_cards = cols == [list(t) for t in truth]
    if not ok_cards:
        for i, (a, b) in enumerate(zip(cols, truth)):
            if a != list(b):
                print(f"       列{i} 识别 {a} != 真值 {list(b)}")
    print(f"  [{'OK' if ok_cards else 'FAIL'}] 牌面内容完全一致")
    ok_struct = ok_struct and ok_cards
    text = columns_to_entry_text(cols)
    print(f"  [OK] 可导出 entry 文本，{len(text.splitlines())} 行")
    return ok_struct


# ---------------------------------------------------------------- 命令行

def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="从截图捕捉蜘蛛纸牌牌局（骨架）")
    ap.add_argument("--self-test", action="store_true", help="跑内置自检（不需要屏幕）")
    ap.add_argument("--calib", default="", help="标定文件 JSON；不传则用等距默认值")
    ap.add_argument("--template-dir", default="templates", help="模板目录")
    ap.add_argument("--region", default="", help="截屏区域 left,top,width,height")
    ap.add_argument("--save-shot", default="", help="把截图另存为 PNG 便于标定")
    ap.add_argument("--min-score", type=float, default=0.55)
    args = ap.parse_args(argv)

    if args.self_test:
        print("capture 自检：")
        return 0 if self_test() else 1

    if cv2 is None or np is None:
        print("缺少 opencv/numpy，无法运行捕捉模块。")
        return 2

    if args.calib and os.path.exists(args.calib):
        calib = Calibration.load(args.calib)
    else:
        # 默认按 1920x1080 常见布局给一组初值，可用 --calib 覆盖
        calib = Calibration.regular(left=280, right=1640, top_y=300, step_y=26)
        print("未提供标定文件，使用默认等距布局（如识别位置偏移，请先用 --save-shot 截图后标定）")

    region = None
    if args.region:
        region = tuple(int(v) for v in args.region.split(","))  # type: ignore[assignment]
    image = grab_screen(region)
    if args.save_shot:
        cv2.imwrite(args.save_shot, image)
        print(f"截图已保存：{args.save_shot}")

    templates = load_templates(args.template_dir, (calib.card_w, calib.card_h))
    if not templates:
        print(f"模板目录 {args.template_dir} 为空或没有 <S|C|D|H>_<1..13>.png。")
        print("=> 无法自动识别，请回退手录：cli 的 entry 命令。")
        return 3
    cols, confs = recognize_columns(image, calib, templates, min_score=args.min_score)
    print(manual_fix_dialog(cols, confs, args.min_score))
    print("\n--- entry 文本（可直接粘贴）---")
    print(columns_to_entry_text(cols))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
