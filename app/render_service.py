from PIL import Image, ImageDraw, ImageFont
from app.geometry import expand_rect
import os
import re
import json
import time
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict, Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from paddleocr import PaddleOCR
def crop_safe(image_bgr: np.ndarray, rect_xywh: List[int]) -> np.ndarray:
    x, y, w, h = rect_xywh
    H, W = image_bgr.shape[:2]
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(W, x + w), min(H, y + h)
    return image_bgr[y1:y2, x1:x2]

#作用：估计 ROI 中“文字像素”的二值掩码
def estimate_text_mask_in_roi(roi_bgr: np.ndarray) -> np.ndarray:
    if roi_bgr.size == 0:
        return np.zeros((1, 1), dtype=np.uint8)
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)

    thr1 = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 21, 12)
    thr2 = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 21, 12)
    mask = cv2.bitwise_or(thr1, thr2)

    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    _, S, V = cv2.split(hsv)

    dark = (V < np.percentile(V, 42)).astype(np.uint8) * 255
    sat = (S > np.percentile(S, 78)).astype(np.uint8) * 255
    mask = cv2.bitwise_or(mask, dark)
    mask = cv2.bitwise_or(mask, sat)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    return mask

#作用：严格估计文字颜色（黑 / 白 / 彩色）

from sklearn.cluster import KMeans

from sklearn.cluster import KMeans

import os
import cv2
import numpy as np
from typing import List, Tuple
from sklearn.cluster import KMeans

# 假设 crop_safe 和 estimate_text_mask_in_roi 已经在外部定义
# ...

import os
import cv2
import numpy as np
from typing import List, Tuple
from sklearn.cluster import KMeans

# 假设 crop_safe 和 estimate_text_mask_in_roi 已经在外部定义
# ...

def estimate_text_color_bgr_strict(
    image_bgr: np.ndarray,
    rect_xywh: List[int],
    prefer_dark_text: bool = False,
    region_name: str = "",
    debug_prefix: str = ""
) -> Tuple[Tuple[int, int, int], str]:
    debug_prefix = False

    x, y, w, h = rect_xywh
    roi = crop_safe(image_bgr, rect_xywh)

    # print("\n==============================")
    # print(f"[DEBUG] Region: {region_name}, Rect: {rect_xywh}")
    # print("==============================")

    if roi.size == 0:
        # print("[DEBUG] ROI empty → fallback_black")
        return (0, 0, 0), "fallback_black"

    # 1. 生成 mask
    mask = estimate_text_mask_in_roi(roi)
    nz = np.count_nonzero(mask)
    # print(f"[DEBUG] mask shape = {mask.shape}, nonzero = {nz}")

    # 保存 ROI 和 Mask 可视化
    if debug_prefix:
        os.makedirs("debug_masks", exist_ok=True)
        cv2.imwrite(f"debug_masks/{debug_prefix}_roi_{x}_{y}.png", roi)
        cv2.imwrite(f"debug_masks/{debug_prefix}_mask_{x}_{y}.png", mask)

        # 将非 mask 区域变成黄色，方便 Check
        roi_yellow_bg = roi.copy()
        roi_yellow_bg[mask == 0] = (0, 255, 255)
        
        # 拼接 ROI + mask + 黄底可视化
        mask_vis = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        concat = np.hstack([roi, mask_vis, roi_yellow_bg])
        cv2.imwrite(f"debug_masks/{debug_prefix}_concat_{x}_{y}.png", concat)

    if nz < 8:
        # print("[DEBUG] mask too small → fallback_black")
        return (0, 0, 0), "fallback_black"

    # 2. 提取文字像素
    pixels = roi[mask > 0]
    if pixels.size == 0:
        # print("[DEBUG] no pixels in mask → fallback_black")
        return (0, 0, 0), "fallback_black"

    # 限制像素数量
    if len(pixels) > 10000:
        idx = np.random.choice(len(pixels), 10000, replace=False)
        pixels_sample = pixels[idx]
    else:
        pixels_sample = pixels

    # 3. KMeans 聚类
    try:
        kmeans = KMeans(n_clusters=2, random_state=0).fit(pixels_sample)
        labels = kmeans.labels_
        centers = kmeans.cluster_centers_

        # print(f"[DEBUG] KMeans clusters = 2")

        unique, counts = np.unique(labels, return_counts=True)
        for cid, cnt in zip(unique, counts):
            c = centers[cid]
            # print(f"[DEBUG] Cluster {cid}: count={cnt}, center BGR=({int(c[0])},{int(c[1])},{int(c[2])})")

        # 默认找最大簇
        largest_cluster = unique[np.argmax(counts)]
        selected_cluster = largest_cluster

        # ==========================================
        # 新增核心逻辑：防止选择白色/浅灰色背景
        # ==========================================
        if len(unique) == 2:
            c0 = centers[0]
            c1 = centers[1]
            
            # 计算两个簇的视觉亮度 (Luminance)，公式: 0.299*R + 0.587*G + 0.114*B
            # 注意 OpenCV 默认是 BGR 格式
            lum0 = 0.114 * c0[0] + 0.587 * c0[1] + 0.299 * c0[2]
            lum1 = 0.114 * c1[0] + 0.587 * c1[1] + 0.299 * c1[2]
            
            if prefer_dark_text:
                # 如果业务明确说明偏好深色文字，直接选最暗的那个簇
                selected_cluster = 0 if lum0 < lum1 else 1
                # print(f"[DEBUG] prefer_dark_text=True, forced to select darker cluster: {selected_cluster}")
            else:
                # 否则进行智能判断：如果最大簇太亮（接近白色/浅灰色），则切换到另一个簇
                largest_lum = lum0 if largest_cluster == 0 else lum1
                other_cluster = 1 - largest_cluster
                other_lum = lum1 if largest_cluster == 0 else lum0
                
                # 亮度阈值设为 180 (0-255范围，大于180通常是较浅的灰白色)
                # 并且确保另一个簇确实比它暗 (相差至少20)，才进行切换
                if largest_lum > 180 and other_lum < largest_lum - 20:
                    selected_cluster = other_cluster
                    # print(f"[DEBUG] Largest cluster {largest_cluster} is too light (lum={largest_lum:.1f}). Switching to darker text cluster {selected_cluster} (lum={other_lum:.1f})")

        # 提取最终选定簇的颜色
        color = centers[selected_cluster]
        bgr = tuple(int(v) for v in color)

        # print(f"[DEBUG] Final Selected cluster = {selected_cluster}, color = {bgr}")

        return bgr, "kmeans_color"

    except Exception as e:
        print(f"[DEBUG] KMeans failed: {e}")
        med = np.median(pixels, axis=0)
        bgr = tuple(int(v) for v in med)
        print(f"[DEBUG] fallback median color = {bgr}")
        return bgr, "kmeans_fallback_median"




#作用：根据背景亮度自动选择黑字或白字
def pick_contrast_text_color_rgb(image_bgr: np.ndarray, rect_xywh: List[int]) -> Tuple[int, int, int]:
    roi = crop_safe(image_bgr, rect_xywh)
    if roi.size == 0:
        return (0, 0, 0)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    m = float(np.mean(gray))
    return (0, 0, 0) if m > 160 else (255, 255, 255)


def estimate_background_color_bgr(image_bgr: np.ndarray, rect_xywh: List[int]) -> Tuple[int, int, int]:
    roi = crop_safe(image_bgr, rect_xywh)
    if roi.size == 0:
        return (255, 255, 255)

    mask = estimate_text_mask_in_roi(roi)
    bg_mask = (mask == 0)

    if np.count_nonzero(bg_mask) < 40:
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        _, _, V = cv2.split(hsv)
        bg_mask = V >= np.percentile(V, 55)

    pixels = roi[bg_mask]
    if pixels.size == 0:
        return (255, 255, 255)

    med = np.median(pixels.reshape(-1, 3), axis=0)
    return (int(med[0]), int(med[1]), int(med[2]))


# def estimate_alignment_in_cell(cell_rect: List[int], text_rect: List[int]) -> str:
#     cx, cy, cw, ch = cell_rect
#     tx, ty, tw, th = text_rect

#     left_gap = tx - cx
#     right_gap = (cx + cw) - (tx + tw)
#     if cw <= 0:
#         return "center"

#     left_ratio = left_gap / max(1.0, cw)
#     right_ratio = right_gap / max(1.0, cw)

#     if left_ratio <= 0.10 and right_ratio >= 0.18:
#         return "left"
#     if right_ratio <= 0.10 and left_ratio >= 0.18:
#         return "right"

#     diff = abs(left_gap - right_gap) / max(1.0, cw)
#     if diff <= 0.10:
#         return "center"

#     return "left" if left_gap < right_gap else "right"

def estimate_alignment_in_cell(cell_rect, text_rect):
    cx, cy, cw, ch = cell_rect
    tx, ty, tw, th = text_rect

    left_gap = tx - cx
    right_gap = (cx + cw) - (tx + tw)

    left_ratio = left_gap / max(1.0, cw)
    right_ratio = right_gap / max(1.0, cw)

    # print("\n================ ALIGN DEBUG ================")
    # print(f"cell_rect = {cell_rect}")
    # print(f"text_rect = {text_rect}")
    # print(f"left_gap = {left_gap}, right_gap = {right_gap}")
    # print(f"left_ratio = {left_ratio:.3f}, right_ratio = {right_ratio:.3f}")

    if left_ratio <= 0.10 and right_ratio >= 0.18:
        # print("→ ALIGN = LEFT (rule 1)")
        return "left"

    if right_ratio <= 0.10 and left_ratio >= 0.18:
        # print("→ ALIGN = RIGHT (rule 2)")
        return "right"

    diff = abs(left_gap - right_gap) / max(1.0, cw)
    # print(f"center diff = {diff:.3f}")

    if diff <= 0.10:
        # print("→ ALIGN = CENTER (rule 3)")
        return "center"

    if left_gap < right_gap:
        # print("→ ALIGN = LEFT (fallback)")
        return "left"
    else:
        # print("→ ALIGN = RIGHT (fallback)")
        return "right"


#作用：判断文字是否为粗体
def estimate_is_bold(image_bgr: np.ndarray, rect_xywh: List[int]) -> bool:
    roi = crop_safe(image_bgr, rect_xywh)
    if roi.size == 0:
        return False

    mask = estimate_text_mask_in_roi(roi)
    h, w = mask.shape[:2]
    if h < 6 or w < 6:
        return False

    fg = float(np.count_nonzero(mask)) / float(mask.size)
    if fg < 0.03:
        return False

    skel_ref = cv2.erode(mask, np.ones((2, 2), np.uint8), iterations=1)
    fg2 = float(np.count_nonzero(skel_ref)) / float(mask.size)

    if fg2 <= 0:
        return False

    thickness_ratio = fg / max(1e-6, fg2)
    return thickness_ratio > 1.48


def overlay_table_grid_lines(
    base_bgr: np.ndarray,
    grid_mask: np.ndarray,
    table_rect: Optional[Tuple[int, int, int, int]],
    *,
    line_color_bgr: Tuple[int, int, int] = (0, 0, 0),
    alpha: float = 0.65,
    dilate_iter: int = 1,
) -> np.ndarray:
    if table_rect is None or grid_mask is None:
        return base_bgr
    x, y, w, h = table_rect
    H, W = base_bgr.shape[:2]
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(W, x + w), min(H, y + h)

    mask = grid_mask
    if mask.ndim == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    mask = mask[y1:y2, x1:x2]

    if dilate_iter > 0:
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        mask = cv2.dilate(mask, k, iterations=dilate_iter)

    m = (mask > 0).astype(np.float32)
    if m.size == 0:
        return base_bgr

    out = base_bgr.copy()
    roi = out[y1:y2, x1:x2].astype(np.float32)
    line = np.zeros_like(roi)
    line[:] = np.array(line_color_bgr, dtype=np.float32)

    a = alpha * m[..., None]
    roi2 = roi * (1.0 - a) + line * a
    out[y1:y2, x1:x2] = np.clip(roi2, 0, 255).astype(np.uint8)
    return out

def resolve_font_path(normal_path: str, bold_path: Optional[str], want_bold: bool) -> str:
    if want_bold and bold_path and os.path.exists(bold_path):
        return bold_path
    return normal_path


def fit_text_to_box(
    draw: ImageDraw.ImageDraw,
    text: str,
    font_path: str,
    box_w: int,
    box_h: int,
    max_font_size: int = 28,
    min_font_size: int = 8,
    padding: int = 2,
) -> Tuple[ImageFont.FreeTypeFont, List[str], int]:
    box_w2 = max(1, box_w - 2 * padding)
    box_h2 = max(1, box_h - 2 * padding)

    def wrap(font: ImageFont.FreeTypeFont, s: str) -> List[str]:
        if " " in s.strip():
            words = s.split()
            lines, line = [], ""
            for w in words:
                test = (line + " " + w).strip()
                if draw.textlength(test, font=font) <= box_w2:
                    line = test
                else:
                    if line:
                        lines.append(line)
                    if draw.textlength(w, font=font) > box_w2:
                        tmp = ""
                        for ch in w:
                            t2 = tmp + ch
                            if draw.textlength(t2, font=font) <= box_w2:
                                tmp = t2
                            else:
                                if tmp:
                                    lines.append(tmp)
                                tmp = ch
                        line = tmp
                    else:
                        line = w
            if line:
                lines.append(line)
            return lines

        lines, line = [], ""
        for ch in s:
            test = line + ch
            if draw.textlength(test, font=font) <= box_w2:
                line = test
            else:
                if line:
                    lines.append(line)
                line = ch
        if line:
            lines.append(line)
        return lines

    for size in range(max_font_size, min_font_size - 1, -1):
        font = ImageFont.truetype(font_path, size=size)
        lines = wrap(font, text)
        ascent, descent = font.getmetrics()
        line_h = ascent + descent + 1
        total_h = line_h * len(lines)
        max_w = 0.0
        for ln in lines:
            max_w = max(max_w, float(draw.textlength(ln, font=font)))
        if total_h <= box_h2 and max_w <= box_w2:
            return font, lines, line_h

    font = ImageFont.truetype(font_path, size=min_font_size)
    ascent, descent = font.getmetrics()
    return font, [text], ascent + descent + 1


def fit_text_naturally(
    draw: ImageDraw.ImageDraw,
    text: str,
    font_path: str,
    box_w: int,
    box_h: int,
    *,
    preferred_fill_ratio: float = 0.90,
    max_font_size: int = 28,
    min_font_size: int = 8,
    padding: int = 1,
) -> Tuple[ImageFont.FreeTypeFont, List[str], int]:
    usable_w = max(1, int(box_w * preferred_fill_ratio) - 2 * padding)
    usable_h = max(1, int(box_h * preferred_fill_ratio) - 2 * padding)
    return fit_text_to_box(
        draw=draw,
        text=text,
        font_path=font_path,
        box_w=usable_w,
        box_h=usable_h,
        max_font_size=max_font_size,
        min_font_size=min_font_size,
        padding=padding,
    )


def render_multiline(
    draw: ImageDraw.ImageDraw,
    lines: List[str],
    font: ImageFont.FreeTypeFont,
    line_h: int,
    box: List[int],
    fill_rgb: Tuple[int, int, int],
    align: str = "center",
    padding_x: int = 2,
):
    x, y, w, h = box
    total_h = line_h * len(lines)
    yy = y + max(0, (h - total_h) // 2)

    for ln in lines:
        text_w = float(draw.textlength(ln, font=font))
        if align == "left":
            xx = x + padding_x
        elif align == "right":
            xx = x + max(0, int(w - text_w - padding_x))
        else:
            xx = x + max(0, int((w - text_w) // 2))
        draw.text((xx, yy), ln, font=font, fill=fill_rgb)
        yy += line_h


def render_translation_on_image(
    image_bgr: np.ndarray,
    results: List[Dict],
    font_path: str,
    bold_font_path: Optional[str] = None,
    cover_color_bgr: Tuple[int, int, int] = (255, 255, 255),
) -> np.ndarray:
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(image_rgb)
    draw = ImageDraw.Draw(pil)

    cover_rgb = (cover_color_bgr[2], cover_color_bgr[1], cover_color_bgr[0])
    painted_groups = set()

    for r in results:
        if r.get("action") != "translated":
            continue
        if r.get("region") == "image":
            continue

        want_bold = bool(r.get("is_bold"))
        use_font_path = resolve_font_path(font_path, bold_font_path, want_bold)

        group_id = r.get("group_id")
        group_rect = r.get("group_render_rect_xywh")
        group_text = (r.get("group_translated_text") or "").strip()
        if group_id and group_rect and group_text:
            if group_id in painted_groups:
                continue
            painted_groups.add(group_id)

            x, y, w, h = group_rect
            draw.rectangle([x, y, x + w, y + h], fill=cover_rgb)

            color_rgb = tuple(r.get("text_color_rgb") or (0, 0, 0))
            font, lines, line_h = fit_text_to_box(draw, group_text, use_font_path, w, h)
            render_multiline(draw, lines, font, line_h, [x, y, w, h], color_rgb, align="left", padding_x=2)
            continue

        translated = (r.get("translated_text") or "").strip()
        if not translated:
            continue

        cell_rect = r["rect_xywh"]
        render_rect = r.get("render_rect_xywh") or cell_rect
        cx, cy, cw, ch = cell_rect
        rx, ry, rw, rh = render_rect

        # 只覆盖原文字占位附近，不覆盖整格
        if r.get("region") == "table":
            H_img, W_img = image_bgr.shape[:2]
            cover_rect = expand_rect([rx, ry, rw, rh], pad_x=2, pad_y=1, limit_wh=(W_img, H_img))
            crx, cry, crw, crh = cover_rect
            bg_bgr = estimate_background_color_bgr(image_bgr, cover_rect)
            bg_rgb = (bg_bgr[2], bg_bgr[1], bg_bgr[0])
            draw.rectangle([crx, cry, crx + crw, cry + crh], fill=bg_rgb)
        else:
            draw.rectangle([rx, ry, rx + rw, ry + rh], fill=cover_rgb)

        color_rgb = tuple(r.get("text_color_rgb") or (0, 0, 0))
        align = r.get("align", "center")

        if r.get("region") == "table":
            # 字号以原文字 bbox 为准，更自然
            font, lines, line_h = fit_text_naturally(draw, translated, use_font_path, rw, rh, preferred_fill_ratio=0.92)
            render_multiline(draw, lines, font, line_h, [rx, ry, rw, rh], color_rgb, align=align, padding_x=2)
        else:
            font, lines, line_h = fit_text_to_box(draw, translated, use_font_path, rw, rh)
            render_multiline(draw, lines, font, line_h, [rx, ry, rw, rh], color_rgb, align="left", padding_x=2)

    out = np.array(pil)
    return cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
