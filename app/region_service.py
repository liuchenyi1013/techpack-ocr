import os
import re
import json
import time
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict, Any

from app.geometry import (
    quad_to_xywh,
    rect_overlap_ratio,
    rect_union_xywh,
)

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from paddleocr import PaddleOCR
#这个函数自动检测图像中的表格区域和绘图区域，是整个系统的核心区域检测模块。
def detect_regions_by_detect_table_style(
    image_bgr: np.ndarray,
    topk: int = 5,
    min_area_ratio: float = 0.05,
    min_w_ratio: float = 0.15,
    min_h_ratio: float = 0.15,
    adapt_block: int = 31,
    adapt_c: int = 15,
    close_kernel: Tuple[int, int] = (3, 3),
    close_iter: int = 1,
    h_min: int = 60,
    s_min: int = 35,
    v_min: int = 35,
) -> Dict[str, Any]:
    img = image_bgr
    H, W = img.shape[:2]

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    bw = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV,
        adapt_block, adapt_c
    )

    h_kernel_len = max(20, W // 30)
    v_kernel_len = max(20, H // 30)
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (h_kernel_len, 1))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_kernel_len))
    h_lines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, h_kernel, iterations=1)
    v_lines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, v_kernel, iterations=1)
    grid = cv2.bitwise_or(h_lines, v_lines)

    k = cv2.getStructuringElement(cv2.MORPH_RECT, close_kernel)
    grid_closed = cv2.morphologyEx(grid, cv2.MORPH_CLOSE, k, iterations=close_iter)

    contours, _ = cv2.findContours(grid_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    passed: List[Tuple[int, int, int, int, int]] = []
    for cnt in contours:
        x, y, ww, hh = cv2.boundingRect(cnt)
        area = int(ww * hh)
        ok = (
            area > int((W * H) * min_area_ratio) and
            ww > int(W * min_w_ratio) and
            hh > int(H * min_h_ratio)
        )
        if ok:
            passed.append((int(x), int(y), int(ww), int(hh), area))

    passed.sort(key=lambda b: b[4], reverse=True)
    topk_list = passed[:max(1, topk)]
    table_rect = topk_list[0][:4] if topk_list else None

    def color_ratio_hsv(bgr_roi: np.ndarray) -> float:
        hsv = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2HSV)
        Hc, Sc, Vc = cv2.split(hsv)
        mask = (Hc > h_min) & (Sc > s_min) & (Vc > v_min)
        return float(np.count_nonzero(mask)) / float(mask.size) if mask.size else 0.0

    cand_infos = []
    for i, (x, y, ww, hh, area) in enumerate(topk_list, start=1):
        if i == 1:
            continue
        roi = img[y:y + hh, x:x + ww]
        r = color_ratio_hsv(roi)
        cand_infos.append((i, (x, y, ww, hh), r))

    image_rects: List[Tuple[int, int, int, int]] = []
    drawing_rects: List[Tuple[int, int, int, int]] = []

    if cand_infos:
        best = max(cand_infos, key=lambda t: t[2])
        best_rank, best_box, _ = best
        image_rects = [best_box]
        for rank, box, _ in cand_infos:
            if rank != best_rank:
                drawing_rects.append(box)

    return {
        "table_rect": table_rect,
        "image_rects": image_rects,
        "drawing_rects": drawing_rects,
        "candidates": topk_list,
        "debug": {
            "gray": gray,
            "bw": bw,
            "h_lines": h_lines,
            "v_lines": v_lines,
            "grid": grid,
            "grid_closed": grid_closed,
        }
    }
# ============================
# Region helper
# ============================
def is_inside_any(rect: Tuple[int, int, int, int], regions: List[Tuple[int, int, int, int]], overlap_thr: float = 0.20) -> bool:
    return any(rect_overlap_ratio(rect, rr) >= overlap_thr for rr in (regions or []))
    

# ============================
# Paragraph grouping
# ============================
def _rect_center(r: Tuple[int, int, int, int]) -> Tuple[float, float]:
    x, y, w, h = r
    return x + w / 2.0, y + h / 2.0


def _x_overlap_ratio(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    a1, a2 = ax, ax + aw
    b1, b2 = bx, bx + bw
    inter = max(0, min(a2, b2) - max(a1, b1))
    denom = max(1, min(aw, bw))
    return float(inter) / float(denom)


def group_items_into_paragraphs(
    rects: List[Tuple[int, int, int, int]],
    idxs: List[int],
    *,
    y_line_tol: float = 0.65,
    max_vertical_gap_factor: float = 1.35,
    min_x_overlap: float = 0.20,
) -> List[List[int]]:
    if not idxs:
        return []

    nodes = []
    for i in idxs:
        x, y, w, h = rects[i]
        cx, cy = _rect_center(rects[i])
        nodes.append((i, x, y, w, h, cx, cy))
    nodes.sort(key=lambda t: t[6])

    lines: List[List[int]] = []
    line_ys: List[float] = []
    line_hs: List[float] = []

    for i, x, y, w, h, cx, cy in nodes:
        placed = False
        for li in range(len(lines)):
            y0 = line_ys[li]
            h0 = line_hs[li]
            tol = max(10.0, y_line_tol * max(h, h0))
            if abs(cy - y0) <= tol:
                lines[li].append(i)
                line_ys[li] = (line_ys[li] * (len(lines[li]) - 1) + cy) / len(lines[li])
                line_hs[li] = (line_hs[li] * (len(lines[li]) - 1) + h) / len(lines[li])
                placed = True
                break
        if not placed:
            lines.append([i])
            line_ys.append(cy)
            line_hs.append(float(h))

    def line_span(line: List[int]) -> Tuple[int, int, float, float]:
        xs = [rects[j][0] for j in line]
        xe = [rects[j][0] + rects[j][2] for j in line]
        minx, maxx = int(min(xs)), int(max(xe))
        cy = float(np.mean([_rect_center(rects[j])[1] for j in line]))
        mh = float(np.mean([rects[j][3] for j in line]))
        return minx, maxx, cy, mh

    lines = [sorted(ln, key=lambda j: rects[j][0]) for ln in lines]
    lines.sort(key=lambda ln: line_span(ln)[2])

    paragraphs: List[List[int]] = []
    cur: List[int] = []
    prev_span = None

    for ln in lines:
        minx, maxx, cy, mh = line_span(ln)
        if not cur:
            cur = ln[:]
            prev_span = (minx, maxx, cy, mh)
            continue

        pminx, pmaxx, pcy, pmh = prev_span
        vgap = cy - pcy
        max_gap = max(12.0, max_vertical_gap_factor * max(mh, pmh))

        prev_rect = (pminx, int(pcy - pmh / 2), max(1, pmaxx - pminx), int(pmh))
        now_rect = (minx, int(cy - mh / 2), max(1, maxx - minx), int(mh))
        xover = _x_overlap_ratio(prev_rect, now_rect)

        if 0 < vgap <= max_gap and xover >= min_x_overlap:
            cur.extend(ln)
            prev_span = (minx, maxx, cy, mh)
        else:
            paragraphs.append(cur)
            cur = ln[:]
            prev_span = (minx, maxx, cy, mh)

    if cur:
        paragraphs.append(cur)

    paragraphs = [sorted(pg, key=lambda j: (rects[j][1], rects[j][0])) for pg in paragraphs]
    return paragraphs


def cluster_items_into_blocks(
    rects: List[Tuple[int, int, int, int]],
    idxs: List[int],
    *,
    max_dx_pad: float = 25.0,
    max_dy_factor: float = 2.0,
    min_x_overlap: float = 0.12,
    x_center_factor: float = 0.90,
) -> List[List[int]]:
    if not idxs:
        return []

    def center(r):
        x, y, w, h = r
        return x + w / 2.0, y + h / 2.0

    nodes = [(i, *center(rects[i]), rects[i][2], rects[i][3]) for i in idxs]
    nodes.sort(key=lambda t: t[2])

    adj: Dict[int, List[int]] = {i: [] for i in idxs}

    for a in range(len(nodes)):
        i, cxi, cyi, wi, hi = nodes[a]
        for b in range(a + 1, len(nodes)):
            j, cxj, cyj, wj, hj = nodes[b]

            if (cyj - cyi) > (max_dy_factor * max(hi, hj) + 40):
                break

            dx = abs(cxi - cxj)
            dy = abs(cyi - cyj)

            dx_thr = x_center_factor * min(wi, wj) + max_dx_pad
            if dx > dx_thr:
                continue

            dy_thr = max_dy_factor * max(hi, hj) + 10
            if dy > dy_thr:
                continue

            xo = _x_overlap_ratio(rects[i], rects[j])
            if xo < min_x_overlap:
                continue

            adj[i].append(j)
            adj[j].append(i)

    seen = set()
    blocks: List[List[int]] = []
    for i in idxs:
        if i in seen:
            continue
        q = [i]
        seen.add(i)
        comp = []
        while q:
            u = q.pop()
            comp.append(u)
            for v in adj.get(u, []):
                if v not in seen:
                    seen.add(v)
                    q.append(v)
        comp.sort(key=lambda k: (rects[k][1], rects[k][0]))
        blocks.append(comp)

    def block_key(block):
        xs = [rects[k][0] for k in block]
        ys = [rects[k][1] for k in block]
        return (min(ys), min(xs))

    blocks.sort(key=block_key)
    return blocks


