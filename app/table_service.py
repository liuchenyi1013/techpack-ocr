from app.geometry import OcrItem, quad_to_xywh, rect_area, rect_intersection_area, rect_overlap_ratio, rect_union_xywh, rect_center_xy, rect_contains_center, expand_rect
from app.ocr_service import run_local_ocr_on_roi
from app.textnorm import (
    normalize_text_general,
    is_measurement_or_unit_token,
)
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
def split_cell_items_into_visual_groups(
    item_indices: List[int],
    rects: List[Tuple[int, int, int, int]],
    *,
    max_line_gap_factor: float = 1.2,
    split_x_gap_factor: float = 0.9,
) -> List[List[int]]:
    if not item_indices:
        return []

    data = []
    for idx in item_indices:
        x, y, w, h = rects[idx]
        cx, cy = rect_center_xy((x, y, w, h))
        data.append((idx, x, y, w, h, cx, cy))
    data.sort(key=lambda t: (t[2], t[1]))

    lines: List[List[int]] = []
    line_cy: List[float] = []
    line_h: List[float] = []

    for idx, x, y, w, h, cx, cy in data:
        placed = False
        for i in range(len(lines)):
            tol = max(8.0, max_line_gap_factor * max(h, line_h[i]))
            if abs(cy - line_cy[i]) <= tol:
                lines[i].append(idx)
                n = len(lines[i])
                line_cy[i] = (line_cy[i] * (n - 1) + cy) / n
                line_h[i] = (line_h[i] * (n - 1) + h) / n
                placed = True
                break
        if not placed:
            lines.append([idx])
            line_cy.append(cy)
            line_h.append(float(h))

    final_groups: List[List[int]] = []
    for ln in lines:
        ln = sorted(ln, key=lambda i: rects[i][0])
        cur = [ln[0]]
        for prev_i, now_i in zip(ln[:-1], ln[1:]):
            px, py, pw, ph = rects[prev_i]
            nx, ny, nw, nh = rects[now_i]
            gap = nx - (px + pw)
            ref = max(8.0, split_x_gap_factor * max(ph, nh))
            if gap > ref:
                final_groups.append(cur)
                cur = [now_i]
            else:
                cur.append(now_i)
        final_groups.append(cur)
    return final_groups


def merge_items_as_cell_text_groups(
    item_indices: List[int],
    items: List[OcrItem],
    rects: List[Tuple[int, int, int, int]],
) -> List[Dict[str, Any]]:
    groups = split_cell_items_into_visual_groups(item_indices, rects)
    out = []
    for g in groups:
        seq = []
        confs = []
        local_rects = []
        for idx in g:
            it = items[idx]
            txt = normalize_text_general((it.text or "").strip())
            if not txt:
                continue
            x, y, w, h = rects[idx]
            seq.append((y, x, txt))
            confs.append(float(it.conf))
            local_rects.append((x, y, w, h))
        if not seq:
            continue
        seq.sort(key=lambda t: (t[0], t[1]))
        merged = " ".join([t[2] for t in seq]).strip()
        union_rect = rect_union_xywh(local_rects) if local_rects else None
        out.append({
            "text": merged,
            "confidence": float(np.mean(confs)) if confs else 0.0,
            "rect_xywh": union_rect,
            "item_indices": g[:],
        })
    return out


def assign_ocr_items_to_cells(
    items: List[OcrItem],
    rects: List[Tuple[int, int, int, int]],
    table_cells: List[Dict[str, Any]],
    overlap_thr: float = 0.25,
) -> Dict[int, List[int]]:
    out: Dict[int, List[int]] = {i: [] for i in range(len(table_cells))}
    for i, r in enumerate(rects):
        best_j = None
        best_score = 0.0
        for j, c in enumerate(table_cells):
            cr = tuple(c["rect_xywh"])
            ov = rect_overlap_ratio(r, cr)
            if ov > best_score and (ov >= overlap_thr or rect_contains_center(cr, r)):
                best_score = ov
                best_j = j
        if best_j is not None:
            out[best_j].append(i)
    return out
def box_crosses_grid_lines(grid_mask: np.ndarray, rect_xywh: List[int], min_line_pixels: int = 40) -> bool:
    x, y, w, h = rect_xywh
    if grid_mask is None:
        return False
    g = grid_mask
    if g.ndim == 3:
        g = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY)
    H, W = g.shape[:2]
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(W, x + w), min(H, y + h)
    roi = g[y1:y2, x1:x2]
    if roi.size == 0:
        return False
    cnt = int(np.count_nonzero(roi > 0))
    return cnt >= min_line_pixels


def local_ocr_split_table_box(
    image_bgr: np.ndarray,
    rect_xywh: List[int],
    lang: str,
    pad: int = 2,
    min_boxes: int = 2,
) -> List[Dict[str, Any]]:
    x, y, w, h = rect_xywh
    H, W = image_bgr.shape[:2]
    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(W, x + w + pad)
    y2 = min(H, y + h + pad)
    roi = image_bgr[y1:y2, x1:x2].copy()
    local_items = run_local_ocr_on_roi(roi, lang=lang)
    if len(local_items) < min_boxes:
        return []

    out = []
    for it in local_items:
        rx, ry, rw, rh = quad_to_xywh(it.bbox)
        out.append({
            "original_text": normalize_text_general(it.text),
            "confidence": float(it.conf),
            "rect_xywh": [int(x1 + rx), int(y1 + ry), int(rw), int(rh)],
        })
    return out


# ============================
# Table cells via intersections
# ============================
def _adaptive_bw(gray: np.ndarray, adapt_block: int = 31, adapt_c: int = 15) -> np.ndarray:
    return cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY_INV,
        adapt_block, adapt_c
    )


def _extract_lines_from_bw(
    bw: np.ndarray,
    kernel_scale: int = 30,
    open_iter: int = 1,
    close_iter: int = 2,
    close_kernel: Tuple[int, int] = (5, 5),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    H, W = bw.shape[:2]
    h_len = max(20, W // kernel_scale)
    v_len = max(20, H // kernel_scale)

    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (h_len, 1))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_len))

    h_lines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, h_kernel, iterations=open_iter)
    v_lines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, v_kernel, iterations=open_iter)

    grid = cv2.bitwise_or(h_lines, v_lines)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, close_kernel)
    grid_closed = cv2.morphologyEx(grid, cv2.MORPH_CLOSE, kernel, iterations=close_iter)
    return h_lines, v_lines, grid_closed


def _intersections(h_lines: np.ndarray, v_lines: np.ndarray) -> np.ndarray:
    inter = cv2.bitwise_and(h_lines, v_lines)
    inter = cv2.dilate(inter, np.ones((3, 3), np.uint8), iterations=1)
    return inter


def _connected_centroids(bin_img: np.ndarray, min_area: int = 4) -> List[Tuple[float, float]]:
    num, labels, stats, centroids = cv2.connectedComponentsWithStats(bin_img, connectivity=8)
    pts = []
    for i in range(1, num):
        x, y, w, h, area = stats[i]
        if area < min_area:
            continue
        cx, cy = centroids[i]
        pts.append((float(cx), float(cy)))
    return pts


def _merge_points(points: List[Tuple[float, float]], dist: int = 8) -> List[Tuple[float, float]]:
    if not points:
        return []
    pts = np.array(points, dtype=np.float32)
    used = np.zeros(len(pts), dtype=bool)
    merged = []
    for i in range(len(pts)):
        if used[i]:
            continue
        cluster = [pts[i]]
        used[i] = True
        changed = True
        while changed:
            changed = False
            center = np.mean(cluster, axis=0)
            d = np.linalg.norm(pts - center, axis=1)
            idx = np.where((d < dist) & (~used))[0]
            if len(idx) > 0:
                for j in idx:
                    cluster.append(pts[j])
                    used[j] = True
                changed = True
        center = np.mean(cluster, axis=0)
        merged.append((float(center[0]), float(center[1])))
    merged.sort(key=lambda p: (p[1], p[0]))
    return merged


def _snap_vals(vals: List[float], tol: int) -> List[float]:
    vals = sorted(vals)
    out = []
    for v in vals:
        if not out:
            out.append(v)
        else:
            if abs(v - out[-1]) <= tol:
                out[-1] = (out[-1] + v) / 2.0
            else:
                out.append(v)
    return out


def _assign_to_bins(values: List[float], tol: int):
    bins = _snap_vals(values, tol)

    def nearest_bin(v: float) -> int:
        best_i = 0
        best_d = abs(v - bins[0])
        for i, b in enumerate(bins[1:], 1):
            d = abs(v - b)
            if d < best_d:
                best_d, best_i = d, i
        return best_i

    return bins, nearest_bin


def _build_point_index(points: List[Tuple[float, float]], row_tol: int = 8, col_tol: int = 8):
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    cols, x2ci = _assign_to_bins(xs, col_tol)
    rows, y2ri = _assign_to_bins(ys, row_tol)

    row_points: Dict[int, List[Tuple[float, float, int]]] = {}
    col_points: Dict[int, List[Tuple[float, float, int]]] = {}
    pres = set()

    for (x, y) in points:
        ci = x2ci(x)
        ri = y2ri(y)
        row_points.setdefault(ri, []).append((x, y, ci))
        col_points.setdefault(ci, []).append((x, y, ri))
        pres.add((ri, ci))

    for ri in row_points:
        row_points[ri].sort(key=lambda t: t[0])
    for ci in col_points:
        col_points[ci].sort(key=lambda t: t[1])

    return rows, cols, row_points, col_points, pres


def _sample_line_ratio(bin_img: np.ndarray, p1: Tuple[int, int], p2: Tuple[int, int], thickness: int = 1) -> float:
    x1, y1 = p1
    x2, y2 = p2
    length = int(max(abs(x2 - x1), abs(y2 - y1))) + 1
    if length <= 0:
        return 0.0

    xs = np.linspace(x1, x2, length).astype(np.int32)
    ys = np.linspace(y1, y2, length).astype(np.int32)

    H, W = bin_img.shape[:2]
    on = 0
    tot = 0
    for x, y in zip(xs, ys):
        if x < 0 or x >= W or y < 0 or y >= H:
            continue
        x0 = max(0, x - thickness)
        x1w = min(W, x + thickness + 1)
        y0 = max(0, y - thickness)
        y1w = min(H, y + thickness + 1)
        patch = bin_img[y0:y1w, x0:x1w]
        tot += 1
        if np.count_nonzero(patch) > 0:
            on += 1
    return float(on) / float(tot) if tot > 0 else 0.0


def strict_cells_from_intersections(
    h_lines: np.ndarray,
    v_lines: np.ndarray,
    points: List[Tuple[float, float]],
    *,
    row_tol: int = 8,
    col_tol: int = 8,
    edge_ratio: float = 0.65,
    min_cell_w: int = 18,
    min_cell_h: int = 14,
) -> List[Dict[str, Any]]:
    _, _, row_points, col_points, pres = _build_point_index(points, row_tol, col_tol)

    cells = []
    for ri, pts_row in row_points.items():
        for idx_left in range(len(pts_row) - 1):
            x00, y00, c_left = pts_row[idx_left]

            for idx_right in range(idx_left + 1, len(pts_row)):
                x01, y01, c_right = pts_row[idx_right]
                if c_right == c_left:
                    continue

                pts_col_left = col_points[c_left]
                pos_in_col = None
                for k, (xx, yy, rrr) in enumerate(pts_col_left):
                    if rrr == ri and abs(xx - x00) <= col_tol and abs(yy - y00) <= row_tol:
                        pos_in_col = k
                        break
                if pos_in_col is None:
                    continue

                for idx_down in range(pos_in_col + 1, len(pts_col_left)):
                    x10, y10, r_down = pts_col_left[idx_down]
                    if r_down == ri:
                        continue

                    if (r_down, c_right) not in pres:
                        continue

                    p11 = None
                    for (xx, yy, cc) in row_points[r_down]:
                        if cc == c_right:
                            p11 = (xx, yy)
                            break
                    if p11 is None:
                        continue

                    x1, x2 = int(round(x00)), int(round(x01))
                    y1, y2 = int(round(y00)), int(round(y10))

                    if x2 <= x1 or y2 <= y1:
                        continue
                    if (x2 - x1) < min_cell_w or (y2 - y1) < min_cell_h:
                        continue

                    top_y = int(round(y00))
                    bot_y = int(round(y10))
                    left_x = int(round(x00))
                    right_x = int(round(x01))

                    top_ratio = _sample_line_ratio(h_lines, (x1, top_y), (x2, top_y), thickness=1)
                    bot_ratio = _sample_line_ratio(h_lines, (x1, bot_y), (x2, bot_y), thickness=1)
                    left_ratio = _sample_line_ratio(v_lines, (left_x, y1), (left_x, y2), thickness=1)
                    right_ratio = _sample_line_ratio(v_lines, (right_x, y1), (right_x, y2), thickness=1)

                    if not (top_ratio >= edge_ratio and bot_ratio >= edge_ratio and
                            left_ratio >= edge_ratio and right_ratio >= edge_ratio):
                        continue

                    cells.append({
                        "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                        "top_ratio": float(top_ratio), "bot_ratio": float(bot_ratio),
                        "left_ratio": float(left_ratio), "right_ratio": float(right_ratio),
                        "ri": int(ri), "ci": int(c_left),
                    })

                    break
                break

    uniq = {}
    for c in cells:
        key = (c["x1"], c["y1"], c["x2"], c["y2"])
        uniq[key] = c
    cells = list(uniq.values())
    cells.sort(key=lambda d: (d["y1"], d["x1"]))
    return cells


def detect_table_cells_in_rect(
    image_bgr: np.ndarray,
    table_rect: Tuple[int, int, int, int],
    *,
    adapt_block: int = 31,
    adapt_c: int = 15,
    kernel_scale: int = 30,
    open_iter: int = 1,
    close_iter: int = 2,
    close_kernel: Tuple[int, int] = (5, 5),
    merge_dist: int = 8,
    row_tol: int = 8,
    col_tol: int = 8,
    edge_on_ratio: float = 0.65,
    min_cell_w: int = 18,
    min_cell_h: int = 14,
    crop_inset: int = 1,
) -> Dict[str, Any]:
    x, y, w, h = table_rect
    H, W = image_bgr.shape[:2]
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(W, x + w), min(H, y + h)
    roi = image_bgr[y1:y2, x1:x2].copy()
    if roi.size == 0:
        return {"cells": [], "debug": {}}

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    bw = _adaptive_bw(gray, adapt_block=adapt_block, adapt_c=adapt_c)
    h_lines, v_lines, grid_closed = _extract_lines_from_bw(
        bw,
        kernel_scale=kernel_scale,
        open_iter=open_iter,
        close_iter=close_iter,
        close_kernel=close_kernel,
    )
    inter = _intersections(h_lines, v_lines)
    pts = _connected_centroids(inter)
    pts_m = _merge_points(pts, dist=merge_dist)

    cells_local = strict_cells_from_intersections(
        h_lines, v_lines, pts_m,
        row_tol=row_tol, col_tol=col_tol,
        edge_ratio=edge_on_ratio,
        min_cell_w=min_cell_w, min_cell_h=min_cell_h,
    )

    cells = []
    for c in cells_local:
        lx1, ly1, lx2, ly2 = c["x1"], c["y1"], c["x2"], c["y2"]
        gx1 = x1 + lx1 + crop_inset
        gy1 = y1 + ly1 + crop_inset
        gx2 = x1 + lx2 - crop_inset
        gy2 = y1 + ly2 - crop_inset
        if gx2 <= gx1 or gy2 <= gy1:
            continue
        cells.append({
            **c,
            "rect_xywh": [int(gx1), int(gy1), int(gx2 - gx1), int(gy2 - gy1)],
        })

    debug = {
        "bw": bw,
        "h_lines": h_lines,
        "v_lines": v_lines,
        "grid_closed": grid_closed,
        "intersections": inter,
        "points": pts_m,
    }
    return {"cells": cells, "debug": debug}


def rect_is_inside_any_cell(rect: Tuple[int, int, int, int], cells: List[Dict[str, Any]], overlap_thr: float = 0.30) -> bool:
    if not cells:
        return False
    for c in cells:
        cr = tuple(c.get("rect_xywh") or (0, 0, 1, 1))
        if rect_overlap_ratio(rect, cr) >= overlap_thr:
            return True
    return False

def ocr_each_table_cell(
    image_bgr: np.ndarray,
    table_cells: List[Dict[str, Any]],
    lang: str,
    pad: int = 2,
    min_text_conf: float = 0.0,
) -> List[Dict[str, Any]]:
    out = []
    H, W = image_bgr.shape[:2]

    for ci, cell in enumerate(table_cells):
        x, y, w, h = cell["rect_xywh"]
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(W, x + w + pad)
        y2 = min(H, y + h + pad)

        roi = image_bgr[y1:y2, x1:x2].copy()
        if roi.size == 0:
            out.append({
                "cell_index": ci,
                "cell_rect_xywh": [x, y, w, h],
                "groups": [],
                "text": "",
                "confidence": 0.0,
            })
            continue

        local_items = run_local_ocr_on_roi(roi, lang=lang)

        local_data = []
        for it in local_items:
            txt = normalize_text_general((it.text or "").strip())
            if not txt:
                continue
            if float(it.conf) < min_text_conf:
                continue

            rx, ry, rw, rh = quad_to_xywh(it.bbox)
            gx = x1 + rx
            gy = y1 + ry
            local_data.append({
                "text": txt,
                "confidence": float(it.conf),
                "rect_xywh": [gx, gy, rw, rh],
            })

        if not local_data:
            out.append({
                "cell_index": ci,
                "cell_rect_xywh": [x, y, w, h],
                "groups": [],
                "text": "",
                "confidence": 0.0,
            })
            continue

        fake_rects = [tuple(z["rect_xywh"]) for z in local_data]
        fake_idxs = list(range(len(local_data)))
        groups = split_cell_items_into_visual_groups(fake_idxs, fake_rects)

        merged_groups = []
        for g in groups:
            seq = []
            confs = []
            rs = []
            for gi in g:
                z = local_data[gi]
                rx, ry, rw, rh = z["rect_xywh"]
                seq.append((ry, rx, z["text"]))
                confs.append(z["confidence"])
                rs.append((rx, ry, rw, rh))
            seq.sort(key=lambda t: (t[0], t[1]))
            merged_text = " ".join([t[2] for t in seq]).strip()
            merged_groups.append({
                "text": merged_text,
                "confidence": float(np.mean(confs)) if confs else 0.0,
                "rect_xywh": rect_union_xywh(rs),
                "local_indices": g[:],
            })

        cell_text = " / ".join([g["text"] for g in merged_groups if g["text"]]).strip()
        cell_conf = float(np.mean([g["confidence"] for g in merged_groups])) if merged_groups else 0.0

        out.append({
            "cell_index": ci,
            "cell_rect_xywh": [x, y, w, h],
            "groups": merged_groups,
            "text": cell_text,
            "confidence": cell_conf,
        })

    return out

