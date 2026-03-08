from dataclasses import dataclass
from typing import List, Tuple, Optional
BBox = List[List[float]]

@dataclass
class OcrItem:
    text: str
    conf: float
    bbox: BBox


#作用：把 OCR 的四点框（四个顶点）转换成普通矩形 (x, y, w, h)
def quad_to_xywh(bbox: BBox) -> Tuple[int, int, int, int]:
    xs = [p[0] for p in bbox]
    ys = [p[1] for p in bbox]
    x1, y1 = int(min(xs)), int(min(ys))
    x2, y2 = int(max(xs)), int(max(ys))
    return x1, y1, max(1, x2 - x1), max(1, y2 - y1)


def rect_area(r: Tuple[int, int, int, int]) -> int:
    return max(0, r[2]) * max(0, r[3])

#作用：计算两个矩形的交集面积
def rect_intersection_area(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> int:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ax2, ay2 = ax + aw, ay + ah
    bx2, by2 = bx + bw, by + bh
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    return iw * ih

#作用：计算两个矩形的重叠比例
def rect_overlap_ratio(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ia = rect_intersection_area(a, b)
    aa = rect_area(a)
    return ia / aa if aa > 0 else 0.0

#作用：把多个矩形合并成一个最小外接矩形
def rect_union_xywh(rects: List[Tuple[int, int, int, int]]) -> List[int]:
    xs, ys = [], []
    for x, y, w, h in rects:
        xs += [x, x + w]
        ys += [y, y + h]
    if not xs:
        return [0, 0, 1, 1]
    x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
    return [int(x1), int(y1), int(max(1, x2 - x1)), int(max(1, y2 - y1))]


def rect_center_xy(rect: Tuple[int, int, int, int]) -> Tuple[float, float]:
    x, y, w, h = rect
    return x + w / 2.0, y + h / 2.0


def rect_contains_center(outer: Tuple[int, int, int, int], inner: Tuple[int, int, int, int]) -> bool:
    cx, cy = rect_center_xy(inner)
    x, y, w, h = outer
    return (x <= cx <= x + w) and (y <= cy <= y + h)

#作用：给矩形加 padding（扩展边界）
def expand_rect(rect_xywh: List[int], pad_x: int, pad_y: int, limit_wh: Optional[Tuple[int, int]] = None) -> List[int]:
    x, y, w, h = rect_xywh
    x2 = x + w
    y2 = y + h
    x -= pad_x
    y -= pad_y
    x2 += pad_x
    y2 += pad_y
    if limit_wh is not None:
        W, H = limit_wh
        x = max(0, x)
        y = max(0, y)
        x2 = min(W, x2)
        y2 = min(H, y2)
    return [int(x), int(y), int(max(1, x2 - x)), int(max(1, y2 - y))]
