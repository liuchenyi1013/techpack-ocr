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

from app.geometry import OcrItem
from app.textnorm import normalize_text_general

_OCR_CACHE: Dict[str, PaddleOCR] = {}


def get_ocr_engine(lang: str = "en") -> PaddleOCR:
    key = f"lang={lang}"
    if key not in _OCR_CACHE:
        _OCR_CACHE[key] = PaddleOCR(use_angle_cls=True, lang=lang, show_log=False)
    return _OCR_CACHE[key]


def run_ocr(image_path: str, lang: str = "en") -> List[OcrItem]:
    ocr = get_ocr_engine(lang)
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(image_path)
    ocr_result = ocr.ocr(img, cls=True)
    items: List[OcrItem] = []
    for line in (ocr_result[0] if ocr_result and ocr_result[0] else []):
        bbox = line[0]
        text, conf = line[1]
        items.append(OcrItem(text=normalize_text_general(str(text)), conf=float(conf), bbox=bbox))
    return items

#对局部区域做 OCR
def run_local_ocr_on_roi(roi_bgr, lang: str = "en") -> List[OcrItem]:
    ocr = get_ocr_engine(lang)
    res = ocr.ocr(roi_bgr, cls=True)
    out: List[OcrItem] = []
    for line in (res[0] if res and res[0] else []):
        bbox = line[0]
        text, conf = line[1]
        out.append(OcrItem(text=normalize_text_general(str(text)), conf=float(conf), bbox=bbox))
    return out
