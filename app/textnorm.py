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
# ============================
# OCR normalization / repair
# ============================
def normalize_inches_quotes(s: str) -> str:
    if not s:
        return s
    s = s.replace("″", '"').replace("”", '"').replace("“", '"')
    s = s.replace("＂", '"')
    s = s.replace("''", '"')
    s = re.sub(r"(\d)\s*([\"'])", r"\1\2", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def repair_common_ocr_patterns(s: str) -> str:
    s = s or ""
    s = s.strip()

    if not s:
        return s

    # 通用 OCR 修复：不是固定翻译，只是纠正常见缺失符号 / 连写
    s = re.sub(r"^Tissue\s+Paper(?=\s*100%\s*Recycled\s+Paper$)", "Tissue Paper: ", s, flags=re.I)
    s = re.sub(r"^Price\s+Tag(?=\s*100%\s*Recycled\s+Paper$)", "Price Tag: ", s, flags=re.I)
    s = re.sub(r"^Hang\s+Tag(?=\s*100%\s*Recycled\s+Paper$)", "Hang Tag: ", s, flags=re.I)
    s = re.sub(r"^Main\s+Label(?=\s*Hemp\s+Screen\s+Printed\s+Logo$)", "Main Label:", s, flags=re.I)
    s = re.sub(r"^Size\s+Label(?=\s*Hemp\s+Screen\s+Printed\s+Logo$)", "Size Label:", s, flags=re.I)
    s = re.sub(r"^Care\s+and\s+Content\s+Label(?=\s*100%\s*Hemp$)", "Care and Content Label:", s, flags=re.I)
    s = re.sub(r"^Packaging\s+Desiccant(?=\s*Micro-Pak\s+Clay$)", "Packaging Desiccant:", s, flags=re.I)

    s = re.sub(r"^4\s*From\s+Hem$", '4" From Hem', s, flags=re.I)
    s = re.sub(r"^4From\s+Hem$", '4" From Hem', s, flags=re.I)

    s = re.sub(r"^Thread(?=\s*100%\s*Polyester$)", "Thread:", s, flags=re.I)
    s = re.sub(r"^Interfacing(?=\s*Fusable\s+Light\s+Weight$)", "Interfacing:", s, flags=re.I)
    s = re.sub(r"^Swift\s+Tack(?=\s*1,?\s*100%\s*Recycled\s+Polypropylene$)", "Swift Tack:", s, flags=re.I)

    s = re.sub(r"^Tissue\s+Paper\s*100%\s*Recycled\s+Paper$", "Tissue Paper: 100% Recycled Paper", s, flags=re.I)
    s = re.sub(r"^Price\s+Tag\s*:?\s*100%\s*Recycled\s+Paper$", "Price Tag:100%Recycled Paper", s, flags=re.I)

    # 常见 OCR 错读，仅做 OCR 修正，不做翻译写死
    s = re.sub(r"^Yaars$", "Yards", s, flags=re.I)
    s = re.sub(r"^'ach$", "Each", s, flags=re.I)
    s = re.sub(r"^As\s+Per\s+Requiremen$", "As Per Requirement", s, flags=re.I)
    s = re.sub(r"^As\s+Per\s+Reguirement$", "As Per Requirement", s, flags=re.I)

    return s.strip()


def normalize_text_general(s: str) -> str:
    s = normalize_inches_quotes(s or "")
    s = s.replace("％", "%")
    s = s.replace("，", ",")
    s = s.replace("：", ":")
    s = s.replace("（", "(").replace("）", ")")
    s = re.sub(r"\s+", " ", s).strip()
    #s = repair_common_ocr_patterns(s)
    return s.strip()


_UNIT_PATTERN = re.compile(
    r"""(?ix)
    ^\s*
    \d+(\.\d+)?
    (\s*[-/]\s*\d+(\.\d+)?)?
    \s*
    (mm|cm|m|yd|yard|yards|in|inch|inches|oz|g|kg|lb|lbs|pcs|pc|each|ea|%|gsm|l)?
    \s*
    (["])?
    \s*$
    """
)

_INCH_PATTERN = re.compile(r"""(?ix)^\s*\d+(\.\d+)?(\s*[-/]\s*\d+(\.\d+)?)?\s*(")\s*$""")
_PERCENT_PATTERN = re.compile(r"""(?ix)^\s*\d+(\.\d+)?\s*%\s*$""")
_SIZE_TOKEN_PATTERN = re.compile(r"""(?ix)^\s*\d+(\.\d+)?\s*(mm|cm|m|yd|yard|yards|oz|g|kg|lb|lbs|pcs|pc|gsm|%|l)\s*$""")


def is_measurement_or_unit_token(text: str) -> bool:
    t = normalize_text_general((text or "").strip())
    if not t:
        return False
    if _INCH_PATTERN.match(t):
        return True
    if _PERCENT_PATTERN.match(t):
        return True
    if _SIZE_TOKEN_PATTERN.match(t):
        return True
    if _UNIT_PATTERN.match(t):
        if re.fullmatch(r"\s*\d+(\.\d+)?\s*", t):
            return False
        return True
    if re.fullmatch(r"\d+\s*/\s*\d+\s*\"", t):
        return True
    if re.fullmatch(r"\d+\s*-\s*\d+\s*\"", t):
        return True
    # 4" From Hem 不是“纯单位 token”，需要翻译
    if re.fullmatch(r"\d+\s*\"\s*From\s+Hem", t, re.I):
        return False
    return False


def contains_preservable_symbol_unit(text: str) -> bool:
    t = normalize_text_general(text)
    if not t:
        return False
    if '"' in t:
        return True
    if "%" in t:
        return True
    if re.search(r"\b(mm|cm|m|yd|yard|yards|oz|g|kg|lb|lbs|pcs|pc|gsm|each)\b", t, re.I):
        return True
    return False
