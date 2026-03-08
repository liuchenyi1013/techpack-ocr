import os
import re
import json
import time
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict, Any
from app.textnorm import (
    normalize_text_general,
    is_measurement_or_unit_token,
)
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from paddleocr import PaddleOCR

class BaseTranslator:
    def translate(self, text: str) -> str:
        raise NotImplementedError

class DummyTranslator(BaseTranslator):
    def translate(self, text: str) -> str:
        lines = str(text).splitlines()
        return "\n".join([f"【{ln}】" for ln in lines])

class DeepLTranslator(BaseTranslator):
    def __init__(self, api_key: str, target_lang: str = "ZH", endpoint: Optional[str] = None, timeout: int = 30):
        if not api_key:
            raise ValueError("DeepL api_key is required")
        self.api_key = api_key.strip()
        self.target_lang = target_lang
        self.timeout = timeout

        if endpoint:
            self.endpoint = endpoint.rstrip("/")
        else:
            self.endpoint = "https://api-free.deepl.com" if ":fx" in self.api_key else "https://api.deepl.com"

    def translate(self, text: str) -> str:
        import urllib.request
        import urllib.parse
        from urllib.error import HTTPError, URLError

        url = f"{self.endpoint}/v2/translate"
        
        payload = {
            "text": text,
            "target_lang": self.target_lang,
        }
        
        # 如果文本中包含我们自定义的掩码标签，开启 DeepL 的 XML 标签忽略功能
        if "<m id=" in text:
            payload["tag_handling"] = "xml"
            payload["ignore_tags"] = "m"

        data = urllib.parse.urlencode(payload).encode("utf-8")

        headers = {
            "Authorization": f"DeepL-Auth-Key {self.api_key}",
            "Content-Type": "application/x-www-form-urlencoded",
            "User-Agent": "ocr-translate-natural/5.3",
        }

        last_err = None
        for attempt in range(4):
            try:
                req = urllib.request.Request(url, data=data, headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    obj = json.loads(resp.read().decode("utf-8"))
                translations = obj.get("translations") or []
                if not translations:
                    return ""
                return translations[0].get("text", "") or ""
            except HTTPError as e:
                body = ""
                try:
                    body = e.read().decode("utf-8", errors="ignore")
                except Exception:
                    pass
                last_err = RuntimeError(f"DeepL HTTP {e.code}: {e.reason}; body={body[:300]}")
                if e.code in (429, 500, 502, 503, 504):
                    time.sleep(1.2 * (attempt + 1))
                    continue
                raise last_err
            except URLError as e:
                last_err = RuntimeError(f"DeepL URLError: {e}")
                time.sleep(1.2 * (attempt + 1))
                continue

        raise last_err or RuntimeError("DeepL failed")

def make_translator(name: str, api_key: Optional[str] = None, target_lang: str = "ZH") -> BaseTranslator:
    name = (name or "dummy").lower()
    if name == "dummy":
        return DummyTranslator()
    if name == "deepl":
        return DeepLTranslator(api_key=api_key, target_lang=target_lang)
    raise ValueError(f"Unknown translator: {name}. Use: dummy | deepl")

def log_group_event(path: str, obj: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")

def _is_url_email_path(t: str) -> bool:
    if re.search(r"(https?://|www\.)", t, re.I):
        return True
    if re.search(r"\b[\w\.-]+@[\w\.-]+\.\w+\b", t):
        return True
    if re.search(r"([A-Za-z]:\\|\\\\)", t):
        return True
    if "/" in t:
        if re.search(r"\.\w{1,5}\b", t) and re.search(r"/\w", t):
            return True
        if re.search(r"/\w+/\w+", t):
            return True
    return False

def _is_probably_address(t: str) -> bool:
    if not re.search(r"\d", t):
        return False
    return bool(re.search(r"\b(st|street|rd|road|ave|avenue|blvd|lane|ln|dr|drive)\b", t, re.I)) or \
        bool(re.search(r"(路|街|道|号|室|楼|层|区|省|市|县)", t))

def should_translate_default(text: str) -> bool:
    t = normalize_text_general((text or "").strip())
    if not t:
        return False
    if re.fullmatch(r"[0-9\W]+", t):
        return False
    if _is_url_email_path(t):
        return False
    if re.fullmatch(r"[A-Z]{2,10}\s*[:#]?\s*\d{2,}$", t):
        return False
    if re.fullmatch(r"[A-Z0-9]+[-_][A-Z0-9]+", t):
        return False
    if _is_probably_address(t):
        return False
    return True

def should_translate_in_table(text: str) -> bool:
    t = normalize_text_general((text or "").strip())
    if not t:
        return False

    if is_measurement_or_unit_token(t):
        return False

    if re.fullmatch(r"[0-9]+", t):
        return False
    if re.fullmatch(r"[\W_]+", t):
        return False
    return True

def looks_repetitive(s: str) -> bool:
    s = re.sub(r"\s+", " ", (s or "").strip())
    if len(s) < 24:
        return False
    tokens = s.split(" ")
    if len(tokens) < 10:
        return False
    counts = {}
    for tok in tokens:
        counts[tok] = counts.get(tok, 0) + 1
    top = max(counts.values())
    return (top / len(tokens)) > 0.35

def is_suspicious_translation(src: str, tgt: str) -> bool:
    src = (src or "").strip()
    tgt = (tgt or "").strip()
    if not tgt:
        return True
    if "<<<L" in tgt and ">>>" in tgt:
        return True
    if len(tgt) > max(40, 6 * len(src)):
        return True
    if looks_repetitive(tgt):
        return True
    return False

def is_bad_cached_translation(src: str, tgt: str) -> bool:
    s = normalize_text_general((src or "").strip())
    t = (tgt or "").strip()
    if not t:
        return True

    # 通用坏缓存检测：非常短英文被翻成很长中文说明
    if len(s) <= 6 and re.fullmatch(r"[A-Za-z0-9#:\-_/\.]+", s):
        if len(t) >= 8 and re.search(r"[\u4e00-\u9fff]{4,}", t):
            return True

    # cache 结果异常重复
    if looks_repetitive(t):
        return True

    return False

class TranslationCache:
    def __init__(self, path: Optional[str] = None):
        self.path = path
        self.data: Dict[str, str] = {}
        if path and os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    self.data = json.load(f) or {}
            except Exception:
                self.data = {}

    def get(self, key: str) -> Optional[str]:
        return self.data.get(key)

    def set(self, key: str, val: str) -> None:
        self.data[key] = val

    def purge_tag_leaks(self) -> int:
        bad = [k for k, v in self.data.items() if isinstance(v, str) and ("<<<L" in v and ">>>" in v)]
        for k in bad:
            try:
                del self.data[k]
            except Exception:
                pass
        return len(bad)

    def purge_known_bad_entries(self) -> int:
        bad = []
        for k, v in list(self.data.items()):
            ks = normalize_text_general(k)
            if is_bad_cached_translation(ks, v):
                bad.append(k)
        for k in bad:
            try:
                del self.data[k]
            except Exception:
                pass
        return len(bad)

    def save(self) -> None:
        if not self.path:
            return
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self.data, f, ensure_ascii=False, indent=2)

# ============================
# Glossary
# ============================
class Glossary:
    def __init__(self, path: Optional[str] = None):
        self.rules: List[Dict[str, Any]] = []
        self._compiled = []
        if path and os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                obj = json.load(f)
            self.rules = obj.get("terms", [])
        for r in self.rules:
            flags = 0
            if "i" in (r.get("flags") or ""):
                flags |= re.I
            self._compiled.append((re.compile(r["pattern"], flags), r))

    def apply(self, src: str) -> Optional[Dict[str, str]]:
        s = normalize_text_general((src or "").strip())
        if not s:
            return None

        for rx, rule in self._compiled:
            if not rx.fullmatch(s):
                continue
            action = rule.get("action", "replace")
            repl = rule.get("replacement", s)
            if "$0" in repl:
                repl = repl.replace("$0", s)
            if action == "keep":
                return {"action": "keep", "text": s, "reason": "glossary_keep"}
            return {"action": "replace", "text": repl, "reason": "glossary_replace"}
        return None

    def apply_inline(self, src: str) -> Tuple[str, Dict[str, Any]]:
        s = src or ""
        info = {"changed": False, "applied": []}
        if not s.strip():
            return s, info

        out = s
        for rx, rule in self._compiled:
            action = rule.get("action", "replace")
            repl = rule.get("replacement", "")

            if action == "keep":
                if rx.search(out):
                    info["applied"].append({"pattern": rule.get("pattern"), "action": "keep"})
                continue

            def _sub(m: re.Match) -> str:
                nonlocal info
                info["changed"] = True
                rep = repl
                if "$0" in rep:
                    rep = rep.replace("$0", m.group(0))
                info["applied"].append({
                    "pattern": rule.get("pattern"),
                    "action": "replace",
                    "match": m.group(0),
                    "replacement": rep
                })
                return rep

            out = rx.sub(_sub, out)

        return out, info

    def apply_masking(self, src: str, start_idx: int = 0) -> Tuple[str, Dict[str, str]]:
        """
        将匹配到的术语替换为 XML 标签 <m id="x">原词</m>，以防 DeepL 破坏语义。
        返回 (掩码后的字符串, 掩码字典)
        """
        s = src or ""
        mask_map = {}
        if not s.strip():
            return s, mask_map

        out = s
        mask_idx = start_idx
        for rx, rule in self._compiled:
            action = rule.get("action", "replace")
            repl = rule.get("replacement", "")

            if action == "keep":
                def _sub_keep(m: re.Match) -> str:
                    nonlocal mask_idx
                    tag = f'<m id="{mask_idx}">{m.group(0)}</m>'
                    mask_map[str(mask_idx)] = m.group(0)
                    mask_idx += 1
                    return tag
                out = rx.sub(_sub_keep, out)
                continue

            def _sub_replace(m: re.Match) -> str:
                nonlocal mask_idx
                rep = repl
                if "$0" in rep:
                    rep = rep.replace("$0", m.group(0))
                tag = f'<m id="{mask_idx}">{m.group(0)}</m>'
                mask_map[str(mask_idx)] = rep
                mask_idx += 1
                return tag

            out = rx.sub(_sub_replace, out)

        return out, mask_map

    def unmask(self, translated: str, mask_map: Dict[str, str]) -> str:
        """
        将翻译结果中的 <m id="x">...</m> 替换回字典中对应的中文翻译。
        """
        if not mask_map:
            return translated
        
        def _replace_tag(m: re.Match) -> str:
            idx = m.group(1)
            return mask_map.get(idx, m.group(0))
        
        # 处理正常闭合的标签 <m id="0">...</m>
        res = re.sub(r'<m[^>]*id\s*=\s*["\']?(\d+)["\']?[^>]*>.*?</m>', _replace_tag, translated, flags=re.IGNORECASE)
        # 处理 DeepL 偶尔返回的自闭合标签 <m id="0"/>
        res = re.sub(r'<m[^>]*id\s*=\s*["\']?(\d+)["\']?[^>]*/>', _replace_tag, res, flags=re.IGNORECASE)
        return res

def translate_one(
    src: str,
    translator: BaseTranslator,
    cache: TranslationCache,
    glossary: Optional[Glossary],
) -> Tuple[Optional[str], str]:
    raw = normalize_text_general((src or "").strip())
    if not raw:
        return None, "empty"

    # 1) 先做整句精确匹配：完全命中 glossary 就直接返回
    if glossary:
        gh = glossary.apply(raw)
        if gh:
            return gh["text"], gh["reason"]

    # 2) 局部 Masking 替换 (将专业词汇转为 XML 标签)
    s = raw
    mask_map = {}
    if glossary:
        s, mask_map = glossary.apply_masking(s)

    inline_changed = len(mask_map) > 0

    # 3) 查缓存 (用带有掩码的字符串查缓存，这样同样的句式可以复用)
    cached = cache.get(s)
    if cached is not None and not is_suspicious_translation(s, cached) and not is_bad_cached_translation(s, cached):
        final_zh = glossary.unmask(cached, mask_map) if glossary else cached
        return final_zh, "cache_hit_inline" if inline_changed else "cache_hit"

    # 4) 送翻译器
    try:
        zh = translator.translate(s)
        zh = normalize_text_general(zh)
        if is_suspicious_translation(s, zh):
            return None, "bad_translation"
        cache.set(s, zh)
        
        # 5) 还原 Masking (Unmask)
        final_zh = glossary.unmask(zh, mask_map) if glossary else zh
        return final_zh, "translated_inline" if inline_changed else "translated"
    except Exception as e:
        return None, f"translate_error:{type(e).__name__}:{e}"

def translate_group_merged_safe(
    src_lines: List[str],
    translator: BaseTranslator,
    glossary: Optional[Glossary],
) -> Tuple[Optional[str], str, Dict[str, Any]]:
    debug: Dict[str, Any] = {"src_lines": src_lines}

    lines2 = []
    global_mask_map = {}
    mask_offset = 0

    for ln in src_lines:
        s = normalize_text_general((ln or "").strip())
        if glossary:
            s, m_map = glossary.apply_masking(s, mask_offset)
            global_mask_map.update(m_map)
            mask_offset += len(m_map)
        lines2.append(s)

    merged = " ".join([re.sub(r"\s+", " ", ln) for ln in lines2 if ln]).strip()
    debug["merged"] = merged
    if not merged:
        return None, "empty_group", debug

    try:
        zh = translator.translate(merged)
        zh = normalize_text_general(zh)
        debug["raw_translation"] = zh
    except Exception as e:
        debug["error"] = f"{type(e).__name__}:{e}"
        return None, f"group_translate_error:{type(e).__name__}:{e}", debug

    zh = (zh or "").strip()
    if not zh:
        return None, "empty_translation", debug
    if "<<<L" in zh and ">>>" in zh:
        return None, "bad_translation_tag_leak", debug

    # Unmask
    if glossary and global_mask_map:
        zh = glossary.unmask(zh, global_mask_map)

    return zh, "translated_group_merged", debug