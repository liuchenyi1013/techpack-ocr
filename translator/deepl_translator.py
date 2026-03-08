# translator/deepl_translator.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Any, Optional
import requests


def _default_endpoint_for_key(api_key: str) -> str:
    k = (api_key or "").strip()
    if k.endswith(":fx"):
        return "https://api-free.deepl.com/v2/translate"
    return "https://api.deepl.com/v2/translate"


@dataclass
class DeepLTranslator:
    api_key: str
    target_lang: str = "ZH"
    source_lang: str = "EN"
    timeout: int = 20
    endpoint: Optional[str] = None

    def __post_init__(self):
        self.api_key = (self.api_key or "").strip()
        if not self.api_key:
            raise ValueError("DeepL api_key is empty")
        if not self.endpoint:
            self.endpoint = _default_endpoint_for_key(self.api_key)

    def translate(self, text: str) -> str:
        text = (text or "").strip()
        if not text:
            return ""

        headers = {
            "Authorization": f"DeepL-Auth-Key {self.api_key}",
            "Content-Type": "application/x-www-form-urlencoded",
        }
        data = {
            "text": text,
            "target_lang": self.target_lang,
            "source_lang": self.source_lang,
            "formality": "prefer_more",
            "preserve_formatting": "1",
        }

        r = requests.post(self.endpoint, headers=headers, data=data, timeout=self.timeout)
        if r.status_code in (403, 456):
            raise RuntimeError(f"DeepL HTTP {r.status_code}: {r.text}")
        r.raise_for_status()

        payload: Dict[str, Any] = r.json()
        translations = payload.get("translations") or []
        if not translations:
            return ""
        return (translations[0].get("text") or "").strip()
