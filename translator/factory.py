# translator/factory.py
from __future__ import annotations

from typing import Any
import os

def make_translator(name: str, **kwargs) -> Any:
    name = (name or "").lower()

    if name == "deepl":
        from translator.deepl_translator import DeepLTranslator

        api_key = kwargs.get("api_key") or os.environ.get("DEEPL_API_KEY")
        if not api_key:
            raise ValueError("DeepL translator requires api_key or env DEEPL_API_KEY")

        endpoint = kwargs.get("endpoint")  # optional
        t = DeepLTranslator(
            api_key=api_key,
            target_lang=kwargs.get("target_lang", "ZH"),
            source_lang=kwargs.get("source_lang", "EN"),
            timeout=int(kwargs.get("timeout", 20)),
        )
        if endpoint:
            t.endpoint = endpoint
        return t

    # ...保留你原来的 dummy / libretranslate / hf_marian / openai 等
    raise ValueError(f"Unknown translator: {name}")
