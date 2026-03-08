# translator/base.py
from abc import ABC, abstractmethod

class BaseTranslator(ABC):
    name: str = "base"

    @abstractmethod
    def translate(self, text: str) -> str:
        raise NotImplementedError
