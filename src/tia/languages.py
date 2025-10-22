from dataclasses import dataclass
from typing import Literal, TypeAlias

SupportLangs: TypeAlias = Literal["en", "es", "spanish", "english"]


@dataclass
class Langauge:
    name: str
    fullname: str
    spacy: str

    def __str__(self) -> str:
        return self.name


def get_langauge(lang: SupportLangs) -> Langauge:
    match lang:
        case "en" | "english":
            return Langauge(name="en", fullname="english", spacy="en_core_web_sm")
        case "es" | "spanish":
            return Langauge(name="es", fullname="spanish", spacy="es_core_news_sm")
        case _:
            raise ValueError(f"Unsupported Langauges {lang}")
