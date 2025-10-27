from dataclasses import dataclass
from typing import Literal, TypeAlias

SupportLangs: TypeAlias = Literal["en", "es", "spanish", "english"]


@dataclass
class Langauge:
    """
    Language metadata container.

    Attributes:
        name: Short language code (e.g., 'en', 'es')
        fullname: Full language name (e.g., 'english', 'spanish')
        spacy: spaCy model name for the language
    """

    name: str
    fullname: str
    spacy: str

    def __str__(self) -> str:
        """
        Return the short language code.

        Returns:
            Language code string
        """
        return self.name


def get_langauge(lang: SupportLangs) -> Langauge:
    """
    Get language metadata for a given language code.

    Args:
        lang: Language code or name (e.g., 'en', 'english', 'es', 'spanish')

    Returns:
        Language object with metadata

    Raises:
        ValueError: If language is not supported
    """
    match lang:
        case "en" | "english":
            return Langauge(name="en", fullname="english", spacy="en_core_web_sm")
        case "es" | "spanish":
            return Langauge(name="es", fullname="spanish", spacy="es_core_news_sm")
        case _:
            raise ValueError(f"Unsupported Langauges {lang}")
