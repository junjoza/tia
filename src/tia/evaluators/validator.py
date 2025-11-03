from typing import Optional
from langid.langid import LanguageIdentifier, model


class LanguageValidator:
    """
    Validates whether text matches an expected language using langid.

    Uses a probability threshold to determine if the detected language
    matches the expected language with sufficient confidence.
    """

    def __init__(self, threashold: float = 0.85):
        """
        Initialize the language validator.

        Args:
            threashold: Minimum probability threshold for language validation (0.0-1.0)
        """
        self.model = LanguageIdentifier.from_modelstring(model, norm_probs=True)
        self.threashold = threashold

    def validate(self, *, text: str, expected: str) -> tuple[bool,float]:
        """
        Validate if text matches the expected language.

        Args:
            text: Text to validate
            lang_expect: Expected language code (e.g., 'en', 'es')

        Returns:
            True if detected language matches expected language with sufficient confidence
        """
        pred, prob = self.model.classify(text)
        prob = round(prob * 100, 4)

        if pred == expected and prob >= self.threashold:
            return [True, prob, pred]
        return [False, prob, pred]
