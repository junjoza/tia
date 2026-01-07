from langid.langid import LanguageIdentifier, model


class LanguageValidator:
    """
    Validates whether text matches an expected language using langid.

    Uses a probability threshold to determine if the detected language
    matches the expected language with sufficient confidence.
    """

    def __init__(self):
        """
        Initialize the language validator.

        """
        self.model = LanguageIdentifier.from_modelstring(model, norm_probs=True)

    def validate(self, *, text: str) -> tuple[bool, float]:
        """
        Validate if text matches the expected language.

        Args:
            text: Text to validate
            lang_expect: Expected language code (e.g., 'en', 'es')

        Returns:
            tuple[prob, pred]: 
                prob: how sure the model is about the prediction.
                pred: language predicted.
        """
        pred, prob = self.model.classify(text)
        prob = round(prob * 100, 4)
        return [prob, pred]
