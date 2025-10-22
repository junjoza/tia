from langid.langid import LanguageIdentifier, model

class LanguageValidator():
    def __init__(self, threashold: float = 0.85):
        self.model = LanguageIdentifier.from_modelstring(model, norm_probs=True)
        self.threashold = threashold

    def validate(self, *, text: str, lang_expect: str) -> bool:
        lang_predict, prob = self.model.classify(text)

        if lang_predict == lang_expect and prob >= self.threashold:
            return True
        return False

