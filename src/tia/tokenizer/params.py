from dataclasses import dataclass


@dataclass
class TokenizerParams:
    dataset: str
    vocab_size: int
    special_tokens: list[str]
    test_sentence: str
    lang: str
    key: list[str] | str


DEFAULT_SPECIAL_TOKENS = [
    "<BOS>",  # Begging of Sentence
    "<EOS>",  # End Of Sentence
    "<PAD>",  # Padding
]

MERGE_SPECIAL_TOKENS = [
    "<BOS>",  # Begging of Sentence
    "<EOS>",  # End Of Sentence
    "<PAD>",  # Padding
    "<EN>",
    "<ES>",
]

en_params = TokenizerParams(
    dataset="yo-lo-pregunto/human-vs-llm-text-corpus",
    vocab_size=512,
    special_tokens=DEFAULT_SPECIAL_TOKENS,
    test_sentence="Hi! My name is Jorge Mendoza, and this is my master's project. What's your name?",
    lang="en",
    key='text'
)

es_params = TokenizerParams(
    dataset="yo-lo-pregunto/spanish-billion-words-v2",
    vocab_size=512,
    special_tokens=DEFAULT_SPECIAL_TOKENS,
    test_sentence="¡Hola! Me llamo Jorge Mendoza y este es mi proyecto de maestría. ¿Y tú, cómo te llamas?",
    lang="es",
    key='text'
)

merge_params = TokenizerParams(
    dataset="yo-lo-pregunto/spanish-vs-billion-llm-corpus",
    vocab_size=512,
    special_tokens=MERGE_SPECIAL_TOKENS,
    test_sentence="Hi! My name is Jorge Mendoza, and this is my master's project. What's your name?",
    lang="en-es",
    key=['en', 'es']
)
