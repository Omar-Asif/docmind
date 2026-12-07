from docmind.textutils import detect_lang, tokenize


def test_tokenize_keeps_bangla_words_whole() -> None:
    # "পদ্মা" contains a hasanta (U+09CD) that `\w` alone would split on.
    assert tokenize("পদ্মা সেতু, Padma Bridge!") == ["পদ্মা", "সেতু", "padma", "bridge"]


def test_tokenize_drops_stopwords() -> None:
    assert tokenize("When did the Padma Bridge open?", drop_stopwords=True) == [
        "padma",
        "bridge",
        "open",
    ]
    assert tokenize("সেতুটি কবে চালু হয়?", drop_stopwords=True) == ["সেতুটি", "চালু"]


def test_detect_lang() -> None:
    assert detect_lang("রবীন্দ্রনাথ ঠাকুর নোবেল পুরস্কার পান।") == "bn"
    assert detect_lang("Tagore won the Nobel Prize in 1913.") == "en"
    assert detect_lang("1234") == "en"
