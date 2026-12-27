from docmind.textutils import detect_lang, split_sentences, tokenize


def test_split_sentences() -> None:
    text = (
        "It is 6.15 km long [1]. It opened in 2022. [2]\n- Bullet point\nসেতুটি দীর্ঘ। এটি নতুন [3]।"
    )
    assert split_sentences(text) == [
        "It is 6.15 km long [1].",
        "It opened in 2022. [2]",
        "- Bullet point",
        "সেতুটি দীর্ঘ।",
        "এটি নতুন [3]।",
    ]
    assert split_sentences("  ") == []


def test_split_sentences_moves_leading_markers_back() -> None:
    assert split_sentences("A mangrove forest. [1][2] Tigers live there. [3].") == [
        "A mangrove forest. [1][2]",
        "Tigers live there. [3]",
    ]
    assert split_sentences("সুন্দরবন একটি বন। [1] এখানে বাঘ আছে।") == [
        "সুন্দরবন একটি বন। [1]",
        "এখানে বাঘ আছে।",
    ]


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


def test_both_spellings_of_a_bangla_letter_give_the_same_tokens() -> None:
    one, two = "স\u09dc\u0995 \u09a8\u09df", "স\u09a1\u09bc\u0995 \u09a8\u09af\u09bc"
    assert one != two
    assert tokenize(one) == tokenize(two)
    assert (
        tokenize(one, drop_stopwords=True) == tokenize(two, drop_stopwords=True) == [two.split()[0]]
    )
