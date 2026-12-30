"""Cleans Arabic text before it goes to the language models."""

import re
import warnings
from functools import cache

import nltk
from nltk.corpus import stopwords

with warnings.catch_warnings():
    # A library used by qalsadi prints hundreds of harmless syntax warnings on Python 3.12+.
    warnings.simplefilter("ignore", SyntaxWarning)
    from qalsadi import lemmatizer

# Common words that carry no opinion, on top of NLTK's Arabic list
custom_stopwords = set(
    [
        "و",
        "أو",
        "يعني",
        "طب",
        "كده",
        "أوي",
        "بقى",
        "بس",
        "حتى",
        "خلاص",
        "أصلا",
        "مثلا",
        "لسه",
        "لغاية",
        "كمان",
        "برضه",
        "أهو",
        "زي",
        "تقريبًا",
        "راح",
        "جاب",
        "قال",
        "كان",
        "جت",
        "جات",
        "أنا",
        "إنت",
        "إنتي",
        "هو",
        "هي",
        "إحنا",
        "أنتو",
        "هما",
        "إيه",
        "ليه",
        "إمتى",
        "فين",
        "ازاي",
        "بعد",
        "عاد",
        "تو",
        "لا هنت",
        "لحين",
        "للحين",
        "هاك",
        "صار",
        "جان",
        "خله",
        "سوه",
        "شنو",
        "ليش",
        "متى",
        "وين",
        "شلون",
        "ترى",
        "وراك",
        "زي كذا",
        "أبد",
        "واجد",
        "صدق",
        "أكيد",
        "ألحين",
        "الحين",
        "عطاه",
        "وش",
        "كيف",
    ]
)
negation_words = {"مش", "ما", "لا", "ليس", "لن", "لم", "بدون", "غير", "إلا", "لكن"}


def remove_diacritics(text):
    return re.sub(r"[\u064B-\u065F\u0670]", "", text)


def normalize_arabic(text):
    text = remove_diacritics(text)
    text = text.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    text = text.replace("ى", "ي").replace("ة", "ه")
    return text


def remove_elongation(text):
    """Shorten repeated letters to two: جميييييل becomes جمييل."""
    return re.sub(r"(.)\1{2,}", r"\1\1", text)


@cache
def load_stopwords():
    """The first run downloads them."""
    try:
        words = stopwords.words("arabic")
    except LookupError:
        nltk.download("stopwords", quiet=True)
        words = stopwords.words("arabic")
    return (set(words) | custom_stopwords) - negation_words


def clean_text(text):
    all_stopwords = load_stopwords()
    # Not shared, because its database only works in the thread that opened it.
    lemmer = lemmatizer.Lemmatizer()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\d+", "", text)
    text = normalize_arabic(text)
    text = remove_elongation(text)
    text = " ".join(lemmer.lemmatize_text(" ".join(text.split())))
    return " ".join(word for word in text.split() if word not in all_stopwords)
