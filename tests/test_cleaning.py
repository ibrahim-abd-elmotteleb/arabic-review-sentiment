from concurrent.futures import ThreadPoolExecutor

import pytest

from wrangle_utils import clean_text, normalize_arabic, remove_elongation


def test_letter_forms_are_unified():
    assert normalize_arabic("أكلةٌ على") == "اكله علي"


def test_repeated_letters_are_shortened():
    assert remove_elongation("جمييييييل") == "جمييل"


@pytest.mark.parametrize("word", ["لا", "ليس"])
def test_negation_is_kept(word):
    assert word in clean_text(f"الأكل {word} جيد").split()


def test_numbers_and_punctuation_are_removed():
    assert clean_text("123 !!") == ""


def test_works_in_every_thread():
    """The server handles each request in its own thread."""
    clean_text("الخدمة ممتازة والتوصيل سريع")
    with ThreadPoolExecutor(1) as thread:
        # Different words, because the lemmatizer remembers the ones it has seen.
        assert thread.submit(clean_text, "التطبيق سيء والعملاء غاضبون").result()
