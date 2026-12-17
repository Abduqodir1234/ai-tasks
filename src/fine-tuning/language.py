"""Tell Uzbek from English text, for the TTS dataset scripts.

Language-ID libraries did not work for this: lingua has no Uzbek, and
fastText's small model labels Uzbek as Turkish or English about a quarter of
the time. Counting marker words does better on this two-language data.
"""

import re

# English function words. Uzbek has none of these, and every English sentence
# has several.
ENGLISH_WORDS = set(
    "the a an and or but to of in on at for with from by is are was were be been "
    "will would could should can do does did have has had i you he she it we they "
    "my your our their this that these those what when where which who how please "
    "not no yes".split()
)
# Common Uzbek words and endings. Words with o' or g' are Uzbek as well.
UZBEK_WORDS = set(
    "va men sen biz siz u ular bu shu bilan uchun ham emas bor yo'q har bugun "
    "ertaga kecha iltimos keyin juda yaxshi".split()
)
UZBEK_ENDING = re.compile(r"(lar|ning|dagi|ni|da|ga|dan|man|miz|siz|di|adi|ydi|mi|lik|chi)$")
WORD = re.compile(r"[a-z'ʻʼ‘’]+")


def detect_language(text: str) -> str:
    """Return "en" or "uz", whichever language has more marker words."""
    words = WORD.findall(text.lower())
    english = sum(w in ENGLISH_WORDS for w in words)
    uzbek = sum(
        w in UZBEK_WORDS or "o'" in w or "g'" in w or (w not in ENGLISH_WORDS and bool(UZBEK_ENDING.search(w)))
        for w in words
    )
    return "en" if english > uzbek else "uz"
