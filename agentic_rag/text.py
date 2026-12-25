"""Small text helpers shared by the search and the offline answers."""

import re

STOP_WORDS = frozenset(
    """a about after all also am an and any are as at be been before but by can could did do does
    for from get had has have he her his how i if in into is it its itself me more most my no not of on
    or our out she should so some such than that the their them then there these they this those to too
    up us was we were what when where which who whom whose why will with would you your tell explain
    describe please much many long happen happens mean means""".split()
)


# Past forms that the endings below cannot handle.
IRREGULAR = {
    "bought": "buy", "brought": "bring", "built": "build", "chosen": "choose", "found": "find", "given": "give",
    "held": "hold", "kept": "keep", "left": "leave", "lost": "lose", "made": "make", "paid": "pay", "sent": "send",
    "sold": "sell", "taken": "take", "taught": "teach", "won": "win", "written": "write", "wrote": "write",
}


def stem(word: str) -> str:
    """Cuts common English endings, so that "loans" also finds "loan"."""
    word = IRREGULAR.get(word, word)
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    for ending in ("ing", "ed", "es", "s"):
        if word.endswith(ending) and len(word) - len(ending) >= 3 and not word.endswith("ss"):
            word = word[: -len(ending)]
            break
    return word[:-1] if len(word) > 3 and word.endswith("e") else word


def terms(text: str) -> list[str]:
    """The meaningful words of a text, in lower case and without endings."""
    return [stem(word) for word in re.findall(r"\w+", text.lower()) if word not in STOP_WORDS]


def paragraphs(text: str) -> list[list[str]]:
    """The paragraphs of a text, each one as a list of sentences. Headings are left out."""
    result = []
    for block in re.split(r"\n{2,}|\n(?=[-*#|])", text):
        if block.strip() and not block.startswith("#"):
            parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", " ".join(block.split()))
            result.append(parts)
    return result
