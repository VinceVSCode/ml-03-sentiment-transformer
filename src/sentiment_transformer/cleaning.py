"""The cleaning step before the baseline: contractions written out in full.

The baseline's tokenizer keeps only runs of two or more letters or digits, so it never sees
the "n't" of a negation (SST-2 writes "doesn't" as "does n't", and the apostrophe splits
"n't" into "n" and "t"), nor the "m" of "i 'm". Written out, they reach it as words:

- "does n't" and "doesn't" become "does not", "had n't" becomes "had not";
- the spellings that change: "ca n't" becomes "can not", "wo n't" "will not", "sha n't"
  "shall not" and "ai n't" "is not";
- "'re", "'ve", "'ll" and "'m" become "are", "have", "will" and "am".

"'s" (is, has, or a possessive) and "'d" (would or had) have more than one meaning, so they
stay as they are. SST-2's spaced form, the joined form of ordinary text, and a contraction
that starts an SST-2 phrase ("'ll enjoy it") are all handled, with a straight (') or a
curly (’) apostrophe.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

# The n't forms whose first part is not the word it stands for.
IRREGULAR = {"ca": "can", "wo": "will", "sha": "shall", "ai": "is"}
# The other contractions with one meaning.
OTHERS = {"re": "are", "ve": "have", "ll": "will", "m": "am"}

# A contraction ends where no letter, digit, apostrophe or hyphen follows, so a quote such as
# 'reality' or 're-imagined' is left alone.
END = r"(?![\w'’-])"
# After a word, joined or spaced: "doesn't", "does n't", "they're", "they 're".
NOT_AFTER_WORD = re.compile(r"\b(\w+?)\s?n['’]t" + END, re.IGNORECASE)
OTHER_AFTER_WORD = re.compile(r"(?<=\w)\s?['’](re|ve|ll|m)" + END, re.IGNORECASE)
# On its own, as at the start of an SST-2 phrase: "n't funny", "'ll enjoy it".
NOT_ALONE = re.compile(r"(?<!\S)n['’]t" + END, re.IGNORECASE)
OTHER_ALONE = re.compile(r"(?<!\S)['’](re|ve|ll|m)" + END, re.IGNORECASE)


def expand_contractions(text: str) -> str:
    """``text`` with n't, 're, 've, 'll and 'm written out in full."""
    text = NOT_AFTER_WORD.sub(
        lambda match: f"{IRREGULAR.get(match[1].lower(), match[1])} not", text
    )
    text = OTHER_AFTER_WORD.sub(lambda match: " " + OTHERS[match[1].lower()], text)
    text = NOT_ALONE.sub("not", text)
    return OTHER_ALONE.sub(lambda match: OTHERS[match[1].lower()], text)


def expand_all(texts: Iterable[str]) -> list[str]:
    """Each text with its contractions written out; the baseline's cleaning step."""
    return [expand_contractions(text) for text in texts]
