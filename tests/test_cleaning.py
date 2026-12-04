"""The cleaning step: contractions written out in full."""

from __future__ import annotations

import pytest

from sentiment_transformer.cleaning import expand_all, expand_contractions


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # SST-2's spaced form
        ("it does n't work", "it does not work"),
        ("i had n't seen it", "i had not seen it"),
        ("the movie is n't funny", "the movie is not funny"),
        ("you ca n't miss it", "you can not miss it"),
        ("it wo n't last", "it will not last"),
        ("it ai n't pretty", "it is not pretty"),
        ("they 're great", "they are great"),
        ("we 've seen worse", "we have seen worse"),
        ("you 'll laugh", "you will laugh"),
        ("i 'm bored", "i am bored"),
        # the joined form of ordinary text
        ("It doesn't work", "It does not work"),
        ("I hadn't seen it", "I had not seen it"),
        ("you can't miss it", "you can not miss it"),
        ("it won't last", "it will not last"),
        ("Don't go", "Do not go"),
        ("they're great, I'm sure", "they are great, I am sure"),
        # a curly apostrophe
        ("it doesn’t work", "it does not work"),
        ("you’ll laugh", "you will laugh"),
        # two in one sentence
        ("it is n't funny and it does n't try", "it is not funny and it does not try"),
        # on its own, as at the start of an SST-2 phrase or after punctuation
        ("n't funny", "not funny"),
        ("'ll enjoy it", "will enjoy it"),
        ("'re in for a treat", "are in for a treat"),
        ("so , 've you seen it", "so , have you seen it"),
        # followed by punctuation
        ("as they're, frankly , dull", "as they are, frankly , dull"),
    ],
)
def test_contractions_are_written_out(text: str, expected: str) -> None:
    assert expand_contractions(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "the film 's ending",
        "he 'd rather not",
        "it's what she'd do",
        "a 'reality' show from the '80s",
        "a 're-imagined' classic",
        "'em all , 'til the end",
        "rock 'n' roll",
        "no contraction here",
        "",
    ],
)
def test_other_text_stays_as_it_is(text: str) -> None:
    assert expand_contractions(text) == text


def test_every_text_of_a_list_is_cleaned() -> None:
    assert expand_all(["does n't", "is good"]) == ["does not", "is good"]
