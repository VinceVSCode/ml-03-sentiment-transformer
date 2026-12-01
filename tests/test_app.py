"""The Gradio demo page, without starting a server."""

from __future__ import annotations

import gradio as gr
import pytest

from sentiment_transformer.app import EXAMPLES, build_app, classify_with


def fixed_answer(text: str) -> dict[str, float]:
    return {"positive": 0.75, "negative": 0.25}


def test_the_demo_passes_the_sentence_on_without_spaces() -> None:
    seen = []

    def predict(text: str) -> dict[str, float]:
        seen.append(text)
        return fixed_answer(text)

    assert classify_with(predict)("  a fine film  ") == {"positive": 0.75, "negative": 0.25}
    assert seen == ["a fine film"]


@pytest.mark.parametrize("text", ["", "   ", None])
def test_an_empty_box_asks_for_a_sentence(text: str | None) -> None:
    with pytest.raises(gr.Error, match="Type a sentence first"):
        classify_with(fixed_answer)(text)


def test_the_demo_page_has_a_text_box_a_label_and_examples() -> None:
    app = build_app(fixed_answer)
    assert isinstance(app, gr.Interface)
    assert isinstance(app.input_components[0], gr.Textbox)
    assert isinstance(app.output_components[0], gr.Label)
    assert len(EXAMPLES) == 4
