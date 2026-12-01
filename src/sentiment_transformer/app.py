"""The demo: a Gradio page where you type a sentence and see the fine-tuned model's sentiment."""

from __future__ import annotations

import gradio as gr

from sentiment_transformer.predictor import Predict

TITLE = "Sentiment of a film review sentence"
DESCRIPTION = (
    "Type a sentence about a film. DistilBERT, fine-tuned on SST-2 movie-review sentences, "
    "says whether it is positive or negative, and how sure it is. It runs on your machine."
)
# Written for the demo; none of them is from the dataset.
EXAMPLES = [
    "A warm, funny film with a cast that clearly enjoyed making it.",
    "The plot goes nowhere and the jokes fall flat.",
    "Not as bad as I expected, but I would not watch it again.",
    "I wanted to love it, but it is too long by half.",
]


def classify_with(predict: Predict) -> Predict:
    """Wrap ``predict`` so that an empty box shows a message instead of a guess."""

    def classify(text: str) -> dict[str, float]:
        sentence = (text or "").strip()
        if not sentence:
            raise gr.Error("Type a sentence first.")
        return predict(sentence)

    return classify


def build_app(predict: Predict) -> gr.Interface:
    """The demo page, using ``predict`` for the answers."""
    return gr.Interface(
        fn=classify_with(predict),
        inputs=gr.Textbox(label="A sentence about a film", lines=3, max_length=1000),
        outputs=gr.Label(label="Sentiment", num_top_classes=2),
        examples=EXAMPLES,
        title=TITLE,
        description=DESCRIPTION,
        flagging_mode="never",
        analytics_enabled=False,
    )
