# Sentiment Analysis with a Fine-Tuned Transformer

Is a film review sentence positive or negative? A TF-IDF baseline and a fine-tuned DistilBERT
answer on SST-2, side by side, and a small Gradio app lets you try the fine-tuned model.

## Demo

![The demo page: a sentence typed in, and the fine-tuned model's answer with its confidence](docs/media/thumbnail.png)

There is no hosted demo: the app runs on your own machine once the model is trained (see Quick
start). More images: [another sentence in the demo](docs/media/demo.png) and
[the comparison of the models](docs/media/results.png).

## Core focus

NLP on unstructured text, from tokenization through fine-tuning: how a pretrained transformer
turns words into tokens, how it is fine-tuned for a task, and how far it gets past a classic
word-count baseline.

## Skills demonstrated

- **Tokenization:** DistilBERT's WordPiece tokenizer, special tokens, cutting long sentences,
  and padding each batch only to its longest sentence.
- **Fine-tuning with Hugging Face Transformers:** a pretrained DistilBERT with two new layers
  on top for the two classes, trained in a plain PyTorch loop (AdamW, a warm-up and linear decay of the learning
  rate, gradient clipping).
- **A baseline to beat:** a cleaning step that writes out contractions (*does n't* becomes
  *does not*), then TF-IDF word and word-pair features with logistic regression in
  scikit-learn, trained on the same sentences.
- **Evaluation metrics:** precision, recall and F1 (and accuracy) on held-out sentences, the
  confusion matrices, and an error analysis of the misclassified sentences.
- **A demo app:** Gradio, running locally.
- **Light training on a laptop CPU:** a data sample, two epochs and two threads, with every
  setting in one file so a GPU run changes a few values.

## Quick start

Needs Python 3.12 or later. The first run downloads SST-2 (3 MB) and DistilBERT (270 MB), then
trains for about 20 to 25 minutes on a 2-core laptop CPU.

```bash
python -m venv .venv && .venv/Scripts/activate
```

```bash
pip install -e ".[dev]"
```

```bash
python scripts/train.py
```

Then open the demo with `python scripts/demo.py` and go to http://127.0.0.1:7860.

If you stop training with Ctrl+C, the model as it is at that moment is saved in
`models/sentiment-distilbert-interrupted/`. The demo uses only the model of a complete run, in
`models/sentiment-distilbert/`, so the next run trains from the start. Once a complete model is
saved, the interrupted folder is deleted.

On macOS or Linux, activate the environment with `source .venv/bin/activate`. On Linux, run
`pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu` before the install
step: the default Linux build of PyTorch also installs several gigabytes of NVIDIA libraries.

### Run with Docker instead

If you have Docker, you do not need Python. One command builds, trains and opens the demo:

```bash
docker compose up
```

The first time, Docker builds the image on your machine from the `Dockerfile`, downloading the
Python libraries (the image is about 2 GB; no ready-made image is published). Then the `train`
service downloads SST-2 and DistilBERT and trains, writing `data/`, `models/` and `reports/` in
the project folder. When it finishes, the demo opens at http://127.0.0.1:7860. Later runs find
the saved model, skip training and open the demo in seconds. Stop it with Ctrl+C; during
training, that saves the model as it is in `models/sentiment-distilbert-interrupted/`, as
above, and the next `docker compose up` trains again. After updating the code, run
`docker compose up --build`: Docker reuses an image it has already built.

To train again, for example after changing a setting:

```bash
docker compose run --build --rm train python scripts/train.py
```

**On Linux,** the containers run as root, so the files Docker writes in `data/`, `models/` and
`reports/` belong to root: you cannot delete or change them as yourself, and
`python scripts/train.py` outside Docker cannot overwrite them. To make them yours again:

```bash
sudo chown -R $USER: data models reports
```

Docker Desktop on Windows and macOS gives the files to you, so there is nothing to do there.

## How it works

```
SST-2 training phrases (67,349)
  └─► random sample of 4,000
        ├─► TF-IDF + logistic regression ───────┐
        └─► tokenize ─► fine-tune DistilBERT ───┤
SST-2 validation sentences (872, the test set) ─┴─► scores, figure, list of mistakes

fine-tuned DistilBERT ─► Gradio demo
```

- **Data** (`data.py`): SST-2 has 67,349 training phrases and 872 labeled validation
  sentences. Its test labels are hidden, so the validation sentences are the test set here.
  Both models learn from the same random sample of 4,000 phrases.
- **Baseline** (`cleaning.py`, `baseline.py`): a cleaning step first writes out *n't*, *'re*,
  *'ve*, *'ll* and *'m*: *does n't* and *doesn't* become *does not*, *ca n't* becomes *can
  not*, *they 're* becomes *they are*. Without it the baseline would never see *n't*: its
  tokenizer, scikit-learn's default, keeps only words of two or more letters (SST-2 writes
  *isn't* as *is n't*). *'s* and *'d* stay, since each has more than one meaning, and
  one-letter words such as *a* are still dropped. Then TF-IDF turns each sentence into
  weights for its words and word pairs, and logistic regression learns a weight per word. It
  sees which words appear, not their order. Only the baseline is cleaned: DistilBERT's own
  tokenizer already keeps *n't*, as the pieces *n*, *'* and *t*.
- **Tokenization and fine-tuning** (`transformer.py`): the tokenizer splits text into pieces
  from a 30,522-entry vocabulary and adds `[CLS]` and `[SEP]`. Two new layers on top of
  `[CLS]` (768 numbers to 768, then to 2; 592,130 weights) give two scores, and all the weights
  are trained for two epochs.
- **Evaluation** (`metrics.py`, `reports.py`): precision, recall, F1 and accuracy, with
  "positive" as the class looked for, the confusion matrices, and the misclassified sentences
  grouped by which model got them wrong.
- **Saving** (`saved_model.py`): a complete run's model goes to `models/sentiment-distilbert/`,
  a stopped run's to `models/sentiment-distilbert-interrupted/`, and only the first is used.
- **Demo** (`app.py`, `scripts/demo.py`): Gradio loads the saved model and answers one sentence
  at a time.
- **Settings** (`config.py`): every setting, including the seed, the sample size, the epochs,
  the threads and the device.

Design choices and their trade-offs are in [docs/decisions.md](docs/decisions.md).

### Data

[SST-2](https://huggingface.co/datasets/stanfordnlp/sst2), the Stanford Sentiment Treebank
with two labels (Socher et al., 2013), built from Rotten Tomatoes review sentences collected by
Pang and Lee (2005). Its authors state no licence; the Hugging Face card says "unknown". It is
downloaded at run time and is not part of this repository. The pretrained model is
[DistilBERT](https://huggingface.co/distilbert/distilbert-base-uncased) (Apache 2.0).

## Results

**These numbers come from a short CPU run:** 4,000 of the 67,349 training phrases, two epochs,
about 20 minutes on two threads of a 2-core laptop CPU (Intel i5-6300U). A GPU run on all the phrases
should score higher; it needs only new values in `config.py`.

On the 872 test sentences, which no model saw while training:

| Model | Trained on | Precision | Recall | F1 | Accuracy |
|---|---|---:|---:|---:|---:|
| TF-IDF + logistic regression | 4,000 phrases | 0.750 | 0.840 | 0.793 | 0.776 |
| TF-IDF + logistic regression | all 67,349 phrases | 0.807 | 0.865 | 0.835 | 0.826 |
| **Fine-tuned DistilBERT** | 4,000 phrases | **0.890** | **0.878** | **0.884** | **0.883** |

![Bars of precision, recall, F1 and accuracy for the three models, and their confusion matrices](docs/media/results.png)

- On the same 4,000 phrases, fine-tuning beats the baseline by 9 F1 points. It also beats
  the baseline that learned from all 67,349 phrases, 17 times as much data.
- Both baselines include the cleaning step that writes out *n't* and the other contractions.
  Without it (version 1.0), they scored F1 0.782 and 0.831: the step adds about one point on
  the 4,000 phrases. DistilBERT does not use the step, and its numbers are unchanged.
- The baseline leans positive: it calls 124 of the 428 negative sentences positive. DistilBERT's
  mistakes are balanced: 48 negative sentences called positive, 54 positive ones negative.
- DistilBERT fixes 146 of the baseline's 195 mistakes and makes 53 of its own. The
  [error analysis](docs/error_analysis.md) looks at them: negation and *but* trip the
  baseline, which counts *not* against a sentence even where it turns a complaint into
  praise; sarcasm, genre praise and disputed labels trip both.

All numbers are in [reports/metrics.md](reports/metrics.md) and
[reports/metrics.json](reports/metrics.json), written by `python scripts/train.py` with the seed
fixed in `config.py`.

## Tests

```bash
ruff check .
```

```bash
pytest
```

```bash
python scripts/validate_portfolio.py
```

The tests download nothing: they use a few made-up sentences, a tokenizer built from a word
list, and a tiny DistilBERT with random weights, with the network to Hugging Face switched off.
They cover the settings, the data checks and the sample, the cleaning step, the baseline,
the metrics, tokenization and batching, fine-tuning (the tiny model learns the made-up
sentences), saving and loading, a run stopped during training or while saving, the reports, a
whole run, the demo page and both scripts, also as they run in Docker.

## Limitations

- **A short CPU run.** A sample of the training data, two epochs and no separate validation
  split, so there is no early stopping and the threshold stays at 0.5. The scores are below
  what a full run would reach.
- **Two classes only.** A mixed sentence is forced to one side. For example, *The acting is
  wonderful, but the story falls apart in the last hour.* gets 90% positive in the demo.
  Sarcasm and comparisons also fool it (see the error analysis).
- **The confidence is not calibrated.** The model often says 99% when it is wrong.
- **Film reviews in English.** SST-2 is movie-review sentences; other kinds of text (product
  reviews, social media) are untested.
- **The demo reads only the first 64 tokens, about 50 words, and does not say so.** Training
  uses `max_length = 64` from `config.py`: it keeps a CPU run short, and loses nothing on
  SST-2, whose longest test sentence is 55 tokens; only 4 of the 67,349 training phrases are
  longer. The demo uses the same limit, but its box takes up to 1,000 characters (about 200
  tokens), and everything after the first 64 tokens is dropped. A long review whose verdict
  comes at the end is judged on its opening only.
- **The model is not in the repository.** It is about 270 MB, so the demo works only after a
  training run.
- **Results may differ slightly on another machine.** The seed is fixed, but PyTorch on another
  CPU, thread count or a GPU can round differently.

## Considered improvements

- Train on all 67,349 phrases for more epochs on a GPU, with a validation split for early
  stopping.
- Choose the threshold and calibrate the confidence on a validation split.
- Compare with a larger model (BERT-base, RoBERTa) and a smaller one (BERT-mini).
- Show which words pushed each answer, for example with gradient-based attributions.
- Extend the cleaning step: keep one-letter words such as *a* for the baseline, and try the
  same cleaning on DistilBERT's text to see whether it helps there too.
- Show the baseline's answer next to the fine-tuned one in the demo.
- Let the demo read longer text, up to 512 tokens (DistilBERT's own limit), or tell the user
  when their text was cut.
- Resume an interrupted run from where it stopped, or let the demo try its model. Today an
  interrupted run is only kept until a complete model is saved, and the next run trains from
  the start. Resuming would also need the optimizer's state saved with the model.
- Host the demo on Hugging Face Spaces.

## License

MIT for the code and documentation. See [LICENSE](LICENSE). The licence does not cover SST-2 or
the sentences quoted from it in [docs/error_analysis.md](docs/error_analysis.md): they belong to
their authors, who state no licence, and are quoted here for learning and research only.
