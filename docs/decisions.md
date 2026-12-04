# Design decisions

One page on the choices made in this project and their trade-offs. "Owner" marks a choice
made by the project owner; the others were made while building it.

| Date | Decision | Options considered | Why this one |
|---|---|---|---|
| 2026-11-15 | Train on this PC's CPU, kept light; the training settings stay in one place for a later GPU run (owner) | a free cloud notebook with a GPU | No account or upload needed. `config.py` holds every setting, so a stronger machine changes a few values and runs the same command. |
| 2026-11-30 | SST-2 from the Hugging Face `datasets` library (owner) | SST-2, IMDb | Short sentences keep training on a laptop CPU short; IMDb reviews are about 230 words each. |
| 2026-11-30 | Fine-tune DistilBERT, `distilbert-base-uncased` (owner) | DistilBERT, BERT-mini | The prompt's example, and clearly better than the baseline. BERT-mini trains in minutes but scores lower. |
| 2026-11-30 | The demo in Gradio (owner) | Gradio, Streamlit | Made for model demos: a text box and a label output in a few lines. |
| 2026-11-30 | No hosted demo; the demo runs locally (owner) | Hugging Face Spaces | Nothing is uploaded. `demo_url` stays `null`. |
| 2026-11-30 | SST-2's labeled validation split (872 sentences) is the test set | a part of the training split | The test split's labels are hidden on Hugging Face. The validation sentences are full sentences, like real reviews, and no setting was tuned on them. |
| 2026-11-30 | Both models learn from the same random sample of 4,000 training phrases | the whole training split for the baseline | A fair comparison. One extra row shows the baseline with all 67,349 phrases, to show what more data does for it. |
| 2026-11-30 | A plain PyTorch training loop | the `Trainer` class of Transformers | Every step of fine-tuning is visible in about 40 lines (batches, loss, optimizer, schedule), and it needs no extra package. |
| 2026-11-30 | Batches padded to their longest sentence, not to a fixed length | padding everything to 64 tokens | Most training phrases are a few words long, so this cuts the work per step several times. |
| 2026-11-30 | Tests use a tiny random DistilBERT and a tokenizer built from a word list | the real model | Tests run in seconds and download nothing; the Hugging Face network is switched off while they run. |
| 2026-12-03 | `docker compose up` builds the image, trains once, then opens the demo; no image is published (owner) | a ready-made image in a registry; separate commands to train and to open the demo | The image is about 2 GB, so each machine builds its own from the `Dockerfile` and downloads the libraries itself. Training runs with `--if-missing`, so later runs go straight to the demo. |
| 2026-12-04 | The baseline keeps scikit-learn's default tokenizer, which drops *n't* and one-letter words; the README and the error analysis say so (owner) | a token pattern that keeps them | The baseline stays the standard scikit-learn setup that the numbers come from. A new pattern means a new run and new baseline numbers everywhere. Later the same day the owner chose the cleaning step below instead. |
| 2026-12-04 | A stopped run saves its model in `models/sentiment-distilbert-interrupted/`, and every save is written there first and renamed when whole. Only a complete run's model is used; once one exists, the interrupted folder is deleted (owner) | save nothing when training is stopped, and handle only a stop during the save; a marker file inside one model folder | The folder name says which run a model comes from, and a half-written model can never pass for a complete one. `train.py` turns Docker's stop request into Ctrl+C, so a stop in Docker saves too. |
| 2026-12-04 | The containers keep running as root; the README tells Linux users how to take the files back (owner) | run the containers as a normal user | A normal user in the image must match the Linux user's number, and the mounted folders must exist before Docker creates them as root. That cannot be tested on Linux here; the README note is safe everywhere. |
| 2026-12-04 | The demo keeps the 64-token limit of training; the README explains it, and longer text is a considered improvement (owner) | read up to 512 tokens; say when the text was cut | The limit loses nothing on SST-2. Its effect on long demo text is now stated in the README's limitations. |
| 2026-12-04 | Version 1.1: a cleaning step writes out *n't*, *'re*, *'ve*, *'ll* and *'m* before the baseline's TF-IDF, in both baseline rows; DistilBERT is not cleaned; `expand_contractions` in `config.py` turns it off (owner) | clean DistilBERT's text too; keep the old baseline rows and add a cleaned one; also keep one-letter words | The baseline is the model that could not see *n't*; DistilBERT's tokenizer keeps it as pieces, so its numbers and the demo stay the same. *'s* and *'d* stay, since each has more than one meaning. The README gives the baseline's scores from before the step. |

## Trade-offs

- A short CPU run: a sample of the training data and two epochs. The scores are lower than
  a full run on a GPU would give, in exchange for a run that finishes on a laptop.
- The fine-tuned model is about 270 MB, too large to commit, so a visitor trains it before
  the demo works. Uploading it to a model hub would avoid that, but is an outward action.
- The demo shows the fine-tuned model only. The baseline's answers are in the reports.
- Building the Docker image downloads the libraries on every machine that runs it, which
  takes a while the first time. A published image would save that, but it is 2 GB to
  host and an outward action.
- A stopped run's model is kept but never used: the next run trains again from the
  pretrained DistilBERT. Resuming would save that time, but needs the optimizer's state
  saved as well, and is left as a considered improvement.
