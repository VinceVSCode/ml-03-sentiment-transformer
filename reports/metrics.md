# Results

Written by `python scripts/train.py`. Scored on the 872 labeled sentences of
SST-2's validation split, which no model saw while training. "Positive" is the class
being looked for in precision, recall and F1.

| Model | Trained on | Precision | Recall | F1 | Accuracy |
|---|---|---:|---:|---:|---:|
| TF-IDF + logistic regression | 4,000 phrases | 0.750 | 0.840 | 0.793 | 0.776 |
| TF-IDF + logistic regression, all phrases | 67,349 phrases | 0.807 | 0.865 | 0.835 | 0.826 |
| Fine-tuned distilbert-base-uncased | 4,000 phrases | 0.890 | 0.878 | 0.884 | 0.883 |

Fine-tuning: 500 steps in 18.7 minutes on
cpu, 2 threads. Training loss per epoch:
0.4314, 0.1774.

Settings: {"seed": 42, "train_size": 4000, "expand_contractions": true, "ngram_max": 2, "min_df": 2, "logistic_c": 4.0, "logistic_max_iter": 1000, "model_name": "distilbert/distilbert-base-uncased", "max_length": 64, "batch_size": 16, "epochs": 2, "learning_rate": 5e-05, "warmup_share": 0.1, "weight_decay": 0.01, "device": "cpu", "max_threads": 2, "log_every": 25}
