# Sequence Labeling with RNNs and LSTMs

**Project by Khalid**

A token-level part-of-speech tagging project comparing a Simple RNN and a bidirectional LSTM on English news text. Each word receives its own tag, and padding is excluded from evaluation.

| Model | Reported test token accuracy |
| --- | ---: |
| Simple RNN | **84.72%** |
| Bidirectional LSTM | 83.19% |

The Simple RNN led in the reported run. Its aggregate result does not tell us how well particular tags were classified. For example, the reported BiLSTM scored **0%** on both NUM (401 tokens) and X (16 tokens). Per-tag accuracy and support make those failures visible.

## Run

```bash
python benchmark.py
```

The default run shows how the metric ignores padding. In the example, two of three actual tokens are correct, yielding 66.67%. To train the recurrent models and print per-tag results:

```bash
python -m pip install nltk tensorflow numpy
python -m nltk.downloader brown universal_tagset
python benchmark.py --brown
```

The runnable version sets aside a separate development split, uses train-only word IDs, and reports accuracy by tag for both models. Its setup can yield different numbers. The offline metric was verified, and the original neural results shown above were taken from the supplied project output.

[NLTK tagged corpora](https://www.nltk.org/book/ch05.html)
