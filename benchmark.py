"""Compare recurrent POS taggers and score only non-padding tokens."""

import argparse
from collections import Counter


def evaluate(gold, predicted):
    counts, matches = Counter(), Counter()
    for expected, actual in zip(gold, predicted, strict=True):
        if expected != 0:
            counts[int(expected)] += 1
            matches[int(expected)] += int(expected == actual)
    if not counts:
        raise ValueError("Evaluation requires non-padding tokens")
    return (matches.total() / counts.total(),
            {tag: (count, matches[tag] / count) for tag, count in sorted(counts.items())})


def run_models():
    import numpy as np
    from nltk.corpus import brown
    from tensorflow import keras

    data = [s for s in brown.tagged_sents(categories="news", tagset="universal")
            if 4 <= len(s) <= 40]
    border = int(.8 * len(data))
    split = int(.9 * border)
    train, dev, test = data[:split], data[split:border], data[border:]
    counts = Counter(w.lower() for sentence in train for w, _ in sentence)
    words = {w: i for i, (w, _) in enumerate(counts.most_common(5000), 2)}
    tags = {tag: i for i, tag in enumerate(
        sorted({tag for s in train for _, tag in s}), 1
    )}
    id_to_tag = {i: tag for tag, i in tags.items()}

    def encode(sentences):
        x = np.zeros((len(sentences), 40), dtype="int32")
        y = np.zeros_like(x)
        for row, sentence in enumerate(sentences):
            for column, (word, tag) in enumerate(sentence):
                x[row, column] = words.get(word.lower(), 1)
                y[row, column] = tags[tag]
        return x, y

    x_train, y_train = encode(train)
    x_dev, y_dev = encode(dev)
    x_test, y_test = encode(test)
    for name in ("Simple RNN", "Bidirectional LSTM"):
        keras.utils.set_random_seed(42)
        layers = keras.layers
        recurrent = (layers.SimpleRNN(48, return_sequences=True) if name == "Simple RNN"
                     else layers.Bidirectional(layers.LSTM(48, return_sequences=True)))
        model = keras.Sequential([
            keras.Input(shape=(40,), dtype="int32"),
            layers.Embedding(len(words)+2, 48, mask_zero=True),
            recurrent,
            layers.Dense(len(tags)+1, activation="softmax"),
        ])
        model.compile(optimizer="adam", loss="sparse_categorical_crossentropy")
        model.fit(x_train, y_train, sample_weight=(y_train != 0).astype("float32"),
                  validation_data=(x_dev, y_dev, (y_dev != 0).astype("float32")),
                  epochs=3, batch_size=64)
        predictions = model.predict(x_test, verbose=0).argmax(axis=-1)
        accuracy, per_tag = evaluate(y_test.ravel(), predictions.ravel())
        print(f"{name}: {accuracy:.2%}")
        for tag, (support, rate) in per_tag.items():
            print(f"  {id_to_tag[tag]}: {rate:.2%} across {support} tokens")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--brown", action="store_true", help="train and compare recurrent models")
    args = parser.parse_args()
    if args.brown:
        run_models()
    else:
        accuracy, per_tag = evaluate([1, 2, 2, 0, 0], [1, 2, 1, 0, 0])
        print(f"Padding-masked example accuracy: {accuracy:.2%}")
        print(f"Support and accuracy per tag: {per_tag}")
