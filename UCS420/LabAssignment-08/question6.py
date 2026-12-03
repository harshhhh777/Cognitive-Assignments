import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import LSTM, Dense, Embedding
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

np.random.seed(35)
tf.random.set_seed(35)

text = """cricket is a game of patience and skill.
a good batsman watches the ball closely and plays it late.
a good bowler keeps a steady line and length.
the captain sets the field and guides the team.
every run matters in a close match.
the crowd cheers loudly when a batsman hits a six.
fielders dive to stop the ball and save runs.
the team that plays with patience and skill wins the match.
cricket teaches discipline focus and teamwork.
i love watching cricket with my friends on sunday."""

# 1. tokenize
tokenizer = Tokenizer()
tokenizer.fit_on_texts([text])
vocab_size = len(tokenizer.word_index) + 1
print("Vocabulary size:", vocab_size)

# 2. input sequences (n-grams of every line)
sequences = []
for line in text.split("\n"):
    tokens = tokenizer.texts_to_sequences([line])[0]
    for i in range(1, len(tokens)):
        sequences.append(tokens[:i + 1])

max_len = max(len(s) for s in sequences)
sequences = pad_sequences(sequences, maxlen=max_len, padding="pre")
X, y = sequences[:, :-1], sequences[:, -1]
print("Training sequences:", len(sequences))

model = Sequential([
    Embedding(vocab_size, 32),
    LSTM(100),
    Dense(vocab_size, activation="softmax"),
])
model.compile(loss="sparse_categorical_crossentropy", optimizer="adam", metrics=["accuracy"])

# 3. train
history = model.fit(X, y, epochs=200, verbose=0)
print(f"Final loss: {history.history['loss'][-1]:.4f}, accuracy: {history.history['accuracy'][-1]:.4f}")


def generate(seed, n_words):
    result = seed
    for _ in range(n_words):
        tokens = tokenizer.texts_to_sequences([result])[0]
        tokens = pad_sequences([tokens], maxlen=max_len - 1, padding="pre")
        next_id = np.argmax(model.predict(tokens, verbose=0))
        result += " " + tokenizer.index_word.get(next_id, "")
    return result


print("\n=== Generated text ===")
for seed in ["cricket", "a good", "the crowd"]:
    print(" ", generate(seed, 8))
