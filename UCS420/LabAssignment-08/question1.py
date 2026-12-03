import re

import nltk
from nltk.corpus import stopwords
from nltk.probability import FreqDist
from nltk.tokenize import sent_tokenize, word_tokenize

nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)

text = ("Cricket is my favourite sport and I have loved it since childhood. "
        "I still remember watching India win the 2011 World Cup with my family in Mumbai. "
        "Batting in the nets every Sunday taught me patience, focus and discipline. "
        "I don't just enjoy playing cricket, I also enjoy analysing match statistics and player strike-rates. "
        "Test cricket is my favourite format because it rewards skill over five long days. "
        "For me, cricket isn't only a game, it is a way to connect with friends.")

# 1. lowercase and remove punctuation
clean = re.sub(r"[^\w\s]", "", text.lower())
print("=== 1. Cleaned text ===")
print(clean)

# 2. word and sentence tokenization
words = word_tokenize(clean)
sentences = sent_tokenize(text)
print("\n=== 2. Sentences ===")
for i, s in enumerate(sentences, 1):
    print(f"  {i}. {s}")
print("\nWords:", words)

# 3. split() vs word_tokenize() on the original text
split_tokens = text.split()
nltk_tokens = word_tokenize(text)
print("\n=== 3. split() vs word_tokenize() ===")
print(f"  {'split()':15}: {len(split_tokens)} tokens")
print(f"  {'word_tokenize()':15}: {len(nltk_tokens)} tokens")
print("  Only in split()        :", sorted(set(split_tokens) - set(nltk_tokens)))
print("  Only in word_tokenize():", sorted(set(nltk_tokens) - set(split_tokens)))
print("  split() only breaks on spaces, so punctuation stays attached ('childhood.', 'Mumbai.').")
print("  word_tokenize() separates punctuation and splits contractions (\"don't\" -> 'do', \"n't\").")

# 4. remove stopwords
stop_words = set(stopwords.words("english"))
filtered = [w for w in words if w not in stop_words]
print("\n=== 4. Without stopwords ===")
print(filtered)

# 5. frequency distribution
print("\n=== 5. Word frequency (without stopwords) ===")
for word, count in FreqDist(filtered).most_common(10):
    print(f"  {word:12}: {count}")
