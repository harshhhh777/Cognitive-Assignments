import re

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer

nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)

text = ("Cricket is my favourite sport and I have loved it since childhood. "
        "I still remember watching India win the 2011 World Cup with my family in Mumbai. "
        "Batting in the nets every Sunday taught me patience, focus and discipline. "
        "I don't just enjoy playing cricket, I also enjoy analysing match statistics and player strike-rates. "
        "Test cricket is my favourite format because it rewards skill over five long days. "
        "For me, cricket isn't only a game, it is a way to connect with friends.")

# 1. only alphabetic words
words = re.findall(r"\b[a-zA-Z]+\b", text.lower())
print("=== 1. Alphabetic words ===")
print(words)

# 2. remove stopwords
stop_words = set(stopwords.words("english"))
words = [w for w in words if w not in stop_words]
print("\n=== 2. Without stopwords ===")
print(words)

# 3 & 4. stemming and lemmatization
stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()
stems = [stemmer.stem(w) for w in words]
lemmas = [lemmatizer.lemmatize(w) for w in words]
print("\n=== 3. Porter stems ===")
print(stems)
print("\n=== 4. WordNet lemmas ===")
print(lemmas)

# 5. compare
print("\n=== 5. Comparison ===")
print(f"  {'Word':14}{'Stem':14}{'Lemma':14}")
for w, s, l in zip(words, stems, lemmas):
    if s != l:
        print(f"  {w:14}{s:14}{l:14}")

print("\nStemming just chops suffixes, so it is fast but can give non-words ('favourit', 'disciplin').")
print("Lemmatization uses a dictionary and returns real words ('statistics' -> 'statistic').")
print("I'd use stemming for search or large-scale text matching where speed matters,")
print("and lemmatization when the output must stay readable, e.g. chatbots or text analysis reports.")
