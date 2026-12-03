import re

import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)

ai = ("Artificial Intelligence lets computers learn patterns from data. "
      "Machine learning models are trained on large datasets to make predictions. "
      "AI is used in chatbots, image recognition and self-driving cars. "
      "Good data and powerful hardware are needed to train these models.")

blockchain = ("Blockchain is a distributed ledger that stores data in linked blocks. "
              "Every block is verified by many computers in the network. "
              "It is used in cryptocurrencies, supply chains and digital contracts. "
              "Once data is added to the chain it is very hard to change.")

stop_words = set(stopwords.words("english"))


def preprocess(text):
    tokens = nltk.word_tokenize(text.lower())
    return [t for t in tokens if re.fullmatch(r"[a-z]+", t) and t not in stop_words]


# 1. preprocess and tokenize
ai_tokens = preprocess(ai)
bc_tokens = preprocess(blockchain)
print("=== 1. Tokens ===")
print("AI        :", ai_tokens)
print("Blockchain:", bc_tokens)

# 2a. Jaccard similarity
a, b = set(ai_tokens), set(bc_tokens)
jaccard = len(a & b) / len(a | b)
print("\n=== 2a. Jaccard similarity ===")
print("Common words:", sorted(a & b))
print(f"Jaccard = {len(a & b)} / {len(a | b)} = {jaccard:.3f}")

# 2b. Cosine similarity with TF-IDF
vectors = TfidfVectorizer().fit_transform([" ".join(ai_tokens), " ".join(bc_tokens)])
cosine = cosine_similarity(vectors[0], vectors[1])[0][0]
print("\n=== 2b. Cosine similarity (TF-IDF) ===")
print(f"Cosine = {cosine:.3f}")

# 2c. analysis
print("\n=== 2c. Analysis ===")
print("Both scores are low, which is correct since the texts describe different technologies.")
print("Jaccard only checks whether a word is shared or not. Cosine with TF-IDF also uses how often")
print("each word appears, so a repeated shared word like 'data' counts more than a one-off word.")
print("For these texts cosine gives the better insight because it shows which overlap actually matters.")
