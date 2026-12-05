import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from nltk import bigrams
from nltk.probability import FreqDist
from nltk.stem import PorterStemmer

from starter import PROCESSED, is_punct

porter = PorterStemmer()

# per-ticket token lists, so bigrams never cross from one ticket into the next
S1 = {t: p["tokens"] for t, p in PROCESSED.items()}                        # all tokens
S2 = {t: [w for w in p["tokens"] if not is_punct(w)] for t, p in PROCESSED.items()}  # no punctuation
S3 = {t: p["final"] for t, p in PROCESSED.items()}                         # final tokens
S4 = {t: [porter.stem(w) for w in p["final"]] for t, p in PROCESSED.items()}  # S3 + Porter


def flat(s):
    return [w for toks in s.values() for w in toks]


# 1. tokens, unique tokens, TTR
rows = []
for name, s in [("S1 all tokens", S1), ("S2 no punctuation", S2), ("S3 final tokens", S3), ("S4 S3 + Porter", S4)]:
    toks = flat(s)
    rows.append({"Set": name, "Tokens": len(toks), "Unique": len(set(toks)),
                 "TTR": round(len(set(toks)) / len(toks), 3)})
print("=== Corpus statistics ===")
print(pd.DataFrame(rows).to_string(index=False))

# 2. top 10 words
for name, s in [("S1", S1), ("S3", S3)]:
    print(f"\n=== Top 10 words of {name} ===")
    for w, c in FreqDist(flat(s)).most_common(10):
        print(f"  {w:12}: {c}")

# 3. Zipf plot for S3
freqs = sorted(FreqDist(flat(S3)).values(), reverse=True)
ranks = range(1, len(freqs) + 1)
plt.figure(figsize=(6, 4))
plt.plot([math.log(r) for r in ranks], [math.log(f) for f in freqs], "o-", markersize=3)
plt.xlabel("log(rank)")
plt.ylabel("log(frequency)")
plt.title("Zipf plot of S3 (final tokens)")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("zipf_S3.png", dpi=120)
print("\nSaved Zipf plot to zipf_S3.png")

# 4. top 5 bigrams
for name, s in [("S1", S1), ("S3", S3)]:
    bg = FreqDist(b for toks in s.values() for b in bigrams(toks))
    print(f"\n=== Top 5 bigrams of {name} ===")
    for b, c in bg.most_common(5):
        print(f"  {str(b):32}: {c}")
