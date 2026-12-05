import pandas as pd

from starter import FINGERPRINT, FOCUS, PROCESSED, df

print(f"Fingerprint: {FINGERPRINT}   Tickets: {len(df)}\n")

# 1. one row of counts per ticket
rows = []
for tid, p in PROCESSED.items():
    rows.append({
        "Ticket_ID": tid,
        "Sentences": len(p["sentences"]),
        "Tokens": len(p["tokens"]),
        "Punct": len(p["punct"]),
        "Stopwords": len(p["stops"]),
        "Unique": len(set(p["tokens"])),
        "Final": len(p["final"]),
    })
table = pd.DataFrame(rows)

# TOTAL row for the count-based columns
total = table.drop(columns="Ticket_ID").sum()
total["Ticket_ID"] = "TOTAL"
table = pd.concat([table, total.to_frame().T], ignore_index=True)
print("=== Preprocessing table ===")
print(table.to_string(index=False))
print("(Unique in the TOTAL row is a sum of per-ticket values; "
      f"unique tokens across all tickets = {len({t for p in PROCESSED.values() for t in p['tokens']})})")

# 2. details for one selected ticket (the first focus ticket of this roll number)
tid = FOCUS[0]
p = PROCESSED[tid]
print(f"\n=== Selected ticket {tid} ===")
print("Text       :", df.loc[df.Ticket_ID == tid, "Ticket_Text"].item())
print("Tokens     :", p["tokens"])
print("Punctuation:", p["punct"])
print("Stopwords  :", p["stops"])
print("Final      :", p["final"])

# Observe: final tokens that are not real words
from nltk.corpus import wordnet as wn

odd = sorted({t for p in PROCESSED.values() for t in p["final"] if not wn.synsets(t)})
print("\n=== Observe: final tokens not found in WordNet ===")
print(odd)
print("  n't and wo come from word_tokenize splitting contractions: didn't -> did + n't,")
print("  won't -> wo + n't. 'did'/'is' are stopwords and get removed, but n't and wo are not")
print("  in the stopword list, so these fragments survive into the final tokens.")
print("  '//lms.thapar.edu/help' is what remains of the URL after 'https' and ':' are split off.")
print("  3.12, login, matlab, vpn and re-installing are real tokens, just not dictionary words.")
