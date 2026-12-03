import re

import pandas as pd

ROLL_NO = 1024170035

fixed_entries = [
    {"question": "what is the annual fee", "answer": "The annual fee is Rs 500.",
     "keywords": "fee cost price charge", "category": "billing"},
    {"question": "how to reset password", "answer": "Go to Settings > Reset Password.",
     "keywords": "password reset login", "category": "account"},
    {"question": "what are your working hours", "answer": "We are open 9 AM to 5 PM.",
     "keywords": "hours timing open time", "category": "general"},
    {"question": "how can i pay the fee", "answer": "You can pay via UPI, card, or net banking.",
     "keywords": "pay payment upi fee", "category": "billing"},
]
my_entries = [
    {"question": "is there a late fine for delayed payment",
     "answer": "Yes, a late fine of Rs 100 is added if you pay after the due date.",
     "keywords": "late fine penalty", "category": "billing"},
    {"question": "where is the help desk located",
     "answer": "The help desk is on the ground floor of the admin block.",
     "keywords": "location address desk", "category": "general"},
]
df = pd.DataFrame(fixed_entries + my_entries)


def score(query, df):
    words = set(re.findall(r"[a-z]+", query.lower()))
    results = []
    for i, row in df.iterrows():
        keywords = set(row["keywords"].split())
        matched = words & keywords
        if matched:
            confidence = len(matched) / len(keywords)
            results.append({"question": row["question"], "answer": row["answer"],
                            "matched": " ".join(sorted(matched)), "confidence": round(confidence, 2)})
    return pd.DataFrame(results).sort_values("confidence", ascending=False) if results else pd.DataFrame()


pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

for query in ["what is the fee and how do i pay", "i forgot my login password", "is the canteen open"]:
    print(f"=== Query: {query} ===")
    ranked = score(query, df)
    if ranked.empty:
        print("No matching entry found.\n")
    else:
        print(ranked.to_string(index=False), "\n")
