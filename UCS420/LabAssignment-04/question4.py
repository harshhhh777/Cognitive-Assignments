import os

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

# add a keyword to the "how to reset password" entry
idx = 1
print("Entry  :", df.loc[idx, "question"])
print("Before :", df.loc[idx, "keywords"])

new_keyword = input("Enter a new keyword: ").strip().lower()
if new_keyword and new_keyword not in df.loc[idx, "keywords"].split():
    df.loc[idx, "keywords"] += " " + new_keyword
print("After  :", df.loc[idx, "keywords"])

path = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"{ROLL_NO}_faq_data.csv")
df.to_csv(path, index=False)
print(f"\nSaved updated knowledge base to {ROLL_NO}_faq_data.csv")
