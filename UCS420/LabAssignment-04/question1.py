import pandas as pd

ROLL_NO = 1024170035
CATEGORIES = ["billing", "account", "general"]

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

# last two digits of roll number -> 3, 5
digits = [int(d) for d in str(ROLL_NO)[-2:]]
for d in digits:
    print(f"digit {d} -> category[{d} % 3] = {CATEGORIES[d % 3]}")

# digit 3 -> billing, digit 5 -> general
my_entries = [
    {"question": "is there a late fine for delayed payment",
     "answer": "Yes, a late fine of Rs 100 is added if you pay after the due date.",
     "keywords": "late fine penalty", "category": CATEGORIES[digits[0] % 3]},
    {"question": "where is the help desk located",
     "answer": "The help desk is on the ground floor of the admin block.",
     "keywords": "location address desk", "category": CATEGORIES[digits[1] % 3]},
]

df = pd.DataFrame(fixed_entries + my_entries)

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", None)
print("\n=== Knowledge Base ===")
print(df)
