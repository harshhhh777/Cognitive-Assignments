import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

texts = [
    "The new phone has an amazing camera and the battery lasts all day.",
    "The laptop battery drains fast and the keyboard feels cheap.",
    "Great headphones with deep bass, the sound quality is amazing for the price.",
]

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

# 1. Bag of Words
cv = CountVectorizer(stop_words="english")
bow = cv.fit_transform(texts)
print("=== 1. Bag of Words ===")
print(pd.DataFrame(bow.toarray(), columns=cv.get_feature_names_out(), index=["Text 1", "Text 2", "Text 3"]))

# 2. TF-IDF
tfidf = TfidfVectorizer(stop_words="english")
scores = tfidf.fit_transform(texts)
df = pd.DataFrame(scores.toarray(), columns=tfidf.get_feature_names_out(),
                  index=["Text 1", "Text 2", "Text 3"]).round(3)
print("\n=== 2. TF-IDF ===")
print(df)

# 3. top 3 keywords per text
print("\n=== 3. Top 3 TF-IDF keywords ===")
for i, row in df.iterrows():
    top = row.sort_values(ascending=False).head(3)
    print(f"  {i}: " + ", ".join(f"{w} ({s})" for w, s in top.items()))

print("\nWords that appear in only one text (like 'camera', 'drains', 'bass') get the highest TF-IDF,")
print("so they describe what each review is really about. Shared words such as 'battery' and")
print("'amazing' get lower scores because they appear in more than one text.")
