import os

import matplotlib.pyplot as plt
from textblob import TextBlob
from wordcloud import WordCloud

reviews = [
    "The food at this restaurant was absolutely delicious and the staff were very friendly.",
    "Delivery was quick and the packaging was neat, really happy with the service.",
    "The app keeps crashing and customer support never replied. Terrible experience.",
    "The hotel room had a bed, a desk and a window facing the road.",
    "Amazing sound quality and the battery life is excellent, totally worth the price.",
]

print(f"{'Polarity':>9} {'Subjectivity':>13}  {'Sentiment':9}  Review")
positive = []
for review in reviews:
    blob = TextBlob(review)
    polarity = blob.sentiment.polarity
    subjectivity = blob.sentiment.subjectivity
    if polarity > 0:
        label = "Positive"
        positive.append(review)
    elif polarity < 0:
        label = "Negative"
    else:
        label = "Neutral"
    print(f"{polarity:9.2f} {subjectivity:13.2f}  {label:9}  {review}")

# word cloud of all positive reviews
cloud = WordCloud(width=800, height=400, background_color="white").generate(" ".join(positive))
plt.figure(figsize=(10, 5))
plt.imshow(cloud, interpolation="bilinear")
plt.axis("off")
plt.title("Positive Reviews")
path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "positive_wordcloud.png")
plt.savefig(path)
plt.show()
print("\nWord cloud saved to positive_wordcloud.png")
