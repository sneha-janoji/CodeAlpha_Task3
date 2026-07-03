import pandas as pd
from textblob import TextBlob
import matplotlib.pyplot as plt
import os

# Create charts folder
if not os.path.exists("charts"):
    os.makedirs("charts")

# Read dataset
df = pd.read_csv("reviews.csv")

# Function to classify sentiment
def get_sentiment(text):
    polarity = TextBlob(str(text)).sentiment.polarity

    if polarity > 0:
        return "Positive"
    elif polarity < 0:
        return "Negative"
    else:
        return "Neutral"

# Apply sentiment analysis
df["Sentiment"] = df["Review"].apply(get_sentiment)

# Save results
df.to_csv("sentiment_results.csv", index=False)

# Display first few rows
print("\nFirst 5 Reviews:")
print(df.head())

# Count sentiments
sentiment_counts = df["Sentiment"].value_counts()

print("\nSentiment Summary:")
print(sentiment_counts)

# -----------------------
# Bar Chart
# -----------------------
plt.figure(figsize=(6,4))
sentiment_counts.plot(kind="bar")
plt.title("Sentiment Analysis")
plt.xlabel("Sentiment")
plt.ylabel("Number of Reviews")
plt.tight_layout()
plt.savefig("charts/sentiment_bar_chart.png")
plt.close()

# -----------------------
# Pie Chart
# -----------------------
plt.figure(figsize=(6,6))
sentiment_counts.plot(
    kind="pie",
    autopct="%1.1f%%",
    startangle=90
)
plt.ylabel("")
plt.title("Sentiment Distribution")
plt.tight_layout()
plt.savefig("charts/sentiment_pie_chart.png")
plt.close()

print("\n=================================")
print("Sentiment Analysis Completed!")
print("Results saved as sentiment_results.csv")
print("Charts saved inside 'charts' folder.")
print("=================================")