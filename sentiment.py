"""
sentiment.py - Sentiment analysis for ChatInsight AI
Uses VADER (better for social media / chat text) with TextBlob fallback.
"""

import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# Initialize VADER once (expensive to re-instantiate)
_vader = SentimentIntensityAnalyzer()


def classify_sentiment(text: str) -> str:
    """
    Classify a single message as Positive, Negative, or Neutral.
    Uses VADER compound score:
      >= 0.05  → Positive
      <= -0.05 → Negative
      else     → Neutral
    """
    if not isinstance(text, str) or not text.strip():
        return "Neutral"

    # Skip media omission messages
    if "<media omitted>" in text.lower() or text.startswith("http"):
        return "Neutral"

    scores = _vader.polarity_scores(text)
    compound = scores["compound"]

    if compound >= 0.05:
        return "Positive"
    elif compound <= -0.05:
        return "Negative"
    else:
        return "Neutral"


def get_compound_score(text: str) -> float:
    """Return the raw VADER compound score for a message."""
    if not isinstance(text, str) or not text.strip():
        return 0.0
    return _vader.polarity_scores(text)["compound"]


def analyze_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add sentiment columns to the DataFrame.
    Returns df with new columns:
      - sentiment  : Positive / Negative / Neutral
      - compound   : raw VADER score
    """
    df = df.copy()
    df["sentiment"] = df["message"].apply(classify_sentiment)
    df["compound"]  = df["message"].apply(get_compound_score)
    return df


def sentiment_summary(df: pd.DataFrame) -> dict:
    """Return percentage breakdown of sentiments."""
    counts = df["sentiment"].value_counts()
    total  = len(df)
    return {
        "Positive": round(counts.get("Positive", 0) / total * 100, 1),
        "Negative": round(counts.get("Negative", 0) / total * 100, 1),
        "Neutral":  round(counts.get("Neutral",  0) / total * 100, 1),
        "counts":   counts.to_dict(),
    }


def sentiment_interpretation(summary: dict) -> str:
    """Turn a sentiment summary into a short, user-friendly interpretation."""
    positive = summary.get("Positive", 0)
    negative = summary.get("Negative", 0)
    neutral  = summary.get("Neutral", 0)
    total = positive + negative + neutral

    if total <= 0:
        return "No sentiment data available."

    if positive >= 60 and positive >= negative + 15:
        return "Predominantly positive conversation."
    if negative >= 60 and negative >= positive + 15:
        return "Predominantly negative conversation."
    if neutral >= 60 and neutral >= positive + 10 and neutral >= negative + 10:
        return "Mostly neutral and informational."
    if abs(positive - negative) <= 10:
        return "Balanced sentiment with mixed tones."
    if positive > negative:
        return "Generally positive overall."
    return "Generally negative overall."


def sentiment_over_time(df: pd.DataFrame) -> dict:
    """
    Return monthly average compound scores per user for trend charting.
    Output format:
      { labels: [...months], datasets: [{label: user, data: [scores]}] }
    """
    df = df.copy()
    df["month_label"] = df["datetime"].dt.strftime("%b %Y")
    monthly = (
        df.groupby(["month_label", "user"])["compound"]
        .mean()
        .reset_index()
    )

    labels = sorted(monthly["month_label"].unique(),
                    key=lambda x: pd.to_datetime(x, format="%b %Y"))
    users  = df["user"].value_counts().head(5).index.tolist()

    datasets = []
    for user in users:
        user_data = monthly[monthly["user"] == user].set_index("month_label")
        data = [round(user_data.loc[m, "compound"], 3) if m in user_data.index else 0
                for m in labels]
        datasets.append({"label": user, "data": data})

    return {"labels": labels, "datasets": datasets}
