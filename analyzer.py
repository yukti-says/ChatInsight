"""
analyzer.py - Core analytics engine for ChatInsight AI
Computes all statistics, trends, and advanced insights.
"""

import re
import pandas as pd
from collections import Counter
import emoji


# ── Common English stop words ─────────────────────────────────────────────────
STOP_WORDS = {
    "the","a","an","and","or","but","in","on","at","to","for","of","with",
    "is","it","its","this","that","was","are","be","been","as","i","you",
    "he","she","we","they","me","my","your","our","their","his","her",
    "have","has","had","do","did","will","would","could","should","not",
    "no","so","if","from","by","up","out","about","than","more","what",
    "just","like","get","got","one","can","all","ok","okay","yeah","yes",
    "https","http","www","media","omitted","null","msg","message","will",
    "lol","haha","hahaha","ha","hmm","oh","ah","yeah","yep","hey","hi",
}


# ── Basic Stats ───────────────────────────────────────────────────────────────

def total_messages(df: pd.DataFrame) -> int:
    return len(df)


def total_words(df: pd.DataFrame) -> int:
    return df["message"].apply(lambda x: len(str(x).split())).sum()


def media_count(df: pd.DataFrame) -> int:
    return df["message"].str.contains("<media omitted>", case=False, na=False).sum()


def link_count(df: pd.DataFrame) -> int:
    url_pattern = re.compile(r"https?://\S+")
    return df["message"].apply(lambda x: len(url_pattern.findall(str(x)))).sum()


def deleted_messages(df: pd.DataFrame) -> int:
    return df["message"].str.contains(
        "this message was deleted|you deleted this message", case=False, na=False
    ).sum()


# ── User Activity ─────────────────────────────────────────────────────────────

def messages_per_user(df: pd.DataFrame) -> dict:
    """Return {user: count} sorted descending."""
    return df["user"].value_counts().to_dict()


def words_per_user(df: pd.DataFrame) -> dict:
    """Return average words per message per user."""
    df = df.copy()
    df["word_count"] = df["message"].apply(lambda x: len(str(x).split()))
    return df.groupby("user")["word_count"].mean().round(1).to_dict()


# ── Timeline ──────────────────────────────────────────────────────────────────

def daily_timeline(df: pd.DataFrame) -> dict:
    """Message count per calendar date."""
    timeline = (
        df.groupby("only_date")["message"].count().reset_index()
    )
    return {
        "labels": [str(d) for d in timeline["only_date"].tolist()],
        "data":   timeline["message"].tolist(),
    }


def monthly_timeline(df: pd.DataFrame) -> dict:
    """Message count per month."""
    df = df.copy()
    df["month_year"] = df["datetime"].dt.strftime("%b %Y")
    mt = df.groupby("month_year")["message"].count().reset_index()
    # Sort chronologically
    mt["sort_key"] = pd.to_datetime(mt["month_year"], format="%b %Y")
    mt = mt.sort_values("sort_key")
    return {
        "labels": mt["month_year"].tolist(),
        "data":   mt["message"].tolist(),
    }


def activity_heatmap(df: pd.DataFrame) -> dict:
    """
    Message counts by day-of-week and hour for heatmap.
    Returns { days: [...], hours: [...], matrix: [[count,...]] }
    """
    days  = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
    hours = list(range(24))
    pivot = (
        df.groupby(["day_name","hour"])["message"]
        .count()
        .unstack(fill_value=0)
    )
    matrix = []
    for day in days:
        row = []
        for h in hours:
            row.append(int(pivot.loc[day, h]) if day in pivot.index and h in pivot.columns else 0)
        matrix.append(row)
    return {"days": days, "hours": hours, "matrix": matrix}


def hourly_activity(df: pd.DataFrame) -> dict:
    """Message count by hour of day."""
    counts = df.groupby("hour")["message"].count()
    return {
        "labels": list(range(24)),
        "data":   [int(counts.get(h, 0)) for h in range(24)],
    }


# ── Word Analysis ─────────────────────────────────────────────────────────────

def most_common_words(df: pd.DataFrame, top_n: int = 20) -> list:
    """
    Return top N most frequent words excluding stop words and media.
    Result: [{'word': str, 'count': int}, ...]
    """
    words = []
    for msg in df["message"]:
        msg = str(msg).lower()
        if "<media omitted>" in msg:
            continue
        tokens = re.findall(r"\b[a-z]{3,}\b", msg)
        words.extend([w for w in tokens if w not in STOP_WORDS])

    counter = Counter(words)
    return [{"word": w, "count": c} for w, c in counter.most_common(top_n)]


# ── Emoji Analysis ────────────────────────────────────────────────────────────

def emoji_analysis(df: pd.DataFrame, top_n: int = 15) -> list:
    """
    Extract and count emojis across all messages.
    Result: [{'emoji': str, 'count': int}, ...]
    """
    all_emojis = []
    for msg in df["message"]:
        all_emojis.extend(
            [ch for ch in str(msg) if ch in emoji.EMOJI_DATA]
        )
    counter = Counter(all_emojis)
    return [{"emoji": e, "count": c} for e, c in counter.most_common(top_n)]


# ── Response Time Analysis ────────────────────────────────────────────────────

def response_time_analysis(df: pd.DataFrame) -> dict:
    """
    Calculate average response time per user in minutes.
    A 'response' is a message from a different user within 60 minutes.
    """
    df = df.copy().sort_values("datetime")
    response_times = {user: [] for user in df["user"].unique()}

    for i in range(1, len(df)):
        prev = df.iloc[i - 1]
        curr = df.iloc[i]
        if curr["user"] != prev["user"]:
            gap = (curr["datetime"] - prev["datetime"]).total_seconds() / 60
            if 0 < gap <= 60:  # Ignore gaps > 1 hour (conversation breaks)
                response_times[curr["user"]].append(gap)

    avg_times = {}
    for user, times in response_times.items():
        if times:
            avg_times[user] = round(sum(times) / len(times), 1)

    # Sort by fastest responder
    avg_times = dict(sorted(avg_times.items(), key=lambda x: x[1]))
    return avg_times


# ── Full Analysis Bundle ──────────────────────────────────────────────────────

def run_full_analysis(df: pd.DataFrame) -> dict:
    """
    Run all analytics and return a single results dictionary.
    Called once after upload; results cached in Flask session.
    """
    return {
        "total_messages":   total_messages(df),
        "total_words":      int(total_words(df)),
        "media_count":      int(media_count(df)),
        "link_count":       int(link_count(df)),
        "deleted_count":    int(deleted_messages(df)),
        "unique_users":     df["user"].nunique(),
        "date_range": {
            "start": str(df["only_date"].min()),
            "end":   str(df["only_date"].max()),
        },
        "messages_per_user":  messages_per_user(df),
        "words_per_user":     words_per_user(df),
        "daily_timeline":     daily_timeline(df),
        "monthly_timeline":   monthly_timeline(df),
        "hourly_activity":    hourly_activity(df),
        "most_common_words":  most_common_words(df),
        "emoji_analysis":     emoji_analysis(df),
        "response_times":     response_time_analysis(df),
        "period_activity":    df["period"].value_counts().to_dict(),
        "day_activity":       df["day_name"].value_counts().to_dict(),
        "busiest_day":        df["day_name"].value_counts().idxmax(),
        "busiest_hour":       int(df["hour"].value_counts().idxmax()),
        "most_active_user":   df["user"].value_counts().idxmax(),
    }
