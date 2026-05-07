"""
behavior.py - Advanced Behavioral Intelligence Engine for ChatInsight AI
Adds: conversation dynamics, engagement scores, health meter, ghosting detection.
All functions accept the preprocessed DataFrame (with 'datetime','user','message' columns).
"""

import math
import pandas as pd
from collections import defaultdict


# ─────────────────────────────────────────────────────────────────────────────
# 1. CONVERSATION DYNAMICS ENGINE
# ─────────────────────────────────────────────────────────────────────────────

def conversation_dynamics(df: pd.DataFrame) -> dict:
    """
    Analyse who replies to whom and how frequently.

    Returns:
        reply_matrix   : {sender: {recipient: count}}  — who replies to whom
        top_pairs      : [{"from": A, "to": B, "count": N}, ...]  top-10 pairs
        dominant_speaker: user who holds the floor longest on average
        initiation_count: {user: N}  — how many conversation threads each user starts
        floor_holding   : {user: avg_consecutive_messages}
    """
    df = df.copy().sort_values("datetime").reset_index(drop=True)
    users = df["user"].unique().tolist()

    # ── Reply matrix ──────────────────────────────────────────────────────────
    # A "reply" = next message is from a different user within 30 min
    reply_matrix = defaultdict(lambda: defaultdict(int))
    for i in range(1, len(df)):
        prev_user = df.at[i - 1, "user"]
        curr_user = df.at[i, "user"]
        gap_min   = (df.at[i, "datetime"] - df.at[i - 1, "datetime"]).total_seconds() / 60
        if curr_user != prev_user and gap_min <= 30:
            reply_matrix[curr_user][prev_user] += 1

    # Convert to plain dict
    reply_matrix = {u: dict(v) for u, v in reply_matrix.items()}

    # ── Top reply pairs ───────────────────────────────────────────────────────
    pairs = []
    for sender, targets in reply_matrix.items():
        for recipient, count in targets.items():
            pairs.append({"from": sender, "to": recipient, "count": count})
    pairs.sort(key=lambda x: x["count"], reverse=True)

    # ── Conversation initiation ───────────────────────────────────────────────
    # A new conversation starts when gap > 60 min from the previous message
    init_counts = defaultdict(int)
    init_counts[df.at[0, "user"]] += 1          # first message always initiates
    for i in range(1, len(df)):
        gap_min = (df.at[i, "datetime"] - df.at[i - 1, "datetime"]).total_seconds() / 60
        if gap_min > 60:
            init_counts[df.at[i, "user"]] += 1
    init_counts = dict(init_counts)

    # ── Floor holding (avg consecutive messages per user) ────────────────────
    streaks = defaultdict(list)
    streak_user  = df.at[0, "user"]
    streak_count = 1
    for i in range(1, len(df)):
        if df.at[i, "user"] == streak_user:
            streak_count += 1
        else:
            streaks[streak_user].append(streak_count)
            streak_user  = df.at[i, "user"]
            streak_count = 1
    streaks[streak_user].append(streak_count)

    floor_holding = {
        u: round(sum(s) / len(s), 2)
        for u, s in streaks.items() if s
    }

    dominant_speaker = max(floor_holding, key=floor_holding.get) if floor_holding else None

    return {
        "reply_matrix":    reply_matrix,
        "top_pairs":       pairs[:10],
        "dominant_speaker": dominant_speaker,
        "initiation_count": init_counts,
        "floor_holding":    floor_holding,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 2. ENGAGEMENT SCORE SYSTEM
# ─────────────────────────────────────────────────────────────────────────────

def engagement_scores(df: pd.DataFrame, dynamics: dict) -> dict:
    """
    Score each user 0-100 based on:
      - Message volume    (40 pts)
      - Response speed    (30 pts) — faster = higher
      - Conversation init (30 pts)

    Returns: {user: {"score": int, "volume": float, "speed": float, "init": float}}
    """
    users = df["user"].unique().tolist()
    n     = len(users)
    if n == 0:
        return {}

    # ── Volume sub-score ──────────────────────────────────────────────────────
    msg_counts = df["user"].value_counts().to_dict()
    max_msgs   = max(msg_counts.values()) if msg_counts else 1
    volume_scores = {u: msg_counts.get(u, 0) / max_msgs for u in users}

    # ── Speed sub-score  (lower response time → higher score) ─────────────────
    # Recompute raw response times per user
    df_s = df.copy().sort_values("datetime")
    raw_times = defaultdict(list)
    for i in range(1, len(df_s)):
        prev = df_s.iloc[i - 1]
        curr = df_s.iloc[i]
        if curr["user"] != prev["user"]:
            gap = (curr["datetime"] - prev["datetime"]).total_seconds() / 60
            if 0 < gap <= 60:
                raw_times[curr["user"]].append(gap)

    avg_times = {u: (sum(t) / len(t)) for u, t in raw_times.items() if t}
    if avg_times:
        slowest = max(avg_times.values())
        # Invert: slow → 0, fast → 1
        speed_scores = {u: 1 - (avg_times.get(u, slowest) / slowest) for u in users}
    else:
        speed_scores = {u: 0.5 for u in users}

    # ── Initiation sub-score ──────────────────────────────────────────────────
    init_counts = dynamics.get("initiation_count", {})
    max_init    = max(init_counts.values()) if init_counts else 1
    init_scores = {u: init_counts.get(u, 0) / max_init for u in users}

    # ── Combine weighted score ────────────────────────────────────────────────
    results = {}
    for u in users:
        raw = (
            volume_scores.get(u, 0) * 40 +
            speed_scores.get(u, 0)  * 30 +
            init_scores.get(u, 0)   * 30
        )
        results[u] = {
            "score":  round(raw),
            "volume": round(volume_scores.get(u, 0) * 40, 1),
            "speed":  round(speed_scores.get(u, 0) * 30, 1),
            "init":   round(init_scores.get(u, 0) * 30, 1),
        }

    # Sort by score descending
    results = dict(sorted(results.items(), key=lambda x: x[1]["score"], reverse=True))
    return results


# ─────────────────────────────────────────────────────────────────────────────
# 3. CONVERSATION HEALTH METER
# ─────────────────────────────────────────────────────────────────────────────

def conversation_health(df: pd.DataFrame, sentiment_data: dict, dynamics: dict) -> dict:
    """
    Compute an overall Conversation Health percentage from:
      - Sentiment positivity  (35 pts)
      - Participation balance (35 pts) — Gini-like equity measure
      - Response speed        (30 pts) — collective avg response time

    Returns: {
        "health_pct": int,
        "sentiment_score": float,
        "balance_score": float,
        "speed_score": float,
        "verdict": str,
        "color": str
    }
    """
    # ── Sentiment sub-score ───────────────────────────────────────────────────
    pos_pct = sentiment_data.get("Positive", 0)
    neg_pct = sentiment_data.get("Negative", 0)
    # Net positivity clamped to [0,1]
    sentiment_score = max(0.0, min(1.0, (pos_pct - neg_pct * 0.5) / 100))

    # ── Participation balance ─────────────────────────────────────────────────
    # Perfect balance → 1.0, one person dominates → ~0
    msg_counts = list(df["user"].value_counts().values)
    total      = sum(msg_counts)
    n          = len(msg_counts)
    if n <= 1 or total == 0:
        balance_score = 1.0
    else:
        # Compute Gini coefficient then invert
        shares = sorted([c / total for c in msg_counts])
        gini_sum = sum(
            (2 * (i + 1) - n - 1) * shares[i]
            for i in range(n)
        )
        gini = gini_sum / (n * sum(shares)) if sum(shares) else 0
        balance_score = max(0.0, 1.0 - abs(gini))

    # ── Speed sub-score ───────────────────────────────────────────────────────
    df_s = df.copy().sort_values("datetime")
    all_gaps = []
    for i in range(1, len(df_s)):
        prev = df_s.iloc[i - 1]
        curr = df_s.iloc[i]
        if curr["user"] != prev["user"]:
            gap = (curr["datetime"] - prev["datetime"]).total_seconds() / 60
            if 0 < gap <= 60:
                all_gaps.append(gap)

    if all_gaps:
        avg_gap = sum(all_gaps) / len(all_gaps)
        # < 2 min → 1.0,  > 30 min → 0.0
        speed_score = max(0.0, 1.0 - (avg_gap / 30))
    else:
        speed_score = 0.5

    # ── Combine ───────────────────────────────────────────────────────────────
    health_raw = (
        sentiment_score * 35 +
        balance_score   * 35 +
        speed_score     * 30
    )
    health_pct = round(health_raw)

    if health_pct >= 75:
        verdict = "Excellent"
        color   = "#10b981"   # green
    elif health_pct >= 55:
        verdict = "Good"
        color   = "#00bcbc"   # teal
    elif health_pct >= 35:
        verdict = "Fair"
        color   = "#f59e0b"   # amber
    else:
        verdict = "Needs Attention"
        color   = "#ef4444"   # red

    return {
        "health_pct":      health_pct,
        "sentiment_score": round(sentiment_score * 35, 1),
        "balance_score":   round(balance_score   * 35, 1),
        "speed_score":     round(speed_score     * 30, 1),
        "verdict":         verdict,
        "color":           color,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 4. GHOSTING / IGNORED MESSAGE DETECTION
# ─────────────────────────────────────────────────────────────────────────────

def ghosting_detection(df: pd.DataFrame, threshold_min: int = 120) -> dict:
    """
    Detect messages that received no reply within `threshold_min` minutes.
    A "ghost" event = message sent, next message is from the SAME user
    after > threshold_min, OR chat ends with no reply.

    Returns:
        ghost_counts   : {user: N}  — how many times each user was ghosted
        ghost_events   : [{"user": str, "message": str, "datetime": str}, ...]
        most_ghosted   : user who was ignored most
        ghost_rate     : overall percentage of messages left unanswered
    """
    df = df.copy().sort_values("datetime").reset_index(drop=True)
    ghost_counts  = defaultdict(int)
    ghost_events  = []

    for i in range(len(df) - 1):
        curr = df.iloc[i]
        nxt  = df.iloc[i + 1]
        gap  = (nxt["datetime"] - curr["datetime"]).total_seconds() / 60

        # Ghosted if the same user sends another message after a long pause
        if nxt["user"] == curr["user"] and gap > threshold_min:
            ghost_counts[curr["user"]] += 1
            ghost_events.append({
                "user":     curr["user"],
                "message":  str(curr["message"])[:60] + ("…" if len(str(curr["message"])) > 60 else ""),
                "datetime": str(curr["datetime"]),
            })

    # The final message cannot be classified as ghosted without a following reply.
    ghost_counts = dict(ghost_counts)
    most_ghosted = max(ghost_counts, key=ghost_counts.get) if ghost_counts else None
    total_msgs   = len(df)
    total_ghosts = sum(ghost_counts.values())
    ghost_rate   = round(total_ghosts / total_msgs * 100, 1) if total_msgs else 0

    return {
        "ghost_counts": ghost_counts,
        "ghost_events": ghost_events[:20],   # cap for session storage
        "most_ghosted": most_ghosted,
        "ghost_rate":   ghost_rate,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 5. COMBINED BEHAVIORAL BUNDLE
# ─────────────────────────────────────────────────────────────────────────────

def run_behavioral_analysis(df: pd.DataFrame, sentiment_data: dict) -> dict:
    """
    Master function: runs all behavioral modules and returns a unified dict.
    Call this after run_full_analysis() in app.py.
    """
    dynamics    = conversation_dynamics(df)
    engagement  = engagement_scores(df, dynamics)
    health      = conversation_health(df, sentiment_data, dynamics)
    ghosting    = ghosting_detection(df)

    return {
        "dynamics":   dynamics,
        "engagement": engagement,
        "health":     health,
        "ghosting":   ghosting,
    }
