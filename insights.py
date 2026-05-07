"""
insights.py - AI Insight Generator & Chat Summary for ChatInsight AI
Fixes: name repetition, grammar, edge cases, generic summaries.
"""

import random


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _pick(*options):
    return random.choice(options)

def _fmt_pct(val) -> str:
    try:
        return f"{float(val):.1f}%"
    except (TypeError, ValueError):
        return "0.0%"

def _safe_str(val, fallback="N/A") -> str:
    if val is None:
        return fallback
    s = "".join(c for c in str(val) if ord(c) < 256).strip()
    return s if s else fallback

def _volume_label(n: int) -> str:
    if n > 5000: return "highly active"
    if n > 1000: return "moderately active"
    if n > 200:  return "lightly active"
    return "small"

def _tone_label(pos: float, neg: float) -> str:
    if pos > 65:  return "predominantly positive and upbeat"
    if pos > 45:  return "generally warm and friendly"
    if neg > 35:  return "notably tense, with frequent friction"
    if neg > 20:  return "mixed, with both positive moments and friction"
    return "mostly neutral and matter-of-fact"

def _period_label(h: int) -> str:
    try:
        h = int(h)
    except (TypeError, ValueError):
        return "afternoon"
    if h < 6 or h >= 21: return "late night"
    if h < 12:           return "morning"
    if h < 17:           return "afternoon"
    return "evening"


# ─────────────────────────────────────────────────────────────────────────────
# 1. INSIGHT CARDS
# ─────────────────────────────────────────────────────────────────────────────

def generate_insights(stats: dict, sentiment: dict, behavioral: dict) -> list:
    insights     = []
    dynamics     = behavioral.get("dynamics", {}) or {}
    engagement   = behavioral.get("engagement", {}) or {}
    health       = behavioral.get("health", {}) or {}
    ghosting     = behavioral.get("ghosting", {}) or {}
    total_msgs   = max(stats.get("total_messages", 1), 1)
    mpu          = stats.get("messages_per_user", {}) or {}
    most_active  = stats.get("most_active_user") or "A participant"
    unique_users = stats.get("unique_users", 1)

    # 1. Conversation Champion
    active_pct = round(mpu.get(most_active, 0) / total_msgs * 100, 1)
    if unique_users == 1:
        body = (
            f"{most_active} is the sole author of this export with {total_msgs:,} messages. "
            "This appears to be a personal notes or broadcast-style chat."
        )
    else:
        body = (
            f"{most_active} contributed {_fmt_pct(active_pct)} of all messages, "
            "making them the most active voice in this conversation. "
            + _pick(
                "Their energy clearly drives the group forward.",
                "They are the heartbeat of this chat.",
                "Such consistent contribution reflects strong social engagement.",
            )
        )
    insights.append({"icon": "trophy", "title": "Conversation Champion", "body": body, "tag": "Activity"})

    # 2. Floor Holder
    dominant = dynamics.get("dominant_speaker")
    floor_h  = dynamics.get("floor_holding", {}) or {}
    if dominant and floor_h.get(dominant) and unique_users > 1:
        avg_streak = floor_h[dominant]
        insights.append({
            "icon": "mic", "title": "Floor Holder",
            "body": (
                f"{dominant} typically sends {avg_streak:.1f} messages in a row before "
                "anyone else responds. "
                + _pick(
                    "This suggests they prefer to finish a thought completely before pausing.",
                    "They are likely the natural storyteller of the group.",
                    "Consecutive bursts often signal high enthusiasm or a detailed style.",
                )
            ),
            "tag": "Dynamics",
        })

    # 3. Strongest Bond
    top_pairs = dynamics.get("top_pairs", []) or []
    if top_pairs and unique_users > 1:
        p = top_pairs[0]
        insights.append({
            "icon": "handshake", "title": "Strongest Bond",
            "body": (
                f"{p['from']} replies to {p['to']} most frequently — "
                f"{p['count']} direct exchanges recorded. "
                + _pick(
                    "This pair has the strongest back-and-forth dynamic in the group.",
                    "Their frequent exchanges suggest a close rapport or shared interest.",
                    "They form the conversational backbone of this chat.",
                )
            ),
            "tag": "Dynamics",
        })

    # 4. Emotional Tone
    pos = float(sentiment.get("Positive", 0))
    neg = float(sentiment.get("Negative", 0))
    neu = float(sentiment.get("Neutral",  0))
    if pos > 60:
        sent_body = _pick(
            f"With {_fmt_pct(pos)} positive messages, this chat radiates warmth and enthusiasm.",
            f"A {_fmt_pct(pos)} positive message rate suggests this group genuinely enjoys chatting.",
        )
        sent_tag = "Positive Vibes"
    elif neg > 30:
        sent_body = (
            f"{_fmt_pct(neg)} of messages lean negative. "
            + _pick(
                "This may reflect a stressful period or recurring friction between members.",
                "The group could be navigating difficult topics or a challenging shared situation.",
            )
        )
        sent_tag = "High Tension"
    else:
        sent_body = (
            f"The tone is balanced: {_fmt_pct(pos)} positive, "
            f"{_fmt_pct(neg)} negative, {_fmt_pct(neu)} neutral. "
            + _pick(
                "This is typical of groups that mix casual chat with practical discussion.",
                "Neither strongly positive nor negative — a measured, even-keeled communication style.",
            )
        )
        sent_tag = "Balanced"
    insights.append({"icon": "chat", "title": "Emotional Tone", "body": sent_body, "tag": sent_tag})

    # 5. Most Engaged User
    if engagement:
        top_user  = list(engagement.keys())[0]
        top_score = engagement[top_user]
        # Use "they" if this is the same person already introduced above
        pronoun = "They" if top_user == most_active else top_user
        insights.append({
            "icon": "bolt", "title": "Most Engaged User",
            "body": (
                f"{top_user} leads the Engagement Index with {top_score['score']}/100. "
                f"{pronoun} scored {top_score['volume']}/40 on volume, "
                f"{top_score['speed']}/30 on response speed, "
                f"and {top_score['init']}/30 on initiation. "
                + _pick(
                    "Across all dimensions, a genuinely engaged communicator.",
                    "Consistently high on every metric — the social glue of this group.",
                )
            ),
            "tag": "Engagement",
        })

    # 6. Conversation Starter
    init_counts = dynamics.get("initiation_count", {}) or {}
    if init_counts and unique_users > 1:
        top_init = max(init_counts, key=init_counts.get)
        init_n   = init_counts[top_init]
        if init_n > 0:
            insights.append({
                "icon": "rocket", "title": "Conversation Starter",
                "body": (
                    f"{top_init} kicked off {init_n} conversation "
                    f"thread{'s' if init_n != 1 else ''} — "
                    "more than anyone else in this chat. "
                    + _pick(
                        "Breaking the silence takes initiative, and they do it consistently.",
                        "Starting conversations is a form of social leadership — they have it naturally.",
                        "Without their prompts, many of these threads might never have begun.",
                    )
                ),
                "tag": "Dynamics",
            })

    # 7. Conversation Health
    hp    = health.get("health_pct", 50)
    verd  = health.get("verdict", "Fair")
    s_sc  = health.get("sentiment_score", 0)
    b_sc  = health.get("balance_score", 0)
    sp_sc = health.get("speed_score", 0)
    if hp >= 70:
        comment = "A healthy, well-functioning group conversation overall."
    elif hp >= 50:
        comment = "Solid fundamentals with room to improve tone or participation balance."
    else:
        comment = "Some health factors need attention — consider balance and engagement quality."
    insights.append({
        "icon": "heart", "title": "Conversation Health",
        "body": (
            f"The Health Meter scores this chat {hp}/100 — rated '{verd}'. "
            f"Components: sentiment {s_sc}/35, "
            f"participation balance {b_sc}/35, "
            f"response speed {sp_sc}/30. "
            f"{comment}"
        ),
        "tag": "Health",
    })

    # 8. Ghosting
    ghost_rate   = float(ghosting.get("ghost_rate", 0))
    most_ghosted = ghosting.get("most_ghosted")
    if ghost_rate > 0:
        ghost_who = (
            f" {most_ghosted} was left without a reply most often."
            if most_ghosted and unique_users > 1 else ""
        )
        insights.append({
            "icon": "ghost", "title": "Message Ghosting",
            "body": (
                f"Around {_fmt_pct(ghost_rate)} of messages received no reply within "
                f"the expected window.{ghost_who} "
                + _pick(
                    "This can reflect differing schedules, time zones, or disengagement on certain topics.",
                    "Occasional ghosting is normal — but consistent patterns may signal low engagement.",
                )
            ),
            "tag": "Ghosting",
        })

    # 9. Peak Activity
    busiest_hour = stats.get("busiest_hour", 12)
    busiest_day  = stats.get("busiest_day", "Monday")
    try:
        h = int(busiest_hour)
    except (TypeError, ValueError):
        h = 12
    period = _period_label(h)
    insights.append({
        "icon": "clock", "title": "Peak Activity Window",
        "body": (
            f"The group is most active on {busiest_day}s around {h:02d}:00 ({period}). "
            + _pick(
                "Sending important messages at this time will likely get the fastest response.",
                "This is the golden hour for this chat — highest energy, quickest replies.",
                "The group's shared daily rhythm naturally peaks here.",
            )
        ),
        "tag": "Patterns",
    })

    # 10. Vocabulary Signature
    top_words = stats.get("most_common_words", []) or []
    if top_words:
        top3 = ", ".join(f'"{w["word"]}"' for w in top_words[:3])
        insights.append({
            "icon": "text", "title": "Vocabulary Signature",
            "body": (
                f"The most frequent words are {top3}. "
                + _pick(
                    "These recurring terms reveal the dominant themes and interests of the group.",
                    "Word frequency is a fingerprint — these topics clearly matter most here.",
                    "Language patterns like these give a window into what this group thinks about most.",
                )
            ),
            "tag": "Language",
        })

    return insights


# ─────────────────────────────────────────────────────────────────────────────
# 2. CHAT SUMMARY  (no name repetition, context-aware, natural language)
# ─────────────────────────────────────────────────────────────────────────────

def generate_summary(stats: dict, sentiment: dict, behavioral: dict) -> str:
    total_msgs   = stats.get("total_messages", 0)
    unique_users = stats.get("unique_users", 0)
    most_active  = stats.get("most_active_user") or "One participant"
    dr           = stats.get("date_range", {}) or {}
    date_start   = dr.get("start", "an unknown date")
    date_end     = dr.get("end", "an unknown date")
    pos_pct      = float(sentiment.get("Positive", 0))
    neg_pct      = float(sentiment.get("Negative", 0))
    health_pct   = (behavioral.get("health") or {}).get("health_pct", 50)
    health_verd  = (behavioral.get("health") or {}).get("verdict", "Fair")
    dynamics     = behavioral.get("dynamics", {}) or {}
    engagement   = behavioral.get("engagement", {}) or {}
    dominant     = dynamics.get("dominant_speaker")
    init_counts  = dynamics.get("initiation_count", {}) or {}
    eng_users    = list(engagement.keys())
    eng_leader   = eng_users[0] if eng_users else None
    mpu          = stats.get("messages_per_user", {}) or {}
    tone         = _tone_label(pos_pct, neg_pct)
    vol          = _volume_label(total_msgs)

    # Edge: single user
    if unique_users <= 1:
        return (
            f"This is a single-author export spanning {date_start} to {date_end}, "
            f"containing {total_msgs:,} messages. "
            "With only one participant, interaction metrics like response time and engagement "
            f"balance are not applicable. The writing tone is {tone}."
        )

    # Edge: tiny chat
    if total_msgs < 10:
        return (
            f"This chat has only {total_msgs} messages between {unique_users} participants — "
            "too short for meaningful behavioral analysis. "
            f"The tone appears {tone}. Upload a longer conversation for richer insights."
        )

    # S1: overview
    s1 = (
        f"This {vol} chat spans {date_start} to {date_end}, "
        f"with {unique_users} participants exchanging {total_msgs:,} messages."
    )

    # S2: tone + sentiment
    s2 = (
        f"The overall tone is {tone}: "
        f"{_fmt_pct(pos_pct)} of messages are positive "
        f"and {_fmt_pct(neg_pct)} carry a negative sentiment."
    )

    # S3: activity leader
    active_pct = round(mpu.get(most_active, 0) / max(total_msgs, 1) * 100, 1)
    s3 = f"{most_active} is the most active participant, contributing {_fmt_pct(active_pct)} of all messages."

    # S4: dynamics — carefully pick names not already used
    named_so_far = {most_active}
    dynamic_clauses = []

    if dominant and dominant != most_active:
        dynamic_clauses.append(f"{dominant} holds the conversational floor longest on average")
        named_so_far.add(dominant)
    elif dominant == most_active:
        dynamic_clauses.append("they also hold the conversational floor longest")

    if init_counts:
        top_init = max(init_counts, key=init_counts.get)
        init_n   = init_counts[top_init]
        if top_init not in named_so_far:
            dynamic_clauses.append(
                f"{top_init} starts the most threads ({init_n} conversation openings)"
            )
            named_so_far.add(top_init)
        elif top_init == most_active:
            dynamic_clauses.append(f"and also initiates the most threads ({init_n} openings)")

    s4 = ""
    if dynamic_clauses:
        s4 = "In terms of dynamics, " + ", while ".join(dynamic_clauses) + "."

    # S5: engagement leader — avoid repeating names already introduced
    s5 = ""
    if eng_leader:
        eng_score = engagement[eng_leader]["score"]
        if eng_leader not in named_so_far:
            s5 = (
                f"{eng_leader} tops the Engagement Index at {eng_score}/100, "
                "reflecting strong combined scores on volume, response speed, and initiation."
            )
        else:
            s5 = (
                f"On the Engagement Index, that same participant scores {eng_score}/100 — "
                "the highest in the group across all measured dimensions."
            )

    # S6: health verdict
    s6 = (
        f"The Conversation Health Meter rates this chat '{health_verd}' ({health_pct}/100), "
        "accounting for sentiment quality, participation balance, and overall responsiveness."
    )

    return " ".join(p for p in [s1, s2, s3, s4, s5, s6] if p)


# ─────────────────────────────────────────────────────────────────────────────
# 3. BUNDLE
# ─────────────────────────────────────────────────────────────────────────────

def run_insights(stats: dict, sentiment: dict, behavioral: dict) -> dict:
    return {
        "insights": generate_insights(stats, sentiment, behavioral),
        "summary":  generate_summary(stats, sentiment, behavioral),
    }
