"""
preprocessor.py - WhatsApp chat file parser for ChatInsight AI
Converts raw .txt export into a clean pandas DataFrame.

Supports ALL known WhatsApp export formats:
  - 12h with regular space:        08/12/24, 9:54 pm - User: Msg
  - 12h with narrow no-break space: 08/12/24, 9:54\u202fpm - User: Msg  (newer Android/iOS)
  - 12h uppercase AM/PM:           08/12/24, 9:54 PM - User: Msg
  - 24h format:                    31/12/2024, 23:59 - User: Msg
  - US date order:                 12/31/24, 11:59 PM - User: Msg
  - Brackets format (older):       [31/12/24, 23:59] User: Msg
"""

import re
import pandas as pd


# ── U+202F = NARROW NO-BREAK SPACE — used by newer WhatsApp between time and AM/PM
_NBSP = "\u202f"

# ── Master regex: handles both regular space AND narrow no-break space ────────
# Group 1: date   (d/m/y or m/d/y)
# Group 2: time   (12h with optional \u202f before am/pm, OR 24h)
# Group 3: user
# Group 4: message
PATTERN_MAIN = re.compile(
    r"(\d{1,2}/\d{1,2}/\d{2,4}),\s"          # date + comma + space
    r"(\d{1,2}:\d{2}(?:[\u202f\s][APap][Mm])?)"  # time: 24h OR 12h with any space variant
    r"\s-\s"                                   # separator
    r"([^:]+)"                                 # username (no colon)
    r":\s(.*)"                                 # message
)

# Older bracket format: [dd/mm/yy, HH:MM] User: Message
PATTERN_BRACKET = re.compile(
    r"\[(\d{1,2}/\d{1,2}/\d{2,4}),\s"
    r"(\d{1,2}:\d{2}(?::\d{2})?(?:\s[APap][Mm])?)\]\s"
    r"([^:]+):\s(.*)"
)

# System / notification lines (no "user: message" structure)
SYSTEM_MSG = re.compile(
    r"\d{1,2}/\d{1,2}/\d{2,4},\s[\d:]+[\u202f\s]?[APap]?[Mm]?\s-\s(?![^:]+:)"
)
SYSTEM_BRACKET = re.compile(
    r"\[\d{1,2}/\d{1,2}/\d{2,4},\s[\d:]+.*?\]\s(?![^:]+:)"
)


# ── Datetime format strings to try (most → least specific) ───────────────────
_DT_FORMATS = [
    "%d/%m/%Y, %H:%M",       # 31/12/2024, 23:59
    "%d/%m/%y, %H:%M",       # 31/12/24, 23:59
    "%m/%d/%Y, %H:%M",       # 12/31/2024, 23:59  (US)
    "%m/%d/%y, %H:%M",       # 12/31/24, 23:59    (US)
    "%d/%m/%Y, %I:%M %p",    # 31/12/2024, 9:54 pm
    "%d/%m/%y, %I:%M %p",    # 31/12/24, 9:54 pm
    "%m/%d/%Y, %I:%M %p",    # 12/31/2024, 9:54 PM (US)
    "%m/%d/%y, %I:%M %p",    # 12/31/24, 9:54 PM  (US)
    # bracket formats
    "%d/%m/%Y, %H:%M:%S",
    "%d/%m/%y, %H:%M:%S",
    "%d/%m/%Y, %I:%M:%S %p",
    "%d/%m/%y, %I:%M:%S %p",
]


def _clean_time(time_str: str) -> str:
    """
    Normalise the time string:
    - Replace U+202F (narrow no-break space) with a regular space
    - Uppercase AM/PM for strptime compatibility
    - Strip extra whitespace
    """
    return time_str.replace(_NBSP, " ").strip().upper()


def _try_parse_datetime(date_col: pd.Series, time_col: pd.Series) -> pd.Series:
    """
    Try every known format string against date + time combined.
    Returns a Series of Timestamps (NaT where parsing fails).
    """
    combined = date_col + ", " + time_col

    for fmt in _DT_FORMATS:
        try:
            parsed = pd.to_datetime(combined, format=fmt, errors="raise")
            return parsed          # success — return immediately
        except Exception:
            continue

    # Last resort: pandas inference (slower but handles edge cases)
    return pd.to_datetime(combined, infer_datetime_format=True, errors="coerce")


def parse_chat(filepath: str) -> pd.DataFrame:
    """
    Parse a WhatsApp exported .txt file into a clean DataFrame.

    Columns returned:
        date, time, user, message, datetime,
        only_date, year, month, month_num,
        day_name, hour, minute, period

    Raises ValueError with a human-readable message on failure.
    """
    # ── Read file ─────────────────────────────────────────────────────────────
    try:
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            raw = f.read()
    except OSError as e:
        raise ValueError(f"Cannot read file: {e}")

    # Strip BOM if present (some exports add it)
    raw = raw.lstrip("\ufeff")
    lines = raw.strip().splitlines()

    if not lines:
        raise ValueError("The uploaded file is empty.")

    # ── Detect format (bracket vs standard) ──────────────────────────────────
    use_bracket = any(PATTERN_BRACKET.match(l) for l in lines[:20])
    pattern     = PATTERN_BRACKET if use_bracket else PATTERN_MAIN
    sys_pattern = SYSTEM_BRACKET  if use_bracket else SYSTEM_MSG

    # ── Parse lines ───────────────────────────────────────────────────────────
    records = []
    current = None

    for line in lines:
        m = pattern.match(line)
        if m:
            if current:
                records.append(current)
            date_str, time_str, user, message = m.groups()
            current = {
                "date":    date_str.strip(),
                "time":    _clean_time(time_str),
                "user":    user.strip(),
                "message": message.strip(),
            }
        elif current and not sys_pattern.match(line) and line.strip():
            # Multi-line message continuation
            current["message"] += " " + line.strip()

    if current:
        records.append(current)

    # ── Validate ──────────────────────────────────────────────────────────────
    if not records:
        raise ValueError(
            "Could not parse this chat file.\n"
            "Please make sure you exported it from WhatsApp as a .txt file "
            "(tap ⋮ → More → Export chat → Without media)."
        )

    # ── Build DataFrame ───────────────────────────────────────────────────────
    df = pd.DataFrame(records)

    # Filter out system/notification pseudo-users
    _system_users = {
        "messages and calls are end-to-end encrypted",
        "this message was deleted",
        "you deleted this message",
    }
    df = df[~df["user"].str.lower().isin(_system_users)].copy()

    if df.empty:
        raise ValueError(
            "The file was parsed but contains no real messages — "
            "only system notifications. Please try a different export."
        )

    # ── Parse datetimes ───────────────────────────────────────────────────────
    df["datetime"] = _try_parse_datetime(df["date"], df["time"])
    df.dropna(subset=["datetime"], inplace=True)

    if df.empty:
        raise ValueError(
            "Messages were found but none could be date-stamped. "
            "The date/time format may be unusual — please report this."
        )

    df.sort_values("datetime", inplace=True)
    df.reset_index(drop=True, inplace=True)

    # ── Derived columns ───────────────────────────────────────────────────────
    df["only_date"] = df["datetime"].dt.date
    df["year"]      = df["datetime"].dt.year
    df["month"]     = df["datetime"].dt.month_name()
    df["month_num"] = df["datetime"].dt.month
    df["day_name"]  = df["datetime"].dt.day_name()
    df["hour"]      = df["datetime"].dt.hour
    df["minute"]    = df["datetime"].dt.minute
    df["period"]    = df["hour"].apply(_hour_to_period)

    return df


def _hour_to_period(hour: int) -> str:
    """Map 0-23 hour to a human-readable time-of-day label."""
    if 5 <= hour < 12:
        return "Morning"
    elif 12 <= hour < 17:
        return "Afternoon"
    elif 17 <= hour < 21:
        return "Evening"
    else:
        return "Night"
