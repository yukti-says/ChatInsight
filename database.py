"""
database.py - SQLite database management for ChatInsight AI
Handles user authentication and session storage.
"""

import sqlite3
import hashlib
import os

DB_PATH = os.path.join(os.path.dirname(__file__), "chatinsight.db")


def get_connection():
    """Return a database connection with row_factory for dict-like access."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Initialize database tables if they don't already exist."""
    conn = get_connection()
    cursor = conn.cursor()

    # Users table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id       INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT    UNIQUE NOT NULL,
            email    TEXT    UNIQUE NOT NULL,
            password TEXT    NOT NULL,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # Upload history table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS uploads (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id     INTEGER NOT NULL,
            filename    TEXT    NOT NULL,
            upload_time DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users(id)
        )
    """)

    conn.commit()
    conn.close()


def hash_password(password: str) -> str:
    """Return SHA-256 hash of a password."""
    return hashlib.sha256(password.encode()).hexdigest()


def create_user(username: str, email: str, password: str) -> dict:
    """
    Insert a new user into the database.
    Returns {'success': True} or {'success': False, 'error': msg}.
    """
    conn = get_connection()
    try:
        conn.execute(
            "INSERT INTO users (username, email, password) VALUES (?, ?, ?)",
            (username.strip(), email.strip().lower(), hash_password(password)),
        )
        conn.commit()
        return {"success": True}
    except sqlite3.IntegrityError as e:
        if "username" in str(e):
            return {"success": False, "error": "Username already taken."}
        if "email" in str(e):
            return {"success": False, "error": "Email already registered."}
        return {"success": False, "error": "Registration failed."}
    finally:
        conn.close()


def validate_user(username: str, password: str):
    """
    Validate login credentials.
    Returns user row dict on success, None on failure.
    """
    conn = get_connection()
    row = conn.execute(
        "SELECT * FROM users WHERE username = ? AND password = ?",
        (username.strip(), hash_password(password)),
    ).fetchone()
    conn.close()
    return dict(row) if row else None


def log_upload(user_id: int, filename: str):
    """Record a file upload event."""
    conn = get_connection()
    conn.execute(
        "INSERT INTO uploads (user_id, filename) VALUES (?, ?)",
        (user_id, filename),
    )
    conn.commit()
    conn.close()


def get_user_uploads(user_id: int) -> list:
    """Return list of uploads for a user."""
    conn = get_connection()
    rows = conn.execute(
        "SELECT * FROM uploads WHERE user_id = ? ORDER BY upload_time DESC",
        (user_id,),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]
