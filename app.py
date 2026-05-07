"""
app.py - ChatInsight AI main Flask application
Entry point: python app.py

Fix: switched to server-side filesystem sessions (flask-session) to eliminate
the 4KB cookie limit that caused large chats to silently fail.
Also added /api/analyze endpoint for async processing with progress feedback.
"""

import os
import time
import json
import uuid
import traceback
from flask import (
    Flask, render_template, request, redirect,
    url_for, session, flash, jsonify, send_file, Response, stream_with_context
)
from flask_session import Session
from werkzeug.utils import secure_filename

from database         import init_db, create_user, validate_user, log_upload
from preprocessor     import parse_chat
from analyzer         import run_full_analysis
from sentiment        import analyze_sentiment, sentiment_summary, sentiment_over_time, sentiment_interpretation
from behavior         import run_behavioral_analysis
from insights         import run_insights
from report_generator import generate_pdf_report

# ── App Configuration ─────────────────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "chatinsight-dev-secret-2024")

BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR   = os.path.join(BASE_DIR, "uploads")
REPORT_DIR        = os.path.join(BASE_DIR, "reports")
ANALYSIS_CACHE_DIR = os.path.join(BASE_DIR, "analysis_cache")
ANALYSIS_CACHE_RETENTION_DAYS = 7
SESSION_DIR       = os.path.join(BASE_DIR, "flask_sessions")
ALLOWED_EXT       = {"txt"}

os.makedirs(UPLOAD_DIR,          exist_ok=True)
os.makedirs(REPORT_DIR,          exist_ok=True)
os.makedirs(ANALYSIS_CACHE_DIR,  exist_ok=True)
os.makedirs(SESSION_DIR,         exist_ok=True)

# ── Server-side filesystem sessions (no 4KB cookie limit) ────────────────────
app.config["SESSION_TYPE"]             = "filesystem"
app.config["SESSION_FILE_DIR"]         = SESSION_DIR
app.config["SESSION_FILE_THRESHOLD"]   = 500          # max session files to keep
app.config["SESSION_PERMANENT"]        = False
app.config["SESSION_USE_SIGNER"]       = True         # sign the session ID cookie
app.config["SESSION_KEY_PREFIX"]       = "chatinsight:"
Session(app)

# ── Helpers ───────────────────────────────────────────────────────────────────

def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT


def login_required(f):
    from functools import wraps
    @wraps(f)
    def decorated(*args, **kwargs):
        if "user_id" not in session:
            flash("Please log in to continue.", "warning")
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return decorated


def _serialize(obj):
    """JSON-safe serializer for numpy / pandas scalar types."""
    import numpy as np
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Type {type(obj)} not serializable")


def _to_json(data) -> dict:
    """Recursively make a dict JSON-safe (handles numpy types)."""
    return json.loads(json.dumps(data, default=_serialize))


def _cache_path(key: str) -> str:
    safe_name = secure_filename(key)
    return os.path.join(ANALYSIS_CACHE_DIR, f"{safe_name}.json")


def _save_analysis_cache(key: str, payload: dict):
    path = _cache_path(key)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, default=_serialize)


def _load_analysis_cache(key: str):
    path = _cache_path(key)
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _cleanup_analysis_cache(max_age_days: int = ANALYSIS_CACHE_RETENTION_DAYS):
    cutoff = time.time() - max_age_days * 86400
    for file_name in os.listdir(ANALYSIS_CACHE_DIR):
        file_path = os.path.join(ANALYSIS_CACHE_DIR, file_name)
        if not file_path.endswith(".json") or not os.path.isfile(file_path):
            continue
        try:
            if os.path.getmtime(file_path) < cutoff:
                os.remove(file_path)
        except OSError:
            continue


def _get_analysis_context() -> dict | None:
    stats = session.get("stats")
    if stats:
        return {
            "stats":     stats,
            "sentiment": session.get("sentiment", {}),
            "sent_time": session.get("sent_time", {}),
            "behavioral": session.get("behavioral", {}),
            "insights":  session.get("insights", {}),
            "filename":  session.get("filename", "chat.txt"),
            "report_key": session.get("report_key") or session.get("pending_key"),
        }

    key = session.get("report_key") or session.get("pending_key")
    if not key:
        return None

    payload = _load_analysis_cache(key)
    if not payload:
        return None

    # Restore session for convenience in this request.
    session.update(payload)
    session.modified = True
    return payload


# ── Auth Routes ───────────────────────────────────────────────────────────────

@app.route("/")
def index():
    if "user_id" in session:
        return redirect(url_for("upload"))
    return redirect(url_for("login"))


@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        email    = request.form.get("email", "").strip()
        password = request.form.get("password", "")
        confirm  = request.form.get("confirm_password", "")

        if not all([username, email, password, confirm]):
            flash("All fields are required.", "error")
        elif password != confirm:
            flash("Passwords do not match.", "error")
        elif len(password) < 6:
            flash("Password must be at least 6 characters.", "error")
        else:
            result = create_user(username, email, password)
            if result["success"]:
                flash("Account created! Please log in.", "success")
                return redirect(url_for("login"))
            else:
                flash(result["error"], "error")

    return render_template("signup.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        user     = validate_user(username, password)
        if user:
            session["user_id"]  = user["id"]
            session["username"] = user["username"]
            flash(f"Welcome back, {user['username']}!", "success")
            return redirect(url_for("upload"))
        else:
            flash("Invalid username or password.", "error")

    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    flash("You have been logged out.", "info")
    return redirect(url_for("login"))


# ── Upload Route ──────────────────────────────────────────────────────────────

@app.route("/upload", methods=["GET", "POST"])
@login_required
def upload():
    if request.method == "POST":
        _cleanup_analysis_cache()
        if "chat_file" not in request.files:
            flash("No file selected.", "error")
            return redirect(url_for("upload"))

        file = request.files["chat_file"]
        if not file or file.filename == "":
            flash("No file selected.", "error")
            return redirect(url_for("upload"))

        if not allowed_file(file.filename):
            flash("Only .txt files are supported (WhatsApp export).", "error")
            return redirect(url_for("upload"))

        try:
            original_name = secure_filename(file.filename)
            unique_name   = f"{uuid.uuid4().hex}_{original_name}"
            save_path     = os.path.join(UPLOAD_DIR, unique_name)
            file.save(save_path)

            # Store just the path in session — analysis runs async via /api/analyze
            session["pending_file"]  = save_path
            session["pending_name"]  = original_name
            session["pending_key"]   = unique_name
            session["report_key"]    = unique_name

            return redirect(url_for("analyzing"))

        except Exception:
            flash("Failed to save the uploaded file.", "error")
            traceback.print_exc()
            return redirect(url_for("upload"))

    return render_template("upload.html", username=session.get("username"))


# ── Analyzing Page (shows progress bar, triggers async analysis) ──────────────

@app.route("/analyzing")
@login_required
def analyzing():
    if "pending_file" not in session:
        flash("No file pending analysis.", "warning")
        return redirect(url_for("upload"))
    return render_template(
        "analyzing.html",
        filename=session.get("pending_name", "chat.txt"),
        username=session.get("username"),
    )


# ── SSE Analysis Endpoint (streams progress to browser) ──────────────────────

@app.route("/api/analyze")
@login_required
def api_analyze():
    """
    Server-Sent Events endpoint. Runs analysis in-process and streams
    progress steps back to the browser. On completion, stores results
    in the server-side session and sends a 'done' event.
    """
    save_path     = session.get("pending_file")
    original_name = session.get("pending_name", "chat.txt")
    unique_name   = session.get("pending_key", "report")

    if not save_path or not os.path.exists(save_path):
        def err():
            yield "data: " + json.dumps({"step": "error", "msg": "Upload file not found."}) + "\n\n"
        return Response(stream_with_context(err()), mimetype="text/event-stream")

    def run():
        try:
            yield "data: " + json.dumps({"step": "parsing",    "pct": 10, "msg": "Parsing chat messages..."}) + "\n\n"
            df = parse_chat(save_path)
            n  = len(df)

            yield "data: " + json.dumps({"step": "sentiment",  "pct": 30, "msg": f"Analysing sentiment across {n:,} messages..."}) + "\n\n"
            df = analyze_sentiment(df)

            yield "data: " + json.dumps({"step": "analytics",  "pct": 50, "msg": "Computing activity statistics..."}) + "\n\n"
            stats     = run_full_analysis(df)
            sentiment = sentiment_summary(df)
            sent_time = sentiment_over_time(df)

            yield "data: " + json.dumps({"step": "behavioral", "pct": 70, "msg": "Running behavioral intelligence engine..."}) + "\n\n"
            behavioral = run_behavioral_analysis(df, sentiment)

            yield "data: " + json.dumps({"step": "insights",   "pct": 85, "msg": "Generating AI insights..."}) + "\n\n"
            insight_data = run_insights(stats, sentiment, behavioral)

            yield "data: " + json.dumps({"step": "saving",     "pct": 95, "msg": "Saving results..."}) + "\n\n"

            # Store results in server-side session (no size limit)
            payload = {
                "stats":      _to_json(stats),
                "sentiment":  sentiment,
                "sent_time":  sent_time,
                "behavioral": _to_json(behavioral),
                "insights":   insight_data,
                "filename":   original_name,
                "report_key": unique_name,
            }
            _save_analysis_cache(unique_name, payload)

            session["stats"]      = payload["stats"]
            session["sentiment"]  = payload["sentiment"]
            session["sent_time"]  = payload["sent_time"]
            session["behavioral"] = payload["behavioral"]
            session["insights"]   = payload["insights"]
            session["filename"]   = payload["filename"]
            session["report_key"] = payload["report_key"]
            session.modified      = True

            # Log upload
            log_upload(session["user_id"], original_name)

            # Clean up pending keys
            session.pop("pending_file", None)
            session.pop("pending_name", None)
            session.pop("pending_key",  None)

            yield "data: " + json.dumps({"step": "done", "pct": 100, "msg": "Analysis complete!", "redirect": url_for("dashboard")}) + "\n\n"

        except ValueError as e:
            yield "data: " + json.dumps({"step": "error", "msg": str(e)}) + "\n\n"
        except Exception as e:
            traceback.print_exc()
            yield "data: " + json.dumps({"step": "error", "msg": "An unexpected error occurred during analysis."}) + "\n\n"

    return Response(
        stream_with_context(run()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",   # disable nginx buffering if present
        },
    )


# ── Dashboard ─────────────────────────────────────────────────────────────────

@app.route("/dashboard")
@login_required
def dashboard():
    ctx = _get_analysis_context()
    if not ctx:
        flash("Please upload a chat file first.", "warning")
        return redirect(url_for("upload"))

    return render_template(
        "dashboard.html",
        stats      = ctx["stats"],
        sentiment  = ctx.get("sentiment", {}),
        sentiment_text = sentiment_interpretation(ctx.get("sentiment", {})),
        sent_time  = ctx.get("sent_time", {}),
        behavioral = ctx.get("behavioral", {}),
        insights   = ctx.get("insights", {}),
        filename   = ctx.get("filename", "chat.txt"),
        username   = session.get("username"),
    )


# ── Chart API ─────────────────────────────────────────────────────────────────

@app.route("/api/chart/<chart_type>")
@login_required
def chart_data(chart_type: str):
    ctx = _get_analysis_context() or {}
    stats      = ctx.get("stats", {})
    sentiment  = ctx.get("sentiment", {})
    sent_time  = ctx.get("sent_time", {})
    behavioral = ctx.get("behavioral", {})

    if chart_type == "daily":
        return jsonify(stats.get("daily_timeline", {}))
    elif chart_type == "monthly":
        return jsonify(stats.get("monthly_timeline", {}))
    elif chart_type == "users":
        d = stats.get("messages_per_user", {})
        return jsonify({"labels": list(d.keys()), "data": list(d.values())})
    elif chart_type == "hourly":
        return jsonify(stats.get("hourly_activity", {}))
    elif chart_type == "sentiment_pie":
        counts = sentiment.get("counts", {})
        return jsonify({"labels": list(counts.keys()), "data": list(counts.values())})
    elif chart_type == "sentiment_trend":
        return jsonify(sent_time)
    elif chart_type == "words":
        words = stats.get("most_common_words", [])
        return jsonify({"labels": [w["word"] for w in words], "data": [w["count"] for w in words]})
    elif chart_type == "period":
        d = stats.get("period_activity", {})
        return jsonify({"labels": list(d.keys()), "data": list(d.values())})
    elif chart_type == "engagement":
        eng = behavioral.get("engagement", {})
        return jsonify({"labels": list(eng.keys()), "data": [v["score"] for v in eng.values()]})
    elif chart_type == "reply_pairs":
        pairs = behavioral.get("dynamics", {}).get("top_pairs", [])
        return jsonify({
            "labels": [f"{p['from']} -> {p['to']}" for p in pairs[:8]],
            "data":   [p["count"] for p in pairs[:8]],
        })
    elif chart_type == "ghosting":
        gc = behavioral.get("ghosting", {}).get("ghost_counts", {})
        return jsonify({"labels": list(gc.keys()), "data": list(gc.values())})
    else:
        return jsonify({"error": "Unknown chart type"}), 404


# ── Behavioral Page ───────────────────────────────────────────────────────────

@app.route("/behavioral")
@login_required
def behavioral_page():
    ctx = _get_analysis_context()
    if not ctx:
        flash("Please upload a chat file first.", "warning")
        return redirect(url_for("upload"))

    return render_template(
        "behavioral.html",
        stats      = ctx["stats"],
        behavioral = ctx.get("behavioral", {}),
        insights   = ctx.get("insights", {}),
        sentiment  = ctx.get("sentiment", {}),
        sentiment_text = sentiment_interpretation(ctx.get("sentiment", {})),
        filename   = ctx.get("filename", "chat.txt"),
        username   = session.get("username"),
    )


# ── PDF Report ────────────────────────────────────────────────────────────────

@app.route("/report/download")
@login_required
def download_report():
    ctx = _get_analysis_context()
    if not ctx:
        flash("No analysis data found. Please upload a file first.", "warning")
        return redirect(url_for("upload"))

    report_key   = ctx.get("report_key", "report")
    pdf_name     = f"ChatInsight_Report_{report_key[:8]}.pdf"
    pdf_path     = os.path.join(REPORT_DIR, pdf_name)
    stats        = ctx["stats"]
    behavioral   = ctx.get("behavioral", {})
    insight_data = ctx.get("insights", {})
    sentiment    = ctx.get("sentiment", {})

    try:
        generate_pdf_report(stats, sentiment, pdf_path, behavioral, insight_data)
        return send_file(
            pdf_path,
            as_attachment=True,
            download_name="ChatInsight_Report.pdf",
            mimetype="application/pdf",
        )
    except Exception:
        traceback.print_exc()
        flash("Failed to generate PDF report.", "error")
        return redirect(url_for("dashboard"))


# ── Entry Point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    init_db()
    print("\n✅  ChatInsight AI is running at http://127.0.0.1:5000\n")
    app.run(debug=True, port=5000, threaded=True)
