import json
import os
import re
import secrets
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = (
    Path("/tmp/gymhelper.db")
    if os.getenv("VERCEL")
    else Path(__file__).resolve().parent / "data" / "gymhelper.db"
)

MAX_CONTEXT_MESSAGES = 12
MAX_CONTEXT_TOKENS = 2000
MAX_STORED_MESSAGES = 40
MAX_SAVED_PLANS = 20
VALID_PLAN_TYPES = ("meal", "workout", "other")


def _now_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")


def _connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Create tables if they do not exist."""
    with closing(_connect()) as conn:
        with conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    user_id TEXT PRIMARY KEY,
                    display_name TEXT NOT NULL,
                    profile_json TEXT NOT NULL,
                    last_meal_items_json TEXT NOT NULL DEFAULT '[]',
                    grocery_json TEXT,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS saved_plans (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    plan_type TEXT NOT NULL,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS personal_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    exercise TEXT NOT NULL,
                    weight_kg REAL NOT NULL,
                    reps INTEGER NOT NULL,
                    est_1rm REAL NOT NULL,
                    log_date TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS chat_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    tokens_est INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )


def normalize_user_id(raw_name):
    """Normalize a user handle/name into (user_id, display_name)."""
    display = re.sub(r"\s+", " ", str(raw_name or "")).strip()[:40]
    if not display:
        return "", ""
    slug = re.sub(r"[^a-z0-9_-]+", "_", display.lower()).strip("_")
    if not slug:
        slug = "user_" + secrets.token_hex(3)
    return slug[:40], display


def new_guest_id():
    """Generate a unique guest user identity."""
    return f"guest_{secrets.token_hex(4)}", "Guest"


def estimate_tokens(text):
    """Approximate token count (~4 characters per token)."""
    return max(1, (len(str(text or "")) + 3) // 4)


def _json_loads(raw, fallback):
    try:
        return json.loads(raw) if raw else fallback
    except (TypeError, ValueError):
        return fallback


def get_user(user_id):
    """Fetch a stored user record by user_id, or None."""
    if not user_id:
        return None
    init_db()
    with closing(_connect()) as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE user_id = ?", (user_id,)
        ).fetchone()
    if not row:
        return None
    return {
        "user_id": row["user_id"],
        "display_name": row["display_name"],
        "profile": _json_loads(row["profile_json"], {}),
        "last_meal_items": _json_loads(row["last_meal_items_json"], []),
        "grocery": _json_loads(row["grocery_json"], None),
        "updated_at": row["updated_at"],
    }


def upsert_user(user_id, display_name, profile, last_meal_items=None, grocery=None):
    """Insert or update a user's profile and meal/grocery state."""
    init_db()
    existing = get_user(user_id)
    if last_meal_items is None:
        last_meal_items = existing["last_meal_items"] if existing else []
    if grocery is None:
        grocery = existing["grocery"] if existing else None
    display = str(display_name or (existing["display_name"] if existing else "Guest")).strip()[:40] or "Guest"
    now = _now_iso()

    with closing(_connect()) as conn:
        with conn:
            conn.execute(
                """
                INSERT INTO users (user_id, display_name, profile_json, last_meal_items_json, grocery_json, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    display_name = excluded.display_name,
                    profile_json = excluded.profile_json,
                    last_meal_items_json = excluded.last_meal_items_json,
                    grocery_json = excluded.grocery_json,
                    updated_at = excluded.updated_at
                """,
                (
                    user_id,
                    display,
                    json.dumps(profile),
                    json.dumps(last_meal_items),
                    json.dumps(grocery) if grocery is not None else None,
                    now,
                ),
            )
    return get_user(user_id)


def get_records(user_id):
    """Return all saved personal records for a user in chronological order."""
    if not user_id:
        return []
    init_db()
    with closing(_connect()) as conn:
        rows = conn.execute(
            "SELECT exercise, weight_kg, reps, est_1rm, log_date FROM personal_records WHERE user_id = ? ORDER BY id ASC",
            (user_id,),
        ).fetchall()
    return [
        {
            "exercise": r["exercise"],
            "weight_kg": r["weight_kg"],
            "reps": r["reps"],
            "est_1rm": r["est_1rm"],
            "date": r["log_date"],
        }
        for r in rows
    ]


def replace_records(user_id, records):
    """Replace stored personal records for a user."""
    if not user_id:
        return
    init_db()
    with closing(_connect()) as conn:
        with conn:
            conn.execute("DELETE FROM personal_records WHERE user_id = ?", (user_id,))
            conn.executemany(
                """
                INSERT INTO personal_records (user_id, exercise, weight_kg, reps, est_1rm, log_date)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        user_id,
                        r["exercise"],
                        r["weight_kg"],
                        r["reps"],
                        r["est_1rm"],
                        r["date"],
                    )
                    for r in (records or [])
                ],
            )


def list_plans(user_id):
    """Return saved meal and workout plans for a user (newest first)."""
    if not user_id:
        return []
    init_db()
    with closing(_connect()) as conn:
        rows = conn.execute(
            "SELECT id, plan_type, title, content, created_at FROM saved_plans WHERE user_id = ? ORDER BY id DESC",
            (user_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def save_plan(user_id, plan_type, title, content):
    """Save a meal plan, workout plan, or note for a user, keeping at most MAX_SAVED_PLANS."""
    init_db()
    ptype = str(plan_type or "other").strip().lower()
    if ptype not in VALID_PLAN_TYPES:
        ptype = "other"
    clean_title = str(title or f"Saved {ptype} plan").strip()[:80] or f"Saved {ptype} plan"
    clean_content = str(content or "").strip()[:6000]
    created_at = _now_iso()

    with closing(_connect()) as conn:
        with conn:
            cur = conn.execute(
                """
                INSERT INTO saved_plans (user_id, plan_type, title, content, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (user_id, ptype, clean_title, clean_content, created_at),
            )
            plan_id = cur.lastrowid
            conn.execute(
                """
                DELETE FROM saved_plans
                WHERE user_id = ? AND id NOT IN (
                    SELECT id FROM saved_plans WHERE user_id = ? ORDER BY id DESC LIMIT ?
                )
                """,
                (user_id, user_id, MAX_SAVED_PLANS),
            )
    return {
        "id": plan_id,
        "plan_type": ptype,
        "title": clean_title,
        "content": clean_content,
        "created_at": created_at,
    }


def delete_plan(user_id, plan_id):
    """Delete a saved plan belonging to user_id."""
    init_db()
    with closing(_connect()) as conn:
        with conn:
            cur = conn.execute(
                "DELETE FROM saved_plans WHERE user_id = ? AND id = ?",
                (user_id, plan_id),
            )
            return cur.rowcount > 0


def append_message(user_id, role, content):
    """Append a chat turn to a user's history and prune older entries past MAX_STORED_MESSAGES."""
    if not user_id or role not in ("user", "assistant"):
        return
    clean = str(content or "").strip()[:1500]
    if not clean:
        return
    init_db()
    tokens_est = estimate_tokens(clean)
    now = _now_iso()

    with closing(_connect()) as conn:
        with conn:
            conn.execute(
                """
                INSERT INTO chat_messages (user_id, role, content, tokens_est, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (user_id, role, clean, tokens_est, now),
            )
            conn.execute(
                """
                DELETE FROM chat_messages
                WHERE user_id = ? AND id NOT IN (
                    SELECT id FROM chat_messages WHERE user_id = ? ORDER BY id DESC LIMIT ?
                )
                """,
                (user_id, user_id, MAX_STORED_MESSAGES),
            )


def clear_messages(user_id):
    """Clear only the chat history for user_id (preserves profile, plans, PRs, grocery)."""
    if not user_id:
        return
    init_db()
    with closing(_connect()) as conn:
        with conn:
            conn.execute("DELETE FROM chat_messages WHERE user_id = ?", (user_id,))


def get_context_window(user_id, max_messages=MAX_CONTEXT_MESSAGES, max_tokens=MAX_CONTEXT_TOKENS):
    """Build a bounded per-user context window enforcing both message count and token budget."""
    if not user_id:
        return {
            "messages": [],
            "used_tokens": 0,
            "max_tokens": max_tokens,
            "message_count": 0,
            "max_messages": max_messages,
        }
    init_db()
    with closing(_connect()) as conn:
        rows = conn.execute(
            "SELECT role, content, tokens_est FROM chat_messages WHERE user_id = ? ORDER BY id DESC LIMIT ?",
            (user_id, MAX_STORED_MESSAGES),
        ).fetchall()

    selected = []
    used_tokens = 0
    for row in rows:
        if len(selected) >= max_messages:
            break
        tok = int(row["tokens_est"] or estimate_tokens(row["content"]))
        if selected and used_tokens + tok > max_tokens:
            break
        if not selected and tok > max_tokens:
            # Always keep at least the latest turn trimmed if a single message exceeds budget.
            selected.append({"role": row["role"], "content": row["content"][: max_tokens * 4]})
            used_tokens = max_tokens
            break
        selected.append({"role": row["role"], "content": row["content"]})
        used_tokens += tok

    selected.reverse()
    return {
        "messages": selected,
        "used_tokens": used_tokens,
        "max_tokens": max_tokens,
        "message_count": len(selected),
        "max_messages": max_messages,
    }


def get_recent_messages(user_id, limit=20):
    """Return recent messages in chronological order for hydrating the chat UI."""
    if not user_id:
        return []
    init_db()
    with closing(_connect()) as conn:
        rows = conn.execute(
            "SELECT role, content, created_at FROM chat_messages WHERE user_id = ? ORDER BY id DESC LIMIT ?",
            (user_id, limit),
        ).fetchall()
    return [dict(r) for r in reversed(rows)]


def get_plan(user_id, plan_id):
    """Return a single saved plan belonging to user_id, or None."""
    if not user_id:
        return None
    init_db()
    with closing(_connect()) as conn:
        row = conn.execute(
            "SELECT id, plan_type, title, content, created_at FROM saved_plans WHERE id = ? AND user_id = ?",
            (int(plan_id), user_id),
        ).fetchone()
    return dict(row) if row else None


def update_plan(user_id, plan_id, content, title=None):
    """Update an existing saved plan by id for user_id, returning the updated record or None."""
    if not user_id or not plan_id:
        return None
    init_db()
    clean_content = str(content or "").strip()[:3000]
    now = _now_iso()
    with closing(_connect()) as conn:
        with conn:
            row = conn.execute(
                "SELECT id, plan_type, title FROM saved_plans WHERE id = ? AND user_id = ?",
                (int(plan_id), user_id),
            ).fetchone()
            if not row:
                return None
            new_title = str(title).strip()[:80] if title else row["title"]
            conn.execute(
                "UPDATE saved_plans SET title = ?, content = ?, created_at = ? WHERE id = ? AND user_id = ?",
                (new_title, clean_content, now, int(plan_id), user_id),
            )
            return {
                "id": int(plan_id),
                "plan_type": row["plan_type"],
                "title": new_title,
                "content": clean_content,
                "created_at": now,
            }


def upsert_plan_by_title(user_id, plan_type, title, content):
    """Update an existing saved plan matching (user_id, plan_type, title), or insert a new one."""
    init_db()
    ptype = plan_type if plan_type in VALID_PLAN_TYPES else "other"
    clean_title = str(title or "Saved Plan").strip()[:80]
    clean_content = str(content or "").strip()[:3000]
    now = _now_iso()

    with closing(_connect()) as conn:
        with conn:
            existing = conn.execute(
                "SELECT id FROM saved_plans WHERE user_id = ? AND plan_type = ? AND LOWER(title) = LOWER(?) ORDER BY id DESC LIMIT 1",
                (user_id, ptype, clean_title),
            ).fetchone()
            if existing:
                conn.execute(
                    "UPDATE saved_plans SET content = ?, created_at = ? WHERE id = ?",
                    (clean_content, now, existing["id"]),
                )
                return {
                    "id": existing["id"],
                    "plan_type": ptype,
                    "title": clean_title,
                    "content": clean_content,
                    "created_at": now,
                }
            cur = conn.execute(
                "INSERT INTO saved_plans (user_id, plan_type, title, content, created_at) VALUES (?, ?, ?, ?, ?)",
                (user_id, ptype, clean_title, clean_content, now),
            )
            conn.execute(
                """
                DELETE FROM saved_plans
                WHERE user_id = ? AND id NOT IN (
                    SELECT id FROM saved_plans WHERE user_id = ? ORDER BY id DESC LIMIT ?
                )
                """,
                (user_id, user_id, MAX_SAVED_PLANS),
            )
            return {
                "id": cur.lastrowid,
                "plan_type": ptype,
                "title": clean_title,
                "content": clean_content,
                "created_at": now,
            }
