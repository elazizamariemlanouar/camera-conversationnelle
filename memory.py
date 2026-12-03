"""
memory.py — mémoire partagée du système (base SQLite locale : camerabot.db).

Deux tables :
  events   : tout ce qui se passe (commandes, détections, alertes, erreurs…)
  messages : l'historique des conversations (dashboard, et plus tard Telegram)

Partagée entre le dashboard, le chatbot et (plus tard) la surveillance et Telegram :
tout le monde lit et écrit au même endroit, et rien n'est perdu au redémarrage.
"""

import os
import sqlite3
import threading
from datetime import datetime, timedelta

DB_PATH = os.getenv("MEMORY_DB", "camerabot.db")
_lock = threading.Lock()


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    return conn


def init():
    """Crée les tables si elles n'existent pas encore."""
    with _lock, _connect() as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT NOT NULL,          -- date et heure (ISO)
            kind TEXT NOT NULL,        -- Commande, Chatbot, YOLO, Alerte, Erreur…
            detail TEXT NOT NULL,
            source TEXT NOT NULL       -- dashboard, chatbot, surveillance, telegram…
        )""")
        conn.execute("""CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT NOT NULL,
            channel TEXT NOT NULL,     -- dashboard, telegram…
            role TEXT NOT NULL,        -- user ou assistant
            content TEXT NOT NULL
        )""")


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


# ---------- Événements ----------

def log_event(kind: str, detail: str, source: str = "dashboard"):
    with _lock, _connect() as conn:
        conn.execute("INSERT INTO events (ts, kind, detail, source) VALUES (?, ?, ?, ?)",
                     (_now(), kind, detail, source))


def events_since(since: datetime | None = None, limit: int = 200) -> list[dict]:
    """Événements depuis une date (les plus récents en premier)."""
    query, params = "SELECT ts, kind, detail, source FROM events", []
    if since is not None:
        query += " WHERE ts >= ?"
        params.append(since.isoformat(timespec="seconds"))
    query += " ORDER BY id DESC LIMIT ?"
    params.append(limit)
    with _lock, _connect() as conn:
        return [dict(row) for row in conn.execute(query, params)]


def period_start(period: str) -> datetime | None:
    """'today' / 'last_hour' / 'yesterday' / 'week' / 'all' -> date de début."""
    now = datetime.now()
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
    return {
        "last_hour": now - timedelta(hours=1),
        "today": midnight,
        "yesterday": midnight - timedelta(days=1),
        "week": midnight - timedelta(days=7),
    }.get(period)   # 'all' ou inconnu -> None (tout)


def history_for(period: str = "today", limit: int = 150) -> list[dict]:
    """Événements d'une période, du plus ancien au plus récent (pour un récapitulatif)."""
    events = events_since(period_start(period), limit)
    if period == "yesterday":   # seulement la journée d'hier
        today = period_start("today").isoformat(timespec="seconds")
        events = [e for e in events if e["ts"] < today]
    return list(reversed(events))


# ---------- Messages ----------

def add_message(role: str, content: str, channel: str = "dashboard"):
    with _lock, _connect() as conn:
        conn.execute("INSERT INTO messages (ts, channel, role, content) VALUES (?, ?, ?, ?)",
                     (_now(), channel, role, content))


def recent_messages(limit: int = 20, channel: str | None = None) -> list[dict]:
    """Derniers messages, du plus ancien au plus récent."""
    query, params = "SELECT ts, channel, role, content FROM messages", []
    if channel:
        query += " WHERE channel = ?"
        params.append(channel)
    query += " ORDER BY id DESC LIMIT ?"
    params.append(limit)
    with _lock, _connect() as conn:
        rows = [dict(row) for row in conn.execute(query, params)]
    return list(reversed(rows))


def messages_since(since: datetime | None = None, limit: int = 100) -> list[dict]:
    """Messages depuis une date, du plus ancien au plus récent (pour un récapitulatif)."""
    query, params = "SELECT ts, channel, role, content FROM messages", []
    if since is not None:
        query += " WHERE ts >= ?"
        params.append(since.isoformat(timespec="seconds"))
    query += " ORDER BY id DESC LIMIT ?"
    params.append(limit)
    with _lock, _connect() as conn:
        rows = [dict(row) for row in conn.execute(query, params)]
    return list(reversed(rows))


def clear():
    """Efface toute la mémoire (bouton du dashboard)."""
    with _lock, _connect() as conn:
        conn.execute("DELETE FROM events")
        conn.execute("DELETE FROM messages")


init()
