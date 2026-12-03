"""
notify.py — envoyer une alerte (texte + photo) sur Telegram.

Utilisé par la surveillance (motion.py), que ce soit le dashboard ou le bot Telegram qui l'ait activée.
Simple requête HTTP vers l'API Telegram : pas besoin que le bot tourne pour recevoir une alerte.

.env :
    TELEGRAM_BOT_TOKEN=123456:ABC…      (donné par @BotFather — ne jamais le partager)
    TELEGRAM_CHAT_IDS=111111111,222222  (qui reçoit les alertes ET a le droit de piloter le bot)
"""

import logging
import os

import requests

log = logging.getLogger("brain")


def token() -> str:
    return os.getenv("TELEGRAM_BOT_TOKEN", "").strip()


def chat_ids() -> list[int]:
    ids = []
    for part in os.getenv("TELEGRAM_CHAT_IDS", "").replace(";", ",").split(","):
        part = part.strip()
        if part.lstrip("-").isdigit():
            ids.append(int(part))
    return ids


def enabled() -> bool:
    return bool(token() and chat_ids())


def send_alert(text: str, jpeg: bytes | None = None) -> None:
    """Envoie l'alerte à toutes les personnes autorisées. N'interrompt jamais la surveillance."""
    if not enabled():
        return
    base = f"https://api.telegram.org/bot{token()}"
    for chat_id in chat_ids():
        try:
            if jpeg:
                requests.post(f"{base}/sendPhoto", data={"chat_id": chat_id, "caption": text},
                              files={"photo": ("alerte.jpg", jpeg, "image/jpeg")}, timeout=15)
            else:
                requests.post(f"{base}/sendMessage", data={"chat_id": chat_id, "text": text}, timeout=15)
        except Exception as error:
            log.warning("Alerte Telegram non envoyée à %s : %s", chat_id, error)
