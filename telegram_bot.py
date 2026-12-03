"""
telegram_bot.py — piloter la caméra depuis Telegram (même cerveau que le dashboard).

Lancement (dans un 2e terminal, le dashboard peut tourner en même temps) :
    pip install "python-telegram-bot>=21"
    python telegram_bot.py

.env :
    TELEGRAM_BOT_TOKEN=…          (donné par @BotFather — NE JAMAIS le partager ni le mettre sur GitHub)
    TELEGRAM_CHAT_IDS=…           (vos identifiants Telegram, séparés par des virgules)

Sécurité : seules les personnes de TELEGRAM_CHAT_IDS peuvent piloter la caméra.
Un inconnu qui écrit au bot reçoit seulement son identifiant (pour l'ajouter à .env si c'est vous).

Deux façons de piloter :
  - les BOUTONS (gauche, droite, photo, flash, détection, surveillance…) : action directe, instantanée ;
  - le TEXTE libre (« cherche mes clés », « qu'est-ce que tu vois ? »…) : passe par le cerveau (IA).
"""

import asyncio
import logging
import os

from dotenv import load_dotenv

load_dotenv(override=True)

from telegram import BotCommand, InlineKeyboardButton, InlineKeyboardMarkup, Update  # noqa: E402
from telegram.constants import ChatAction  # noqa: E402
from telegram.ext import (Application, CallbackQueryHandler, CommandHandler, ContextTypes,  # noqa: E402
                          MessageHandler, filters)

import memory  # noqa: E402
import notify  # noqa: E402
from brain import BrainReply, Brain  # noqa: E402
from camera import FakeCamera, RealCamera  # noqa: E402
from motion import MotionWatcher  # noqa: E402

logging.basicConfig(format="%(asctime)s [%(name)s] %(message)s", datefmt="%H:%M:%S", level=logging.INFO)
logging.getLogger("httpx").setLevel(logging.WARNING)     # sinon une ligne par requête Telegram
log = logging.getLogger("brain")

# ---------- Les mêmes objets que le dashboard ----------

CAMERA_URL = os.getenv("CAMERA_URL", "").strip()
camera = RealCamera(CAMERA_URL) if CAMERA_URL else FakeCamera()
try:
    from detector import Detector
    detector = Detector()
except Exception as error:
    log.warning("YOLO indisponible (%s) : détection et recherche désactivées.", error)
    detector = None

memory.init()
brain = Brain(camera, channel="telegram")
brain.detector = detector
watcher = MotionWatcher(camera, detector)
brain.watcher = watcher                       # le chatbot peut activer / désactiver la surveillance
# brain.live et brain.searcher restent None : sur Telegram, détection et recherche répondent à la fin.


# ---------- Interface : message d'accueil + boutons ----------

WELCOME = ("📷 *CameraBot*\n"
           "Ta caméra intelligente est prête.\n\n"
           "• Utilise les *boutons* pour la piloter directement\n"
           "• Ou écris-moi normalement : « cherche mes clés », « qu'est-ce que tu vois ? », "
           "« what's on the desk? »\n\n"
           "Les alertes de surveillance arrivent ici, avec la photo.")


def keyboard() -> InlineKeyboardMarkup:
    surveillance = ("👁️ Surveillance : ON ✅", "surv_off") if watcher.running else \
                   ("👁️ Surveillance : OFF", "surv_on")
    return InlineKeyboardMarkup([
        [InlineKeyboardButton("⬆️", callback_data="move:haut")],
        [InlineKeyboardButton("⬅️", callback_data="move:gauche"),
         InlineKeyboardButton("⏺", callback_data="move:centre"),
         InlineKeyboardButton("➡️", callback_data="move:droite")],
        [InlineKeyboardButton("⬇️", callback_data="move:bas")],
        [InlineKeyboardButton("📸 Photo", callback_data="photo"),
         InlineKeyboardButton("💡 Flash", callback_data="flash"),
         InlineKeyboardButton("🔍 Détecter", callback_data="detect")],
        [InlineKeyboardButton(surveillance[0], callback_data=surveillance[1]),
         InlineKeyboardButton("📊 État", callback_data="status")],
    ])


# ---------- Qui a le droit ? ----------

def allowed(update: Update) -> bool:
    user = update.effective_user
    return user is not None and user.id in notify.chat_ids()


async def refuse(update: Update):
    user = update.effective_user
    log.warning("Accès refusé : %s (%s)", user.full_name if user else "?", user.id if user else "?")
    text = (f"⛔ Accès refusé.\nTon identifiant Telegram : {user.id}\n"
            f"Si c'est ta caméra, ajoute-le dans .env : TELEGRAM_CHAT_IDS={user.id} puis relance le bot.")
    if update.callback_query:
        await update.callback_query.answer("Accès refusé")
        await update.callback_query.message.reply_text(text)
    else:
        await update.effective_message.reply_text(text)


# ---------- Envoyer une réponse du cerveau ----------

def plain(text: str) -> str:
    return (text or "").replace("**", "")      # le gras « Markdown » du dashboard -> texte simple


async def send_reply(update: Update, reply: BrainReply, buttons: bool = False):
    chat = update.effective_chat
    text = plain(reply.text) or "✅"
    if reply.images:
        for image in reply.images[:-1]:
            await chat.send_photo(photo=image)
        caption = text if len(text) <= 1000 else None          # légende Telegram : 1024 caractères max
        await chat.send_photo(photo=reply.images[-1], caption=caption,
                              reply_markup=keyboard() if buttons else None)
        if caption is None:
            await chat.send_message(text)
    else:
        await chat.send_message(text, reply_markup=keyboard() if buttons else None)


# ---------- Commandes ----------

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not allowed(update):
        return await refuse(update)
    await update.message.reply_text(WELCOME, parse_mode="Markdown", reply_markup=keyboard())


async def menu(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not allowed(update):
        return await refuse(update)
    await update.message.reply_text("🎛️ Commandes :", reply_markup=keyboard())


async def photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not allowed(update):
        return await refuse(update)
    await update.effective_chat.send_action(ChatAction.UPLOAD_PHOTO)
    s = await asyncio.to_thread(camera.get_status)
    jpeg = await asyncio.to_thread(camera.capture)
    await update.effective_chat.send_photo(photo=jpeg, caption=f"📸 pan {s.pan}° · tilt {s.tilt}°",
                                           reply_markup=keyboard())


async def text_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Texte libre -> le cerveau (règles rapides, sinon IA). Même logique que le chat du dashboard."""
    if not allowed(update):
        return await refuse(update)
    message = update.message.text
    log.info("Telegram <- %s : %s", update.effective_user.first_name, message)
    await update.effective_chat.send_action(ChatAction.TYPING)
    # Une recherche prend ~10-20 s : on prévient pour que l'attente ne paraisse pas bloquée
    from search import parse_search_request
    target = parse_search_request(message)
    if target:
        await update.message.reply_text(f"🔎 Je cherche « {target} »… la caméra tourne (~15 s).")
    try:
        reply = await asyncio.to_thread(brain.chat, message)
    except Exception as error:
        code = getattr(error, "code", None) or getattr(error, "status_code", None)
        text = ("⏳ L'IA est surchargée, réessaie dans quelques secondes."
                if code in (429, 500, 502, 503, 504) else f"⚠️ Erreur : {error}")
        log.exception("Erreur du cerveau")
        return await update.message.reply_text(text)
    await send_reply(update, reply)


# ---------- Boutons ----------

async def button(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not allowed(update):
        return await refuse(update)
    query = update.callback_query
    action = query.data
    await query.answer()                           # enlève le « chargement » sur le bouton
    reply = BrainReply()
    run = brain._run_tool                          # actions directes, sans passer par l'IA

    if action.startswith("move:"):
        direction = action.split(":", 1)[1]
        r = await asyncio.to_thread(run, "look", {"direction": direction}, reply)
        limit = " (limite atteinte)" if r.get("limite_atteinte") else ""
        reply.text = f"🎯 {direction.capitalize()} → pan {r['pan']}°, tilt {r['tilt']}°{limit}"
        reply.images.append(await asyncio.to_thread(camera.capture))      # on montre la nouvelle vue
    elif action == "photo":
        await update.effective_chat.send_action(ChatAction.UPLOAD_PHOTO)
        s = await asyncio.to_thread(camera.get_status)
        reply.images.append(await asyncio.to_thread(camera.capture))
        reply.text = f"📸 pan {s.pan}° · tilt {s.tilt}°"
    elif action == "flash":
        on = not (await asyncio.to_thread(camera.get_status)).flash
        await asyncio.to_thread(run, "set_flash", {"on": on}, reply)
        reply.text = "💡 Flash allumé" if on else "🌑 Flash éteint"
    elif action == "detect":
        await update.effective_chat.send_action(ChatAction.UPLOAD_PHOTO)
        r = await asyncio.to_thread(run, "detect_objects", {}, reply)
        from detector import describe
        found = r.get("objets_trouves") or {}
        reply.text = r.get("erreur") or ("🔍 Je vois : " + describe(found) if found else "🔍 Rien de sûr.")
    elif action in ("surv_on", "surv_off"):
        await asyncio.to_thread(run, "set_surveillance", {"on": action == "surv_on"}, reply)
        reply.text = ("👁️ Surveillance activée : je t'envoie une alerte avec photo si ça bouge."
                      if watcher.running else "😴 Surveillance désactivée.")
    elif action == "status":
        s = await asyncio.to_thread(run, "get_status", {}, reply)
        reply.text = (f"📊 pan {s['pan']}° · tilt {s['tilt']}° · flash {'allumé' if s['flash'] else 'éteint'}\n"
                      f"👁️ Surveillance : {'active' if s.get('surveillance') else 'inactive'}"
                      + (f" · dernier mouvement {s['dernier_mouvement']}" if s.get("dernier_mouvement") else ""))
    await send_reply(update, reply, buttons=True)


async def error_handler(update: object, context: ContextTypes.DEFAULT_TYPE):
    log.warning("Erreur Telegram : %s", context.error)
    if isinstance(update, Update) and update.effective_chat:
        await update.effective_chat.send_message(f"⚠️ {context.error}")


async def post_init(app: Application):
    """Menu des commandes (bouton « / » dans Telegram)."""
    await app.bot.set_my_commands([
        BotCommand("start", "Accueil et boutons"),
        BotCommand("menu", "Afficher les boutons"),
        BotCommand("photo", "Prendre une photo"),
    ])
    me = await app.bot.get_me()
    log.info("Bot Telegram prêt : @%s · autorisés : %s", me.username, notify.chat_ids() or "personne")


def main():
    if not notify.token():
        raise SystemExit("TELEGRAM_BOT_TOKEN manquant dans .env (donné par @BotFather).")
    if not notify.chat_ids():
        log.warning("TELEGRAM_CHAT_IDS est vide : écris /start au bot pour connaître ton identifiant, "
                    "ajoute-le dans .env puis relance.")
    app = Application.builder().token(notify.token()).post_init(post_init).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("menu", menu))
    app.add_handler(CommandHandler("photo", photo))
    app.add_handler(CallbackQueryHandler(button))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, text_message))
    app.add_error_handler(error_handler)
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
