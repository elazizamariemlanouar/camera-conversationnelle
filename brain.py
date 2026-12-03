"""
brain.py — le "cerveau" du chatbot : un modèle d'IA (Gemini OU Groq) + les outils de la caméra.

Choix du fournisseur dans .env :  BRAIN_PROVIDER=gemini   ou   BRAIN_PROVIDER=groq

Fonctionnement :
  1. Commande simple reconnue par mots-clés (FR ou EN) -> exécutée tout de suite, sans IA.
  2. Sinon, function calling : le modèle reçoit le message + la liste des outils,
     choisit un outil, on l'exécute, on lui renvoie le résultat, et ainsi de suite.
  3. Tout est enregistré dans memory.py (messages + événements) : la conversation
     survit aux redémarrages et le chatbot peut faire un récapitulatif de la journée.

Le cerveau ne connaît que CameraDriver : il marche avec FakeCamera comme avec la vraie caméra.
"""

import base64
import io
import json
import logging
import os
import re
import time
import unicodedata
from dataclasses import dataclass, field

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from PIL import Image, ImageStat

import memory
from camera import (PAN_CENTER, PAN_MAX, PAN_MIN, TILT_CENTER, TILT_MAX, TILT_MIN,
                    CameraDriver, target_for)
from detector import LIVE_SECONDS, describe, quick_scan
from search import parse_search_request, result_text, search_object

load_dotenv(override=True)

PROVIDER = os.getenv("BRAIN_PROVIDER", "gemini").strip().lower()

# --- Gemini ---
MODEL = os.getenv("GEMINI_MODEL", "gemini-4-hydrogen")
FALLBACK_MODELS = [m.strip() for m in os.getenv("GEMINI_FALLBACK_MODELS", "").split(",") if m.strip()]
# Temps de réflexion du modèle : "low" = réponses plus rapides. Vide = réglage par défaut du modèle.
THINKING_LEVEL = os.getenv("GEMINI_THINKING", "low").strip()
RETRY_CODES = {429, 500, 502, 503, 504}   # quota, erreur serveur, surcharge, délai dépassé -> modèle suivant
REQUEST_TIMEOUT_S = 30          # une requête qui dépasse ce délai est abandonnée

# --- Groq (API compatible OpenAI) ---
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_MODEL = os.getenv("GROQ_MODEL", "").strip()     # vide = choisi automatiquement
# Si le modèle n'existe pas, on en choisit un dans cette ordre de préférence :
GROQ_PREFERENCES = ["gpt-oss-120b", "llama-4-maverick", "kimi", "llama-4", "qwen", "gpt-oss", "llama-3.3-70b", "llama"]
GROQ_EXCLUDE = ["guard", "whisper", "tts", "prompt", "embed", "distil", "allam", "compound"]
SMALL_MODEL = re.compile(r"(?<![0-9.])[1-9]b\b")   # petits modèles (1b … 9b), pas "27b" ni "120b"

logging.basicConfig(format="%(asctime)s [cerveau] %(message)s", datefmt="%H:%M:%S", level=logging.INFO)
log = logging.getLogger("brain")

DARK_THRESHOLD = 60   # luminosité moyenne (0-255) en dessous de laquelle l'image est "sombre"
MAX_STEPS = 6         # nombre max d'allers-retours outil <-> modèle par message
MAX_HISTORY = 30      # éléments d'historique envoyés au modèle (moins = plus rapide)
SEED_MESSAGES = 20    # messages rechargés depuis la mémoire au démarrage

SYSTEM_PROMPT = f"""You are CameraBot, the assistant of a motorized camera (ESP32-CAM) installed in a room.
You can move the camera, look at the scene, detect objects and people, control the flash,
and remember what happened (event log and past conversations).

LANGUAGE: ALWAYS reply in the language of the user's LAST message
(French -> French, English -> English, Tunisian derja -> derja in Latin letters).

STYLE: friendly, clear and precise. Short answers (1-4 sentences) unless the user asks for details.
For small talk or questions unrelated to the camera, simply answer naturally, without tools.
Never answer with instructions meant for yourself, and never invent a task the user did not ask for.

RULES:
- To act on the camera, ALWAYS use the tools. Never pretend you did an action; report the real values
  returned by the tools.
- You cannot see anything without a photo: to describe the scene, call analyze_view.
- Directions (left, right, up, down, center / gauche, droite, haut, bas, centre): use the look tool
  (its direction values are in French: gauche, droite, haut, bas, centre).
  Angles: pan {PAN_MIN}-{PAN_MAX} ({PAN_CENTER} = center), tilt {TILT_MIN}-{TILT_MAX} ({TILT_CENTER} = horizontal).
- If the image is too dark (image_trop_sombre = true), turn the flash on and look again.
- To know if someone is there or count things IN THE CURRENT VIEW: use detect_objects (fast).
- To FIND / SEARCH / LOCATE an object ("where are my keys", "find my phone", "cherche mes lunettes",
  "où est mon sac"): call search_object with the object name IN ENGLISH, singular, simple
  (e.g. "keys", "phone", "glasses", "wallet", "bag", "water bottle"). The camera turns around by itself.
  Then say clearly whether it was found, and where (left / center / right from the pan angle:
  pan > {PAN_CENTER} = left side, pan < {PAN_CENTER} = right side). If not found, say so and suggest
  turning the flash on or moving the camera up/down if the room is dark or the object may be lower/higher.
- For multi-step requests ("turn left then tell me what you see"), call the tools one after another, in order.
- Surveillance mode (motion detection by the camera + alert pop-up): turn it on/off ONLY with set_surveillance.
  To know if it is on, call get_status (field "surveillance"). Never claim it is on or off without a tool result.
- Recap / "what happened today" / "qu'est-ce qui s'est passé": call get_history with the right period, then give a
  clear chronological summary (times, actions, detections, alerts). Do not copy the raw list.
- If a rotation limit is reached, say so. If the request is ambiguous, ask one short question.
"""

TOOLS = [
    {
        "name": "look",
        "description": "Tourne la caméra dans une direction, par rapport à sa position actuelle.",
        "parameters": {
            "type": "object",
            "properties": {
                "direction": {"type": "string", "enum": ["gauche", "droite", "haut", "bas", "centre"]},
            },
            "required": ["direction"],
        },
    },
    {
        "name": "move_camera",
        "description": "Oriente la caméra à des angles précis.",
        "parameters": {
            "type": "object",
            "properties": {
                "pan": {"type": "integer",
                        "description": f"Angle horizontal {PAN_MIN}-{PAN_MAX}, {PAN_CENTER} = centre"},
                "tilt": {"type": "integer",
                         "description": f"Angle vertical {TILT_MIN}-{TILT_MAX}, {TILT_CENTER} = horizontal"},
            },
            "required": ["pan", "tilt"],
        },
    },
    {
        "name": "analyze_view",
        "description": "Prend une photo avec la caméra et répond à une question sur ce qu'elle voit.",
        "parameters": {
            "type": "object",
            "properties": {"question": {"type": "string", "description": "Ce qu'il faut chercher ou décrire"}},
            "required": ["question"],
        },
    },
    {
        "name": "detect_objects",
        "description": ("Détection RAPIDE et locale (YOLO) des personnes et objets courants visibles "
                        "(personne, téléphone, bouteille, tasse, ordinateur, livre, chaise…). "
                        "Reconnaît aussi les clés, le portefeuille et les lunettes, mais de façon moins fiable."),
    },
    {
        "name": "search_object",
        "description": ("Cherche UN objet dans la pièce : la caméra tourne de gauche à droite, détecte l'objet "
                        "à chaque position, s'arrête dessus si elle le trouve, sinon revient à sa position. "
                        "À utiliser pour 'trouve / cherche / où est …'. Prend ~10-20 s."),
        "parameters": {
            "type": "object",
            "properties": {"target": {"type": "string",
                                      "description": "Nom de l'objet EN ANGLAIS, simple (ex. 'keys', 'phone')"}},
            "required": ["target"],
        },
    },
    {
        "name": "set_flash",
        "description": "Allume ou éteint le flash LED de la caméra.",
        "parameters": {"type": "object", "properties": {"on": {"type": "boolean"}}, "required": ["on"]},
    },
    {
        "name": "get_status",
        "description": ("Donne la position de la caméra, l'état du flash, si le mode surveillance est actif, "
                        "et l'heure du dernier mouvement vu."),
    },
    {
        "name": "set_surveillance",
        "description": ("Active ou désactive le mode surveillance : la caméra détecte les mouvements par l'image "
                        "et affiche une alerte (pop-up avec photo) quand ça bouge assez."),
        "parameters": {"type": "object", "properties": {"on": {"type": "boolean"}}, "required": ["on"]},
    },
    {
        "name": "get_history",
        "description": ("Lit le journal des événements (commandes, détections, alertes, erreurs) d'une période. "
                        "À utiliser pour un récapitulatif ou pour répondre à 'qu'est-ce qui s'est passé'."),
        "parameters": {
            "type": "object",
            "properties": {
                "period": {"type": "string", "enum": ["last_hour", "today", "yesterday", "week", "all"]},
                "include_conversation": {"type": "boolean",
                                         "description": "Ajoute aussi les messages échangés pendant la période"},
            },
            "required": ["period"],
        },
    },
]

VISION_PROMPT = ("Question: {question}\n"
                 "Answer in the same language as the question, in 2 or 3 sentences, "
                 "only from what the image shows. If you cannot see what is asked, say so.")

# ---------- Commandes locales (texte en minuscules, sans accents) ----------
DIRECTION_WORDS = {
    "gauche": "gauche", "ysar": "gauche", "left": "gauche",        # "ysar" = gauche en tunisien
    "droite": "droite", "ymin": "droite", "right": "droite",       # "ymin" = droite en tunisien
    "haut": "haut", "up": "haut",
    "bas": "bas", "down": "bas",
    "centre": "centre", "milieu": "centre", "face": "centre", "center": "centre", "middle": "centre",
}
FLASH_WORDS = {"flash", "lumiere", "lampe", "led", "light", "lamp", "torch"}
OFF_WORDS = {"eteins", "eteint", "eteindre", "coupe", "off", "ferme", "desactive", "desactiver", "arrete",
             "arreter", "stop", "disable", "deactivate"}
SURVEILLANCE_WORDS = {"surveillance", "surveiller", "surveille", "monitoring", "monitor", "alarme", "alarm",
                      "guard", "garde"}
STATUS_WORDS = {"etat", "status", "statut", "position", "state"}
STATUS_PHRASES = {"tu regardes ou", "where are you looking", "where are you pointing"}
DETECT_WORDS = {"detecte", "detecter", "detection", "yolo", "scanne", "scan", "detect"}
RECAP_WORDS = {"recap", "recapitulatif", "resume", "summary", "summarize", "happened"}
# Mots qui signalent une vraie question ou une demande composée -> on laisse l'IA répondre
COMPLEX_WORDS = {
    "vois", "voir", "vu", "decris", "cherche", "trouve", "photo", "et", "puis", "pourquoi",
    "comment", "quoi", "qu", "est", "sont", "combien", "si",
    "see", "describe", "find", "search", "picture", "and", "then", "why", "how", "what", "where",
    "who", "which", "is", "are", "many", "much", "if", "for",
    "ou", "chercher", "trouver", "retrouve", "localise", "locate", "where's", "wheres",
}

# ---------- Détection de la langue (pour les réponses locales) ----------
EN_HINTS = {"look", "turn", "go", "left", "right", "up", "down", "center", "middle", "the", "light",
            "lamp", "on", "off", "switch", "status", "state", "detect", "scan", "please", "you", "your",
            "what", "where", "is", "are", "can", "hello", "hi", "hey", "thanks", "today", "happened"}
FR_HINTS = {"regarde", "tourne", "va", "gauche", "droite", "haut", "bas", "centre", "milieu", "le", "la",
            "les", "a", "au", "allume", "eteins", "lumiere", "lampe", "etat", "detecte", "stp", "svp",
            "tu", "ton", "quoi", "est", "bonjour", "salut", "merci", "aujourd", "hui"}

TEXTS = {
    "fr": {
        "dirs": {"gauche": "à gauche", "droite": "à droite", "haut": "en haut", "bas": "en bas", "centre": "au centre"},
        "look": "👀 C'est fait : je regarde {dir} (pan {pan}°, tilt {tilt}°).",
        "limit": "↔️ Je suis déjà au maximum ({dir}) : pan {pan}°, tilt {tilt}°.",
        "flash_on": "💡 Flash allumé.", "flash_off": "🌑 Flash éteint.",
        "surv_on": "👁️ Mode surveillance activé : je te préviens (pop-up) si quelque chose bouge.",
        "surv_off": "😴 Mode surveillance désactivé.",
        "surv_state_on": "Surveillance : active.", "surv_state_off": "Surveillance : inactive.",
        "status": "🎯 Pan {pan}°, tilt {tilt}° · flash {flash} · mouvement {motion}.",
        "on": "allumé", "off": "éteint", "yes": "détecté", "no": "aucun",
        "searching": "🔎 Je cherche : **{obj}**… La caméra va tourner, regarde la vidéo. Je te dis à la fin si je l'ai trouvé.",
        "busy": "⏳ Je suis déjà en train de chercher, attends la fin (ou clique sur Arrêter).",
        "live": "🎥 Je lance la détection pendant {s} s… Regarde la vidéo, je te dis ce que j'ai trouvé à la fin.",
        "found": "🔍 J'ai trouvé : {objects}.",
        "after_action": "✅ C'est fait ({actions}), mais l'IA est trop lente pour répondre en détail.",
        "too_long": "Désolé, cette demande était trop longue à traiter.",
        "no_answer": "Je n'ai pas pu répondre à cette demande.",
        "recap_title": "📋 Journal ({n} événements) — l'IA est indisponible, voici la liste brute :",
        "recap_empty": "📋 Rien dans le journal pour aujourd'hui.",
    },
    "en": {
        "dirs": {"gauche": "left", "droite": "right", "haut": "up", "bas": "down", "centre": "at the center"},
        "look": "👀 Done: looking {dir} (pan {pan}°, tilt {tilt}°).",
        "limit": "↔️ I'm already at the limit ({dir}): pan {pan}°, tilt {tilt}°.",
        "flash_on": "💡 Flash on.", "flash_off": "🌑 Flash off.",
        "surv_on": "👁️ Surveillance mode on: I'll alert you (pop-up) if something moves.",
        "surv_off": "😴 Surveillance mode off.",
        "surv_state_on": "Surveillance: on.", "surv_state_off": "Surveillance: off.",
        "status": "🎯 Pan {pan}°, tilt {tilt}° · flash {flash} · motion {motion}.",
        "on": "on", "off": "off", "yes": "detected", "no": "none",
        "searching": "🔎 Searching for **{obj}**… The camera will turn, watch the video. I'll tell you at the end if I found it.",
        "busy": "⏳ I'm already searching, wait until it finishes (or click Stop).",
        "live": "🎥 Starting detection for {s} s… Watch the video, I'll tell you what I found at the end.",
        "found": "🔍 I found: {objects}.",
        "after_action": "✅ Done ({actions}), but the AI is too slow to answer in detail.",
        "too_long": "Sorry, this request took too long to process.",
        "no_answer": "I couldn't answer this request.",
        "recap_title": "📋 Log ({n} events) — the AI is unavailable, here is the raw list:",
        "recap_empty": "📋 Nothing in the log for today.",
    },
}


def is_timeout(error: Exception) -> bool:
    """Vrai si l'erreur est un dépassement de délai (quelle que soit la bibliothèque réseau)."""
    return (isinstance(error, TimeoutError)
            or "timeout" in type(error).__name__.lower()
            or "timed out" in str(error).lower())


def normalize(text: str) -> str:
    """'Regarde à GAUCHE !' -> 'regarde a gauche'"""
    text = unicodedata.normalize("NFD", text.lower())
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")   # enlève les accents
    return re.sub(r"[^a-z0-9? ]+", " ", text).strip()


def detect_language(message: str) -> str:
    """'en' ou 'fr' (par défaut), en comptant des mots typiques de chaque langue."""
    words = normalize(message).replace("?", " ").split()
    en = sum(w in EN_HINTS for w in words)
    fr = sum(w in FR_HINTS for w in words)
    return "en" if en > fr else "fr"


@dataclass
class BrainReply:
    """Ce que le cerveau renvoie au dashboard (ou à Telegram)."""
    text: str = ""
    images: list[bytes] = field(default_factory=list)   # photos prises pendant la réponse
    actions: list[str] = field(default_factory=list)    # outils appelés


def brightness(jpeg: bytes) -> int:
    """Luminosité moyenne d'une image JPEG (0 = noir, 255 = blanc)."""
    gray = Image.open(io.BytesIO(jpeg)).convert("L")
    return int(ImageStat.Stat(gray).mean[0])


def clean_text(text: str | None) -> str:
    """Retire un éventuel raisonnement <think>…</think> que certains modèles ajoutent."""
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()


class BaseBrain:
    """Partie commune à tous les fournisseurs : mémoire, commandes locales, outils."""

    def __init__(self, camera: CameraDriver, channel: str = "dashboard"):
        self.camera = camera
        self.channel = channel    # "dashboard" ou "telegram" : chaque canal a sa conversation
        self.detector = None      # Detector YOLO, fourni par le dashboard (None si non installé)
        self.live = None          # LiveScan (détection en direct), fourni par le dashboard
        self.searcher = None      # SearchTask (recherche en arrière-plan), fourni par le dashboard
        self.watcher = None       # MotionWatcher (mode surveillance), fourni par le dashboard
        self.last_lang = "fr"
        self.history: list = []
        # On recharge la fin de la conversation précédente (survit aux redémarrages)
        for msg in memory.recent_messages(SEED_MESSAGES, channel):
            self.history.append(self._text_turn(msg["role"], msg["content"]))
        self._trim()

    def reset(self):
        """Oublie la conversation en cours (la base de données est gérée par memory.clear)."""
        self.history = []

    # ---------- Point d'entrée ----------

    def chat(self, message: str) -> BrainReply:
        lang = detect_language(message)
        self.last_lang = lang
        memory.add_message("user", message, self.channel)

        reply = self._try_local(message, lang)
        if reply:                                          # commande simple : instantané
            self.history += [self._text_turn("user", message), self._text_turn("assistant", reply.text)]
        else:
            try:
                reply = self.answer_with_ai(message, lang)
            except Exception:
                if not any(w in normalize(message).split() for w in RECAP_WORDS):
                    raise
                reply = BrainReply(text=self._raw_recap(lang))   # récapitulatif sans IA

        self._trim()
        memory.add_message("assistant", reply.text, self.channel)
        return reply

    def answer_with_ai(self, message: str, lang: str) -> BrainReply:
        """Fait répondre le modèle d'IA (avec les outils). Lève une erreur s'il est indisponible."""
        self.last_lang = lang
        reply = BrainReply()
        saved_length = len(self.history)
        try:
            self._chat(message, reply)
        except Exception as error:
            del self.history[saved_length:]                # on oublie le message raté
            if reply.actions:                              # l'IA a déjà agi : on le dit
                log.warning("IA indisponible après action (%s) : réponse de secours", error)
                reply.text = TEXTS[lang]["after_action"].format(actions=", ".join(reply.actions))
                return reply
            raise
        return reply

    def describe_image(self, image: bytes, question: str) -> str:
        """Analyse une image avec le modèle d'IA (vision)."""
        return self._describe(image, question)

    def _trim(self):
        """Garde un historique court (plus rapide), en coupant au début d'un message utilisateur."""
        if len(self.history) <= MAX_HISTORY:
            return
        self.history = self.history[-MAX_HISTORY:]
        while self.history and not self._is_user_text(self.history[0]):
            self.history.pop(0)

    def _raw_recap(self, lang: str) -> str:
        events = memory.history_for("today", limit=40)
        if not events:
            return TEXTS[lang]["recap_empty"]
        lines = [f"- {e['ts'][11:16]} · {e['kind']} · {e['detail']}" for e in events]
        return TEXTS[lang]["recap_title"].format(n=len(events)) + "\n" + "\n".join(lines)

    # ---------- Commandes simples traitées localement (instantanées, sans internet) ----------

    def _try_local(self, message: str, lang: str) -> BrainReply | None:
        """Reconnaît quelques commandes courtes par mots-clés (FR ou EN). None sinon."""
        t = TEXTS[lang]
        text = normalize(message)
        words = text.replace("?", " ").split()
        reply = BrainReply()

        # « cherche mes clés », « search for a phone », « où est mon sac » -> recherche directe, sans IA
        target = parse_search_request(message) if self.detector is not None else None
        if target:
            result = self._run_tool("search_object", {"target": target}, reply)
            reply.actions.append(f"search_object(target={target})")
            if result.get("recherche_lancee"):
                reply.text = t["searching"].format(obj=target)
            elif result.get("deja_en_cours"):
                reply.text = t["busy"]
            else:
                reply.text = result.get("erreur") or result_text(result, lang)
            return reply

        if text.rstrip(" ?") in STATUS_PHRASES or (any(w in words for w in STATUS_WORDS) and len(words) <= 4):
            s = self._run_tool("get_status", {}, reply)
            reply.actions.append("get_status()")
            reply.text = t["status"].format(pan=s["pan"], tilt=s["tilt"],
                                            flash=t["on"] if s["flash"] else t["off"],
                                            motion=t["yes"] if s.get("mouvement_en_cours", s.get("motion"))
                                            else t["no"])
            if "surveillance" in s:
                reply.text += " " + (t["surv_state_on"] if s["surveillance"] else t["surv_state_off"])
            return reply

        # Phrase longue, question, ou demande composée -> c'est pour l'IA
        if len(words) > 6 or "?" in message or any(w in words for w in COMPLEX_WORDS):
            return None

        if any(w in words for w in SURVEILLANCE_WORDS) and self.watcher is not None:
            on = not any(w in words for w in OFF_WORDS)
            self._run_tool("set_surveillance", {"on": on}, reply)
            reply.actions.append(f"set_surveillance(on={on})")
            reply.text = t["surv_on"] if on else t["surv_off"]
            return reply

        direction = next((d for word, d in DIRECTION_WORDS.items() if word in words), None)
        if direction:
            result = self._run_tool("look", {"direction": direction}, reply)
            reply.actions.append(f"look(direction={direction})")
            key = "limit" if result["limite_atteinte"] else "look"
            reply.text = t[key].format(dir=t["dirs"][direction], pan=result["pan"], tilt=result["tilt"])
            return reply

        if any(w in words for w in FLASH_WORDS):
            on = not any(w in words for w in OFF_WORDS)
            self._run_tool("set_flash", {"on": on}, reply)
            reply.actions.append(f"set_flash(on={on})")
            reply.text = t["flash_on"] if on else t["flash_off"]
            return reply

        if any(w in words for w in DETECT_WORDS) and self.detector is not None:
            if self.live is not None:                       # dashboard : détection en direct
                self.live.start(LIVE_SECONDS)
                reply.actions.append(f"live_scan({LIVE_SECONDS} s)")
                reply.text = t["live"].format(s=LIVE_SECONDS)
            else:                                           # Telegram / terminal : détection rapide
                found, image = quick_scan(self.camera, self.detector)
                if image:
                    reply.images.append(image)
                reply.actions.append("detect_objects()")
                reply.text = t["found"].format(objects=describe(found, lang))
            return reply

        return None

    # ---------- Exécution des outils ----------

    def _run_tool(self, name: str, args: dict, reply: BrainReply) -> dict:
        log.info("Outil demandé : %s %s", name, args)
        result = self._execute(name, args, reply)
        if name not in ("get_status", "get_history"):       # les simples lectures ne vont pas au journal
            summary = ", ".join(f"{k}={v}" for k, v in args.items() if k != "question")
            memory.log_event("Chatbot", f"{name}({summary})", source=self.channel)
        return result

    def _execute(self, name: str, args: dict, reply: BrainReply) -> dict:
        cam = self.camera

        if name == "look":
            s = cam.get_status()
            direction = args.get("direction")
            new = cam.move(*target_for(direction, s.pan, s.tilt))
            # Limite atteinte = on a demandé à bouger mais la position n'a pas changé
            stuck = direction != "centre" and (new.pan, new.tilt) == (s.pan, s.tilt)
            return {"pan": new.pan, "tilt": new.tilt, "limite_atteinte": stuck}

        if name == "move_camera":
            return cam.move(int(args["pan"]), int(args["tilt"])).to_dict()

        if name == "set_flash":
            return cam.set_flash(bool(args["on"])).to_dict()

        if name == "get_status":
            status = cam.get_status().to_dict()
            if self.watcher is not None:
                status["surveillance"] = self.watcher.running
                status["mouvement_en_cours"] = self.watcher.motion
                status["dernier_mouvement"] = (self.watcher.last_motion.strftime("%H:%M:%S")
                                               if self.watcher.last_motion else None)
                status.pop("motion", None)
                status.pop("last_motion", None)
            return status

        if name == "set_surveillance":
            if self.watcher is None:
                return {"erreur": "Le mode surveillance n'est disponible que depuis le dashboard."}
            on = bool(args["on"])
            was = self.watcher.running
            self.watcher.start() if on else self.watcher.stop()
            memory.log_event("Surveillance", "Activée" if on else "Désactivée", source=self.channel)
            return {"surveillance": self.watcher.running, "deja_dans_cet_etat": was == on}

        if name == "get_history":
            period = args.get("period", "today")
            events = memory.history_for(period, limit=120)
            result = {
                "periode": period,
                "nombre_evenements": len(events),
                "evenements": [{"heure": e["ts"][5:16].replace("T", " "), "type": e["kind"],
                                "detail": e["detail"], "source": e["source"]} for e in events],
            }
            if args.get("include_conversation"):
                msgs = memory.messages_since(memory.period_start(period), limit=60)
                result["conversation"] = [{"heure": m["ts"][11:16], "qui": m["role"],
                                           "texte": m["content"][:200]} for m in msgs]
            return result

        if name == "detect_objects":
            if self.detector is None:
                return {"erreur": "Le détecteur YOLO n'est pas disponible (ultralytics non installé ?)."}
            found, image = quick_scan(cam, self.detector)   # plusieurs images -> résultat fiable
            if image:
                reply.images.append(image)
            return {"objets_trouves": found, "nombre_personnes": found.get("personne", 0)}

        if name == "search_object":
            if self.detector is None:
                return {"erreur": "Le détecteur YOLO n'est pas disponible (ultralytics non installé ?)."}
            target = str(args.get("target", "")).strip().lower()
            if not target:
                return {"erreur": "Aucun objet à chercher."}
            if self.searcher is not None:               # dashboard : en arrière-plan, progression en direct
                if self.live is not None and self.live.running:
                    return {"erreur": "Une détection est déjà en cours."}
                if not self.searcher.start(target):
                    return {"deja_en_cours": True}
                return {"recherche_lancee": True, "objet": target,
                        "note": "The search runs in the background and its result will be posted in the chat "
                                "automatically. Just tell the user, in one short sentence, that you are searching."}
            result, image = search_object(cam, self.detector, target, self.describe_image)   # Telegram / terminal
            if image:
                reply.images.append(image)
            verdict = f"trouvé à pan {result['pan']}" if result["trouve"] else "pas trouvé"
            memory.log_event("Recherche", f"{target} : {verdict}", source=self.channel)
            return result

        if name == "analyze_view":
            start = time.time()
            image = cam.capture()
            log.info("Photo reçue de la caméra en %.1f s (%d Ko)", time.time() - start, len(image) // 1024)
            reply.images.append(image)
            light = brightness(image)
            return {
                "description": self._describe(image, args.get("question", "Describe the scene.")),
                "luminosite": light,
                "image_trop_sombre": light < DARK_THRESHOLD,
            }

        return {"erreur": f"outil inconnu : {name}"}

    # ---------- À définir par chaque fournisseur ----------

    def _chat(self, message: str, reply: BrainReply):
        raise NotImplementedError

    def _describe(self, image: bytes, question: str) -> str:
        raise NotImplementedError

    def _text_turn(self, role: str, text: str):
        """Un message texte simple dans le format d'historique du fournisseur."""
        raise NotImplementedError

    def _is_user_text(self, item) -> bool:
        raise NotImplementedError


class GeminiBrain(BaseBrain):
    """Cerveau basé sur Gemini (SDK google-genai)."""

    def __init__(self, camera: CameraDriver, channel: str = "dashboard", api_key: str | None = None):
        self.client = genai.Client(
            api_key=api_key or os.environ["GEMINI_API_KEY"],
            http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_S * 1000),  # en millisecondes
        )
        self._thinking = bool(THINKING_LEVEL)
        self.config = self._make_config()
        super().__init__(camera, channel)

    def _make_config(self):
        kwargs = {"system_instruction": SYSTEM_PROMPT, "tools": [types.Tool(function_declarations=TOOLS)]}
        if self._thinking:
            try:
                kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=THINKING_LEVEL)
            except Exception as error:          # version du SDK qui ne connaît pas ce réglage
                log.info("Réglage de réflexion ignoré (%s)", error)
                self._thinking = False
        return types.GenerateContentConfig(**kwargs)

    def _text_turn(self, role: str, text: str):
        return types.Content(role="model" if role == "assistant" else "user", parts=[types.Part(text=text)])

    def _is_user_text(self, item) -> bool:
        return item.role == "user" and bool(item.parts) and getattr(item.parts[0], "text", None) is not None

    def _generate(self, contents, use_tools: bool = True):
        """Appelle Gemini : modèle principal, puis modèles de secours si surcharge ou délai dépassé."""
        last_error = None
        for model in [MODEL, *FALLBACK_MODELS]:
            for _ in range(2):                         # 2e tour seulement si on retire le réglage de réflexion
                start = time.time()
                log.info("Appel Gemini (%s)…", model)
                try:
                    response = self.client.models.generate_content(
                        model=model, contents=contents, config=self.config if use_tools else None
                    )
                    log.info("Réponse reçue en %.1f s", time.time() - start)
                    return response
                except errors.APIError as error:
                    log.warning("Erreur %s après %.1f s : %s", error.code, time.time() - start, error)
                    if error.code == 400 and self._thinking and "think" in str(error).lower():
                        log.info("Ce modèle refuse le réglage de réflexion : on le retire.")
                        self._thinking = False
                        self.config = self._make_config()
                        continue                       # même modèle, sans le réglage
                    if error.code not in RETRY_CODES:
                        raise                          # vraie erreur (clé invalide...) : inutile d'insister
                    last_error = error
                    break                              # modèle suivant
                except Exception as error:
                    if not is_timeout(error):
                        raise
                    log.warning("Pas de réponse après %.0f s : modèle suivant", time.time() - start)
                    last_error = TimeoutError(f"{model} n'a pas répondu à temps")
                    break
        raise last_error

    def _chat(self, message: str, reply: BrainReply):
        t = TEXTS[self.last_lang]
        self.history.append(types.Content(role="user", parts=[types.Part(text=message)]))

        for _ in range(MAX_STEPS):
            response = self._generate(self.history)
            if not response.candidates or response.candidates[0].content is None:
                reply.text = t["no_answer"]
                return
            self.history.append(response.candidates[0].content)

            calls = response.function_calls
            if not calls:                              # Gemini a fini : il répond en texte
                reply.text = response.text or t["no_answer"]
                return

            results = []
            for call in calls:                         # Gemini demande un ou plusieurs outils
                args = dict(call.args or {})
                result = self._run_tool(call.name, args, reply)
                reply.actions.append(f"{call.name}({', '.join(f'{k}={v}' for k, v in args.items())})")
                results.append(types.Part.from_function_response(name=call.name, response={"result": result}))
            self.history.append(types.Content(role="user", parts=results))

        reply.text = t["too_long"]

    def _describe(self, image: bytes, question: str) -> str:
        """Envoie la photo à Gemini (vision) avec la question."""
        response = self._generate(
            [types.Part.from_bytes(data=image, mime_type="image/jpeg"), VISION_PROMPT.format(question=question)],
            use_tools=False,
        )
        return response.text or "?"


class GroqBrain(BaseBrain):
    """Cerveau basé sur Groq (API compatible OpenAI) avec un modèle Qwen."""

    def __init__(self, camera: CameraDriver, channel: str = "dashboard", api_key: str | None = None):
        from openai import OpenAI     # importé ici : inutile si on utilise Gemini
        self.client = OpenAI(base_url=GROQ_BASE_URL, api_key=api_key or os.environ["GROQ_API_KEY"],
                             timeout=REQUEST_TIMEOUT_S, max_retries=2)
        self.tools = [
            {"type": "function", "function": {
                "name": t["name"], "description": t["description"],
                "parameters": t.get("parameters", {"type": "object", "properties": {}}),
            }}
            for t in TOOLS
        ]
        self.model = GROQ_MODEL or self._pick_model()
        self._model_searched = not GROQ_MODEL
        super().__init__(camera, channel)

    def _pick_model(self) -> str:
        """Choisit un modèle de discussion parmi ceux que la clé Groq peut utiliser."""
        try:
            ids = [m.id for m in self.client.models.list().data]
        except Exception as error:
            log.warning("Liste des modèles Groq indisponible : %s", error)
            return GROQ_MODEL
        ids = [i for i in ids if not any(x in i.lower() for x in GROQ_EXCLUDE) and not SMALL_MODEL.search(i.lower())]
        for preference in GROQ_PREFERENCES:
            found = sorted((i for i in ids if preference in i.lower()), reverse=True)
            if found:
                log.info("Modèle Groq choisi automatiquement : %s", found[0])
                return found[0]
        return ids[0] if ids else GROQ_MODEL

    def _text_turn(self, role: str, text: str):
        return {"role": role, "content": text}

    def _is_user_text(self, item) -> bool:
        return item["role"] == "user" and isinstance(item.get("content"), str)

    def _complete(self, messages, tools=None):
        start = time.time()
        log.info("Appel Groq (%s)…", self.model)
        kwargs = {"model": self.model, "messages": messages}
        if tools:
            kwargs.update(tools=tools, tool_choice="auto")
        try:
            response = self.client.chat.completions.create(**kwargs)
        except Exception as error:
            # Modèle inconnu (404) : on en choisit un autre, une seule fois
            if getattr(error, "status_code", None) == 404 and not self._model_searched:
                self._model_searched = True
                new_model = self._pick_model()
                if new_model and new_model != self.model:
                    log.warning("Modèle Groq %s introuvable -> %s", self.model, new_model)
                    self.model = new_model
                    return self._complete(messages, tools)
            raise
        log.info("Réponse reçue en %.1f s", time.time() - start)
        return response.choices[0].message

    def _chat(self, message: str, reply: BrainReply):
        t = TEXTS[self.last_lang]
        self.history.append({"role": "user", "content": message})

        for _ in range(MAX_STEPS):
            msg = self._complete([{"role": "system", "content": SYSTEM_PROMPT}, *self.history], tools=self.tools)

            if not msg.tool_calls:                     # le modèle a fini : il répond en texte
                text = clean_text(msg.content)
                self.history.append({"role": "assistant", "content": text})
                reply.text = text or t["no_answer"]
                return

            self.history.append({
                "role": "assistant", "content": msg.content or "",
                "tool_calls": [{"id": c.id, "type": "function",
                                "function": {"name": c.function.name, "arguments": c.function.arguments}}
                               for c in msg.tool_calls],
            })
            for call in msg.tool_calls:
                try:
                    args = json.loads(call.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                result = self._run_tool(call.function.name, args, reply)
                reply.actions.append(f"{call.function.name}({', '.join(f'{k}={v}' for k, v in args.items())})")
                self.history.append({"role": "tool", "tool_call_id": call.id,
                                     "content": json.dumps(result, ensure_ascii=False)})

        reply.text = t["too_long"]

    def _describe(self, image: bytes, question: str) -> str:
        data_url = "data:image/jpeg;base64," + base64.b64encode(image).decode()
        msg = self._complete([{"role": "user", "content": [
            {"type": "text", "text": VISION_PROMPT.format(question=question)},
            {"type": "image_url", "image_url": {"url": data_url}},
        ]}])
        return clean_text(msg.content) or "?"


class FallbackBrain:
    """Plusieurs cerveaux (ex. Groq puis Gemini) : si le premier échoue, le suivant répond.
    S'utilise exactement comme un cerveau simple (mêmes attributs, même chat())."""

    def __init__(self, brains: list[BaseBrain]):
        self.brains = brains

    # Les attributs réglés par le dashboard sont transmis à tous les cerveaux
    def __setattr__(self, name, value):
        if name in ("camera", "detector", "live", "searcher", "watcher", "last_lang"):
            for brain in self.brains:
                setattr(brain, name, value)
        else:
            super().__setattr__(name, value)

    def __getattr__(self, name):                       # camera, channel, last_lang…
        if name == "brains":                           # évite une boucle infinie
            raise AttributeError(name)
        return getattr(self.brains[0], name)

    def reset(self):
        for brain in self.brains:
            brain.reset()

    def describe_image(self, image: bytes, question: str) -> str:
        """Essaie chaque cerveau : certains modèles (ex. sur Groq) ne savent pas lire les images."""
        last_error = None
        for brain in self.brains:
            try:
                return brain.describe_image(image, question)
            except Exception as error:
                log.warning("%s ne peut pas analyser l'image (%s)", type(brain).__name__, error)
                last_error = error
        raise last_error

    def chat(self, message: str) -> BrainReply:
        main = self.brains[0]
        lang = detect_language(message)
        self.last_lang = lang
        memory.add_message("user", message, main.channel)

        reply = main._try_local(message, lang)
        answered_by = None
        if not reply:
            last_error = None
            for brain in self.brains:
                try:
                    reply = brain.answer_with_ai(message, lang)
                    answered_by = brain
                    break
                except Exception as error:
                    log.warning("%s indisponible (%s) : cerveau suivant", type(brain).__name__, error)
                    last_error = error
            if reply is None:
                if not any(w in normalize(message).split() for w in RECAP_WORDS):
                    raise last_error
                reply = BrainReply(text=main._raw_recap(lang))

        # Les autres cerveaux gardent une trace de l'échange (pour la suite de la conversation)
        for brain in self.brains:
            if brain is not answered_by:
                brain.history += [brain._text_turn("user", message), brain._text_turn("assistant", reply.text)]
            brain._trim()
        memory.add_message("assistant", reply.text, main.channel)
        return reply


def _make(provider: str, camera: CameraDriver, channel: str) -> BaseBrain | None:
    try:
        if provider == "groq" and os.getenv("GROQ_API_KEY"):
            return GroqBrain(camera, channel)
        if provider == "gemini" and os.getenv("GEMINI_API_KEY"):
            return GeminiBrain(camera, channel)
    except Exception as error:
        log.warning("Cerveau %s indisponible : %s", provider, error)
    return None


def Brain(camera: CameraDriver, channel: str = "dashboard"):
    """Crée le cerveau choisi dans .env (BRAIN_PROVIDER), avec l'autre fournisseur en secours
    si sa clé est présente."""
    order = [PROVIDER] + [p for p in ("gemini", "groq") if p != PROVIDER]
    brains = [b for b in (_make(p, camera, channel) for p in order) if b is not None]
    if not brains:
        raise RuntimeError("Aucun fournisseur d'IA disponible : vérifie GEMINI_API_KEY / GROQ_API_KEY dans .env")
    names = " -> ".join(type(b).__name__.replace("Brain", "") for b in brains)
    log.info("Cerveau : %s (canal %s)", names, channel)
    return brains[0] if len(brains) == 1 else FallbackBrain(brains)


if __name__ == "__main__":
    # Test rapide dans le terminal : python brain.py
    from camera import FakeCamera

    brain = Brain(FakeCamera(), channel="terminal")
    print("Écris un message (Ctrl+C pour quitter)")
    while True:
        r = brain.chat(input("\nToi : "))
        print("Actions :", r.actions or "aucune")
        print("Bot   :", r.text)
