"""
search.py — chercher un objet dans la pièce en faisant tourner la caméra.

Pour chaque position (de droite à gauche) :
    tourner -> attendre que l'image se stabilise -> photo -> détection ciblée de l'objet
    -> trouvé ? on s'arrête et on pointe dessus ; sinon position suivante.
Pas trouvé par YOLO : une image avec toutes les vues numérotées est envoyée à l'IA (vision).
Toujours rien : retour à la position de départ.

SearchTask fait tout ça dans un THREAD : le dashboard affiche la progression en direct
(position, image annotée) au lieu de rester bloqué sur « Je réfléchis… ».
"""

import io
import logging
import os
import re
import threading
import time
import unicodedata

from PIL import Image, ImageDraw

import camera as cam
from detector import FRENCH, OPEN_VOCAB, _font, annotate

log = logging.getLogger("brain")

PAN_OFFSETS = [-60, -30, 0, 30, 60]   # positions explorées, autour du centre (degrés)
SETTLE_S = 0.5                        # temps pour que la caméra se stabilise après un mouvement
MIN_CONFIDENCE = float(os.getenv("SEARCH_MIN_CONFIDENCE", "0.20"))  # en dessous : pas trouvé (sûr)
MAYBE_CONFIDENCE = 0.10               # entre les deux : « peut-être », l'IA vérifie cette vue en priorité


# ---------- Comprendre « cherche mes clés » / « search for a phone » sans appeler l'IA ----------

def _plain(text: str) -> str:
    text = unicodedata.normalize("NFD", text.lower())
    return "".join(c for c in text if unicodedata.category(c) != "Mn")


# Français -> anglais : les listes du détecteur + quelques mots courants en plus
FR_TO_EN = {_plain(fr): en for en, fr in {**FRENCH, **OPEN_VOCAB}.items() if fr}
FR_TO_EN.update({
    "cles": "keys", "cle": "keys", "telephone": "phone", "portable": "phone", "tel": "phone",
    "lunettes": "glasses", "portefeuille": "wallet", "sac": "bag", "stylo": "pen", "crayon": "pencil",
    "surligneur": "highlighter", "bouteille": "bottle", "tasse": "cup", "livre": "book", "montre": "watch",
    "ordinateur": "laptop", "pc": "laptop", "souris": "mouse", "chargeur": "charger", "casque": "headphones",
    "ecouteurs": "earphones", "telecommande": "remote", "cahier": "notebook", "gomme": "eraser",
    "ciseaux": "scissors", "trousse": "pencil case", "carte": "card", "parapluie": "umbrella",
    "calculatrice": "calculator", "regle": "ruler", "gourde": "water bottle", "verre": "glass",
    "personne": "person", "quelqu'un": "person", "chaise": "chair", "peluche": "teddy bear",
})

SEARCH_PATTERNS = [
    r"\b(?:search|look|looking)\s+for\s+(.+)", r"\bfind\s+(.+)", r"\bwhere\s+(?:is|are|'s)\s+(.+)",
    r"\bcherche[rsz]?\s+(.+)", r"\btrouve[rsz]?\s+(.+)", r"\bretrouve[rsz]?\s+(.+)",
    r"\bou\s+(?:est|sont)\s+(.+)", r"\blocalise[rsz]?\s+(.+)",
]
FILLER = {"a", "an", "the", "my", "your", "some", "me", "un", "une", "le", "la", "les", "l", "mon", "ma",
          "mes", "ton", "ta", "tes", "des", "du", "de", "moi", "please", "stp", "svp", "s'il", "te", "plait",
          "pour", "is", "it", "?", "!"}


def parse_search_request(message: str) -> str | None:
    """Renvoie l'objet à chercher EN ANGLAIS (ex. 'keys'), ou None si ce n'est pas une recherche
    simple qu'on sait traduire (dans ce cas, l'IA s'en charge)."""
    text = _plain(message).replace("'", " ").strip(" ?!.")
    for pattern in SEARCH_PATTERNS:
        match = re.search(pattern, text)
        if not match:
            continue
        words = [w for w in re.findall(r"[a-z]+", match.group(1)) if w not in FILLER]
        if not words or len(words) > 3:
            return None
        phrase = " ".join(words)
        if phrase in FR_TO_EN:
            return FR_TO_EN[phrase]
        if all(w in FR_TO_EN for w in words) and len(words) == 1:
            return FR_TO_EN[words[0]]
        # Déjà en anglais ? (mot connu du détecteur ou phrase anglaise)
        if re.search(r"\b(search|look|find|where)\b", text):
            return phrase
        return None
    return None


# ---------- La recherche elle-même ----------

def make_collage(views: list[tuple[int, bytes]]) -> bytes:
    """Une seule image avec toutes les vues numérotées 1, 2, 3… (pour l'IA et pour le chat)."""
    thumbs = [Image.open(io.BytesIO(jpeg)).convert("RGB").resize((320, 240)) for _, jpeg in views]
    cols = min(3, len(thumbs))
    rows = (len(thumbs) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 320, rows * 240), (30, 30, 30))
    draw = ImageDraw.Draw(sheet)
    font = _font(28)
    for i, thumb in enumerate(thumbs):
        x, y = (i % cols) * 320, (i // cols) * 240
        sheet.paste(thumb, (x, y))
        draw.rectangle((x + 6, y + 6, x + 46, y + 46), fill=(230, 57, 70))
        draw.text((x + 16, y + 10), str(i + 1), fill=(255, 255, 255), font=font)
    buffer = io.BytesIO()
    sheet.save(buffer, format="JPEG", quality=85)
    return buffer.getvalue()


def search_object(camera, detector, target: str, describe=None, progress=None,
                  should_stop=lambda: False) -> tuple[dict, bytes | None]:
    """Cherche `target` (mot anglais). describe(image, question) = vision de l'IA (optionnel).
    progress(texte, image) est appelé à chaque étape. Renvoie (résultat, image à montrer)."""
    progress = progress or (lambda text, image=None: None)
    start_time = time.time()
    start = camera.get_status()
    tilt = start.tilt
    pans = sorted({cam.clamp(cam.PAN_CENTER + o, cam.PAN_MIN, cam.PAN_MAX) for o in PAN_OFFSETS})
    views: list[tuple[int, bytes]] = []
    scores: list[float] = []
    log.info("Recherche de '%s' sur %d positions", target, len(pans))

    for i, pan in enumerate(pans, 1):
        if should_stop():
            break
        progress(f"Position {i}/{len(pans)} (pan {pan}°) : je tourne…")
        t0 = time.time()
        camera.move(pan, tilt)
        time.sleep(SETTLE_S)
        jpeg = camera.capture()
        t1 = time.time()
        progress(f"Position {i}/{len(pans)} (pan {pan}°) : j'analyse l'image…", jpeg)
        candidates = detector.detect_target(jpeg, target)
        best = candidates[0].confidence if candidates else 0.0
        found = [d for d in candidates if d.confidence >= MIN_CONFIDENCE]
        log.info("Position %d/%d pan %d : mouvement+photo %.1f s, détection %.1f s, meilleur score %.0f %% -> %s",
                 i, len(pans), pan, t1 - t0, time.time() - t1, best * 100, "TROUVÉ" if found else "non")
        views.append((pan, jpeg))
        scores.append(best)
        if found:
            image = annotate(jpeg, [found[0]])
            progress(f"✅ Trouvé à la position {i} !", image)
            return ({"trouve": True, "methode": "détection YOLO", "objet": target, "pan": pan, "tilt": tilt,
                     "confiance": round(found[0].confidence, 2), "positions_explorees": len(views),
                     "duree_s": round(time.time() - start_time, 1)}, image)
        progress(f"Position {i}/{len(pans)} : rien ici.", jpeg)

    # Pas trouvé par YOLO : l'IA regarde toutes les vues d'un coup (un seul appel)
    collage = make_collage(views) if views else None
    if describe is not None and views and not should_stop():
        progress("🧠 YOLO n'a rien trouvé, je demande à l'IA de vérifier les vues…", collage)
        hint = ""
        if scores and max(scores) >= MAYBE_CONFIDENCE:          # YOLO a un doute sur une vue : on le dit à l'IA
            hint = f" Look carefully at view {scores.index(max(scores)) + 1} first."
        question = (f"This image shows {len(views)} camera views, numbered 1 to {len(views)} in red. "
                    f"Is there a {target} in any of them (even held in a hand or partly visible)?{hint} "
                    f"Reply with ONLY the number of the view where it is best visible, or 0 if it is not "
                    f"visible in any view.")
        try:
            answer = describe(collage, question)
            match = re.search(r"\d+", answer or "")
            k = int(match.group()) if match else 0
            log.info("Réponse de l'IA pour '%s' : %r -> vue %d", target, answer, k)
            if 1 <= k <= len(views):
                pan, jpeg = views[k - 1]
                camera.move(pan, tilt)
                return ({"trouve": True, "methode": "analyse IA (vision)", "objet": target, "pan": pan,
                         "tilt": tilt, "vue": k, "positions_explorees": len(views),
                         "duree_s": round(time.time() - start_time, 1)}, jpeg)
        except Exception as error:
            log.warning("Vérification par l'IA impossible : %s", error)

    camera.move(start.pan, start.tilt)                           # rien trouvé : retour au départ
    return ({"trouve": False, "objet": target, "positions_explorees": len(views), "arretee": should_stop(),
             "duree_s": round(time.time() - start_time, 1)}, collage)


def side_of(pan: int, lang: str = "fr") -> str:
    """Gauche / centre / droite d'après l'angle (sur notre support : pan plus grand = gauche)."""
    if abs(pan - cam.PAN_CENTER) < 15:
        return "in the middle" if lang == "en" else "au centre"
    left = (pan > cam.PAN_CENTER) != cam.INVERT_PAN
    if lang == "en":
        return "on the left" if left else "on the right"
    return "à gauche" if left else "à droite"


EN_TO_FR = {**{en: fr for fr, en in reversed(list(FR_TO_EN.items()))}, **{en: fr for en, fr in {**FRENCH, **OPEN_VOCAB}.items() if fr},
            "phone": "téléphone", "keys": "clés", "remote": "télécommande", "earphones": "écouteurs",
            "ruler": "règle", "laptop": "ordinateur", "glass": "verre", "card": "carte"}


def result_text(result: dict, lang: str = "fr", label: str = "") -> str:
    label = label or (EN_TO_FR.get(result["objet"], result["objet"]) if lang == "fr" else result["objet"])
    if lang == "en":
        if result["trouve"]:
            how = "" if result["methode"].startswith("détection") else " (confirmed by the AI)"
            return (f"✅ Found the **{label}** {side_of(result['pan'], 'en')} (pan {result['pan']}°){how}. "
                    f"The camera is pointing at it. ({result['duree_s']:.0f} s)")
        if result.get("arretee"):
            return "⏹ Search stopped."
        return (f"❌ I didn't find any **{label}** ({result['positions_explorees']} positions checked, "
                f"{result['duree_s']:.0f} s). Try with the flash on, or move the camera up/down first.")
    if result["trouve"]:
        how = "" if result["methode"].startswith("détection") else " (confirmé par l'IA)"
        return (f"✅ J'ai trouvé : **{label}**, {side_of(result['pan'])} (pan {result['pan']}°){how}. "
                f"La caméra est tournée vers l'objet. ({result['duree_s']:.0f} s)")
    if result.get("arretee"):
        return "⏹ Recherche arrêtée."
    return (f"❌ Je n'ai pas trouvé : **{label}** ({result['positions_explorees']} positions regardées, "
            f"{result['duree_s']:.0f} s). Essaie avec le flash, ou oriente la caméra plus haut/bas avant.")


class SearchTask:
    """Recherche dans un thread, pour que le dashboard affiche la progression en direct."""

    def __init__(self, camera, detector, describe=None):
        self.camera, self.detector, self.describe = camera, detector, describe
        self.running = False
        self.target = ""
        self.status = ""
        self.frame: bytes | None = None
        self.result: dict | None = None
        self.image: bytes | None = None
        self.error = ""
        self.started = 0.0
        self._stop = False
        self._finished = False

    def start(self, target: str) -> bool:
        if self.running:
            return False
        self.target, self.status, self.frame, self.result, self.image, self.error = target, "Démarrage…", None, None, None, ""
        self._stop, self._finished, self.started, self.running = False, False, time.time(), True
        threading.Thread(target=self._run, daemon=True).start()
        return True

    def stop(self):
        self._stop = True

    def _progress(self, text, image=None):
        self.status = text
        if image:
            self.frame = image

    def _run(self):
        try:
            self.result, self.image = search_object(self.camera, self.detector, self.target, self.describe,
                                                    progress=self._progress, should_stop=lambda: self._stop)
        except Exception as error:
            log.exception("Recherche impossible")
            self.error = str(error)
            self.result = {"trouve": False, "objet": self.target, "positions_explorees": 0, "duree_s": 0,
                           "erreur": str(error)}
        self.running = False
        self._finished = True

    @property
    def elapsed(self) -> float:
        return time.time() - self.started

    def consume_finished(self) -> bool:
        if self._finished:
            self._finished = False
            return True
        return False
