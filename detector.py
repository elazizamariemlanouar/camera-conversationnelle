"""
detector.py — détection d'objets LOCALE avec YOLO11 (Ultralytics).

- Tourne sur le PC, sans internet.
- Modèle pré-entraîné sur COCO. On ne garde que les classes possibles dans une pièce
  (pas de girafe ni d'avion…) pour éviter les classes "au hasard".
  ⚠️ COCO ne contient NI les clés NI les lunettes : pour ça, on utilise le LLM vision.
- LiveScan : détection EN CONTINU pendant quelques secondes. Un objet n'est retenu que s'il
  est vu sur au moins la moitié des images -> les erreurs ponctuelles sont filtrées.
- Le fichier du modèle est téléchargé automatiquement au premier lancement.
"""

import io
import logging
import os
import threading
import time
from collections import Counter
from dataclasses import dataclass

from PIL import Image, ImageDraw, ImageFont

# yolo11s = plus précis que yolo11n (un peu plus lent). Modifiable dans .env : YOLO_MODEL=yolo11n.pt
MODEL_PATH = os.getenv("YOLO_MODEL", "yolo11s.pt")
CONFIDENCE = float(os.getenv("YOLO_CONFIDENCE", "0.5"))   # on ignore en dessous de 50 %
# Modèle "vocabulaire ouvert" : on lui donne des MOTS, il cherche ces objets (sans entraînement).
# Format dans .env : OPEN_VOCAB_WORDS=keys:clés,wallet:portefeuille,eyeglasses:lunettes
# (mot anglais pour le modèle : nom français affiché). OPEN_VOCAB_MODEL vide = désactivé.
OPEN_VOCAB_MODEL = os.getenv("OPEN_VOCAB_MODEL", "yolov8s-worldv2.pt").strip()
OPEN_VOCAB_CONFIDENCE = float(os.getenv("OPEN_VOCAB_CONFIDENCE", "0.25"))  # ce modèle est moins "sûr de lui"
SEARCH_CONFIDENCE = float(os.getenv("SEARCH_CONFIDENCE", "0.10"))  # seuil brut pendant une recherche
# Vocabulaire ouvert par défaut : objets que YOLO classique (COCO) NE connaît PAS.
# (téléphone, ordinateur, livre, bouteille, tasse, chaise, lit, sac à dos, ciseaux, télécommande…
#  sont déjà reconnus par YOLO classique : inutile de les répéter ici.)
DEFAULT_OPEN_VOCAB = ",".join([
    # --- Salle de cours / bureau ---
    "pen:stylo", "pencil:crayon", "highlighter:surligneur", "marker pen:feutre", "eraser:gomme",
    "ruler:règle", "calculator:calculatrice", "notebook:cahier", "sheet of paper:feuille",
    "sticky note:post-it", "stapler:agrafeuse", "pencil case:trousse", "glue stick:bâton de colle",
    "folder:classeur", "usb stick:clé usb", "headphones:casque", "earphones:écouteurs",
    "phone charger:chargeur", "power bank:batterie externe", "cable:câble", "desk lamp:lampe de bureau",
    "smartwatch:montre connectée", "tablet:tablette", "speaker:enceinte", "projector:projecteur",
    # --- Sac à main / poches ---
    "keys:clés", "wallet:portefeuille", "credit card:carte bancaire", "id card:carte d'identité",
    "coin:pièce de monnaie", "banknote:billet", "lipstick:rouge à lèvres", "perfume:parfum",
    "pocket mirror:miroir de poche", "hairbrush:brosse à cheveux", "comb:peigne", "hair clip:pince à cheveux",
    "tissue pack:mouchoirs", "hand cream:crème pour les mains", "hand sanitizer:gel hydroalcoolique",
    "nail polish:vernis à ongles", "makeup:maquillage", "sunglasses:lunettes de soleil",
    "eyeglasses:lunettes", "glasses case:étui à lunettes", "earbuds case:boîtier d'écouteurs",
    "watch:montre", "ring:bague", "bracelet:bracelet", "necklace:collier", "earrings:boucles d'oreilles",
    "chewing gum:chewing-gum", "medicine box:boîte de médicaments",
    # --- Chambre ---
    "pillow:oreiller", "blanket:couverture", "slippers:chaussons", "shoe:chaussure", "sneakers:baskets",
    "hanger:cintre", "jacket:veste", "hoodie:sweat à capuche", "cap:casquette", "hat:chapeau",
    "scarf:écharpe", "gloves:gants", "socks:chaussettes", "candle:bougie", "picture frame:cadre photo",
    "mirror:miroir", "fan:ventilateur", "plastic bag:sac plastique", "basket:panier", "box:boîte",
    "water bottle:gourde",
])
OPEN_VOCAB = dict(
    pair.strip().split(":", 1) for pair in
    os.getenv("OPEN_VOCAB_WORDS", DEFAULT_OPEN_VOCAB).split(",")
    if ":" in pair
)
IMAGE_SIZE = int(os.getenv("YOLO_IMGSZ", "480"))     # 480 = plus rapide que 640, assez précis
OPEN_EVERY = int(os.getenv("OPEN_VOCAB_EVERY", "3"))  # vocabulaire ouvert : 1 image sur 3 (il est lent)
STABLE_RATIO = 0.5         # un objet doit apparaître sur au moins 50 % des images analysées
LIVE_SECONDS = 6           # durée par défaut d'une détection en direct

# Seules classes COCO plausibles dans une pièce : tout le reste est ignoré
INDOOR_CLASSES = {
    "person", "cell phone", "bottle", "cup", "laptop", "book", "remote", "keyboard", "mouse",
    "tv", "chair", "couch", "bed", "dining table", "backpack", "handbag", "suitcase",
    "umbrella", "scissors", "clock", "vase", "potted plant", "cat", "dog", "bowl",
    "wine glass", "teddy bear", "toothbrush", "spoon", "fork", "knife", "sink",
    "refrigerator", "microwave", "tie", "apple", "banana", "orange", "sandwich", "donut", "cake",
    "sports ball", "frisbee", "baseball bat", "tennis racket", "skateboard", "hair drier",
}

log = logging.getLogger("brain")

# Traduction des classes COCO les plus utiles pour le projet (les autres restent en anglais)
FRENCH = {
    "person": "personne", "cell phone": "téléphone", "bottle": "bouteille", "cup": "tasse",
    "laptop": "ordinateur portable", "book": "livre", "remote": "télécommande",
    "keyboard": "clavier", "mouse": "souris", "tv": "écran", "chair": "chaise",
    "couch": "canapé", "bed": "lit", "dining table": "table", "backpack": "sac à dos",
    "handbag": "sac à main", "suitcase": "valise", "umbrella": "parapluie",
    "scissors": "ciseaux", "clock": "horloge", "vase": "vase", "potted plant": "plante",
    "cat": "chat", "dog": "chien", "bowl": "bol", "spoon": "cuillère", "fork": "fourchette",
    "knife": "couteau", "wine glass": "verre", "teddy bear": "peluche", "toothbrush": "brosse à dents",
    "refrigerator": "réfrigérateur", "microwave": "micro-ondes", "sink": "évier", "tie": "cravate",
    "apple": "pomme", "banana": "banane", "orange": "orange", "sandwich": "sandwich", "donut": "beignet",
    "cake": "gâteau", "sports ball": "ballon", "frisbee": "frisbee", "baseball bat": "batte",
    "tennis racket": "raquette", "skateboard": "skateboard", "hair drier": "sèche-cheveux",
}


@dataclass
class Detection:
    label: str                         # nom COCO (anglais)
    name: str                          # nom affiché (français)
    confidence: float                  # 0 à 1
    box: tuple[int, int, int, int]     # (x1, y1, x2, y2) en pixels
    source: str = "coco"               # "coco" (YOLO classique) ou "open" (vocabulaire ouvert)


class Detector:
    def __init__(self, model_path: str = MODEL_PATH, confidence: float = CONFIDENCE):
        from ultralytics import YOLO   # importé ici : le reste du projet marche sans YOLO installé
        start = time.time()
        self.model = YOLO(model_path)
        self.confidence = confidence
        self.class_ids = [i for i, name in self.model.names.items() if name in INDOOR_CLASSES]
        self._lock = threading.Lock()  # le modèle ne doit pas servir à deux détections en même temps
        log.info("YOLO (%s) chargé en %.1f s, %d classes gardées", model_path,
                 time.time() - start, len(self.class_ids))

        # Deuxième modèle : vocabulaire ouvert (clés, portefeuille, lunettes…)
        self.open_model = None
        self._search_target = None     # mot sur lequel le modèle de recherche est réglé
        self._search_model = None
        if OPEN_VOCAB_MODEL and OPEN_VOCAB:
            try:
                from ultralytics import YOLOWorld
                start = time.time()
                self.open_model = YOLOWorld(OPEN_VOCAB_MODEL)
                self.open_model.set_classes(list(OPEN_VOCAB))
                log.info("Vocabulaire ouvert (%s) chargé en %.1f s : %s", OPEN_VOCAB_MODEL,
                         time.time() - start, ", ".join(OPEN_VOCAB.values()))
            except Exception as error:
                log.warning("Vocabulaire ouvert indisponible (%s) : on continue sans.", error)
                self.open_model = None

        # Le modèle des recherches est chargé TOUT DE SUITE, en arrière-plan (sinon la 1re recherche
        # attend ~15 s le chargement de YOLO-World + CLIP). Le dashboard s'affiche sans attendre.
        if OPEN_VOCAB_MODEL:
            threading.Thread(target=self._warm_up_search, daemon=True).start()

    def _warm_up_search(self):
        start = time.time()
        with self._lock:
            self._get_search_model("keys")
        log.info("Modèle de recherche prêt en %.1f s", time.time() - start)

    def detect(self, jpeg: bytes, use_open: bool = True) -> list[Detection]:
        """Détecte les objets d'une image JPEG. Résultat trié par confiance décroissante.
        use_open=False : seulement YOLO classique (plus rapide)."""
        image = Image.open(io.BytesIO(jpeg)).convert("RGB")
        start = time.time()
        with self._lock:
            result = self.model.predict(image, conf=self.confidence, classes=self.class_ids,
                                        imgsz=IMAGE_SIZE, verbose=False)[0]
            coco_time = time.time() - start
            open_result = None
            if use_open and self.open_model is not None:
                open_result = self.open_model.predict(image, conf=OPEN_VOCAB_CONFIDENCE,
                                                      imgsz=IMAGE_SIZE, verbose=False)[0]

        detections = []
        for box in result.boxes:
            label = result.names[int(box.cls)]
            x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
            detections.append(Detection(label, FRENCH.get(label, label), float(box.conf), (x1, y1, x2, y2)))
        if open_result is not None:
            for box in open_result.boxes:
                label = open_result.names[int(box.cls)]
                x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
                detections.append(Detection(label, OPEN_VOCAB.get(label, label), float(box.conf),
                                            (x1, y1, x2, y2), source="open"))

        log.info("YOLO : %d objet(s) en %.2f s (classique %.2f s%s)", len(detections), time.time() - start,
                 coco_time, ", + vocabulaire ouvert" if open_result is not None else "")
        return sorted(detections, key=lambda d: d.confidence, reverse=True)


    # ---------- Recherche d'UN objet précis ----------

    def detect_target(self, jpeg: bytes, target: str) -> list[Detection]:
        """Cherche un seul objet (mot anglais, ex. 'keys'). Un 2e modèle YOLO-World, réservé aux
        recherches, est réglé sur CE mot : le vocabulaire habituel n'est jamais touché (pas de rechargement)."""
        target = target.lower().strip()
        image = Image.open(io.BytesIO(jpeg)).convert("RGB")
        found = []
        with self._lock:
            # 1) YOLO classique, SEULEMENT si l'objet fait partie de ses classes (ex. 'cell phone')
            coco_ids = [i for i in self.class_ids if _same_object(target, self.model.names[i])]
            if coco_ids:
                result = self.model.predict(image, conf=self.confidence, classes=coco_ids,
                                            imgsz=IMAGE_SIZE, verbose=False)[0]
                for box in result.boxes:
                    label = result.names[int(box.cls)]
                    x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
                    found.append(Detection(label, FRENCH.get(label, label), float(box.conf), (x1, y1, x2, y2)))
            # 2) Vocabulaire ouvert réglé sur le seul mot cherché
            model = self._get_search_model(target)
            if model is not None:
                # Un seul mot cherché : seuil plus bas que d'habitude (le tri se fait ensuite dans search.py)
                result = model.predict(image, conf=SEARCH_CONFIDENCE, imgsz=IMAGE_SIZE, verbose=False)[0]
                for box in result.boxes:
                    x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
                    found.append(Detection(target, OPEN_VOCAB.get(target, target), float(box.conf),
                                           (x1, y1, x2, y2), source="open"))
        return sorted(found, key=lambda d: d.confidence, reverse=True)

    def _get_search_model(self, target: str):
        """Modèle YOLO-World des recherches, chargé à la 1re recherche, réglé une fois par mot."""
        if not OPEN_VOCAB_MODEL:
            return None
        if getattr(self, "_search_model", None) is None:
            try:
                from ultralytics import YOLOWorld
                self._search_model = YOLOWorld(OPEN_VOCAB_MODEL)
            except Exception as error:
                log.warning("Modèle de recherche indisponible : %s", error)
                self._search_model = False
        if not self._search_model:
            return None
        if self._search_target != target:
            start = time.time()
            self._search_model.set_classes([target])
            self._search_target = target
            log.info("Modèle de recherche réglé sur '%s' en %.1f s", target, time.time() - start)
        return self._search_model

    def end_search(self):
        """Rien à restaurer : le modèle habituel n'a pas été modifié (gardé pour compatibilité)."""


def _same_object(target: str, label: str) -> bool:
    """'phone' ~ 'cell phone', 'bag' ~ 'handbag', 'tasse' ~ 'cup'…"""
    target = target.lower()
    if target == label or target == FRENCH.get(label, "").lower():
        return True
    words = target.split()
    return label in target or (len(target) >= 3 and any(w == label or label.endswith(w) for w in words))


def summarize(detections: list[Detection]) -> dict:
    """Résumé lisible par le chatbot : combien de quoi."""
    counts = Counter(d.name for d in detections)
    return {
        "nombre_personnes": counts.get("personne", 0),
        "objets": dict(counts),
        "details": [{"nom": d.name, "confiance": round(d.confidence, 2)} for d in detections],
    }


def _english(name: str) -> str:
    """Nom français affiché -> nom anglais (pour les réponses en anglais)."""
    for en, fr in {**FRENCH, **OPEN_VOCAB}.items():
        if fr == name:
            return en
    return name


def describe(detections, lang: str = "fr") -> str:
    """'2 personnes, des clés' / '2 people, some keys'.
    Accepte une liste de Detection ou un dict {nom: nombre}."""
    counts = detections if isinstance(detections, dict) else Counter(d.name for d in detections)
    if not counts:
        return "nothing I know" if lang == "en" else "rien de connu"

    def phrase(name, n):
        if lang == "en":
            name = _english(name)
            if name == "person":
                return "1 person" if n == 1 else f"{n} people"
            if name.endswith("s"):                       # keys, eyeglasses
                return f"some {name}" if n == 1 else f"{n} {name}"
            return f"{n} {name}{'s' if n > 1 else ''}"
        if name.endswith("s"):                           # "clés", "lunettes" : déjà au pluriel
            return f"des {name}" if n == 1 else f"{n} {name}"
        return f"{n} {name}{'s' if n > 1 else ''}"

    return ", ".join(phrase(name, n) for name, n in sorted(counts.items(), key=lambda kv: -kv[1]))


def stable_objects(frames: list[Counter], ratio: float = STABLE_RATIO) -> dict:
    """Garde les objets vus sur au moins `ratio` des images.
    Le nombre retenu est celui qui revient le plus souvent (ex. 1 personne)."""
    if not frames:
        return {}
    result = {}
    for name in set().union(*frames):
        seen = [f[name] for f in frames if f[name] > 0]
        if len(seen) / len(frames) >= ratio:
            result[name] = Counter(seen).most_common(1)[0][0]
    return result


def _found(coco_frames: list[Counter], open_frames: list[Counter]) -> dict:
    """Objets stables : chaque modèle est jugé sur les images qu'il a réellement analysées."""
    return {**stable_objects(coco_frames), **stable_objects(open_frames)}


def _split(detections: list[Detection]) -> tuple[Counter, Counter]:
    coco = Counter(d.name for d in detections if d.source == "coco")
    open_ = Counter(d.name for d in detections if d.source == "open")
    return coco, open_


def quick_scan(camera, detector, frames: int = 4) -> tuple[dict, bytes | None]:
    """Quelques photos d'affilée -> objets stables + dernière image annotée (pour le chatbot)."""
    coco_frames, open_frames, last = [], [], None
    for i in range(frames):
        jpeg = camera.capture()
        use_open = i % OPEN_EVERY == 0
        detections = detector.detect(jpeg, use_open=use_open)
        coco, open_ = _split(detections)
        coco_frames.append(coco)
        if use_open:
            open_frames.append(open_)
        last = annotate(jpeg, detections)
    return _found(coco_frames, open_frames), last


class LiveScan:
    """Détection en continu dans un thread : le dashboard affiche les images annotées,
    puis un message récapitulatif est envoyé à la fin."""

    def __init__(self, camera, detector):
        self.camera = camera
        self.detector = detector
        self._lock = threading.Lock()
        self._thread = None
        self.running = False
        self.frame: bytes | None = None        # dernière image annotée
        self.raw: bytes | None = None          # dernière image brute (pour l'analyse par l'IA)
        self.frames: list[Counter] = []        # objets (YOLO classique) vus sur chaque image
        self.open_frames: list[Counter] = []   # objets (vocabulaire ouvert), images où il a tourné
        self.duration = LIVE_SECONDS
        self.started = 0.0
        self.ended = 0.0
        self.error = ""
        self._finished = False                 # vrai une fois, à la fin d'une détection

    def start(self, duration: float = LIVE_SECONDS):
        if self.running:
            return
        with self._lock:
            self.frame, self.raw, self.frames, self.open_frames, self.error = None, None, [], [], ""
        self.duration, self.started, self._finished = duration, time.time(), False
        self.running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        log.info("Détection en direct lancée pour %.0f s", duration)

    def stop(self):
        """Arrête avant la fin prévue (le récapitulatif est quand même envoyé)."""
        self.running = False

    def _loop(self):
        i = 0
        while self.running and time.time() - self.started < self.duration:
            try:
                start = time.time()
                jpeg = self.camera.capture()
                capture_time = time.time() - start
                use_open = i % OPEN_EVERY == 0
                detections = self.detector.detect(jpeg, use_open=use_open)
                coco, open_ = _split(detections)
                with self._lock:
                    self.frame = annotate(jpeg, detections)
                    self.raw = jpeg
                    self.frames.append(coco)
                    if use_open:
                        self.open_frames.append(open_)
                log.info("Image %d : photo %.2f s, total %.2f s", i + 1, capture_time, time.time() - start)
                i += 1
            except Exception as error:          # caméra injoignable…
                self.error = str(error)
                time.sleep(0.5)
        self.running = False
        self.ended = time.time()
        self._finished = True
        log.info("Détection terminée : %d images, trouvé : %s", len(self.frames), describe(self.found()))

    @property
    def elapsed(self) -> float:
        return (time.time() if self.running else self.ended) - self.started

    @property
    def n_frames(self) -> int:
        return len(self.frames)

    def found(self) -> dict:
        with self._lock:
            return _found(list(self.frames), list(self.open_frames))

    def consume_finished(self) -> bool:
        """Vrai UNE seule fois quand une détection vient de se terminer (pour poster le message)."""
        if self._finished:
            self._finished = False
            return True
        return False

    def summary(self, lang: str = "fr") -> str:
        found = self.found()
        if lang == "en":
            header = f"🔍 Detection finished ({self.elapsed:.0f} s, {self.n_frames} frames analysed). "
            if self.n_frames == 0:
                return header + f"I received no image from the camera. {self.error}".strip()
            if not found:
                return header + "I found nothing for sure."
            return header + f"I found: {describe(found, 'en')}."
        header = f"🔍 Détection terminée ({self.elapsed:.0f} s, {self.n_frames} images analysées). "
        if self.n_frames == 0:
            return header + f"Je n'ai reçu aucune image de la caméra. {self.error}".strip()
        if not found:
            return header + "Je n'ai rien trouvé de façon sûre."
        return header + f"J'ai trouvé : {describe(found)}."


def _font(size: int = 15):
    """Police qui gère les accents : Arial (Windows), DejaVu (Linux), sinon celle de Pillow."""
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:                     # vieille version de Pillow
        return ImageFont.load_default()


def annotate(jpeg: bytes, detections: list[Detection]) -> bytes:
    """Dessine les boîtes et les noms (en français) sur l'image."""
    image = Image.open(io.BytesIO(jpeg)).convert("RGB")
    draw = ImageDraw.Draw(image)
    font = _font()
    for d in detections:
        # rouge = personne, vert = objet du vocabulaire ouvert (clés…), bleu = autre objet
        color = (230, 57, 70) if d.label == "person" else (46, 160, 67) if d.source == "open" else (29, 161, 242)
        x1, y1, x2, y2 = d.box
        draw.rectangle((x1, y1, x2, y2), outline=color, width=3)
        text = f"{d.name} {d.confidence:.0%}"
        left, top, right, bottom = draw.textbbox((x1, y1), text, font=font)
        label_top = max(0, y1 - (bottom - top) - 4)
        draw.rectangle((x1, label_top, x1 + (right - left) + 6, label_top + (bottom - top) + 4), fill=color)
        draw.text((x1 + 3, label_top + 2), text, fill=(255, 255, 255), font=font)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=85)
    return buffer.getvalue()


if __name__ == "__main__":
    # Test : python detector.py photo.jpg   -> crée photo_yolo.jpg
    import sys

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    path = sys.argv[1] if len(sys.argv) > 1 else "test_photo.jpg"
    data = open(path, "rb").read()
    found = Detector().detect(data)
    print("Détecté :", describe(found))
    out = path.rsplit(".", 1)[0] + "_yolo.jpg"
    open(out, "wb").write(annotate(data, found))
    print("Image annotée :", out)
