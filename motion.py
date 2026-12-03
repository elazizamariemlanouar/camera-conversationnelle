"""
motion.py — détection de mouvement PAR LA CAMÉRA (remplace le capteur PIR).

Principe (« différence d'images ») :
  1. Toutes les ~1 s, une photo est prise, réduite (160x120) et passée en niveaux de gris, floutée.
  2. On la compare à la précédente : un pixel qui a beaucoup changé = pixel « en mouvement ».
  3. SEUIL : mouvement si au moins MOTION_RATIO (2 %) de l'image a changé,
     sur MOTION_FRAMES images de suite (2) -> un parasite isolé ne déclenche rien.
     Si PLUS de 60 % de l'image change d'un coup, c'est la lumière (flash, lampe) : ignoré.
  4. Ignoré pendant que la caméra tourne (recherche, détection, boutons) et 2 s après.

ALERTE (pop-up dans le dashboard, avec photo) si le mouvement dépasse ALERT_RATIO (5 % de l'image).
YOLO dit en plus s'il y a une personne (ALERT_REQUIRE_PERSON=1 : alerte SEULEMENT dans ce cas).
Puis pas de nouvelle alerte pendant ALERT_COOLDOWN_S.
"""

import io
import logging
import os
import threading
import time
from datetime import datetime

from PIL import Image, ImageChops, ImageFilter

import memory
import notify
from detector import annotate

log = logging.getLogger("brain")

INTERVAL_S = float(os.getenv("MOTION_INTERVAL", "1.0"))      # une image toutes les … secondes
MOTION_RATIO = float(os.getenv("MOTION_RATIO", "0.02"))      # part de l'image qui doit changer (2 %)
MOTION_FRAMES = int(os.getenv("MOTION_FRAMES", "2"))         # images de suite au-dessus du seuil
PIXEL_DIFF = 25                                              # écart de gris (0-255) = pixel « changé »
LIGHT_CHANGE = 0.60                                          # au-delà : changement de lumière, ignoré
HOLD_S = 5                                                   # « mouvement en cours » encore 5 s après
SETTLE_AFTER_MOVE_S = 2.0                                    # pause après un mouvement de la caméra
ALERT_COOLDOWN_S = int(os.getenv("ALERT_COOLDOWN", "60"))    # délai minimal entre deux alertes
ALERT_RATIO = float(os.getenv("ALERT_RATIO", "0.05"))        # ALERTE si au moins 5 % de l'image a bougé
ALERT_REQUIRE_PERSON = os.getenv("ALERT_REQUIRE_PERSON", "0") == "1"  # 1 = alerte seulement si YOLO voit une personne


def _small_gray(jpeg: bytes) -> Image.Image:
    return (Image.open(io.BytesIO(jpeg)).convert("L").resize((160, 120))
            .filter(ImageFilter.GaussianBlur(2)))


def changed_ratio(a: Image.Image, b: Image.Image) -> float:
    """Part des pixels qui ont changé entre deux images (0 à 1)."""
    diff = ImageChops.difference(a, b).point(lambda v: 255 if v > PIXEL_DIFF else 0)
    return diff.histogram()[255] / (diff.width * diff.height)


class MotionWatcher:
    """Tourne dans un thread tant que la surveillance est active."""

    def __init__(self, camera, detector=None, busy=lambda: False):
        self.camera = camera
        self.detector = detector
        self.busy = busy                       # vrai pendant une recherche / détection en direct
        self.running = False
        self.motion = False
        self.last_motion: datetime | None = None
        self.last_ratio = 0.0
        self.alerts: list[dict] = []           # alertes pas encore affichées par le dashboard
        self._last_alert = 0.0
        self._thread = None

    def start(self):
        if self.running:
            return
        self.running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        log.info("Surveillance (détection de mouvement par la caméra) activée")

    def stop(self):
        self.running = False
        self.motion = False

    def pop_alerts(self) -> list[dict]:
        alerts, self.alerts = self.alerts, []
        return alerts

    def _loop(self):
        previous, hits, last_hit, position, moved_at = None, 0, 0.0, None, 0.0
        while self.running:
            started = time.time()
            try:
                s = self.camera.get_status()
                if (s.pan, s.tilt) != position:             # la caméra a tourné : on repart de zéro
                    position, moved_at, previous, hits = (s.pan, s.tilt), time.time(), None, 0
                if self.busy() or time.time() - moved_at < SETTLE_AFTER_MOVE_S:
                    previous, hits = None, 0
                else:
                    jpeg = self.camera.capture()
                    current = _small_gray(jpeg)
                    if previous is not None:
                        ratio = changed_ratio(previous, current)
                        self.last_ratio = ratio
                        if MOTION_RATIO <= ratio < LIGHT_CHANGE:
                            hits += 1
                            last_hit = time.time()
                            if hits >= MOTION_FRAMES:
                                self._on_motion(jpeg, ratio)
                        else:
                            hits = 0
                    previous = current
                if self.motion and time.time() - last_hit > HOLD_S:
                    self.motion = False
                    log.info("Fin du mouvement")
            except Exception as error:
                log.warning("Surveillance : %s", error)
                previous, hits = None, 0
                time.sleep(2)
            time.sleep(max(0.0, INTERVAL_S - (time.time() - started)))

    def _on_motion(self, jpeg: bytes, ratio: float):
        self.last_motion = datetime.now()
        if not self.motion:                                 # début d'un mouvement : on le note une fois
            self.motion = True
            log.info("Mouvement détecté (%.0f %% de l'image)", ratio * 100)
            memory.log_event("Mouvement", f"Mouvement vu par la caméra ({ratio:.0%} de l'image)",
                             source="surveillance")
        if ratio < ALERT_RATIO or time.time() - self._last_alert < ALERT_COOLDOWN_S:
            return
        persons = []
        if self.detector is not None:                       # y a-t-il une PERSONNE sur la photo ?
            try:
                persons = [d for d in self.detector.detect(jpeg, use_open=False) if d.label == "person"]
            except Exception as error:
                log.warning("Vérification YOLO impossible : %s", error)
        if ALERT_REQUIRE_PERSON and not persons:
            return
        self._last_alert = time.time()
        who = f", {len(persons)} personne(s) visible(s)" if persons else ""
        text = f"⚠️ Alerte : mouvement de {ratio:.0%} de l'image à {datetime.now():%H:%M:%S}{who}"
        log.info(text)
        memory.log_event("⚠️ Alerte", text.replace("⚠️ Alerte : ", ""), source="surveillance")
        image = annotate(jpeg, persons) if persons else jpeg
        self.alerts.append({"text": text, "image": image,
                            "time": datetime.now(), "ratio": ratio, "persons": len(persons)})
        self.alerts = self.alerts[-20:]                      # personne ne les lit (bot Telegram) : on limite
        # Sur le téléphone aussi (si TELEGRAM_BOT_TOKEN et TELEGRAM_CHAT_IDS sont dans .env)
        threading.Thread(target=notify.send_alert, args=(text, image), daemon=True).start()
