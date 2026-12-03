"""
camera.py — couche "pilote" (driver) de la caméra.

Le reste du projet (cerveau, dashboard) ne parle JAMAIS directement au matériel :
il utilise uniquement les 4 méthodes de CameraDriver.

    FakeCamera  -> simulation sur le PC (photos du dossier assets/)
    RealCamera  -> plus tard : requêtes HTTP vers l'ESP32-CAM (mêmes méthodes)
"""

import io
import re
import socket
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

import requests
from PIL import Image, ImageDraw

import os
from datetime import timedelta

# Limites MESURÉES sur le support (les mêmes que dans le firmware CameraBot.ino)
PAN_MIN, PAN_MAX = 0, 180
TILT_MIN, TILT_MAX = 0, 40
PAN_CENTER = (PAN_MIN + PAN_MAX) // 2      # 90
TILT_CENTER = (TILT_MIN + TILT_MAX) // 2   # 25

PAN_STEP = 30     # degrés par "gauche" / "droite"
TILT_STEP = 10    # degrés par "haut" / "bas" (la plage du tilt est petite)

# Si "gauche" tourne à droite (ou "haut" descend), mettre 1 dans .env
INVERT_PAN = os.getenv("INVERT_PAN", "0") == "1"
INVERT_TILT = os.getenv("INVERT_TILT", "0") == "1"


def clamp(value: int, low: int, high: int) -> int:
    """Ramène une valeur dans [low, high] (ex. 250 -> 180)."""
    return max(low, min(high, int(value)))


def target_for(direction: str, pan: int, tilt: int) -> tuple[int, int]:
    """Position visée pour une direction (utilisé par le dashboard ET le chatbot)."""
    pan_sign = -1 if INVERT_PAN else 1
    tilt_sign = -1 if INVERT_TILT else 1
    if direction == "gauche":
        pan += pan_sign * PAN_STEP
    elif direction == "droite":
        pan -= pan_sign * PAN_STEP
    elif direction == "haut":
        tilt += tilt_sign * TILT_STEP
    elif direction == "bas":
        tilt -= tilt_sign * TILT_STEP
    elif direction == "centre":
        pan, tilt = PAN_CENTER, TILT_CENTER
    return clamp(pan, PAN_MIN, PAN_MAX), clamp(tilt, TILT_MIN, TILT_MAX)


@dataclass
class CameraState:
    """Tout ce que le chatbot doit savoir sur la caméra."""
    pan: int = PAN_CENTER                  # angle horizontal
    tilt: int = TILT_CENTER                # angle vertical
    flash: bool = False                    # flash allumé ?
    motion: bool = False                   # mouvement vu par la caméra (motion.py)
    last_motion: datetime | None = None    # dernier mouvement détecté

    def to_dict(self) -> dict:
        d = asdict(self)
        d["last_motion"] = self.last_motion.isoformat(timespec="seconds") if self.last_motion else None
        return d


class CameraDriver(ABC):
    """Le 'contrat' : ce que n'importe quelle caméra (fausse ou réelle) doit savoir faire."""

    @abstractmethod
    def move(self, pan: int, tilt: int) -> CameraState:
        """Oriente la caméra. Angles hors limites ramenés dans [0, 180].
        Renvoie l'état réellement atteint."""

    @abstractmethod
    def capture(self) -> bytes:
        """Prend une photo et la renvoie en JPEG."""

    @abstractmethod
    def set_flash(self, on: bool) -> CameraState:
        """Allume (True) ou éteint (False) le flash. Renvoie le nouvel état."""

    @abstractmethod
    def get_status(self) -> CameraState:
        """Renvoie l'état actuel (position, flash, mouvement)."""


class FakeCamera(CameraDriver):
    """Caméra simulée : renvoie la photo du dossier assets/ la plus proche de l'angle pan.

    Noms de fichiers attendus : pan_030.jpg, pan_060.jpg, pan_090.jpg, ...
    Sans photos, une image de test est générée.
    """

    def __init__(self, assets_dir: str = "assets"):
        self._state = CameraState()
        self._lock = threading.Lock()   # la surveillance tournera dans un autre thread
        self._photos = self._load_photos(Path(assets_dir))

    # ---- méthodes du contrat ----

    def move(self, pan: int, tilt: int) -> CameraState:
        with self._lock:
            self._state.pan = clamp(pan, PAN_MIN, PAN_MAX)
            self._state.tilt = clamp(tilt, TILT_MIN, TILT_MAX)
            return self._copy()

    def capture(self) -> bytes:
        with self._lock:
            pan, flash = self._state.pan, self._state.flash

        if self._photos:
            closest = min(self._photos, key=lambda angle: abs(angle - pan))
            image = Image.open(self._photos[closest]).convert("RGB")
        else:
            image = self._test_image(pan)

        if not flash:                       # sans flash, l'image est plus sombre
            image = image.point(lambda p: int(p * 0.6))

        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=85)
        return buffer.getvalue()

    def set_flash(self, on: bool) -> CameraState:
        with self._lock:
            self._state.flash = bool(on)
            return self._copy()

    def get_status(self) -> CameraState:
        with self._lock:
            return self._copy()

    # ---- spécifique à la simulation (n'existe pas sur la vraie caméra) ----

    def simulate_motion(self, active: bool = True) -> None:
        """Remplace le capteur PIR pendant les tests (bouton du dashboard)."""
        with self._lock:
            self._state.motion = active
            if active:
                self._state.last_motion = datetime.now()

    # ---- outils internes ----

    def _copy(self) -> CameraState:
        """Renvoie une copie : personne ne peut modifier l'état interne par erreur."""
        return CameraState(**asdict(self._state))

    @staticmethod
    def _load_photos(folder: Path) -> dict[int, Path]:
        photos = {}
        for file in folder.glob("pan_*.jpg"):
            match = re.fullmatch(r"pan_(\d+)\.jpg", file.name)
            if match:
                photos[int(match.group(1))] = file
        return photos

    @staticmethod
    def _test_image(pan: int) -> Image.Image:
        image = Image.new("RGB", (640, 480), (70, 90, 120))
        draw = ImageDraw.Draw(image)
        draw.text((250, 220), f"FAKE CAMERA  pan={pan}", fill=(255, 255, 255))
        return image


class RealCamera(CameraDriver):
    """La vraie ESP32-CAM avec NOTRE firmware (CameraBot.ino), pilotée par HTTP :
        GET /capture   GET /move?pan=&tilt=   GET /flash?on=   GET /status   (vidéo : :81/stream)
    Moteurs et flash sont réels (les mouvements sont détectés par l'image, dans motion.py).
    """

    def __init__(self, base_url: str, timeout: float = 8):
        self.configured_url = base_url.rstrip("/")   # ex. http://camerabot.local
        self.timeout = timeout
        self._state = CameraState()     # dernier état connu (si la caméra ne répond plus)
        self._lock = threading.Lock()
        self.online = False
        self._resolve()

    def _resolve(self):
        """Traduit le nom (camerabot.local) en adresse IP UNE fois, pour que chaque requête
        reste rapide. Si c'est déjà une adresse IP, rien ne change."""
        parsed = urlparse(self.configured_url)
        host = parsed.hostname or ""
        try:
            ip = socket.gethostbyname(host)
        except OSError:
            ip = host                    # nom introuvable pour l'instant : on réessaiera
        port = f":{parsed.port}" if parsed.port else ""
        self.base_url = f"{parsed.scheme}://{ip}{port}"

    @property
    def stream_url(self) -> str:
        """Flux vidéo MJPEG : même adresse, port 81, chemin /stream."""
        host = urlparse(self.base_url).hostname
        return f"http://{host}:81/stream"

    def _get(self, path: str, timeout: float | None = None, **params) -> requests.Response:
        try:
            response = requests.get(f"{self.base_url}{path}", params=params, timeout=timeout or self.timeout)
        except requests.ConnectionError:
            # La caméra a peut-être changé d'adresse IP : on cherche à nouveau son nom, une fois
            old = self.base_url
            self._resolve()
            if self.base_url == old:
                raise
            response = requests.get(f"{self.base_url}{path}", params=params, timeout=timeout or self.timeout)
        response.raise_for_status()
        return response

    def _update_from(self, data: dict) -> CameraState:
        """Met à jour l'état local avec la réponse JSON du firmware."""
        global PAN_CENTER, TILT_MIN, TILT_MAX, TILT_CENTER
        # Réglages calibrés dans l'ESP32 (/calibrate) : centre du pan, limites du tilt
        if "pan_center" in data:
            PAN_CENTER = int(data["pan_center"])
        if "tilt_min" in data and "tilt_max" in data:
            TILT_MIN, TILT_MAX = int(data["tilt_min"]), int(data["tilt_max"])
        if "tilt_center" in data:
            TILT_CENTER = int(data["tilt_center"])
        with self._lock:
            self._state.pan = int(data["pan"])
            self._state.tilt = int(data["tilt"])
            self._state.flash = bool(data["flash"])
            # Plus de capteur PIR : motion / last_motion sont remplis par motion.py (détection par l'image)
            self.online = True
            return self._copy()

    def is_online(self) -> bool:
        try:
            self._update_from(self._get("/status", timeout=3).json())
        except requests.RequestException:
            self.online = False
        return self.online

    # ---- méthodes du contrat ----

    def move(self, pan: int, tilt: int) -> CameraState:
        pan, tilt = clamp(pan, PAN_MIN, PAN_MAX), clamp(tilt, TILT_MIN, TILT_MAX)
        return self._update_from(self._get("/move", pan=pan, tilt=tilt).json())

    def capture(self) -> bytes:
        return self._get("/capture").content

    def set_flash(self, on: bool) -> CameraState:
        return self._update_from(self._get("/flash", on=1 if on else 0).json())

    def get_status(self) -> CameraState:
        """État réel ; si la caméra ne répond pas, renvoie le dernier état connu."""
        try:
            return self._update_from(self._get("/status", timeout=3).json())
        except requests.RequestException:
            self.online = False
            with self._lock:
                return self._copy()

    def _copy(self) -> CameraState:
        return CameraState(**asdict(self._state))

