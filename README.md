# 📷 Caméra conversationnelle intelligente

> Une caméra motorisée qu'on commande en langage naturel, en français ou en anglais : elle s'oriente,
> décrit ce qu'elle voit, détecte des objets, cherche un objet dans la pièce et surveille les mouvements.

Projet semestriel **PS 2026-2027** — École Nationale d'Ingénieurs de Sousse (ENISo),
filière Informatique Appliquée – Systèmes Intelligents.

![Tableau de bord](docs/screenshots/dashboard.png)

---

## Sommaire

- [Démo](#démo)
- [Fonctionnalités](#fonctionnalités)
- [Architecture](#architecture)
- [Matériel](#matériel)
- [Installation](#installation)
- [Configuration](#configuration)
- [Utilisation](#utilisation)
- [Firmware ESP32-CAM](#firmware-esp32-cam)
- [Bot Telegram](#bot-telegram-facultatif)
- [Organisation du code](#organisation-du-code)
- [Limites](#limites)
- [Rapport](#rapport)
- [Auteurs](#auteurs)

## Démo

🎬 Vidéos : [commande des mouvements](demo/commande-mouvement.mp4) ·
[tableau de bord et caméra](demo/dashboard-camera.mp4)

| Détection en direct | Alerte de surveillance |
|---|---|
| ![Détection](docs/screenshots/detection-personne.png) | ![Alerte](docs/screenshots/alerte.png) |
| **Recherche d'un objet (5 vues)** | **Récapitulatif de la journée** |
| ![Recherche](docs/screenshots/recherche.png) | ![Récapitulatif](docs/screenshots/recapitulatif.png) |
| **Objet trouvé par la recherche** | **Détection d'un téléphone** |
| ![Objet trouvé](docs/screenshots/recherche-trouve.png) | ![Téléphone](docs/screenshots/detection-telephone.png) |

## Fonctionnalités

- **Commande en langage naturel (FR / EN)** — « regarde à gauche », « qu'est-ce que tu vois ? »,
  « tourne à gauche et dis-moi ce que tu vois ». Les commandes courtes sont exécutées
  instantanément par des règles locales ; les phrases libres passent par un LLM (Gemini ou Groq)
  avec **appel d'outils** (9 outils).
- **Détection en direct** — YOLO11s (classes COCO d'intérieur) + **YOLO-World** (vocabulaire
  ouvert de 74 objets : clés, portefeuille, surligneur…), sans ré-entraînement. Vérification
  finale par un modèle de vision.
- **Recherche d'un objet** — « cherche mes clés » : la caméra balaie 5 positions (pan 30°→150°),
  s'arrête sur l'objet trouvé ou demande au modèle de vision de vérifier les 5 vues.
- **Surveillance** — détection de mouvement par différence d'images ; alerte (pop-up, photo,
  journal, Telegram) dès que 5 % de l'image bouge, avec le nombre de personnes visibles.
- **Mémoire** — conversations et événements enregistrés dans SQLite ; récapitulatif de la journée.
- **Deux interfaces** — tableau de bord Streamlit et bot Telegram, avec le même cerveau.

## Architecture

```mermaid
flowchart TB
    U([Utilisateur FR / EN]) --> I
    subgraph PC
        I["Interfaces<br/>Streamlit · Telegram"] --> B["Cerveau du chatbot<br/>règles locales · LLM Gemini / Groq · 9 outils"]
        B <--> M[("Mémoire SQLite")]
        B --> V["Services de vision<br/>YOLO11s · YOLO-World · différence d'images"]
    end
    V -- "photos (HTTP)" --> E["ESP32-CAM<br/>API HTTP :80 · vidéo MJPEG :81<br/>servos pan/tilt · flash"]
    B -- "angles, flash (HTTP)" --> E
    E -. "vidéo en direct" .-> I
```

Toute l'IA tourne sur le PC ; l'ESP32-CAM filme, bouge et répond à une petite API HTTP.

**Outils du LLM :** `look`, `move_camera`, `analyze_view`, `detect_objects`, `search_object`,
`set_flash`, `set_surveillance`, `get_status`, `get_history`.

## Matériel

| Composant | Rôle |
|---|---|
| ESP32-CAM AI-Thinker (OV2640, PSRAM) | Caméra, Wi-Fi, flash LED (IO4) |
| Programmateur ESP32-CAM-MB (USB) | Téléversement et moniteur série |
| 2 servomoteurs SG90 + support pan/tilt | Pan sur **IO14**, tilt sur **IO15** |
| Alimentation 5 V | Servos et carte (masse commune) |

| Vue de côté | Vue de face |
|---|---|
| <img src="docs/photos/camera-cote.jpg" width="360"> | <img src="docs/photos/camera-face.jpg" width="300"> |

Limites mesurées sur notre support (fixées dans le firmware) : pan 0–180° (centre 90°),
tilt 0–40° (centre 25°).

## Installation

**Prérequis :** Python 3.10 ou plus récent, Git (pour YOLO-World/CLIP), une clé d'API Groq
ou Gemini, et l'ESP32-CAM sur le même réseau Wi-Fi **2,4 GHz** que le PC.

```bash
git clone <url-du-depot>
cd camera-conversationnelle
python -m venv .venv
# Windows : .venv\Scripts\activate      macOS / Linux : source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                    # Windows : copy .env.example .env
```

Au premier lancement, les poids YOLO (`yolo11s.pt`, `yolov8s-worldv2.pt`) et CLIP sont
téléchargés automatiquement.

## Configuration

Tout se règle dans `.env` (voir `.env.example`) :

| Variable | Rôle |
|---|---|
| `CAMERA_URL` | Adresse de l'ESP32-CAM (`http://camerabot.local` ou son IP). Vide = caméra simulée |
| `GROQ_API_KEY` / `GEMINI_API_KEY` | Clés du LLM (au moins une) — [Groq](https://console.groq.com/keys), [Gemini](https://aistudio.google.com/apikey) |
| `BRAIN_PROVIDER` | Fournisseur principal (`groq` ou `gemini`), l'autre sert de secours |
| `INVERT_PAN` / `INVERT_TILT` | Inverse le sens des moteurs selon le montage |
| `ALERT_RATIO`, `ALERT_COOLDOWN`, `ALERT_REQUIRE_PERSON` | Seuil, délai et condition des alertes |
| `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_IDS` | Bot Telegram (facultatif) |

## Utilisation

```bash
streamlit run app.py
```

Le tableau de bord s'ouvre sur http://localhost:8501.

| Pour… | Écrire ou faire |
|---|---|
| Orienter la caméra | Boutons d'orientation, ou « regarde à gauche », « look up », « centre » |
| Allumer le flash | « allume le flash » / « flash on » |
| Décrire la scène | « qu'est-ce que tu vois ? » |
| Détecter en direct | Bouton « Lancer la détection » ou « détecte » |
| Chercher un objet | « cherche mes clés », « where is my phone? » |
| Surveiller | Interrupteur de la barre latérale, ou « active la surveillance » |
| Récapitulatif | « qu'est-ce qui s'est passé aujourd'hui ? » |

## Firmware ESP32-CAM

1. Arduino IDE : installer le cœur **esp32** (Espressif) et la bibliothèque **ESP32Servo**.
2. Ouvrir `firmware/CameraBot/CameraBot.ino` et remplir `WIFI_SSID` / `WIFI_PASSWORD`
   (réseau 2,4 GHz).
3. Carte **AI Thinker ESP32-CAM**, vitesse de téléversement 115200. Si le téléversement échoue,
   maintenir **IO0 (FLASH)** et appuyer sur **RST**.
4. Moniteur série à 115200 bauds : attendre `CameraBot prêt !`.

API exposée :

| Requête | Port | Effet |
|---|---|---|
| `GET /capture` | 80 | Photo JPEG |
| `GET /move?pan=90&tilt=25` | 80 | Oriente la caméra (angles bornés) |
| `GET /flash?on=1` | 80 | Flash |
| `GET /status` | 80 | État JSON |
| `GET /orient?vflip=1&hmirror=1` | 80 | Retourne l'image (enregistré) |
| `GET /calibrate?pan_center=100` | 80 | Corrige le centre du pan (enregistré) |
| `GET /stream` | 81 | Vidéo MJPEG en direct |

## Bot Telegram (facultatif)

1. Créer un bot avec [@BotFather](https://t.me/BotFather) et mettre le jeton dans `TELEGRAM_BOT_TOKEN`.
2. Lancer `python telegram_bot.py` dans un second terminal.
3. Envoyer `/start` au bot : il répond avec votre identifiant, à mettre dans `TELEGRAM_CHAT_IDS`,
   puis relancer. Seuls ces identifiants peuvent commander la caméra et reçoivent les alertes.

## Organisation du code

```
├── app.py               Tableau de bord Streamlit
├── brain.py             Cerveau du chatbot (règles FR/EN, Gemini / Groq, outils)
├── camera.py            Pilotes : caméra simulée et ESP32-CAM (HTTP)
├── detector.py          YOLO11s + YOLO-World, détection en direct
├── search.py            Recherche d'un objet par balayage
├── motion.py            Surveillance par différence d'images, alertes
├── memory.py            Mémoire SQLite (événements, conversations)
├── notify.py            Envoi des alertes sur Telegram
├── telegram_bot.py      Bot Telegram
├── firmware/CameraBot/  Firmware de l'ESP32-CAM
├── demo/                Vidéos de démonstration
└── docs/                Rapport et captures d'écran
```

## Limites

- Toute l'IA tourne sur le PC : sans lui, la caméra ne fait que filmer et bouger.
- Les réponses en langage libre dépendent d'Internet et d'API gratuites, parfois surchargées.
- La recherche balaie l'horizontale à l'inclinaison courante.
- Les petits objets et les pièces sombres restent difficiles à détecter.

## Rapport

Le rapport complet du projet est dans [`docs/rapport.pdf`](docs/rapport.pdf).

## Auteurs

- **LANOUAR El Aziza Mariem**
- **MRABET Mohamed Mehdi**

Classe IA3.2 — encadré par **Ihsen Saad** et **Baddredine Bouzouita**.
