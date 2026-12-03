"""
app.py — Dashboard Streamlit de la caméra conversationnelle.

Lancement :  streamlit run app.py

Pour l'instant :
  - la caméra est FakeCamera (à remplacer par RealCamera quand l'ESP32 marche)
  - le chat répond avec brain_reply() (à remplacer par le cerveau Gemini)
"""

from datetime import datetime

import pandas as pd
import streamlit as st

import os

from dotenv import load_dotenv

import memory
from brain import Brain
from camera import FakeCamera, RealCamera, target_for
from detector import LIVE_SECONDS, LiveScan, describe
from search import SearchTask, result_text
from motion import ALERT_COOLDOWN_S, ALERT_RATIO, ALERT_REQUIRE_PERSON, MotionWatcher

load_dotenv(override=True)
CAMERA_URL = os.getenv("CAMERA_URL", "").strip()   # vide = simulation


st.set_page_config(page_title="Caméra conversationnelle", page_icon="📷", layout="wide")


# ---------- Objets créés UNE seule fois (survivent aux re-exécutions) ----------

@st.cache_resource
def get_camera():
    """Vraie caméra si CAMERA_URL est rempli dans .env, sinon simulation."""
    if CAMERA_URL:
        return RealCamera(CAMERA_URL)
    return FakeCamera()


camera = get_camera()


@st.cache_resource
def get_detector():
    """Charge YOLO une seule fois. None si ultralytics n'est pas installé."""
    try:
        from detector import Detector
        return Detector()
    except Exception as error:
        print(f"YOLO indisponible : {error}")
        return None


detector = get_detector()

# ---------- Mémoire de la session (historique du chat, journal) ----------

GREETING = {"role": "assistant",
            "content": "Bonjour ! Je suis la caméra. Que veux-tu que je fasse ? · Hi! What can I do for you?"}

if "messages" not in st.session_state:
    # On réaffiche la fin de la conversation précédente (enregistrée dans camerabot.db)
    previous = [{"role": m["role"], "content": m["content"]} for m in memory.recent_messages(20, "dashboard")]
    st.session_state.messages = [GREETING] + previous
if "watching" not in st.session_state:
    st.session_state.watching = False
if "flash_toggle" not in st.session_state:
    st.session_state.flash_toggle = camera.get_status().flash
if "brain" not in st.session_state:
    st.session_state.brain = Brain(camera, channel="dashboard")   # recharge aussi sa mémoire
# Le cerveau doit toujours piloter LA MÊME caméra que celle affichée par le dashboard
# (Streamlit peut recréer la caméra après une modification du code ou un vidage du cache).
st.session_state.brain.camera = camera
st.session_state.brain.detector = detector

# Détection en direct (un objet par session), toujours reliée à la caméra et au détecteur actuels
if detector is not None:
    if "live" not in st.session_state:
        st.session_state.live = LiveScan(camera, detector)
    st.session_state.live.camera = camera
    st.session_state.live.detector = detector
live = st.session_state.get("live")
st.session_state.brain.live = live

# Recherche d'objet en arrière-plan (la caméra tourne pendant que la page affiche la progression)
if detector is not None:
    if "searcher" not in st.session_state:
        st.session_state.searcher = SearchTask(camera, detector)
    st.session_state.searcher.camera = camera
    st.session_state.searcher.detector = detector
    st.session_state.searcher.describe = st.session_state.brain.describe_image
searcher = st.session_state.get("searcher")
st.session_state.brain.searcher = searcher

# Surveillance : détection de mouvement PAR LA CAMÉRA (plus de capteur PIR), puis vérification YOLO
if "watcher" not in st.session_state:
    st.session_state.watcher = MotionWatcher(camera, detector)
watcher = st.session_state.watcher
watcher.camera, watcher.detector = camera, detector
watcher.busy = lambda: bool((live is not None and live.running) or (searcher is not None and searcher.running))
st.session_state.brain.watcher = watcher
# Le toggle suit l'état RÉEL (le chatbot a pu activer/désactiver la surveillance). Avant de dessiner le toggle.
st.session_state.watching = watcher.running


# ---------- Fonctions appelées par les boutons ----------

def log_event(kind: str, detail: str):
    """Tout va dans la mémoire partagée (camerabot.db) : le chatbot peut s'en servir pour les récaps."""
    memory.log_event(kind, detail, source="dashboard")


def clear_memory():
    memory.clear()
    st.session_state.brain.reset()
    st.session_state.messages = [GREETING]


def go(direction: str):
    """Boutons de direction : même logique que le chatbot (camera.target_for)."""
    try:
        s = camera.get_status()
        s = camera.move(*target_for(direction, s.pan, s.tilt))
        log_event("Commande", f"{direction.capitalize()} → pan {s.pan}°, tilt {s.tilt}°")
    except Exception as error:
        log_event("Erreur", f"Déplacement : {error}")


def on_flash_change():
    on = st.session_state.flash_toggle
    try:
        camera.set_flash(on)
        log_event("Commande", "Flash allumé" if on else "Flash éteint")
    except Exception as error:
        log_event("Erreur", f"Flash : {error}")


def on_watch_change():
    if st.session_state.watching:
        watcher.start()
    else:
        watcher.stop()
    log_event("Surveillance", "Activée" if st.session_state.watching else "Désactivée")


@st.fragment(run_every=2)
def surveillance_panel():
    """État de la surveillance + nouvelles alertes postées dans le chat (vérifié toutes les 2 s)."""
    if not st.session_state.watching:
        st.caption("👁️ Surveillance inactive")
        return
    if watcher.motion:
        st.warning(f"🚶 Mouvement en cours ({watcher.last_ratio:.0%} de l'image)")
    else:
        st.caption(f"👁️ Surveillance active · rien ne bouge ({watcher.last_ratio:.1%})")
    alerts = watcher.pop_alerts()
    if alerts:
        for alert in alerts:
            memory.add_message("assistant", alert["text"], "dashboard")
            st.session_state.messages.append({"role": "assistant", "content": alert["text"],
                                              "images": [alert["image"]]})
        st.session_state.popup = alerts[-1]          # la plus récente s'affiche en pop-up
        st.rerun()


@st.dialog("🚨 Alerte de surveillance")
def alert_popup(alert: dict):
    """Fenêtre qui reste ouverte jusqu'au clic sur « J'ai vu »."""
    st.error(alert["text"])
    st.image(alert["image"])
    if st.button("✅ J'ai vu", type="primary", use_container_width=True):
        st.session_state.popup = None
        st.rerun()


def start_live():
    live.start(st.session_state.live_seconds)
    log_event("YOLO", f"Détection en direct lancée ({st.session_state.live_seconds} s)")


def stop_live():
    live.stop()


@st.fragment(run_every=0.5)
def live_view():
    """Se redessine toute seule toutes les 0,5 s pendant la détection."""
    if live.frame:
        st.image(live.frame, caption=f"🔍 Détection en direct · {live.elapsed:.0f}/{live.duration:.0f} s "
                                     f"· {live.n_frames} images analysées")
    else:
        st.info("⏳ Démarrage de la détection…")
    found = live.found()
    st.caption("✅ Objets confirmés : " + (describe(found) if found else "—"))
    st.progress(min(live.elapsed / live.duration, 1.0))

    if live.consume_finished():          # fin de la détection -> message dans le chat
        lang = st.session_state.brain.last_lang
        text = live.summary(lang=lang)
        # Analyse complète par l'IA (vision) : elle reconnaît aussi les objets que YOLO ne connaît pas
        if live.raw and os.getenv("LIVE_AI_CHECK", "1") != "0":
            question = ("List every object you can see in this image, as a short comma-separated list. "
                        + ("Answer in English." if lang == "en" else "Réponds en français."))
            try:
                with st.spinner("🧠 Analyse complète par l'IA…"):
                    ai_text = st.session_state.brain.describe_image(live.raw, question)
                text += ("\n\n🧠 AI check: " if lang == "en" else "\n\n🧠 Analyse de l'IA : ") + ai_text
            except Exception as error:
                log_event("Erreur", f"Analyse IA de la détection : {error}")
        memory.add_message("assistant", text, "dashboard")
        st.session_state.messages.append({
            "role": "assistant", "content": text,
            "images": [live.frame] if live.frame else [],
        })
        log_event("YOLO", f"Trouvé : {describe(found) if found else 'rien de sûr'}")
        st.rerun()                       # redessine toute la page (chat + retour à la vidéo)


def stop_search():
    searcher.stop()


@st.fragment(run_every=0.5)
def search_view():
    """Progression de la recherche (texte + dernière image analysée), redessinée toutes les 0,5 s.
    La vidéo en direct est affichée AU-DESSUS, hors du fragment : elle n'est jamais rechargée."""
    st.info(f"🔎 Recherche : **{searcher.target}** · {searcher.elapsed:.0f} s — {searcher.status}")
    if searcher.frame:
        st.image(searcher.frame, caption="Dernière image analysée", width=320)

    if searcher.consume_finished():          # fin -> message dans le chat, puis retour à la vidéo
        result = searcher.result or {}
        lang = st.session_state.brain.last_lang
        text = result.get("erreur") and f"⚠️ {result['erreur']}" or result_text(result, lang)
        memory.add_message("assistant", text, "dashboard")
        st.session_state.messages.append({"role": "assistant", "content": text,
                                          "images": [searcher.image] if searcher.image else []})
        verdict = f"trouvé à pan {result.get('pan')}" if result.get("trouve") else "pas trouvé"
        log_event("Recherche", f"{searcher.target} : {verdict} ({result.get('duree_s', 0):.0f} s)")
        st.rerun()


def ask_brain(message: str) -> dict:
    """Envoie le message au cerveau Gemini et prépare la réponse pour le chat."""
    try:
        reply = st.session_state.brain.chat(message)
    except Exception as error:   # clé API invalide, pas d'internet, quota dépassé...
        code = getattr(error, "code", None) or getattr(error, "status_code", None)  # Gemini / Groq
        if code in (429, 500, 502, 503, 504):
            text = "⏳ Le modèle d'IA est surchargé en ce moment. Réessaie dans quelques secondes."
        else:
            text = f"⚠️ Erreur du cerveau : {error}"
        log_event("Erreur", f"IA : {code or type(error).__name__}")
        return {"role": "assistant", "content": text}

    return {"role": "assistant", "content": reply.text,
            "images": reply.images, "actions": reply.actions}


# ---------- Barre latérale : contrôles ----------

# Le toggle suit l'état réel du flash (le chatbot a pu l'allumer ou l'éteindre).
# Doit être fait AVANT de dessiner le toggle, sinon Streamlit refuse la modification.
st.session_state.flash_toggle = camera.get_status().flash

with st.sidebar:
    st.header("⚙️ Contrôles")
    if isinstance(camera, RealCamera):
        if camera.is_online():
            st.success(f"Caméra connectée ({CAMERA_URL} → {camera.base_url})")
        else:
            st.error(f"Caméra injoignable ({CAMERA_URL}). Vérifie le point d'accès et l'adresse.")
    else:
        st.info("Mode simulation (CAMERA_URL vide dans .env)")

    if detector is not None:
        st.success("🔍 YOLO prêt (détection locale)")
    else:
        st.warning("🔍 YOLO indisponible : pip install ultralytics")

    st.toggle("💡 Flash", key="flash_toggle", on_change=on_flash_change)
    st.toggle("👁️ Surveillance de la porte", key="watching", on_change=on_watch_change)

    st.divider()
    st.caption("🧠 Mémoire : conversations et journal enregistrés dans camerabot.db")
    st.button("🧹 Effacer la mémoire", on_click=clear_memory)

    st.divider()
    surveillance_panel()
    st.caption(f"🚨 Alerte si ≥ {ALERT_RATIO:.0%} de l'image bouge"
               + (" et qu'une personne est visible" if ALERT_REQUIRE_PERSON else "")
               + f" · 1 alerte max toutes les {ALERT_COOLDOWN_S} s")


# ---------- Pop-up d'alerte (surveillance) ----------

if st.session_state.get("popup"):
    st.toast("🚨 Mouvement détecté !", icon="⚠️")
    alert_popup(st.session_state.popup)

# ---------- En-tête : état de la caméra ----------

st.title("📷 Caméra conversationnelle intelligente")

s = camera.get_status()
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Pan", f"{s.pan}°")
m2.metric("Tilt", f"{s.tilt}°")
m3.metric("Flash", "Allumé" if s.flash else "Éteint")
m4.metric("Surveillance", "Active" if st.session_state.watching else "Inactive")
m5.metric("Dernier mouvement", watcher.last_motion.strftime("%H:%M:%S") if watcher.last_motion else "—")

st.divider()

# ---------- Corps : vue caméra à gauche, chat à droite ----------

left, right = st.columns([3, 2], gap="large")

with left:
    st.subheader("🎥 Vue caméra")
    detecting = live is not None and (live.running or live._finished)
    searching = searcher is not None and (searcher.running or searcher._finished)

    if detecting and not searching:
        live_view()                                    # images annotées par YOLO
        st.button("⏹ Arrêter la détection", on_click=stop_live)
    elif isinstance(camera, RealCamera):
        # Vidéo en direct : le NAVIGATEUR lit directement le flux MJPEG de l'ESP32 (port 81).
        import streamlit.components.v1 as components
        components.html(
            f'<img src="{camera.stream_url}" '
            f'style="width:100%; max-height:480px; object-fit:contain; border-radius:10px;">',
            height=490,
        )
        st.caption(f"🔴 En direct · pan {s.pan}° · tilt {s.tilt}°")
    else:
        try:
            st.image(camera.capture(), caption=f"pan {s.pan}° · tilt {s.tilt}° (simulation)")
        except Exception as error:
            st.warning(f"📡 Impossible de récupérer l'image : {error}")

    if searching:
        search_view()                                  # progression, sous la vidéo en direct
        st.button("⏹ Arrêter la recherche", on_click=stop_search)

    if not detecting and not searching:
        col_time, col_btn = st.columns([2, 3])
        col_time.number_input("Durée (s)", min_value=3, max_value=30, value=LIVE_SECONDS,
                              key="live_seconds")
        col_btn.button("🔍 Lancer la détection (YOLO)", on_click=start_live,
                       disabled=live is None, type="primary")

    st.caption("Orientation")
    _, up, _ = st.columns(3)
    up.button("⬆️ Haut", on_click=go, args=("haut",))

    b_left, b_center, b_right = st.columns(3)
    b_left.button("⬅️ Gauche", on_click=go, args=("gauche",))
    b_center.button("⏺ Centre", on_click=go, args=("centre",))
    b_right.button("Droite ➡️", on_click=go, args=("droite",))

    _, down, _ = st.columns(3)
    down.button("⬇️ Bas", on_click=go, args=("bas",))

with right:
    st.subheader("💬 Discussion")
    chat_box = st.container(height=480)
    for msg in st.session_state.messages:
        with chat_box.chat_message(msg["role"]):
            st.write(msg["content"])
            for image in msg.get("images", []):
                st.image(image)
            if msg.get("actions"):
                st.caption("🔧 " + " · ".join(msg["actions"]))

    prompt = st.chat_input("Écris une commande… ex. « regarde à gauche »")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        chat_box.chat_message("user").write(prompt)          # affiché tout de suite
        with chat_box.chat_message("assistant"):
            with st.spinner("🧠 Je réfléchis…"):
                st.session_state.messages.append(ask_brain(prompt))
        st.rerun()

st.divider()

# ---------- Bas de page : journal des événements ----------

st.subheader("🔔 Journal du jour")
events = memory.events_since(memory.period_start("today"), limit=100)
if events:
    table = pd.DataFrame([{"Heure": e["ts"][11:19], "Type": e["kind"], "Détail": e["detail"],
                           "Source": e["source"]} for e in events])
    st.dataframe(table, hide_index=True)
else:
    st.info("Aucun événement aujourd'hui.")
