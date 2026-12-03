/*
  CameraBot.ino — firmware de la caméra conversationnelle (ESP32-CAM AI-Thinker)

  API HTTP (port 80) :
    GET /capture                 -> photo JPEG
    GET /move?pan=90&tilt=25     -> oriente la caméra (angles bornés), renvoie l'état JSON
    GET /flash?on=1              -> allume (1) / éteint (0) le flash, renvoie l'état JSON
    GET /status                  -> état JSON : pan, tilt, flash, réglages
    GET /orient?vflip=1&hmirror=1        -> retourne / inverse l'image (enregistré dans l'ESP32)
    GET /calibrate?pan_center=100        -> règle le "vrai" centre du pan (enregistré dans l'ESP32)
  Vidéo (port 81) :
    GET /stream                  -> flux MJPEG (même adresse que CameraWebServer)

  Matériel :
    Servo PAN  -> IO14     Servo TILT -> IO15     Flash -> IO4
    (Pas de capteur PIR : les mouvements sont détectés par la caméra, côté PC.)
    Servos alimentés en 5 V (masse commune avec l'ESP32).

  Bibliothèque requise : ESP32Servo (Kevin Harrington)
  Réglages Arduino IDE : carte "AI Thinker ESP32-CAM", Partition Scheme "Huge APP"
*/

#include "esp_camera.h"
#include "esp_http_server.h"
#include <WiFi.h>
#include <ESPmDNS.h>       // nom fixe sur le réseau : http://camerabot.local
#include <ESP32Servo.h>
#include <Preferences.h>   // mémoire permanente de l'ESP32 (survit aux redémarrages)

// =================== À MODIFIER ===================
const char *WIFI_SSID     = "NOM_DU_RESEAU_WIFI";    // réseau 2,4 GHz
const char *WIFI_PASSWORD = "MOT_DE_PASSE_WIFI";
const char *HOSTNAME      = "camerabot";   // -> http://camerabot.local

// Adresse IP FIXE (le point d'accès Windows donne des adresses 192.168.137.x).
// Mettre USE_STATIC_IP à false pour revenir à une adresse automatique.
const bool USE_STATIC_IP = false;
IPAddress STATIC_IP(192, 168, 137, 200);
IPAddress GATEWAY(192, 168, 137, 1);        // le PC (point d'accès)
IPAddress SUBNET(255, 255, 255, 0);
IPAddress DNS_SERVER(192, 168, 137, 1);

// =================== Broches du projet ===================
#define PAN_PIN   14
#define TILT_PIN  15
#define FLASH_PIN 4

// =================== Limites mesurées sur le support ===================
const int PAN_MIN  = 0,  PAN_MAX  = 180, PAN_CENTER  = 90;
// Limites du tilt FIXÉES ICI (sur notre support : petit angle = HAUT, grand angle = BAS).
// TILT_MIN = position la plus haute. Si le servo force / grésille en haut, remonter cette valeur (ex. 5).
const int TILT_MIN = 0, TILT_MAX = 40,  TILT_CENTER = 25;


// =================== Broches caméra AI-Thinker ===================
#define PWDN_GPIO_NUM  32
#define RESET_GPIO_NUM -1
#define XCLK_GPIO_NUM   0
#define SIOD_GPIO_NUM  26
#define SIOC_GPIO_NUM  27
#define Y9_GPIO_NUM    35
#define Y8_GPIO_NUM    34
#define Y7_GPIO_NUM    39
#define Y6_GPIO_NUM    36
#define Y5_GPIO_NUM    21
#define Y4_GPIO_NUM    19
#define Y3_GPIO_NUM    18
#define Y2_GPIO_NUM     5
#define VSYNC_GPIO_NUM 25
#define HREF_GPIO_NUM  23
#define PCLK_GPIO_NUM  22

// =================== État ===================
// Réglages enregistrés dans l'ESP32 (modifiables depuis le navigateur, voir /orient et /calibrate)
bool vflip = true;            // caméra montée à l'envers : on retourne l'image...
bool hmirror = true;          // ...vflip + hmirror = rotation de 180°
int panCenter = PAN_CENTER;   // angle où la caméra regarde vraiment droit devant
Preferences prefs;

Servo panServo, tiltServo;
int panAngle = PAN_CENTER, tiltAngle = TILT_CENTER;
bool flashOn = false;

httpd_handle_t mainServer = NULL;
httpd_handle_t streamServer = NULL;

// =================== Servos ===================

// Déplacement progressif : moins d'à-coups et moins de pics de courant
void moveServo(Servo &servo, int &current, int target) {
  int step = (target > current) ? 2 : -2;
  while (abs(target - current) > 2) {
    current += step;
    servo.write(current);
    delay(12);
  }
  current = target;
  servo.write(current);
}

// =================== Réglages ===================

void loadSettings() {
  prefs.begin("camerabot", true);               // lecture seule
  vflip = prefs.getBool("vflip", true);
  hmirror = prefs.getBool("hmirror", true);
  panCenter = prefs.getInt("pan_center", PAN_CENTER);
  prefs.end();
}

void saveSettings() {
  prefs.begin("camerabot", false);
  prefs.putBool("vflip", vflip);
  prefs.putBool("hmirror", hmirror);
  prefs.putInt("pan_center", panCenter);
  prefs.end();
}

void applyOrientation() {
  sensor_t *sensor = esp_camera_sensor_get();
  if (sensor) {
    sensor->set_vflip(sensor, vflip ? 1 : 0);
    sensor->set_hmirror(sensor, hmirror ? 1 : 0);
  }
}

// =================== Outils HTTP ===================

// Lit un paramètre entier de l'URL (ex. ?pan=120). Renvoie false s'il est absent.
bool queryInt(httpd_req_t *req, const char *key, int &value) {
  char query[96];
  char buf[16];
  if (httpd_req_get_url_query_str(req, query, sizeof(query)) != ESP_OK) return false;
  if (httpd_query_key_value(query, key, buf, sizeof(buf)) != ESP_OK) return false;
  value = atoi(buf);
  return true;
}

esp_err_t sendStatus(httpd_req_t *req) {
  char json[384];
  snprintf(json, sizeof(json),
           "{\"pan\":%d,\"tilt\":%d,\"flash\":%s,"
           "\"pan_min\":%d,\"pan_max\":%d,\"tilt_min\":%d,\"tilt_max\":%d,"
           "\"pan_center\":%d,\"tilt_center\":%d,\"vflip\":%s,\"hmirror\":%s}",
           panAngle, tiltAngle, flashOn ? "true" : "false",
           PAN_MIN, PAN_MAX, TILT_MIN, TILT_MAX, panCenter, TILT_CENTER,
           vflip ? "true" : "false", hmirror ? "true" : "false");
  httpd_resp_set_type(req, "application/json");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  return httpd_resp_sendstr(req, json);
}

// =================== Routes ===================

esp_err_t statusHandler(httpd_req_t *req) {
  return sendStatus(req);
}

esp_err_t moveHandler(httpd_req_t *req) {
  int pan = panAngle, tilt = tiltAngle;
  queryInt(req, "pan", pan);
  queryInt(req, "tilt", tilt);
  pan  = constrain(pan,  PAN_MIN,  PAN_MAX);     // sécurité matérielle
  tilt = constrain(tilt, TILT_MIN, TILT_MAX);
  moveServo(panServo, panAngle, pan);
  moveServo(tiltServo, tiltAngle, tilt);
  Serial.printf("Déplacement -> pan %d, tilt %d\n", panAngle, tiltAngle);
  return sendStatus(req);
}

esp_err_t flashHandler(httpd_req_t *req) {
  int on = 0;
  queryInt(req, "on", on);
  flashOn = (on != 0);
  digitalWrite(FLASH_PIN, flashOn ? HIGH : LOW);
  return sendStatus(req);
}

esp_err_t orientHandler(httpd_req_t *req) {
  int value;
  if (queryInt(req, "vflip", value))   vflip = (value != 0);
  if (queryInt(req, "hmirror", value)) hmirror = (value != 0);
  applyOrientation();
  saveSettings();
  Serial.printf("Orientation : vflip=%d hmirror=%d (enregistré)\n", vflip, hmirror);
  return sendStatus(req);
}

esp_err_t calibrateHandler(httpd_req_t *req) {
  int value;
  bool changed = false;
  if (queryInt(req, "pan_center", value)) {
    panCenter = constrain(value, PAN_MIN, PAN_MAX);
    moveServo(panServo, panAngle, panCenter);     // on y va pour vérifier
    changed = true;
  }
  if (changed) {
    saveSettings();
    Serial.printf("Réglage : centre pan %d (enregistré)\n", panCenter);
  }
  return sendStatus(req);
}

esp_err_t captureHandler(httpd_req_t *req) {
  camera_fb_t *fb = esp_camera_fb_get();
  if (!fb) {
    Serial.println("Erreur : capture impossible");
    httpd_resp_send_500(req);
    return ESP_FAIL;
  }
  httpd_resp_set_type(req, "image/jpeg");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  esp_err_t res = httpd_resp_send(req, (const char *)fb->buf, fb->len);
  esp_camera_fb_return(fb);
  return res;
}

esp_err_t indexHandler(httpd_req_t *req) {
  httpd_resp_set_type(req, "text/plain; charset=utf-8");
  return httpd_resp_sendstr(req,
    "CameraBot OK\n"
    "/capture  /move?pan=90&tilt=25  /flash?on=1  /status\n"
    "Reglages : /orient?vflip=1&hmirror=1  /calibrate?pan_center=100\n"
    "Video : port 81 /stream\n");
}

// --- Flux vidéo MJPEG (port 81) ---
#define PART_BOUNDARY "123456789000000000000987654321"
static const char *STREAM_CONTENT_TYPE = "multipart/x-mixed-replace;boundary=" PART_BOUNDARY;
static const char *STREAM_BOUNDARY     = "\r\n--" PART_BOUNDARY "\r\n";
static const char *STREAM_PART         = "Content-Type: image/jpeg\r\nContent-Length: %u\r\n\r\n";

esp_err_t streamHandler(httpd_req_t *req) {
  char part[64];
  esp_err_t res = httpd_resp_set_type(req, STREAM_CONTENT_TYPE);
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  while (res == ESP_OK) {
    camera_fb_t *fb = esp_camera_fb_get();
    if (!fb) { res = ESP_FAIL; break; }
    size_t len = snprintf(part, sizeof(part), STREAM_PART, (unsigned)fb->len);
    res = httpd_resp_send_chunk(req, STREAM_BOUNDARY, strlen(STREAM_BOUNDARY));
    if (res == ESP_OK) res = httpd_resp_send_chunk(req, part, len);
    if (res == ESP_OK) res = httpd_resp_send_chunk(req, (const char *)fb->buf, fb->len);
    esp_camera_fb_return(fb);
  }
  return res;   // le navigateur s'est déconnecté
}

void startServers() {
  httpd_config_t config = HTTPD_DEFAULT_CONFIG();
  config.max_uri_handlers = 10;

  httpd_uri_t routes[] = {
    {"/",        HTTP_GET, indexHandler,   NULL},
    {"/status",  HTTP_GET, statusHandler,  NULL},
    {"/move",    HTTP_GET, moveHandler,    NULL},
    {"/flash",   HTTP_GET, flashHandler,   NULL},
    {"/capture", HTTP_GET, captureHandler, NULL},
    {"/orient",    HTTP_GET, orientHandler,    NULL},
    {"/calibrate", HTTP_GET, calibrateHandler, NULL},
  };
  if (httpd_start(&mainServer, &config) == ESP_OK) {
    for (auto &route : routes) httpd_register_uri_handler(mainServer, &route);
  }

  config.server_port = 81;      // serveur séparé pour la vidéo
  config.ctrl_port += 1;
  httpd_uri_t streamRoute = {"/stream", HTTP_GET, streamHandler, NULL};
  if (httpd_start(&streamServer, &config) == ESP_OK) {
    httpd_register_uri_handler(streamServer, &streamRoute);
  }
}

// =================== Caméra ===================

bool startCamera() {
  bool psram = psramFound();
  Serial.printf("PSRAM : %s\n", psram ? "détectée" : "ABSENTE (vérifie Outils > Carte : AI Thinker ESP32-CAM)");

  // IMPORTANT : "= {}" met TOUS les champs à zéro. Sans ça, les champs qu'on ne remplit pas
  // (ex. jpeg_buffer_size) contiennent n'importe quoi -> "frame buffer malloc failed".
  camera_config_t config = {};
  // Le signal d'horloge de la caméra utilise le canal LEDC 7 / timer 3,
  // pour ne pas entrer en conflit avec les servos (qui prennent les premiers canaux).
  config.ledc_channel = LEDC_CHANNEL_7;
  config.ledc_timer   = LEDC_TIMER_3;
  config.pin_d0 = Y2_GPIO_NUM;  config.pin_d1 = Y3_GPIO_NUM;
  config.pin_d2 = Y4_GPIO_NUM;  config.pin_d3 = Y5_GPIO_NUM;
  config.pin_d4 = Y6_GPIO_NUM;  config.pin_d5 = Y7_GPIO_NUM;
  config.pin_d6 = Y8_GPIO_NUM;  config.pin_d7 = Y9_GPIO_NUM;
  config.pin_xclk = XCLK_GPIO_NUM;   config.pin_pclk = PCLK_GPIO_NUM;
  config.pin_vsync = VSYNC_GPIO_NUM; config.pin_href = HREF_GPIO_NUM;
  config.pin_sccb_sda = SIOD_GPIO_NUM; config.pin_sccb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn = PWDN_GPIO_NUM;   config.pin_reset = RESET_GPIO_NUM;
  config.xclk_freq_hz = 20000000;
  config.pixel_format = PIXFORMAT_JPEG;
  config.grab_mode    = CAMERA_GRAB_LATEST;   // toujours l'image la plus récente

  if (psram) {
    config.frame_size  = FRAMESIZE_VGA;       // 640x480 : meilleur pour la détection
    config.jpeg_quality = 12;
    config.fb_count    = 2;
    config.fb_location = CAMERA_FB_IN_PSRAM;
  } else {
    // Sans PSRAM, la mémoire interne est petite : image plus petite, un seul tampon
    config.frame_size  = FRAMESIZE_QVGA;      // 320x240
    config.jpeg_quality = 15;
    config.fb_count    = 1;
    config.fb_location = CAMERA_FB_IN_DRAM;
  }

  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK && config.frame_size != FRAMESIZE_QVGA) {
    // Deuxième essai avec une petite image
    Serial.printf("Erreur caméra 0x%x : nouvel essai en 320x240\n", err);
    esp_camera_deinit();
    config.frame_size  = FRAMESIZE_QVGA;
    config.fb_count    = 1;
    config.fb_location = psram ? CAMERA_FB_IN_PSRAM : CAMERA_FB_IN_DRAM;
    err = esp_camera_init(&config);
  }
  if (err != ESP_OK) {
    Serial.printf("Erreur caméra 0x%x\n", err);
    return false;
  }
  Serial.printf("Résolution : %s\n", config.frame_size == FRAMESIZE_VGA ? "640x480" : "320x240");
  return true;
}

// =================== Programme principal ===================

void setup() {
  Serial.begin(115200);
  Serial.println("\nCameraBot : démarrage");

  pinMode(FLASH_PIN, OUTPUT);
  digitalWrite(FLASH_PIN, LOW);

  // 0) Réglages enregistrés (orientation de l'image, centre du pan)
  loadSettings();
  panAngle = panCenter;
  tiltAngle = TILT_CENTER;

  // 1) Caméra d'abord
  bool cameraOk = startCamera();
  Serial.println(cameraOk ? "Caméra OK" : "Caméra en ERREUR (vérifie la nappe)");
  if (cameraOk) applyOrientation();
  Serial.printf("Image : vflip=%d hmirror=%d · centre du pan : %d · tilt %d..%d (centre %d)\n",
                vflip, hmirror, panCenter, TILT_MIN, TILT_MAX, TILT_CENTER);

  // 2) Servos ensuite, au centre
  ESP32PWM::allocateTimer(1);
  ESP32PWM::allocateTimer(2);
  panServo.setPeriodHertz(50);
  tiltServo.setPeriodHertz(50);
  panServo.attach(PAN_PIN, 500, 2400);
  tiltServo.attach(TILT_PIN, 500, 2400);
  panServo.write(panAngle);
  tiltServo.write(tiltAngle);
  Serial.printf("Servos au centre : pan %d, tilt %d\n", panAngle, tiltAngle);

  // 3) Vérification : la caméra marche-t-elle encore avec les servos ?
  if (cameraOk) {
    camera_fb_t *fb = esp_camera_fb_get();
    Serial.println(fb ? "Test photo OK" : "Test photo ÉCHOUÉ (conflit caméra / servos ?)");
    if (fb) esp_camera_fb_return(fb);
  }

  // 4) Wi-Fi
  WiFi.setHostname(HOSTNAME);
  if (USE_STATIC_IP && !WiFi.config(STATIC_IP, GATEWAY, SUBNET, DNS_SERVER)) {
    Serial.println("Adresse fixe refusée : adresse automatique");
  }
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  WiFi.setSleep(false);
  Serial.printf("Wi-Fi : connexion à \"%s\"", WIFI_SSID);
  unsigned long wifiStart = millis();
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
    if (millis() - wifiStart > 30000) {             // 30 s sans succès : on explique et on redémarre
      int code = WiFi.status();
      Serial.printf("\nÉchec Wi-Fi (code %d) : ", code);
      if (code == 1)      Serial.println("réseau INTROUVABLE (nom différent ? point d'accès éteint ? 5 GHz ?)");
      else if (code == 4) Serial.println("connexion REFUSÉE (mot de passe incorrect ?)");
      else                Serial.println("pas de réponse (essaie USE_STATIC_IP = false)");
      Serial.println("Redémarrage dans 3 s…");
      delay(3000);
      ESP.restart();
    }
  }
  Serial.println(" connecté");

  // 5) Serveurs
  startServers();

  // 6) Nom fixe sur le réseau (mDNS) : http://camerabot.local, quelle que soit l'adresse IP
  if (MDNS.begin(HOSTNAME)) {
    MDNS.addService("http", "tcp", 80);
    Serial.printf("Nom réseau : http://%s.local\n", HOSTNAME);
  } else {
    Serial.println("mDNS indisponible : utiliser l'adresse IP");
  }
  Serial.printf("CameraBot prêt ! http://%s   (vidéo : http://%s:81/stream)\n",
                WiFi.localIP().toString().c_str(), WiFi.localIP().toString().c_str());
}

void loop() {
  delay(100);   // tout se passe dans les serveurs HTTP (caméra, moteurs, flash)
}
