/*
  ESP32 wearable node for the Security Surveillance System.

  Hardware
    * ESP32 DevKit (any ESP32 / ESP32-S3 / ESP32-C3 board)
    * MPU-6050 (or MPU-6500/9250) on I2C: SDA=21, SCL=22, VCC=3V3, GND
    * optional NEO-6M / NEO-M8N GPS on UART2: GPS TX -> RX2 (GPIO16), GPS RX -> TX2 (GPIO17)
    * optional SOS push button GPIO 0 (BOOT button works) to GND
    * optional vibration motor / buzzer on GPIO 25 (through a transistor)

  Libraries (Arduino Library Manager)
    * "WebSockets" by Markus Sattler (links2004)  >= 2.4
    * "ArduinoJson" by Benoit Blanchon            >= 7.0
    * "TinyGPSPlus" by Mikal Hart                  (only if USE_GPS = 1)

  Protocol: same as the phone page (docs/SENSORS.md). The node says hello with role "wearable",
  kind "esp32" and declares its units, then streams 50 Hz IMU batches 5x per second, GPS fixes
  once per second, SOS on a 1.5 s button press, and answers fall checks with a button press.
*/
#include <Arduino.h>
#include <WiFi.h>
#include <Wire.h>
#include <WebSocketsClient.h>
#include <ArduinoJson.h>
#include <time.h>

// ------------------------------------------------------------------ configuration
#define WIFI_SSID      "your-wifi"
#define WIFI_PASSWORD  "your-password"
#define SERVER_HOST    "192.168.1.50"   // laptop / server LAN IP
#define SERVER_PORT    8000
#define USE_TLS        1                // the server runs HTTPS (self-signed cert): 1 = wss
#define DEVICE_TOKEN   "paste-token-from-dashboard"

#define USE_GPS        0
#define PIN_SOS        0
#define PIN_BUZZ       25
#define IMU_HZ         50
#define BATCH_MS       200
#define MPU_ADDR       0x68
#define PIN_BATTERY    -1               // ADC pin on a 1:2 divider to the LiPo, or -1

#if USE_GPS
#include <TinyGPSPlus.h>
TinyGPSPlus gps;
HardwareSerial GPSSerial(2);
#endif

WebSocketsClient ws;
bool connected = false;
long fallEventId = -1;
unsigned long fallDeadline = 0;

// ------------------------------------------------------------------ time
// Sample timestamps should be epoch ms. With NTP we send real time; without it the server still
// works because it estimates each device's clock offset from message arrival times.
uint64_t nowMs() {
  struct timeval tv;
  gettimeofday(&tv, nullptr);
  if (tv.tv_sec > 1600000000) return (uint64_t)tv.tv_sec * 1000ULL + tv.tv_usec / 1000;
  return millis();
}

// ------------------------------------------------------------------ MPU-6050 (raw registers, no library)
void mpuWrite(uint8_t reg, uint8_t val) {
  Wire.beginTransmission(MPU_ADDR); Wire.write(reg); Wire.write(val); Wire.endTransmission();
}

void mpuInit() {
  mpuWrite(0x6B, 0x01);  // wake, PLL with X gyro
  mpuWrite(0x1A, 0x03);  // DLPF 44 Hz
  mpuWrite(0x19, 0x13);  // sample rate 1 kHz / (1+19) = 50 Hz
  mpuWrite(0x1B, 0x08);  // gyro +-500 deg/s  (65.5 LSB per deg/s)
  mpuWrite(0x1C, 0x10);  // accel +-8 g       (4096 LSB per g)  - falls can exceed 4 g
}

bool mpuRead(float &ax, float &ay, float &az, float &gx, float &gy, float &gz) {
  Wire.beginTransmission(MPU_ADDR); Wire.write(0x3B);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom(MPU_ADDR, 14) != 14) return false;
  int16_t r[7];
  for (int i = 0; i < 7; i++) r[i] = (Wire.read() << 8) | Wire.read();
  ax = r[0] / 4096.0f; ay = r[1] / 4096.0f; az = r[2] / 4096.0f;        // g
  gx = r[4] / 65.5f;   gy = r[5] / 65.5f;   gz = r[6] / 65.5f;          // deg/s
  return true;
}

// ------------------------------------------------------------------ websocket
void sendJson(JsonDocument &doc) {
  if (!connected) return;
  String out;
  serializeJson(doc, out);
  ws.sendTXT(out);
}

void onWs(WStype_t type, uint8_t *payload, size_t len) {
  if (type == WStype_CONNECTED) {
    connected = true;
    JsonDocument hello;
    hello["type"] = "hello"; hello["role"] = "wearable"; hello["kind"] = "esp32";
    hello["ua"] = "esp32-wearable/1.0"; hello["acc_unit"] = "g"; hello["gyro_unit"] = "deg/s";
    hello["imu"] = true; hello["gps"] = (bool)USE_GPS; hello["camera"] = false;
    sendJson(hello);
  } else if (type == WStype_DISCONNECTED) {
    connected = false;
  } else if (type == WStype_TEXT) {
    JsonDocument msg;
    if (deserializeJson(msg, payload, len)) return;
    const char *t = msg["type"] | "";
    if (strcmp(t, "fall_check") == 0) {  // buzz until the wearer presses the button or time runs out
      fallEventId = msg["event_id"] | -1;
      fallDeadline = millis() + 1000UL * (msg["seconds"] | 30);
    }
  }
}

// ------------------------------------------------------------------ setup / loop
JsonDocument batch;
JsonArray samples;
unsigned long lastSample = 0, lastBatch = 0, lastGps = 0, lastBattery = 0, buttonDown = 0;
bool sosSent = false;

void newBatch() {
  batch.clear();
  batch["type"] = "imu";
  samples = batch["samples"].to<JsonArray>();
}

void setup() {
  Serial.begin(115200);
  pinMode(PIN_SOS, INPUT_PULLUP);
  pinMode(PIN_BUZZ, OUTPUT);
  Wire.begin();
  Wire.setClock(400000);
  mpuInit();
#if USE_GPS
  GPSSerial.begin(9600, SERIAL_8N1, 16, 17);
#endif
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  while (WiFi.status() != WL_CONNECTED) { delay(300); Serial.print("."); }
  Serial.printf("\nWiFi %s\n", WiFi.localIP().toString().c_str());
  configTime(0, 0, "pool.ntp.org", "time.google.com");
  String path = String("/ws/sensor?token=") + DEVICE_TOKEN;
#if USE_TLS
  ws.beginSSL(SERVER_HOST, SERVER_PORT, path.c_str());  // self-signed certificate is not verified
#else
  ws.begin(SERVER_HOST, SERVER_PORT, path.c_str());
#endif
  ws.onEvent(onWs);
  ws.setReconnectInterval(2000);
  ws.enableHeartbeat(15000, 3000, 2);
  newBatch();
}

void loop() {
  ws.loop();
  unsigned long now = millis();

  if (now - lastSample >= 1000 / IMU_HZ) {
    lastSample = now;
    float ax, ay, az, gx, gy, gz;
    if (mpuRead(ax, ay, az, gx, gy, gz) && samples.size() < 40) {
      JsonObject s = samples.add<JsonObject>();
      s["t"] = nowMs(); s["ax"] = ax; s["ay"] = ay; s["az"] = az; s["gx"] = gx; s["gy"] = gy; s["gz"] = gz;
    }
  }
  if (now - lastBatch >= BATCH_MS) {
    lastBatch = now;
    if (samples.size()) sendJson(batch);
    newBatch();
  }

#if USE_GPS
  while (GPSSerial.available()) gps.encode(GPSSerial.read());
  if (now - lastGps >= 1000 && gps.location.isUpdated() && gps.location.isValid()) {
    lastGps = now;
    JsonDocument fix;
    fix["type"] = "gps"; fix["lat"] = gps.location.lat(); fix["lon"] = gps.location.lng();
    fix["accuracy"] = gps.hdop.isValid() ? gps.hdop.hdop() * 5.0 : 15.0;   // rough HDOP -> metres
    fix["speed"] = gps.speed.isValid() ? gps.speed.mps() : -1;
    fix["heading"] = gps.course.isValid() ? gps.course.deg() : -1;
    fix["altitude"] = gps.altitude.isValid() ? gps.altitude.meters() : 0;
    fix["t"] = nowMs();
    sendJson(fix);
  }
#endif

  // button: during a fall check a short press = "I'm OK"; otherwise hold 1.5 s = SOS
  bool pressed = digitalRead(PIN_SOS) == LOW;
  if (pressed && !buttonDown) buttonDown = now;
  if (!pressed && buttonDown) {
    if (fallDeadline && now - buttonDown > 50) {
      JsonDocument ok; ok["type"] = "fall_ok"; ok["event_id"] = fallEventId; sendJson(ok);
      fallDeadline = 0;
    }
    buttonDown = 0; sosSent = false;
  }
  if (pressed && buttonDown && !sosSent && !fallDeadline && now - buttonDown > 1500) {
    JsonDocument sos; sos["type"] = "sos"; sos["source"] = "esp32_button"; sendJson(sos);
    sosSent = true;
  }

  // buzzer pattern while a fall check is pending
  if (fallDeadline && (long)(fallDeadline - now) > 0) digitalWrite(PIN_BUZZ, (now / 300) % 2);
  else { digitalWrite(PIN_BUZZ, LOW); if (fallDeadline && (long)(fallDeadline - now) <= 0) fallDeadline = 0; }

  if (PIN_BATTERY >= 0 && now - lastBattery > 60000) {
    lastBattery = now;
    float v = analogReadMilliVolts(PIN_BATTERY) * 2 / 1000.0f;
    JsonDocument b; b["type"] = "battery"; b["level"] = constrain((v - 3.3f) / (4.2f - 3.3f), 0.0f, 1.0f);
    b["charging"] = false; sendJson(b);
  }
}
