# ESP32 wearable (MPU-6050 + optional GPS)

A cheap dedicated wearable (about USD 8 in parts) that streams the same protocol as the phone page,
so the server treats it exactly like a phone in **wearable** mode: activity recognition, fall
detection with the "I'm OK" check, SOS, GPS zones and routes, and camera fusion.

| Part | Wiring |
|------|--------|
| MPU-6050 / 6500 | SDA → GPIO21, SCL → GPIO22, VCC → 3V3, GND → GND |
| NEO-6M GPS (optional) | GPS TX → GPIO16, GPS RX → GPIO17, VCC → 3V3/5V |
| Button | GPIO0 (the BOOT button) to GND: hold 1.5 s = SOS, short press during a fall check = I'm OK |
| Buzzer / vibration motor (optional) | GPIO25 through an NPN transistor |

1. Create a device in the dashboard (Devices page) and copy its token.
2. Edit the `configuration` block at the top of `esp32_wearable.ino` (Wi-Fi, server IP, token, `USE_GPS`).
3. Arduino IDE: board "ESP32 Dev Module", install the *WebSockets* (links2004), *ArduinoJson* 7 and
   (for GPS) *TinyGPSPlus* libraries, upload.
4. The device appears online; set its wearer under the device settings so fusion can match it to the
   person's face on the cameras.

Wear it on the waist or chest, the same as the training data (UCI-HAR and SisFall are waist-worn).
The server auto-detects g vs m/s², and maps the ESP32's `millis()` clock if NTP is unavailable.
