/*
 * ╔══════════════════════════════════════════════════════════════════╗
 * ║  SmartMill Uganda — ESP32 Edge Firmware  (Wokwi / Real HW)      ║
 * ║  Demonstrates: sensor acquisition, feature extraction, MQTT     ║
 * ║  Target: ESP32 DevKit + MPU6050 + ACS712 (simulated in Wokwi)   ║
 * ║                                                                  ║
 * ║  WOKWI SETUP:                                                    ║
 * ║  1. Go to wokwi.com → New Project → ESP32                       ║
 * ║  2. Add MPU6050 (I2C: SDA=21, SCL=22)                          ║
 * ║  3. Add Potentiometer on GPIO34 (simulates ACS712 current)      ║
 * ║  4. Paste this sketch, paste diagram.json below                  ║
 * ║  5. Press Play — watch Serial Monitor for JSON feature vectors   ║
 * ║                                                                  ║
 * ║  MQTT BROKER:  broker.hivemq.com:1883  (public, no auth)        ║
 * ║  SUBSCRIBE TO: smartmill/uganda/M01/features                    ║
 * ║  VIEW LIVE:    mqtt-explorer.com  or  mqttx.app                 ║
 * ╚══════════════════════════════════════════════════════════════════╝
 */

#include <Wire.h>
#include <Arduino.h>
#include <math.h>

/* ── In real deployment: add WiFi + PubSubClient ────────────────────
   For Wokwi demo we print JSON to Serial (Serial Monitor shows it).
   Uncomment the WiFi/MQTT section for real hardware deployment.
   ──────────────────────────────────────────────────────────────────── */

// #include <WiFi.h>
// #include <PubSubClient.h>
// const char* SSID      = "YOUR_WIFI_SSID";
// const char* PASSWORD  = "YOUR_WIFI_PASSWORD";
// const char* MQTT_HOST = "broker.hivemq.com";
// const int   MQTT_PORT = 1883;
// const char* TOPIC     = "smartmill/uganda/M01/features";
// WiFiClient   espClient;
// PubSubClient mqtt(espClient);

/* ── MPU6050 registers ──────────────────────────────────────────── */
#define MPU_ADDR    0x68
#define PWR_MGMT_1  0x6B
#define ACCEL_XOUT  0x3B
#define ACCEL_SENS  16384.0   // ±2g range → 16384 LSB/g

/* ── Pin assignments ─────────────────────────────────────────────── */
#define CURRENT_PIN 34        // ACS712 analogue output (or potentiometer in Wokwi)
#define LED_PIN     2         // Built-in LED — blinks on anomaly

/* ── Parameters (must match Python simulation) ───────────────────── */
#define SAMPLE_RATE   1000    // Hz
#define WINDOW_SIZE   512     // samples per analysis window
#define FEATURE_INTERVAL_MS  500  // compute features every 500ms = every window

/* ── Global buffers ─────────────────────────────────────────────── */
float accel_x[WINDOW_SIZE], accel_y[WINDOW_SIZE], accel_z[WINDOW_SIZE];
float current_buf[WINDOW_SIZE];
int   buf_idx = 0;
unsigned long last_sample_us = 0;
unsigned long last_feature_ms = 0;
uint32_t window_count = 0;

/* ── ISO 10816 thresholds (mm/s RMS) for machines < 15kW ────────── */
#define ISO_ZONE_A  4.0f   // Normal
#define ISO_ZONE_B  7.0f   // Caution — schedule inspection
#define ISO_ZONE_C  11.0f  // Warning — fault likely

/* ── Anomaly threshold (Isolation Forest — calibrated during Phase 1) */
#define ANOMALY_THRESHOLD  0.50f  // Will be updated from cloud after training

/* ═══════════════════════════════════════════════════════════════════
   MPU6050 INIT
═══════════════════════════════════════════════════════════════════ */
void initMPU6050() {
  Wire.begin(21, 22);               // SDA=21, SCL=22 (Wokwi default)
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(PWR_MGMT_1);
  Wire.write(0);                    // Wake up MPU6050
  Wire.endTransmission(true);

  // Set accelerometer range to ±2g (highest sensitivity for small motors)
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x1C);                 // ACCEL_CONFIG register
  Wire.write(0x00);                 // ±2g
  Wire.endTransmission(true);

  // Set DLPF bandwidth to 94Hz (cuts above-motor-frequency noise)
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x1A);                 // CONFIG register
  Wire.write(0x02);                 // DLPF_CFG = 2 → 94Hz bandwidth
  Wire.endTransmission(true);

  Serial.println("{\"status\":\"MPU6050 initialized\",\"range\":\"±2g\",\"dlpf_hz\":94}");
}

/* ═══════════════════════════════════════════════════════════════════
   READ MPU6050 — single sample
═══════════════════════════════════════════════════════════════════ */
void readAccel(float &ax, float &ay, float &az) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(ACCEL_XOUT);
  Wire.endTransmission(false);
  Wire.requestFrom(MPU_ADDR, 6, true);

  int16_t raw_x = (Wire.read() << 8) | Wire.read();
  int16_t raw_y = (Wire.read() << 8) | Wire.read();
  int16_t raw_z = (Wire.read() << 8) | Wire.read();

  ax = raw_x / ACCEL_SENS;   // g
  ay = raw_y / ACCEL_SENS;
  az = raw_z / ACCEL_SENS;
}

/* ═══════════════════════════════════════════════════════════════════
   READ ACS712 — motor current
   ACS712-30A: 66mV/A, midpoint = 2.5V → ADC value 2048 at 0A
   Wokwi: potentiometer maps 0-1023 → 0-30A
═══════════════════════════════════════════════════════════════════ */
float readCurrent() {
  int adc = analogRead(CURRENT_PIN);      // 0-4095 (12-bit ADC)
  float voltage = adc * (3.3f / 4095.0f);
  float current = (voltage - 1.65f) / 0.066f;  // ACS712-30A sensitivity
  return fabsf(current);
}

/* ═══════════════════════════════════════════════════════════════════
   FEATURE EXTRACTION — mirrors Python simulation exactly
═══════════════════════════════════════════════════════════════════ */

// Compute RMS of array
float computeRMS(float *arr, int n) {
  float sum = 0;
  for (int i = 0; i < n; i++) sum += arr[i] * arr[i];
  return sqrtf(sum / n);
}

// Compute mean
float computeMean(float *arr, int n) {
  float sum = 0;
  for (int i = 0; i < n; i++) sum += arr[i];
  return sum / n;
}

// Compute kurtosis (non-Fisher: normal distribution ≈ 3.0)
float computeKurtosis(float *arr, int n) {
  float mean = computeMean(arr, n);
  float m2 = 0, m4 = 0;
  for (int i = 0; i < n; i++) {
    float d = arr[i] - mean;
    m2 += d * d;
    m4 += d * d * d * d;
  }
  m2 /= n; m4 /= n;
  if (m2 < 1e-10f) return 3.0f;
  return m4 / (m2 * m2);
}

// Compute skewness
float computeSkewness(float *arr, int n) {
  float mean = computeMean(arr, n);
  float m2 = 0, m3 = 0;
  for (int i = 0; i < n; i++) {
    float d = arr[i] - mean;
    m2 += d * d;
    m3 += d * d * d;
  }
  m2 /= n; m3 /= n;
  if (m2 < 1e-10f) return 0.0f;
  return m3 / powf(m2, 1.5f);
}

// Crest factor = peak / RMS
float computeCrestFactor(float *arr, int n) {
  float rms = computeRMS(arr, n);
  float peak = 0;
  for (int i = 0; i < n; i++) if (fabsf(arr[i]) > peak) peak = fabsf(arr[i]);
  return rms > 1e-10f ? peak / rms : 0.0f;
}

// Simple DFT — find dominant frequency and amplitude
// (Uses n=128 for speed on ESP32; full FFT needs a library)
struct FreqPeak { float freq; float amp; };

FreqPeak findPeakFreq(float *arr, int n, int sampleRate) {
  float maxAmp = 0;
  int peakBin = 1;
  // Only check bins 1..60 (0–60Hz range covers shaft harmonics)
  int maxBin = (int)(60.0f * n / sampleRate);
  for (int k = 1; k <= maxBin && k < n/2; k++) {
    float re = 0, im = 0;
    for (int t = 0; t < n; t++) {
      float angle = 2.0f * M_PI * k * t / n;
      re += arr[t] * cosf(angle);
      im -= arr[t] * sinf(angle);
    }
    float amp = sqrtf(re*re + im*im) / n;
    if (amp > maxAmp) { maxAmp = amp; peakBin = k; }
  }
  return { (float)peakBin * sampleRate / n, maxAmp };
}

/* ── Convert accelerometer g to vibration velocity mm/s (approx) ── */
// v_rms ≈ a_rms × 1000 / (2π × f_dom)  where f_dom is dominant frequency
float accelToVelocityRMS(float a_rms, float f_dominant) {
  if (f_dominant < 1.0f) f_dominant = 25.0f; // default shaft speed
  return (a_rms * 1000.0f) / (2.0f * M_PI * f_dominant);
}

/* ── Rule-based ISO 10816 alert ─────────────────────────────────── */
const char* isoZone(float vib_rms_mms) {
  if (vib_rms_mms < ISO_ZONE_A) return "A_NORMAL";
  if (vib_rms_mms < ISO_ZONE_B) return "B_CAUTION";
  if (vib_rms_mms < ISO_ZONE_C) return "C_WARNING";
  return "D_DAMAGE";
}

/* ═══════════════════════════════════════════════════════════════════
   PUBLISH FEATURE VECTOR AS JSON
   This is what gets sent via MQTT in the real deployment.
═══════════════════════════════════════════════════════════════════ */
void publishFeatures(float vib_rms, float vib_kurtosis, float vib_cf,
                     float vib_skew, float peak_freq, float peak_amp,
                     float curr_rms, float temperature,
                     const char* iso_zone, unsigned long ts) {

  // Compose JSON feature vector (mirrors the Lambda function input schema)
  char json[512];
  snprintf(json, sizeof(json),
    "{"
      "\"mill_id\":\"M01\","
      "\"ts\":%lu,"
      "\"window\":%u,"
      "\"vib_rms_mms\":%.3f,"
      "\"vib_kurtosis\":%.3f,"
      "\"vib_crest_factor\":%.3f,"
      "\"vib_skewness\":%.3f,"
      "\"fft_peak_freq_hz\":%.1f,"
      "\"fft_peak_amp\":%.5f,"
      "\"current_rms_a\":%.2f,"
      "\"temperature_c\":%.1f,"
      "\"iso_zone\":\"%s\","
      "\"alert\":%s"
    "}",
    ts, window_count,
    vib_rms, vib_kurtosis, vib_cf, vib_skew,
    peak_freq, peak_amp,
    curr_rms, temperature,
    iso_zone,
    (vib_rms > ISO_ZONE_A || curr_rms > 22.0f) ? "true" : "false"
  );

  // In Wokwi: print to Serial Monitor
  Serial.println(json);

  // In real deployment: publish via MQTT
  // mqtt.publish(TOPIC, json);

  // Blink LED if alert condition
  if (vib_rms > ISO_ZONE_A || curr_rms > 22.0f) {
    digitalWrite(LED_PIN, HIGH); delay(80); digitalWrite(LED_PIN, LOW);
  }
}

/* ═══════════════════════════════════════════════════════════════════
   SETUP
═══════════════════════════════════════════════════════════════════ */
void setup() {
  Serial.begin(115200);
  delay(500);

  pinMode(LED_PIN, OUTPUT);

  Serial.println("\n{\"status\":\"SmartMill Uganda ESP32 firmware v1.0 starting\"}");
  Serial.println("{\"config\":{\"sample_rate_hz\":1000,\"window_size\":512,\"feature_interval_ms\":500}}");

  initMPU6050();

  /* ── WiFi + MQTT (uncomment for real deployment) ─────────────────
  Serial.print("{\"status\":\"Connecting to WiFi...\"}");
  WiFi.begin(SSID, PASSWORD);
  while (WiFi.status() != WL_CONNECTED) { delay(500); Serial.print("."); }
  Serial.println("{\"status\":\"WiFi connected\",\"ip\":\"" + WiFi.localIP().toString() + "\"}");

  mqtt.setServer(MQTT_HOST, MQTT_PORT);
  mqtt.setBufferSize(512);
  while (!mqtt.connected()) {
    String clientId = "SmartMill-" + String(random(0xffff), HEX);
    if (mqtt.connect(clientId.c_str())) {
      Serial.println("{\"status\":\"MQTT connected\",\"broker\":\"" + String(MQTT_HOST) + "\"}");
    } else {
      delay(2000);
    }
  }
  ──────────────────────────────────────────────────────────────────── */

  last_sample_us  = micros();
  last_feature_ms = millis();

  Serial.println("{\"status\":\"Acquisition started — publishing feature vector every 500ms\"}");
  Serial.println("{\"header\":\"mill_id,ts,window,vib_rms_mms,vib_kurtosis,vib_cf,vib_skew,fft_freq,fft_amp,current_a,temp_c,iso_zone,alert\"}");
}

/* ═══════════════════════════════════════════════════════════════════
   LOOP
═══════════════════════════════════════════════════════════════════ */
void loop() {
  // ── Sample at SAMPLE_RATE Hz ────────────────────────────────────
  unsigned long now_us = micros();
  if (now_us - last_sample_us >= (1000000 / SAMPLE_RATE)) {
    last_sample_us = now_us;

    float ax, ay, az;
    readAccel(ax, ay, az);
    // Use resultant acceleration minus gravity component
    float a_resultant = sqrtf(ax*ax + ay*ay + (az-1.0f)*(az-1.0f));

    accel_x[buf_idx] = ax;
    accel_y[buf_idx] = ay;
    accel_z[buf_idx] = a_resultant;  // primary vibration channel
    current_buf[buf_idx] = readCurrent();

    buf_idx++;
    if (buf_idx >= WINDOW_SIZE) buf_idx = 0;  // circular buffer
  }

  // ── Compute and publish features every FEATURE_INTERVAL_MS ──────
  unsigned long now_ms = millis();
  if (now_ms - last_feature_ms >= FEATURE_INTERVAL_MS) {
    last_feature_ms = now_ms;
    window_count++;

    // Work on a copy of the circular buffer (simple: use as-is for demo)
    float *vibBuf = accel_z;
    float *curBuf = current_buf;

    // ── Time-domain features ─────────────────────────────────────
    float vib_rms_g   = computeRMS(vibBuf, WINDOW_SIZE);
    float vib_kurt    = computeKurtosis(vibBuf, WINDOW_SIZE);
    float vib_cf      = computeCrestFactor(vibBuf, WINDOW_SIZE);
    float vib_skew    = computeSkewness(vibBuf, WINDOW_SIZE);
    float curr_rms    = computeRMS(curBuf, WINDOW_SIZE);

    // ── Frequency-domain: find peak ────────────────────────────
    // Use 128-sample subset for speed (still captures 0-64Hz range)
    FreqPeak fp = findPeakFreq(vibBuf, 128, SAMPLE_RATE);

    // ── Convert to mm/s for ISO comparison ────────────────────
    float vib_rms_mms = accelToVelocityRMS(vib_rms_g, fp.freq);

    // ── Temperature (simulated — add DS18B20 for real HW) ─────
    float temperature = 52.0f + (curr_rms * 0.8f);  // approx thermal model

    // ── ISO 10816 rule-based zone ─────────────────────────────
    const char* zone = isoZone(vib_rms_mms);

    // ── Publish JSON feature vector ────────────────────────────
    publishFeatures(vib_rms_mms, vib_kurt, vib_cf, vib_skew,
                    fp.freq, fp.amp, curr_rms, temperature, zone, now_ms);

    // ── MQTT keepalive (uncomment for real deployment) ─────────
    // if (!mqtt.connected()) { /* reconnect */ }
    // mqtt.loop();
  }
}

/* ═══════════════════════════════════════════════════════════════════
   WOKWI diagram.json — paste this into the "diagram.json" tab
   (Components: ESP32 + MPU6050 + Potentiometer)
═══════════════════════════════════════════════════════════════════

{
  "version": 1,
  "author": "SmartMill Uganda",
  "editor": "wokwi",
  "parts": [
    { "type": "wokwi-esp32-devkit-v1", "id": "esp", "top": 80, "left": 200, "attrs": {} },
    { "type": "wokwi-mpu6050",         "id": "mpu", "top": 80, "left": 10,  "attrs": { "i2cAddress": "0x68" } },
    { "type": "wokwi-potentiometer",   "id": "pot", "top": 280,"left": 10,  "attrs": {} }
  ],
  "connections": [
    ["mpu:VCC",  "esp:3V3", "red",    []],
    ["mpu:GND",  "esp:GND", "black",  []],
    ["mpu:SDA",  "esp:21",  "green",  []],
    ["mpu:SCL",  "esp:22",  "blue",   []],
    ["pot:VCC",  "esp:3V3", "red",    []],
    ["pot:GND",  "esp:GND", "black",  []],
    ["pot:SIG",  "esp:34",  "orange", []]
  ]
}

═══════════════════════════════════════════════════════════════════ */
