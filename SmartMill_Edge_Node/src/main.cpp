#include <Arduino.h>

// Serial + SSD1306 OLED minimal integration
#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>

// MPU6050 IMU
#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>

#include <WiFi.h>
#include <PubSubClient.h>

#define OLED_WIDTH 128
#define OLED_HEIGHT 64

// I2C pins for ESP32 in Wokwi
#define I2C_SDA 21
#define I2C_SCL 22

// Analog pin for ACS712 Potentiometer, motor load simulation
#define MOTOR_LOAD_PIN 34

// Cloud and Network Config
const char* ssid = "Wokwi-GUEST";
const char* password = "";
// Try the Mosquitto test broker instead of HiveMQ
const char* mqtt_server = "test.mosquitto.org"; 
const char* topic = "smartmill/uganda/M01/features";

Adafruit_SSD1306 display(OLED_WIDTH, OLED_HEIGHT, &Wire, -1);
Adafruit_MPU6050 mpu;
WiFiClient espClient;
PubSubClient client(espClient);

// MQTT Reconnect Logic
void reconnect() {
  while (!client.connected()) {
    Serial.print("Attempting MQTT connection...");

    // Create a random client ID to avoid conflict
    String clientId = "SmartMill_M01_";
    clientId += String(random(0xffff), HEX);
    
    //Attemp to connect
    if (client.connect(clientId.c_str())) {
      Serial.println("Connected to Mosquitto broker!");
    } else {
      Serial.print("Failed, rc=");
      Serial.print(client.state());
      Serial.println(" try again in 5 seconds");
      delay(5000);
    }
  }
}

void setup() {
  Serial.begin(115200);
  delay(500);

  // Start I2C on the pins used in the Wokwi diagram
  Wire.begin(I2C_SDA, I2C_SCL);

  // Initialize OLED
  if (!display.begin(SSD1306_SWITCHCAPVCC, 0x3C)) {
    Serial.println("{\"status\":\"OLED init failed\"}");
    // If OLED init fails, continue running but don't attempt to draw
  } else {
    display.clearDisplay();
    display.setTextSize(1);
    display.setTextColor(SSD1306_WHITE);
    display.setCursor(0, 0);
    display.println("SmartMill Uganda");
    display.println("Booting System....");
    display.println("OLED init OK");
    display.display();
  }

  // Initialize MPU6050
  if (!mpu.begin()) {
    Serial.println("{\"status\":\"MPU6050 init failed\"}");
    if (display.width() > 0) {
      display.println("MPU6050 Error!");
      display.display();
    }
  } else {
    Serial.println("{\"status\":\"MPU6050 init OK\"}");
    if (display.width() > 0) {
      display.println("MPU6050 OK");
      display.display();
    }
  }

  // Connect to WiFi
  Serial.print("Connecting to WiFi...");
  WiFi.begin(ssid, password);

  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }

  Serial.println("Connected to WiFi");

  // Setup MQTT Client
  // client.setServer(mqtt_server, 1883);
  // client.setBufferSize(512);     // Essential for your feature JSON [cite: 416]
  // client.setSocketTimeout(15);   // Helps prevent the previous -4 error [cite: 436]

  Serial.println("{\"status\":\"ESP32 boot OK\"}");
}

void loop() {
  // // Maintain MQTT connection
  // if (WiFi.status() == WL_CONNECTED) {
  //   if (!client.connected()) {
  //     reconnect();
  //   }
  //   client.loop();
  // }

  static unsigned long last = 0;
  unsigned long now = millis();

  // Send data every second to avoid spamming the free public broker

  if (now - last >= 1000) {
    last = now;

    //Get real sensor data
    sensors_event_t a, g, temp;
    mpu.getEvent(&a, &g, &temp);

    // Get simulated current data (ACS712)
    int adc = analogRead(MOTOR_LOAD_PIN);
    float realCurr = adc * (30.0f / 4095.0f); // Map 12-bit ADC to 0-30Amps

  
    // Compute Real RMS Vibration (Vector Magnitude)
    // Formula: sqrt(ax^2 + ay^2 + az^2)
    float realVib = sqrt(sq(a.acceleration.x) + sq(a.acceleration.y) + sq(a.acceleration.z));


    // Determine Status (ISO Zone + Current Overload)
    String statusStr = "NORMAL";
    if (realVib > 7.0) {
      statusStr = "C_WARNING"; // ISO 10816 Zone C
    } else if (realVib > 4.0) {
      statusStr = "B_CAUTION"; // ISO 10816 Zone B
    }

    if (realCurr > 24.0) {
      statusStr += "OVERLOAD!"; // Over rated current
    }


    // Serial JSON heartbeat + telemetry
    char json[256];
    snprintf(json, sizeof(json),
      "{\"ts\":%lu,\"vib_rms\":%.2f,\"curr\":%.2f,\"temp\":%.1f,\"status\":\"%s\"}",
      now, realVib, realCurr, temp.temperature, statusStr.c_str());
    Serial.println(json);

    // Publish to Cloud
    bool published = false;
    if (client.connected()){
      published = client.publish(topic, json);
    }

    // Update OLED (only if initialized)
    if (display.width() > 0) {
      display.clearDisplay();
      display.setCursor(0, 0);
      display.setTextSize(1);
      display.setTextColor(SSD1306_WHITE);

      // display.print("Cloud: ");
      // display.println(published ? "LIVE" : "OFFLINE");
      // display.println("---------------------");

      display.println("SmartMill: ACTIVE");
      display.println("------------------");

      // Keep lines short to fit 128x64
      char line[64];
      snprintf(line, sizeof(line), "VIB_RMS: %.2f mm/s", realVib);
      display.println(line);
      snprintf(line, sizeof(line), "Load: %.2f A", realCurr);
      display.println(line);
      snprintf(line, sizeof(line), "Temp: %.1f C", temp.temperature);
      display.println(line);
      snprintf(line, sizeof(line), "Status: %s\n", statusStr.c_str());
      display.println(line);

      display.display();
    }
  }
}
