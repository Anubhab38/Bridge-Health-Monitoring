/*
  Bridge Health Monitor - v1 lab prototype
  ESP32-S3 N16R8 + MPU6050 + 1.3" OLED (U8g2)
  int8 dense autoencoder (100x6 window) on TensorFlow Lite Micro

  Put bridge_autoencoder_int8_model.h in THIS folder next to the .ino.
  Libraries: Chirale_TensorFlowLite, Adafruit MPU6050, U8g2

  Core 0: samples the MPU at 100 Hz (hardware I2C), builds 1 s windows, runs the model.
  Core 1 (loop): OLED + Serial. OLED uses software I2C, so its refresh can't disturb sampling.
*/

#include <Wire.h>
#include <Adafruit_Sensor.h>
#include <Adafruit_MPU6050.h>
#include <U8g2lib.h>

#include <Chirale_TensorFlowLite.h>
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "bridge_autoencoder_int8_model.h"   // gives TFLMgetResolver() + TFLM_bridge_autoencoder_int8_model[]

// ======================= USER CONFIG =======================
// Pins (avoid GPIO 26-37 on N16R8: flash/PSRAM. Avoid 0,3,45,46 strapping pins)
constexpr int MPU_SDA  = 8,  MPU_SCL  = 9;    // hardware I2C (Wire)
constexpr int OLED_SDA = 4,  OLED_SCL = 5;    // software I2C - any free GPIOs work

// 1.3" OLEDs are usually SH1106. If yours is SSD1306 set this to 0.
#define OLED_IS_SH1106 1

// Model / windowing (fixed by the trained model)
constexpr int WIN    = 100;   // samples per window = 1 s at 100 Hz
constexpr int NF     = 6;     // AccX AccY AccZ GyroX GyroY GyroZ  (NO magnitude)
constexpr int STRIDE = 25;    // run inference every 25 new samples (0.25 s)

// Decision logic - TUNE THIS (see guide)
constexpr float THRESH        = 2.5f;  // reconstruction MSE (z-score units). Colab INT8 99th-pct value = 1.4533 (more sensitive, ~3% false alarms)
constexpr int   BAD_TO_ALARM  = 2;     // consecutive windows above THRESH -> ANOMALY
constexpr int   GOOD_TO_CLEAR = 4;     // consecutive windows below THRESH -> back to NORMAL

// 1 = measure a still baseline at boot and use it as the mean (robust to mounting/orientation/gyro bias)
// 0 = use TRAIN_MEAN exactly as in training
#define RECENTER_ON_BOOT 1

// Scaler = exactly your notebook: mean/std of the TRAIN split (first 70% = 43003 rows), pandas std (ddof=1).
const float TRAIN_MEAN[NF] = {-9.18703664f, -0.46651082f, -4.34381221f, -0.01114006f, -0.01780927f, 0.01549332f};
const float TRAIN_STD[NF]  = { 0.01476539f,  0.01079322f,  0.01744546f,  0.00041250f,  0.00049923f,  0.00049171f};
// ===========================================================

#if OLED_IS_SH1106
U8G2_SH1106_128X64_NONAME_F_SW_I2C u8g2(U8G2_R0, /*clock=*/OLED_SCL, /*data=*/OLED_SDA, U8X8_PIN_NONE);
#else
U8G2_SSD1306_128X64_NONAME_F_SW_I2C u8g2(U8G2_R0, /*clock=*/OLED_SCL, /*data=*/OLED_SDA, U8X8_PIN_NONE);
#endif

constexpr int ARENA_SIZE = 64 * 1024;
alignas(16) static uint8_t tensorArena[ARENA_SIZE];

Adafruit_MPU6050 mpu;

tflite::MicroInterpreter* interp = nullptr;
TfLiteTensor* inT  = nullptr;
TfLiteTensor* outT = nullptr;

float baseMean[NF];
float zbuf[WIN][NF];           // ring buffer of z-scored samples
int head = 0, filled = 0, sinceInfer = 0;

struct Shared { float score; bool anomaly; bool valid; uint32_t windows; };
Shared shared = {0.0f, false, false, 0};
portMUX_TYPE mux = portMUX_INITIALIZER_UNLOCKED;
int  badCnt = 0, goodCnt = 0;
bool alarmState = false;

// ---------- helpers ----------
void showMsg(const char* l1, const char* l2 = "") {
  u8g2.clearBuffer();
  u8g2.setDrawColor(1);
  u8g2.setFont(u8g2_font_6x10_tf);
  u8g2.drawStr(0, 10, "Bridge Health v1");
  u8g2.setFont(u8g2_font_ncenB14_tr);
  u8g2.drawStr(0, 38, l1);
  u8g2.setFont(u8g2_font_6x10_tf);
  u8g2.drawStr(0, 58, l2);
  u8g2.sendBuffer();
}

void fatal(const char* msg) {
  Serial.println(msg);
  showMsg("ERROR", msg);
  while (true) delay(1000);
}

bool readRaw(float* v) {
  sensors_event_t a, g, t;
  if (!mpu.getEvent(&a, &g, &t)) return false;
  v[0] = a.acceleration.x; v[1] = a.acceleration.y; v[2] = a.acceleration.z;   // m/s^2
  v[3] = g.gyro.x;         v[4] = g.gyro.y;         v[5] = g.gyro.z;           // rad/s
  return true;
}

void calibrateBaseline() {
  for (int f = 0; f < NF; f++) baseMean[f] = TRAIN_MEAN[f];
#if RECENTER_ON_BOOT
  static float cal[300][NF];
  const int N = 300;
  for (int attempt = 0; attempt < 5; attempt++) {
    showMsg("Hold still", "calibrating 3 s");
    for (int i = 0; i < N; i++) {
      while (!readRaw(cal[i])) delay(1);
      delay(10);
    }
    float m[NF] = {0}, s[NF] = {0};
    for (int i = 0; i < N; i++) for (int f = 0; f < NF; f++) m[f] += cal[i][f];
    for (int f = 0; f < NF; f++) m[f] /= N;
    for (int i = 0; i < N; i++) for (int f = 0; f < NF; f++) { float d = cal[i][f] - m[f]; s[f] += d * d; }
    bool still = true;
    for (int f = 0; f < 3; f++) { s[f] = sqrtf(s[f] / N); if (s[f] > 5.0f * TRAIN_STD[f]) still = false; }
    for (int f = 0; f < NF; f++) baseMean[f] = m[f];
    if (still) break;
    showMsg("Moving!", "retrying...");
    delay(1000);
  }
#endif
  Serial.print("baseline mean:");
  for (int f = 0; f < NF; f++) { Serial.print(' '); Serial.print(baseMean[f], 5); }
  Serial.println();
}

void runInference() {
  const float inScale  = inT->params.scale;
  const int   inZp     = inT->params.zero_point;
  const float outScale = outT->params.scale;
  const int   outZp    = outT->params.zero_point;

  int8_t* in = inT->data.int8;
  for (int t = 0; t < WIN; t++) {
    int r = (head + t) % WIN;                       // head = oldest sample once buffer is full
    for (int f = 0; f < NF; f++) {
      float q = roundf(zbuf[r][f] / inScale) + inZp;
      q = fminf(127.0f, fmaxf(-128.0f, q));
      in[t * NF + f] = (int8_t)q;
    }
  }

  uint32_t t0 = micros();
  if (interp->Invoke() != kTfLiteOk) { Serial.println("Invoke failed"); return; }
  uint32_t dt = micros() - t0;

  const int8_t* out = outT->data.int8;
  double se = 0.0;
  for (int t = 0; t < WIN; t++) {
    int r = (head + t) % WIN;
    for (int f = 0; f < NF; f++) {
      float y = ((int)out[t * NF + f] - outZp) * outScale;
      float d = y - zbuf[r][f];
      se += (double)d * d;
    }
  }
  float score = (float)(se / (WIN * NF));

  if (score > THRESH) { badCnt++;  goodCnt = 0; }
  else                { goodCnt++; badCnt = 0; }
  if (!alarmState && badCnt >= BAD_TO_ALARM)  alarmState = true;
  if (alarmState  && goodCnt >= GOOD_TO_CLEAR) alarmState = false;

  portENTER_CRITICAL(&mux);
  shared.score = score; shared.anomaly = alarmState; shared.valid = true; shared.windows++;
  portEXIT_CRITICAL(&mux);

  static bool first = true;
  if (first) { Serial.printf("first inference: %lu us\n", (unsigned long)dt); first = false; }
}

void samplerTask(void*) {
  TickType_t last = xTaskGetTickCount();
  for (;;) {
    float v[NF];
    if (readRaw(v)) {
      for (int f = 0; f < NF; f++) zbuf[head][f] = (v[f] - baseMean[f]) / TRAIN_STD[f];
      head = (head + 1) % WIN;
      if (filled < WIN) filled++;
      if (filled == WIN && ++sinceInfer >= STRIDE) { sinceInfer = 0; runInference(); }
    }
    vTaskDelayUntil(&last, pdMS_TO_TICKS(10));      // 100 Hz
  }
}

void drawStatus(const Shared& s) {
  const bool inv = s.valid && s.anomaly;            // anomaly = white screen, black text
  u8g2.clearBuffer();
  if (inv) { u8g2.setDrawColor(1); u8g2.drawBox(0, 0, 128, 64); u8g2.setDrawColor(0); }
  else     { u8g2.setDrawColor(1); }

  u8g2.setFont(u8g2_font_6x10_tf);
  u8g2.drawStr(0, 10, "Bridge Health  v1");

  u8g2.setFont(u8g2_font_ncenB14_tr);
  if (!s.valid) {
    u8g2.drawStr(0, 38, "STARTING");
  } else {
    u8g2.drawStr(0, 34, s.anomaly ? "ANOMALY" : "NORMAL");
    char buf[32];
    snprintf(buf, sizeof(buf), "score %.2f  thr %.1f", s.score, THRESH);
    u8g2.setFont(u8g2_font_6x10_tf);
    u8g2.drawStr(0, 47, buf);
    int w = (int)(fminf(1.0f, fmaxf(0.0f, s.score / (2.0f * THRESH))) * 124.0f);
    u8g2.drawFrame(0, 52, 128, 12);
    u8g2.drawBox(2, 54, w, 8);
  }
  u8g2.sendBuffer();
}

// ---------- Arduino ----------
void setup() {
  Serial.begin(115200);
  uint32_t t0 = millis();
  while (!Serial && millis() - t0 < 3000) delay(10);

  u8g2.begin();
  showMsg("Booting");

  Wire.begin(MPU_SDA, MPU_SCL);
  Wire.setClock(400000);
  if (!mpu.begin(0x68, &Wire)) fatal("MPU6050 not found");
  // Must match the sketch you used to log the CSV (inferred from the CSV's value steps/noise)
  mpu.setAccelerometerRange(MPU6050_RANGE_4_G);
  mpu.setGyroRange(MPU6050_RANGE_500_DEG);
  mpu.setFilterBandwidth(MPU6050_BAND_21_HZ);
  delay(500);

  const tflite::Model* model = tflite::GetModel(TFLM_bridge_autoencoder_int8_model);
  if (model->version() != TFLITE_SCHEMA_VERSION) fatal("Schema mismatch");
  static auto resolver = TFLMgetResolver();
  static tflite::MicroInterpreter staticInterp(model, resolver, tensorArena, ARENA_SIZE);
  interp = &staticInterp;
  if (interp->AllocateTensors() != kTfLiteOk) fatal("Arena too small");
  inT  = interp->input(0);
  outT = interp->output(0);
  if (inT->type != kTfLiteInt8 || inT->bytes != WIN * NF) fatal("Bad input tensor");
  Serial.printf("arena used: %u bytes | in scale %.5f zp %d | out scale %.5f zp %d\n",
                (unsigned)interp->arena_used_bytes(),
                inT->params.scale, (int)inT->params.zero_point,
                outT->params.scale, (int)outT->params.zero_point);

  calibrateBaseline();
  showMsg("Starting");
  xTaskCreatePinnedToCore(samplerTask, "sampler", 8192, nullptr, 2, nullptr, 0);
}

void loop() {
  static uint32_t lastWin = 0, lastDraw = 0;
  Shared s;
  portENTER_CRITICAL(&mux); s = shared; portEXIT_CRITICAL(&mux);

  if (s.windows != lastWin) {                       // Serial Plotter friendly
    lastWin = s.windows;
    Serial.printf("score:%.3f,thresh:%.2f,anomaly:%d\n", s.score, THRESH, s.anomaly ? 1 : 0);
  }
  if (millis() - lastDraw >= 250) { lastDraw = millis(); drawStatus(s); }
  delay(10);
}
