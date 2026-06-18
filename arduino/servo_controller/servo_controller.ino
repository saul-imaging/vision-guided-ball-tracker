#include <Servo.h>

Servo panServo;

const int panServoPin = 9;
const int centerAngle = 90;
const int minAngle = 20;
const int maxAngle = 160;
const float gain = 0.035f;

int panAngle = centerAngle;

void setup() {
  Serial.begin(9600);
  panServo.attach(panServoPin);
  panServo.write(panAngle);
}

void loop() {
  if (Serial.available() > 0) {
    int errorX = Serial.parseInt();

    if (Serial.read() == '\n') {
      panAngle += static_cast<int>(gain * errorX);
      panAngle = constrain(panAngle, minAngle, maxAngle);
      panServo.write(panAngle);
    }
  }
}

