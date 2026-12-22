// Moves the Navi-Touch servo on commands from navi_touch/servo.py.
// Commands: '0' sweep once (path ahead), '1' turn left, '2' turn right.
// Every command is echoed back once the movement is finished.

#include <Servo.h>

const int SERVO_PIN = 9;
const int STEP_DEGREES = 5;
const int STEP_DELAY_MS = 15;

Servo servo;
int position = 90;

void moveTo(int degrees) {
  servo.write(degrees);
  delay(STEP_DELAY_MS);
}

void sweep() {
  for (int degrees = 0; degrees <= 180; degrees++) moveTo(degrees);
  for (int degrees = 180; degrees >= 0; degrees--) moveTo(degrees);
  moveTo(position);  // go back to where left and right turns continue from
}

void turn(int degrees) {
  position = constrain(position + degrees, 0, 180);
  moveTo(position);
}

void setup() {
  servo.attach(SERVO_PIN);
  servo.write(position);
  Serial.begin(9600);
}

void loop() {
  if (Serial.available() == 0) return;
  char command = Serial.read();
  switch (command) {
    case '0': sweep(); break;
    case '1': turn(-STEP_DEGREES); break;
    case '2': turn(STEP_DEGREES); break;
    default: return;
  }
  Serial.write(command);
}
