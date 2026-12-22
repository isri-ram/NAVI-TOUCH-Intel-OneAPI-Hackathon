from navi_touch import servo as servo_module
from navi_touch.servo import Servo


class FakeSerial:
    def __init__(self):
        self.written, self.replies = [], b""

    def write(self, data):
        self.written.append(data)

    def read(self, size):
        data, self.replies = self.replies[:size], self.replies[size:]
        return data


def test_waits_for_the_arduino_before_sending_again():
    port = FakeSerial()
    servo = Servo("fake", port)
    assert servo.point("left")
    assert not servo.point("right")
    port.replies = b"1"
    assert servo.point("right")
    assert port.written == [b"1", b"2"]


def test_a_lost_reply_does_not_block_forever(monkeypatch):
    now = 100.0
    monkeypatch.setattr(servo_module.time, "monotonic", lambda: now)
    port = FakeSerial()
    servo = Servo("fake", port)
    servo.point("center")
    now += 5
    assert not servo.point("left")
    now += 6
    assert servo.point("left")
