"""Moves the servo on the glasses, through an Arduino connected over USB."""

import time

COMMANDS = {"center": b"0", "left": b"1", "right": b"2"}
STARTUP_SECONDS = 2  # an Arduino restarts when its serial port is opened
REPLY_TIMEOUT_SECONDS = 10  # a full sweep takes about 5.5 seconds


class Servo:
    """The Arduino echoes each command once the movement is finished, so send one at a time."""

    def __init__(self, port: str, connection=None):
        if connection is None:
            import serial

            connection = serial.Serial(port, 9600, timeout=0)
            time.sleep(STARTUP_SECONDS)
        self.connection = connection
        self.sent_at: float | None = None

    def point(self, direction: str) -> bool:
        """Start a movement without waiting for it. Returns False while the last one is still running."""
        if self.sent_at is not None:
            finished = bool(self.connection.read(64))
            if not finished and time.monotonic() - self.sent_at < REPLY_TIMEOUT_SECONDS:
                return False
        self.connection.write(COMMANDS[direction])
        self.sent_at = time.monotonic()
        return True

    def close(self) -> None:
        self.connection.close()
