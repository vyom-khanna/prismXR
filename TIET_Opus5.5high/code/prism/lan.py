"""Receive one paired Android camera stream over a local WebSocket."""
from __future__ import annotations

import json
import secrets
import sys
from threading import Condition, Thread

import cv2
import numpy as np
from websockets.exceptions import ConnectionClosed
from websockets.sync.server import serve


class PhoneCamera:
    def __init__(self, host: str, port: int):
        self.token = secrets.token_urlsafe(18)
        self.changed = Condition()
        self.client = None
        self.frame = None
        self.prediction = None
        self.server = serve(self.receive, host, port, max_size=512 * 1024, max_queue=2,
                            open_timeout=5, close_timeout=1, origins=[None], compression=None)
        port = self.server.socket.getsockname()[1]
        self.server_thread = Thread(target=self.server.serve_forever, daemon=True)
        self.server_thread.start()
        address = "<laptop-IP>" if host == "0.0.0.0" else host
        if ":" in address:
            address = f"[{address}]"
        self.pairing_url = f"ws://{address}:{port}/{self.token}"
        print(self.pairing_url, file=sys.stderr, flush=True)

    def receive(self, connection):
        if not secrets.compare_digest(connection.request.path.encode(), f"/{self.token}".encode()):
            connection.close(1008, "Incorrect pairing address")
            return
        with self.changed:
            busy = self.client is not None
            if not busy:
                self.client = connection
        if busy:
            connection.close(1013, "A phone is already connected")
            return

        try:
            connection.send('{"type":"ready"}')
            while True:
                with self.changed:
                    prediction, self.prediction = self.prediction, None
                if prediction is not None:
                    connection.send(prediction)
                try:
                    packet = connection.recv(timeout=0.05)
                except TimeoutError:
                    continue
                if not isinstance(packet, bytes) or len(packet) < 4 or packet[0] > 3 or packet[1:3] != b"\xff\xd8":
                    connection.close(1003, "Expected rotation byte and JPEG frame")
                    return
                flags = cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
                frame = cv2.imdecode(np.frombuffer(packet, dtype=np.uint8, offset=1), flags)
                if frame is None:
                    connection.close(1003, "Invalid camera frame")
                    return
                rotations = (None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE)
                if packet[0]:
                    frame = cv2.rotate(frame, rotations[packet[0]])
                with self.changed:
                    self.frame = (connection, frame)
                    self.changed.notify()
                connection.send('{"type":"ack"}')
        except ConnectionClosed:
            pass
        finally:
            with self.changed:
                self.client = self.frame = self.prediction = None
                self.changed.notify()

    def read(self):
        with self.changed:
            self.changed.wait_for(lambda: self.frame is not None, timeout=0.05)
            frame, self.frame = self.frame, None
            return frame

    def send_prediction(self, connection, prediction):
        with self.changed:
            if self.client is connection:
                self.prediction = json.dumps(prediction)

    def connected(self, connection):
        with self.changed:
            return self.client is connection

    def close(self):
        self.server.shutdown()
        self.server_thread.join()
        with self.changed:
            connection = self.client
        if connection is not None:
            connection.close(1001, "Laptop stopped streaming")
