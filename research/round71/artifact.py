"""Small common byte-integrity checks for public aggregate replays, R71 onward."""
from hashlib import sha256
import json
from pathlib import Path

from dmpm.activation_cost import encode


class Archive:
    def __init__(self, script, pins):
        self.home = Path(script).resolve().parent
        self.pins = dict(pins)

    def check(self):
        for key, expected in self.pins.items():
            body = (self.home.parents[1]/key).read_bytes().replace(b"\r\n", b"\n")
            if sha256(body).hexdigest() != expected:
                raise ValueError("changed artifact: "+key)

    def load(self, name):
        data = json.loads((self.home/(name+".json")).read_bytes())
        if data.get("status") != "PARTIAL" or data.get("release") != "BLOCKED":
            raise ValueError("unexpected release status")
        return data

    def match(self, name, value):
        if encode(value) != encode(self.load(name)):
            raise ValueError("aggregate mismatch: "+name)
