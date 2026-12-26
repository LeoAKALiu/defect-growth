"""The false changes of one site: what the method reports there where nothing has grown."""

import json
import os
from pathlib import Path

import numpy as np

from .core import level


def plain(v):
    """A number as strict JSON holds it: "inf", "-inf" and "nan" become strings."""
    return v if v is None or np.isfinite(v) else str(float(v))


class Site:
    """Repeat changes in one JSON file, one per defect: {"repeats": {defect: change}}."""

    def __init__(self, path):
        self.path = Path(path)
        # A damaged file raises here: starting again without the repeats would hide the damage
        text = self.path.read_text("utf-8") if self.path.exists() else '{"repeats": {}}'
        self.repeats = {k: float(v) for k, v in json.loads(text)["repeats"].items()}

    @property
    def n(self):
        return len(self.repeats)

    def record_repeat(self, defect, z):
        """Keep the change z of a repeat pair; a newer repeat of a defect replaces the older one."""
        if np.isnan(z):
            raise ValueError("a repeat change is NaN")
        repeats = {**self.repeats, defect: float(z)}
        text = json.dumps({"repeats": {k: plain(v) for k, v in repeats.items()}}, indent=1)
        # On the disk before it takes the old name: a power cut leaves the old file or the new one
        part = self.path.with_name(self.path.name + ".tmp")
        with part.open("w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(part, self.path)
        self.repeats = repeats

    def level(self):
        """Alarm level on the change; infinite with fewer than 9 repeats."""
        return level(list(self.repeats.values()))
