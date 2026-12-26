"""One request in, one result out: from Python, from a table of pairs or over MQTT."""

import json
import logging
import os
import queue
import re
import threading
import time
from pathlib import Path

import numpy as np

from .core import measure, read_photo
from .models import Matcher, Tracker
from .site import Site

log = logging.getLogger(__name__)

PATH = (str, os.PathLike)
FIELDS = dict(id=str, site=str, defect=str, reference=PATH, photo=PATH)


def _percent(z):
    return float(100 * np.expm1(z)) if np.isfinite(z) else None


class Service:
    """Measures pairs and keeps the repeat changes of each site as <folder>/<site>.json.

    The models are created at the first request that needs them.
    """

    def __init__(self, folder, matcher=None, tracker=None):
        self.folder, self.matcher, self.tracker = Path(folder), matcher, tracker
        self.folder.mkdir(parents=True, exist_ok=True)
        # A site is read, measured for seconds and written back: two threads would lose repeats
        self.lock = threading.Lock()

    def handle(self, request):
        """Result of one request, ready for strict JSON. Never raises: see status and reason."""
        start, given = time.perf_counter(), request if isinstance(request, dict) else {}
        out = {
            k: v if isinstance(v := given.get(k), str) else None for k in ("id", "site", "defect")
        }
        keys = ("change_percent", "certainty", "alarm_level_percent")
        out.update(status="error", **dict.fromkeys(keys), repeat_pairs=0)
        try:
            with self.lock:
                self._handle(given, out)
        except Exception as e:
            out.update(status="error", reason=" ".join(f"{type(e).__name__}: {e}".split()))
            # The traceback only where neither the request nor a file explains the error
            unexpected = not isinstance(e, (ValueError, OSError))
            log.warning("request %s: %s", out["id"], out["reason"], exc_info=unexpected)
        out["seconds"] = round(time.perf_counter() - start, 3)
        return out

    def _handle(self, request, out):
        bad = [k for k, t in FIELDS.items() if not (request.get(k) and isinstance(request[k], t))]
        if bad:
            raise ValueError("missing or not text: " + ", ".join(bad))
        box, repeat = request.get("box"), request.get("repeat", False)
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            raise ValueError("box must be [x0, y0, x1, y1]")
        if not isinstance(repeat, bool):
            raise ValueError("repeat must be true or false")
        if not re.fullmatch("[A-Za-z0-9_-]+", request["site"]):  # it becomes a file name
            raise ValueError("site may hold only letters, digits, - and _")
        site = Site(self.folder / f"{request['site']}.json")
        limit = site.level()
        out.update(repeat_pairs=site.n, alarm_level_percent=_percent(limit))
        A, B = read_photo(request["reference"]), read_photo(request["photo"])
        self.matcher = self.matcher or Matcher()
        self.tracker = self.tracker or Tracker()
        m = measure(A, B, box, self.matcher, self.tracker)
        z, certainty = m["change"], m["certainty"]
        out["certainty"] = certainty if np.isfinite(certainty) else None
        if m["status"] == "refused":
            reason = "the two photos could not be registered at the defect"
            out.update(status="not_measured", reason=reason)
            return
        out["change_percent"] = _percent(z)
        if repeat:
            site.record_repeat(request["defect"], z)
            out.update(repeat_pairs=site.n, alarm_level_percent=_percent(site.level()))
            out["status"] = "repeat_recorded"
        elif m["status"] == "no_outline":
            photo = "second" if m["area_a"] else "first"
            out.update(
                status="not_measured", reason=f"no outline of the defect in the {photo} photo"
            )
        elif np.isinf(limit):
            out["status"] = "no_level_yet"
        else:
            out["status"] = "growth_alarm" if z > limit else "no_growth_shown"


def run_mqtt(
    service,
    host,
    port,
    username=None,
    password=None,
    request_topic="growth/request",
    result_topic="growth/result",
):
    """Answer every request on request_topic with a result on result_topic; does not return."""
    if not result_topic or set("+#") & set(result_topic):
        # publish would raise in the one worker and leave a service that never answers
        raise ValueError(f"not a topic to publish to: {result_topic!r}")
    import paho.mqtt.client as mqtt

    if mqtt.topic_matches_sub(request_topic, result_topic):
        raise ValueError(f"{request_topic!r} would bring the results back as requests")

    jobs = queue.Queue()
    version = getattr(mqtt, "CallbackAPIVersion", None)  # paho-mqtt 2 asks for it, 1.6 has none
    client = mqtt.Client(version.VERSION2) if version else mqtt.Client()
    if username:
        client.username_pw_set(username, password)

    def connected(client, userdata, flags, code, properties=None):
        log.info("broker %s:%s answered: %s", host, port, code)
        if code == 0:  # here and not once at the start: a reconnect loses the subscription
            client.subscribe(request_topic, qos=1)

    def work():
        while True:
            payload = jobs.get()
            try:
                request = json.loads(payload)
            except Exception:  # whatever was sent, the one worker must live on
                request = None
            result = service.handle(request)
            client.publish(result_topic, json.dumps(result, allow_nan=False), qos=1)

    client.on_connect = connected
    client.on_connect_fail = lambda *_: log.warning("no broker at %s:%s, trying again", host, port)
    client.on_message = lambda client, userdata, message: jobs.put(message.payload)
    # Measuring takes seconds: in the network thread it would let the connection time out
    threading.Thread(target=work, daemon=True).start()
    client.connect_async(host, port)
    client.loop_forever(retry_first_connection=True)
