"""The drone side: which defects a photo shows, and one measuring request for each of them.

Nothing here knows a vehicle, a broker or a cloud, and only the standard library is used. The
program that flies the drone calls plan, expect and taken when these things happen; `send` gets the
requests. See "In a drone system" in the README.
"""

import contextlib
import copy
import hashlib
import logging
import math
import os
import uuid
from concurrent.futures import ThreadPoolExecutor

MAX_OPEN = 10_000  # photos whose files never came must not pile up in a program that runs for months

log = logging.getLogger(__name__)


def usable(defects):
    """The complete entries of a list of defects, in order. The others are logged and dropped.

    An entry is {"site", "defect", "reference", "box": [x0, y0, x1, y1]}, and "repeat": true for a
    second photo of the same day. Lists come from a plan or a cloud, so every part is checked.
    """
    if not isinstance(defects, (list, tuple)):
        log.warning("not a list of defects: %r", defects)
        return []
    good = []
    for d in defects:
        try:
            x0, y0, x1, y1 = d["box"]
            ok = (
                all(isinstance(d[k], str) and d[k] for k in ("site", "defect", "reference"))
                and all(type(v) in (int, float) for v in d["box"])
                and 0 <= x0 < x1 < math.inf  # false for NaN too
                and 0 <= y0 < y1 < math.inf
                # A "false" as text must not feed a real change into the alarm level of the site
                and isinstance(d.get("repeat", False), bool)
            )
        except (AttributeError, KeyError, TypeError, ValueError):
            ok = False
        if ok:
            good.append(d)
        else:
            log.warning("dropping an unusable defect: %r", d)
    return good


class DroneLink:
    """Turns the photos of a flight into measuring requests, beside the flight and never in its way.

    send(request) takes the requests one at a time, on a thread of the link. It may measure at once,
    as Service.handle does, or pass the request on. fetch(key, path), if given, downloads the
    reference photo `key` to `path` or raises; without it `reference` is the path of a file. Both
    need a time limit of their own: while one of them hangs, everything after it waits.

    The methods never raise, and all but close return at once. Whatever goes wrong is logged.
    """

    def __init__(self, send, fetch=None, folder="references"):
        self._send, self._fetch, self._folder = send, fetch, os.path.abspath(folder)
        self._open = {}  # shot -> its defects. Only the thread of the link touches it
        # One thread: a request leaves only after the downloads that were asked for before it
        self._jobs = ThreadPoolExecutor(max_workers=1, thread_name_prefix="defect-growth")

    def plan(self, defects):
        """The defects of the coming flight are known: fetch the reference photos not here yet."""
        self._later(self._download, defects)

    def expect(self, shot, defects):
        """Photo `shot` shows these defects. `shot` is any text or number, and comes before taken."""
        self._later(self._remember, shot, defects)

    def taken(self, shot, photo):
        """The file of photo `shot` is here. It may come late, when the drone is somewhere else."""
        self._later(self._request, shot, photo)

    def close(self):
        """Wait until the requests of every file given so far are sent. Files after it are lost."""
        self._jobs.shutdown()

    def _later(self, job, *args):
        try:
            # Copied now: the caller may go on using its lists
            self._jobs.submit(self._run, job, *copy.deepcopy(args))
        except Exception:  # closed, not to be copied, or no thread to be had
            log.exception("%s not queued", job.__name__)

    @staticmethod
    def _run(job, *args):
        try:
            job(*args)
        except BaseException:  # on the thread of the link: a sys.exit() in `send` ends nothing here
            log.exception("%r failed", job)

    def _path(self, reference):
        if self._fetch is None:
            return os.path.abspath(reference)
        # Hashed: a key from outside must not name a file outside the folder
        name = hashlib.sha1(reference.encode(errors="surrogatepass")).hexdigest()
        return os.path.join(self._folder, name)

    def _download(self, defects):
        for key in dict.fromkeys(d["reference"] for d in usable(defects) if self._fetch):
            path = self._path(key)
            if os.path.exists(path):  # a changed photo needs a new key
                continue
            part = f"{path}.{uuid.uuid4().hex}.part"  # so a broken download is never taken for a photo
            try:
                os.makedirs(self._folder, exist_ok=True)
                self._fetch(key, part)
                with open(part, "rb+") as f:
                    os.fsync(f.fileno())  # an empty file after a power cut would stay for good
                os.replace(part, path)
            except BaseException:  # its requests still go out: an answer "error" is better than none
                log.exception("reference photo %r not downloaded", key)
                with contextlib.suppress(OSError):
                    os.remove(part)

    def _remember(self, shot, defects):
        self._open.pop(str(shot), None)  # an id used again
        self._open[str(shot)] = usable(defects)
        if len(self._open) > MAX_OPEN:
            oldest = next(iter(self._open))
            del self._open[oldest]
            log.warning("photo %s is forgotten: its file never came", oldest)

    def _request(self, shot, photo):
        photo = os.path.abspath(photo)  # the measuring program may run in another folder
        name = os.path.splitext(os.path.basename(photo))[0]
        defects = self._open.pop(str(shot), None)
        if defects is None:
            log.warning("no request for photo %s: not expected, or its file came before", shot)
            return
        self._download(defects)  # what was not in the plan, or failed then
        for n, d in enumerate(defects):
            request = dict(id=f"{name}-{n}", site=d["site"], defect=d["defect"], box=d["box"])
            request.update(reference=self._path(d["reference"]), photo=photo)
            self._run(self._send, {**request, "repeat": d.get("repeat", False)})
