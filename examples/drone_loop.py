"""A drone system in small: a flight for the repeat photos, the next visit, and a photo taken again.

No drone, photo, card or network is needed. `Drone` stands for the software that flies yours. What
has to go into that software are the calls of `link` in `fly`.
"""

import tempfile
from pathlib import Path

import cv2
import numpy as np
from synthetic import BOX, DrawnMatcher, DrawnTracker, H, draw

from defect_growth.drone import DroneLink
from defect_growth.service import Service


class Drone:
    """Takes photos at its stops. Their files arrive after landing, and not in order."""

    def __init__(self, folder, on_file):
        self.folder, self.on_file, self.card = folder, on_file, []

    def shoot(self, shot, picture):
        file = self.folder / f"{shot}.png"
        cv2.imwrite(str(file), picture)
        self.card.append((shot, str(file)))

    def land(self):
        for shot, file in reversed(self.card):
            self.on_file(shot, file)


class Matcher(DrawnMatcher):
    """Is certain of nothing in a photo that is too dark."""

    def __call__(self, A, B, box):
        self.certainty = float(B.mean() > 60)
        return super().__call__(A, B, box)


def fly(name, pictures, defects, service, folder, repeat=False):
    """One flight with a photo at every stop of `pictures`. Returns the result of each stop."""
    results = {}

    def send(request):  # here the measuring runs beside the flight; over MQTT this would publish
        result = service.handle(request)
        results[result["defect"]] = result

    link = DroneLink(send)
    link.plan(list(defects.values()))
    drone = Drone(folder, on_file=link.taken)
    for stop, picture in pictures.items():
        shot = f"{name}-{stop}"
        link.expect(shot, [{**defects[stop], "repeat": repeat}])
        drone.shoot(shot, picture)
    drone.land()
    link.close()
    for stop in pictures:
        r = results[stop]
        change, level = r["change_percent"], r["alarm_level_percent"]
        print(
            f"{name}, {stop}: {r['status']}",
            "" if change is None else f"change {change:+.1f} %",
            "" if level is None else f"level {level:+.1f} %",
            sep="  ",
        )
    return results


def main(folder):
    reference = folder / "reference.png"
    cv2.imwrite(str(reference), draw())
    # One defect at each stop. All look alike here, but the level counts them as nine defects
    entry = dict(site="bridge-7", reference=str(reference), box=BOX)
    defects = {f"stop-{n}": {**entry, "defect": f"stop-{n}"} for n in range(1, 10)}
    service = Service(folder / "sites", Matcher(H), DrawnTracker())
    now = [defects, service, folder]

    def look(growth=1.0):
        return draw(growth, H, (2200, 1700))

    # The same day, nothing has grown: these pairs set the alarm level. The factors play the scatter
    scatter = zip(defects, np.linspace(0.96, 1.04, 9))
    fly("repeat", {stop: look(g) for stop, g in scatter}, *now, repeat=True)

    # The next visit: stop 1 as it was, stop 2 grown by half, stop 3 photographed in the dark
    visit = fly("visit", {"stop-1": look(), "stop-2": look(1.5), "stop-3": look() // 5}, *now)
    again = [stop for stop, r in visit.items() if r["status"] == "not_measured"]
    return visit, fly("again", {stop: look() for stop in again}, *now)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temporary:
        main(Path(temporary))
