import hashlib
import io
import os
import subprocess
import sys
import threading
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from defect_growth import drone
from defect_growth.drone import DroneLink, usable

ROOT = Path(__file__).parents[1]


def defect(**more):
    return {"site": "BR-1", "defect": "d0", "reference": "a.jpg", "box": [10, 20, 110, 220], **more}


class Usable(unittest.TestCase):
    def test_complete_entries_are_kept_in_order(self):
        given = [defect(), defect(defect="d1", repeat=True), defect(box=(1, 2, 3.5, 4))]
        with self.assertNoLogs("defect_growth.drone"):
            self.assertEqual(usable(given), given)

    def test_others_are_logged_and_dropped(self):
        bad = [None, 3, "x", [], {}]
        bad += [{k: v for k, v in defect().items() if k != missing} for missing in defect()]
        boxes = [None, 5, "1234", [1, 2, 3], [1, 2, 3, 4, 5], [50, 20, 10, 220], [10, 20, 10, 220]]
        boxes += [[-1, 20, 110, 220], [10, 20, "110", 220], [10, 20, True, 220]]
        boxes += [[10, -1, 110, 220], [10, 220, 110, 20], [10, 20, 110, 20]]
        boxes += [[10, 20, float("nan"), 220], [10, 20, 110, float("inf")]]
        bad += [defect(box=b) for b in boxes]
        bad += [defect(site=""), defect(site=7), defect(reference=None)]
        bad += [defect(repeat="false"), defect(repeat=1), defect(repeat=None)]
        for b in bad:
            with self.subTest(b), self.assertLogs("defect_growth.drone", "WARNING") as logs:
                self.assertEqual(usable([b, defect()]), [defect()])
                self.assertEqual(len(logs.output), 1)

    def test_no_list_is_logged_and_means_no_defects(self):
        for given in (None, 3, "x", {"defects": [defect()]}):
            with self.subTest(given), self.assertLogs("defect_growth.drone", "WARNING"):
                self.assertEqual(usable(given), [])


class Link(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir, self.sent = Path(folder.name), []

    def link(self, send=None, **more):
        link = DroneLink(send or self.sent.append, folder=self.dir / "references", **more)
        self.addCleanup(link.close)
        return link

    def test_one_request_for_each_defect(self):
        link = self.link()
        link.expect(5, [defect(), defect(defect="d1", repeat=True)])
        link.taken("5", "photos/s.jpg")  # an id often comes back as text
        link.close()
        one = dict(id="s-0", site="BR-1", defect="d0", box=[10, 20, 110, 220], repeat=False)
        one.update(reference=os.path.abspath("a.jpg"), photo=os.path.abspath("photos/s.jpg"))
        self.assertEqual(self.sent, [one, {**one, "id": "s-1", "defect": "d1", "repeat": True}])

    def test_late_files_in_another_order_keep_their_defects(self):
        link = self.link()
        link.expect("1", [defect(defect="old")])
        link.expect("2", [defect(defect="new")])
        for shot in "21":
            link.taken(shot, f"{shot}.jpg")
        link.close()
        self.assertEqual([(r["id"], r["defect"]) for r in self.sent], [("2-0", "new"), ("1-0", "old")])

    def test_a_file_that_comes_twice_or_was_not_expected_sends_nothing(self):
        link = self.link()
        link.expect("1", [defect()])
        link.expect("2", [])  # a stop without defects is nothing to warn of
        with self.assertLogs("defect_growth.drone", "WARNING") as logs:
            for shot in "1123":
                link.taken(shot, f"{shot}.jpg")
            link.close()
        self.assertEqual([r["id"] for r in self.sent], ["1-0"])
        self.assertEqual([r.args for r in logs.records], [("1",), ("3",)])

    def test_an_id_used_again_forgets_the_photo_that_never_came(self):
        link = self.link()
        for defects in ([defect(defect="old")], []):
            link.expect("1", defects)
        link.taken("1", "1.jpg")
        link.close()
        self.assertEqual(self.sent, [])

    def test_photos_that_never_come_do_not_pile_up(self):
        self.assertGreater(drone.MAX_OPEN, 5000)  # but all files of a long flight may come after it
        link = self.link()
        with mock.patch.object(drone, "MAX_OPEN", 2), self.assertLogs(drone.log, "WARNING") as logs:
            for shot in range(3):
                link.expect(shot, [defect()])
            for shot in range(3):
                link.taken(shot, f"{shot}.jpg")
            link.close()
        self.assertEqual([r["id"] for r in self.sent], ["1-0", "2-0"])
        self.assertIn("photo 0 is forgotten", logs.output[0])

    def test_the_caller_may_change_its_lists_afterwards(self):
        wait, defects = threading.Event(), [defect()]
        link = self.link(fetch=lambda key, path: wait.wait(10))
        link.plan(defects)  # keeps the thread busy
        link.expect("1", defects)
        defects[0]["box"][0] = 99
        defects.clear()
        wait.set()
        link.taken("1", "1.jpg")
        with self.assertLogs("defect_growth.drone", "ERROR"):  # this fetch wrote no file
            link.close()
        self.assertEqual(self.sent[0]["box"], [10, 20, 110, 220])

    def test_reference_photos_are_fetched_once_and_stay_in_the_folder(self):
        def fetch(key, path):
            asked.append(key)
            Path(path).write_bytes(key.encode())

        asked, plan = [], [defect(), defect(defect="d1"), defect(reference="../../config.json")]
        for _ in range(2):
            link = self.link(fetch=fetch)
            link.plan(plan)
            link.expect("1", plan)
            link.taken("1", "1.jpg")
            link.close()
        self.assertEqual(asked, ["a.jpg", "../../config.json"])
        files = {p.name for p in (self.dir / "references").iterdir()}
        self.assertEqual(files, {hashlib.sha1(k.encode()).hexdigest() for k in asked})
        for r, key in zip(self.sent, ["a.jpg", "a.jpg", "../../config.json"]):
            self.assertEqual(Path(r["reference"]).read_text(), key)

    def test_a_broken_download_is_no_photo_and_is_tried_again_for_the_request(self):
        def fetch(key, path):
            tries.append(path)
            if len(tries) != 2:  # the second try writes nothing and does not say so
                Path(path).write_text("half" if len(tries) == 1 else "whole")
            if len(tries) == 1:
                raise OSError("connection lost")

        tries, there = [], []
        link = self.link(lambda r: there.append(os.path.exists(r["reference"])), fetch=fetch)
        with self.assertLogs("defect_growth.drone", "ERROR") as logs:
            link.plan([defect()])
            for shot in "123":
                link.expect(shot, [defect()])
                link.taken(shot, f"{shot}.jpg")
            link.close()
        self.assertEqual(there, [False, True, True])  # the first request went out as well
        self.assertEqual((len(tries), len(logs.output)), (3, 2))
        self.assertEqual([p.read_text() for p in (self.dir / "references").iterdir()], ["whole"])

    def test_a_lost_key_does_not_end_the_plan(self):
        fetch = mock.Mock(side_effect=OSError("connection lost"))
        keys = ["a.jpg", "\ud800.jpg", "b.jpg"]  # json.loads lets the second one through
        link = self.link(fetch=fetch)
        with self.assertLogs("defect_growth.drone", "ERROR"):
            link.plan([defect(reference=key) for key in keys])
            link.close()
        self.assertEqual([c.args[0] for c in fetch.call_args_list], keys)

    def test_a_plan_without_fetch_downloads_nothing(self):
        link = self.link()
        with self.assertNoLogs("defect_growth.drone"):
            link.plan([defect(reference="not here.jpg")])
            link.close()

    def test_slow_work_holds_up_nobody_and_nothing_overtakes_a_download(self):
        def fetch(key, path):
            started.set()
            release.wait(10)
            Path(path).touch()

        started, release = threading.Event(), threading.Event()
        there = []
        link = self.link(lambda r: there.append(os.path.exists(r["reference"])), fetch=fetch)
        link.plan([defect()])  # returns while the download hangs
        self.assertTrue(started.wait(10))
        link.expect("1", [defect()])
        link.taken("1", "1.jpg")
        self.assertEqual(there, [])
        release.set()
        link.close()
        self.assertEqual(there, [True])

    def test_nothing_that_goes_wrong_reaches_the_flight(self):
        send = mock.Mock(side_effect=[SystemExit("no broker"), None])
        link = self.link(send)
        with self.assertLogs("defect_growth.drone", "ERROR") as logs:
            link.expect("0", [defect(note=threading.Lock())])  # cannot be copied
            link.expect("1", [defect(), defect(defect="d1")])
            link.expect("2", [defect(defect="d2")])
            for photo in (None, "1.jpg", "1.jpg"):
                link.taken("1" if photo else "2", photo)
            link.close()
            for call in (link.plan, lambda _: link.expect("3", []), lambda _: link.taken("3", "3")):
                call([])  # after close
        self.assertEqual([c.args[0]["defect"] for c in send.call_args_list], ["d0", "d1"])
        self.assertEqual(len(logs.output), 6, logs.output)


class Whole(unittest.TestCase):
    def test_the_file_alone_flies_with_only_the_standard_library(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        fly = """if True:
            import sys
            sys.path.insert(0, sys.argv[1])
            from drone import DroneLink
            sent, d = [], [dict(site="s", defect="d", reference="r", box=[1, 2, 3, 4])]
            link = DroneLink(sent.append, lambda key, path: open(path, "w").close(), sys.argv[2])
            link.plan(d), link.expect(1, d), link.taken(1, "p.jpg"), link.close()
            sys.exit(len(sent) != 1)"""
        # -S hides every installed package, so also numpy and cv2
        run = [sys.executable, "-I", "-S", "-c", fly, str(ROOT / "defect_growth"), folder.name]
        subprocess.run(run, check=True, timeout=60)

    def test_the_example_flies(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        with mock.patch.object(sys, "path", [str(ROOT / "examples"), *sys.path]):
            from drone_loop import main
        with redirect_stdout(io.StringIO()) as out:
            visit, again = main(Path(folder.name))
        self.assertEqual(
            {stop: r["status"] for stop, r in visit.items()},
            {"stop-1": "no_growth_shown", "stop-2": "growth_alarm", "stop-3": "not_measured"},
        )
        self.assertEqual({s: r["status"] for s, r in again.items()}, {"stop-3": "no_growth_shown"})
        self.assertEqual(out.getvalue().count("repeat_recorded"), 9)


if __name__ == "__main__":
    unittest.main()
