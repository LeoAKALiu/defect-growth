import csv
import io
import json
import logging
import math
import queue
import sys
import threading
import time
import types
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import cv2
import numpy as np

from defect_growth.__main__ import BOX, PAIR, RESULT, batch, main
from defect_growth.service import Service, run_mqtt
from defect_growth.site import Site


class Matcher:
    """Certain that both photos are one picture; a defect with a box from x0 = 1 is not found."""

    def __call__(self, A, B, box):
        g = np.stack(np.meshgrid(*[np.linspace(0, len(A) - 1, 129)] * 2), -1)
        cert, win = np.full((129, 129), float(box[0] != 1)), np.array([0, 0, len(A)])
        return dict(ab=g, ba=g, ab_cert=cert, ba_cert=cert, win_a=win, win_b=win)


class Tracker:
    """The defect is what is bright."""

    def __call__(self, frames, box):
        return [f[..., 0] > 128 for f in frames]


class Case(unittest.TestCase):
    def setUp(self):
        logging.disable(logging.CRITICAL)
        self.addCleanup(logging.disable, logging.NOTSET)
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)
        for name, side in dict(first=100, same=102, grown=130, none=0).items():
            im = np.zeros((400, 400, 3), np.uint8)
            im[150 : 150 + side, 150 : 150 + side] = 255
            cv2.imwrite(str(self.dir / f"{name}.png"), im)
        self.service = Service(self.dir / "sites", Matcher(), Tracker())

    def request(self, photo="same", **more):
        reference, photo = str(self.dir / "first.png"), str(self.dir / f"{photo}.png")
        base = dict(id="r1", site="BR-1", defect="d0", reference=reference, photo=photo)
        return {**base, "box": [140, 140, 290, 290], **more}

    def ask(self, *args, **more):
        out = self.service.handle(self.request(*args, **more))
        json.dumps(out, allow_nan=False)
        self.assertEqual("reason" in out, out["status"] in ("not_measured", "error"))
        return out

    def repeats(self, n):
        return [self.ask(repeat=True, defect=f"d{i}") for i in range(n)]


class SiteTests(Case):
    def test_round_trip(self):
        path = self.dir / "s.json"
        site = Site(path)
        self.assertEqual((site.n, site.level()), (0, math.inf))
        for i in range(8):
            site.record_repeat(f"d{i}", 0.01 * i)
        site.record_repeat("d8", math.inf)
        site.record_repeat("d7", -math.inf)
        site.record_repeat("d7", 0.5)
        json.loads(path.read_text("utf-8"), parse_constant=self.fail)  # strict JSON
        again = Site(path)
        self.assertEqual(again.repeats, site.repeats)
        self.assertEqual((again.n, again.level()), (9, math.inf))
        again.record_repeat("d8", -0.2)
        self.assertEqual(Site(path).level(), 0.5)
        with self.assertRaises(ValueError):
            again.record_repeat("d1", math.nan)
        self.assertEqual([p.name for p in self.dir.glob("s.json*")], ["s.json"])


class ServiceTests(Case):
    def test_levels_and_alarm(self):
        self.assertEqual([r["repeat_pairs"] for r in self.repeats(8)], [*range(1, 9)])
        out = self.ask("grown")
        self.assertEqual((out["status"], out["alarm_level_percent"]), ("no_level_yet", None))
        self.assertAlmostEqual(out["change_percent"], 69, delta=2)
        self.assertEqual(self.ask(repeat=True, defect="d7")["repeat_pairs"], 8)
        out = self.ask(repeat=True, defect="d8")
        self.assertEqual((out["status"], out["repeat_pairs"]), ("repeat_recorded", 9))
        self.assertAlmostEqual(out["alarm_level_percent"], 4, delta=1)
        self.assertEqual(self.ask("grown")["status"], "growth_alarm")
        self.assertEqual(self.ask("same")["status"], "no_growth_shown")  # equal to the level
        self.assertEqual(self.ask("grown", site="BR-2")["status"], "no_level_yet")

    def test_not_measured(self):
        self.repeats(9)
        for more in (dict(photo="none"), dict(box=[1, 140, 290, 290])):
            out = self.ask(**more)
            self.assertEqual((out["status"], out["change_percent"]), ("not_measured", None))
        lost = self.ask(repeat=True, defect="new", box=[1, 140, 290, 290])
        self.assertEqual((lost["status"], lost["repeat_pairs"]), ("not_measured", 9))
        unbounded = self.ask("none", repeat=True, defect="d0")
        self.assertEqual((unbounded["status"], unbounded["repeat_pairs"]), ("repeat_recorded", 9))
        self.assertEqual(self.ask("grown")["status"], "no_level_yet")  # its level is infinite

    def test_errors(self):
        text = self.dir / "text.png"
        text.write_text("no photo")
        bad = [dict(site=s) for s in ("../x", "a/b", "a\n", "", "a.b", None, 3)]
        bad += [dict(box=b) for b in (None, "1234", [1, 2, 3], [1, 2, 1, 2], [0, 0, "x", 9])]
        bad += [dict(reference=str(self.dir / "absent.png")), dict(photo=str(text)), dict(photo=0)]
        bad += [dict(repeat="false"), dict(id=math.nan), dict(defect=["d"])]
        for more in bad:
            with self.subTest(more):
                out = self.service.handle({**self.request(), **more})
                self.assertEqual((out["status"], out["repeat_pairs"]), ("error", 0))
                self.assertTrue(json.dumps(out, allow_nan=False) and out["reason"])
        for request in (None, [], "x", {}):
            self.assertEqual(self.service.handle(request)["status"], "error")
        self.assertEqual(list(self.service.folder.iterdir()), [])

    def test_exception_in_a_model(self):
        self.service.tracker = mock.Mock(side_effect=RuntimeError("out of\nmemory"))
        out = self.ask()
        self.assertEqual((out["status"], out["reason"]), ("error", "RuntimeError: out of memory"))

    def test_models_are_created_when_needed(self):
        with (
            mock.patch("defect_growth.service.Matcher", side_effect=Matcher) as a,
            mock.patch("defect_growth.service.Tracker", side_effect=Tracker) as b,
        ):
            self.service = Service(self.dir / "sites")
            self.ask(site="../x")
            self.assertFalse(a.called or b.called)
            self.repeats(2)
            self.assertEqual((a.call_count, b.call_count), (1, 1))

    def test_threads_share_a_service(self):
        def slow(*args):
            time.sleep(0.05)
            return Matcher()(*args)

        self.service.matcher = slow
        with ThreadPoolExecutor(2) as pool:
            out = list(pool.map(lambda i: self.ask(repeat=True, defect=f"d{i}"), range(6)))
        self.assertEqual({r["status"] for r in out}, {"repeat_recorded"})
        self.assertEqual(Site(self.service.folder / "BR-1.json").n, 6)

    def test_damaged_site_file_is_kept(self):
        self.repeats(1)
        path = self.service.folder / "BR-1.json"
        path.write_text('{"repeats": {"d0": 0.0')
        self.assertEqual(self.ask(repeat=True)["status"], "error")
        self.assertEqual(path.read_text(), '{"repeats": {"d0": 0.0')


class BatchTests(Case):
    def command(self, *ids, matcher=Matcher):
        """The command on one repeat pair for each id, with a console that knows Latin letters."""
        pairs, results = self.dir / "pairs.csv", self.dir / "results.csv"
        with pairs.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, PAIR, extrasaction="ignore")
            writer.writeheader()
            for i in ids:
                r = self.request(id=i, defect=i, repeat="true")
                writer.writerow({**r, **dict(zip(BOX, r["box"]))})
        with (
            mock.patch("defect_growth.__main__.Matcher", matcher),
            mock.patch("defect_growth.__main__.Tracker", Tracker),
            mock.patch("sys.stdout", io.TextIOWrapper(io.BytesIO(), encoding="cp1252")),
        ):
            main(["batch", str(pairs), str(results), "--folder", str(self.dir / "sites")])
        with results.open(encoding="utf-8-sig", newline="") as f:
            self.assertEqual([r["id"] for r in csv.DictReader(f)], [*ids])
        return results

    def test_no_row_without_the_models(self):
        with self.assertRaises(ModuleNotFoundError):
            self.command("r1", matcher=mock.Mock(side_effect=ModuleNotFoundError("torch")))
        self.assertFalse((self.dir / "results.csv").exists())

    def test_id_that_the_console_cannot_show(self):
        self.command("r1", "缺陷é", "r3")

    def test_resume_after_a_spreadsheet(self):
        results = self.command("r1", "r2")
        saved = b"\xef\xbb\xbf" + results.read_bytes().replace(b"\n", b"\r\n")
        results.write_bytes(saved + b"r3,BR")
        self.assertTrue(self.command("r1", "r2", "r3").read_bytes().startswith(saved + b"r3,BR-1"))

    def test_resume(self):
        pairs, results = self.dir / "pairs.csv", self.dir / "results.csv"
        with pairs.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(PAIR)
            for i in range(9):
                r = self.request()
                box = r["box"]
                writer.writerow(
                    [f"r{i}", "BR-1", f"缺陷{i}", r["reference"], *box, r["photo"], "TRUE"]
                )
            r = self.request("grown")
            writer.writerow(["last", "BR-1", "缺陷0", r["reference"], *box, r["photo"], ""])
            writer.writerow(["odd", "BR-1", "缺陷0", r["reference"], *box, r["photo"], "maybe"])
        with mock.patch("builtins.print"):
            batch(pairs, results, self.service)
            whole = results.read_text("utf-8")
            rows = list(csv.DictReader(whole.splitlines()))
            self.assertEqual(tuple(rows[0]), RESULT)
            self.assertEqual(
                [r["status"] for r in rows[8:]], ["repeat_recorded", "growth_alarm", "error"]
            )
            results.write_text(whole[: whole.index("r7,") + 9], "utf-8", newline="")  # a power cut
            self.service.handle = mock.Mock(side_effect=self.service.handle)
            batch(pairs, results, self.service)
        ids = [r["id"] for r in csv.DictReader(results.read_text("utf-8").splitlines())]
        self.assertEqual(ids, [*(f"r{i}" for i in range(9)), "last", "odd"])
        self.assertEqual(self.service.handle.call_count, 4)
        with self.assertRaises(ValueError):  # the tables given in the wrong order
            batch(pairs, pairs, self.service)
        self.assertTrue(pairs.read_text("utf-8-sig").endswith("maybe\n"))


class CommandTests(Case):
    def test_measure(self):
        r = self.request("none")
        args = ["measure", r["reference"], r["photo"], "--box", *map(str, r["box"])]
        with (
            mock.patch("defect_growth.__main__.Matcher", Matcher),
            mock.patch("defect_growth.__main__.Tracker", Tracker),
            mock.patch("builtins.print") as shown,
        ):
            main(args)
        out = json.loads(shown.call_args.args[0], parse_constant=self.fail)
        self.assertEqual((out["status"], out["change"], out["area_b"]), ("no_outline", "-inf", 0))
        with mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            main([*args[:2], str(self.dir / "absent.png"), *args[3:]])

    def test_serve(self):
        args = ["serve", "--host", "box", "--folder", str(self.dir / "sites"), "--username", "u"]
        with (
            mock.patch("defect_growth.__main__.run_mqtt") as run,
            mock.patch.dict("os.environ", DEFECT_GROWTH_MQTT_PASSWORD="secret"),
        ):
            main([*args, "--result-topic", "a/b"])
        self.assertEqual(
            run.call_args.args[1:], ("box", 1883, "u", "secret", "growth/request", "a/b")
        )


class MqttTests(Case):
    def test_topic_that_cannot_be_published_to(self):
        for topic in ("", "growth/#", "growth/+/result"):
            with self.subTest(topic), self.assertRaises(ValueError):
                run_mqtt(self.service, "box", 1883, result_topic=topic)

    def test_requests_and_reconnect(self):
        published, subscribed, clients = queue.Queue(), [], []

        class Client:
            def __init__(self, *version):
                self.version = version
                clients.append(self)

            def username_pw_set(self, *login):
                self.login = login

            def subscribe(self, topic, qos):
                subscribed.append(topic)

            def publish(self, topic, payload, qos):
                published.put((topic, json.loads(payload), threading.current_thread()))

            def connect_async(self, host, port):
                self.address = host, port

            def loop_forever(client, retry_first_connection):
                rest = () if not client.version else (None,)
                client.on_connect(client, None, {}, 5, *rest)  # refused by the broker
                for payload in (b"\xff{", b"[" * 100_000, json.dumps(self.request()).encode()):
                    client.on_connect(client, None, {}, 0, *rest)
                    client.on_message(client, None, types.SimpleNamespace(payload=payload))

        for version in (None, types.SimpleNamespace(VERSION2=2)):
            paho = types.ModuleType("paho.mqtt.client")
            paho.Client = Client
            paho.topic_matches_sub = lambda sub, topic: sub == "growth/#" or sub == topic
            if version:
                paho.CallbackAPIVersion = version
            names = {"paho": types.ModuleType("paho"), "paho.mqtt": types.ModuleType("paho.mqtt")}
            names["paho.mqtt"].client = paho
            with mock.patch.dict(sys.modules, {**names, "paho.mqtt.client": paho}):
                with self.assertRaises(ValueError):  # it would answer its own results without end
                    run_mqtt(self.service, "box", 1883, request_topic="growth/#")
                run_mqtt(self.service, "box", 1883, "user", "secret")
            got = [published.get(timeout=20) for _ in range(3)]
            self.assertEqual([r["status"] for _, r, _ in got], ["error", "error", "no_level_yet"])
            self.assertEqual({t for t, _, _ in got}, {"growth/result"})
            self.assertNotIn(threading.current_thread(), [t for *_, t in got])
            self.assertEqual(clients[-1].version, (2,) if version else ())
            self.assertEqual(
                (clients[-1].address, clients[-1].login), (("box", 1883), ("user", "secret"))
            )
        self.assertEqual(subscribed, ["growth/request"] * 6)


if __name__ == "__main__":
    unittest.main()
