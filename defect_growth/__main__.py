"""Measure the growth of surface defects from two photographs."""

import argparse
import codecs
import contextlib
import csv
import io
import json
import logging
import os
import sys
from pathlib import Path

from .core import measure, read_photo
from .models import Matcher, Tracker
from .service import Service, run_mqtt
from .site import plain

BOX = ("x0", "y0", "x1", "y1")
PAIR = ("id", "site", "defect", "reference", *BOX, "photo", "repeat")
RESULT = (
    *("id", "site", "defect", "status", "change_percent", "certainty"),
    *("alarm_level_percent", "repeat_pairs", "seconds", "reason"),
)
FLAG = {"": False, "0": False, "false": False, "1": True, "true": True}


def finished(path):
    """Ids already in a results table. A row cut off by a crash is removed and measured again."""
    data, head = path.read_bytes() if path.exists() else b"", ",".join(RESULT).encode()
    text = data.removeprefix(codecs.BOM_UTF8)  # Excel adds the mark when it saves the table
    if not (text.startswith(head) or head.startswith(text)):
        raise ValueError(f"{path} exists and is not a table of results")
    whole = data[: data.rfind(b"\n") + 1]
    if whole != data:
        os.truncate(path, len(whole))
    return {row["id"] for row in csv.DictReader(io.StringIO(whole.decode("utf-8-sig"), newline=""))}


def batch(pairs, results, service):
    """One row in `results` for each row of `pairs`, written as it goes."""
    with pairs.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if missing := set(PAIR) - set(reader.fieldnames or ()):
        raise ValueError(f"{pairs} lacks the columns {', '.join(sorted(missing))}")
    ids = [row["id"] for row in rows]
    if not all(ids) or len(set(ids)) < len(ids):
        raise ValueError(f"every row of {pairs} needs an id of its own")
    done = finished(results)
    with results.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, RESULT, lineterminator="\n")
        if f.tell() == 0:
            writer.writeheader()
        for row in rows:
            if row["id"] in done:
                continue
            flag = (row["repeat"] or "").strip().lower()
            request = {k: row[k] for k in ("id", "site", "defect", "reference", "photo")}
            request.update(box=[row[k] for k in BOX], repeat=FLAG.get(flag, flag))
            result = service.handle(request)
            writer.writerow(result)
            f.flush()
            print(result["id"], result["status"], flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m defect_growth", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("measure", help="one pair, without an alarm level")
    one.add_argument("A", type=Path, help="earlier photo")
    one.add_argument("B", type=Path, help="later photo")
    one.add_argument("--box", type=float, nargs=4, required=True, metavar=BOX, help="pixels of A")
    many = commands.add_parser("batch", help="a table of pairs")
    many.add_argument("pairs", type=Path)
    many.add_argument("results", type=Path)
    serve = commands.add_parser("serve", help="requests over MQTT")
    serve.add_argument("--host", required=True)
    serve.add_argument("--port", type=int, default=1883)
    serve.add_argument("--request-topic", default="growth/request")
    serve.add_argument("--result-topic", default="growth/result")
    serve.add_argument("--username", help="password: variable DEFECT_GROWTH_MQTT_PASSWORD")
    for command in (many, serve):
        command.add_argument("--folder", type=Path, required=True, help="alarm levels of the sites")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        if args.command == "measure":
            photos = read_photo(args.A), read_photo(args.B)
            result = measure(*photos, args.box, Matcher(), Tracker())
            values = {k: v if k == "status" else plain(v) for k, v in result.items()}
            print(json.dumps(values, allow_nan=False))
        elif args.command == "batch":
            # An id that the console cannot show must not stop the run
            sys.stdout.reconfigure(errors="backslashreplace")
            # The models first: without them every row would be written as a finished error
            batch(args.pairs, args.results, Service(args.folder, Matcher(), Tracker()))
        else:
            password = os.environ.get("DEFECT_GROWTH_MQTT_PASSWORD")
            topics = args.request_topic, args.result_topic
            with contextlib.suppress(KeyboardInterrupt):
                run_mqtt(
                    Service(args.folder), args.host, args.port, args.username, password, *topics
                )
    except (OSError, ValueError) as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
