# Defect growth

Has this spall, this patch of exposed rebar or this rust stain become larger since the last visit? Give two photographs and one box around the defect in the earlier photo. You get the change of the visible defect area in per cent, and an alarm if the change is larger than what the method shows on your structure when nothing has grown.

No camera positions, no 3D model, no markers and no training are needed. The photos may be taken from different positions and distances.

## How it works

1. **Register.** RoMa v2 finds the place of the defect in the later photo. If it is not sure, the pair is **refused**: there is no measurement.
2. **Same scale.** Both photos are brought to the scale of the one that shows the defect more coarsely.
3. **One outline.** SAM 2.1 outlines the defect once, in the earlier photo, and carries that outline into the later one. So both areas follow one decision about where the defect ends.
4. **Alarm level.** Pairs taken on the same day, where nothing has grown, show how large the false changes are on your structure. Only a change above that level is reported as growth.

## New in v0.3.0: CoDVR (Conformal Dual-View Re-measurement)

Version `0.3.0` adds the full open-source implementation of **CoDVR (Conformal Dual-View Re-measurement)** accompanying the Chinese journal manuscript (*Journal of Building Structures*, "Intelligent Construction" column, in preparation):

- **`defect_growth.dual`**: Illumination/texture discrepancy maps, texture-guided proposal, smooth illumination neutralization, multi-scale log-contrast re-propagation, shift-tolerant edge mismatch `D`, local texture excess `M`, excess-extrapolation gate (optional frozen visual encoder excess `E`), and consistent-shrinkage reverse localization returning both persistent (`F = A union G`) and observed-overlap (`F_0 = (A intersect L) union G`) masks.
- **`defect_growth.calibration`**: Undirected ratios with missing values retained as `+inf`, finite-sample split-conformal alarm limits, within-structure holdout modes (`loo`, `photo_disjoint`, `connected_component`), and decoupled alarm classification (`confirmed_alarm`, `pending_review`, `negative_exceedance`, `within_limit`, `undecidable`).
- **`defect_growth.bounds`**: Discrete pixel-count minimum exceedance threshold `N* = floor(q * n) + 1`, candidate-mask union upper bound and deficit `d = max(0, N* - U)`, and persistence-assumption critical retention `|R| >= N* - O`.

Run the CPU-only demo (no GPU weights or external photos required):

```sh
python examples/dual_remeasure_demo.py
```

Note: `v0.3.0` preserves full backwards compatibility with `v0.2.0` (`measure`, `level`, `read_photo`, `batch`, `serve`, and `drone.DroneLink`). All growth evaluations in the accompanying paper use simulated expansion on public datasets; field-service growth detection remains to be validated on independent real-growth structures.

## Install

Python 3.10 or later; on Linux 3.10 to 3.13, because `fused-local-corr`, which RoMa v2 needs there, has no build for 3.14 yet. An NVIDIA card is strongly advised. From the root of this repository:

```sh
python -m pip install torch==2.11.0 torchvision==0.26.0
python -m pip install ".[models,mqtt]"
```

Choose the PyTorch build for your card on [pytorch.org](https://pytorch.org/get-started/locally/). Other versions may work; [Limits](#limits) says what was checked. Leave out `mqtt` if you do not need it. The weights of both networks are downloaded at the first use, so the first run needs the internet.

Try it on two drawn pictures. No photo, card or network is needed; `--real` runs the networks.

```sh
python examples/synthetic.py
```

```text
same day: measured, certainty 1.00, change +0.2 %
grown by 50 %: measured, certainty 1.00, change +50.0 %
```

## First, the repeat pairs

Without them there is no alarm level, and so no alarm.

- Photograph **at least 9 defects twice on one day**. About 30 is better: with 9, a single bad pair spoils the level.
- Take the second photo **from a different position**, as will happen at the next visit. The same photo given twice makes the level too low.
- Use the **same camera, settings and way of transfer** as at the later visits.
- Keep the whole defect in both photos.
- Collect them for each site. A level from one structure does not hold for another.

Each defect counts once: a newer repeat of a defect replaces the older one. A refused pair does not count, so take a few more than you need. A pair in which the defect gets no outline counts as an unlimited false change.

With 9 to 18 pairs the level is the largest false change. In general it is the change at rank `ceil((n + 1) × 0.9)`. Expect up to 1 in 20 unchanged defects to raise a false alarm if false changes go up as often as down, and up to 1 in 10 otherwise.

## Many pairs at once

Write a table `pairs.csv` with **the repeat pairs first**, because rows are handled from top to bottom:

```csv
id,site,defect,reference,x0,y0,x1,y1,photo,repeat
r01,bridge-7,spall-01,may/0012.jpg,1410,880,1720,1130,may/0057.jpg,true
v01,bridge-7,spall-01,may/0012.jpg,1410,880,1720,1130,october/0031.jpg,false
```

```sh
python -m defect_growth batch pairs.csv results.csv --folder sites
```

- `x0,y0,x1,y1` is the box in `reference`, in pixels from the top left corner of **the photo as stored**. The EXIF rotation is ignored; some viewers apply it.
- Paths start at the folder in which you run the command.
- `site` may hold letters, digits, `-` and `_`. The repeat changes of a site are kept in `sites/<site>.json`. Keep a copy of this folder.
- A run that was stopped goes on where it ended: an `id` that is already in `results.csv` is skipped, errors included. Delete a row to measure it again.

## One pair

```sh
python -m defect_growth measure may/0012.jpg october/0031.jpg --box 1410 880 1720 1130
```

This prints one line of JSON, without an alarm level. From Python:

```python
from defect_growth import level, measure, read_photo
from defect_growth.models import Matcher, Tracker

matcher, tracker = Matcher(), Tracker()
A, B = read_photo("may/0012.jpg"), read_photo("october/0031.jpg")
m = measure(A, B, (1410, 880, 1720, 1130), matcher, tracker)
print(m["status"], m["percent"])
```

| Key | Meaning |
| --- | --- |
| `status` | `measured`, `refused` (not registered) or `no_outline` (no outline in one photo) |
| `change` | `ln(area B / area A)`. `None` if refused, plus or minus infinity without an outline |
| `percent` | The same change in per cent of the earlier area, or `None` |
| `certainty` | Of the registration at the defect, 0 to 1. Refused below 0.5 |
| `scale` | Pixels of B for one pixel of A at the defect, or `None` if refused |
| `area_a`, `area_b` | Areas in pixels at the common scale |

`level([change, ...])` gives the alarm level from the changes of your repeat pairs. It is infinite with fewer than 9.

## As a service over MQTT

For a box next to a drone dock or an inspection server. You need a broker, for example Mosquitto.

```sh
export DEFECT_GROWTH_MQTT_PASSWORD=...
python -m defect_growth serve --host localhost --port 1883 --folder sites --username inspector
```

Publish a request to `growth/request`. The paths are read on the machine of the service. `repeat` may be left out and is then `false`.

```json
{"id": "v01", "site": "bridge-7", "defect": "spall-01", "reference": "/data/may/0012.jpg", "box": [1410, 880, 1720, 1130], "photo": "/data/october/0031.jpg", "repeat": false}
```

The result comes on `growth/result`, one for each request, in the order of arrival. The numbers here are an example:

```json
{"id": "v01", "site": "bridge-7", "defect": "spall-01", "status": "growth_alarm", "change_percent": 41.3, "certainty": 0.98, "alarm_level_percent": 18.2, "repeat_pairs": 27, "seconds": 2.9}
```

`change_percent` is `null` if there is no measurement or no outline. `alarm_level_percent` is `null` if there is no level. With `not_measured` and `error` a text `reason` is added. `--request-topic` and `--result-topic` change the topics.

The service connects again by itself when the broker was away. Requests wait in memory only: send a request again if no result arrives. Sending it twice does no harm. Whoever may publish can make the service open files and change the alarm levels, and the connection is not encrypted. Use a password and a closed network.

In your own program, `defect_growth.service.Service("sites").handle(request)` takes and returns the same messages as Python dicts. Create one `Service` and use it for all requests: calls from several threads then wait for each other. Let only one program at a time write to a folder.

## In a drone system

`defect_growth.drone.DroneLink` connects any drone system to the measuring. It knows no vehicle, broker or cloud: your program tells it which defects a photo shows and where the file is, and it sends one request for each defect. It works on a thread of its own. Its calls never raise, and all but `close` return at once, so it cannot hold up or stop a flight.

```python
import json
from defect_growth.drone import DroneLink

link = DroneLink(send=lambda request: client.publish("growth/request", json.dumps(request), qos=1))

link.plan(defects)           # before the flight: all defects of the plan
link.expect(shot, defects)   # before `taken`: the defects that this photo shows
link.taken(shot, file)       # the file is here, also if the drone is long gone
link.close()                 # after the last file: waits until all requests are sent
```

A defect is what an earlier inspection left behind:

```json
{"site": "bridge-7", "defect": "spall-01", "reference": "may/0012.jpg", "box": [1410, 880, 1720, 1130], "repeat": false}
```

- **`send`** gets each request as a dict, one at a time and only once, also if it raises. Publish it as above and read the answers on `growth/result`, or measure on the same computer: `send=lambda request: show(service.handle(request))`, where `show` is yours.
- **`shot`** is any text or number that belongs to one photo and that you find again with its file. Give all defects of a photo in one call. If you know the stop only when the file is here, call `expect` and `taken` one after the other. **Never guess the number of the next photo**: after one failed photo, all later ones would be measured with the defects of other stops.
- **`fetch`** is for reference photos that lie in a cloud: `DroneLink(send, fetch=download, folder="references")`. Then `reference` is the key, and `download(key, path)` writes the whole file or raises. The file stays in `folder` for later flights, so a changed photo needs a new key.
- Give `send` and `download` a time limit. While one of them hangs, all later requests wait, and `close` too.
- What goes wrong is written to the Python log `defect_growth.drone`: a defect that is not complete, a photo that was not expected, a download that failed.
- The `id` of a request is the name of the photo file and a number, for example `DJI_0031-0`. Use file names that do not repeat.
- `drone.py` needs only the standard library. For a drone computer without the other packages, copy this one file and write `from drone import DroneLink`. A request holds full paths on the computer of the link. If the measuring runs on another one, use a folder that both see under the same path, or let `send` bring the photos there and change the paths.

Fly the example. It has a flight for the repeat photos, a later one with one defect grown and one photo too dark, and a photo taken again. It needs no drone and no card:

```sh
python examples/drone_loop.py
```

Where the calls go:

| System | `expect` | `taken` |
| --- | --- | --- |
| MAVLink | on [`CAMERA_IMAGE_CAPTURED`](https://mavlink.io/en/messages/common.html#CAMERA_IMAGE_CAPTURED) with `capture_result` 1. Its `image_index` is the `shot` | when the file at its `file_url` is downloaded |
| MAVSDK-Python | on an item of `camera.capture_info()` with `is_success`. Its `index` is the `shot` | when the file at its `file_url` is downloaded |
| DJI dock, Cloud API | with the file: find the stop from its name, or from the time it was taken | on [`file_upload_callback`](https://developer.dji.com/doc/cloud-api-tutorial/en/api-reference/dock-to-cloud/mqtt/dock/file.html), when the file is downloaded from the storage |
| Anything else | with the file | when the file is in a folder, for example after landing |

With MAVLink and MAVSDK, wait for the message of a photo before you take the next one: then you know which stop it belongs to. These lines come from the documentation of the systems. None of them was flown with this package.

What to do with an answer while the drone is still there: `not_measured` means take another photo, closer or in better light. `growth_alarm` means take more photos for the inspector. `error` means that nothing was measured: read `reason`. The others need nothing during the flight. The full list is [below](#read-the-result).

## Read the result

| `status` | Meaning | What to do |
| --- | --- | --- |
| `growth_alarm` | The change is above the alarm level | Look at the defect |
| `no_growth_shown` | The change is not above the level. **This is not "no growth"**: smaller growth stays hidden | Compare with `alarm_level_percent`: that is what could be missed |
| `not_measured` | Not registered, or no outline. **This is not "no growth"** either | Look at the photos, or take a new one |
| `no_level_yet` | Fewer than 9 repeat pairs, or too many of them without an outline | Collect repeat pairs |
| `repeat_recorded` | The false change was added to the site | |
| `error` | Bad request, unreadable photo or a fault in the program | Read `reason` |

## Limits

- Checked with both networks on Windows with an RTX 5090 laptop card, Python 3.12, PyTorch 2.11.0 and `transformers` 5.27: `examples/synthetic.py --real` gives +0.9 % and +49.9 %, and 50 pairs of drone photos give the same changes as the research code from which this package was made. On another computer the same pair can give a slightly different change (up to 5 percentage points in 18 pairs, below 1 in 12 of them), so measure the repeat pairs and the later pairs on the same one. Linux was used for the research code only, and the MQTT service was tested with one local broker. `DroneLink` was tested with a stand-in for the drone, through a local broker and with stand-ins for the networks. It has not been flown.
- An alarm is a candidate for inspection. It is not a rate of deterioration and not a safety decision.
- The method was tested on photographs in which nothing had grown, and on the same photographs with simulated growth. It was **never tested on real growth with an independent reference**.
- It is made for areas: spalling, exposed rebar, corrosion. **Hairline cracks cannot be measured** with it.
- New damage beside the old extent can be measured too small.
- Take the later photo from **about the same distance and in similar light**. In a trial on a building, all 50 pairs of photos from one flight were measured. Of 73 pairs with a second flight at 1.7 to 4.8 times the distance and into dusk, 15 were refused and 6 lost the outline, and no useful alarm level was left. A second flight that matched the first was not tested.
- Draw the box on **one flat face**. On an edge or a slab that sticks out, the outline can run onto the next face when the direction changes, and this looks like growth.
- It sees the visible area only, not the depth.
- Not tested on Jetson. RoMa v2 asks for `fused-local-corr` on Linux, which has no ARM build, so the install command above fails there. The package is optional: install PyTorch, `torchvision`, `einops`, `pillow`, `rich`, `tqdm` and `transformers`, then RoMa v2 with `pip install --no-deps`.
- Speed and memory: about 3 seconds for a pair of 12-megapixel photos and up to 12 GiB on the laptop card above (PyTorch for Windows is built without flash attention). On Linux with an RTX 4090 the registration alone took about 2 seconds and 3.6 GiB.

## Tests

```sh
python -m unittest discover -s tests -v
```

The tests need only `numpy` and `opencv-python-headless`. Stand-ins replace the two networks.

## License

[MIT](LICENSE) for the code in this repository. It contains no code and no weights of the networks:

- [RoMa v2](https://github.com/Parskatt/RoMaV2): code under MIT. Its DINOv3 part is under [Meta's DINOv3 licence](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md). Read it before commercial use.
- [SAM 2.1](https://huggingface.co/facebook/sam2.1-hiera-large): Apache-2.0.
