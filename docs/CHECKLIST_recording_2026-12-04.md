# Recording checklist, December 4, 2026

Downtown, after school: 2:35 to 4:00 PM ET (sunset 4:40). Goal: our camera's first labelled session, about 25 minutes of drone and 25 minutes without, for fitting thresholds and fine-tuning. Results and reasons: `docs/LIVE_DEMO_RESULTS_2026-11-30.md`.

## Tonight

- [ ] Camera laptop: `git pull` on branch `optimisation`, then check the live demo starts with the camera plugged in, indoors, for 10 s:
  ```
  python -m src.live_demo --source live --record-only --iris 2 --focus inf --seconds 10
  ```
  It should print `camera settings in runs/live/<stamp>.json`, show the event view, and write `<stamp>.raw` and `.json`. Then replay that `.raw` once to check the models read it:
  ```
  python -m src.live_demo --source runs/live/<stamp>.raw --finder cnn --blade log --no-display --no-video
  ```
  `--record-only` hasn't run on the real camera yet. If it fails, record with the full command (drop `--record-only`, add `--finder cnn --blade log`) and plug the laptop in if you can.
- [ ] A phone on its own small tripod or clamp right beside the event camera, filming each run as a reference for checking by eye. Start each run with a phone-flashlight blink that both cameras see, to sync them.
- [ ] Free disk: at least 20 GB. Busy outdoor runs reach about 1 GB per 15 minutes of `.raw`.
- [ ] Charge: laptop, every drone battery, phone, controller.
- [ ] Check NAV Drone for the site: controlled airspace or a heliport nearby means no flight. The Mini 4K is under 250 g, which removes registration but not the airspace rules.
- [ ] Ask the school for permission to fly on or over its grounds.
- [ ] Pack: camera, lens, USB cable, tripod, laptop, drone, controller, batteries, notebook or phone for the log.

## On site (2:50)

- [ ] Tripod on firm ground. The camera must not move during a run: any camera motion makes the whole frame fire.
- [ ] A view with sky, buildings and some street (cars, people) in it.
- [ ] Iris f/2 (f/2.8 if it's bright). Focus ring at ∞. Write both down.
- [ ] Set the drone's home point right beside the camera, so DJI Fly's distance and height readout is the distance from the camera.
- [ ] Note the time, weather and light.

## Runs

One command per run, stopped with Ctrl-C (or q / Esc in the view), so each run has its own stamp. Record only: on battery the laptop shouldn't run the models; every model output comes from replaying the `.raw` at home. Change `--iris` and `--focus` if you changed them:

```
python -m src.live_demo --source live --record-only --iris 2 --focus inf
```

| # | Start | Length | What | Why |
|---|---|---|---|---|
| 1 | 3:00 | 15 min | No drone. Traffic, pedestrians, birds as they come | sets the false-alarm thresholds on our own background |
| 2 | 3:15 | 8 min | Hover 2 min each at 5, 10, 20 and 30 m, near the middle of the view | clean labels at known distances |
| 3 | 3:23 | 10 min | Slow passes (walking pace) across the view at 10 m and 20 m, then fast passes at 10 m. Some against sky, some against buildings | a moving drone, as it will be in use |
| 4 | 3:33 | 5 min | Fly straight out from 5 to 30 m and back; climb and descend at 15 m | distance changing within one run |
| 5 | 3:40 | 10 min | No drone, as run 1 | more background, in fading light |

If the battery runs low, land and swap; start a new run for what's left. If time is short, cut run 4 first, then run 5. Keep runs 1, 2 and 3.

Optional, only if everything else is done: a 2-minute hover at 10 m with more sensitive biases, then the same hover again with defaults, to compare events per drone:
```
python -m src.live_demo --source live --record-only --iris 2 --focus inf --bias bias_diff_on=360 --bias bias_diff_off=240
```
The `--bias` flag hasn't been run on the real camera yet. If it errors, skip it.

## Log, one line per run

| Stamp (printed at start) | Clock time | Run # | What the drone did, with distances and times | Background | Notes |
|---|---|---|---|---|---|
| | | | | | |

Write the clock time of each change within a run (for example "3:17:30 at 10 m"). That's what turns the recording into labels.

## After

- [ ] Copy `runs/live/<stamp>.{raw,json}` for every run to an external drive.
- [ ] Plugged in, replay each run for the model outputs (`.csv`, `.mp4`): `python -m src.live_demo --source runs/live/<stamp>.raw --finder cnn --blade log`.
- [ ] Commit the `.csv` and `.json` files and the log; the `.raw` and `.mp4` files stay out of git.
- [ ] Hand the stamps and the log over for labelling (blade-frequency peaks plus a check by eye on the `.mp4`).
