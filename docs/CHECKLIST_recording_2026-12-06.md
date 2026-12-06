# Recording checklist, December 6, 2026

Three questions, from December 5 (`docs/RESULTS_ours_2026-12-05.md`):

1. **Is a hovering drone invisible because of the light?** On December 5, at 4:17 PM ET, a hover past about 2 m left almost no events. A hover at midday answers it.
2. **How far can we see a moving drone in daylight?** December 5 saw it up to 10–15 m, near sunset.
3. **Background from more places.** The fine-tune overfit to 14.7 minutes from two places. Drone-free minutes from new places are the cheapest data that helps.

Fly the drone runs around midday (12:00 to 1:30 PM ET), when the light is strongest. Sunset is 4:40 PM.

## Tonight

- [ ] Charge every drone battery, the laptop, the phone and the controller. December 5's flight was cut short by battery.
- [ ] Free disk: at least 20 GB.
- [ ] Camera laptop: `git pull` on branch `max`.
- [ ] Focus ring: still on the tape mark, thumbscrew tight.
- [ ] Pick three places: an open field for the drone runs (GPS, 30 m of clear line), and two others for drone-free footage, for example a busy street and somewhere with trees or people.

## Site 1, open field, midday

- [ ] Tripod on firm ground, camera still.
- [ ] Iris f/1.4, as on December 5, so light is the only thing that changes.
- [ ] Tilt the camera up about 8°. Fly every shot at **3 m height**. On December 5 the drone flew 5–13 m high.
- [ ] Wait for GPS. Home point right beside the camera.
- [ ] Aim check: start record-only, hover at 5 m and 15 m, and see the drone in the event view.

One command per run, stopped with Ctrl-C:
```
python -m src.live_demo --source live --record-only --iris 1.4 --focus peak
```
Start each run with a phone-flashlight blink both cameras see, and take off inside the event view.

| # | Length | What | Answers |
|---|---|---|---|
| A | 5 min | Hover 1 min each at 3, 5, 10 and 15 m, near the middle of the view | question 1 |
| B | 10 min | Passes across the view at 5, 10, 15 and 20 m: walking pace, then fast | question 2 |
| C | 5 min | Straight out from 5 to 30 m and back, slowly | question 2 |
| D | 10 min | No drone, same view | background |

If batteries run short, keep A and B, and cut C.

- [ ] Optional, plugged in, 2 minutes: the live demo with a moving drone at 3–10 m, to see it runs in real time:
  ```
  python -m src.live_demo --source live --finder cnn --iris 1.4 --focus peak
  ```

## Sites 2 and 3, any time of day

- [ ] 10 minutes drone-free at each, one run each, camera still. People, cars, trees and birds are welcome: that's what the models need to learn to ignore.
- [ ] If a battery is left: 5 minutes of passes at 5–15 m at one of them. A drone at a second place is the best held-out test we could get.

## Log, one line per run

| Stamp | Clock time | Site | Run | What the drone did, with distances and times | Light and weather |
|---|---|---|---|---|---|
| | | | | | |

## After

- [ ] Copy every `runs/live/<stamp>.raw` and `.json`, the DJI flight records and the phone videos to the repo folder (raw files into `new runs/live/`).
- [ ] Label the drone runs as before. Where the drone shows in the event layer, put the box on the events, not the phone overlay.
- [ ] Push the labels to `optimisation` and send the stamps and the log.
