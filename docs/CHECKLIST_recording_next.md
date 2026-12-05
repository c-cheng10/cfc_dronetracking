# Recording checklist, next session

Same plan as December 4 (`docs/CHECKLIST_recording_2026-12-04.md`), with four changes that come from what went wrong:

1. **Focus at the measured peak, not the ∞ mark.** On this body the sharpest focus for 9 m sits about 30° of ring rotation short of ∞ (focus test, December 5). On December 4 the ring was at the ∞ mark, so a far drone was blurred by about 1.5–3 px, which costs events.
2. **Check the drone shows in the event view before flying the shots.** On December 4, above about 1 m, the event camera recorded nothing of the drone: no events near the boxes (shifted up to 80 px either way) and no blade-pass peak anywhere in the frame, at about 10 m. On December 1, at the same range, the peak showed in 22% of seconds. Whether it was out of view or too faint can't be told from the recording, so check it live.
3. **Fly in good light.** December 4 was rain in late afternoon, from under an overpass. Fewer photons mean fewer events from a small target. Record in daylight, well before sunset.
4. **Fly in the open, with GPS.** Under the overpass the flight log had no GPS fix, so it holds height but not distance. With GPS every window gets a logged distance.

## The night before

- [ ] Camera laptop: `git pull` on branch `max`. Indoors, camera plugged in, check record-only still runs for 10 s:
  ```
  python -m src.live_demo --source live --record-only --iris 2.8 --focus peak9m --seconds 10
  ```
- [ ] Focus ring: still on the tape mark, thumbscrew tight. If it moved, redo the focus test (`python -m src.focus_check`, a strobing screen at 9 m, turn to the score peak).
- [ ] Free disk: at least 20 GB.
- [ ] Charge: laptop, every drone battery, phone, controller.
- [ ] Site: open ground with sky, some buildings and some street, at least 40 m of clear line from the camera. Check NAV Drone for airspace.
- [ ] Phone on a clamp beside the event camera, as on December 4.
- [ ] Pack: camera, lens, USB cable, tripod, laptop, drone, controller, batteries, tape, notebook.

## On site

- [ ] Tripod on firm ground. The camera must not move during a run.
- [ ] Iris f/2.8. With focus at the 9 m peak, f/2.8 keeps everything from about 1.3 m to ∞ within one pixel. Write down iris and focus.
- [ ] Camera height and tilt. The view is about 62° wide and 48° tall. Fly every shot at **3 m height**, and tilt the camera up about 8° (its centre on a point 3 m up, 15 m away). At that tilt a drone at 3 m height stays in view from 5 m out to well past 30 m.
- [ ] Wait for GPS in DJI Fly before takeoff (home point recorded). Set the home point right beside the camera, so the app's distance is the distance from the camera.
- [ ] **Aim check, before any recording:** start record-only, hover the drone at 3 m height at 10 m, then at 30 m, near the middle of the view. You should see the drone flicker in the event view at both. If not, fix the tilt and check again. Don't fly the shots until this passes.
- [ ] Note the time, weather and light.

## Runs

One command per run, stopped with Ctrl-C (or q / Esc), so each run has its own stamp:

```
python -m src.live_demo --source live --record-only --iris 2.8 --focus peak9m
```

Start each run with a phone-flashlight blink both cameras see. Take off inside the event view when you can: the takeoff lines the flight log up with the recording.

| # | Length | What | Why |
|---|---|---|---|
| 1 | 10 min | No drone | false-alarm thresholds for a second place (we have 14.7 min from under the overpass) |
| 2 | 10 min | Hover 1.5 min each at 5, 10, 15, 20, 30 m, all at 3 m height, near the middle of the view; then 40 m if the drone still shows | events per drone against distance, with focus fixed: finds where the drone really fades |
| 3 | 10 min | Slow passes across the view at 10 m and 20 m, then fast passes at 10 m, all at 3 m height | a moving drone |
| 4 | 5 min | Straight out from 5 to 30 m and back, at 3 m height | distance changing within one run |
| 5 | 10 min | No drone, as run 1 | more background, fading light |

If time is short, cut run 4, then run 5. Keep runs 1, 2 and 3.

Optional, only if everything else is done: 2 minutes hovering at 15 m with more sensitive biases, then the same hover with defaults:
```
python -m src.live_demo --source live --record-only --iris 2.8 --focus peak9m --bias bias_diff_on=360 --bias bias_diff_off=240
```

## Log, one line per run

| Stamp (printed at start) | Clock time | Run # | What the drone did, with distances and times | Notes |
|---|---|---|---|---|
| | | | | |

## After

- [ ] Copy `runs/live/<stamp>.{raw,json}` for every run, the DJI flight record and the phone videos to an external drive.
- [ ] Hand over the stamps, the log and the flight record. The flight log, synced with `src/flight_sync.py`, gives the distance for every window. Labels come from the label tool as before (`docs/LABEL_TOOL.md`).
- [ ] First check: run 2's events per drone window at 10 m against December 4. If it rose a lot, the defocus was costing us events.
