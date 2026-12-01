# Handoff to Max, November 30, 2026: the live demo is written; data and training are yours

**Deadline: December 8** (extended from December 1). Split from today:
- **Chris:** box quality and speed: the tracker, the live runner and the display (branch `demo-2026-11-30`).
- **Max:** the camera, the data and training.

Everything in `docs/HANDOFF_from_chris_2026-11-28.md` still holds unless this file says otherwise.

## 1. `src/live_demo.py` exists. Run it first

```
python -m src.live_demo --source live --finder cnn             # the SilkyEvCam, recorded to runs/live/<stamp>.raw
python -m src.live_demo --source runs/live/X.raw --finder cnn  # one of your recordings
python -m src.live_demo --source train/206 --finder cnn        # a FRED training recording (Mini 2), real time
```

- **The pipeline is frozen and verified.** On a validation recording, window by window, the live code reproduces the cached pipeline: Phase 1 boxes exactly, CNN boxes within 0.05 px, GRU scores within 1e-5.
- **Real time, on FRED `train/206` on Chris's laptop:** 95th percentile per window 91 ms (Phase 1) and 103 ms (CNN), against a 250 ms budget. That was with another job running. A tracker step takes under 3 ms.
- **Display:**
  - the events of the last 33 ms;
  - a solid green box when confirmed, dashed orange with COASTING when not;
  - the GRU probability, a 2 s trail, and azimuth/elevation from `--focal-mm 8 --pitch-mm 0.015`;
  - a beep on each new track;
  - a banner with LIVE or REPLAY, the time, processing time and lag.
- **Outputs:**
  - `--video out.mp4` writes the annotated view, a clean screen capture for the IDEaS video alongside the phone shot;
  - `--snapshot out.png`;
  - a CSV per run in `runs/live/`.
- **Hot pixels:** live mode calibrates on the first 10 s, so keep the scene empty then.
- **The camera path is untested.** There's no camera or Metavision SDK on Chris's laptop. The code uses `EventsIterator` and tries `initiate_device(...).get_i_events_stream().log_raw_data(...)` to record raw events. If your SDK version differs, fix those two calls; it prints a warning and keeps running without recording. If you've already written your own `live_demo.py`, keep whichever works, and take `src/tracker.py` and `Pipeline.frame()` (native-resolution camera frames) from this one.

**Finder choice.** `--finder phase1` is the application's scored pipeline: 54% voted recall at 6.4 false alarms per minute. `--finder cnn` boxed a Mini 2 93% of the time in the replay, against 51%. If the video uses the CNN, tell Chris, and the 6069 quotes 53% at 6.0.

## 2. Our lens: Computar M0814-MP2, 8 mm

This assumes 15 µm pixels: **check them against the SilkyEvCam datasheet**, which also fixes the bearing.

- **Field of view** about 62° × 48°, and 1 px ≈ 1.9 cm at 10 m.
- **A Mini-class drone (about 0.3 m) is 16 px at 10 m, 8 px at 20 m and 3 px at 50 m.** The CNN learned drones 15–46 px long (median 24) in its input. At `--cnn-upscale 1`, our drone matches training only inside about 10 m. Try `--cnn-upscale 2` beyond that.
- **Choose the upscale, and Phase 1's `--cell-px`, on your own recordings** (section 3), never on FRED validation. Write the values into `docs/LIVE_DEMO_RESULTS_*.md`.
- **Focus** at about 3 m, which is the hyperfocal distance at f/1.4 and keeps everything sharp from 1.5 m to infinity. Shoot at f/1.4–2.8, outdoors and in daylight. LED and fluorescent lights flicker at 120 Hz, which can look like a rotor, so keep them out of the view.
- A 2/3″ lens covers 11 mm and the sensor diagonal is 12 mm, so the corners may darken slightly.

## 3. Data, tailored to the drones IDEaS flies

IDEaS's targets, from the test plan template ("precise targets provided may change"):

| IDEaS class | Their drones | Our stand-in | Priority |
|---|---|---|---|
| Micro rotorcraft | DJI Mini 4 Pro | **our Mini 4K** (same class, 249 g) | 1 |
| Mini rotorcraft | DJI Mavic 3, Autel EVO II | borrow or rent a Mavic-class drone | 2 |
| FPV | SpeedyBee Master 5 (5-inch) | a 5-inch FPV | 3 (our weakest type, and the fast one) |
| VTOL fixed-wing | Heewing Cruza T2, Chaos Choppers Hornet VTOL | — | 4 (hover phase only) |

- **Don't train on IDEaS-type drones only.** Keep FRED as the base, and use our recordings to fine-tune and to evaluate by IDEaS class. A model trained only on a handful of drones and sessions is a model of that session.
- **Above 250 g** (Mavic 3, EVO II, a 5-inch FPV), Canadian rules require registration and a basic pilot certificate. Check who can legally fly them before planning those sessions.

### Before December 8 (needed for the demo; small)
1. **Empty scene, 5 minutes,** at the demo site: false alarms per minute and hot pixels.
2. **Mini 4K, 4–6 flights of 2–3 minutes:** crossing at 10, 20, 30 and 50 m, a hover at 15 m, and an approach. Paced or GPS distances go in a notes file next to each `.raw`.
3. Use only these to choose `--cnn-upscale` and `--cell-px`. Then run the handoff's acceptance checks and shoot.

### After December 8 (dataset v1, for TRL 5 by March 10)

| Recording | Hours | How |
|---|---|---|
| Mini 4K | 3 | at least 10 sessions on at least 5 sites; 5–100 m; hover to full speed; sky, buildings, trees; sun and overcast |
| Mavic-class | 1–2 | if we can get one |
| 5-inch FPV | 1 | including fast passes |
| Negatives, no drone | at least 5 | traffic, pedestrians, birds, trees in wind, flags, LED signs |

**Hold out by session,** not by window, and score each IDEaS class separately.

### How much data? Count it in hours and sessions, not GB

- **Measure the camera's event rate** on the first real recording: file size divided by duration.
- **Storage** is about the rate × 2–4 bytes per event. At 1–3 million events per second, that's about 7–40 GB per hour.
- **So v1 (about 10–12 hours) is roughly 100–500 GB.** Buy a 1 TB SSD; 100 GB may not be enough.
- **More hours only help if they're new conditions.** FRED is 69 minutes and gave AUC 0.98 in the lab. What fails on our camera will be new sites, new lighting and new drones, not too few hours.

### Labels are the real bottleneck

- **Semi-automatic labelling:** export each DJI flight log (GPS and altitude at 10 Hz). Survey the camera's position and heading, then project the drone into the image.
- **GPS is too coarse to be the label.** About 2 m of error is about 30 px at 30 m. Use the projection as a search window, and set the box from the rotor-flicker events inside it.
- **Hand-check a 5% sample** of the labels.
- A short script for this is worth more than any extra hours of recording.

## 4. Training (yours, after December 8; needs your sign-off on the shared code)

Pretrain on open data, then fine-tune on ours:
- FRED and other public sets teach the rotor signature.
- Our recordings teach our sensor, lens, backgrounds and finder boxes.

**Stage A: GRU on finder boxes, FRED only (about one night, all of it already built).**
1. **Get realistic training boxes.** Run the demo's finder over the training recordings with the 2-fold detector (`src/train/event_detector_folds.py`), so each recording gets boxes from a detector that never saw it. Label each box by IoU above 0.1 with a labelled drone. `python -m src.finder_fusion cache` already does this into `runs/finder-fusion-cache/train_oof_seed*.pkl`.
2. **Fine-tune** `time_gru` on those boxes for 10 epochs at rate 0.001 (`python -m src.finder_fusion train --arm finetune`). Overnight it matched a full retrain: AUC 0.934 against 0.936, both up from 0.851 at 3 CNN boxes, 5/5 seeds.
3. **Re-pick each seed's threshold** at 2% of out-of-fold training negatives. Score validation once.
4. **Caveat:** the two detector folds are unequal (AP50 0.63 against 0.77). Balance them first if you can.

**Stage B: our camera, after dataset v1.**
1. **Detector:** fine-tune on our labelled frames at native 640×480, which fixes box size and position at the source. Start from `runs/fred-detector-phase3`, with a low rate.
2. **GRU:** repeat Stage A on our sessions, with folds by session.
3. **Mix FRED into every batch** (about half), or the models forget it.
4. **Our negatives (birds, trees, traffic, LED lights) are the false-alarm fix.** They matter more than extra drone types.

### Negatives in training (Chris, November 30: needs your agreement, since it changes `docs/DATA_PLAN_negatives.md`)

Your plan keeps negatives as a stress set that is only scored. Chris wants them in training too, because false alarms (6.4 per minute) are our biggest gap. Doing both, honestly:

1. **Split every negative source by recording or session:** about two thirds for training and one third for the stress set. The stress set is still never used to choose anything and is scored once per final model. No recording is ever on both sides.
2. **Mine our own false alarms. This is the most valuable source.**
   - Run `src/live_demo.py` on our empty-scene recordings: street, trees, birds, traffic, LED signs.
   - Every box the GRU fires on is a false alarm we'd show IDEaS, so it goes into training as a negative.
   - Repeat after each retrain until false alarms on held-out empty sessions stop falling.
3. **Sources, in order:**
   - **Our SilkyEvCam:** empty scenes and birds at the demo site and elsewhere. This is the right sensor and the right resolution.
   - **EV-Flying birds:** request them from the FRED lab now, since a reply can take weeks. Check the licence before any use.
   - **Not for training:**
     - DSEC: a moving car, so the whole scene moves. A static node never sees that, so it would teach the wrong thing. Keep it as a worst-case stress test only.
     - EV-UAV: its licence bans commercial use, and we're a company.
4. **Also already in Stage A:** the finder's out-of-fold boxes that hit no drone are negatives.
5. **Balance:** sample about 1–3 negatives per positive per batch, rather than all of them. Set the threshold at 2% of held-out negatives, as now.
6. **Report:** false alarms per minute on held-out empty sessions and on the stress set, next to recall by IDEaS class, 5 seeds paired.
7. **Downloads:** ask Max (or Chris) before each one, by name and size.

**Is more data better? Measure it with a learning curve.** Train on 25%, 50% and 100% of our sessions, scored on held-out sessions, 5 seeds.
- Still rising from 50% to 100%: record more.
- Flat: stop recording and fix the model or the labels.

These models are small (GRU about 4,900 parameters, detector about 15,000) and stop improving early. New conditions help; more hours of the same don't.

**Report by IDEaS class** on held-out sessions, 5 seeds, mean ± std, paired. The FRED test split stays closed.

## 5. Coming from Chris's side

- **The live demo's default tracker is `auto`:** `fast` with `--finder phase1` and `handoff` with `--finder cnn`, the best measured for each (E15b, below).
- **Tested and lost: `fast`** (E15, `docs/PLAN_demo_boxing_2026-11-30.md`). It sizes the box from the drone's last 33 ms of events and updates every 11 ms.
  - Phase 1: box IoU 0.105 against 0.200 for `handoff` (0/5 seeds).
  - CNN: 0.134 against 0.294 (0/5 seeds).
  - Its boxes were too small.
- **E15b: with a size gain calibrated on training recordings, `fast` wins on Phase 1** (IoU 0.323 against 0.200, 5/5; off-drone 6.0 against 8.3 s per minute). **On the CNN it's mixed:** IoU 0.315 against 0.294 (5/5), but on-drone −0.010 (0/5) and off-drone 5.9 against 3.3 s per minute, so `handoff` stays for the CNN.
- **Next: the detection-driven tracker redesign,** `docs/HANDOFF_tracker_redesign_2026-11-30.md`.
- **The best measured display today is the CNN finder with the `handoff` tracker:** the drone boxed 64% of the time, box IoU 0.29, and 3.3 s per minute with a box on nothing.
- **After December 8, a new framework:**
  - a quick first detection;
  - tracking at the event camera's own rate;
  - motion-compensated windows for fast drones;
  - an alarm as soon as the evidence is strong, instead of a fixed 3-of-4 vote.

  The current 0.5 s window and vote put the alarm 0.75–1 s after the drone appears and smear fast crossers. For December 8, the frozen pipeline stays.
