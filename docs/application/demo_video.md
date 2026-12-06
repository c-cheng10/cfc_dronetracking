# Demonstration video (substantiates the TRL)

Draft for the IDEaS Counter-UAS Urban Sandbox 2027 application, December 6, 2026. There is no IDEaS template for the video, so this file sets out what the 6069 asks for, whether the video now being rendered meets it, a shot list and script for a video that does, and a checklist before upload. Nothing here has been uploaded or sent.

## 1. What IDEaS asks for

Three places, quoted from the text extracts in `docs/application/templates/` (the 6069 is an XFA form, so its page numbers can't be checked from the extract):

- **DND 6069, TRL section (1.5):** "submit an untouched 3 minute or less real video (not a virtual creation), showing it in operation by the operator, in mp4 or .mov file format, 1080p."
- **DND 6069, application package checklist:** "An unedited video demonstrating your solution in operation (to substantiate your TRL level): maximum 3 minutes; real footage (no simulations or virtual renderings); format: MP4 or MOV; resolution: 1080p."
- **Applicant Guide, page 11:** the same list (maximum 3 minutes, real footage, MP4 or MOV, 1080p). The Guide does not use the word "unedited".

| Requirement | Source | What it means for us |
|---|---|---|
| At most 3:00 | 6069 1.5 and checklist, Guide p. 11 | Hard limit. Aim for 2:45 to leave margin. |
| Real footage, no simulation or rendering | all three | Event-camera footage counts as real. A synthetic or converted event stream would not. |
| Untouched / unedited | 6069 1.5 "untouched", 6069 checklist "unedited" | No cuts, no added captions, no zoomed inset added afterwards. See section 2. |
| In operation by the operator | 6069 1.5 | A person must be seen running the system. A screen recording alone does not show this. |
| MP4 or MOV, 1080p | all three | 1920 x 1080. Section 6 covers the export. |
| 16:9 | Guide p. 11 and 6069 list it under the photo, not the video | Not required for the video as written. 1920 x 1080 is 16:9 anyway. |

The evaluators read the video alongside the TRL substantiation text in 6069 section 1.5 (`docs/application/6069_answers.md`). Under the TRL 4 route, the video has to show "basic integration" working: the camera, lens, laptop and software running together against a real drone.

## 2. The video being rendered now, checked against the rules

The current request is to re-render at 1080p with a zoomed inset, add labels, and fill out the rest of the 3 minutes. The parts on December 6 are:

| Part | What it is | State |
|---|---|---|
| `runs/demo/video_parts/fred224_1080.mp4` | Replay of FRED validation recording train/224 through our pipeline | Still being written (ffprobe: "moov atom not found") |
| `runs/demo/video_parts/dec5_1080.mp4` | Replay of a 25 s stretch of our December 5 recording, 20261205-161704 | 25.0 s, 1440 x 1080, 30 fps. Its log (`dec5.csv`) has 98 windows: 13 GRU alarms, 4 voted |
| `runs/demo/train224_live.mp4` | Earlier render of train/224 | 62.0 s, 960 x 540 |

Problems, most serious first:

1. **A zoomed inset and overlaid labels added after recording are edits.** The 6069 says "untouched" and the Guide says "unedited". Joining a FRED clip to a December 5 clip is also an edit (a cut). A rendered compilation risks a FAIL on the TRL evidence, and 1.5 is pass/fail: failing it ends evaluation.
2. **FRED footage is not our system.** FRED was recorded on a Prophesee EVK4 (IMX636, 1280 x 720), not our SilkyEvCam. A FRED replay shows our software, not the integrated solution. It cannot show "operation by the operator".
3. **A replay shows no operator.** Both parts are screen renders of recorded data.
4. **Permission for pre-recorded footage is not on file.** The project brief says IDEaS confirmed by email on November 19, 2026 that a video of the detector running on pre-recorded real drone flight data is acceptable, and that the DJI Mini 4K is an acceptable UAS. No copy of that email or its wording is in the repo, and the workflow notes say the team's question has no recorded answer. [MAX: find the November 19 email, save its text to `docs/application/ideas_email_2026-11-19.txt`, and check whether it also allows editing (insets, captions, cuts). If it only allows pre-recorded data, editing is still not covered.]
5. **The December 5 clip is a chosen 25 s stretch.** It starts about 318 s into the recording, inside flight 1 (84.3 to 379.7 s; flight 2 is 725.1 to 782.9 s). [MAX: note how the stretch was chosen.] Across all 536 December 5 drone windows, with FRED's thresholds (the ones the live demo uses), the 3-of-4 vote fires in only 2 to 3% of them (`docs/RESULTS_ours_2026-12-05.md`). If the clip is shown, say it is a selected stretch and give that rate next to it.
6. **`dec5_1080.mp4` is 1440 x 1080 (4:3).** It is 1080 lines tall, so it is 1080p, but if the team wants 1920 x 1080 it needs side bars added (section 6), not a crop.

### What counts as untouched here

Drawn by the software itself, live, as part of what the operator sees: allowed. The live demo already draws a red box, a `DRONE #n p=...` label on a black plate, and a dashed box while coasting (`src/live_demo.py`, `docs/LIVE_DEMO_RESULTS_2026-11-30.md`). These are the system's output and are the labels the evaluators want to see.

Added in an editor afterwards: not allowed. That covers captions, arrows, a picture-in-picture zoom, slow motion, cuts between clips, and a title card.

Two ways to keep the zoom and the labels without editing:

- **Build the zoom into the operator display.** If `src/live_demo.py` drew a magnified view of the tracked box in a corner of its own window, live, it would be part of the operator interface and the recording of it would be untouched. This is not written yet. If the team adds it, it must also be in the configuration demonstrated at the sandbox, because the 6069 attestation says "The configuration described in this application is the configuration we will demonstrate at the sandbox". [MAX and CHRIS: decide whether to add a live zoom panel before the recording.]
- **Put the explanations in the footage.** Say them aloud during the take, and hold a printed card up to the camera at the start. Both are real footage.

**Recommendation:** submit one continuous, uncut take of the live system detecting the DJI Mini 4K, filmed so the operator, the camera and the laptop screen are all visible (section 3). Keep the rendered compilation for the Company and Solution Overview slides, the DIR stage, or a link IDEaS asks for. Do not upload it as the TRL video unless IDEaS confirms in writing that an edited video is acceptable.

## 3. Recommended video: one continuous take

### Setup

- The SilkyEvCam VGA (640 x 480, Century Arks) with the Computar M0814-MP2 8 mm lens on its tripod, focus on the tape mark, iris f/1.4 (December 5 settings).
- The laptop beside it running the live demo with the CNN finder:
  ```
  python -m src.live_demo --source live --finder cnn --iris 1.4 --focus peak
  ```
  This is the optional plugged-in run already on the December 6 checklist (`docs/CHECKLIST_recording_2026-12-06.md`). The software also writes its own `runs/live/<stamp>.raw`, `.csv` and annotated `.mp4`; keep all three as the record behind the video.
- A phone (or second camera) on a tripod, recording at 1920 x 1080, framed so it shows: the operator at the laptop, the event camera, and the laptop screen large enough to read the red box and the `DRONE #n` label. Turn the laptop brightness to full and avoid glare.
- The DJI Mini 4K flown by the second team member, moving across the view at walking pace or faster, 3 to 10 m from the camera. On December 5 a moving drone left events out to about 10 to 15 m and a hovering one mostly only within about 2 m, so keep it moving.
- Open field, midday (12:00 to 1:30 PM ET), per the December 6 checklist. Check NAV Drone for the site before flying.

**Risk: the take may show few or no red boxes.** The live demo confirms with the GRU's seed-0 threshold set on FRED. On December 5's drone windows that threshold made the GRU fire in 8 to 12% of windows and the 3-of-4 vote in 2 to 3% (`docs/RESULTS_ours_2026-12-05.md`). A threshold set on our own background caught 49% at 1 false alarm a minute on December 4's background, but gave 5.7 alarms a minute on December 5's. Do a short rehearsal and count confirmations before the take. [MAX and CHRIS: decide which threshold the live take uses. Whatever is used must be the configuration described in 6069 and demonstrated at the sandbox.]

### Shot list (target 2:45, one take, no cuts)

| Time | What is on screen | What the operator says (draft) |
|---|---|---|
| 0:00 to 0:10 | Operator holds a printed card to the phone: team name, date, local time (ET), site | Reads the card aloud. |
| 0:10 to 0:35 | Phone pans slowly from the event camera and lens to the laptop, then settles on the wide shot | Script part A |
| 0:35 to 0:50 | Wide shot. Operator starts the live demo; the event view appears | Script part B |
| 0:50 to 2:20 | Drone takes off inside the view and makes passes at roughly 3, 5 and 10 m. Red box and `DRONE #n p=...` label appear on the laptop when the system confirms | Script part C, then quiet; call out each confirmation as it appears |
| 2:20 to 2:40 | Drone lands. Operator points at the screen: no box on the empty scene | Script part D |
| 2:40 to 2:45 | Operator stops the demo (`q`) | "End of demonstration." |

If the drone flies out of view or the system misses it, keep filming. Misses on camera are honest evidence for 6069 section 2 and for the DIR criterion PRC-2, Demonstration of Solution Limitations (Applicant Guide). Do not stop and restart unless the take is unusable; if you restart, submit the new take whole.

### Script (spoken live, about 150 words a minute)

Every number below comes from `docs/RESULTS_ours_2026-12-05.md`, `docs/LIVE_DEMO_RESULTS_2026-11-30.md` or `runs/demo/pair_table.txt`. Say only what is true on the day of the recording.

**Part A (about 25 s):**
"This is our drone detector. It is a SilkyEvCam event camera, 640 by 480 pixels, with an 8 millimetre lens, connected to this laptop. An event camera does not take frames. Each pixel reports a change in brightness with its own timestamp, so a moving drone and its spinning propellers produce a stream of events."

**Part B (about 15 s):**
"I'm starting the detector now. Every quarter of a second it looks at the last half second of events. A neural network proposes a box where a drone might be, a second network scores the events inside that box, and an alarm is confirmed when three of the last four windows agree."

**Part C (about 20 s, then call-outs):**
"Our teammate is flying a DJI Mini 4K in front of the camera. When the system confirms the drone, it draws a red box and the label 'DRONE' on the screen. The numbers after the label are the drone's direction from the camera, azimuth and elevation in degrees." Then, at each confirmation: "Confirmed." Or, at a miss: "Missed while hovering."

**Part D (about 20 s):**
"The drone has landed. With the scene empty there is no box. This is a TRL 4 proof of concept. The models were trained on the public FRED dataset. On our own December 5 recording, the first network boxed the drone in 73 percent of drone windows. A moving drone was seen out to about 10 to 15 metres, and a hovering drone mostly only within about 2 metres, in late-afternoon light."

[MAX: replace part D's numbers with the December 6 midday results if they are ready and better documented by recording day. Do not quote a number that is not yet in a results file.]

### Bearing claim

6069 1.1 asks the system to show the drone's direction or location. With the camera as the source, `src/live_demo.py` appends `az +x.x el +y.y` to the `DRONE #n p=...` label (lines 389 to 391); it leaves it off for FRED replays. The angles come from the nominal lens and pixel size (`--focal-mm 8`, `--pitch-mm 0.015`), not a measured calibration, and `docs/LIVE_DEMO_RESULTS_2026-11-30.md` says the 15 µm pitch has not been checked against the datasheet. `docs/application/6069_answers.md` says "from the calibrated lens". [MAX: check the pitch on the datasheet, and either calibrate the lens or change "calibrated" in the 6069 text.]

## 4. If IDEaS allows pre-recorded data or editing

Use this only with the November 19 email (or a new written answer) on file. Keep the compilation separate from the live take and say in 6069 1.5 which is which.

| Segment | Source | Length | On-screen credit or note |
|---|---|---|---|
| Our camera, December 5 | `20261205-161704.raw` replayed with the original models | [MAX: clip times] | "Our SilkyEvCam, December 5, 2026, about 4:17 PM ET, replayed through the live pipeline" |
| FRED validation recording train/224 | `data/FRED`, replayed with the original models | [MAX: clip times] | "FRED dataset, Magrini et al., ACM MM 2025, Apache 2.0" |
| Numbers card | none (text) | at most 10 s | A text card is a rendering, not footage. Leave it out or keep it short. |

Numbers that may appear on screen, with their scope stated next to them:

- FRED, 15 held-out validation recordings, native resolution, original CNN and GRU pair: 51.0% of drone windows confirmed by the 3-of-4 vote, at 3.26 voted false alarms per minute (`runs/demo/pair_table.txt`, row "live native"; recomputed from `runs/demo/live_native.json` with train/36, a development recording, left out).
- Our camera, December 5, 536 drone windows: the CNN boxes the drone in 73% of them; the GRU separates drone from background at AUC 0.91 (drone windows against December 4's run 2 background). At a threshold giving 1 false alarm a minute on that background, 49% of drone windows are caught, and the same threshold gives 5.7 alarms a minute on December 5's own background (`docs/RESULTS_ours_2026-12-05.md`). If AUC 0.91 is shown, the 5.7 should be shown or said too, because it is the honest cost.

**Number mismatch to settle first.** `docs/application/6069_answers.md` 1.5 quotes 54% at 6.4 false detections per minute, which is the Phase 1 finder pipeline. The video uses the CNN finder, which gives 51.0% at 3.26 on the same 15 recordings. `docs/HANDOFF_to_max_2026-11-30.md` asked that Chris be told if the video uses the CNN, and gives a third figure for the CNN pipeline, 53% at 6.0 per minute, which matches neither; it may count false alarms differently (the pair table lists 8.16 unvoted and 3.26 voted per minute). [MAX and CHRIS: pick one pipeline for the 6069 text, the video and the test plan, and use its numbers everywhere.]

## 5. Upload field (copy into the DIP)

- **File name:** [MAX: e.g. `CUAS2027_<team>_TRL_video.mp4`]
- **Length:** [MAX: m:ss, at most 3:00]
- **Resolution and format:** 1920 x 1080, H.264, MP4
- **Recorded:** [MAX: date], [MAX: start time] ET, [MAX: site, town]
- **Short description (if the portal asks):** "One continuous, unedited take of our event-camera drone detector running live. The operator starts the detector on a laptop connected to a SilkyEvCam VGA event camera with an 8 mm lens; a DJI Mini 4K flies in front of the camera, and the software marks confirmed detections with a red box, a DRONE label and the drone's azimuth and elevation. Audio is the operator's live commentary."

## 6. Export without editing

The phone file is the submission. If it is already 1920 x 1080 MP4 at or under 3:00, upload it as recorded.

If it needs only a format change (MOV to MP4, or a different resolution), re-encode the whole file without cutting or adding anything:

```
ffmpeg -i take.mov -c:v libx264 -crf 18 -pix_fmt yuv420p -c:a aac -b:a 160k take_1080.mp4
```

If a 4:3 file such as `dec5_1080.mp4` is used under section 4, add side bars rather than cropping:

```
ffmpeg -i dec5_1080.mp4 -vf "pad=1920:1080:(ow-iw)/2:0:black" -c:v libx264 -crf 18 -pix_fmt yuv420p dec5_1920.mp4
```

Check the result:

```
ffprobe -v error -show_entries stream=width,height:format=duration -of compact take_1080.mp4
```

It should print `width=1920|height=1080` and a duration of at most 180 s.

## 7. Checklist before upload

- [ ] One continuous take, no cuts, no added text, no added zoom.
- [ ] Operator, event camera and laptop screen all visible.
- [ ] At least one confirmed detection (red box and `DRONE` label) on screen while the drone is in view.
- [ ] At most 3:00; 1920 x 1080; MP4 or MOV.
- [ ] Spoken numbers match a results file in `docs/` and match the 6069 text.
- [ ] The run's `.raw`, `.csv` and software `.mp4` kept and their stamp noted in the log table of `docs/CHECKLIST_recording_2026-12-06.md`.
- [ ] The DJI flight record for the same flight kept.
- [ ] No bystanders' faces or licence plates readable in the phone shot (6069 6.8, privacy). [MAX: check the frame before filming.]
- [ ] If FRED footage appears anywhere: "FRED dataset, Magrini et al., ACM MM 2025, Apache 2.0" on screen while it plays.
- [ ] File name and description entered in the DIP (section 5).

## 8. Open questions

1. What exactly did IDEaS say on November 19, 2026, and does it cover editing as well as pre-recorded data? (Section 2, item 4.)
2. Should we ask IDEaS directly whether a software-drawn zoom panel and captions spoken live are acceptable in an "untouched" video? [MAX: if yes, draft the question; do not send without agreeing the wording with Chris.]
3. Both team members are under 18 and appear in the video. Does IDEaS need a parent or guardian's consent for a minor to appear in submitted footage, or for the later Photo and Video Release Form for Individuals? The Guide mentions the release form only for sandbox activities and says nothing about minors. Treat this as unknown until IDEaS answers.
4. Which pipeline's numbers go in the application: Phase 1 finder (54% at 6.4 per minute) or CNN finder (51.0% at 3.26 per minute)? (Section 4.)
5. Which GRU threshold does the live take use: FRED's (vote fired in 2 to 3% of December 5 drone windows) or one set on our own background? (Section 3, risk.)
6. Will the December 6 midday run be recorded and scored in time to replace the December 5 numbers in the script?
