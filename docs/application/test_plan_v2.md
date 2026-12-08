# Test plan: draft v2 for the CUAS 2027 (Urban) Sandbox

Draft, December 6, 2026. This merges Chris's draft (`test_plan.md`, headed November 27) into the December 6 rewrite. The December 6 version sets the structure, the numbers and the current configuration: one camera, three days, no mesh, no night serial. Chris's details, wording and rationale are carried in wherever the repo doesn't contradict them. Where his draft planned something different (two nodes, a mesh, a battery per node, a bearing calibration, night testing), the current configuration stays and his original is listed at the end under "For Chris: decisions to confirm".

The template (`templates/Test Plan (1).pdf`) is a flat PDF with no form fields. Retype its tables in Word, or lay text boxes over the PDF in Acrobat. Keep every blue instruction cell word for word, and paste the white cells below in order. Placeholders look like `[MAX: ...]`.

The plan asks for 3 days at 3 locations, ordered from what we expect to be easiest to hardest. Every test point lasts 60 minutes and uses only the template's four descriptive tables, as the PASS rules require.

## Before pasting

Decisions for Max and Chris:
1. **Three days** (ground, mid balcony, rooftop). This matches 6069 answer 8.1. A fourth or fifth day would repeat serials past 15 m, where our camera has not yet seen a drone.
2. **Night testing: No.** See section 3 for why, and for the text to use if you'd rather say Yes. Chris's draft said Yes.
3. **No mesh.** We have one camera. If a second SilkyEvCam is bought before submission, change row E and the 6069's 2.1.13 together. Chris's two-node Day 2 is kept as a plan under "For Chris" at the end.

Stale text in the IDEaS documents. Leave the blue cells as they are; just don't plan around them:
- The template gives the night test as "Tuesday, May 11, 2027 – TBC", which looks like a leftover from an earlier sandbox; the sandbox runs July 26-30. The Applicant Guide says Tuesday, July 27, and gives two different windows (9:00 PM to 2:00 AM, and 7:30 to 10:00 PM, both "to be confirmed"). Don't comment on it in the form.
- The template's "Sunrise is at 0720 / Sunset is at 1620" is not Ottawa in late July. `[MAX: look up Ottawa sunrise and sunset for July 26-30, 2027, for our own planning only]`.
- The Guide gives flight testing as 8:00 AM to 4:00 PM "Mountain Daylight Time". Ottawa is on Eastern time. The template's 0800-1700 serials are what we fill in.
- Annex A is headed "CUAS 2024". It is an example and needs no input.

The 6069 (section 6.1, PASS/FAIL) adds rules the template doesn't repeat, and this plan follows them strictly: half a day of preparation on the morning of Day 1 (serials A-D), a 30-minute daily briefing and setup (inside serial A), the last test finished before closedown (serial I), and half a day of pack-up at the end (Day 3, serials F-I).

The December 6 6069 draft (`6069_draft_2026-12-06.md`) already matches this plan: one node, three days, no calibration step, daytime only, mains outlets at each location and a rooftop strap anchor in 6.3, and no C2 demonstration in 6.2 (a Cursor on Target sender exists but has been tested only against a listener on the same laptop, not TAK software, so no serial uses it). Don't submit the November 27 `6069_answers.md` or Chris's `test_plan.md`, which still describe two nodes, a two-landmark bearing calibration and "about 120 dB of dynamic range".

---

## Header (every page)

- **Company Name:** `[MAX: the applicant name exactly as on the Defence Innovation Portal account. We apply as individuals (Max Wen and Chris Cheng), not a company]`
- **Technology name:** `[MAX: technology name, same as the 6069 cover and the one-pager. The 6069 draft's solution title is "Passive event-camera drone detector with a learned event-timing check"]`

---

## 1. Physical description and footprint of the equipment

White cell ("Describe your major equipment items here, including its weight (KG)"):

> - One event camera: Century Arks SilkyEvCam VGA (640 x 480 pixels, about 6 x 6 x 5 cm) with a Computar M0814-MP2 8 mm lens. `[MAX: weight, kg, camera plus lens]`
> - One standard photo tripod for the camera (about 60 cm folded), with a sandbag. About 2 kg with the sandbag `[MAX: weigh to confirm]`.
> - One laptop (NVIDIA RTX 5060 GPU) that runs the detection software and is the operator display. Connected to the camera by one USB cable. `[MAX: weight, kg, laptop plus charger]`
> - One extension cord, gaffer tape and the sandbag for the tripod. `[MAX: weight, kg]`
> - `[MAX: battery or power station if we buy one for the rooftop, with its weight in kg and capacity in Wh; delete this line if not. Chris's draft planned one of about 300 Wh]`
>
> Total about `[MAX: total kg]`. Everything fits in two backpacks, and one person can carry it all `[MAX: confirm by trying; the 6069 (3.1.4) says "One person carries everything"]`. No vehicle, trailer, mast or radio equipment, and no emitters. The camera is passive and the system needs no radio link.

Photos (optional, fewer than 9): `[MAX: one photo of the camera on its tripod with the laptop beside it, set up as at the sandbox]`.

Location table:

| Location | 1. Will demonstrate? | 2. Fits, including safety distances? | 3. Additional space adjustments requested | 4. Mesh network |
|---|---|---|---|---|
| A Rooftop | Yes, Day 3. | Yes. Every item fits through a 91 cm door and is carried up the stairs by hand. The setup needs about 2 m x 2 m `[MAX: confirm by measuring]`. The camera is passive, so there is no safety distance beyond keeping the tripod back from the roof edge. | A mains outlet within reach of a `[MAX: cord length]` m extension cord. An anchor point for a tripod strap. | Not used. |
| B High level balcony | No. | Yes. The tripod fits on the 4.5 m x 1.5 m balcony and the laptop in the room. | None. | Not used. |
| C Mid-level balcony | Yes, Day 2. | Yes. Tripod on the balcony, set back from the railing; laptop in the room. | A mains outlet in the room. | Not used. |
| D Ground level | Yes, Day 1. | Yes. About 2 m x 2 m `[MAX: confirm by measuring]` of the 5 m x 9.7 m space. | A mains outlet within reach of a `[MAX: cord length]` m extension cord. If the site allows, a spot at the end of a long straight street, looking along it. | Not used. |
| E Mesh Network | No. | Not applicable. | Not applicable. | We bring one camera, so there is no mesh. |

Why the outlets: on battery, our first live test with the current code fell behind (135 ms per window, lag up to 1.7 s, December 4, `docs/RESULTS_optimisation_2026-12-04.md`). Whether battery power or the busy scene caused it isn't settled. Mains power removes one of the two causes. The outlet requests need option B ("would assist") ticked in the 6069 section 6.3, not A; the December 6 6069 draft already ticks B with the same requests.

---

## 2. Test objectives (Table A)

| Obj # | Objective description |
|---|---|
| 1 | Set up, focus and aim the camera, and confirm the live system boxes and confirms a target at the location. Record operator workload and how usable the alerts are throughout. |
| 2 | Measure the false alarm rate in the live urban background at each location (pedestrians, traffic, birds, trees) from periods when the Red Team's flight logs show no target in view, and set that location's alarm threshold from them. |
| 3 | Measure the detection range and the share of time detected for a micro rotorcraft (DJI Mini 4 Pro) approaching below rooftop height. |
| 4 | Measure the same for a mini rotorcraft (DJI Mavic 3 or Autel EVO II). |
| 5 | Determine at what distance a hovering or loitering rotorcraft is still detected in daylight, where only the rotor flicker distinguishes it. |
| 6 | Measure the accuracy of the target direction shown on screen (azimuth and elevation from the lens geometry), and the time from a target entering view to the first confirmed alarm, both against the Red Team's flight logs. |
| 7 | Characterise detection of a fast, manoeuvring FPV drone. |
| 8 | Characterise detection of targets that are not always in line of sight: time from a target reappearing to the first confirmed alarm. |
| 9 | Establish the limits of the system against fixed-wing targets and a swarm of assorted drones. |

Where each objective comes from, for our own reference (not for the form):
- Obj 1: Chris's draft had operator workload as a tenth objective (template example 5). Table A has nine rows, so it is merged into objective 1, as his draft suggested.
- Obj 2: a threshold giving 1 false alarm a minute on one background gave 4-6 a minute on another (December 5). Each location needs its own.
- Obj 3-4: on our camera a moving drone was seen out to about 10-15 m, in late-afternoon light (December 5). In the daylight test of December 6, 2026, nothing beyond about 13 m was tested. The sandbox gives real range numbers against IDEaS's targets. The micro rotorcraft is the class closest to the drones we trained on (DJI Mini 2 and Mini 3 in FRED) and to our DJI Mini 4K.
- Obj 5: on December 5 a hovering drone was mostly unseen past about 2 m. The December 6 midday hover tests whether that is the light. Update this row once that's analysed.
- Obj 6: the direction assumes 15 µm pixels, which the Century Arks datasheet confirms. The on-screen azimuth is measured from the camera's pointing direction, so comparing it with the flight logs needs the camera's compass heading recorded at setup (serial B on each day). Baseline from the 6069 (1.5): on December 6, 2026, at 4 to 8 m, 105 of 116 confirmations pointed within 15° of the drone's GPS position.
- Obj 7: FRED, our training set, includes two FPV drones. On FRED the chain confirmed only 10% and 24% of their windows, against 51% over all five types.
- Obj 9: these are expected to be weak. Fixed-wing targets in cruise have no rotor in the camera's view, and the live display boxes one drone per window (`src/live_demo.py` keeps the top proposal). The point is to find the limit, not to claim a capability.

---

## 3. Night testing

| | |
|---|---|
| 3.1 Is your company requesting any night testing? | No |
| 3.2 If yes, why is night testing essential? | Not applicable. |
| 3.3 If night testing can't be accommodated, will you accept daytime only? | Yes |

Why No: our worst result so far is in dim light (December 5, about 4:17 PM ET: a hovering drone left almost no events past 2 m). We haven't tested at night at all, so a night serial would show a known weakness with no preparation. Both team members are under 18, and the Guide's night window runs as late as 2:00 AM. `[MAX and CHRIS: open question, check with parents or guardians before choosing Yes]`.

The 6069 (2.1.2) ticks "Daytime" only, for both Designed and Tested, and says night is not claimed. Choosing Yes here means changing that answer too, or the two documents disagree. If you choose Yes, text for 3.2 (true to our data, and including Chris's argument):

> Our sensor's response depends on light level in a way daytime results can't predict. In late-afternoon light our event camera recorded almost nothing from a hovering drone beyond 2 m, while a moving drone was still seen out to 10-15 m. We think each pixel responds more slowly in dim light and stops following the rotor's flicker, but we haven't measured it. At night under city lights the background noise and the drone's contrast against the sky both differ from daytime. Night results therefore can't be inferred from daytime ones, and a night serial would show RCMP/DND/CAF where the sensor stops working.

---

## 4. Daily test schedule

Codes from the template's four tables:
- **Table 1, location:** A rooftop, C mid-level balcony, D ground level.
- **Table 2, flight profile:** A above rooftop, within VLOS; B above rooftop, not within VLOS; C below rooftop, within VLOS; D below rooftop, not within VLOS, manoeuvring around buildings.
- **Table 3, manoeuvrability:** A static hover; B loitering in a small area; C flying towards the detector.
- **Table 4, target:** A mini rotorcraft; B micro rotorcraft; C mini VTOL fixed-wing; E FPV; F swarm.

Every serial logs, from our software: window time, box, GRU score, alarm, and the direction shown. We match these afterwards to the Red Team's flight logs. The measures are range at first detection, share of time detected, direction error, time to alarm, and false alarms per hour with no target in view. Serials A and I keep the template's own text.

### Test Day 1: D Ground level

Looking down a street at ground level, the setup the 6069 proposes (2.1.13), and the one we expect to suit us best.

| Test Day | Serial | Start | End | Detector Location (Table 1) | Flight Profile (Table 2) | Target Maneuverability (Table 3) | Target Type (Table 4) | Test Objective # | Additional comments |
|---|---|---|---|---|---|---|---|---|---|
| 1 | A | 0800 | 0900 | D Ground level | | | | | Location in-briefs, health and safety, unpack, setup, prepare for testing |
| 1 | B | 0900 | 1000 | D | N/A | N/A | N/A | 1 | Initial preparation: mount and focus the camera, aim along the expected approach, record the camera's compass heading, start the software. |
| 1 | C | 1000 | 1100 | D | C | C | B | 1 | Initial preparation: integration testing and live check against approaches by a micro rotorcraft; adjust aim and focus. |
| 1 | D | 1100 | 1200 | D | N/A | N/A | N/A | 2 | Initial preparation: system running with no target flown towards us, to measure false alarms (baseline) and set this location's threshold. Periods with a drone in view, for other participants, are removed using the Red Team's flight logs. |
| 1 | E | 1200 | 1300 | D | C | C | B | 1, 3, 6 | Approaches down the street from several start distances, to find the range at first detection. Micro rotorcraft first: the class closest to the drones we trained on. |
| 1 | F | 1300 | 1400 | D | C | C | A | 4, 6 | As serial E, with a mini rotorcraft. |
| 1 | G | 1400 | 1500 | D | C | A | B | 5 | Hover at a series of distances, closest first. Only the rotor flicker distinguishes the drone. |
| 1 | H | 1500 | 1600 | D | D | C | B | 8 | Approaches that come out from behind buildings: measure when the drone is first seen as it enters the street. |
| 1 | I | 1600 | 1700 | End of day debriefs, data storage, equipment pack up, and site daily closedown. | | | | | |

### Test Day 2: C Mid-level balcony

| Test Day | Serial | Start | End | Detector Location (Table 1) | Flight Profile (Table 2) | Target Maneuverability (Table 3) | Target Type (Table 4) | Test Objective # | Additional comments |
|---|---|---|---|---|---|---|---|---|---|
| 2 | A | 0800 | 0900 | C Mid-level balcony | | | | | Location in-briefs, health and safety, unpack, setup, prepare for testing |
| 2 | B | 0900 | 1000 | C | C | C | B | 2, 3, 6 | Record the camera's compass heading. First 10 minutes with no target in view, to set this location's threshold. Then approaches below rooftop height, seen from above. |
| 2 | C | 1000 | 1100 | C | C | B | B | 5, 6 | Loiter at a series of distances. |
| 2 | D | 1100 | 1200 | C | C | A | A | 5 | Hover at a series of distances, closest first. |
| 2 | E | 1200 | 1300 | C | C | C | E | 7 | FPV approaches at increasing speed. |
| 2 | F | 1300 | 1400 | C | D | C | B | 8 | Approaches that come out from behind buildings. |
| 2 | G | 1400 | 1500 | C | A | C | A | 4, 6 | Approaches above rooftop height, against the sky. |
| 2 | H | 1500 | 1600 | C | C | B | C | 9 | VTOL fixed-wing: hover phase, then cruise past. Expected weak in cruise; establishes the limit. |
| 2 | I | 1600 | 1700 | End of day debriefs, data storage, equipment pack up, and site daily closedown. | | | | | |

### Test Day 3: A Rooftop

Sky-facing. The equipment is carried up the stairwell in serial A.

| Test Day | Serial | Start | End | Detector Location (Table 1) | Flight Profile (Table 2) | Target Maneuverability (Table 3) | Target Type (Table 4) | Test Objective # | Additional comments |
|---|---|---|---|---|---|---|---|---|---|
| 3 | A | 0800 | 0900 | A Rooftop | | | | | Location in-briefs, health and safety, unpack, setup, prepare for testing |
| 3 | B | 0900 | 1000 | A | A | C | B | 2, 3, 6 | Record the camera's compass heading. First 10 minutes with no target in view, to set this location's threshold. Then approaches above rooftop height, against the sky. |
| 3 | C | 1000 | 1100 | A | A | A | A | 5 | Hover against the sky at a series of distances. |
| 3 | D | 1100 | 1200 | A | B | C | B | 8 | Approaches from behind a taller building: time from reappearance to alarm. |
| 3 | E | 1200 | 1300 | A | A | C | F | 1, 9 | Swarm: the display boxes one drone at a time, so this shows which drone it follows, how alarms behave with several in view, and the operator's workload. |
| 3 | F | 1300 | 1400 | A | N/A | N/A | N/A | N/A | Final pack-up (half day, as required by the 6069 section 6.1). |
| 3 | G | 1400 | 1500 | A | N/A | N/A | N/A | N/A | Final pack-up, carry equipment down. |
| 3 | H | 1500 | 1600 | A | N/A | N/A | N/A | N/A | Final debrief with Sandbox staff (out-brief). |
| 3 | I | 1600 | 1700 | End of day debriefs, data storage, equipment pack up, and site daily closedown. | | | | | |

### Test Days 4 and 5

Leave the template's Day 4 and Day 5 tables blank, or write "Not requested" in serial B of each.

---

## Open questions

- `[MAX: weights of every item, in kg]`; none is in the repo. Chris's estimates (camera about 6 x 6 x 5 cm, tripod about 2 kg with sandbag, 2 m x 2 m footprint) are in section 1 and need checking. The extension cord length in rows A and D is also open.
- `[MAX: does the laptop keep up on battery? If the December 6 runs or a later test settle it, update the outlet requests in rows A, C and D]`
- `[MAX and CHRIS: night testing, see section 3]`
- Obj 5 depends on the December 6 midday hover. If a hover is still unseen past 2 m at midday, keep the serials (they establish a limit) but don't describe hover detection as a capability anywhere else in the application.

---

## For Chris: decisions to confirm

1. **Two camera nodes.** You wrote: "Two event-camera nodes. Each is a CenturyArks SilkyEvCam VGA (about 6 × 6 × 5 cm) with a lens, on a standard photo tripod". We own one camera, so section 1 lists one, and the 6069 (2.1.13) says one node. Your size and tripod details are kept. If we buy a second camera and test it before submission, section 1, row E and the 6069 change together.
2. **Mesh day and two-bearing position.** You wrote for row E: "Primary: mid balcony (C). Secondary node: on the same balcony aimed at the sky, or at ground level if staff allow a cable run", with objective 9 "Demonstrate two-node operation: one position from two bearings." Row E now says no mesh, and Day 2 runs with one camera. The idea stays in the 6069's improvements answer ("Two or more nodes sending alarms to one display, so two bearings give a position"). Nothing sends alarms between nodes today.
3. **Bearing calibration.** You wrote: "Set up, calibrate the bearing (two landmarks of known bearing)". The 6069 draft says this calibration was never built and there is no calibration step. Your idea is kept in a manual form: serial B on each day records the camera's compass heading, which objective 6 needs to compare the on-screen direction with the flight logs. Using your two landmarks to get that heading would work; confirm whether you want it written that way.
4. **Night testing.** You answered 3.1 "Yes", because "Event cameras respond to changes in brightness over about 120 dB of dynamic range" and the noise floor and the drone's contrast differ at night. The answer is now No: our dim-light result on December 5 is our worst, we have never tested at night, and the night window may run to 2:00 AM with both of us under 18. Your noise and contrast argument is in the optional Yes text. The 120 dB figure isn't in the repo or the datasheet notes, so it's left out; send the source if you have it.
5. **Battery per node.** You planned "One portable battery (about 300 Wh) per node, or mains power if available." On December 4, on battery, the live loop fell behind (135 ms per window), so the plan now asks for mains outlets and keeps a battery line as a placeholder with your 300 Wh figure.
6. **Swarm objective.** You wrote "Characterize multiple simultaneous targets: separate alarms and bearings for each." The live software keeps only the top box each window (`src/live_demo.py`), so it can't give separate bearings yet. The swarm serial now measures which drone it follows and how alarms behave.
7. **Long-endurance fixed-wing.** Your Day 2 had a serial for target D (Chaos Choppers Hornet VTOL). It was dropped to fit the merged objectives; objective 9 covers fixed-wing through the VTOL serial. Say if you want it back in place of another serial.
8. **Day 2 balcony baseline.** Your Day 2 ended with an hour of no-target false-alarm logging. It is now the first 10 minutes of serial B, so the threshold is set before the approach serials use it.
9. **Your size and weight estimates.** Camera "about 6 × 6 × 5 cm", tripod "folded about 60 cm, about 2 kg with sandbag", footprint "2 × 2 m", "two backpacks". All kept. Confirm whether the camera size includes the lens.
