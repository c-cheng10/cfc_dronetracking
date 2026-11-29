# Test plan: draft for the CUAS 2027 (Urban) Sandbox

Draft, November 27, 2026. This follows `official_forms/test-plan-template.pdf` section by section. IDEaS posts the template only as a PDF and HTML page. Copy the template's tables into Word, keep the blue instruction text unchanged, and paste in the white cells below.

The plan asks for **3 days at 3 locations**, from best case to hardest. Every test point is 60 minutes and uses only the template's four descriptive tables, as the PASS rules require.

---

## 1. Equipment and footprint

> - Two event-camera nodes. Each is a CenturyArks SilkyEvCam VGA (about 6 × 6 × 5 cm) with a lens, on a standard photo tripod (folded about 60 cm, about 2 kg with sandbag).
> - One operator laptop, connected to the nodes by USB or Ethernet cable.
> - One portable battery (about 300 Wh) per node, or mains power if available.
> - Cables, gaffer tape and a sandbag per tripod.
>
> Everything fits in two backpacks and is carried by two people. No vehicle, mast or trailer is needed. No emitters.

| Loc. | Will demonstrate? | Fits, including safety distances? | Extra space requests |
|---|---|---|---|
| A, Rooftop | Yes (Day 3) | Yes. Carried through a 91 cm stairwell door; 2 × 2 m needed. | None. An anchor point for the tripod strap if available. |
| B, High balcony | No | Yes | — |
| C, Mid balcony | Yes (Day 2) | Yes. One tripod on the balcony, laptop in the room. | None |
| D, Ground level | Yes (Day 1) | Yes. 2 × 2 m of the 5 × 9.7 m space. | A spot at the end of a long straight street, if the site allows. |
| E, Mesh | Day 2 only | Primary: mid balcony (C). Secondary node: on the same balcony aimed at the sky, or at ground level if staff allow a cable run. | A cable route between the two, or the site's wired network. |

---

## 2. Test objectives (Table A)

| # | Objective |
|---|---|
| 1 | Set up, calibrate the bearing (two landmarks of known bearing), and confirm the system is live. |
| 2 | Measure the detection range of the event-camera node against mini and micro rotorcraft approaching below rooftop height along a street. |
| 3 | Measure the bearing accuracy of alarms against the Red Team's flight logs. |
| 4 | Measure the false alarm rate in a live urban background (pedestrians, traffic, birds, trees) with no target flying. |
| 5 | Determine detection of a hovering rotorcraft, where only the rotor flicker distinguishes it. |
| 6 | Characterize detection of fast, manoeuvring FPV drones. |
| 7 | Characterize detection of fixed-wing and VTOL fixed-wing targets (expected weak in cruise; establishes the limit). |
| 8 | Characterize multiple simultaneous targets: separate alarms and bearings for each. |
| 9 | Demonstrate two-node operation: one position from two bearings. |
| 10 | Record operator workload and alert usability throughout. |

Table A has nine rows. Merge objective 10 into 1, or add a row.

---

## 3. Night testing

| | |
|---|---|
| 3.1 Requesting night testing? | Yes |
| 3.2 Why it's essential | Event cameras respond to changes in brightness over about 120 dB of dynamic range. How the rotor signal holds up in city light can't be inferred from daytime tests, because the noise floor and the contrast of the drone against the sky are both different. |
| 3.3 Accept daytime only if night isn't possible? | Yes |

The template says the night evening is "Tuesday, May 11, 2027 (TBC)", but the sandbox is July 26–30. That looks like a leftover from an earlier sandbox; don't comment on it.

---

## 4. Daily schedule

The codes refer to the template's tables:
- **Location:** A rooftop, C mid balcony, D ground.
- **Flight profile:** A above rooftop, in line of sight; B above rooftop, not in line of sight; C below rooftop, in line of sight; D below rooftop, not in line of sight.
- **Manoeuvre:** A hover, B loiter, C toward detector.
- **Target:** A mini rotorcraft, B micro rotorcraft, C mini VTOL fixed-wing, D long-endurance fixed-wing, E FPV, F swarm.

### Day 1: ground level (D), our best case (looking down a street)

| Serial | Start | End | Loc. | Profile | Manoeuvre | Target | Obj. | Comments |
|---|---|---|---|---|---|---|---|---|
| A | 0800 | 0900 | D | — | — | — | 1 | In-briefs, health and safety, unpack |
| B | 0900 | 1000 | D | — | — | — | 1 | Initial preparation: set up, bearing calibration |
| C | 1000 | 1100 | D | — | — | — | 1 | Initial preparation: integration testing, live check |
| D | 1100 | 1200 | D | — | — | — | 1, 4 | Initial preparation: system live with no target, to log false alarms (baseline) |
| E | 1200 | 1300 | D | C | C | A | 2, 3, 10 | Approaches down the street; repeat from several start distances to find range |
| F | 1300 | 1400 | D | C | C | B | 2, 3, 10 | Same, with micro rotorcraft (closest to the drones we trained on) |
| G | 1400 | 1500 | D | C | A | B | 5, 3 | Hover at fixed distances: rotor flicker only |
| H | 1500 | 1600 | D | D | C | A | 2, 10 | Hidden approach: measure when it's first seen as it enters the street |
| I | 1600 | 1700 | — | — | — | — | — | Debriefs, data storage, pack up, site closedown |

### Day 2: mid-level balcony (C), two nodes

| Serial | Start | End | Loc. | Profile | Manoeuvre | Target | Obj. | Comments |
|---|---|---|---|---|---|---|---|---|
| A | 0800 | 0900 | C | — | — | — | 1 | In-briefs, set up both nodes, calibrate |
| B | 0900 | 1000 | C | C | C | A | 2, 3, 9 | Approaches below rooftop; both nodes report |
| C | 1000 | 1100 | C | A | B | A | 3, 9 | Loiter above rooftop: position from two bearings |
| D | 1100 | 1200 | C | A | A | B | 5, 9 | Hover above rooftop |
| E | 1200 | 1300 | C | C | C | E | 6 | FPV |
| F | 1300 | 1400 | C | C | B | C | 7 | VTOL fixed-wing, hover phase then cruise |
| G | 1400 | 1500 | C | A | C | D | 7, 2 | Long-endurance fixed-wing approach |
| H | 1500 | 1600 | C | — | — | — | 4, 10 | No target: false-alarm baseline from the balcony |
| I | 1600 | 1700 | — | — | — | — | — | Debriefs, data storage, pack up, closedown |

### Day 3: rooftop (A), sky-facing

| Serial | Start | End | Loc. | Profile | Manoeuvre | Target | Obj. | Comments |
|---|---|---|---|---|---|---|---|---|
| A | 0800 | 0900 | A | — | — | — | 1 | In-briefs, carry up, set up, calibrate |
| B | 0900 | 1000 | A | A | C | A | 2, 3 | Approaches above rooftop, against the sky |
| C | 1000 | 1100 | A | A | A | B | 5, 3 | Hover against the sky at several distances |
| D | 1100 | 1200 | A | A | C | F | 8, 10 | Several targets |
| E | 1200 | 1300 | A | B | C | A | 2 | Approach from behind a taller building: time from reappearance to alarm |
| F | 1300 | 1400 | — | — | — | — | — | Final pack-up period begins |
| G | 1400 | 1500 | — | — | — | — | — | Pack-up |
| H | 1500 | 1600 | — | — | — | — | — | Pack-up, out-brief |
| I | 1600 | 1700 | — | — | — | — | — | Site cleanup, departure admin (final day) |

Notes for the template:
- The 6069 requires at least half a day of preparation on the morning of Day 1 (serials A–D) and at least half a day of pack-up at the end (Day 3, F–I). Both are PASS/FAIL, so the plan follows them strictly.
- **Logging during every test:** alarm time, bearing and score from our software, matched afterwards against the Red Team's GPS logs. The pass measures are range at first detection, bearing error, and false alarms per hour with no target.
- Micro rotorcraft and FPV are tested on Days 1 and 2 only, which leaves room for the pack-up.
