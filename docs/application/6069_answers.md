# DND 6069 answers: draft for the CUAS 2027 (Urban) Sandbox

Draft, November 27, 2026. Copy each answer into the form in Adobe Acrobat Reader. The form is an XFA form, so it won't work in a browser or in Preview.

How to read this:
- **[FILL]** is something only you know: names, company, lens, dates.
- **[ONLY IF DONE]** is a claim that's true only once the live camera test has happened. Delete it if it hasn't.
- Every number comes from `docs/FINDINGS.md` in the `cfc_dronetracking` repo. Don't round them up. You sign an attestation that the form is true for the configuration you'll bring.
- The form gives no character limits, only the visible box, and says to be concise. Each answer here is sized to fit. If a box overflows in Acrobat, cut the last sentence first.

---

## Cover

- **Company name:** [FILL]. The form asks for a company. Check that an unincorporated two-person team is accepted (see [[(C) 00 README - Checklist and Blockers]], blocker 4).
- **Solution title:** `[FILL product name]: passive event-camera drone detection by rotor signature`
- **Application number:** 1 of 1.

---

## Section 1: Overview and TRL (all PASS/FAIL)

### 1.1 Alignment with the Detect challenge

> Our solution is a passive optical drone detector built on an event camera. An event camera doesn't take frames. Each pixel independently reports a brightness change with a microsecond timestamp, so a spinning rotor shows up as a fast, regular pulse of events that clouds, buildings and most birds don't produce.
>
> Components: (1) a 640 × 480 event camera (CenturyArks SilkyEvCam VGA) with a [FILL] mm lens on a tripod; (2) a laptop running our detection software; (3) the operator display.
>
> How it works: every 0.25 s the software looks at the last 0.5 s of events. A finder marks the small regions where activity stands out from the background. For each region, a small recurrent neural network (about 4,900 parameters) reads the timing between bursts of events and scores whether it carries a rotor's rhythm. An alarm is raised when 3 of the last 4 windows agree. The display marks the target on the camera view and gives its bearing (azimuth and elevation from the calibrated lens), with an audible alert.
>
> This meets both Detect requirements: detection is automatic and needs no operator input, and every alarm carries a direction to the UAS. Our models were trained and validated on 37 recordings from a public event-camera drone dataset covering five drone types (DJI Mini 2, DJI Mini 3, DJI Tello and two FPV racers).

**Major configuration changes planned before the sandbox?** Yes:

> We will keep the same sensor type and the same software pipeline, and improve: (a) retraining on our own recordings from this camera, including urban backgrounds and birds; (b) a second camera node so two bearings give a position; (c) Cursor-on-Target output for external C2.

### 1.2 Defeat (information only)

> Detection only. No defeat capability.

### 1.4 Operator functionality

> One operator sets up a tripod-mounted camera, connects it to a laptop by USB, and points it down the approach to be watched (a street, a gap between buildings, or open sky from a rooftop). Calibration takes a few minutes: the operator clicks two landmarks of known bearing in the camera view. After that the system runs unattended. When it confirms a drone it raises an audible alert and shows the target's position on the live view and its bearing in degrees. The operator only watches the screen and reports the bearing. No special training is needed beyond 15 minutes of familiarization. The system is passive (no emissions), needs no network, and runs on battery or mains power.

### 1.5 TRL

**Box to tick:** TRL 4, with a reasonable plan to complete TRL 5 by March 10, 2027 (provisional pass). Tick this only if the live test below has happened by submission. Without it you're at TRL 3, which is a FAIL. See README, blocker 1.

**Substantiation:**

> **Laboratory validation (November 2026).** We trained and validated the detector on FRED, a public event-camera dataset of five drone types: 22 training recordings and 15 validation recordings never seen in training, scored over 5 independent training runs. On validation, the recurrent network separates drone regions from busy background regions with an AUC of 0.979. On windows where drone and background had the same number of events, so counting events alone can't separate them, it still scores 0.972, which shows it is using the rotor's timing. With the full pipeline (finder, then network, then the 3-of-4 vote), 54% of drone windows were confirmed, with 6.4 false detections per minute of camera time. The finder is the main limit, and improving it is the first work item below.
>
> **Integration (proof of concept).** [ONLY IF DONE] On [DATE], at [PLACE], the complete system (SilkyEvCam, lens, laptop, live software) detected our DJI Mini 4K at [DISTANCE] m and displayed its bearing in real time. This is shown in our video.
>
> **Plan to complete TRL 5 by March 10, 2027.**
> - Dec–Jan: record our own dataset with this camera (hover at 20 and 50 m, passes at 5, 10 and 16 m/s, urban backgrounds, birds) and retrain.
> - Jan–Feb: move the pipeline to a compact edge computer, measure latency, and add a second node.
> - Feb–Mar 10: field validation in a downtown setting.
>
> Pass criteria, fixed in advance: detection range against a Mini-class drone, bearing error, and false alarms per hour.
>
> We expect to meet the plan because the software already runs on recorded data faster than real time (0.04 s of compute per second of data), and the remaining work is data collection and engineering, not new research.

**Photo:** see [[(C) 00 README - Checklist and Blockers]] (16:9 JPEG under 15 MB, ready-to-operate setup, with a person or tape measure in frame).

**Video:** see the README shot list (3 minutes maximum, real and unedited, 1080p MP4 or MOV, operator in frame).

---

## Section 2.1: Detect characteristics (descriptive, not scored)

For each item, the "designed" and "tested" boxes are listed separately. Don't tick a "tested" box that isn't backed by a recording.

### 2.1.1 Types of drones detected
- **Designed:** Rotary drone; RF controlled; RF silent; Tethered fibre optic drones; High speed maneuvering drones.
- **Tested:** Rotary drone (on the public dataset; on our own camera [ONLY IF DONE]).

> Detection relies on the optical flicker of spinning rotors, not on the radio link, so it works the same on RF-controlled, RF-silent and fibre-optic drones. It was tested on five rotary types (DJI Mini 2, DJI Mini 3, DJI Tello, and Betafpv and DarwinFPV FPV drones). The event camera has microsecond timing and no motion blur, which is why it is designed for fast FPV drones. Its weakest validation types are the Tello (AUC 0.844) and one FPV (0.898). Fixed-wing aircraft without a visible propeller are not covered by the rotor signature.

### 2.1.2 Operating conditions
- **Designed:** Daytime; Nighttime.
- **Tested:** Daytime.

> Event cameras have about 120 dB of dynamic range, so the same rotor signal survives bright sky, shadow and low light. Night use depends on some ambient light from the city or the drone's own lights, and is not yet tested. Rain, fog, snow and cloud block an optical sensor and are not claimed.

### 2.1.3 Detection range (Phantom 4 class, approaching at 50 km/h, 100 ft)
- **Designed:** 100–199 m [FILL to match your lens; see the table below].
- **Tested:** 0–99 m [ONLY IF DONE], otherwise "Not yet tested".

> The range depends on how many pixels the drone covers. A Phantom 4 is about 0.35 m across, and this camera has 15 µm pixels [verify against the datasheet]. That gives about 3.7 pixels across at 100 m with a 16 mm lens, and about 2.9 pixels at 200 m with a 25 mm lens. The rotor flicker is detectable at a few pixels because it is a timing signal, not a shape.

| Lens | Horizontal field of view | Pixels across a 0.35 m drone at 100 m | At 200 m |
|---|---:|---:|---:|
| 8 mm | 62° | 1.9 | 0.9 |
| 16 mm | 33° | 3.7 | 1.9 |
| 25 mm | 22° | 5.8 | 2.9 |
| 50 mm | 11° | 11.7 | 5.8 |

Sensor width is 640 × 15 µm = 9.6 mm. Pick the row for the lens you actually have, and claim range only where the drone covers at least about 3 pixels.

### 2.1.4 Horizontal arc
**[FILL from the table, e.g. 0–44° for a 16 mm lens.]**

> (i) Staring sensor, no scanning: the whole field of view is watched continuously. (ii) Updated every 0.25 s. (iii) At ground level pointed down a street, buildings limit the view to the street corridor, which is where a below-rooftop drone must fly. On a rooftop, one node covers one sector of sky; full coverage needs several nodes.

### 2.1.5 Vertical arc
**0–29°** (with a 16 mm lens the vertical field is 25°).

> Same staring sensor; the vertical field of view is lens-dependent. Updated every 0.25 s.

### 2.1.6 Recognize class
**No.**

> The current model separates rotor-driven targets from background clutter. It does not label the class (micro, mini, larger). The rotor signature does reject most non-rotor movers such as vehicles and pedestrians, which reduces nuisance alarms, but birds have not been tested yet.

### 2.1.7 Identify
**No.**

### 2.1.8 Swarms
**Yes, but it cannot discriminate UAS within the swarm.** Tick "concept does not include" instead if you'd rather not claim this.

> The finder proposes several regions per window and each is scored independently, so separate drones in different parts of the image raise separate alarms. There is no multi-target tracker yet, so tracks are not maintained through crossings.

### 2.1.9 Friend/foe
**No.**

### 2.1.10 High-speed targets (Phantom 4 at 100 m, flying across the view)
- **Designed:** 51–100 km/h.
- **Tested:** Not yet tested.

> Event pixels respond in microseconds, so a fast target leaves no motion blur. The limit is the 0.5 s window: at 100 km/h a target crosses about 14 m (about 8° at 100 m) per window. The finder already uses one-cell regions every 0.25 s, so it follows that motion.

FPV: the dataset includes two FPV types. Speed is not measured.

### 2.1.11 Locate the ground control station
**No.** Passive optical; no RF sensing.

### 2.1.12 Response time (pop-up at 300 m, approaching at 50 km/h)
**10–20 seconds** (if the designed range is 100–199 m).

> Once the drone is within detection range, confirmation takes a median 0.75 s (3 of 4 windows of 0.5 s every 0.25 s) and the display is immediate. From 300 m, a drone at 50 km/h (13.9 m/s) takes about 7 to 14 s to come within 100–200 m. The total is about 8 to 15 s, dominated by range, not processing.

If you claim a longer range with a long lens, recompute: (300 − range) / 13.9 + 1 s.

### 2.1.13 Mesh network
> Each node is a camera plus a small computer. Nodes are independent and need no network to detect. For the sandbox we propose one node at ground level looking down the approach street and one on a high balcony or rooftop looking at sky. Each sends its alarms and bearings to the operator laptop over a wired or local network, and two bearings on the same target give a position. There's no RF requirement: a cable or the venue's network is enough.

### 2.1.14 Additional innovative characteristics
> Privacy by design: an event camera records only brightness changes, not colour images, and our software keeps only the small regions it scores, so no recognizable imagery of bystanders is stored. The detector is also tiny (about 4,900 parameters), which makes low-power edge deployment and fast retraining for new drone types practical.

---

## Section 3: Outcomes and scenarios (80% of the score; 3.2 alone is 64%)

### 3.1.1 C2 integration
- **Level:** "does not include any significant external C2 integration" (0 points). This is honest today.
- **Protocols:** none implemented.

> Not implemented today. Alarms are produced as structured data (time, bearing, confidence), so a Cursor-on-Target output is a small step.

Quick win: if Cursor-on-Target (CoT) output is actually implemented and tested before Dec 1 (it's one small script that sends CoT XML over UDP, which can be checked with free TAK software), tick CoT for 20 of the 100 points on 3.1.1.2. The whole criterion is worth 3.2% of the total, so only do it if everything else is done.

**Improvements committed for the sandbox:** "Cursor-on-Target output of each alarm (bearing, time, confidence; position when two nodes agree), demonstrated to a TAK client."

### 3.1.2 Cluttered EM environment (aim for "extreme effect")
> The system is fully passive and optical: it emits nothing, receives no RF, and needs no GPS, timing signal or external network. Detection runs locally on each node, so jamming, spoofing or loss of communications has no effect on detection. With communications severed, each node keeps detecting and alerting locally. Only the sharing of alarms to the operator or C2 is lost, and that link can be a cable.

### 3.1.3 Safety in public
> No emissions of any kind: no RF, laser, acoustic or radiated energy. The only hazards are physical and ordinary: a tripod (sandbagged and set back from edges) and a cable (taped). It is safe at any distance from bystanders and suitable for a crowded city centre.

### 3.1.4 Rapid deployment
> After arrival: unpack tripod, camera and laptop, mount and connect them, aim, and do a two-landmark bearing calibration. About 10 minutes for one node.
>
> Relocation: pack up in about 5 minutes, drive 10 minutes, and set up again in about 10 minutes. About 25 minutes in total.
>
> One person can carry a node; no vehicle mounting is needed.

[FILL: time yourselves once and use the real numbers.]

### 3.1.5 Swarms
> Several targets in different parts of the image are proposed and scored independently, so each raises its own alarm with its own bearing. Multi-target tracking across nodes is planned (see Section 4).

### 3.1.6 High-speed manoeuvring drones
> Microsecond pixels mean no motion blur and no frame-rate limit. Our validation set includes two FPV types. A new decision is made every 0.25 s.

### 3.1.7 Tethered fibre-optic UAS
> The detection signal is the rotor's optical flicker, which is the same whether the drone is controlled by radio or by fibre. A fibre-optic drone is detected exactly like any other rotary drone, where RF detectors see nothing. The tether itself is not detected.

### 3.1.8 Within line of sight, below rooftop
> This is the system's best case. A node at ground or balcony level looks straight down the approach street. The street walls hide most of the sky, which leaves a narrow corridor where a moving rotor stands out clearly. A narrow lens gives long range down the corridor.

### 3.1.9 Not within line of sight
> One node cannot see around buildings. Coverage comes from placement: one node per approach street, so a drone hidden behind buildings is seen when it enters any street or crosses open sky. A drone that never enters any node's line of sight is not detected. This is the main gap the acoustic cueing in our five-year plan addresses.

### 3.2.1 Urban area defence (4 × 4 blocks)
> **Use:** staring camera nodes at the perimeter intersections, each looking outward down one approach street (below-rooftop approaches), plus nodes on two or three of the tallest rooftops looking outward and upward (above-rooftop approaches). Inside the perimeter, nodes at interior intersections look along the streets, so a penetrating drone is seen again. Bearings from two nodes give a position.
>
> **Systems:** about 16 street nodes (the streets entering a 4 × 4 block square) plus 4 rooftop nodes, about 20 in all. Each node is one camera and an edge computer.
>
> **Operators:** one operator watches all alarms on one map display; one technician handles setup and relocation.
>
> **Limits:** optical line of sight only; a drone hiding behind buildings is detected when it re-enters a street or open sky.

### 3.2.2 Urban point defence (VIP outdoors)
> **Use:** nodes ring the venue: one looking down each street that opens onto it, and two on adjacent rooftops covering the sky above. Every alarm sounds immediately on the protection unit's display and on a phone or radio-linked tablet, with the bearing of the threat. Media drones are expected, so the bearing and time let the team match each alarm against registered media flights. Because the sensor is passive, it doesn't interfere with the media's or the security team's radios.
>
> **Systems:** about 6 to 8 nodes for a typical downtown venue.
>
> **Operators:** one, who passes alerts to the protection detail.

---

## Section 4: Growth potential (15%)

### 4.1 Two years
> - Edge nodes: each camera paired with a small, low-power computer, battery powered, in a weatherproof housing.
> - Our own urban training set, including birds, which cuts false alarms.
> - Multi-node fusion: bearings from two or more nodes give a position and a track.
> - Cursor-on-Target output into TAK.
> - A higher-resolution sensor (1280 × 720 is already commercial), which roughly doubles detection range at the same field of view.
>
> **Measurable:** range against a Mini-class drone, false alarms per hour, and position error. Basis: all components exist today; the work is integration and data.

### 4.2 Five years
> - Acoustic cueing: a ring of cheap microphones hears a drone in every direction, including behind buildings, and points a pan-tilt camera at it. The camera then confirms it optically and gives a precise bearing. This closes the non-line-of-sight gap.
> - Classification of drone type from rotor frequency and its harmonics.
> - City-scale meshes of low-cost nodes.
>
> **Basis:** published work already shows event cameras measuring rotor frequency, and acoustic drone detection is fielded today.

### 4.3 Ten years
> - Neuromorphic processors running the detector at milliwatts, so nodes can be fixed permanently in streetlights or buildings like CCTV, but without recording images.
> - A citywide passive drone-awareness layer feeding police and defence C2.
>
> **Basis:** neuromorphic chips and event sensors are already in commercial production, and our model is about 4,900 parameters, small enough for them.

---

## Section 5: Human factors (5%)

**Box to tick:** B. Analysis not yet done, but will occur before commercialization (100 points).

> The current prototype has a laptop operator station and a tripod node. Before commercialization we will run a GBA+ human factors review with operators of different genders, body sizes and abilities, covering:
> - node weight and carry method;
> - tripod and mounting heights;
> - display text size, contrast and colour-blind-safe alert colours;
> - audible plus visual alerts, for hearing-impaired users;
> - one-hand operation.
>
> The current design is already light (one person carries a node), has a single-screen interface, and needs no strength or special training to deploy.

Don't tick C. It's also worth 100 points, but it claims the analysis is already done, which isn't true.

---

## Section 6: Test plan, hazards and limitations (PASS/FAIL)

- **6.1:** the test plan is attached; see [[(C) 02 Test Plan]].
- **6.2 C2 demo:** "No" unless CoT is built. If it is: "Yes. Cursor-on-Target alarms to a TAK client on our laptop; we bring all equipment."
- **6.3:** A. The sandbox as described is sufficient.
- **6.4:** "My solution does not include the operation of any airborne drones."
- **6.5:** "No. My solution does not use GPS jamming."
- **6.6:** "No. My solution does not emit / receive any RF energy." This means no DND 552. Run nodes over cable or a hotspot that's switched off. If you plan to use Wi-Fi between nodes, tick Yes and do the 552.

### 6.7 Safety distances
> **Hazard:** none from emissions. The system is passive and emits no RF, laser, acoustic or ionizing energy, so Health Canada Safety Code 6 does not apply.
>
> **Physical hazards:** tripod tip-over and cable trip. Mitigations: sandbagged tripod, set back from balcony edges and secured to the railing or anchor, and cables taped down.
>
> **Distances:** horizontal 0 m, vertical above 0 m, vertical below 0 m from emissions. Physical: keep 1 m clear around the tripod on balconies.

### 6.8 Privacy
> The sensor is an event camera: it records only per-pixel changes in brightness, not colour or full images, at 640 × 480. Our software analyzes only the small regions where activity stands out and stores only alarm records (time, bearing, score) plus the event data inside those regions. No continuous image of the street is stored.
>
> Mitigations:
> - (a) The node is aimed along the street, above head height where possible.
> - (b) Raw full-sensor recording is off during the sandbox unless the organizers approve it for evaluation.
> - (c) Any stored data is deleted on request.
> - (d) Static masks can block windows of occupied buildings in software.

### 6.9 Other hazards
> No.

---

## Section 7: Benefits to Canada

**Box to tick:** [FILL: 51–75% looks right. The R&D and all software are Canadian; the camera is Japanese and the laptop imported.]

> All research, software and system integration were done in [FILL province], Canada, by two Canadian student founders. The intellectual property (the detection pipeline and trained models) is Canadian-owned. Imported parts are commercial: the event camera (Japan) and computing hardware.
>
> **Benefits:** a low-cost, passive, privacy-preserving drone sensor that Canadian police and the CAF could deploy without spectrum licensing. The project is youth-led, training two young engineers in counter-UAS and neuromorphic sensing.

---

## Section 8: Supplemental

- **8.1:** Three days.
- **8.2 Controlled goods:** No. [Verify that the camera isn't on the Controlled Goods List; it's a commercial sensor.]
- **8.3–8.7:** Yes to all observers. More exposure is good for you.

---

## Section 9: Terms (tick each)

Read each one, especially:
- **9.9 Insurance:** you must buy liability insurance and send the certificate 2 weeks before the sandbox.
- **9.10 Liability.**
- **Task list:** a Canadian business licence and bank account "may be required" to get paid.

Choices:
- **9.3 Prior demos to RCMP/DND/CAF:** No.
- **9.16 Named Research Organizations:** confirm that neither of you has links to any organization on the list at science.gc.ca. If none: "No affiliations."

## Section 10: Authorizing officer

[FILL name, email, phone, date.] The person who signs must be able to sign a legal agreement. If either of you is under 18, see [[(C) 00 README - Checklist and Blockers]], blocker 4.
