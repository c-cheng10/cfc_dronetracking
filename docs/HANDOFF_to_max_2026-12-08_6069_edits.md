# Handoff to Max: 6069 edits, December 7 to 8

The 6069 draft has been edited section by section since your `5c969e8`. The edited version is `docs/application/6069_draft_2026-12-06.md` on branch `plan-trl5-2026-12-07`. Please merge that branch into `max` before you touch the draft, so there is one copy. `main` still has the December 7 snapshot and gets re-copied before submission.

Deadline: today, December 8, 2:00 PM EST, submitted from Chris's DIP account. Nothing is submitted from yours.

## What changed, by section

**Header**
- Company name: "Chris Cheng and Max Wen (individual applicants)". Check that both are your full legal names and match the DIP organization form.
- Title still to pick. Options: "Passive event-camera drone detector that confirms propeller timing and reports bearing" (86 characters), or with CoT: "Passive event-camera drone detector: learned propeller-timing check, bearing, CoT output" (88).

**1.1 Alignment (pass/fail)**
- Rewritten in Chris's wording and cut to fit: the first version stopped mid-sentence in Acrobat at about 2,470 characters. The GRU-shape, blade-pass, GPS and FRED-split sentences were cut (1.5 and 2.1.6 keep them).
- It ends on range as the main limitation, its cause (pixels on target with the 8 mm lens) and the fix (a 16 mm lens or a 1280 × 720 sensor), with "We have not yet tested either."

**1.1 Planned configuration changes** (box is about 800 characters)
- New: "We will most likely replace the camera with a 1280 × 720 event camera, the type that recorded our training data". With the 8 mm lens that is 3 times the pixels on a target, over 42° instead of 62°.
- Firm: (a) fine-tune both networks on our own recordings, (b) per-site threshold from a minute of empty scene.
- Conditional ("adopted only if each beats today's pipeline"): sequential alarm per track, a GRU that updates as events arrive, several drones tracked at once.
- Removed from the conditional list because they are done: CoT (your iTAK test) and boxes that follow fast drones (your box-lag fix).

**1.2 Defeat:** "Not applicable", plus: it emits no radio, so it cannot interfere with a defeat system, and the operator passes directions to whoever is authorized to respond. No jamming, ever: it would contradict "passive".

**1.4 Operator functionality**
- Rewritten to fit (about 1,230 of roughly 1,250 characters).
- New CoT paragraph: detections go to a TAK map as Cursor on Target (tested with iTAK on December 7); at the sandbox it connects by Ethernet cable; more C2 integration later, such as SAPIENT.
- Still needs your timed training figure (N minutes), or delete that sentence.

**1.5 TRL** (tick TRL 4b)
- Rewritten to fit (about 1,210 characters).
- The December 6 GPS result now says: 91% within 15°, which at 4 to 8 m is only 1 to 2 m, about the drone's own GPS accuracy; the camera resolves 0.11° per pixel. This states geometry, not a measured cause. If you can, plot bearing error against range from `runs/live/20261206-143551.csv` and the DJI log (offset 44.3 s): if the error in degrees falls with range, GPS is the cause and we can say so.
- The TRL 5 plan now says "most likely the 1280 × 720 camera". The 25 m target holds on either camera (about 6 pixels today, about 19 on the new one).
- Cut to fit: "none in 41 s before takeoff", reason (3), and your [MAX: confirm] on unseen sites. Please confirm the sites really will be unseen.

**2.1.1 Types:** Designed: rotary, RF controlled, RF silent, high speed, fibre optic. Tested: rotary and RF controlled only (FPV racers at 10% and 24% is not "successfully"). Fixed wing unticked. Improvements in Chris's wording: fine-tune, and plan to improve the detection rate on faster drones.

**2.1.2 Conditions:** daylight only. Tested "multiple times, most recently on December 1, 5 and 6". The hover sentence is kept but framed as near-sunset light. New last sentence: for night and fog, pair the camera with a sensor that does not need light, such as a microphone array (five-year plan, 4.2). Acoustics is not a sandbox commitment.

**2.1.3 Range:** Tested "0 - 99 m" (our drone, repeatedly). Added: a Phantom 4 at 100 ft would be in range only while within about 15 m. Improvements lead with the likely camera.

**2.1.4 and 2.1.5 Arcs:** Tested now ticked ("45 - 89" and "30 - 59"): Chris says detection was tested across the whole frame, edges and top to bottom. Improvements warn that the 1280 × 720 sensor with our 8 mm lens narrows the field to about 42° × 25° (a 6 mm lens gives about 55° × 33°).

**2.1.6 Class:** birds are stated as untested, with the reason we expect to separate them (propellers at hundreds of hertz, wings under about 20 Hz) and that our recordings will include birds. FRED has no birds.

**2.1.7 Identify:** not included; rotor frequency (270 to 345 Hz on our Mini 4K, up to 980 Hz for FRED's FPV racers) is the route, class first in the five-year plan.

**2.1.8 and 3.1.5 Swarms:** conditional commitment: "We will bring multi-drone tracking … if by March 10, 2027 it meets our TRL 5 false-alarm limit on our own recordings and has been tested with two drones in view at once." Ticks stay "does not include". This needs a second drone and pilot before March; if we can't get them, both go back to a plan.

**2.1.10 and 3.1.6 Speed:** your December 6 sport-mode flight (up to 12 m/s) and the box-lag fix (tracks restarted 48 times instead of 109) are in.

**2.1.12 Response, 2.1.13 Mesh, 2.1.14 Blade-pass:** wording; 2.1.13 adds that CoT lets several nodes report to one TAK map, and that the old camera could become a second node after the upgrade.

**3.1.1 C2** (from your iTAK test)
- 3.1.1.1: middle option, "some basic external C2 integration", 50 points.
- 3.1.1.2: tick Cursor on Target, 20 points. The substantiation says the test ran over home Wi-Fi (broadcast; multicast never arrived) and that iTAK did not clear icons.
- Improvements: commit to icons clearing and a live test over a cable; SAPIENT as a plan.

**4.1 Growth:** (1) now starts from the sandbox configuration (25 m to about 50 m with a 16 mm lens on the new camera), because the camera itself would no longer be growth. (4) is now SAPIENT, since CoT is done.

**6.2 C2 demonstration:** now "Yes", with what we would show, the equipment we bring, and "nothing needed from Canada".

## What only you can supply, today

1. **Retest CoT over a cable** if at all possible (WinTAK on a second laptop, Ethernet cable, about 15 minutes). Then the Wi-Fi sentence in 3.1.1.2 can go.
2. **2.1.10:** did the detector confirm the drone during the fast sport-mode passes? If not, delete that bracket's sentence.
3. **1.4 and 3.1.4:** time a first-time setup and pack-up, or delete those sentences.
4. **2.1.2:** were the December 1 flights outdoors? If not, say December 5 and 6 only.
5. **Mount:** the draft says "photo tripod" in 1.1, 1.4, 3.1.4 and the photo. If the camera is on something else, tell Chris so they all match.
6. **7.x and 8.x:** citizen or permanent resident for each of us; the Named Research Organizations check (likely "None").
7. **Under 18:** IDEaS has not answered your December 7 questions. Submit on time anyway and note in the 6069 that both applicants are under 18.
8. **Video script** (`docs/PLAN_trl_video_2026-12-07.md`): where it says "within 15 degrees", add "about a metre or two at that range, the accuracy of the drone's GPS", so it matches 1.5.

## Still to do in the draft

Section 3.2 onward has not been re-edited yet. Every box length is an estimate from the form's layout (calibrated on 1.1's cut-off), so check each one in Acrobat while typing.
