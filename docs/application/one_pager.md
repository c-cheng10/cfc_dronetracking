# Company and Solution Overview (one-pager), draft for slide 5

Draft of December 6, 2026. Paste each field into slide 5 of `templates/Company and Solution Overview - CUAS 2027.pptx` (slide 6 is the French version). Calibri 10 throughout, as the template sets it. Don't change the layout or font; box heights may change, but all three areas (company, solution, photos) must be used. No video or animation. Submit as .pptx, one per application.

Anything in [MAX: ...] is yours to fill or confirm. Every number below comes from `docs/RESULTS_ours_2026-12-05.md`, `docs/LIVE_DEMO_RESULTS_2026-11-30.md`, `docs/FINDINGS.md` or `runs/demo/pair_table.txt`, except the December 6 figures (105 of 116 within 15°, nothing past about 13 m), which are taken from the 6069 draft (1.5). [MAX: no results document for December 6 exists yet; only the run files (`runs/demo/replay1206_live.json`, `runs/demo/20261206-201130.csv`). Write one up, or cite the run, before submitting.]

## Header box (purple, top left)

- **Company:** [MAX: team name, or "Max Wen and Chris Cheng (individual applicants)". We are applying as individuals, not a company.]
- **Solution:** [MAX: solution name]: passive event-camera drone detection [MAX: or use the 6069 draft's title, "Passive event-camera drone detector with a learned event-timing check", so the two match]
- **Province/Country:** [MAX: province], Canada
- **Website:** [MAX: website, or the GitHub repository if you make it public. The remote is github.com/c-cheng10/cfc_dronetracking; check whether it is public before listing it.]

## Company Description

[MAX: team name] is a team of two high-school students, Max Wen and Chris Cheng, applying as individuals from [MAX: city, province]. [MAX: confirm you want "high-school students" printed in the compendium.] We started in [MAX: month, year] to find out whether a neuromorphic event camera, a sensor that reports brightness changes at each pixel with microsecond timing instead of whole frames, can pick out small drones in a city, and to build a passive drone sensor that pairs one with compact neural networks running on a laptop. We built the software in Python: the detection pipeline, the training code, a labelling tool and the operator display. We test it on our own recordings of a DJI Mini 4K, each flight synced to its DJI flight log. All research, software and integration are done in Canada. [MAX: confirm this sentence; see "For Chris" item 8.]

(About 140 words with the bracketed fields, about 110 without. The template example uses about 100.)

## Solution Description

[MAX: solution name] is a passive optical drone detector. A SilkyEvCam VGA event camera (640x480 pixels) with an 8 mm lens sits on a tripod and feeds a laptop. Because the camera reports only change, static buildings produce almost no events. Every 0.25 s, a convolutional neural network (CNN) proposes the most likely drone box in the last 0.5 s of events, and a small recurrent network (a GRU) scores the timing of the events inside it. An alarm is confirmed when 3 of the last 4 windows agree. A second check measures the rotor blade-pass frequency in the box and logs it; it does not raise alarms yet. The display boxes the target and gives its azimuth and elevation from the camera's pointing direction. The detector needs no GPS or network connection, and it does not rely on the drone's radio link, so it should detect radio-silent and fibre-optic-controlled drones the same way; we have not tested this. The models were trained on the public FRED dataset (Magrini et al., ACM MM 2025), which covers five drone types. On 15 FRED validation recordings held out from training, the system confirms 51% of drone windows at 3.26 confirmed false alarms per minute. On our own recordings (December 5, 2026), the CNN boxed our drone in 73% of the windows where it showed in the events, and the GRU separated it from background recorded at another site at an AUC of 0.91 (1.0 is perfect separation, 0.5 is chance). In a live daylight test on December 6, 2026, at 4 to 8 m, 105 of 116 confirmations pointed within 15° of the drone's GPS position. Range is the main limit: in late-afternoon light on December 5 the camera recorded a moving drone out to about 10 to 15 m, and a hovering one mostly only within about 2 m, and nothing beyond about 13 m was tested on December 6. All testing so far is in daylight. We assess the system at TRL 4 and plan to reach TRL 5 before March 10, 2027.

(About 340 words. The template example uses about 165, so the two boxes together run about 180 words over the example; check the fit on the slide. If it overflows the slide, cut in this order: the AUC explanation in brackets, the blade-pass sentence, the "static buildings" sentence, "All testing so far is in daylight". Keep the December 6 sentence and the range sentence together: the 105 of 116 figure is only fair alongside "nothing beyond about 13 m". Keep the radio-silent sentence; it is the main argument for an optical sensor in a counter-UAS sandbox.)

## Photo area

At least one photograph is required. Captions are encouraged. Suggested:

1. [MAX: photograph of the camera and lens on its tripod with the laptop, at a test site, set up and ready to operate.]
   Caption: "SilkyEvCam VGA event camera with an 8 mm lens on a tripod, ready to operate, connected to the laptop that runs detection. [MAX: place, date]."
2. [MAX: screenshot of the operator display with the red DRONE box and bearing on our own recording, for example a frame from December 5 run `20261205-161704` or a December 6 run.]
   Caption: "Operator display replaying our recording of [MAX: date]: the event camera's output with a confirmed drone boxed and its direction shown."
   Write "live" in the caption only if the screenshot was taken while the camera was recording; a replayed `.raw` is not live operation.
   If you use `runs/demo/train224_live.png` instead, it is FRED footage, not ours. Caption it as such and add "FRED dataset, Magrini et al., ACM MM 2025, Apache 2.0".

## Before submitting

- [ ] Fill every [MAX: ...] field and delete the bracketed notes.
- [ ] Check that slide 5 fits on one page at Calibri 10.
- [ ] Insert at least one photograph; no video, no animation.
- [ ] Open question: should slides 1 to 4 and 6 (instructions, example, French version) be deleted from the file before submitting? The instructions don't say. [MAX: decide, or ask IDEaS.]
- [ ] Save as .pptx, not PDF. The guide also asks for it to be emailed to IDEaSSandboxes-environnementsprotegesIDEeS@forces.gc.ca. Nothing has been sent.

## Merged from Chris's November 29 draft (`one_pager.pptx`)

Chris's file is a one-slide rebuild, not the IDEaS template, so paste the text above into slide 5 of the template instead. His file is left unchanged. Taken from it:

- "Neuromorphic" and "microsecond timing" in the event-camera definition.
- His aim sentence ("passive ... sensors ... combining neuromorphic event cameras with compact neural networks that run on a laptop"), without "low-cost" and "edge computer" (item 7 below).
- "All research, software and integration are done in Canada", pending confirmation (item 8).
- His radio-silent argument ("no GPS or network needed, and it detects fibre-optic and RF-silent drones the same way"), reworded as untested (item 9).
- "Buildings ... don't produce" the signal, narrowed to static buildings (item 10).
- "Ready to operate" in the tripod photo.
- "Five drone types" for the public dataset (FRED covers five; `docs/FINDINGS.md`).

Cut to make room: the blade-pass band "(270 to 345 Hz for our DJI Mini 4K)" from the solution text. It stays in `docs/RESULTS_ours_2026-12-05.md`.

Also corrected since the first December 6 draft:

- "We wrote the software ourselves": now "We built the software". The repo docs credit Claude Code as a co-author of much of the code. [MAX: decide whether to say so; nothing in the template asks.]
- "Boxed our drone in 73% of drone windows": the 536 windows are only those where the drone showed in the events (`docs/RESULTS_ours_2026-12-05.md`), and the AUC of 0.91 uses December 4's run 2 background, recorded at another site. The text now says both. At the threshold that gives 1 false alarm per minute on run 2, run 4's own background gave 5.7 per minute, so no false-alarm rate on our camera is quoted.
- The photo caption said "Live operator view". A screenshot from a replayed recording is not live operation; the caption now says "replaying".
- The bearing assumes 15 µm pixels. The Century Arks datasheet confirms the 15 µm pitch, so the bearings stand.

## For Chris: decisions to confirm

1. **Two camera nodes.** You wrote: "Nodes set up on a tripod in about 10 minutes, and two nodes give a position." We have one camera, which gives a bearing only, so the slide describes one node. The one-pager has no plan box; two-node positioning belongs in the plan fields of the 6069 draft (`6069_draft_2026-12-06.md`), which already describes a second node as not built. Confirm you want to commit to it there.
2. **Set-up time.** "About 10 minutes" has no measurement in the repo, so it was removed. If you have timed a set-up, send the time and the date and it goes back in.
3. **Privacy.** You wrote: "It stores no colour or full images, only alarm records, which protects bystanders' privacy." Every live run now writes the raw events and an annotated video (`runs/live/<stamp>.raw`, `.mp4`), so the sentence was removed. If you want a mode that keeps only alarm records, that is a code change to make before we claim it.
4. **Rotor flicker as the cue.** You wrote: "[it] detects drones by the optical flicker of their spinning rotors." On December 5 the blade-pass peak showed at the box in only 8.4% of drone windows; the body's motion carries most of the signal. The slide now says the blade check is logged and does not raise alarms, as in the 6069 (1.1, 2.1.14).
5. **Pipeline and score.** You wrote "every 0.25 s our software finds regions where activity stands out", a GRU of "about 4,900 parameters", and "an AUC of 0.979". The live pipeline now uses a CNN box proposal and a GRU, and the headline figure is 51% of drone windows confirmed at 3.26 voted false alarms per minute on FRED validation (`runs/demo/pair_table.txt`, live/native). The 6069 draft states about 4,900 parameters (1.1, 4.3), and `docs/RESULTS_SUMMARY.md` gives the same figure, so it can go back in if there is room.
6. **Company status.** You wrote: "a two-person Canadian start-up founded by student engineers". We apply as individuals, and we are high-school students. Citizenship isn't recorded in the repo, so "Canadian" is not claimed.
7. **"Low-cost" and "edge computer".** No cost figure is in the repo, and the detector has only run on a laptop (the CNN on its GPU). Both were removed. Send a parts cost, or a test on an edge board, to restore them.
8. **"All research, software and integration are done in Canada."** Kept, as your statement. Confirm it is accurate.
9. **No emissions.** You wrote: "no RF, no emissions, no GPS or network needed". The slide says only "needs no GPS or network connection". The 6069 (6.6) commits to switching the laptop's Wi-Fi and Bluetooth off during tests; that is a test-day setting, not a property of the detector, so it stays off the slide. The fibre-optic and radio-silent claim is kept with "we have not tested this".
10. **Background clutter.** You wrote that a rotor's pulse is one "buildings, clouds and traffic don't produce". Traffic and moving clouds do produce events, and the December 5 background tests (5.7 false alarms per minute on run 4's own background) show clutter matters, so only static buildings are mentioned.
