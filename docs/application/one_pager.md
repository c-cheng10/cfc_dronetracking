# Company and Solution Overview (one-pager), draft for slide 5

Draft of December 6, 2026. Paste each field into slide 5 of `templates/Company and Solution Overview - CUAS 2027.pptx` (slide 6 is the French version). Calibri 10 throughout, as the template sets it. Don't change the layout or font; box heights may change, but all three areas (company, solution, photos) must be used. No video or animation. Submit as .pptx, one per application.

Anything in [MAX: ...] is yours to fill or confirm. Every number below comes from `docs/RESULTS_ours_2026-12-05.md`, `docs/LIVE_DEMO_RESULTS_2026-11-30.md` or `runs/demo/pair_table.txt`.

## Header box (purple, top left)

- **Company:** [MAX: team name, or "Max Wen and Chris Cheng (individual applicants)". We are applying as individuals, not a company.]
- **Solution:** [MAX: solution name]: passive event-camera drone detection
- **Province/Country:** [MAX: province], Canada
- **Website:** [MAX: website, or the GitHub repository if you make it public. The remote is github.com/c-cheng10/cfc_dronetracking; check whether it is public before listing it.]

## Company Description

[MAX: team name] is a team of two high-school students, Max Wen and Chris Cheng, applying as individuals from [MAX: city, province]. [MAX: confirm you want "high-school students" printed in the compendium.] We started in [MAX: month, year] to find out whether an event camera, a sensor that reports brightness changes at each pixel instead of whole frames, can pick out small drones in a city. We built the software in Python: the detection pipeline, the training code, a labelling tool and the operator display. We test it on our own recordings of a DJI Mini 4K, each flight synced to its DJI flight log.

(About 105 words with the bracketed fields.)

## Solution Description

[MAX: solution name] is a passive optical drone detector. A SilkyEvCam VGA event camera (640x480 pixels) with an 8 mm lens sits on a tripod and feeds a laptop. Every 0.25 s, a convolutional neural network (CNN) proposes the most likely drone box in the last 0.5 s of events, and a small recurrent network (a GRU) scores the timing of the events inside it. An alarm is confirmed when 3 of the last 4 windows agree. An optional check looks for the rotor blade-pass frequency in the box (270 to 345 Hz for our DJI Mini 4K). The display boxes the target and gives its bearing. The models were trained on the public FRED dataset (Magrini et al., ACM MM 2025). On 15 FRED validation recordings held out from training, the system confirms 51% of drone windows at 3.3 confirmed false alarms per minute. On our own recordings (December 5, 2026), the CNN boxed our drone in 73% of the windows where it showed in the events, and the GRU separated it from background recorded at another site at an AUC of 0.91 (1.0 is perfect separation, 0.5 is chance). Range is the main limit: in late-afternoon light the camera recorded a moving drone out to about 10 to 15 m, and a hovering one mostly only within about 2 m. We assess the system at TRL 4 and plan to reach TRL 5 before March 10, 2027.

(About 240 words. The template example uses about 165; if it overflows the slide, cut the blade-pass sentence first, then the AUC explanation in brackets.)

## Photo area

At least one photograph is required. Captions are encouraged. Suggested:

1. [MAX: photograph of the camera and lens on its tripod with the laptop, at a test site.]
   Caption: "SilkyEvCam VGA event camera with an 8 mm lens on a tripod, connected to the laptop that runs detection. [MAX: place, date]."
2. [MAX: screenshot of the operator display with the red DRONE box and bearing on our own recording, for example a frame from December 5 run `20261205-161704` or a December 6 run.]
   Caption: "Operator display replaying our recording of [MAX: date]: the event camera's output with a confirmed drone boxed and its bearing shown."
   Write "live" in the caption only if the screenshot was taken while the camera was recording; a replayed `.raw` is not live operation.
   If you use `runs/demo/train224_live.png` instead, it is FRED footage, not ours. Caption it as such and add "FRED dataset, Magrini et al., ACM MM 2025, Apache 2.0".

## Before submitting

- [ ] Fill every [MAX: ...] field and delete the bracketed notes.
- [ ] Check that slide 5 fits on one page at Calibri 10.
- [ ] Insert at least one photograph; no video, no animation.
- [ ] Open question: should slides 1 to 4 and 6 (instructions, example, French version) be deleted from the file before submitting? The instructions don't say. [MAX: decide, or ask IDEaS.]
- [ ] Save as .pptx, not PDF. The guide also asks for it to be emailed to IDEaSSandboxes-environnementsprotegesIDEeS@forces.gc.ca. Nothing has been sent.

## What changed from the November 27 draft (`one_pager.pptx`)

That file is stale and is a one-slide rebuild, not the IDEaS template; it has not been updated. Paste the text above into slide 5 of the template instead. Corrected here:

- "AUC 0.979" on a public dataset: the current figures are the FRED validation confirmation rate (51% at 3.3 confirmed false alarms per minute) and our own camera's AUC of 0.91.
- "Every 0.25 s ... finds regions where activity stands out" and "about 4,900 parameters": the live pipeline now uses a CNN box proposal and a GRU; the parameter count wasn't rechecked, so it is left out.
- "Detects drones by the optical flicker of their spinning rotors": on December 5 the blade-pass peak showed at the box in only 8.4% of windows; the body's motion carries most of the signal. The blade check is described as optional.
- "Stores no colour or full images, only alarm records": false. Every live run writes the raw events and an annotated video (`runs/live/<stamp>.raw`, `.mp4`). Removed.
- "Set up in about 10 minutes" and "two nodes give a position": no source in the repo. Removed.
- "Start-up", "founders", "Canadian-owned": we apply as individuals. Citizenship isn't recorded in the repo, so it isn't claimed.
- "The camera emits no radio signal" (December 6 first draft): cut to save space; "passive" already says it, and the laptop's own Wi-Fi was never checked.
- "We wrote the software ourselves" (December 6 first draft): now "We built the software". The repo docs credit Claude Code as a co-author of much of the code. [MAX: decide whether to say so; nothing in the template asks.]
- "Boxed our drone in 73% of drone windows" (December 6 first draft): the 536 windows are only those where the drone showed in the events (`docs/RESULTS_ours_2026-12-05.md`, same seen test), and the AUC of 0.91 uses December 4's run 2 background, recorded at another site. The text now says both. At the threshold that gives 1 false alarm per minute on run 2, run 4's own background gave 5.7 per minute, so no false-alarm rate on our camera is quoted.
- The photo caption said "Live operator view". A screenshot from a replayed recording is not live operation; the caption now says "replaying".
- The bearing assumes 15 µm pixels, which `LIVE_DEMO_RESULTS_2026-11-30.md` says hasn't been checked against the datasheet. [MAX: check before the video and the 6069 cite bearings.]
