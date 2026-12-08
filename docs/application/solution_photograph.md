# Solution photograph (DND 6069, page 8)

Draft, December 6, 2026. There is no separate template: this is the `attachPhoto` image field on page 8 of DND 6069, and the same JPEG is listed again in the 6069 submission checklist. The field takes a photo, so this file is a shot list and a pre-upload check, not text to paste.

## What the form asks for

From 6069 page 8, paraphrased:

- An untouched photograph of the solution in a "ready to operate" configuration.
- A person or a tape measure in the image, so evaluators can judge the size.
- High-quality JPEG, at most 15 MB, 16:9 aspect ratio.

The 6069 says evaluators use the substantiation text, this photo and the video together to assess the TRL. The photo therefore has to show the same system that section 1.5 and the video describe, and nothing more. The signature block also attests that the configuration in the application is the one we will bring to the sandbox.

## What must be in the frame

One complete node, set up as it would be at the sandbox:

1. The SilkyEvCam VGA (about 6 x 6 x 5 cm) with the Computar M0814-MP2 8 mm lens fitted, on the tripod, aimed at sky or down a street.
2. The USB cable from the camera to the laptop, visibly connected.
3. The laptop running the live software (`python -m src.live_demo --source live ...`), with the event view on screen. If the drone is up and a real box appears, keep it, but do not stage or edit one in. Do not caption or describe the photo as a live detection: section 1.5 claims TRL 4 on recorded data, and the photo shows the system ready to operate, not proof of live performance.
4. Scale: one of
   - a person standing beside the tripod, or
   - an extended tape measure laid along the tripod leg or held vertical next to it, with the numbers readable.
5. Sandbag on the tripod and cable taped down, if we use them at the sandbox. The 6069 safety answer (3.1.3, safety in public) and the test plan equipment list both say we do, so the photo should match.

Leave out anything we will not bring or do not have: the second node, the 300 Wh battery, a weatherproof housing, a TAK display. Each appears in the test plan or the growth section as a plan, and showing one in the photo would claim it exists.

## How to shoot it

- Camera: a phone is fine. Set it to 16:9 in the camera app before shooting, so the file needs no cropping (see open question 2).
- Format: JPEG, not HEIC. On an iPhone: Settings > Camera > Formats > Most Compatible. Check the file ends in `.jpg`.
- Light: daylight, outdoors, on the same tripod spot used for recording. Avoid the sun directly behind the setup.
- Framing: the whole tripod, feet included, and the laptop screen both in shot. Shoot from about 2 to 3 m away at chest height, landscape.
- Take 10 or more frames, with and without the person, then pick one.
- No filters, no portrait mode (it blurs the background and counts as processing), no edits, no added text or arrows.

## Check before upload

- [ ] File is `.jpg` and under 15 MB (`ls -lh` on the file, or Get Info on a Mac).
- [ ] Width divided by height is 1.78 (for example 1920 x 1080, 3840 x 2160, 4032 x 2268).
- [ ] Camera, lens, tripod, cable and laptop are all visible and connected.
- [ ] Scale reference is in frame and readable.
- [ ] Laptop screen shows the live software, not a desktop or a video player.
- [ ] Nothing in frame that is not in section 2.1 or the test plan equipment list.
- [ ] No faces of bystanders, no house numbers or street signs we would rather not send.
- [ ] Same JPEG saved as `docs/application/solution_photo.jpg` [MAX: confirm filename and where you keep it; images are probably not in git].

## Fixes this exposes elsewhere

- `6069_answers.md` section 1.1 still says "a [FILL] mm lens". The repo docs give the Computar M0814-MP2, 8 mm (`docs/HANDOFF_silkyev_dataset_2026-12-01.md`). Fill it in so the photo and text agree.
- The 15 µm pixel pitch is marked "not yet checked against the datasheet" in the same handoff. It does not affect the photo, but any caption or one-pager that quotes it should wait for the check.

## Open questions

1. **A minor in the photo.** Max and Chris are both under 18. If one of them is the scale reference, does IDEaS need a parent or guardian to consent to the image being submitted and possibly reused? The Applicant Guide says a Photo/Media release may be required before the sandbox, and the 6069 schedule puts a signed release one month before it. Neither says how they treat a minor's image at application stage. A tape measure, or a person shown from the shoulders down, avoids the question. [MAX: decide, or ask IDEaS in the same thread as the November 19 email.]
2. **Does cropping to 16:9 break "untouched"?** The form asks for both. Shooting in 16:9 in-camera sidesteps it. If the only good frame is 4:3, ask IDEaS before cropping. [MAX: shoot 16:9 and skip this.]
3. **Who takes it and when.** [MAX: date, place, and who holds the phone. December 6's recording session at the same tripod spot would work if there is light left.]
4. **One node or two.** The test plan proposes two nodes; the photo will show one. [MAX/CHRIS: confirm how many cameras we own. If one, the test plan and 6069 sections 1.1 and 2.1.13 should say the second node is planned, so the photo is not read as a mismatch.]
