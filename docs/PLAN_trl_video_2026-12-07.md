# TRL video: plan and script, December 7, 2026

The video for DND 6069 item 1.5 (pass/fail). The form asks for "an untouched 3 minute or less real video (not a virtual creation), showing it in operation by the operator", MP4 or MOV, 1080p. IDEaS confirmed by email on November 19, 2026 that a video of the detector on pre-recorded real drone flight data is acceptable. The outdoor live take planned for today failed (too windy, no detections), so this is the indoor version.

## The take

One continuous phone take, 1080p landscape, under 3 minutes, no cuts and nothing added afterwards. Chris films; Max operates and talks.

In frame the whole time, where possible: Max, the laptop screen, and the SilkyEvCam on its tripod, cabled to the laptop.

1. Indoors, the camera live, pointed at open floor. Max briefly flies the Mini 4K in front of it so it shows up on screen.
2. Max quits the live view (q) and starts the replay of the December 6 flight. Chris moves to an over-the-shoulder shot of the screen.

Before filming: maximise the replay window, laptop brightness up, room lights a little dimmer, phone focus and exposure locked on the screen. Do a 10-second test take and check the red DRONE boxes are readable.

## Commands

Both need branch `max` (the replay script `runs/demo/render_clip.py` and the `ours-gru` weights are there) and the December 6 recording `runs/live/20261206-143551.raw` on the laptop.

Live view:
```
python -m src.live_demo --source live --finder cnn --iris 1.4 --focus peak
```

Replay of the December 6 flight, the same 2 minutes as `runs/demo/ideas_trl_video_replay.mp4`:
```
python runs/demo/render_clip.py --start 64 --gru-threshold -3 --source runs/live/20261206-143551.raw --finder cnn --tracker fast --gru runs/silky-t1/ours-gru --detector runs/silky-t1/thin-detector --seconds 120
```

The replay uses a GRU threshold of -3 (the saved one is +1.18) and the `fast` display tracker. Both were picked on this same flight, so the replay shows the detector at a setting for that site, not a measured accuracy. Say so in 1.5.

## Script (about 2:45)

Stage directions in brackets. Every number is from `docs/RESULTS_ours_2026-12-05.md` or the December 6 GPS check. Practise twice; close enough beats reading it out.

**[0:00 to 0:30, camera live, wide shot]**

"Hi, I'm Max Wen. With Chris Cheng, I built a drone detector that uses an event camera.
This is the camera: a Century Arks SilkyEvCam, 640 by 480 pixels, with an 8 millimetre lens. It's cabled to this laptop, with no radio link. Unlike a normal camera, it doesn't take pictures. Each pixel reports only when its brightness changes, so a still room looks almost empty."

[take off, hover the Mini 4K in front of the camera for a few seconds, land]

"When something moves, like this drone, it lights up. Spinning propellers make a lot of change, and that's what we detect."

**[0:30 to 0:45, quit the live view, start the replay, Chris moves over the shoulder]**

"Now I'm running our detector on a real flight we recorded on December 6 with this same camera: a DJI Mini 4K flying 2 to 10 metres away. The detector is processing that recording right now, in real time."

**[0:45 to 1:30, while the replay runs]**

"Here's how it works. Every quarter of a second, a neural network looks at the last half second of events and puts a box on the most drone-like spot.
A second model then reads the timing of the events inside that box. Propellers make fast, regular bursts; birds, people and trees don't.
If three of the last four windows agree, the box becomes a confirmed drone, shown here in red, with its direction from the camera."

**[1:30 to 2:15, point at the screen when a red box appears]**

"On this flight we checked every confirmation against the drone's own GPS log. When the drone was 4 to 8 metres out, 105 of 116 live confirmations pointed within 15 degrees of it, and in the 41 seconds before takeoff it raised no alarms.
For this replay we use a threshold set for this site. Here, about 9 in 10 confirmations point at the drone.
Live, it keeps up with the camera: half of all windows finish within 41 milliseconds."

**[2:15 to 2:45, limits and close]**

"It isn't finished. So far we've only tested out to about 13 metres, a hovering drone in dim light is hard to see, and each new site needs its own threshold.
On a public dataset recorded with a higher-resolution camera, it confirms about half of drone windows at about 3 false alarms per minute.
Our plan is to reach TRL 5 by March 10, 2027, with daylight tests at longer range, new sites and a higher-resolution sensor.
Thanks for watching."

If a stretch of the replay shows no box, fill it with the "how it works" part.

## Where the numbers come from

- 105 of 116 within 15 degrees at 4 to 8 m, 0 confirmations in 41 s before takeoff, half of windows within 41 ms (95% within 95 ms): the December 6 live run (`runs/live/20261206-143551.csv`) checked against its DJI flight log, synced at an offset of 44.3 s.
- About 9 in 10: the replay at threshold -3, where 305 of 329 judged confirmations (93%) point within 15 degrees of the drone.
- Tested to about 13 m: the December 6 flight reached 12.9 m from takeoff.
- About half at about 3 false alarms per minute: the original model pair on the 15 held-out FRED validation recordings, 51% at 3.3 voted false alarms per minute (`runs/demo/pair_table.txt` on `max`).

## Text for 6069 item 1.5

"Video: the operator runs the detector live on the SilkyEvCam indoors, then replays the December 6, 2026 test flight (DJI Mini 4K, 2 to 10 m), which the detector also processed live at the time. The replay uses a threshold set for that site."

## Backups

- `runs/demo/ideas_trl_video_replay.mp4`: clean screen capture of the same replay, 2:00, 1080p. Use it only if the phone take fails.
- `runs/demo/ideas_trl_video_untouched.mp4`: the December 6 live output, 2:58, boxes in about 19% of frames.
