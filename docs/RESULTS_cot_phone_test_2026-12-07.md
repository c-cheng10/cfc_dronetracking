# CoT phone test (December 7, 2026)

Max with Claude Code. For DND 6069 item 3.1.1.2: does the detector's Cursor on Target output reach a TAK app on a phone?

## Setup

- Laptop (the Alien) and an iPhone running iTAK on the same home Wi-Fi network. No TAK server: the laptop sends straight to the phone.
- Sender: `src/cot.py` through the demo replay of the December 6 flight (64 to 184 s), the same settings as the TRL video: `ours-gru` with `thin-detector`, GRU threshold -3, the `fast` tracker, real time (`--speed 1`). Camera position and heading (247 degrees) as in `docs/HANDOFF_2026-12-07.md`; no camera height, so TAK puts the tracks on the ground.
- A listener on the laptop (`src/cot_listen.py`) logged every event sent.

## Results

| Time | Sent to | Laptop side | On iTAK |
|---|---|---|---|
| 23:21 | TAK multicast `239.2.3.1:6969` | 174 events, 0 errors | nothing |
| 23:26 | test markers, one per route at once | | `BROADCAST` shown, `MULTICAST` not |
| 23:28 | subnet broadcast `192.168.2.255:4242` | 120 events (19 track ends), 0 errors | UAS icons near the camera along its heading (UAS-6, 7, 13, 15, 17, 18, 19 and 29 seen) |
| 23:34 | subnet broadcast `192.168.2.255:4242`, phone screen-recorded | 200 events (166 drone updates, 22 track ends), 0 errors | no visible change (see 2) |
| 23:37 | a `PING` test marker, broadcast | | shown |

Earlier test markers sent both ways at once also showed the camera itself (`CFC-CAM`) with its field-of-view wedge pointing along the 247 degree heading. Tapping a marker in iTAK shows its remarks intact: bearing, estimated range and "bearing-only, range estimated from apparent size". Elevation reads 0 ft, as expected with no camera height. The phone had no GPS fix, so iTAK's range and bearing from the phone are meaningless here.

1. **Delivery: works over broadcast, not multicast.** On this router and phone, iTAK never received the TAK multicast group but did receive the subnet broadcast to port 4242, and placed the camera and the tracks where they belong.
2. **The recorded run can't be told apart from the one before it.** It replays the same 2 minutes, so it makes the same tracks with the same names (UAS-1, UAS-2, ...) in the same places, on top of the earlier run's icons, which never cleared. The `PING` marker sent right after it appeared, so the phone was still receiving. To film it, clear iTAK's map first (or restart iTAK) so only the new run's icons appear.
3. **Icons don't clear.** iTAK kept every icon after its track ended. Neither the stale-now event nor a TAK delete (`t-x-d-d` with `<__forcedelete/>`) removed them. A test marker also stayed long after its stale time and a delete. Some icons are drawn darker than others, which may be how iTAK marks stale ones; not checked.
4. **Speed.** The 23:28 run fell behind after about 40 s (149 ms per window on average, 129 of 478 windows skipped) with the laptop on battery. The 23:34 run, also on battery, kept up (26 ms, 1 skipped), so the cause is unclear. Plug the laptop in for any demo.

**For the 6069 CoT tick:** the handoff's pass was "drone icons near the flight path that clear when tracks end". The icons passed; the clearing failed in iTAK. Decide together whether that is enough to tick it.

## Changes to `src/cot.py`

- The sender can send to a subnet broadcast address (`SO_BROADCAST`), so `--cot udp://192.168.2.255:4242` works.
- When a track ends, it now also sends a TAK delete for it (`delete_event`), after the stale-now event. ATAK and WinTAK may honour it; iTAK did not here.
- `python -m src.cot --check` covers the delete and passes.

## Rerun

Listener and replay, from the repo with the project's Python (`C:\dev_area\venv\openeb-env\Scripts\python.exe`):

```
python -m src.cot_listen --url udp://0.0.0.0:4242 --seconds 180
python runs/demo/render_clip.py --start 64 --gru-threshold -3 --source runs/live/20261206-143551.raw --finder cnn --tracker fast --gru runs/silky-t1/ours-gru --detector runs/silky-t1/thin-detector --seconds 120 --speed 1 --cot udp://192.168.2.255:4242 --cam-lat 43.89293 --cam-lon -79.45568 --cam-heading-deg 247
```

Replace `192.168.2.255` with your own network's broadcast address, or the phone's own address.

## Evidence

- On the laptop (not in git): listener logs `runs/cot_test_listener_20261207-2325.txt` (multicast), `runs/cot_test_listener_20261207-2330.txt` and `runs/cot_test_listener_20261207-recorded.txt` (broadcast); per-window logs and settings `runs/demo/20261207-232124.*`, `20261207-232853.*` and `20261207-233417.*`.
- From the phone, sent separately (not in this public repo, since they show the street map around the camera): screenshots at 23:19 (the camera and its wedge), 23:25 (a marker tapped open), 23:31 (the 23:28 run's UAS icons) and 23:37 (`PING`), and the screen recording of the 23:34 run.
- Still to fill in: iPhone model and iOS version, iTAK version, delay by eye.
