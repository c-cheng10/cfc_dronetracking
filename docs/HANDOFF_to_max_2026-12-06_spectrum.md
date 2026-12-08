# Handoff to Max, December 6, 2026: DND 552, and keeping CoT and the beep consistent with "passive"

From Chris. It refers to `docs/application/6069_draft_2026-12-06.md` at a403a5c (line numbers as of that commit). Nothing else in the draft changes.

## We don't need the DND 552

The 6069 checklist asks for the DND 552 (spectrum supportability) "only if your solution emits any radio frequency energy". The camera is on USB and everything runs on the laptop, so 6.6 stays "No. My solution does not emit / receive any RF energy". Don't fill in or upload a 552. An unneeded one would contradict 3.1.2 and 3.1.3, our strongest 3.1 answers.

The DJI Mini 4K transmits, but it's the test target, not part of the solution. At the sandbox the Red Team flies the targets.

## Two things tonight's work made untrue

**1. CoT over Wi-Fi is RF.** If the sandbox setup sends CoT to a TAK tablet over Wi-Fi, the solution transmits and receives radio. 6.6 would become "Yes", we'd need a 552, and the passive answers would weaken.
- Testing with ATAK/iTAK over Wi-Fi tonight is fine: it only proves the protocol.
- For the sandbox configuration, CoT goes over a **wired Ethernet link** (node laptop → switch → WinTAK laptop, or a tablet with a USB-Ethernet adapter). Say so wherever CoT is described: 3.1.1.2's substantiation and improvements, 1.1, and 6.2. For example: "CoT is sent over a wired Ethernet link; the solution transmits no RF."
- **1.4, line 63:** "needs no network, spectrum licence or GPS" → "needs no spectrum licence or GPS, and no network to detect; the optional CoT link to C2 is a cable."
- **3.1.2, line 256:** "needs no GPS, timing signal or network" → "needs no GPS or timing signal, and no network to detect (the optional CoT link to C2 is a cable)". The rest of the box holds, since loss of comms only cuts the C2 report.
- **6.6, line 387:** add "Cursor on Target output, when used, goes over a wired Ethernet cable." Keep the [MAX] reminder: airplane mode on, no hotspot.

**2. The beep is acoustic.** 6.7, line 393 says the solution "emits no RF, laser, infrared, acoustic, ionising or other energy". With the alarm beep (`live_demo.py` `beep()`), that's no longer strictly true. Change it to: "Apart from a quiet alarm tone from the laptop, it emits no RF, laser, infrared, ionising or other energy, so Health Canada Safety Code 6 and laser standards do not apply."

## Related, while you're in 3.1.1 and 3.2

Once a TAK client has shown a live track:
- **3.1.1.2:** tick CoT (20 points).
- **3.1.1.1:** "some basic external C2 integration, with some significant control of the technology still required at its dedicated internal operator station" (50 points) fits a tested CoT feed with control still at the laptop. The draft currently keeps the level at 0 even after a test. I think 50 is defensible; your call.
- **3.2.1 and 3.2.2:** one TAK display can then show every node's alarms. The operator counts (11–17 for area defence, 3–4 for the venue) could drop to "one operator at a TAK display, plus a technician", stated as tested with one node.
