# Handoff to Max, December 7, 2026: review the roadmap and add your ideas

From Chris. Two things to review: the plan from now to the sandbox, and the 6069 edits that point to it. **Please add your own ideas, cross out what you disagree with, and say which items you want to own.**

## Where everything is

- **Branch `plan-trl5-2026-12-07`**, built on `max` at 5c969e8. Merge it into `max`; the 6069 master stays there. It has 4 commits:
  - `docs/ROADMAP_TRL5_and_sandbox.md`, the plan;
  - the 6069 improvement boxes;
  - 6069 1.1;
  - the stretch tier;
  - plus this note.
- **`main`** has the same files, so they're easy to find. Main is a snapshot of `docs/application/` and these notes only, none of your code. Before we submit I'll re-copy `docs/application/` from `max` to `main`, so please don't edit the draft on `main`.

## 1. The roadmap (`docs/ROADMAP_TRL5_and_sandbox.md`)

**Phase A, TRL 5 by March 10.** These decide whether we keep the provisional pass:
- A1 our own data;
- A2 fine-tunes;
- A3 per-site threshold;
- A4 sequential alarm, if it beats the vote on our data;
- A5 blade check in the alarm;
- A6 bearing calibration;
- A7 CoT tested with TAK;
- A8 privacy mode;
- A9 hover and light;
- A10 the March field test against the three 1.5 criteria.

**Phase B, sandbox by July:**
- B1 streaming GRU;
- B2 target-following boxes;
- B3 several drones per window;
- B4 second node;
- B5 edge computer and battery;
- B6 16 mm lens;
- B7 night;
- B8 admin (incorporation, IP, insurance).

**Stretch, S1–S13, only once A and B are on track:**
- S1 auto-labelling from flight logs;
- S12 testing to failure, which the DIR prizes reward;
- and others.

**No defeat:** 1.2 says it isn't permitted at the sandbox and isn't considered for selection. It would also make us an RF emitter.

**Questions for you:**
1. **What's missing?** Add rows, especially from your camera, data and training lane (bias and iris presets, conversion improvements, the look GRU, labelling tools, anything from the December 4–6 recordings).
2. **What's wrong or too much?** That's 31 items for two of us in seven months, and I'd rather cut now than stall in February. Mark anything you think we shouldn't do.
3. **Ownership.** My proposal follows our lanes:
   - **You:** A1, A2, A3, A5, A9, B3 and B7.
   - **Me:** A4, A6, A7, A8, B1, B2 and B5.
   - **Together:** A10, B4, B6 and B8.
   
   Swap anything.
4. **Gates.** Each item ships only if it beats today's pipeline on our own unseen sessions. If you'd set a gate differently, change it.
5. **Order.** I put range first: it sets warning time (about 21 s at 13 m against 1 s of confirmation). Agree?

## 2. The 6069 edits (`docs/application/6069_draft_2026-12-06.md`)

All are plans, never commitments. Each is tagged `[Roadmap ...]` and is the first thing to cut if a box overflows.
- **1.1 planned configuration changes**, rewritten, because it's the box that asks for this. It now says:
  - firm: (a) fine-tune and (b) per-site threshold;
  - (c) CoT: your placeholder, kept;
  - gated, "adopted only if each beats today's pipeline on our own unseen recordings": (d) sequential alarm, (e) streaming GRU, (f) target-following boxes, (g) several drones per window;
  - a second node only if bought and tested.
  
  "The processing chain stays the same" is gone, because (d) to (g) would change it. About 130 words, with a note on what to cut.
- **Plan sentences added to:**
  - 2.1.1 (FPV boxes);
  - 2.1.3 (per-site threshold, the 25 m TRL 5 target);
  - 2.1.8 and 3.1.5 (swarms);
  - 2.1.10 and 3.1.6 (fast drones);
  - 2.1.12 (sequential alarm, 0.15 s faster on FRED, still to be checked on ours);
  - 6.8 (alarm-records-only mode and masks, "not yet built").

**Please check:**
- that none of these reads as a commitment you don't want to make;
- that 1.1 fits the box in Acrobat;
- whether any `[Roadmap]` item should become a firm commitment, which we'd both need to agree to.

## 3. Still open for December 8

- the TAK test of CoT (then 3.1.1 ticks, and the operator counts in 3.2);
- the TRL 5 criteria confirmed by both of us;
- the shoot, and the numbers it gives (range, setup time);
- the threshold flag for the live take, with its false-alarm rate;
- the under-18 signature question to IDEaS (I'm sending it);
- submission from my DIP account. Please make sure nothing is submitted from yours.
