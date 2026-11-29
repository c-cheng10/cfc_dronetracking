# How often do the CNN finder boxes clear 0.50 and 0.75 IoU?

Chris, could you share the CNN proposals from the 15 Phase 3 validation recordings? A CSV with one row per proposal is enough. Please include the seed (0–4), recording name, window start in microseconds, rank within the window, and full-resolution box corners (x1, y1, x2, y2). If easier, share the five existing files from `runs/finder-fusion-cache/val_seed0.pkl` through `val_seed4.pkl`. I have the annotations.

I’ll compare the top proposal per half-second window, before GRU filtering, with each drone’s labelled movement box over that window. Each proposal gets its highest IoU across drones, or zero if none was present. For each seed I’ll report the count and percentage of proposals reaching each cutoff. The original finder reached 0.50 on 1,867 of 5,289 proposals (35.3%) and 0.75 on 279 (5.3%).
