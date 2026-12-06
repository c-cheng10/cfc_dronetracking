cd /Users/maxwen/Code/cfc_dronetracking
(python runs/demo/score_pairs.py live native runs/demo/live_native.json train/92 train/58 train/95 train/224 train/199 train/13 train/37 train/207 train/203 train/31 test/93 train/175 train/164 train/18 train/75 train/36 > runs/demo/live_native.log 2>&1
 for p in live thin control; do python runs/demo/score_pairs.py $p silky runs/demo/${p}_silky.json train/92 train/58 train/95 train/224 train/199 train/13 train/37 train/207 train/203 train/31 test/93 train/175 train/164 train/18 train/75 > runs/demo/${p}_silky.log 2>&1; done) &
(for p in freq look ours; do python runs/demo/score_pairs.py $p silky runs/demo/${p}_silky.json train/92 train/58 train/95 train/224 train/199 train/13 train/37 train/207 train/203 train/31 test/93 train/175 train/164 train/18 train/75 > runs/demo/${p}_silky.log 2>&1; done) &
wait
echo ALLDONE
