
Notice that in v14, content_frac at K=8 dropped from .114 -> .018 (and erank dropped .279 -> .161) even though K=4 stayed healthy at .453.
• Why does K=8 specifically lose content_frac?
Look at the two things happening at K=8:
	1. RouterCenter was subtracting the stale K=4 / Phase-1 mean (k pinned at 39), so for steps k = 4..7 at K=8, the router was centering against a stale vector, AND β_mean,k = 1/(1 + 0.5k) was still letting the shared DC drift grow during the 300-step K=8 block (300 steps gave the DC mode 50% more steps to accumulate than 200 steps in v13!).
	2. Fixing RouterCenter (item 1) will immediately help K=8 because the router will stop mixing along the shared DC direction (0.881 -> 0.210).
	3. Optional small boost if K=8 content_frac still dips below 0.25: Make β_mean,k slightly steeper (1 / (1 + 1.0 * k) instead of 1 / (1 + 0.5 * k)), or reset/fast-adapt the RouterCenter and SelectiveMeanDamping EMA momentum (mom = 0.15 for the first 30 steps of each new K block, then 0.05) when transitioning K=4 -> K=8 -> K=16. When K doubles (4 -> 8 and 8 -> 16), new loop indices k = 4..7 and k = 8..15 start with zeroed/uncalibrated EMA buffers—fast-warming those new EMA slots for 30 steps prevents transient DC leakage at block boundaries.


1. Install RouterCenter last (chain-safe hook) + assert rc_mu_rms and n_upd update every step (fixes the silent no-op and unlocks the 5.4× token-conditional routing gain).
2. Fast-warm new EMA slots (mom = 0.15 for the first 30 steps of each K transition, then 0.05) for both RouterCenter and SelectiveMeanDamping so newly unlocked steps k=4..7 (K=8) and k=8..15 (K=16) calibrate immediately without a content_frac dip.
3. Revert fb group cap to 8, keep β_content = 0.8, and keep 300 steps/block (which drove K=8 acc to 0.94, K=16 acc to 1.00, and loss down to 7.90).
