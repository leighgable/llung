1. Normalize stream_embed addition by \(1/\sqrt{K}\) or scale its LR (0.2×):
	• Even simpler: in Optimizer, give residual.stream_embed a 0.25× learning rate multiplier (or add RMSNorm right after stream_embed is added) so it breaks symmetry without soaking up global gradient norm.
2. Raise gn_med20 threshold from 50 to 120 (and apply standard clip_grad_norm_(params, 1.0)):
	• At gn = 32.4 (and gn_med20 barely crossing 50), your run wasn't exploding—it was hitting a guard calibrated before stream_embed existed. Standard global gradient norm clipping (max_norm=1.0 or 5.0) handles a 30-60 pre-clip norm effortlessly.

