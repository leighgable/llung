#### Fix MuxLM training

For the global loss, is it gamma?, 20 is way too high. I looked back at the paper, and for small models, they set it to 1.0, and I think we should have a warm-up period where it starts at 0.1 and grows gradually to 1.0.

We should use geometric decay and short spans (< 10).

I will split training into two stages: next token prediction pretraining without global loss, and then Self-Distillation or SFT with a co-training teacher with a Loss_ref with a 1.0 weighting.

1. Overfitting sanity check:
  - Take 64 samples from Code Parrot, and train both stages of the training for a total of 1,000 steps.
  - Criteria: cross-entropy goes to nearly zero in stage 1 while stage 2's local loss and we recover the exact top-S tokens when demuxing x_i.

Pretraining: standard causal next token cross-entropy only (no multiplexing, no global MSE).

Self-Distillation: Split each Code Parrot sample into Context (30%), Latent Reasoning (50%), and Answer (20%).

I was thinking of a simple form of Self-Distillation where the teacher model has the Answer in its context to help it get it right. The latent reasoning will be compressed into K multiplexed tokens.


 

