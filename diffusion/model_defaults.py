"""Training budgets for the two kinds of data.

Points are cheap per step and need many steps to resolve sharp edges; digits
are costlier per step and converge in far fewer.
"""
from diffusion.train import TrainConfig

DIGIT_TRAIN = TrainConfig(steps=2000, batch=128)
POINT_TRAIN = TrainConfig(steps=30000, batch=512, log_every=2500, label_dropout=0.0)
