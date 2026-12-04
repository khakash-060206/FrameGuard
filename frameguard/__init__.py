"""FrameGuard facial manipulation detection prototype."""

# Scores within this many log-odds of the decision threshold are reported as "uncertain". Fixed a priori (not tuned
# on test data); on the Run 3 test set it flags 6.5% of videos, whose accuracy is 71.0% versus 97.9% for the rest.
# Kept here, free of ML imports, so the dashboard can show the same band without loading PyTorch.
UNCERTAIN_MARGIN = 1.5

