"""Optional adapter for final, original-size SAM logits. No Torch dependency."""

import numpy as np
from scipy.special import expit

from usglumis import assess


def selected_output(logits, scores):
    """Return the mask and sigmoid map from the same winning candidate."""
    logits = np.asarray(logits)
    scores = np.asarray(scores)
    if logits.ndim != 3 or not len(logits) or scores.shape != (len(logits),):
        raise ValueError("expected K x H x W full-resolution logits and K scores")
    if not np.isfinite(scores).all() or not np.isfinite(logits).all():
        raise ValueError("nonfinite SAM output")
    if logits.dtype.kind != "f":
        raise ValueError("set return_logits=True on the SAM predictor")
    k = int(scores.argmax())
    return logits[k] > 0, expit(logits[k].astype(np.float64)), k


def check_final(logits, scores, *, calibrator, pipeline):
    """For SamPredictor.predict(return_logits=True). Use the first and second outputs."""
    mask, prob, k = selected_output(logits, scores)
    result = assess(prob, mask, calibrator=calibrator, pipeline=pipeline)
    return mask, {**result, "candidate": k, "sam_score": float(scores[k])}
