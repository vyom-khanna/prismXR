"""Use the trained action-density model and recent evidence to publish live labels."""
from __future__ import annotations

from collections import deque

import numpy as np

from .density import Density
from .epic_features import STRIDE

MIN_ACTION_RATE = 0.006  # Expected midpoints per step for the short, trailing live buffer.
MIN_MOTION = 0.009


class StableLabels:
    def __init__(self, labels, minimum, margin):
        self.labels = labels
        self.minimum = minimum
        self.margin = margin
        self.clear()

    def clear(self):
        self.scores = None
        self.candidate = self.selected = None
        self.count = 0
        self.last_confirmed = None

    def update(self, probs, sample, top_k):
        self.scores = probs if self.selected is None else 0.6 * probs + 0.4 * self.scores
        order = self.scores.argsort()[::-1]
        best, runner_up = order[:2]
        credible = self.scores[best] >= self.minimum and self.scores[best] - self.scores[runner_up] >= self.margin
        candidate = best if credible else None
        self.count = self.count + 1 if candidate == self.candidate else 1
        self.candidate = candidate
        if credible and (self.selected is None or best == self.selected or self.count >= 2):
            self.selected = best
            self.last_confirmed = sample
        if self.selected is None or sample - self.last_confirmed >= 3 * STRIDE:
            self.selected = None
            return []
        ranked = [self.selected, *order[order != self.selected][:top_k - 1]]
        return [{"label": self.labels[i], "score": round(float(self.scores[i]), 4)} for i in ranked]


class LiveActions:
    def __init__(self, classes, top_k):
        self.density = Density(device="cpu")
        self.features = deque(maxlen=12)
        self.verb = StableLabels(classes["verbs"], minimum=0.11, margin=0.012)
        self.noun = StableLabels(classes["nouns"], minimum=0.065, margin=0.008)
        self.top_k = top_k
        self.previous_sample = self.epoch = self.last_active = self.device = None
        self.display = [], []

    def update(self, outputs, frames, sample, epoch, device=None):
        gap = sample - self.previous_sample if self.previous_sample is not None else STRIDE
        if epoch != self.epoch or gap != STRIDE or device != self.device:
            self.features.clear()
        if epoch != self.epoch or gap > 4 * STRIDE:
            self.verb.clear()
            self.noun.clear()
            self.last_active = None
        self.previous_sample, self.epoch, self.device = sample, epoch, device
        self.features.append(outputs)
        rate = float(self.density.predict(*(np.stack(values) for values in zip(*self.features)))[-1])

        pixels = np.stack([frame[::8, ::8] for frame in frames[::4]]).astype(np.float32)
        darkness = np.percentile(pixels, 90) < 18
        changes = np.abs(np.diff(pixels, axis=0)).mean(axis=(1, 2, 3)) / 255
        motion = float(changes.mean())
        if not darkness and np.count_nonzero(changes >= MIN_MOTION) >= 2 and rate >= MIN_ACTION_RATE:
            self.last_active = sample
        idle = darkness or self.last_active is None or sample - self.last_active >= 2 * STRIDE
        if idle:
            self.last_active = None
            self.verb.clear()
            self.noun.clear()
            verbs, nouns = [], []
        elif self.last_active == sample:
            verbs = self.verb.update(outputs[1], sample, self.top_k)
            nouns = self.noun.update(outputs[2], sample, self.top_k)
            if not verbs:
                nouns = []
        else:
            # Retain the last display briefly without accepting labels from a quiet window.
            verbs, nouns = self.display
        self.display = verbs, nouns
        return {"state": "action" if verbs else "idle" if idle else "uncertain",
                "verbs": verbs, "nouns": nouns, "action_density": round(rate, 4), "motion": round(motion, 4)}
