from dataclasses import dataclass


@dataclass(frozen=True)
class Word:
    start: float
    end: float
    text: str

    @property
    def midpoint(self):
        return (self.start + self.end) / 2


class Transcript:
    """Freeze by audio-window age, not agreement or confidence.

    The active window is replaced on each decode. History uses timestamp coverage,
    never global string deduplication, so genuinely repeated words remain possible.
    """
    def __init__(self):
        self.history = []
        self.active = []
        self.boundary = 0.0

    def update(self, words, window_start):
        self.history.extend(w for w in self.active if w.midpoint < window_start)
        # The actual end of the last historical word protects a crossing word
        # against reappearance in the overlapping decode. Timestamp drift remains
        # a known limitation of this feasibility merge (not forced alignment).
        self.boundary = max(window_start, self.history[-1].end if self.history else 0)
        self.active = [w for w in words if w.midpoint >= self.boundary]

    def advance(self, boundary):
        old = [w for w in self.active if w.midpoint < boundary]
        self.history.extend(old)
        self.active = [w for w in self.active if w.midpoint >= boundary]
        self.boundary = max(boundary, self.history[-1].end if self.history else 0)

    def finish(self):
        self.history.extend(self.active)
        self.active = []

    @staticmethod
    def text(words):
        return "".join(w.text for w in words).strip()

    def snapshot(self):
        return {"history": self.text(self.history), "partial": self.text(self.active)}


class AgreementTranscript(Transcript):
    """Lock the shared prefix of successive decodes, with timestamp checks."""

    timestamp_tolerance = 0.25

    @classmethod
    def agrees(cls, first, second):
        return (first.text.strip() == second.text.strip()
                and abs(first.midpoint - second.midpoint) <= cls.timestamp_tolerance)

    def update(self, words, window_start):
        previous = self.active
        super().update(words, window_start)
        # A timestamp shift can put the last locked word just beyond the cutoff.
        # Require time overlap so a later repetition can still appear in full.
        if self.history and self.active:
            last, first = self.history[-1], self.active[0]
            if first.start < last.end and self.agrees(last, first):
                self.active = self.active[1:]

        previous = (word for word in previous if word.midpoint >= window_start)
        count = 0
        for first, second in zip(previous, self.active):
            if not self.agrees(first, second):
                break
            count += 1

        if count:
            self.history.extend(self.active[:count])
            self.active = self.active[count:]
            self.boundary = max(self.boundary, self.history[-1].end)
