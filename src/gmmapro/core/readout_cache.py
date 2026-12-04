"""Shared derived-query lifecycle, independent of sensor and identity frontend."""


class RevisionedReadout:
    def __init__(self):
        self.revision = None
        self.value = None
        self.builds = 0

    def get(self, revision, build):
        if self.value is None or revision != self.revision:
            # Never serve the old query after a failed rebuild.
            self.invalidate()
            value = build()
            self.value, self.revision = value, revision
            self.builds += 1
        return self.value

    def invalidate(self):
        self.value = None
        self.revision = None
