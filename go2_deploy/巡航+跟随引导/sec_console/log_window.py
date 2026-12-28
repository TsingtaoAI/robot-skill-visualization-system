"""Bounded incremental JSONL tail. No network, threads or navigation dependencies."""
from collections import deque
import json
import os


class EventWindow:
    def __init__(self, limit=8_000_000):
        self.limit = limit
        self.signature = None
        self.offset = 0
        self.pending = b""
        self.rows = deque()
        self.discard_line = False

    @staticmethod
    def signature_for(stat):
        return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)

    @staticmethod
    def parse(raw):
        try:
            value = json.loads(raw.decode("utf-8", "replace"))
            return value if isinstance(value, dict) else None
        except ValueError:
            return None

    def read(self, path):
        try:
            signature = self.signature_for(path.stat())
        except FileNotFoundError:
            self.signature = None
            self.offset = 0
            self.pending = b""
            self.rows.clear()
            self.discard_line = False
            return []
        if signature != self.signature:
            with path.open("rb") as stream:
                signature = self.signature_for(os.fstat(stream.fileno()))
                size = signature[2]
                append = (self.signature is not None
                          and signature[:2] == self.signature[:2]
                          and size > self.offset
                          and len(self.pending) + size - self.offset <= self.limit)
                if append:
                    start = self.offset - len(self.pending)
                    stream.seek(self.offset)
                    raw = self.pending + stream.read(size - self.offset)
                    skip_first = self.discard_line
                else:
                    self.rows.clear()
                    self.pending = b""
                    start = max(0, size - self.limit)
                    stream.seek(start)
                    raw = stream.read(self.limit)
                    skip_first = start > 0
                self.discard_line = False
                if skip_first:
                    first = raw.find(b"\n")
                    skipped = first + 1 if first >= 0 else len(raw)
                    self.discard_line = first < 0
                    start += skipped
                    raw = raw[skipped:]
                self.offset = start + len(raw)
                self.signature = signature if self.offset == size else None
                pieces = raw.split(b"\n")
                for line in pieces[:-1]:
                    row = self.parse(line)
                    if row is not None:
                        self.rows.append((start, row))
                    start += len(line) + 1
                self.pending = pieces[-1]
                cutoff = self.offset - self.limit
                while self.rows and cutoff > 0 and self.rows[0][0] <= cutoff:
                    self.rows.popleft()
        rows = [row for _, row in self.rows]
        # Match the existing reader: a valid final JSON value need not yet have
        # a newline. Keep its bytes so a later append cannot duplicate it.
        if self.pending and (self.offset <= self.limit or
                             self.offset - len(self.pending) > self.offset - self.limit):
            row = self.parse(self.pending)
            if row is not None:
                rows.append(row)
        return rows
