"""Reuse immutable grid encoding without changing snapshot schema or cadence.

The mapper replaces grid dictionaries on a map callback; it does not edit their
cells in place. Other changing state (including source times) is always encoded.
"""
import json


class MapJson:
    def __init__(self):
        self.grid = None
        self.encoded = 'null'

    def map_text(self, grid):
        if grid is self.grid:
            return self.encoded
        if grid != self.grid:
            self.encoded = json.dumps(grid, separators=(',', ':'))
        self.grid = grid
        return self.encoded

    def snapshot(self, state):
        if 'map' not in state:
            return json.dumps(state, separators=(',', ':'))
        header = json.dumps({k:v for k,v in state.items() if k != 'map'}, separators=(',', ':'))
        return header[:-1] + (',' if len(header)>2 else '') + '"map":' + self.map_text(state['map']) + '}'

    def event(self, metadata, grid):
        # Map events historically flatten the grid beside kind/source_stamp.
        if not isinstance(grid, dict) or set(metadata) & set(grid):
            raise ValueError('Invalid map event fields')
        header = json.dumps(metadata, separators=(',', ':'))
        body = self.map_text(grid)
        if len(body)==2:return header
        return header[:-1] + (',' if len(header)>2 else '') + body[1:]
