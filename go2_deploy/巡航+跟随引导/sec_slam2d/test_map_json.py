import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from .map_json import MapJson
from .live_map import atomic


class MapJsonTests(unittest.TestCase):
    def test_map_cached_but_pose_timestamps_and_counters_always_change(self):
        encoder=MapJson();grid=dict(w=3,h=1,data=[0,-1,100],origin=[0,0],resolution=.05)
        first=dict(map=grid,wall_time=1,pose=[0,0,0],map_updates=1)
        self.assertEqual(json.loads(encoder.snapshot(first)),first)
        original=json.dumps
        with patch('sec_slam2d.map_json.json.dumps',wraps=original) as dumps:
            second=dict(first,wall_time=2,pose=[1,2,0],map_updates=2)
            self.assertEqual(json.loads(encoder.snapshot(second)),second)
            self.assertEqual(dumps.call_count,1)
            self.assertNotIn('map',dumps.call_args[0][0])
        fresh=dict(grid,data=[100,0,-1])
        second['map']=fresh;self.assertEqual(json.loads(encoder.snapshot(second)),second)

    def test_equivalent_new_grid_reuses_encoding_and_event_shape(self):
        encoder=MapJson();grid=dict(w=1,h=1,data=[0]);encoder.snapshot(dict(map=grid))
        with patch('sec_slam2d.map_json.json.dumps',wraps=json.dumps) as dumps:
            event=encoder.event(dict(kind='map',source_stamp=12),dict(grid,data=list(grid['data'])))
            self.assertEqual(dumps.call_count,1)
        self.assertEqual(json.loads(event),dict(kind='map',source_stamp=12,**grid))

    def test_empty_initial_navigation_and_escaped_text(self):
        encoder=MapJson()
        for state in [{},{'map':None},{'map':{}},{'map':{'data':[]},'message':'墙\n"test"'},{'pose':[1,2,3]}]:
            self.assertEqual(json.loads(encoder.snapshot(state)),state)
        self.assertEqual(json.loads(encoder.event({},{})),{})

    def test_atomic_snapshot_remains_valid_json_and_replaces_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'live.json';encoder=MapJson()
            for timestamp in [1,2]:
                state=dict(map=dict(data=[0,-1,100]),wall_time=timestamp)
                atomic(path,state,encoder)
                self.assertEqual(json.loads(path.read_text()),state)
            self.assertEqual([p.name for p in Path(folder).iterdir()],['live.json'])

if __name__=='__main__':unittest.main()
