import json,tempfile,unittest
from pathlib import Path
from .storage import Store,ApiError,atomic

class StorageTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();root=Path(self.tmp.name);self.store=Store(root/'data');source=root/'saved';source.mkdir()
        # Bottom row free, upper row contains unknown and occupied cells.
        atomic(source/'occupancy_grid.json',dict(w=3,h=2,resolution=.5,origin=[-1.,2.],data=[0,0,0,0,-1,100]))
        atomic(source/'save_report.json',dict(saved_at=1,session='/sec/example'));(source/'map.pgm').write_bytes(b'P5\n3 2\n255\n'+bytes([254,205,0,254,254,254]));(source/'map.yaml').write_text('image: map.pgm\n')
        self.store.import_saved(source,'map_one','测试地图')
    def tearDown(self):self.tmp.cleanup()
    def doc(self):return dict(revision=0,waypoints=[dict(id='wp_1',name='起点',x=-.75,y=2.25,yaw=7.)],route=dict(waypoint_ids=['wp_1'],loop=False))
    def test_roundtrip_persistence_and_yaw(self):
        saved=self.store.save_waypoints('map_one',self.doc());self.assertEqual(saved['revision'],1);self.assertAlmostEqual(saved['waypoints'][0]['yaw'],.7168146928)
        other=Store(self.store.root);self.assertEqual(other.waypoints('map_one'),saved)
    def test_stale_tab_cannot_overwrite(self):
        self.store.save_waypoints('map_one',self.doc())
        with self.assertRaises(ApiError) as cm:self.store.save_waypoints('map_one',self.doc())
        self.assertEqual(cm.exception.status,409)
    def test_unknown_occupied_outside_rejected(self):
        for x,y in [(-.25,2.75),(.25,2.75),(-1.01,2.25),(.5,2.25)]:
            d=self.doc();d['waypoints'][0].update(x=x,y=y)
            with self.assertRaises(ApiError):self.store.save_waypoints('map_one',d)
        self.assertEqual(self.store.waypoints('map_one')['revision'],0)
    def test_nonfinite_and_route_reference_rejected(self):
        for x in [float('nan'),float('inf'),True,'2']:
            d=self.doc();d['waypoints'][0]['x']=x
            with self.assertRaises(ApiError):self.store.save_waypoints('map_one',d)
        for ids in [['missing'],['wp_1','wp_1']]:
            d=self.doc();d['route']['waypoint_ids']=ids
            with self.assertRaises(ApiError):self.store.save_waypoints('map_one',d)
    def test_paths_cannot_escape(self):
        for mid in ['../foo','a/b','/tmp','%2e%2e']:
            with self.assertRaises(ApiError):self.store.path(mid)
    def test_import_is_idempotent_and_map_specific(self):
        self.store.save_waypoints('map_one',self.doc());self.store.import_saved(Path(self.tmp.name)/'saved','map_one');self.assertEqual(self.store.waypoints('map_one')['revision'],1)
    def test_delete_preserves_archive_and_source_and_survives_restart(self):
        source=Path(self.tmp.name)/'saved';original={p.name:p.read_bytes() for p in source.iterdir()}
        saved=self.store.save_waypoints('map_one',self.doc());self.store.grid('map_one')
        result=self.store.delete('map_one',saved['revision']);self.assertTrue(result['recoverable']);self.assertEqual(self.store.list(),[])
        with self.assertRaises(ApiError) as cm:self.store.grid('map_one')
        self.assertEqual(cm.exception.status,404)
        self.assertEqual(json.loads((self.store.trash/'map_one'/'waypoints.json').read_text(encoding='utf-8')),saved)
        self.assertEqual({p.name:p.read_bytes() for p in source.iterdir()},original)
        restarted=Store(self.store.root);self.assertIsNone(restarted.import_saved(source,'map_one'));self.assertEqual(restarted.list(),[])
    def test_stale_delete_does_not_remove_new_edits(self):
        self.store.save_waypoints('map_one',self.doc())
        for revision in [0,None,True]:
            with self.assertRaises(ApiError) as cm:self.store.delete('map_one',revision)
            self.assertEqual(cm.exception.status,409)
        self.assertEqual(len(self.store.list()),1);self.assertEqual(self.store.waypoints('map_one')['revision'],1)
    def test_delete_rejects_path_escape(self):
        for mid in ['../saved','a/b','/tmp','..']:
            with self.assertRaises(ApiError):self.store.delete(mid,0)
        self.assertEqual(len(self.store.list()),1)

if __name__=='__main__':unittest.main()
