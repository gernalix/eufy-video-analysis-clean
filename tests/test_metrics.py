import json,os,pathlib,tempfile,unittest,sys
import numpy as np
with tempfile.TemporaryDirectory() as temp:
    os.environ['EUFY_ANALYSIS_ROOT']=temp
    os.environ['EUFY_VIDEO_DIR']=temp
    pathlib.Path(temp,'analysis-config.json').write_text(json.dumps({'cutoff':'20260101T000000Z','fixed_cutoff':'20260102T000000Z'}))
    pathlib.Path(temp,'analysis-config.json').chmod(0o600)
    sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'src'))
    import behavior as b
class Metrics(unittest.TestCase):
    def test_missing_container_duration(self):
        self.assertEqual(b.parse_probe({"format":{},"streams":[{"codec_type":"video"},{"codec_type":"audio"}]}),(None,True))
        self.assertEqual(b.parse_probe({"format":{"duration":"299.2"},"streams":[{"codec_type":"video"}]}),(299.2,False))
        self.assertEqual(b.parse_probe({"format":{"duration":"nan"},"streams":[{"codec_type":"video"}]}),(None,False))
        with self.assertRaises(ValueError):b.parse_probe({"streams":[{"codec_type":"audio"}]})
    def test_periodicity(self):
        t=np.arange(150)/b.FPS
        for name,x in [('periodic',.2*np.sin(2*np.pi*t/2)),('stationary',np.zeros(150)),('pulse',.2*np.sin(np.pi*t/30)),('step',np.where(t>=15,.2,0))]:
            a=np.full((150,33,2),np.nan);a[:,15,0]=x
            r,period=b.repeat_score(a)
            if name=='periodic':
                self.assertGreaterEqual(r,.75);self.assertAlmostEqual(period,2,delta=.4)
            else:self.assertLess(r,.75)
    def test_smoothing_no_fill_or_spike(self):
        a=np.zeros((150,33,2),dtype=float);a[50,15,0]=3.;a[60,15,:]=np.nan
        sm=b.smooth_visible(a)
        self.assertEqual(sm[50,15,0],0.)
        self.assertTrue(np.isnan(sm[60,15,0]))
        self.assertEqual(b.support(sm,[15]),147/149)
    def test_quality_mask(self):
        p=np.full((150,33,2),.5);v=np.ones((150,33));p[:,11,0]=.4;p[:,12,0]=.6;p[:,0,1]=.35;p[:,15,1]=.35
        w=b.window_metrics(p,v,np.zeros(150),[],0,150)
        self.assertEqual(w['quality'],'usable')
        v[:,[13,14,15,16]]=0
        w=b.window_metrics(p,v,np.zeros(150),[],0,150)
        self.assertEqual(w['quality'],'insufficient');self.assertIsNone(w['upper_motion'])
    def test_disagreement_not_counted(self):
        w={"quality":"insufficient","quality_reasons":["discordanza_coordinate_pixel"],"camera_phase":"fissa_dichiarata","coverage":1.,"upper_motion":2.,"head_motion":1.}
        self.assertIn("discordanza_tracciamento_da_rivedere",b.classify(w))
        self.assertFalse(b.comparable(w))
        b.score([w])
        self.assertIsNone(w["anomaly_score"])
    def test_score(self):
        base={'camera_phase':'fissa_dichiarata','coverage':1.,'quality':'usable','upper_motion':.1,'head_motion':.03,'torso_shift':.02,'motion_fraction':.01,'repetition':0.}
        rows=[dict(base) for _ in range(25)];rows[-1]['upper_motion']=1.
        rows.append({**base,'camera_phase':'transizione','upper_motion':10.})
        n,_=b.score(rows)
        self.assertEqual(n,26);self.assertIn('upper_motion',rows[-2]['anomaly_reasons'])
        self.assertTrue(all(not w['anomaly_reasons'] for w in rows[:-2]));self.assertIsNone(rows[-1]['anomaly_score'])
        self.assertEqual(b.classify({**base,'coverage':.1,'quality':'insufficient'}),['qualita_insufficiente'])
if __name__=='__main__':unittest.main()
