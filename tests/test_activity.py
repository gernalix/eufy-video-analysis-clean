import pathlib,sys,unittest
import numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/"src"))
import activity as a

def examples():
    result=[]
    for c in (0,1):
        for g in range(4):
            base=(4*c+g)*900
            for i in range(5):
                result.append({"x":np.full(len(a.FIELDS),.15+1.2*c+.002*i),"y":c,"source":f"file-{c}-{g}","group":f"bout-{c}-{g}","t0":base+i*30,"t1":base+i*30+30})
    return result

class ActivityTests(unittest.TestCase):
    def test_insufficient_never_predicts(self):
        status,model=a.evaluate([])
        self.assertFalse(status["ready"]);self.assertIsNone(model)
        self.assertEqual(status["reason"],"insufficient_labels")

    def test_group_validation_on_separated_synthetic_examples(self):
        status,model=a.evaluate(examples())
        self.assertTrue(status["ready"],status)
        self.assertIsNotNone(model)
        self.assertEqual(status["validation"]["fp"],0)
        self.assertEqual(status["validation"]["tp"],20)
        self.assertTrue(np.isnan(a.predict(model,np.full((1,len(a.FIELDS)),100.))[0]))

    def test_shared_sources_merge_groups(self):
        ex=examples()
        ex[0]["source"]=ex[-1]["source"]
        groups=a.linked_groups(ex)
        self.assertEqual(groups[0],groups[-1])
        self.assertEqual(groups[1],groups[-1])

    def test_temporal_leakage_gate(self):
        ex=examples()
        for row in ex:row["t0"]=0;row["t1"]=30
        status,model=a.evaluate(ex)
        self.assertEqual(status["reason"],"insufficient_independent_examples")
        self.assertIsNone(model)

    def test_no_inference_from_low_quality_or_unlabelled(self):
        w={"source":"20260102T000000Z-aaaaaaaa-00000.mkv","start_s":0.,"end_s":30.,"camera_phase":"fissa_dichiarata","quality":"usable",**{k:.1 for k in a.FIELDS},"time_local_estimate":"2026-01-02T12:00:00+01:00","end_local_estimate":"2026-01-02T12:00:30+01:00"}
        sigs={w["source"]:[1,2]}
        self.assertIsNotNone(a.features(w))
        self.assertIsNone(a.features({**w,"quality":"insufficient"}))
        self.assertEqual(a.training_rows([w],{},sigs),[])
        labels={a.key(w):{"label":"target","group":"a","signature":[9,9]}}
        self.assertEqual(a.training_rows([w],labels,sigs),[])
        result=a.select([w],sigs,{})
        self.assertEqual(result["candidate_count"],0)
        self.assertEqual(result["unlabelled_eligible"],1)
        from unittest.mock import patch
        with patch.object(a, "VIDEOS", pathlib.Path("/tmp/fixture")):
            self.assertIn("In attesa di esempi", a.page(result))

    def test_annotation_queue_distinct_sources_and_skip(self):
        rows=[];sigs={}
        for j in range(15):
            source=f"20260102T000000Z-aaaaaaaa-{j:05d}.mkv"
            sigs[source]=[j+1,1767320000000000000+j]
            for i in range(2):
                rows.append({"source":source,"start_s":float(i*30),"end_s":float(i*30+30),"camera_phase":"fissa_dichiarata","quality":"usable",**{k:.01+j*.2+i*.1 for k in a.FIELDS},"time_local_estimate":f"2026-01-02T12:{j:02d}:00+01:00"})
        labels={a.key(rows[0]):{"label":"skip","group":"","signature":sigs[rows[0]["source"]]}}
        q=a.annotation_queue(rows,sigs,labels)
        self.assertEqual(len(q),12)
        self.assertEqual(len({w["source"] for w in q}),12)
        self.assertNotIn(a.key(rows[0]),[a.key(w) for w in q])
        self.assertEqual(q,a.annotation_queue(rows,sigs,labels))
        self.assertTrue(all(isinstance(w["signature"][1],str) for w in q))

    def test_import_batch_validated_all_or_nothing(self):
        w={"source":"20260102T000000Z-aaaaaaaa-00000.mkv","start_s":0.,"end_s":30.,"camera_phase":"fissa_dichiarata","quality":"usable",**{k:.1 for k in a.FIELDS}}
        sigs={w["source"]:[123,1767320000000000001]}
        entry={**a.annotation_queue([w],sigs,{})[0],"label":"target","group":"ep1"}
        batch={"schema":"eufy-activity-annotations-v1","annotations":[entry]}
        labels,count=a.import_batch(batch,[w],sigs,{})
        self.assertEqual(count,1)
        self.assertEqual(labels[a.key(w)]["signature"],sigs[w["source"]])
        self.assertEqual(a.import_batch(batch,[w],sigs,labels)[1],0)
        for bad in ({**entry,"signature":["123","1767320000000000002"]},{**entry,"end_s":29},{**entry,"group":""},{**entry,"label":"other"}):
            with self.assertRaises(ValueError):a.import_batch({**batch,"annotations":[bad]},[w],sigs,labels)
        with self.assertRaises(ValueError):a.import_batch({**batch,"annotations":[entry,entry]},[w],sigs,{})
        self.assertEqual(labels[a.key(w)]["label"],"target")

    def test_skip_not_training_or_candidate(self):
        w={"source":"20260102T000000Z-aaaaaaaa-00000.mkv","start_s":0.,"end_s":30.,"camera_phase":"fissa_dichiarata","quality":"usable",**{k:.1 for k in a.FIELDS}}
        sigs={w["source"]:[1,2]}
        entry={**a.annotation_queue([w],sigs,{})[0],"label":"skip","group":""}
        labels,_=a.import_batch({"schema":"eufy-activity-annotations-v1","annotations":[entry]},[w],sigs,{})
        data=a.select([w],sigs,labels)
        self.assertEqual(data["skipped_windows"],1)
        self.assertEqual(data["unlabelled_eligible"],0)
        self.assertEqual(data["annotation_queue"],[])
        self.assertEqual(a.training_rows([w],labels,sigs),[])

    def test_preview_normalizes_nonzero_timestamp_and_expires(self):
        import tempfile,subprocess,json
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as t:
            root=pathlib.Path(t);videos=root/"videos";videos.mkdir();out=root/"analysis";out.mkdir()
            f=videos/"20260102T000000Z-aaaaaaaa-00000.mkv"
            subprocess.run(["ffmpeg","-nostdin","-v","error","-f","lavfi","-i","testsrc2=160x90:rate=5:duration=4","-c:v","libx264","-threads","1","-output_ts_offset","600",str(f)],check=True,timeout=15)
            def probe(path):
                return json.loads(subprocess.check_output(["ffprobe","-v","error","-show_entries","format=start_time,duration","-of","json",str(path)],timeout=10))["format"]
            self.assertGreater(float(probe(f)["start_time"]),599)
            with patch.object(a,"VIDEOS",videos),patch.object(a,"OUT",out):
                w={"source":f.name,"start_s":1.,"end_s":3.,"signature":[str(n) for n in a.signature(f.name)]}
                data={"annotation_queue":[w]}
                a.prepare_previews(data)
                previews=list((out/"playback-previews").glob("*.mp4"))
                self.assertEqual(len(previews),1)
                target=previews[0]
                self.assertEqual(w["playback_uri"],target.as_uri())
                self.assertAlmostEqual(float(probe(target)["start_time"]),0.,places=2)
                self.assertGreaterEqual(float(probe(target)["duration"]),3.)
                self.assertEqual(target.stat().st_mode & 0o777,0o600)
                original_mtime=target.stat().st_mtime_ns
                a.prepare_previews(data)
                self.assertEqual(target.stat().st_mtime_ns,original_mtime)
                f.unlink()
                a.prepare_previews({"annotation_queue":[]})
                self.assertFalse(target.exists())

if __name__=="__main__":unittest.main()
