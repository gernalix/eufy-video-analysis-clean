import pathlib,sys,unittest,copy,tempfile,json
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/"src"))
import review as r
def window(i=0,source="20260102T000000Z-aaaaaaaa-00000.mkv",phase="fissa_dichiarata",coverage=.9):
    return {"source":source,"camera_phase":phase,"start_s":float(i*30),"end_s":float((i+1)*30),"coverage":coverage,"quality":"usable" if coverage>=.7 else "insufficient","upper_motion":.1,"head_motion":.03,"torso_shift":.02,"motion_fraction":.01,"labels":["nessun_pattern_segnalato"],"anomaly_score":None,"anomaly_reasons":[],"audio_rms_dbfs_median":-50,"audio_rms_dbfs_p95":-45,"audio_seconds":30}
class ReviewTests(unittest.TestCase):
    def test_no_inferred_state_or_reference(self):
        rows,live,ref=r.annotate({"windows":[window()]},{},{},{})
        self.assertEqual(rows[0]["state"],"unknown");self.assertFalse(ref["ready"]);self.assertIsNone(rows[0]["baseline_score"])
    def test_owner_reference_only(self):
        w=[window(i,f"20260102T000000Z-aaaaaaaa-{j:05d}.mkv") for j in range(3) for i in range(20)]
        self.assertTrue(r.fit_reference(w)["ready"]);self.assertFalse(r.fit_reference(w[:59])["ready"])
        self.assertFalse(r.fit_reference([{**x,"camera_phase":"transizione"} for x in w])["ready"])
        sigs={x["source"]:[1,2] for x in w};labels={r.rowkey(x):{"state":"baseline","signature":[1,2]} for x in w}
        target={**window(source="20260102T000000Z-aaaaaaaa-00004.mkv"),"upper_motion":1.}
        rows,live,ref=r.annotate({"windows":w+[target]},labels,sigs,{})
        self.assertTrue(live["ready"]);self.assertIn("upper_motion",rows[-1]["baseline_reasons"]);self.assertTrue(all(x["baseline_score"] is None for x in rows[:-1]))
        self.assertEqual(r.live_label(w[0],labels,{w[0]["source"]:[9,9]}),"unknown")
    def test_episode_budget_and_visibility(self):
        a=window();b={**window(1),"anomaly_score":9,"anomaly_reasons":["head_motion"]}
        c=window(source="20260102T000000Z-aaaaaaaa-00001.mkv",coverage=.1)
        d=window(source="20260102T000000Z-aaaaaaaa-00002.mkv",phase="transizione")
        self.assertEqual([x["start_s"] for x in r.choose([a,b,c,d])],[30.])
    def test_audio_events_are_relative_and_independent_of_pose(self):
        rows=[window(i) for i in range(20)]
        rows[-1]["audio_rms_dbfs_p95"]=-20
        rows[-1]["coverage"]=0
        r.audio_candidates(rows)
        self.assertGreater(rows[-1]["audio_relative_score"],3.5)
        self.assertTrue(all("audio_relative_score" not in w for w in rows[:-1]))
        self.assertNotIn(570.,[w["start_s"] for w in r.choose(rows)])
    def test_closed_posture_schema(self):
        self.assertEqual(r.parse_posture(" SEATED\n"),"SEATED")
        for text in ["talking on the phone","SEATED talking","", "SEATED, STANDING"]:
            with self.assertRaises(RuntimeError):r.parse_posture(text)
    def test_disagreement_is_review_not_reference(self):
        x={**window(),"quality":"insufficient","quality_reasons":["discordanza_coordinate_pixel"]}
        self.assertFalse(r.eligible(x));self.assertTrue(r.caption_eligible(x))
    def test_quality_exclusion_and_stale_reference(self):
        x={**window(),"quality":"insufficient"}
        self.assertFalse(r.eligible(x));self.assertEqual(r.choose([x]),[])
        rows,_,ref=r.annotate({"windows":[window()]},{},{},{"ready":True,"metric_version":2,"metrics":{"upper_motion":[.1,.035]}})
        self.assertFalse(ref["ready"])
    def test_frozen_reference_explicit(self):
        ref={"ready":True,"metric_version":3,"metrics":{"upper_motion":[.1,.035]}}
        rows,_,used=r.annotate({"windows":[{**window(),"upper_motion":.9}]},{},{},ref)
        self.assertTrue(used["ready"]);self.assertIn("upper_motion",rows[0]["baseline_reasons"])
    def test_dashboard_empty(self):
        import pathlib
        page=r.dashboard_html({"windows":[]},{"episodes":[]},pathlib.Path("/tmp"))
        self.assertIn("Non ancora disponibile",page)
        self.assertIn("Nessun episodio prioritario",page)
        self.assertIn("Nessuna finestra a camera fissa",page)
    def test_dashboard_safe_and_readable(self):
        import pathlib
        w={**window(),"time_local_estimate":"2026-01-02T12:00:00+01:00","end_local_estimate":"2026-01-02T12:00:30+01:00","selection":["verifica_visiva"],"state":"unknown"}
        page=r.dashboard_html({"windows":[w],"segments":1},{"episodes":[w],"verified_observations":{r.rowkey(w):{"note":"<script>bad()</script>"}},"semantic":{r.rowkey(w):{"posture":"SEATED"}}},pathlib.Path("/tmp"))
        self.assertIn("02/01/2026 · 12:00:00–12:00:30",page)
        self.assertIn("Apri video originale",page)
        self.assertIn("Stima AI della postura",page)
        self.assertIn("&lt;script&gt;bad()",page)
        self.assertNotIn("<script>bad()",page)
        self.assertNotIn("qualita_tracciamento_da_rivedere",page)
        self.assertIn("timeline.csv",page)
        self.assertIn('href="continuity.html"',page)
if __name__=="__main__":unittest.main()
