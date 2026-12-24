#!/usr/bin/env python3
"""Local Eufy review. Observable motion only; never diagnoses or emergency monitoring."""
import datetime as dt, json, math, os, pathlib, re, subprocess, time, csv, html, fcntl, sys
os.environ.setdefault("OPENBLAS_NUM_THREADS","2")
os.environ.setdefault("OMP_NUM_THREADS","2")
import numpy as np
ROOT=pathlib.Path(os.environ.get("EUFY_ANALYSIS_ROOT",str(pathlib.Path.home()/".local/share/eufy-video-analysis")))
import runpy
catalog=runpy.run_path(str(pathlib.Path(__file__).with_name("private_catalog.py")))
VIDEOS,CUTOFF,FIXED_CUTOFF=catalog["analysis_settings"](ROOT)
OUT=ROOT/"analysis"
OUT.mkdir(mode=0o700,exist_ok=True)
catalog["directory"](OUT)
FPS=5; W,H=640,360; WINDOW=30; VERSION=3
VIS=.5
FLOORS={"upper_motion":.035,"head_motion":.02,"torso_shift":.05,"motion_fraction":.02}
FIELDS=("upper_motion","head_motion","torso_shift","motion_fraction")
def log(*x):print(*x,flush=True)
def atomic(path,data):
    temp=path.with_suffix(path.suffix+".tmp")
    with temp.open("w") as f:f.write(data)
    os.chmod(temp,0o600);os.replace(temp,path)
def candidate_files():
    # Only current/new sessions, never historical files.
    return sorted(p for p in VIDEOS.glob("*.mkv") if p.is_file() and not p.is_symlink() and re.fullmatch(r"\d{8}T\d{6}Z-[0-9a-f]{8}-\d{5}\.mkv",p.name) and p.name[:16]>=CUTOFF)
def finalized(files):
    # Recorder's current FD is authoritative. If inaccessible, conservatively
    # skip latest file and only process quiet older files.
    try:
        pid=int(subprocess.check_output(["systemctl","show","eufy-rtsp-recorder.service","-p","MainPID","--value"],text=True))
        if pid<=0:raise ValueError("recorder not running")
        active=set()
        for x in pathlib.Path(f"/proc/{pid}/fd").iterdir():
            try:active.add(os.readlink(x))
            except FileNotFoundError:pass
        reliable=True
    except (OSError,ValueError,subprocess.SubprocessError):
        reliable=False;active=set()
    now=time.time()
    return [p for p in files if str(p) not in active and now-p.stat().st_mtime>=20 and (reliable or p!=files[-1])]
def signature(p):
    st=p.stat();return [st.st_size,st.st_mtime_ns]
def probe(f):
    p=subprocess.run(["ffprobe","-v","error","-show_entries","stream=codec_type,codec_name:format=duration","-of","json",str(f)],capture_output=True,check=True,timeout=15)
    return parse_probe(json.loads(p.stdout))
def parse_probe(m):
    streams=m.get("streams",[])
    if not any(x.get("codec_type")=="video" for x in streams):raise ValueError("missing video stream")
    try:duration=float(m.get("format",{}).get("duration"))
    except (TypeError,ValueError):duration=None
    if duration is not None and (not math.isfinite(duration) or duration<=0):duration=None
    return duration,any(x.get("codec_type")=="audio" for x in streams)
def command(f):
    return ["ffmpeg","-nostdin","-v","error","-threads","2","-i",str(f),"-an","-vf",f"fps={FPS},scale={W}:{H}","-pix_fmt","rgb24","-f","rawvideo","-"]
def audio_levels(f,has_audio):
    if not has_audio:return []
    p=subprocess.run(["ffmpeg","-nostdin","-v","error","-threads","1","-i",str(f),"-vn","-ac","1","-ar","8000","-f","s16le","-"],capture_output=True,timeout=60,check=True)
    a=np.frombuffer(p.stdout,dtype="<i2").astype(np.float32)/32768
    return [round(float(20*np.log10(max(1e-6,np.sqrt(np.mean(a[i:i+8000]**2))))),1) for i in range(0,len(a),8000) if len(a[i:i+8000])>=4000]
def normalized(points,vis):
    # 2D shoulder-centered/scale/rotation normalized. Reject low confidence,
    # narrow shoulder span and offscreen landmarks. No interpolation.
    valid=(vis>=VIS)&np.all((points>=0)&(points<=1),axis=2)
    xy=points.copy();xy[:,:,0]*=W/H
    left,right=xy[:,11],xy[:,12];axis=right-left;scale=np.linalg.norm(axis,axis=1)
    ok=valid[:,11]&valid[:,12]&(scale>.055)
    unit=axis/np.maximum(scale[:,None],1e-6);ortho=np.stack([-unit[:,1],unit[:,0]],axis=1)
    delta=xy-(left+right)[:,None,:]/2
    a=np.stack([np.sum(delta*unit[:,None,:],axis=2),np.sum(delta*ortho[:,None,:],axis=2)],axis=2)/np.maximum(scale[:,None,None],1e-6)
    a[~(valid&ok[:,None])]=np.nan
    return a,ok
def smooth_visible(a):
    """Three-sample median, only inside uninterrupted valid trajectories."""
    result=a.copy()
    if len(a)<3:return result
    triple=np.stack([a[:-2],a[1:-1],a[2:]])
    good=np.isfinite(triple).all(axis=(0,3))
    med=np.median(triple,axis=0)
    result[1:-1][good]=med[good]
    return result

def support(a,ids):
    valid=np.isfinite(a[:,ids,:]).all(axis=2)
    pair=valid[1:]&valid[:-1]
    return float(pair.mean()) if pair.size else 0.

def speed(a,ids,min_support=.6):
    if support(a,ids)<min_support:return None,None
    d=np.linalg.norm(np.diff(a[:,ids,:],axis=0),axis=2)*FPS
    vals=d[np.isfinite(d)]
    return (float(np.median(vals)),float(np.percentile(vals,90))) if len(vals)>=FPS*5 else (None,None)

def comparable(w):
    return w.get("quality")=="usable"

def repeat_score(a):
    # Require a distinct autocorrelation peak AFTER a trough, not merely
    # short-lag correlation. At least three cycles in a contiguous visible run.
    best=0.; best_period=None
    for j in [0,15,16]:
        for c in range(2):
            x=a[:,j,c];good=np.isfinite(x)
            cuts=np.flatnonzero(np.diff(np.r_[False,good,False]))
            for start,end in zip(cuts[::2],cuts[1::2]):
                if end-start<FPS*12:continue
                z=x[start:end].astype(float)
                t=np.arange(len(z));z-=np.polyval(np.polyfit(t,z,1),t)
                if np.std(z)<.035:continue
                limit=min(int(5*FPS),len(z)//3)
                if limit<4:continue
                cor=[1.]
                for lag in range(1,limit+2):
                    u,w=z[:-lag],z[lag:]
                    cor.append(float(np.corrcoef(u,w)[0,1]) if np.std(u)>=.01 and np.std(w)>=.01 else -1.)
                for lag in range(max(3,int(.6*FPS)),limit+1):
                    r=cor[lag];trough=min(cor[1:lag])
                    if not (np.isfinite(r) and r>=.65 and r>=cor[lag-1] and r>cor[lag+1] and trough<=.15 and r-trough>=.5):
                        continue
                    period=lag/FPS
                    if r>best+.025 or (r>=best-.025 and (best_period is None or period<best_period)):
                        best=r;best_period=period
    return round(best,3),best_period
def classify(w):
    if not comparable(w):return ["qualita_insufficiente"] + (["discordanza_tracciamento_da_rivedere"] if "discordanza_coordinate_pixel" in w.get("quality_reasons",[]) else [])
    tags=[]
    if w["upper_motion"]<.06 and w["head_motion"] is not None and w["head_motion"]<.06 and w["motion_fraction"]<.025:tags.append("movimento_ridotto_soglia_sperimentale")
    if w["upper_motion"]>.45 or (w["head_motion"] is not None and w["head_motion"]>.35):tags.append("movimento_sopra_soglia_sperimentale")
    if w["repetition"]>=.75 and w["upper_motion"]>.07:tags.append("movimento_periodico_candidato")
    if w["torso_shift"] is not None and w["torso_shift"]>.28:tags.append("variazione_posizione_busto")
    return tags or ["nessun_pattern_segnalato"]
def window_metrics(points,vis,motion,audio,start,end):
    p,v=points[start:end],vis[start:end]
    # Stricter confidence mask for derived behavior (raw detections retained).
    raw,ok=normalized(p,np.where(v>=.65,v,0.))
    a=smooth_visible(raw)
    up_support=support(a,[13,14,15,16]);head_support=support(a,[0])
    _,upper=speed(a,[13,14,15,16]);_,head=speed(a,[0])
    _,raw_upper=speed(raw,[13,14,15,16])
    torso=(p[:,11]+p[:,12])/2
    torso[~ok]=np.nan
    finite=torso[np.isfinite(torso).all(axis=1)]
    coverage=float(np.mean(ok));seconds=(end-start)/FPS
    reasons=[]
    if seconds<20:reasons.append("finestra_breve")
    if coverage<.7:reasons.append("spalle_non_affidabili")
    if up_support<.6 or upper is None:reasons.append("arti_superiori_non_affidabili")
    if head_support<.7 or head is None:reasons.append("testa_non_affidabile")
    motion_fraction=float(np.mean(motion[start:end]))
    # Conservative discordance screen calibrated against visual examples.
    # Small real movements may also trigger it; route to review, not "noise".
    if upper is not None and raw_upper is not None and upper>=.8 and raw_upper>=1.5*upper and motion_fraction<.01:
        reasons.append("discordanza_coordinate_pixel")
    quality="usable" if not reasons else "insufficient"
    shift=float(np.linalg.norm(np.percentile(finite,90,axis=0)-np.percentile(finite,10,axis=0))) if coverage>=.7 and len(finite)>=FPS*5 else None
    repeat,period=repeat_score(a) if quality=="usable" else (0,None)
    avals=audio[int(start/FPS):int(math.ceil(end/FPS))]
    w={"start_s":round(start/FPS,2),"end_s":round(end/FPS,2),"coverage":round(coverage,3),"quality":quality,"quality_reasons":reasons,"upper_support":round(up_support,3),"head_support":round(head_support,3),"upper_motion_raw":raw_upper,"upper_motion":upper,"head_motion":head,"torso_shift":shift,"motion_fraction":motion_fraction,"repetition":repeat,"repetition_period_s":period,"audio_rms_dbfs_median":float(np.median(avals)) if avals else None,"audio_rms_dbfs_p95":float(np.percentile(avals,95)) if avals else None,"audio_seconds":len(avals)}
    w["labels"]=classify(w)
    return w
def analyze(f,model):
    import cv2
    import mediapipe as mp

    cv2.setNumThreads(1)
    sig=signature(f);duration,has_audio=probe(f)
    if duration is not None and duration<1:raise ValueError("short/empty segment")
    points=[];vis=[];motion=[];prev=None
    with subprocess.Popen(command(f),stdout=subprocess.PIPE,stderr=subprocess.DEVNULL) as proc:
        while True:
            raw=proc.stdout.read(W*H*3)
            if len(raw)!=W*H*3:break
            frame=np.frombuffer(raw,np.uint8).reshape(H,W,3)
            res=model.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=np.ascontiguousarray(frame)))
            if res.pose_landmarks:
                lm=res.pose_landmarks[0];points.append([[p.x,p.y] for p in lm]);vis.append([p.visibility or 0 for p in lm])
            else:points.append([[np.nan,np.nan]]*33);vis.append([0.]*33)
            g=cv2.cvtColor(frame,cv2.COLOR_RGB2GRAY)[60:350,100:560].astype(np.int16)
            if prev is None:motion.append(0.)
            else:
                diff=g-prev;diff-=int(np.median(diff));motion.append(float(np.mean(np.abs(diff)>15)))
            prev=g
        if proc.wait()!=0:raise RuntimeError("video decode failed")
    if len(points)<FPS or signature(f)!=sig:raise RuntimeError("segment changed while reading")
    duration_basis="container" if duration is not None else "decoded_video_samples"
    if duration is None:duration=len(points)/FPS
    elif abs(len(points)/FPS-duration)>max(3,duration*.05):raise RuntimeError("duration mismatch")
    a=np.asarray(points,np.float32);v=np.asarray(vis,np.float32);m=np.asarray(motion,np.float32)
    audio=audio_levels(f,has_audio)
    windows=[window_metrics(a,v,m,audio,i,min(i+WINDOW*FPS,len(a))) for i in range(0,len(a),WINDOW*FPS) if min(WINDOW*FPS,len(a)-i)>=FPS*10]
    out={"version":VERSION,"source":f.name,"signature":sig,"duration_s":duration,"duration_basis":duration_basis,"audio":has_audio,"samples":len(a),"fps":FPS,"detected_samples":int(np.sum(np.any(v>=VIS,axis=1))),"windows":windows}
    # Store compact coordinate arrays, with no images or audio copies.
    tmp=OUT/(f.stem+".npz.tmp")
    with tmp.open("wb") as fp:np.savez_compressed(fp,xy=a,visibility=v,frame_motion=m)
    os.replace(tmp,OUT/(f.stem+".npz"))
    atomic(OUT/(f.stem+".json"),json.dumps(out,allow_nan=False))
    return out
def refresh_metrics(f,r):
    # Reuse coordinates already computed by v1; never decode video again
    # merely to update the interpretation of unchanged source data.
    with np.load(OUT/(f.stem+".npz"),allow_pickle=False) as a:
        points=a["xy"];vis=a["visibility"];motion=a["frame_motion"]
    if len(points)!=r["samples"] or points.shape[1:]!=(33,2) or vis.shape!=(len(points),33) or len(motion)!=len(points):
        raise ValueError("cached coordinates shape mismatch")
    audio=audio_levels(f,r["audio"])
    r["windows"]=[window_metrics(points,vis,motion,audio,i,min(i+WINDOW*FPS,len(points))) for i in range(0,len(points),WINDOW*FPS) if min(WINDOW*FPS,len(points)-i)>=FPS*10]
    r["version"]=VERSION
    atomic(OUT/(f.stem+".json"),json.dumps(r,allow_nan=False))
    return r

def score(allrows):
    # Do not mix moving and fixed-camera views. Current archive is NOT
    # a sober baseline. Report exploratory relative scores only.
    baseline={}
    for phase in ("transizione","fissa_dichiarata"):
        subset=[w for w in allrows if w["camera_phase"]==phase]
        good=[w for w in subset if comparable(w)]
        baselines={}
        if len(good)>=20:
            for field in FIELDS:
                vals=[w[field] for w in good if w[field] is not None]
                if len(vals)>=20:
                    med=float(np.median(vals));mad=float(np.median(np.abs(np.asarray(vals)-med)))
                    baselines[field]=(med,max(FLOORS[field],1.4826*mad))
        baseline[phase]={"eligible_windows":len(good),"metrics":baselines}
        for w in subset:
            w["anomaly_score"]=None;w["anomaly_reasons"]=[]
            if not comparable(w):continue
            # Frame differences and absolute torso position cannot be
            # trusted across camera movements in the transitional phase.
            scores={k:(w[k]-med)/scale for k,(med,scale) in baselines.items() if w[k] is not None and (phase!="transizione" or k in ("upper_motion","head_motion"))}
            if scores:
                w["anomaly_score"]=round(max(0,*scores.values()),3)
                w["anomaly_reasons"]=[k for k,z in scores.items() if z>=3.5]
    return sum(v["eligible_windows"] for v in baseline.values()),baseline
def reports(records):
    rows=[]
    for r in records:
        for w in r["windows"]:
            # Estimated wall clock: final write minus container duration. Not
            # an exact camera timestamp (clock drift and muxing delay).
            start_epoch=r["signature"][1]/1e9-r["duration_s"]
            start_local=dt.datetime.fromtimestamp(start_epoch+w["start_s"]).astimezone().isoformat(timespec="seconds")
            end_local=dt.datetime.fromtimestamp(start_epoch+w["end_s"]).astimezone().isoformat(timespec="seconds")
            rows.append({"source":r["source"],"camera_phase":"fissa_dichiarata" if r["source"][:16]>=FIXED_CUTOFF else "transizione","time_local_estimate":start_local,"end_local_estimate":end_local,"time_basis":"file_mtime_minus_duration",**w})
    n,baseline=score(rows)
    counts={}
    for w in rows:
        for label in w["labels"]:counts[label]=counts.get(label,0)+1
    flagged=sorted([w for w in rows if w["anomaly_reasons"]],key=lambda x:-(x["anomaly_score"] or 0))
    quality={phase:{"total":sum(w["camera_phase"]==phase for w in rows),"usable":sum(w["camera_phase"]==phase and comparable(w) for w in rows),"usable_seconds":round(sum(w["end_s"]-w["start_s"] for w in rows if w["camera_phase"]==phase and comparable(w)),1)} for phase in ("transizione","fissa_dichiarata")}
    data={"metric_version":VERSION,"quality_by_phase":quality,"generated_at":dt.datetime.now(dt.timezone.utc).isoformat(),"cutoff":CUTOFF,"segments":len(records),"samples":sum(r["samples"] for r in records),"audio_segments":sum(r["audio"] for r in records),"coverage":sum(r["detected_samples"] for r in records)/max(1,sum(r["samples"] for r in records)),"baseline_windows":n,"baseline_kind":"separate_camera_phases_current_archive_not_sober","fixed_cutoff":FIXED_CUTOFF,"labels":counts,"anomaly_windows":len(flagged),"baseline":baseline,"windows":rows}
    atomic(OUT/"report.json",json.dumps(data,indent=2,allow_nan=False))
    cols=["source","camera_phase","time_local_estimate","end_local_estimate","time_basis","start_s","end_s","coverage","quality","quality_reasons","upper_support","head_support","upper_motion_raw","audio_rms_dbfs_p95","audio_seconds","labels","upper_motion","head_motion","torso_shift","motion_fraction","repetition","repetition_period_s","audio_rms_dbfs_median","anomaly_score","anomaly_reasons"]
    import io
    buf=io.StringIO();writer=csv.DictWriter(buf,fieldnames=cols);writer.writeheader()
    for w in rows:writer.writerow({k:(";".join(w[k]) if isinstance(w[k],list) else w[k]) for k in cols})
    atomic(OUT/"timeline.csv",buf.getvalue())
    # The sequential review stage publishes the shared human-readable HTML.
    # This stage only writes the authoritative numeric exports.
    log("REPORT",len(records),"segments",data["samples"],"samples",len(rows),"windows",len(flagged),"relative anomalies",counts)
def main():
    os.umask(0o077)
    with (OUT/".lock").open("a") as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return
        files=candidate_files();ready=finalized(files)
        # Match derivative retention to source files.
        keep={p.stem for p in files}
        for x in OUT.iterdir():
            if re.fullmatch(r"\d{8}T\d{6}Z-[0-9a-f]{8}-\d{5}\.(json|npz)",x.name) and x.stem not in keep:x.unlink()
        records=[];todo=[]
        for f in ready:
            result=OUT/(f.stem+".json")
            try:
                r=json.loads(result.read_text())
                if r["signature"]==signature(f) and (OUT/(f.stem+".npz")).exists():
                    if r["version"]==VERSION:records.append(r);continue
                    if r["version"] in (1,2) and VERSION==3:
                        records.append(refresh_metrics(f,r));log("REFRESHED");continue
            except (OSError,ValueError,KeyError):pass
            todo.append(f)
        failures=0
        if todo:
            import mediapipe as mp

            opts=mp.tasks.vision.PoseLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(ROOT/"pose_landmarker_lite.task")),running_mode=mp.tasks.vision.RunningMode.IMAGE,num_poses=1)
            # Limit a single run so periodic service doesn't monopolize CPU.
            with mp.tasks.vision.PoseLandmarker.create_from_options(opts) as model:
                for f in todo[:12]:
                    t=time.monotonic()
                    try:
                        r=analyze(f,model);records.append(r)
                        log("ANALYZED",r["samples"],"audio",r["audio"],"seconds",round(time.monotonic()-t,2))
                    except (OSError,RuntimeError,ValueError,subprocess.SubprocessError) as e:
                        failures+=1;log("FAILED",type(e).__name__)
        reports(sorted(records,key=lambda r:r["source"]))
        if failures:raise SystemExit(1)
if __name__=="__main__":main()
