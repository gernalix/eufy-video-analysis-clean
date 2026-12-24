#!/usr/bin/env python3
"""Local classifier for an owner-annotated activity, using numeric motion only."""
import argparse, datetime as dt, fcntl, hashlib, html, json, math, os, pathlib, re, subprocess, tempfile
import numpy as np

ROOT=pathlib.Path(os.environ.get("EUFY_ANALYSIS_ROOT",str(pathlib.Path.home()/".local/share/eufy-video-analysis")))
VIDEOS=None
OUT=ROOT/"analysis"
LABELS=ROOT/"activity-labels.json"
NAME=re.compile(r"\d{8}T\d{6}Z-[0-9a-f]{8}-\d{5}\.mkv")
FIELDS=("upper_motion","head_motion","torso_shift","motion_fraction","repetition")
VERSION=3
METRIC_VERSION=3
MIN_WINDOWS=20
MIN_GROUPS=4
PURGE_SECONDS=120
POS_THRESHOLD=.75
NEG_THRESHOLD=.25

def read(path,default):
    try:return json.loads(path.read_text())
    except FileNotFoundError:return default

def atomic(path,text):
    with tempfile.NamedTemporaryFile(mode="w",dir=path.parent,delete=False) as f:
        f.write(text);name=f.name
    os.chmod(name,0o600);os.replace(name,path)

def save(path,data):
    atomic(path,json.dumps(data,indent=2,allow_nan=False))

def key(w):
    return f'{w["source"]}:{w["start_s"]:.2f}'

def signature(source):
    if not NAME.fullmatch(source):raise ValueError("invalid source")
    f=VIDEOS/source
    if f.is_symlink() or not f.is_file():raise ValueError("missing source")
    st=f.stat()
    return [st.st_size,st.st_mtime_ns]

def load():
    report=read(OUT/"report.json",{})
    if report.get("metric_version")!=METRIC_VERSION:raise ValueError("missing or incompatible motion report")
    sigs={}
    for source in {w["source"] for w in report["windows"]}:
        try:
            sig=signature(source)
            meta=read(OUT/(pathlib.Path(source).stem+".json"),{})
            if meta.get("signature")==sig and meta.get("version")==METRIC_VERSION:sigs[source]=sig
        except (OSError,ValueError):continue
    return [w for w in report["windows"] if w["source"] in sigs],sigs

def retained(labels):
    out={}
    for k,v in labels.items():
        try:
            if signature(k.rsplit(":",1)[0])==v["signature"]:out[k]=v
        except (OSError,ValueError,KeyError):pass
    return out

def timestamp(value):
    a=dt.datetime.fromisoformat(value)
    if a.tzinfo is None:raise ValueError("timezone offset required")
    return a.timestamp()

def features(w):
    # Missing or discordant motion is not negative evidence.
    if w.get("camera_phase")!="fissa_dichiarata" or w.get("quality")!="usable" or w.get("end_s",0)-w.get("start_s",0)<20:return None
    try:
        x=np.array([w[k] for k in FIELDS],dtype=float)
        if not np.isfinite(x).all() or np.any(x<0):return None
        return np.log1p(x)
    except (KeyError,TypeError,ValueError):return None

def training_rows(rows,labels,sigs):
    examples=[]
    for w in rows:
        entry=labels.get(key(w),{})
        if entry.get("label") not in ("target","other") or entry.get("signature")!=sigs.get(w["source"]):continue
        x=features(w)
        if x is None:continue
        try:t0=timestamp(w["time_local_estimate"]);t1=timestamp(w["end_local_estimate"])
        except (KeyError,ValueError,TypeError):continue
        if not math.isfinite(t0) or not math.isfinite(t1) or t1<=t0:continue
        examples.append({"x":x,"y":int(entry["label"]=="target"),"source":w["source"],"group":entry["group"],"t0":t0,"t1":t1})
    return examples

def linked_groups(examples):
    # Same annotated bout OR same source file must stay together in CV.
    parents=list(range(len(examples)))
    def root(i):
        while parents[i]!=i:
            parents[i]=parents[parents[i]];i=parents[i]
        return i
    seen={}
    for i,r in enumerate(examples):
        for tag in (("group",r["group"]),("source",r["source"])):
            if tag in seen:parents[root(i)]=root(seen[tag])
            else:seen[tag]=i
    return np.array([root(i) for i in range(len(examples))])

def fit(x,y,groups):
    center=x.mean(axis=0);scale=np.maximum(x.std(axis=0),.02)
    z=np.clip((x-center)/scale,-5,5)
    a=np.column_stack((np.ones(len(z)),z))
    weights=np.zeros(len(y))
    for c in (0,1):
        gs=np.unique(groups[y==c])
        if not len(gs):raise ValueError("one class")
        for g in gs:
            idx=(y==c)&(groups==g)
            weights[idx]=.5/(len(gs)*int(idx.sum()))
    coef=np.zeros(a.shape[1]);penalty=np.diag([0.]+[.025]*(a.shape[1]-1))
    for _ in range(35):
        prob=1/(1+np.exp(-np.clip(a@coef,-35,35)))
        grad=a.T@(weights*(prob-y))+penalty@coef
        hessian=a.T@((weights*prob*(1-prob))[:,None]*a)+penalty+np.eye(len(coef))*1e-8
        step=np.linalg.solve(hessian,grad)
        coef-=step
        if np.linalg.norm(step)<1e-6:break
    return center,scale,coef

def predict(model,x):
    center,scale,coef=model
    z=(x-center)/scale
    supported=np.max(np.abs(z),axis=1)<=5
    a=np.column_stack((np.ones(len(z)),np.clip(z,-5,5)))
    scores=1/(1+np.exp(-np.clip(a@coef,-35,35)))
    scores[~supported]=np.nan
    return scores

def decision(scores):
    return np.where(scores>=POS_THRESHOLD,1,np.where(scores<=NEG_THRESHOLD,0,-1))

def evaluate(examples):
    n=len(examples)
    y=np.array([r["y"] for r in examples],dtype=int)
    groups=linked_groups(examples)
    counts={str(c):{"windows":int((y==c).sum()),"groups":len(set(groups[y==c]))} for c in (0,1)}
    result={"ready":False,"reason":"insufficient_labels","classes":counts,"validation":None}
    if any(c["windows"]<MIN_WINDOWS or c["groups"]<MIN_GROUPS for c in counts.values()):return result,None
    # Bounded computation; do not silently drop groups or train unvalidated.
    if len(set(groups))>100 or n>15000:
        result["reason"]="validation_budget";return result,None
    x=np.stack([r["x"] for r in examples])
    starts=np.array([r["t0"] for r in examples]);ends=np.array([r["t1"] for r in examples])
    oof=np.full(n,np.nan)
    for g in np.unique(groups):
        test=groups==g;train=~test
        # Exclude temporal neighbors too, even across segment boundaries.
        for i in np.flatnonzero(test):
            train &= (ends < starts[i]-PURGE_SECONDS)|(starts > ends[i]+PURGE_SECONDS)
        if any(int((train&(y==c)).sum())<10 or len(set(groups[train&(y==c)]))<2 for c in (0,1)):
            result["reason"]="insufficient_independent_examples";return result,None
        oof[test]=predict(fit(x[train],y[train],groups[train]),x[test])
    p=decision(oof)
    tp=int(((p==1)&(y==1)).sum());fp=int(((p==1)&(y==0)).sum())
    tn=int(((p==0)&(y==0)).sum());fn=int(((p==0)&(y==1)).sum())
    precision=tp/max(1,tp+fp);recall=tp/int((y==1).sum());specificity=tn/int((y==0).sum())
    hit_groups=len(set(groups[(p==1)&(y==1)]))
    result["validation"]={"scheme":"leave-linked-group-out; 120s temporal purge","tp":tp,"fp":fp,"tn":tn,"fn":fn,"abstentions":int((p==-1).sum()),"precision":round(precision,3),"recall":round(recall,3),"specificity":round(specificity,3),"positive_groups_hit":hit_groups}
    # These are conservative engineering gates, NOT a validated medical or activity accuracy claim.
    result["ready"]=tp+fp>=10 and precision>=.8 and recall>=.6 and specificity>=.8 and hit_groups>=3
    result["reason"]="experimental_validation_pass" if result["ready"] else "validation_failed"
    return result,fit(x,y,groups) if result["ready"] else None

def select(rows,sigs,labels):
    examples=training_rows(rows,labels,sigs)
    result,model=evaluate(examples)
    declared={c:{"windows":0,"seconds":0.,"usable":0} for c in ("target","other")}
    eligible=[]
    for w in rows:
        v=labels.get(key(w),{})
        if v.get("signature")==sigs.get(w["source"]) and v.get("label") in declared:
            c=declared[v["label"]];c["windows"]+=1;c["seconds"]+=w["end_s"]-w["start_s"];c["usable"]+=int(features(w) is not None)
        elif v.get("signature")==sigs.get(w["source"]) and v.get("label")=="skip":continue
        elif features(w) is not None:eligible.append(w)
    candidates=[]
    if model is not None and eligible:
        scores=predict(model,np.stack([features(w) for w in eligible]))
        for w,s in zip(eligible,scores):
            if np.isfinite(s) and s>=POS_THRESHOLD:
                candidates.append({"source":w["source"],"start_s":w["start_s"],"end_s":w["end_s"],"time_local_estimate":w.get("time_local_estimate"),"score":round(float(s),3)})
    candidates.sort(key=lambda r:-r["score"])
    return {"version":VERSION,"generated_at":dt.datetime.now(dt.timezone.utc).isoformat(),"labelled":declared,"evaluation":result,"unlabelled_eligible":len(eligible),"retained_windows":len(rows),"candidate_count":len(candidates),"candidates":candidates[:50],"annotation_queue":annotation_queue(rows,sigs,labels),"annotation_groups":sorted({v["group"] for v in labels.values() if v.get("label") in ("target","other") and v.get("group")}),"skipped_windows":sum(v.get("label")=="skip" for v in labels.values())}

def annotation_queue(rows,sigs,labels,limit=12):
    """Diverse numeric windows for human review, never predictions or new labels."""
    pool=[];known=[]
    for w in rows:
        x=features(w)
        sig=sigs.get(w["source"])
        if x is None or sig is None:continue
        entry=labels.get(key(w),{})
        if entry.get("signature")==sig:
            if entry.get("label") in ("target","other"):known.append(x)
            if entry.get("label") in ("target","other","skip"):continue
        pool.append((w,x))
    if not pool:return []
    pool.sort(key=lambda p:(p[0]["source"],p[0]["start_s"]))
    x=np.stack([p[1] for p in pool]);scale=np.maximum(x.std(axis=0),.02)
    center=x.mean(axis=0)
    z=(x-center)/scale
    # Farthest-first, using already labelled examples as anchors.
    distance=np.full(len(pool),np.inf)
    for ref in known:
        distance=np.minimum(distance,np.sum((z-(ref-center)/scale)**2,axis=1))
    if not known:distance=-np.sum(z*z,axis=1)
    used=set();chosen=[]
    for _ in range(min(limit,len(pool))):
        available=[i for i,(w,_) in enumerate(pool) if w["source"] not in used]
        if not available:break
        i=max(available,key=lambda j:distance[j])
        w=pool[i][0];used.add(w["source"])
        chosen.append({"source":w["source"],"start_s":w["start_s"],"end_s":w["end_s"],
                       "time_local_estimate":w.get("time_local_estimate"),
                       "signature":[str(n) for n in sigs[w["source"]]]})
        d=np.sum((z-z[i])**2,axis=1)
        distance=d if not known and len(chosen)==1 else np.minimum(distance,d)
    return sorted(chosen,key=lambda w:(w.get("time_local_estimate") or "",w["source"],w["start_s"]))

def import_batch(data,rows,sigs,labels):
    """Validate all entries before touching labels; stale/conflicting batches fail."""
    if not isinstance(data,dict) or data.get("schema")!="eufy-activity-annotations-v1":raise ValueError("invalid annotation batch schema")
    batch=data.get("annotations")
    if not isinstance(batch,list) or not 1<=len(batch)<=100:raise ValueError("annotation batch must contain 1–100 windows")
    lookup={key(w):w for w in rows}
    result=dict(labels);seen=set();changed=0
    for a in batch:
        if not isinstance(a,dict):raise ValueError("invalid annotation entry")
        source=a.get("source");start=a.get("start_s");end=a.get("end_s")
        if not isinstance(source,str) or not NAME.fullmatch(source):raise ValueError("invalid annotation source")
        if any(type(v) not in (int,float) or not math.isfinite(v) for v in (start,end)):raise ValueError("invalid annotation offsets")
        k=key(a);w=lookup.get(k);sig=sigs.get(source)
        if k in seen:raise ValueError("duplicate annotation window")
        seen.add(k)
        if w is None or sig is None or a.get("signature")!=[str(n) for n in sig] or start!=w["start_s"] or end!=w["end_s"] or features(w) is None:
            raise ValueError("stale or ineligible annotation window")
        label=a.get("label");group=a.get("group","")
        if label not in ("target","other","skip"):raise ValueError("invalid annotation label")
        if label=="skip":group=""
        elif not isinstance(group,str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}",group):raise ValueError("group required for known activity")
        entry={"label":label,"group":group,"signature":sig}
        if k in result and result[k]!=entry:raise ValueError("conflicting existing annotation; use mark --label unknown first")
        if result.get(k)!=entry:result[k]=entry;changed+=1
    return result,changed

PREVIEW_LIMIT=24
PREVIEW_BYTES=1024**3
PREVIEW_SOURCE_LIMIT=128*1024**2
PREVIEW_NAME=re.compile(r"(?P<stem>\d{8}T\d{6}Z-[0-9a-f]{8}-\d{5})-(?P<digest>[a-f0-9]{20})\.mp4")

def preview_name(source,sig):
    digest=hashlib.sha256(json.dumps([source,sig,"mp4-v1"],separators=(",",":")).encode()).hexdigest()[:20]
    return pathlib.Path(source).stem+"-"+digest+".mp4"

def preview_files(directory):
    return [p for p in directory.iterdir() if PREVIEW_NAME.fullmatch(p.name) and p.is_file() and not p.is_symlink()]

def make_preview(w,directory):
    source=w["source"]
    sig=signature(source)
    if w["signature"]!=[str(n) for n in sig]:raise ValueError("source changed")
    if not 0<sig[0]<=PREVIEW_SOURCE_LIMIT:raise ValueError("source exceeds preview limit")
    target=directory/preview_name(source,sig)
    if target.is_symlink():raise ValueError("ambiguous preview path")
    if target.is_file() and 0<target.stat().st_size<=PREVIEW_SOURCE_LIMIT+2*1024**2:
        return target
    with tempfile.NamedTemporaryFile(dir=directory,prefix=".preview-",suffix=".mp4",delete=False) as f:temp=pathlib.Path(f.name)
    try:
        subprocess.run(["ffmpeg","-nostdin","-v","error","-threads","1","-y","-i",str(VIDEOS/source),
                        "-map","0:v:0","-map","0:a:0?","-c","copy","-movflags","+faststart",str(temp)],
                        stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,check=True,timeout=30)
        p=subprocess.run(["ffprobe","-v","error","-show_entries","format=start_time,duration:stream=codec_type,start_time","-of","json",str(temp)],
                         capture_output=True,check=True,timeout=10)
        meta=json.loads(p.stdout);video=next(x for x in meta["streams"] if x["codec_type"]=="video")
        start=float(video["start_time"]);duration=float(meta["format"]["duration"])
        if not math.isfinite(start) or abs(start)>.2 or not math.isfinite(duration) or duration<w["end_s"]-.2:
            raise ValueError("preview timeline invalid")
        if signature(source)!=sig or not 0<temp.stat().st_size<=PREVIEW_SOURCE_LIMIT+2*1024**2:raise ValueError("preview source changed or size invalid")
        temp.chmod(0o600);os.replace(temp,target)
        return target
    finally:temp.unlink(missing_ok=True)

def prepare_previews(data):
    """Bounded private stream-copy cache. Original MKV files are never changed."""
    directory=OUT/"playback-previews"
    directory.mkdir(mode=0o700,exist_ok=True)
    if directory.is_symlink() or directory.stat().st_uid!=os.getuid():raise ValueError("untrusted preview directory")
    directory.chmod(0o700)
    # Remove only our own generated files when their source disappears or changes.
    for p in preview_files(directory):
        match=PREVIEW_NAME.fullmatch(p.name);source=match["stem"]+".mkv"
        try:valid=p.name==preview_name(source,signature(source))
        except (OSError,ValueError):valid=False
        if not valid:p.unlink()
    protected=set()
    for w in data.get("annotation_queue",[]):
        w.pop("playback_uri",None)
        try:
            sig=signature(w["source"]);expected=directory/preview_name(w["source"],sig)
            if not expected.is_file():
                # Reserve before writing; preserve current batch and evict oldest previous previews.
                reserve=sig[0]+2*1024**2
                files=preview_files(directory)
                while len(files)>=PREVIEW_LIMIT or sum(p.stat().st_size for p in files)+reserve>PREVIEW_BYTES:
                    old=min((p for p in files if p not in protected),key=lambda p:p.stat().st_mtime_ns,default=None)
                    if old is None:raise ValueError("preview cache budget")
                    old.unlink();files.remove(old)
            path=make_preview(w,directory);protected.add(path)
            w["playback_uri"]=path.as_uri()
        except (OSError,ValueError,KeyError,StopIteration,subprocess.SubprocessError):
            w["playback_error"]="preview_unavailable"
    # Enforce the cap even for previously existing entries.
    files=preview_files(directory)
    while len(files)>PREVIEW_LIMIT or sum(p.stat().st_size for p in files)>PREVIEW_BYTES:
        old=min((p for p in files if p not in protected),key=lambda p:p.stat().st_mtime_ns,default=None)
        if old is None:break
        old.unlink();files.remove(old)


def queue_panel(data):
    # Only local file paths and metadata. Nanosecond signatures stay strings in JS.
    queue=[{**w,"uri":(VIDEOS/w["source"]).as_uri()} for w in data.get("annotation_queue",[])]
    payload=json.dumps({"queue":queue,"groups":data.get("annotation_groups",[])},ensure_ascii=True,allow_nan=False).replace("<",r"\u003c").replace(">",r"\u003e").replace("&",r"\u0026")
    return r'''<section id="annotation-queue"><h2>Coda di annotazione</h2>
<p>Guarda al massimo 12 finestre selezionate per diversità dei movimenti, non perché siano state riconosciute come attività obiettivo. Usa le registrazioni già disponibili; non occorre creare nuovi episodi. Riproduzione locale tramite anteprima MP4 con timestamp normalizzati, senza ricodifica. L’originale rimane invariato.</p>
<div id="queue-empty" hidden>Nessuna finestra utilizzabile non ancora rivista.</div>
<div id="queue-controls" hidden>
<p id="clip-title" style="font-weight:600"></p>
<video id="clip" controls playsinline preload="metadata" style="width:100%;max-height:60vh;background:#111;border-radius:8px"></video>
<p id="clip-status" role="status"></p>
<div class="queue-actions"><button id="previous">← Precedente</button><button id="replay">Rivedi</button><button id="next">Successiva →</button><label>Velocità <select id="speed"><option value="1">1×</option><option value="1.5">1,5×</option><option value="2">2×</option></select></label></div>
<p><a id="original">Apri il file originale (timestamp nativi)</a></p>
<p><label>Gruppo episodio <input id="group" list="group-list" maxlength="64" pattern="[a-zA-Z0-9_-]+" placeholder="ID episodio"></label> <datalist id="group-list"></datalist> <button id="new-group">Nuovo gruppo</button></p>
<p style="font-size:.9em">Riutilizza lo stesso gruppo per finestre di uno stesso episodio, anche in file diversi. Un nuovo gruppo indica un episodio realmente distinto; non dividere un episodio per raggiungere il minimo.</p>
<div class="queue-actions"><button data-label="target">Attività obiettivo</button><button data-label="other">Altra attività</button><button data-label="skip">Incerto / non visibile</button><button id="clear-draft">Annulla etichetta</button></div>
<p id="label-status" role="status"></p>
<div id="queue-nav" class="queue-actions" aria-label="Finestre della coda"></div>
</div>
<p><button id="export-batch" disabled>Scarica annotazioni JSON</button> <span id="batch-status" role="status">0 annotate</span></p>
<p>Il download contiene solo etichette e riferimenti temporali, non video. Dopo averlo scaricato, importa il file con <code>python3 ~/.local/share/eufy-video-analysis/activity.py import-annotations --file ~/Downloads/eufy-activity-annotations.json</code> oppure chiedi all'assistente di importarlo. Fino all'importazione le modifiche restano una bozza locale; non ricaricare prima di esportarle.</p>
<style>.queue-actions{display:flex;flex-wrap:wrap;gap:8px;margin:10px 0;align-items:center}.queue-actions button,#export-batch,#new-group{font:inherit;border:1px solid #cad5df;border-radius:6px;background:#fff;color:#192332;padding:7px 12px;cursor:pointer}.queue-actions button:disabled,#export-batch:disabled{opacity:.45;cursor:default}.queue-actions button[aria-pressed="true"]{background:#175a83;color:white;border-color:#175a83}#group,#speed{font:inherit;max-width:100%;padding:6px}#queue-nav button{padding:4px 10px}</style>
<script type="application/json" id="queue-data">'''+payload+r'''</script>
<script>
(()=>{
"use strict";
const {queue,groups}=JSON.parse(document.getElementById("queue-data").textContent);
const $=id=>document.getElementById(id);
const v=$("clip"),draft=new Map(),knownGroups=new Set(groups),labels={target:"Attività obiettivo",other:"Altra attività",skip:"Incerto / non visibile"};
let i=0,loading=false;
function groupOptions(){const list=$("group-list");list.replaceChildren();for(const g of [...knownGroups].sort()){const o=document.createElement("option");o.value=g;list.append(o)}}
function current(){return queue[i]}
function refresh(){
  const a=draft.get(i);
  $("label-status").textContent=a?"Bozza: "+labels[a.label]+(a.group?" · "+a.group:""):"Non annotata";
  for(const b of document.querySelectorAll("[data-label]"))b.setAttribute("aria-pressed",String(!!a&&a.label===b.dataset.label));
  $("batch-status").textContent=draft.size+" / "+queue.length+" annotate";
  $("export-batch").disabled=!draft.size;
  const nav=$("queue-nav");nav.replaceChildren();
  queue.forEach((_,j)=>{const b=document.createElement("button");b.textContent=(j+1)+(draft.has(j)?" ✓":"");b.setAttribute("aria-pressed",String(i===j));b.onclick=()=>show(j);nav.append(b)});
}
function show(j){
  if(j<0||j>=queue.length)return;
  i=j;loading=true;const q=current();v.pause();
  $("clip-title").textContent=(i+1)+" / "+queue.length+" · "+(q.time_local_estimate||q.source)+" · "+q.start_s.toFixed(1)+"–"+q.end_s.toFixed(1)+" s ("+(q.end_s-q.start_s).toFixed(0)+" s)";
  $("clip-status").textContent="Caricamento del segmento locale…";
  $("original").href=q.uri;
  if(q.playback_uri){v.src=q.playback_uri+"#t="+q.start_s+","+q.end_s;v.load();v.playbackRate=Number($("speed").value)}else{v.removeAttribute("src");v.load();loading=false;$("clip-status").textContent="Anteprima non disponibile. Ricarica il report oppure apri l’originale."}
  $("replay").disabled=!q.playback_uri;
  $("group").value=draft.get(i)?.group||"";
  $("previous").disabled=i===0;$("next").disabled=i===queue.length-1;
  refresh();
}
v.addEventListener("loadedmetadata",()=>{if(!queue.length)return;const q=current();if(v.currentTime<q.start_s-.1||v.currentTime>=q.end_s)v.currentTime=q.start_s;loading=false;$("clip-status").textContent="Premi play per guardare la finestra."});
v.addEventListener("error",()=>{$("clip-status").textContent="Riproduzione non disponibile. Il file potrebbe essere scaduto; prova il link originale oppure ricarica il report."});
v.addEventListener("timeupdate",()=>{if(!loading&&queue.length&&v.currentTime>=current().end_s-.05){v.pause();$("clip-status").textContent="Fine finestra."}});
v.addEventListener("seeking",()=>{if(!loading&&queue.length){const q=current();if(v.currentTime<q.start_s-.05)v.currentTime=q.start_s;else if(v.currentTime>q.end_s+.05){v.pause();v.currentTime=q.end_s}}});
v.addEventListener("play",()=>{if(!loading&&queue.length&&v.currentTime>=current().end_s-.05)v.currentTime=current().start_s});
$("speed").onchange=()=>{v.playbackRate=Number($("speed").value)};
$("previous").onclick=()=>show(i-1);$("next").onclick=()=>show(i+1);
$("replay").onclick=()=>{v.currentTime=current().start_s;v.play().catch(()=>{$("clip-status").textContent="Premi play per riprovare."})};
$("new-group").onclick=()=>{const g="ep-"+Date.now().toString(36)+"-"+Math.random().toString(36).slice(2,8);$("group").value=g;knownGroups.add(g);groupOptions()};
for(const b of document.querySelectorAll("[data-label]"))b.onclick=()=>{
 const label=b.dataset.label,group=label==="skip"?"":$("group").value.trim();
 if(label!=="skip"&&!/^[a-zA-Z0-9_-]{1,64}$/.test(group)){$("label-status").textContent="Scegli un gruppo esistente o premi Nuovo gruppo.";$("group").focus();return}
 if(group){knownGroups.add(group);groupOptions()}
 const {uri,playback_uri,playback_error,...ref}=current();draft.set(i,{...ref,label,group});v.pause();refresh();
};
$("clear-draft").onclick=()=>{draft.delete(i);refresh()};
$("export-batch").onclick=()=>{
 const annotations=[...draft.entries()].sort((a,b)=>a[0]-b[0]).map(x=>x[1]);
 const url=URL.createObjectURL(new Blob([JSON.stringify({schema:"eufy-activity-annotations-v1",annotations},null,2)+"\n"],{type:"application/json"}));
 const a=document.createElement("a");a.href=url;a.download="eufy-activity-annotations.json";a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
 $("batch-status").textContent="Batch esportato ("+annotations.length+" finestre). Da importare.";
};
groupOptions();if(queue.length){$("queue-controls").hidden=false;show(0)}else{$("queue-empty").hidden=false;refresh()}
})();
</script></section>'''


def page(data):
    esc=lambda x:html.escape(str(x),quote=True)
    r=data["evaluation"];a=data["labelled"]
    message={"insufficient_labels":"In attesa di esempi etichettati sufficienti.","insufficient_independent_examples":"Esempi troppo vicini o dipendenti: servono episodi indipendenti.","validation_failed":"Validazione insufficiente: nessuna previsione pubblicata.","validation_budget":"Limite di validazione raggiunto: revisione manuale necessaria.","experimental_validation_pass":"Validazione esplorativa superata sul set annotato. Verificare ogni candidato."}.get(r["reason"],"Stato sconosciuto")
    cards="".join(f'<div class="card"><strong>{c["windows"]}</strong><p>{title} · {c["seconds"]/60:.1f} min dichiarati</p><p>{c["usable"]} finestre motorie utilizzabili; {r["classes"][idx]["groups"]} gruppi indipendenti</p></div>' for title,c,idx in (("Attività obiettivo",a["target"],"1"),("Altre attività",a["other"],"0")))
    val=r["validation"];metrics=""
    if val:metrics=f'<p>Validazione per gruppi separati: precisione {val["precision"]:.0%}, richiamo {val["recall"]:.0%}, specificità {val["specificity"]:.0%}. Astensioni: {val["abstentions"]}.</p>'
    entries=[]
    for c in data["candidates"]:
        uri=(VIDEOS/c["source"]).as_uri()+"#t="+str(c["start_s"])
        entries.append(f'<li>{esc(c["time_local_estimate"])} · <a href="{esc(uri)}">Apri originale (+{c["start_s"]:g}s)</a> · punteggio {c["score"]:.2f}</li>')
    return f'''<!doctype html><html lang="it"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Attività annotata</title><style>body{{font:16px/1.6 system-ui;color:#192332;background:#f5f6f8;max-width:900px;margin:32px auto;padding:0 18px}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:12px}}.card,section{{background:white;border:1px solid #dce2e8;border-radius:12px;padding:18px;margin:12px 0}}.card strong{{font-size:30px}}a{{color:#175a83}}code{{overflow-wrap:anywhere}}h1,h2,p{{margin:8px 0}}</style><a href="review.html">← Report principale</a><h1>Attività personale annotata</h1><section><h2>Stato del classificatore</h2><p><strong>{esc(message)}</strong></p><p>Minimo: {MIN_WINDOWS} finestre utilizzabili e {MIN_GROUPS} gruppi per classe. I dati sconosciuti non sono esempi negativi. Nessuna immagine o audio utilizzati da questo classificatore.</p>{metrics}</section><div class="grid">{cards}</div>{queue_panel(data)}<section><h2>Candidati da verificare</h2><p>{data["unlabelled_eligible"]} finestre non annotate con qualità sufficiente. {data["candidate_count"]} candidati sopra soglia, non eventi accertati. Non stimare durata o frequenza da queste sole previsioni.</p>{'<ul>'+''.join(entries)+'</ul>' if entries else '<p>Nessun candidato pubblicato.</p>'}</section><section><h2>Come etichettare</h2><p>Comunica intervalli noti e separati, sia positivi sia negativi, senza creare nuove sessioni per raccogliere dati. Indica lo stesso gruppo per le finestre di un unico episodio; non includere confini incerti. Le finestre senza visibilità restano non classificabili.</p><p><code>python3 ~/.local/share/eufy-video-analysis/activity.py mark-time --start ISO_CON_OFFSET --end ISO_CON_OFFSET --label target --group episodio01</code></p><p>Per altri comportamenti usa other, per rimuovere un'etichetta unknown. Gli orari stimati non sostituiscono gli offset esatti; il comando mark consente di specificare il segmento e i secondi.</p></section><p><small>Etichette e risultati privati, locali e legati alla conservazione dei file originali. Nessuna diagnosi o valutazione della sicurezza medica.</small></p></html>'''

def main():
    global VIDEOS
    import runpy
    catalog=runpy.run_path(str(pathlib.Path(__file__).with_name("private_catalog.py")))
    VIDEOS=catalog["video_directory"](ROOT)
    catalog["directory"](ROOT)
    catalog["directory"](OUT)
    os.umask(0o077)
    ap=argparse.ArgumentParser(description=__doc__);sub=ap.add_subparsers(dest="command",required=True)
    sub.add_parser("run")
    sub.add_parser("status")
    p=sub.add_parser("import-annotations");p.add_argument("--file",required=True,type=pathlib.Path)
    for name in ("mark","mark-time"):
        p=sub.add_parser(name);p.add_argument("--start",required=True);p.add_argument("--end",required=True);p.add_argument("--label",required=True,choices=("target","other","unknown"));p.add_argument("--group")
        if name=="mark":p.add_argument("--source",required=True)
    a=ap.parse_args()
    if a.command=="status":
        print(json.dumps(read(OUT/"activity.json",{"status":"not_run"}),indent=2));return
    with (ROOT/".activity.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        rows,sigs=load()
        labels=retained(read(LABELS,{}))
        if a.command=="import-annotations":
            if a.file.stat().st_size>1024*1024:raise SystemExit("annotation batch exceeds 1 MiB")
            try:labels,changed=import_batch(json.loads(a.file.read_text()),rows,sigs,labels)
            except (ValueError,TypeError,KeyError) as exc:raise SystemExit(str(exc))
            print("Owner annotations imported",changed,"windows",flush=True)
        elif a.command!="run":
            if a.label!="unknown" and (not a.group or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}",a.group)):raise SystemExit("group required: use a distinct short identifier per independent bout")
            if a.command=="mark":
                start,end=float(a.start),float(a.end)
                selected=[w for w in rows if w["source"]==a.source and w["start_s"]>=start and w["end_s"]<=end]
            else:
                start,end=timestamp(a.start),timestamp(a.end)
                selected=[w for w in rows if timestamp(w["time_local_estimate"])>=start and timestamp(w["end_local_estimate"])<=end]
            if not math.isfinite(start) or not math.isfinite(end) or end<=start or (a.command=="mark" and start<0) or not selected:raise SystemExit("no complete windows in valid interval")
            for w in selected:
                if a.label=="unknown":labels.pop(key(w),None)
                else:labels[key(w)]={"label":a.label,"group":a.group,"signature":sigs[w["source"]]}
            print("Owner-labelled",len(selected),"windows",flush=True)
        if labels or LABELS.exists():save(LABELS,labels)
        result=select(rows,sigs,labels)
        prepare_previews(result)
        save(OUT/"activity.json",result);atomic(OUT/"activity.html",page(result))
        print("ACTIVITY",result["evaluation"]["reason"],"candidates",result["candidate_count"],flush=True)
if __name__=="__main__":main()
