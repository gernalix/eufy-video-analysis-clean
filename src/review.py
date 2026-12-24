#!/usr/bin/env python3
"""Retrospective review: explicit state labels, descriptive episodes, local VLM."""
import argparse, datetime as dt, fcntl, hashlib, html, json, math, os, pathlib, re, statistics, subprocess, tempfile, time
ROOT=pathlib.Path(os.environ.get("EUFY_ANALYSIS_ROOT",str(pathlib.Path.home()/".local/share/eufy-video-analysis")))
VIDEOS=None
OUT=ROOT/"analysis"; PRIVATE=ROOT/"reference-labels.json"; FROZEN=ROOT/"reference-summary.json"
MODEL=ROOT/"vlm"; MODEL_NAME="SmolVLM2-2.2B-Instruct-Q4_K_M.gguf"; PROJECTOR="mmproj-SmolVLM2-2.2B-Instruct-Q8_0.gguf"
MODEL_ID="SmolVLM2-2.2B Q4_K_M; posture schema v4"
RUNTIME="llama-b13665"; STATES=("baseline","marked","recovery","unknown")
FLOORS={"upper_motion":.035,"head_motion":.02,"torso_shift":.05,"motion_fraction":.02}
NAME=re.compile(r"\d{8}T\d{6}Z-[0-9a-f]{8}-\d{5}\.mkv")
MIN_SEC=1800; MIN_SEGMENTS=3; METRIC_VERSION=3
POSTURES={"SEATED":"Seduto","STANDING":"In piedi","LYING":"Sdraiato","UNCLEAR":"Non determinabile"}
MANUAL=ROOT/"review-verification.json"
def read(p,default):
    try:return json.loads(p.read_text())
    except FileNotFoundError:return default
def atomic(p,data):
    with tempfile.NamedTemporaryFile(mode="w",dir=p.parent,delete=False) as f:
        f.write(data); name=f.name
    os.chmod(name,0o600);os.replace(name,p)
def save(p,data):atomic(p,json.dumps(data,indent=2,allow_nan=False))
def rowkey(w):return f'{w["source"]}:{w["start_s"]:.2f}'
def eligible(w):
    return w.get("camera_phase")=="fissa_dichiarata" and w.get("quality")=="usable" and w.get("coverage",0)>=.7 and w.get("upper_motion") is not None
def source_sig(source):
    if not NAME.fullmatch(source):raise ValueError("invalid segment")
    p=VIDEOS/source; st=p.stat()
    return [st.st_size,st.st_mtime_ns]
def live_label(w,labels,signatures):
    label=labels.get(rowkey(w),{})
    return label.get("state","unknown") if signatures.get(w["source"])==label.get("signature") and label.get("state") in STATES else "unknown"
def fit_reference(rows):
    good=[w for w in rows if eligible(w)]
    seconds=sum(w["end_s"]-w["start_s"] for w in good)
    segments=len({w["source"] for w in good})
    result={"eligible_seconds":round(seconds,2),"segments":segments,"windows":len(good),"metrics":{},"ready":False}
    if seconds<MIN_SEC or segments<MIN_SEGMENTS:return result
    for key,floor in FLOORS.items():
        values=[w[key] for w in good if w.get(key) is not None and math.isfinite(w[key])]
        if len(values)<30:continue
        med=statistics.median(values);mad=statistics.median(abs(x-med) for x in values)
        result["metrics"][key]=[med,max(floor,1.4826*mad)]
    result["ready"]="upper_motion" in result["metrics"]
    return result
def compare(w,ref):
    if not ref.get("ready") or not eligible(w) or w["state"]=="baseline":return None,[]
    scores={k:(w[k]-v[0])/v[1] for k,v in ref["metrics"].items() if w.get(k) is not None}
    return (round(max(0,*scores.values()),3),[k for k,v in scores.items() if v>=3.5]) if scores else (None,[])
def annotate(report,labels,signatures,frozen):
    rows=[dict(w) for w in report["windows"]]
    for w in rows:w["state"]=live_label(w,labels,signatures)
    live=fit_reference([w for w in rows if w["state"]=="baseline"])
    # A frozen reference contains aggregates only, explicitly saved by owner.
    ref=live if live["ready"] else frozen if frozen.get("ready") and frozen.get("metric_version")==METRIC_VERSION else live
    for w in rows:w["baseline_score"],w["baseline_reasons"]=compare(w,ref)
    return rows,live,ref
def audio_candidates(rows):
    good=[w for w in rows if w.get("camera_phase")=="fissa_dichiarata" and w.get("audio_rms_dbfs_p95") is not None and w.get("audio_seconds",0)>=20]
    if len(good)<20:return
    vals=[w["audio_rms_dbfs_p95"] for w in good];med=statistics.median(vals);mad=statistics.median(abs(x-med) for x in vals)
    for w in good:
        z=(w["audio_rms_dbfs_p95"]-med)/max(3.,1.4826*mad)
        if z>=3.5:w["audio_relative_score"]=round(z,3)

def choose(rows):
    # Rank distinct source windows. Avoid using absolute motion during camera
    # transition and avoid selecting invisibility as a behavioral anomaly.
    candidates=[]
    for w in rows:
        if not eligible(w):continue
        why=[]
        if w.get("baseline_reasons"):why.append("scostamento_riferimento")
        if w.get("anomaly_reasons"):why.append("scostamento_archivio")
        if "movimento_periodico_candidato" in w["labels"]:why.append("periodicita_candidata")
        if w.get("audio_relative_score"):why.append("intensita_sonora_relativa")
        if not why:why=["campione_descrittivo"]
        rank=(3 if w.get("baseline_reasons") else 2 if w.get("anomaly_reasons") else 1 if "periodicita_candidata" in why or w.get("audio_relative_score") else 0, max(w.get("baseline_score") or 0,w.get("anomaly_score") or 0,w.get("audio_relative_score") or 0),w["coverage"])
        candidates.append((rank,{**w,"selection":why}))
    # Keep all ranked abnormal/periodic candidates (up to 30) and one
    # ordinary comparison window per source, never one per minute.
    seen=set(); result=[]
    for rank,w in sorted(candidates,key=lambda x:x[0],reverse=True):
        if rank[0]==0 and w["source"] in seen:continue
        seen.add(w["source"]);result.append(w)
        if len(result)>=30:break
    return result
def caption(sheet,model=MODEL,model_name=MODEL_NAME,projector=PROJECTOR):
    """No network or access to user's home: model + one ephemeral sheet only."""
    if not (model/RUNTIME/"llama-mtmd-cli").is_file() or not (model/model_name).is_file() or not (model/projector).is_file():raise RuntimeError("model_unavailable")
    prompt="What is the body posture of the person in most of these four images? Answer one word: sitting, standing, lying, or unclear."
    grammar='root ::= "sitting" | "standing" | "lying" | "unclear"'
    cmd=[
        "bwrap","--die-with-parent","--unshare-net","--unshare-pid",
        "--ro-bind","/usr","/usr","--ro-bind","/lib64","/lib64","--proc","/proc",
        "--dev","/dev","--tmpfs","/tmp","--ro-bind",str(model),"/model",
        "--ro-bind",str(sheet.parent),"/input","--clearenv","--setenv","HOME","/tmp",
        "--setenv","PATH","/usr/bin","--setenv","LD_LIBRARY_PATH","/model/"+RUNTIME,
        "--chdir","/tmp","/model/"+RUNTIME+"/llama-mtmd-cli",
        "-m","/model/"+model_name,"--mmproj","/model/"+projector,
        "--image","/input/"+sheet.name,"-p",prompt,"-t","2","-tb","2","-ngl","0",
        "--no-mmproj-offload",
        # Bound working memory for the fixed 640x360 contact sheet and short reply.
        "-c","768","-b","256","-ub","64","-n","16","--temp","0","--no-warmup",
        "--grammar",grammar,
    ]
    t=time.monotonic()
    p=subprocess.run(cmd,capture_output=True,text=True,timeout=100,check=True)
    return parse_posture(p.stdout),round(time.monotonic()-t,2)

def parse_posture(text):
    label=text.strip().upper()
    if label=="SITTING":label="SEATED"
    if label not in POSTURES:raise RuntimeError("invalid_posture_output")
    return label

def observation(w):
    return f"Qualità motoria: {w.get('quality','non determinabile')}; copertura spalle {w.get('coverage',0):.0%}; motivi: {', '.join(w.get('quality_reasons',[])) or 'nessuno'}. Non è una misura di accuratezza clinica."

def caption_eligible(w):
    # A visibly present person can be reviewed even when movement estimates
    # disagree. Never count these windows as motor anomalies or references.
    return eligible(w) or (w.get("camera_phase")=="fissa_dichiarata" and w.get("coverage",0)>=.7 and "discordanza_coordinate_pixel" in w.get("quality_reasons",[]))

def sheet_for(w,directory):
    from PIL import Image,ImageDraw
    f=VIDEOS/w["source"]; start=w["start_s"];end=w["end_s"]; grid=Image.new("RGB",(640,360))
    for i in range(4):
        sec=start+(end-start)*(i+.5)/4
        proc=subprocess.run(["ffmpeg","-nostdin","-v","error","-threads","1","-ss",str(sec),"-i",str(f),"-an","-vf","scale=320:180","-frames:v","1","-pix_fmt","rgb24","-f","rawvideo","-"],capture_output=True,timeout=15,check=True)
        if len(proc.stdout)!=320*180*3:raise ValueError("missing snapshot")
        grid.paste(Image.frombytes("RGB",(320,180),proc.stdout),((i%2)*320,(i//2)*180))
    p=directory/"sheet.jpg";grid.save(p,quality=85);return p
def semantic(episodes,signatures,enabled=True):
    path=OUT/"semantic.json"; cached=read(path,{})
    # Source signature + retention invalidation. Only descriptions, no images.
    cached={k:v for k,v in cached.items() if signatures.get(v["source"])==v["signature"] and v.get("model")==MODEL_ID}
    if not enabled:return cached,"disabled"
    day=dt.datetime.now(dt.timezone.utc).date().isoformat()
    if not all((MODEL/name).is_file() for name in (MODEL_NAME,PROJECTOR,RUNTIME+"/llama-mtmd-cli")):return cached,"model_unavailable"
    attempts_path=OUT/"semantic-attempts.json"
    attempts={k:v for k,v in read(attempts_path,{}).items() if v.get("date")==day and signatures.get(k)==v.get("signature") and v.get("model")==MODEL_ID}
    if len(attempts)>=12:return cached,"daily_budget"
    avail=next(int(x.split()[1]) for x in pathlib.Path("/proc/meminfo").read_text().splitlines() if x.startswith("MemAvailable:"))
    if avail<6*1024*1024:return cached,"low_memory"
    # Budget one new segment per run, no repeated caption of the same source.
    completed={v["source"] for v in cached.values()}|set(attempts)
    chosen=next((w for w in episodes if w["source"] not in completed and signatures.get(w["source"])),None)
    if not chosen:return cached,"no_new_episode"
    attempts[chosen["source"]]={"date":day,"signature":signatures[chosen["source"]],"result":"started","model":MODEL_ID}
    save(attempts_path,attempts)
    try:
        with tempfile.TemporaryDirectory(prefix="eufy-review-") as tmp:
            image=sheet_for(chosen,pathlib.Path(tmp))
            posture,seconds=caption(image)
        sig=source_sig(chosen["source"])
        if sig!=signatures[chosen["source"]]:raise ValueError("source_changed")
        cached[rowkey(chosen)]={"source":chosen["source"],"signature":sig,"start_s":chosen["start_s"],"end_s":chosen["end_s"],"date":day,"posture":posture,"description":POSTURES[posture],"seconds":seconds,"model":MODEL_ID,"validated":False}
        save(path,cached)
        attempts[chosen["source"]]["result"]="completed";save(attempts_path,attempts)
        return cached,"completed"
    except (OSError,ValueError,RuntimeError,subprocess.SubprocessError) as exc:
        status="error:"+type(exc).__name__;attempts[chosen["source"]]["result"]=status;save(attempts_path,attempts)
        return cached,status
def load():
    report=read(OUT/"report.json",{})
    if "windows" not in report or report.get("metric_version")!=METRIC_VERSION:raise RuntimeError("analysis report unavailable or outdated")
    signatures={}
    for source in {w["source"] for w in report["windows"]}:
        try:
            sig=source_sig(source); meta=read(OUT/(pathlib.Path(source).stem+".json"),{})
            if sig==meta.get("signature") and meta.get("version")==METRIC_VERSION:signatures[source]=sig
        except (OSError,ValueError):pass
    report["windows"]=[w for w in report["windows"] if w["source"] in signatures]
    return report,signatures
def retained_labels(labels):
    result={}
    for k,v in labels.items():
        try:
            if source_sig(k.rsplit(":",1)[0])==v["signature"]:result[k]=v
        except (OSError,ValueError):pass
    return result

def dashboard_html(report,data,video_dir):
    """Human-readable local report; raw metrics stay in the JSON/CSV exports."""
    from collections import defaultdict
    h=lambda x:html.escape(str(x),quote=True)
    def number(n):
        return f"{n:,}".replace(",",".")
    def duration(seconds):
        minutes=round(seconds/60)
        return f"{minutes//60} h {minutes%60:02d} min" if minutes>=60 else f"{minutes} min"
    def pct(x):
        return f"{100*x:.0f}%"
    def clock(w,full=False):
        try:
            a=dt.datetime.fromisoformat(w["time_local_estimate"])
            b=dt.datetime.fromisoformat(w["end_local_estimate"])
            return a.strftime("%d/%m/%Y · %H:%M:%S" if full else "%H:%M:%S")+"–"+b.strftime("%H:%M:%S")
        except (KeyError,ValueError,TypeError):
            return f"+{w.get('start_s',0):g}–{w.get('end_s',0):g} s"
    def source_link(w):
        if not NAME.fullmatch(w["source"]):return ""
        return h((video_dir/w["source"]).as_uri()+"#t="+str(w["start_s"]))
    def anchor(w):
        return "e-"+hashlib.sha256(rowkey(w).encode()).hexdigest()[:16]
    reasons={
        "scostamento_archivio":"Movimento diverso dal resto dell'archivio",
        "scostamento_riferimento":"Scostamento dal riferimento",
        "periodicita_candidata":"Possibile movimento ripetitivo",
        "intensita_sonora_relativa":"Suono relativamente intenso",
        "qualita_tracciamento_da_rivedere":"Tracciamento discordante: da verificare",
        "verifica_visiva":"Osservazione visiva",
        "campione_descrittivo":"Campione di confronto",
        "descrizione_precedente":"Campione già classificato",
    }
    quality_labels={
        "finestra_breve":"Finestra troppo breve",
        "spalle_non_affidabili":"Spalle poco visibili",
        "arti_superiori_non_affidabili":"Braccia poco affidabili",
        "testa_non_affidabile":"Testa poco affidabile",
        "discordanza_coordinate_pixel":"Coordinate e pixel non concordano",
    }
    states={"baseline":"Riferimento","marked":"Intervallo marcato","recovery":"Recupero","unknown":"Non dichiarato"}
    metric_labels={"upper_motion":"Arti superiori","head_motion":"Testa","torso_shift":"Posizione del busto","motion_fraction":"Variazioni dei pixel"}
    status_labels={"completed":"Classificazione aggiornata","no_new_episode":"Nessun nuovo episodio","daily_budget":"Budget giornaliero raggiunto","low_memory":"Risorse limitate: classificazione rinviata","disabled":"Classificazione non richiesta","model_unavailable":"Modello non disponibile"}
    rows=sorted(report.get("windows",[]),key=lambda w:(w.get("time_local_estimate",""),w["source"],w["start_s"]))
    index={rowkey(w):w for w in rows}
    episodes=sorted(data.get("episodes",[]),key=lambda w:(w.get("time_local_estimate",""),w["source"],w["start_s"]))
    epkeys={rowkey(w) for w in episodes}
    manual=data.get("verified_observations",{})
    semantic=data.get("semantic",{})
    fixed=[w for w in rows if w.get("camera_phase")=="fissa_dichiarata"]
    usable=[w for w in fixed if w.get("quality")=="usable"]
    fixed_seconds=sum(w["end_s"]-w["start_s"] for w in fixed)
    usable_seconds=sum(w["end_s"]-w["start_s"] for w in usable)
    nflag=sum(bool(w.get("anomaly_reasons")) for w in fixed if w.get("quality")=="usable")
    discordant=sum("discordanza_coordinate_pixel" in w.get("quality_reasons",[]) for w in fixed)
    audio_count=len(data.get("audio_events",[]))
    ref=data.get("reference_used",{})
    live=data.get("reference_live",{})
    ready=bool(ref.get("ready"))
    updated=report.get("generated_at","")
    try:updated=dt.datetime.fromisoformat(updated).astimezone().strftime("%d/%m/%Y, %H:%M")
    except (ValueError,TypeError):updated="Non disponibile"
    def card(w):
        key=rowkey(w);note=manual.get(key,{});posture=semantic.get(key,{}).get("posture")
        is_flag=bool(w.get("anomaly_reasons") or w.get("baseline_reasons"))
        q=w.get("quality")=="usable"
        title=" · ".join(reasons.get(x,"Altro campione") for x in w.get("selection",[]))
        if note.get("note"): title="Osservazione verificata sui fotogrammi"
        kind="checked" if note.get("note") else "attention" if is_flag or not q else "ordinary"
        content=''
        if note.get("note"):
            content+=f'<p class="observation"><strong>Osservato:</strong> {h(note["note"])}</p>'
        if posture in POSTURES:
            content+=f'<p class="subtle"><strong>Stima AI della postura:</strong> {h(POSTURES[posture])} · non validata</p>'
        elif not note.get("note"):
            content+='<p class="subtle">Nessuna descrizione visiva verificata per questo intervallo.</p>'
        if not q:
            why="; ".join(quality_labels.get(x,"Altro limite") for x in w.get("quality_reasons",[])) or "Qualità insufficiente"
            content+=f'<p class="caution"><strong>Limite della misura:</strong> {h(why)}. Non usare per confronti motori.</p>'
        elif is_flag:
            metrics=sorted(set(w.get("anomaly_reasons",[])+w.get("baseline_reasons",[])))
            content+=f'<p class="subtle"><strong>Segnale statistico:</strong> {h(", ".join(metric_labels.get(x,"Altra misura") for x in metrics))}. Da confrontare con il video, non è un sintomo.</p>'
        score=w.get("baseline_score")
        details=f'<dl><dt>File</dt><dd>{h(w["source"])}</dd><dt>Intervallo nel file</dt><dd>{w["start_s"]:g}–{w["end_s"]:g} s</dd><dt>Copertura spalle</dt><dd>{pct(w.get("coverage",0))}</dd><dt>Stato dichiarato</dt><dd>{h(states.get(w.get("state"),"Non dichiarato"))}</dd>'
        if score is not None:details+=f'<dt>Scostamento dal riferimento</dt><dd>{score:.2f}</dd>'
        details+='</dl>'
        link=source_link(w)
        return f'<article class="episode {kind}" id="{anchor(w)}"><div class="ep-top"><span class="time">{h(clock(w,True))}</span><span class="tag">{"Verifica campionaria" if note.get("note") else "Da verificare" if is_flag or not q else "Campione"}</span></div><h3>{h(title or "Episodio")}</h3>{content}<div class="actions"><a class="open" href="{link}">Apri video originale</a><span class="subtle">+{w["start_s"]:g} s</span></div><details><summary>Dati del segmento</summary>{details}</details></article>'
    important=[];ordinary=[]
    for w in episodes:
        key=rowkey(w)
        if key in manual or w.get("anomaly_reasons") or w.get("baseline_reasons") or w.get("quality")!="usable" or any(x in w.get("selection",[]) for x in ("periodicita_candidata","intensita_sonora_relativa","qualita_tracciamento_da_rivedere")):important.append(w)
        else:ordinary.append(w)
    by_source=defaultdict(list)
    for w in fixed:by_source[w["source"]].append(w)
    timeline=[]
    for source,windows in by_source.items():
        blocks=[]
        for w in windows:
            key=rowkey(w);bad=w.get("quality")!="usable"
            mode="gap" if bad else "flag" if w.get("anomaly_reasons") else "ok"
            tip=f"{clock(w)} · "+("Qualità insufficiente" if bad else "Scostamento statistico" if mode=="flag" else "Misura utilizzabile")
            label=f'class="tile {mode}" title="{h(tip)}" aria-label="{h(tip)}"'
            blocks.append(f'<a {label} href="#{anchor(w)}"></a>' if key in epkeys else f'<span {label}></span>')
        timeline.append(f'<div class="timeline-row"><span>{h(clock(windows[0],True).split("–")[0])}</span><div class="tiles">{"".join(blocks)}</div></div>')
    recent_timeline="".join(timeline[-12:])
    earlier_timeline=f'<details><summary>Segmenti precedenti · {len(timeline)-12}</summary>{"".join(timeline[:-12])}</details>' if len(timeline)>12 else ""
    audio_cards=[]
    for e in data.get("audio_events",[]):
        w=index.get(rowkey(e),e)
        audio_cards.append(f'<li><span>{h(clock(w,True))}</span><a href="{source_link(e)}">Apri originale · +{e["start_s"]:g} s</a></li>')
    states_html=''.join(f'<div class="state"><span>{h(states.get(k,k))}</span><strong>{duration(v.get("seconds",0))}</strong></div>' for k,v in data.get("groups",{}).items() if v.get("windows",0))
    reference_text=("Riferimento disponibile. I confronti restano esplorativi." if ready else f"Non ancora disponibile. Sono stati dichiarati e accettati {duration(live.get('eligible_seconds',0))} sui 30 minuti minimi richiesti.")
    def stat(value,label,small=""):
        return f'<div class="stat"><strong>{h(value)}</strong><span>{h(label)}</span><small>{h(small)}</small></div>'
    css="""*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:#f5f6f8;color:#17212e;font:16px/1.55 system-ui,sans-serif}main{max-width:1120px;margin:auto;padding:28px 28px 56px}a{color:#175a83;text-decoration-thickness:1px;text-underline-offset:3px}h1,h2,h3,p{margin:0}h1{font-size:34px;line-height:1.15;letter-spacing:-.8px}h2{font-size:22px;letter-spacing:-.3px;margin-bottom:12px}h3{font-size:17px;line-height:1.35;margin:8px 0 10px}.eyebrow{font-size:12px;letter-spacing:1.5px;text-transform:uppercase;color:#55717e;font-weight:700;margin-bottom:8px}.intro{color:#526071;margin-top:10px}.header{display:flex;justify-content:space-between;gap:20px;align-items:flex-end;margin-bottom:20px}.stamp{font-size:13px;color:#536172;text-align:right;white-space:nowrap}.nav{display:flex;flex-wrap:wrap;gap:10px 24px;padding:12px 0;border-top:1px solid #d9dfe6;border-bottom:1px solid #d9dfe6;margin-bottom:22px;font-size:14px}.stats{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin-bottom:22px}.stat,.panel,.episode{background:white;border:1px solid #dce2e8;border-radius:12px;padding:18px;min-width:0}.stat strong{display:block;font-size:28px;line-height:1.2;letter-spacing:-.7px;font-variant-numeric:tabular-nums}.stat span{display:block;font-size:14px;font-weight:650;margin-top:5px}.stat small,.subtle{color:#5b6774;font-size:14px}.section{margin:26px 0}.panel p+p{margin-top:9px}.context{display:grid;grid-template-columns:1.2fr 1fr;gap:12px}.state{display:flex;justify-content:space-between;gap:10px;margin-top:7px;font-size:14px}.timeline-row{display:flex;align-items:center;gap:12px;font-size:13px;font-variant-numeric:tabular-nums;margin:6px 0}.timeline-row>span{width:154px;flex:none;color:#536172}.tiles{display:grid;grid-template-columns:repeat(10,minmax(0,1fr));gap:3px;flex:1}.tile{flex:1 1 0;min-width:4px;height:17px;border-radius:3px;border:1px solid transparent}.tile.ok,.swatch.ok{background:#78a8a1}.tile.gap,.swatch.gap{background:#d6dbe1}.tile.flag,.swatch.flag{background:#e5ad58}.tile:is(a):hover{outline:2px solid #173b52;outline-offset:1px}.legend{display:flex;gap:12px 20px;flex-wrap:wrap;font-size:13px;color:#536172;margin:12px 0}.swatch{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:5px;vertical-align:-1px}.cards{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}.episode{scroll-margin-top:12px;overflow-wrap:anywhere}.episode.checked{border-left:4px solid #548881}.episode.attention{border-left:4px solid #c59b61}.ep-top{display:flex;justify-content:space-between;flex-wrap:wrap;gap:6px 12px;align-items:center}.time{font-size:13px;font-weight:700;color:#3e5568;font-variant-numeric:tabular-nums}.tag{font-size:11px;padding:3px 7px;background:#edf1f4;color:#4e5d6d;border-radius:5px}.observation{font-size:15px;line-height:1.55}.episode p+p{margin-top:9px}.caution{font-size:13px;color:#715427}.actions{display:flex;gap:9px 14px;align-items:center;flex-wrap:wrap;margin:14px 0 10px}.open{display:inline-block;font-weight:650;font-size:14px}details{font-size:14px;margin-top:10px}summary{cursor:pointer;color:#385b6d;font-weight:600}dl{font-size:13px;display:grid;grid-template-columns:minmax(95px,1fr) 1.5fr;gap:5px 10px;overflow-wrap:anywhere}dt{color:#63707c}dd{margin:0}ul.sounds{padding:0;list-style:none;margin:10px 0 0}.sounds li{display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;border-top:1px solid #e2e7eb;padding:9px 0;font-size:14px}.foot{font-size:13px;color:#536172;padding-top:14px;border-top:1px solid #d9dfe6}.exports{display:flex;flex-wrap:wrap;gap:10px 18px;margin-top:9px}.muted{color:#5b6774}.empty{padding:16px;color:#5b6774;border:1px dashed #cad3dd;border-radius:10px}@media(max-width:720px){main{padding:18px 14px 32px}h1{font-size:28px}.header{display:block}.stamp{text-align:left;margin-top:10px}.stats{grid-template-columns:repeat(2,minmax(0,1fr))}.stat{padding:14px}.stat strong{font-size:24px}.context,.cards{grid-template-columns:1fr}.panel,.episode{padding:15px}.nav{gap:8px 15px}.timeline-row{gap:7px}.timeline-row>span{width:100px;font-size:11px}}@media print{body{background:white}main{padding:0}.nav,.actions,details{display:none}.episode,.panel,.stat{break-inside:avoid}.cards{display:block}.episode{margin-bottom:10px}}"""
    return f"""<!doctype html><html lang="it"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><meta name="color-scheme" content="light"><title>Revisione comportamentale · Eufy</title><style>{css}</style></head><body><main>
    <header class="header"><div><div class="eyebrow">Analisi locale · Eufy</div><h1>Revisione comportamentale</h1><p class="intro">Osservazioni dai video, segnali da verificare e qualità delle misure.</p></div><div class="stamp">Aggiornato<br><strong>{h(updated)}</strong></div></header>
    <nav class="nav" aria-label="Indice"><a href="#riepilogo">Riepilogo</a><a href="#episodi">Episodi</a><a href="#timeline">Timeline</a><a href="continuity.html">Continuità RTSP</a><a href="#audio">Audio</a><a href="activity.html">Attività annotata</a><a href="#dati">Dati</a></nav>
    <section id="riepilogo" aria-label="Riepilogo"><div class="stats">
    {stat(duration(fixed_seconds),"Registrazione a camera fissa","Finestre analizzate")}
    {stat(pct(usable_seconds/fixed_seconds) if fixed_seconds else "—","Tempo utilizzabile",duration(usable_seconds)+" con qualità sufficiente")}
    {stat(number(nflag),"Scostamenti statistici","Non indicano un disturbo")}
    {stat(number(len(manual)),"Verifiche visive","Osservazioni campionarie")}
    </div><div class="context"><section class="panel"><h2>Come leggere i risultati</h2><p>Nella registrazione a camera fissa: {nflag} finestre con scostamento statistico e {discordant} con tracciamento discordante. Le seconde non sono considerate anomalie comportamentali.</p><p class="subtle">Le note verificate sui fotogrammi sono separate dalle stime AI. Nessuna diagnosi automatica.</p></section><section class="panel"><h2>Confronto da di riferimento</h2><p><strong>{h(reference_text)}</strong></p><p class="subtle">Stati dichiarati · tutte le finestre</p>{states_html or '<p class="subtle">Nessun intervallo dichiarato.</p>'}</section></div></section>
    <section class="section" id="episodi"><h2>Episodi da consultare · {len(important)}</h2><p class="intro" style="margin-bottom:12px">Orari locali stimati; le note possono contenere orari verificati sul video. I link puntano al file originale, con l'offset indicato.</p><div class="cards">{''.join(card(w) for w in important) or '<p class="empty">Nessun episodio prioritario.</p>'}</div>
    <details class="panel" style="margin-top:12px"><summary>Altri campioni di confronto · {len(ordinary)}</summary><div class="cards" style="margin-top:12px">{''.join(card(w) for w in ordinary) or '<p class="subtle">Nessun campione aggiuntivo.</p>'}</div></details></section>
    <section class="section" id="timeline"><h2>Timeline della camera fissa</h2><div class="panel"><p class="subtle">Ogni riquadro rappresenta una finestra di circa 30 secondi. Le righe iniziano all'orario stimato del segmento. Ultimi 12 segmenti in evidenza; espandi i precedenti. I riquadri con link aprono la scheda dell'episodio.</p><div class="legend"><span><i class="swatch ok"></i>Misura utilizzabile</span><span><i class="swatch flag"></i>Scostamento statistico</span><span><i class="swatch gap"></i>Qualità insufficiente</span></div>{earlier_timeline}{recent_timeline or '<p class="empty">Nessuna finestra a camera fissa.</p>'}</div></section>
    <section class="section" id="audio"><h2>Audio · {audio_count} eventi relativi</h2><div class="panel"><p class="subtle">Solo intensità acustica; nessun riconoscimento o trascrizione del parlato.</p>{'<ul class="sounds">'+''.join(audio_cards)+'</ul>' if audio_cards else '<p>Nessun evento sopra la soglia relativa.</p>'}</div></section>
    <footer class="foot" id="dati"><strong>Dettagli ed esportazioni</strong><p>{number(report.get("segments",0))} segmenti · {number(report.get("samples",0))} fotogrammi · {number(len(rows))} finestre · {number(report.get("audio_segments",0))} segmenti con audio. {h(status_labels.get(data.get("semantic_status"),"Stato della classificazione da verificare"))}.</p><p>Orari stimati da durata e ultima scrittura, non equivalenti all'orario impresso dalla camera. Le categorie motorie e acustiche sono sperimentali. Le stime non sono adatte a monitoraggio medico o di emergenza.</p><div class="exports"><a href="timeline.csv">Timeline CSV</a><a href="report.json">Dati motori JSON</a><a href="review.json">Revisione JSON</a></div></footer></main></body></html>"""


def run(enabled):
    report,sigs=load()
    with (ROOT/".reference.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        labels=read(PRIVATE,{})
        retained=retained_labels(labels)
        if labels!=retained:save(PRIVATE,retained)
        rows,live,ref=annotate(report,retained,sigs,read(FROZEN,{}))
    audio_candidates(rows)
    episodes=choose(rows)
    with (ROOT/".reference.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        previous=read(MANUAL,{})
        manual=retained_labels(previous)
        if previous!=manual:save(MANUAL,manual)
    included={rowkey(w) for w in episodes}
    discordant=[w for w in rows if w.get("camera_phase")=="fissa_dichiarata" and "discordanza_coordinate_pixel" in w.get("quality_reasons",[]) and rowkey(w) not in included]
    episodes.extend({**w,"selection":["qualita_tracciamento_da_rivedere"]} for w in discordant[:12])
    included={rowkey(w) for w in episodes}
    episodes.extend({**w,"selection":["verifica_visiva"]} for w in rows if rowkey(w) in manual and rowkey(w) not in included)
    # Do not compete with a large video backlog; existing timer calls us
    # after the pose process exits. No resident model or new scheduler.
    cached,status=semantic([w for w in episodes if caption_eligible(w)],sigs,enabled)
    save(OUT/"semantic.json",cached)
    # A cached caption belongs to its exact source window, not to a later
    # highest-ranked window from the same segment. Keep it visible.
    shown={rowkey(w) for w in episodes}
    episodes.extend({**w,"selection":["descrizione_precedente"]} for w in rows if rowkey(w) in cached and rowkey(w) not in shown)
    groups={}
    for state in STATES:
        g=[w for w in rows if w["state"]==state]
        comparable=[w for w in g if eligible(w)]
        medians={k:round(statistics.median(vals),4) for k in FLOORS if (vals:=[w[k] for w in comparable if w.get(k) is not None])}
        groups[state]={"metric_medians":medians,"windows":len(g),"seconds":round(sum(w["end_s"]-w["start_s"] for w in g),2),"eligible":sum(eligible(w) for w in g),"relative_to_baseline":sum(bool(w["baseline_reasons"]) for w in g)}
    audio_events=sorted([{"source":w["source"],"start_s":w["start_s"],"end_s":w["end_s"],"relative_score":w["audio_relative_score"]} for w in rows if w.get("audio_relative_score")],key=lambda w:-w["relative_score"])[:30]
    data={"metric_version":METRIC_VERSION,"quality_by_phase":report.get("quality_by_phase",{}),"verified_observations":manual,"audio_events":audio_events,"source_report_at":report.get("generated_at"),"reference_live":live,"reference_used":ref,"groups":groups,"episodes":episodes,"semantic":cached,"semantic_status":status}
    save(OUT/"review.json",data)
    page=dashboard_html(report,data,VIDEOS)
    atomic(OUT/"review.html",page)
    atomic(OUT/"report.html",page)
    print("REVIEW",len(episodes),"episodes",len(cached),"captions",status,"baseline_reference_ready",bool(ref.get("ready")),flush=True)
def main():
    global VIDEOS
    import runpy
    catalog=runpy.run_path(str(pathlib.Path(__file__).with_name("private_catalog.py")))
    VIDEOS=catalog["video_directory"](ROOT)
    catalog["directory"](ROOT)
    catalog["directory"](OUT)
    os.umask(0o077);parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest="command",required=True)
    p=sub.add_parser("run");p.add_argument("--no-semantic",action="store_true")
    sub.add_parser("list");p=sub.add_parser("mark");p.add_argument("--source",required=True);p.add_argument("--state",choices=STATES,required=True);p.add_argument("--start",type=float,default=0);p.add_argument("--end",type=float,default=float("inf"))
    sub.add_parser("freeze");sub.add_parser("clear-reference")
    p=sub.add_parser("verify-window");p.add_argument("--source",required=True);p.add_argument("--start",type=float,required=True);p.add_argument("--note",required=True);p.add_argument("--reviewer",choices=("owner","assistant_visual_sample"),default="owner")
    a=parser.parse_args()
    if a.command=="run":
        with (OUT/".review.lock").open("a") as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:raise SystemExit("review already running")
            run(not a.no_semantic)
        return
    if a.command=="clear-reference":
        with (ROOT/".reference.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX);FROZEN.unlink(missing_ok=True)
        return
    report,sigs=load()
    if a.command=="list":
        for src in sorted(sigs):
            w=[x for x in report["windows"] if x["source"]==src];print(src,round(max(x["end_s"] for x in w),1),sum(eligible(x) for x in w),"eligible windows")
        return
    with (ROOT/".reference.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        labels=read(PRIVATE,{})
        # Delete obsolete source references on explicit label maintenance.
        labels=retained_labels(labels)
        if a.command=="verify-window":
            key=f"{a.source}:{a.start:.2f}"
            if a.source not in sigs or not any(rowkey(w)==key for w in report["windows"]):raise SystemExit("unknown source/window")
            checks=retained_labels(read(MANUAL,{}))
            checks[key]={"signature":sigs[a.source],"note":a.note,"reviewer":a.reviewer,"verified_at":dt.datetime.now(dt.timezone.utc).isoformat()}
            save(MANUAL,checks);print("Saved visual observation")
        elif a.command=="mark":
            if a.source not in sigs or a.start<0 or a.end<=a.start:raise SystemExit("invalid source/interval")
            selected=[w for w in report["windows"] if w["source"]==a.source and w["start_s"]>=a.start and w["end_s"]<=a.end]
            if not selected:raise SystemExit("no complete windows in interval")
            for w in selected:
                key=rowkey(w)
                if a.state=="unknown":labels.pop(key,None)
                else:labels[key]={"state":a.state,"signature":sigs[a.source]}
            save(PRIVATE,labels);print("Owner-labelled",len(selected),"windows")
        else:
            rows,live,_=annotate(report,labels,sigs,{})
            if not live["ready"]:raise SystemExit("Reference incomplete: "+str(live["eligible_seconds"])+" seconds")
            save(FROZEN,{**live,"metric_version":METRIC_VERSION,"frozen_at":dt.datetime.now(dt.timezone.utc).isoformat()})
            print("Saved aggregate reference; no images or landmarks")
if __name__=="__main__":main()
