"""
pi_dashboard.py -- dashboard that runs on the Raspberry Pi itself. Python standard library only.

  python3 pi_dashboard.py [--port 8080]      (or ./start_pi_dashboard.sh)

Open http://localhost:8080 in the Pi's browser, or http://192.168.2.49:8080 from the Mac.
Shows live charts and big numbers for CPU temperature, throttle flag, CPU frequency, load per core and RAM used
(last 6 minutes), plus the detector status when a detector publishes to it: model, alarm light, last EoE against the
IQR bound, the whole replay run (EoE, attacked window, flags), reported value against the estimate, detection delay
(steps, recorded time, replay time), and flags inside and outside the attacked window.

Light by design: one sampler thread, once per second. It reads /sys and /proc and makes ONE `vcgencmd get_throttled`
call per sample (no sysfs source exists for that flag). The browser polls once per second and stops polling when the
tab is hidden. Never run it during Tests B or E: the runners refuse to start while it is up (see pi_monitor.py).

Detector status arrives by UDP on 127.0.0.1:9102 from pi_status.Publisher (pi_replay.py --status, or
PI_DASH=1 pi_receiver.py). It is off by default, so it never touches the timing tests.
The page is read only and has no login: anyone on the LAN can see these values.
"""
import argparse
import collections
import json
import socket
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HN = 360                                       # health history: 6 minutes at 1 Hz
HIST = collections.deque(maxlen=HN)
STEPS = collections.deque(maxlen=1000)         # (step, eoe, flag, y_reported, y_true, y_estimate) of the current run
DET = dict(last_seen=0.0, step=None, eoe=None, flag=0, ub=None, onset=None, end=None, rate=None, n=None, label=None,
           done=False, first_flag=None, delay_steps=None, delay_s=None, flags_in=0, flags_out=0, started=None)
LOCK = threading.Lock()


def cpu_times():
    out = []
    with open("/proc/stat") as f:
        for line in f:
            if line.startswith("cpu") and line[3].isdigit():
                v = [int(x) for x in line.split()[1:]]
                out.append((v[3] + v[4], sum(v)))
    return out


def sampler(period=1.0):
    prev = cpu_times()
    nxt = time.monotonic()
    while True:
        nxt += period
        time.sleep(max(0.0, nxt - time.monotonic()))
        cur = cpu_times()
        load = [round(100.0 * (1 - (ci - pi) / max(1, ct - pt)), 1) for (pi, pt), (ci, ct) in zip(prev, cur)]
        prev = cur
        try:
            temp = int(open("/sys/class/thermal/thermal_zone0/temp").read()) / 1000.0
            mhz = int(open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq").read()) / 1000.0
            mem = {}
            for line in open("/proc/meminfo"):
                k, v = line.split(":")
                if k in ("MemTotal", "MemAvailable"):
                    mem[k] = int(v.split()[0])
            thr = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=2).stdout.strip().split("=")[1]
        except Exception:
            continue
        with LOCK:
            HIST.append(dict(t=time.time(), temp_c=temp, throttled=thr, arm_mhz=mhz, load=load,
                             ram_used_mb=round((mem["MemTotal"] - mem["MemAvailable"]) / 1024, 1),
                             ram_total_mb=round(mem["MemTotal"] / 1024, 1)))


def det_listener(port=9102):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", port))
    while True:
        data, _ = s.recvfrom(4096)
        try:
            e = json.loads(data)
        except Exception:
            continue
        with LOCK:
            if e.get("done"):                      # replay finished: keep showing the final frame
                DET["done"] = True
                continue
            if e["step"] == 0 or (DET["step"] is not None and e["step"] < DET["step"]):      # new stream
                DET.update(first_flag=None, delay_steps=None, delay_s=None, flags_in=0, flags_out=0, done=False,
                           started=time.time())
                STEPS.clear()
            DET.update(last_seen=time.time(), step=e["step"], eoe=e["eoe"], flag=e["flag"], ub=e.get("ub"),
                       onset=e.get("onset"), end=e.get("end"), rate=e.get("rate"), n=e.get("n"), label=e.get("label"))
            STEPS.append((e["step"], e["eoe"], e["flag"], e.get("y"), e.get("y_orig"), e.get("yhat")))
            if e["flag"]:
                inside = e.get("onset") is not None and e["onset"] <= e["step"] < (e.get("end") or 0)
                DET["flags_in" if inside else "flags_out"] += 1
                if DET["first_flag"] is None:
                    DET["first_flag"] = e["step"]
                    if e.get("onset") is not None and e["step"] >= e["onset"]:
                        DET["delay_steps"] = e["step"] - e["onset"]
                        DET["delay_s"] = DET["delay_steps"] / e["rate"] if e.get("rate") else None


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Pi Edge Dashboard</title>
<style>
:root{--bg:#f7f7f5;--panel:#fff;--ink:#222;--mid:#6b6b6b;--line:#d9d9d4;--blue:#0072B2;--ok:#2EB88A;--bad:#C62828;--amber:#E69F00;--green:#2EB88A}
@media (prefers-color-scheme:dark){:root{--bg:#15171a;--panel:#1e2125;--ink:#e8e8e4;--mid:#9a9a95;--line:#34383d;--blue:#56b4e9;--ok:#4cd6a4;--bad:#ff6b6b;--amber:#f0b94a;--green:#4cd6a4}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.4 Georgia,"Times New Roman",serif}
header{display:flex;flex-wrap:wrap;gap:8px 20px;align-items:center;padding:12px 18px;border-bottom:1px solid var(--line);background:var(--panel)}
h1{font-size:18px;margin:0}.sub{color:var(--mid);font-size:13px}
main{max-width:1150px;margin:0 auto;padding:14px 18px;display:grid;gap:14px}
.cards{display:grid;gap:10px;grid-template-columns:repeat(auto-fit,minmax(150px,1fr))}
.card,.panel{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:10px 14px}
.k{font-size:12px;color:var(--mid);text-transform:uppercase;letter-spacing:.04em}.v{font-size:26px;font-variant-numeric:tabular-nums;margin-top:2px}
.v small{font-size:13px;color:var(--mid)}
.light{display:inline-block;width:16px;height:16px;border-radius:50%;background:var(--mid);vertical-align:-2px;margin-right:6px}
.light.ok{background:var(--ok)}.light.bad{background:var(--bad)}.light.idle{background:var(--mid)}
.grid{display:grid;gap:12px;grid-template-columns:repeat(auto-fit,minmax(300px,1fr))}
canvas{width:100%;height:120px;display:block}canvas.big{height:200px}.t{display:flex;justify-content:space-between;gap:10px;font-size:12px;color:var(--mid)}
.legend{font-size:12px;color:var(--mid);margin-top:6px;display:flex;flex-wrap:wrap;gap:4px 16px}.sw{display:inline-block;width:14px;height:8px;border-radius:2px;margin-right:5px;vertical-align:middle}
.model{font-size:16px;font-weight:600;margin:6px 0 2px}
@media (max-width:560px){main{padding:10px 12px}.v{font-size:22px}}
</style></head><body>
<header><div><h1>Raspberry Pi 4 edge dashboard</h1><div class="sub">Replay of recorded data on the Pi (not hardware in the loop). Updates once per second.</div></div>
<div class="card" style="margin-left:auto"><div class="k">Pi health</div><span id="hl" class="light"></span><b id="ht">no data</b></div></header>
<main>
<div class="cards">
 <div class="card"><div class="k">CPU temperature</div><div class="v" id="v_temp">&mdash;</div></div>
 <div class="card"><div class="k">Throttle flag</div><div class="v" id="v_thr">&mdash;</div></div>
 <div class="card"><div class="k">CPU frequency</div><div class="v" id="v_freq">&mdash;</div></div>
 <div class="card"><div class="k">Load per core (%)</div><div class="v" id="v_load">&mdash;</div></div>
 <div class="card"><div class="k">RAM used</div><div class="v" id="v_ram">&mdash;</div></div>
</div>
<div class="panel"><div class="k">Detector (Base IQR bound, q = 5 persistence)</div>
 <div class="model" id="d_label">no detector running</div><div class="sub" id="d_speed"></div>
 <div class="cards" style="margin-top:8px">
  <div class="card"><div class="k">Alarm</div><div class="v"><span id="al" class="light idle"></span><span id="at" style="font-size:20px">not running</span></div></div>
  <div class="card"><div class="k">Last EoE / IQR bound</div><div class="v" id="d_eoe">&mdash;</div></div>
  <div class="card"><div class="k">Step</div><div class="v" id="d_step">&mdash;</div></div>
  <div class="card"><div class="k">Detection delay</div><div class="v" id="d_delay">&mdash;</div></div>
  <div class="card"><div class="k">Flags inside / outside attack</div><div class="v" id="d_flags">&mdash;</div></div>
 </div>
 <div class="t" style="margin-top:10px"><span>Error of estimation (EoE) over the replay</span></div><canvas id="c_eoe" class="big"></canvas>
 <div class="legend"><span><i class="sw" style="background:var(--blue)"></i>EoE</span><span><i class="sw" style="background:var(--ink)"></i>IQR bound</span>
  <span><i class="sw" style="background:var(--amber);opacity:.4"></i>attacked window (halt, ground truth of the replay)</span><span><i class="sw" style="background:var(--bad)"></i>flagged step</span></div>
 <div class="t" style="margin-top:10px"><span>Energy per 5 min step (kWh)</span></div><canvas id="c_y" class="big"></canvas>
 <div class="legend"><span><i class="sw" style="background:var(--blue)"></i>reported value (attacked)</span><span><i class="sw" style="background:var(--mid)"></i>true value</span>
  <span><i class="sw" style="background:var(--green)"></i>estimate from the model</span></div>
</div>
<div class="grid">
 <div class="panel"><div class="t"><span>CPU temperature (&deg;C), limit 70</span><span>last 6 min</span></div><canvas id="c_temp"></canvas></div>
 <div class="panel"><div class="t"><span>CPU frequency (MHz)</span><span>last 6 min</span></div><canvas id="c_freq"></canvas></div>
 <div class="panel"><div class="t"><span>Load per core (%)</span><span>last 6 min</span></div><canvas id="c_load"></canvas>
  <div class="legend"><span style="color:#0072B2">core 0</span><span style="color:#D55E00">core 1</span><span style="color:#2EB88A">core 2</span><span style="color:#E69F00">core 3</span></div></div>
 <div class="panel"><div class="t"><span>RAM used (MB)</span><span>last 6 min</span></div><canvas id="c_ram"></canvas></div>
</div>
<div class="sub">Health light: red if temperature &gt; 70 &deg;C or the throttle flag is not 0x0.</div>
</main>
<script>
const $=id=>document.getElementById(id), css=n=>getComputedStyle(document.documentElement).getPropertyValue(n).trim();
function chart(id,series,colors,lo,hi,o){
  o=o||{};const c=$(id),r=c.getBoundingClientRect(),d=window.devicePixelRatio||1;c.width=Math.round(r.width*d);c.height=Math.round(r.height*d);
  const g=c.getContext('2d');g.setTransform(d,0,0,d,0,0);const w=r.width,h=r.height,L=40,R=6,T=6,B=o.xmax?20:4,pw=w-L-R,ph=h-T-B,N=o.N||120;
  const Y=v=>T+ph*(1-(Math.min(Math.max(v,lo),hi)-lo)/(hi-lo));
  const X=(i,len)=>o.xmax?L+pw*i/o.xmax:L+pw*(i+N-len)/(N-1);
  g.font='11px Georgia,serif';g.lineWidth=1;g.strokeStyle=css('--line');g.fillStyle=css('--mid');
  if(o.shade){const x0=L+pw*o.shade[0]/o.xmax,x1=L+pw*o.shade[1]/o.xmax;g.fillStyle=css('--amber');g.globalAlpha=.25;g.fillRect(x0,T,Math.max(2,x1-x0),ph);g.globalAlpha=1;g.fillStyle=css('--mid')}
  [lo,(lo+hi)/2,hi].forEach(v=>{g.beginPath();g.moveTo(L,Y(v));g.lineTo(w-R,Y(v));g.stroke();g.fillText((+v.toFixed(2)).toString(),2,Y(v)+4)});
  if(o.xmax){for(let k=0;k<=4;k++){const s=Math.round(o.xmax*k/4);g.fillText(s,L+pw*s/o.xmax-8,h-5)}}
  if(o.ref!=null){g.setLineDash([6,4]);g.strokeStyle=css('--ink');g.lineWidth=1.3;g.beginPath();g.moveTo(L,Y(o.ref));g.lineTo(w-R,Y(o.ref));g.stroke();g.setLineDash([]);g.lineWidth=1}
  series.forEach((s,si)=>{g.strokeStyle=colors[si];g.lineWidth=1.5;g.setLineDash((o.dash&&o.dash[si])?[4,3]:[]);g.beginPath();let st=false;
    s.forEach((v,i)=>{if(v==null)return;const x=X(o.xs?o.xs[i]:i,s.length),y=Y(v);if(!st){g.moveTo(x,y);st=true}else g.lineTo(x,y)});g.stroke();g.setLineDash([])});
  if(o.flags){g.fillStyle=css('--bad');o.flags.forEach((f,i)=>{if(f){const x=X(o.xs[i],o.flags.length);g.fillRect(x-1,T+ph-7,2.5,7)}})}
}
const CORE=['#0072B2','#D55E00','#2EB88A','#E69F00'];
function render(j){
  const H=j.hist;if(H.length){const l=H[H.length-1];
    $('v_temp').textContent=l.temp_c.toFixed(1)+' °C';$('v_thr').textContent=l.throttled;$('v_freq').textContent=Math.round(l.arm_mhz)+' MHz';
    $('v_load').textContent=l.load.map(x=>Math.round(x)).join(' / ');$('v_ram').textContent=Math.round(l.ram_used_mb)+' of '+Math.round(l.ram_total_mb)+' MB';
    const bad=l.temp_c>70||l.throttled!=='0x0';$('hl').className='light '+(bad?'bad':'ok');$('ht').textContent=bad?(l.temp_c>70?'over 70 °C':'throttled '+l.throttled):'healthy';
    const o={N:360};chart('c_temp',[H.map(e=>e.temp_c)],[css('--blue')],40,90,Object.assign({ref:70},o));chart('c_freq',[H.map(e=>e.arm_mhz)],[css('--blue')],0,2000,o);
    chart('c_load',[0,1,2,3].map(i=>H.map(e=>e.load[i])),CORE,0,100,o);
    chart('c_ram',[H.map(e=>e.ram_used_mb)],[css('--blue')],0,Math.ceil(l.ram_total_mb/500)*500,o);}
  const D=j.det,S=j.steps,live=D.age!==null&&(D.age<5||D.done);
  if(!live){$('al').className='light idle';$('at').textContent='not running';$('d_label').textContent='no detector running';return}
  $('d_label').textContent=D.label||'';
  const comp=D.rate?Math.round(300*D.rate):null;
  $('d_speed').textContent=D.rate?('Replay speed '+D.rate+' steps/s: one step is a 5 min report, so time is compressed '+comp+' times.'):'';
  $('al').className='light '+(D.flag?'bad':'ok');
  $('at').textContent=D.flag?'ALARM':(D.first_flag!=null?'normal now':'normal');
  $('d_eoe').innerHTML=D.eoe.toFixed(3)+' <small>/ '+(D.ub!=null?D.ub.toFixed(3):'?')+'</small>';
  $('d_step').innerHTML=D.step+(D.n?' <small>of '+D.n+'</small>':'');
  if(D.delay_steps!=null){$('d_delay').innerHTML=D.delay_steps+' steps <small>= '+(D.delay_steps*5)+' min recorded, '+(D.delay_s!=null?D.delay_s.toFixed(1)+' s in replay':'')+'</small>'}
  else{$('d_delay').innerHTML=D.first_flag!=null?'<small>alarm since step '+D.first_flag+'</small>':(D.onset!=null&&D.step<D.onset?'<small>no attack yet</small>':'<small>waiting</small>')}
  $('d_flags').innerHTML=D.flags_in+' <small>/ '+D.flags_out+'</small>';
  if(S.length){const n=D.n||S.length,xs=S.map(e=>e[0]),sh=(D.onset!=null&&D.end!=null)?[D.onset,D.end]:null;
    const ymaxE=Math.max(0.5,Math.max(...S.map(e=>e[1]))*1.15,(D.ub||0)*2.2);
    chart('c_eoe',[S.map(e=>e[1])],[css('--blue')],0,+ymaxE.toFixed(2),{xmax:n-1,xs:xs,ref:D.ub,flags:S.map(e=>e[2]),shade:sh});
    const vals=S.flatMap(e=>[e[3],e[4],e[5]]).filter(v=>v!=null),ymaxY=Math.max(0.6,Math.max(...vals)*1.1),yminY=Math.min(0,Math.min(...vals)*1.1);
    chart('c_y',[S.map(e=>e[4]),S.map(e=>e[5]),S.map(e=>e[3])],[css('--mid'),css('--green'),css('--blue')],+yminY.toFixed(2),+ymaxY.toFixed(2),{xmax:n-1,xs:xs,shade:sh,dash:[true,false,false]});}
}
let timer=null;
async function poll(){
  if(document.hidden){timer=setTimeout(poll,1000);return}
  try{const r=await fetch('/data',{cache:'no-store'});render(await r.json())}catch(e){$('ht').textContent='no connection';$('hl').className='light'}
  timer=setTimeout(poll,1000);
}
poll();
</script></body></html>
"""


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            body = PAGE.encode()
            ctype = "text/html; charset=utf-8"
        elif self.path == "/data":
            with LOCK:
                det = dict(DET)
                det["age"] = (time.time() - DET["last_seen"]) if DET["last_seen"] else None
                body = json.dumps(dict(hist=list(HIST), det=det, steps=list(STEPS))).encode()
            ctype = "application/json"
        else:
            self.send_response(404); self.end_headers(); return
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8080)
    a = ap.parse_args()
    threading.Thread(target=sampler, daemon=True).start()
    threading.Thread(target=det_listener, daemon=True).start()
    print(f"pi_dashboard on :{a.port}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", a.port), H).serve_forever()
