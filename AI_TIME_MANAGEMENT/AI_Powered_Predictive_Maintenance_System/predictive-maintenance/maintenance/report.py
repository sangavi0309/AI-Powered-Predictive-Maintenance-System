"""Generate a self-contained local dashboard. No web server or CDN required."""
from .config import OUTPUT_DIR

def write_dashboard(df):
    records = df.to_json(orient="records", date_format="iso")
    records = records.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    template = r"""<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Predictive Maintenance | Fleet Monitor</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#08131e;color:#e4edf3;font:15px system-ui,sans-serif}main{max-width:1200px;margin:auto;padding:32px}header{display:flex;justify-content:space-between;align-items:center;gap:16px;flex-wrap:wrap;border-bottom:1px solid #23394b;padding-bottom:18px}h1{font-size:27px;letter-spacing:-.5px;margin:0}h2{font-size:18px;margin:0 0 12px}.muted{color:#9aafbf;font-size:13px}.tag{color:#58d9c2;background:#143a3b;border:1px solid #2e7069;padding:7px 12px;border-radius:8px}.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(145px,1fr));gap:12px;margin:22px 0}.card,.panel{background:#112332;border:1px solid #274154;border-radius:12px;padding:17px}.num{font-size:29px;font-weight:700;margin-top:6px}.healthy{color:#58d9a6}.warning{color:#fbbf63}.critical{color:#ff8383}.panel{margin-top:14px;overflow:auto}.controls{display:flex;flex-wrap:wrap;align-items:center;gap:12px;margin:10px 0 18px}select{background:#091c2a;border:1px solid #466276;color:#e4edf3;border-radius:6px;padding:8px;min-width:140px}label{font-size:13px;color:#9aafbf}canvas{width:100%;height:280px;display:block}table{width:100%;border-collapse:collapse;white-space:nowrap}th,td{text-align:left;padding:10px;border-bottom:1px solid #274154;font-size:13px}th{color:#9aafbf;cursor:pointer}tr:hover{background:#173247}.legend{display:flex;gap:18px;flex-wrap:wrap;font-size:13px;color:#b9cbd5}.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:5px}button{background:#163c4e;border:1px solid #41657a;color:white;border-radius:6px;padding:8px;cursor:pointer}footer{margin-top:22px;color:#9aafbf;font-size:13px}@media(max-width:600px){main{padding:14px}canvas{height:235px}}
</style></head><body><main>
<header><div><h1>Fleet health monitor</h1><div class="muted">AI-powered predictive maintenance · Synthetic demonstration</div></div><span class="tag">● Offline replay</span></header>
<section class="cards" id="cards"></section>
<section class="panel"><h2>Sensor trends & predictions</h2><div class="controls"><label for="machine">Equipment</label><select id="machine"></select><label for="metric">Metric</label><select id="metric">
<option value="temperature">Temperature (°C)</option><option value="vibration">Vibration (mm/s)</option><option value="pressure">Pressure (bar)</option><option value="rpm">Speed (rpm)</option><option value="failure_probability">Failure likelihood score (%)</option><option value="predicted_rul">Estimated RUL (cycles)</option><option value="anomaly_score">Anomaly residual</option></select></div>
<canvas id="chart" aria-label="Time-series chart"></canvas><div class="legend" id="legend"></div><p class="muted" id="detail"></p></section>
<section class="panel"><h2>Latest equipment status</h2><div class="controls"><label for="filter">Status</label><select id="filter"><option>All</option><option>Healthy</option><option>Warning</option><option>Critical</option></select><button id="download">Export latest CSV</button></div><table><thead><tr><th>Machine</th><th>Cycle</th><th>Risk score</th><th>RUL (cycles)</th><th>Health</th><th>Anomaly</th><th>Alert</th></tr></thead><tbody id="fleet"></tbody></table></section>
<footer>Forecasts are one cycle ahead. RUL is capped at 125 cycles. Alerts are demonstration thresholds, not validated industrial safety decisions.</footer>
</main>
<script id="data" type="application/json">__DATA__</script>
<script>
const rows=JSON.parse(document.getElementById('data').textContent), groups={};
for(const r of rows)(groups[r.machine_id] ||= []).push(r);
const ids=Object.keys(groups).sort();
for(const id of ids)groups[id].sort((a,b)=>a.cycle-b.cycle);
const latest=ids.map(id=>groups[id].at(-1)).sort((a,b)=>b.severity-a.severity||b.failure_probability-a.failure_probability);
const $=id=>document.getElementById(id);
const fmt=(n,d=1)=>Number(n).toFixed(d);
const add=(el,tag,text,cls)=>{let n=document.createElement(tag);n.textContent=text;if(cls)n.className=cls;el.appendChild(n);return n};
for(const [label,value,cls] of [['Machines',ids.length,''],['Healthy',latest.filter(r=>r.status==='Healthy').length,'healthy'],['Warning',latest.filter(r=>r.status==='Warning').length,'warning'],['Critical',latest.filter(r=>r.status==='Critical').length,'critical'],['Anomaly events',rows.filter(r=>r.anomaly).length,'warning']]){
 let c=add($('cards'),'div','','card');add(c,'div',label,'muted');add(c,'div',value,'num '+cls)}
for(const id of ids){let op=add($('machine'),'option',id);op.value=id}
$('machine').value=latest[0].machine_id;
function drawTable(){const body=$('fleet');body.replaceChildren();for(const r of latest.filter(r=>$('filter').value==='All'||r.status===$('filter').value)){
 let tr=add(body,'tr','');for(const v of [r.machine_id,r.cycle,fmt(r.failure_probability*100)+'%',fmt(r.predicted_rul),r.status+' · '+fmt(r.health_score,0)+'/100',r.anomaly?'Flagged':'Normal',r.alert])add(tr,'td',v,typeof v==='string'&&v.startsWith(r.status)?r.status.toLowerCase():'');}}
function draw(){
 const c=$('chart'), ctx=c.getContext('2d'), series=groups[$('machine').value], metric=$('metric').value, rect=c.getBoundingClientRect(), dpr=devicePixelRatio||1;
 c.width=rect.width*dpr;c.height=rect.height*dpr;ctx.scale(dpr,dpr);
 const w=rect.width,h=rect.height,p=48, pw=w-2*p,ph=h-2*p;
 const risk=metric==='failure_probability', convert=x=>risk?x*100:x;
 const a=series.map(r=>[r.cycle,convert(r[metric])]);
 const sensors=['temperature','vibration','pressure','rpm'];
 const b=sensors.includes(metric)?series.map(r=>[r.cycle+1,r['next_'+metric]]):metric==='anomaly_score'?series.map(r=>[r.cycle,r.anomaly_threshold]):[];
 const all=a.concat(b), xmin=all[0][0],xmax=Math.max(...all.map(v=>v[0]));
 let ymin=risk?0:Math.min(...all.map(v=>v[1])),ymax=risk?100:Math.max(...all.map(v=>v[1]));if(ymax===ymin)ymax=ymin+1;
 const x=n=>p+(n-xmin)/(xmax-xmin||1)*pw,y=n=>p+ph-(n-ymin)/(ymax-ymin)*ph;
 ctx.font='11px system-ui';ctx.textAlign='right';ctx.fillStyle='#9aafbf';ctx.strokeStyle='#274154';
 for(let i=0;i<=4;i++){let t=ymin+(ymax-ymin)*i/4,yy=y(t);ctx.beginPath();ctx.moveTo(p,yy);ctx.lineTo(w-p,yy);ctx.stroke();ctx.fillText(fmt(t,1),p-6,yy+4)}
 ctx.textAlign='center';for(let i=0;i<=4;i++){let t=Math.round(xmin+(xmax-xmin)*i/4);ctx.fillText(t,x(t),h-p+20)}ctx.fillText('Operating cycle',w/2,h-6);
 function line(vals,color,dash){ctx.beginPath();ctx.strokeStyle=color;ctx.lineWidth=2;ctx.setLineDash(dash);vals.forEach((v,i)=>i?ctx.lineTo(x(v[0]),y(v[1])):ctx.moveTo(x(v[0]),y(v[1])));ctx.stroke();ctx.setLineDash([])}
 line(a,'#54dbc7',[]);if(b.length)line(b,'#fbbf63',[5,5]);
 ctx.fillStyle='#ff8383';series.filter(r=>r.anomaly).forEach(r=>{ctx.beginPath();ctx.arc(x(r.cycle),y(convert(r[metric])),3,0,Math.PI*2);ctx.fill()});
 const lg=$('legend');lg.replaceChildren();for(const [label,color] of [[sensors.includes(metric)?'Observed':'Model score','#54dbc7'],...(b.length?[[metric==='anomaly_score'?'Threshold':'One-cycle forecast','#fbbf63']]:[]),['Anomaly flag','#ff8383']]){let n=add(lg,'span','');let dot=add(n,'span','','dot');dot.style.background=color;n.append(document.createTextNode(label))}
 const last=series.at(-1);$('detail').textContent='Latest cycle '+last.cycle+' | '+last.status+' | Failure risk '+fmt(last.failure_probability*100)+'% | Estimated remaining life '+fmt(last.predicted_rul)+' cycles | '+last.alert;
}
$('machine').onchange=draw;$('metric').onchange=draw;$('filter').onchange=drawTable;window.addEventListener('resize',draw);
$('download').onclick=()=>{const keys=['machine_id','cycle','failure_probability','predicted_rul','status','health_score','anomaly','alert'];const q=v=>'"'+String(v).replaceAll('"','""')+'"';const text=[keys.join(','),...latest.map(r=>keys.map(k=>q(r[k])).join(','))].join('\n');let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([text],{type:'text/csv'}));a.download='latest_equipment.csv';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)};
drawTable();draw();
</script></body></html>"""
    path = OUTPUT_DIR / "dashboard.html"
    path.write_text(template.replace("__DATA__", records), encoding="utf-8")
    return path
