"""A portable, deterministic reader. All plot inputs are embedded numerical data."""
import json
from .records import COLORS


def document(data):
    payload = dict(grain=data.grain, layers=data.layers, phases=COLORS,
                   series=data.metadata["series"], template=data.metadata["template_sha256"],
                   solver=data.metadata["solver_version"])
    encoded = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    return PAGE.replace("__RECORDS__", encoded)


PAGE = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>Pyneral v7 · 单颗粒反应剖面</title>
<style>
:root{color:#173448;background:#f3f5f5;font:15px/1.5 system-ui,"Microsoft YaHei",sans-serif;
font-variant-numeric:tabular-nums;--dim:#4f6576;--accent:#05695f;--rule:#d5dedf}
*{box-sizing:border-box}body{margin:0}main{max-width:1130px;margin:auto;padding:28px 4vw;background:white}
header,.row,.nav{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
header{padding-bottom:15px;border-bottom:1px solid var(--rule)}header strong{letter-spacing:.13em;color:var(--accent)}
h1{font-size:26px;margin:18px 0 12px;letter-spacing:.015em}h2{font-size:17px;margin:0}
p,small,footer,header span,.dim{font-size:13px;color:var(--dim)}p{margin:7px 0 14px}
.metrics{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;background:#eef5f4;padding:13px 18px}
.metrics span{display:block;font-size:13px;color:var(--dim)}.metrics b{display:block;font-size:21px;font-weight:600}
.metrics b small{font-weight:normal;margin-left:4px}button,select{background:white;border:1px solid #9bb0b5;
border-radius:4px;padding:6px 10px;color:var(--accent);font:inherit;cursor:pointer}button:hover{background:#e4efed}
button:disabled{opacity:.4;cursor:default}input[type=range]{flex:1;min-width:120px;accent-color:var(--accent);cursor:pointer}
.nav{margin:17px 0 7px}.nav button{font-size:14px}.row{margin-top:18px}select{font-size:13px}
#trend,#profile{display:block;width:100%;height:auto;overflow:visible}#trend{cursor:crosshair}
svg text{font:13px system-ui,"Microsoft YaHei",sans-serif;fill:#355264}#keys{display:flex;gap:13px;flex-wrap:wrap;
font-size:13px;color:#2c485a;justify-content:center;margin-top:8px}#keys i{display:inline-block;width:11px;height:11px;margin-right:4px}
#keys span{white-space:nowrap}.table{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:13px;white-space:nowrap}
th,td{text-align:right;padding:8px 7px;border-bottom:1px solid #dce3e6}
th{font-weight:500;background:#f2f5f6}td:first-child,th:first-child{text-align:left}
tbody tr:hover{background:#eef6f5}footer{border-top:1px solid var(--rule);padding-top:14px;margin-top:20px;overflow-wrap:anywhere}
@media(max-width:700px){main{padding:18px 12px}.metrics{grid-template-columns:1fr 1fr;padding:10px 12px}
h1{font-size:21px}.metrics b{font-size:17px}#keys{gap:7px}svg text{font-size:19px}.nav{gap:5px}}
</style></head>
<body><main><header><strong>PYNERAL v7</strong><span id="identity"></span></header>
<div class="row"><h1>赤铁矿颗粒的反应进程</h1><span id="time" aria-live="polite"></span></div>
<div class="metrics" id="metrics"></div>
<div class="nav"><button id="prev" aria-label="上一个接受态">上一步</button>
<input type="range" id="step" min="0" step="1" aria-label="接受态序号">
<button id="next" aria-label="下一个接受态">下一步</button>
<select id="marks" aria-label="按母矿消耗比例定位"><option value="">按母矿消耗定位</option></select></div>
<p id="note"></p>
<div class="row"><h2>整粒赤铁矿净消耗 (%)</h2><small>点击曲线区域可查看该时刻之前最近的接受态</small></div>
<svg id="trend" role="img" aria-label="物理时间与母矿消耗" viewBox="0 0 880 142"></svg>
<div class="row"><h2>球壳体积组成 (%)</h2>
<select id="basis" aria-label="径向坐标"><option value="radius">距球心半径 (µm)</option>
<option value="normal">归一化半径 r/R</option><option value="depth">距表面深度 (µm)</option></select></div>
<div id="keys"></div><svg id="profile" role="img" aria-label="各壳层矿物体积和孔隙比例" viewBox="0 0 880 208"></svg>
<p>一维球壳平均值。横向宽度为真实壳厚或相对壳厚，色块堆叠顺序没有空间含义。Au 仅作元素收支记录。</p>
<div class="row"><h2>壳层化学与五相质量分数</h2><small>按球心到表面排列</small></div>
<p>Hem、Ccp、Bn、Py、Mag 共用五相质量分母。母矿净消耗按各壳初始摩尔量计算，负数表示净增加。</p>
<div class="table"><table><thead><tr><th>壳层</th><th>半径区间 (µm)</th><th>pH</th><th>pe</th><th>孔隙度 (%)</th>
<th>净消耗 (%)</th><th>Hem (%)</th><th>Ccp (%)</th><th>Bn (%)</th><th>Py (%)</th><th>Mag (%)</th></tr></thead>
<tbody id="shells"></tbody></table></div>
<footer>单条未标定计算轨迹。空值显示为 —。小幅变化可能低于数值分辨率。进度节点按首次跨越的相邻接受态报告。<br>
<span id="hash"></span></footer></main>
<script type="application/json" id="data">__RECORDS__</script>
<script>
"use strict";
const $=id=>document.getElementById(id), data=JSON.parse($("data").textContent);
const g=data.grain,l=data.layers,last=g.length-1,keys=Object.keys(data.phases),slider=$("step");
const labels=["赤铁矿","黄铜矿","斑铜矿","黄铁矿","磁铁矿","辉铜矿","单质铜","Au","孔隙"];
const num=(x,d=2)=>x===null?"—":(x!==0&&Math.abs(x)<10**-d?x.toExponential(2):x.toFixed(d));
const pct=x=>x===null?null:100*x, unit=g[last].t_h>48?"d":"h",T=q=>q["t_"+unit],end=T(g[last]);
const line=(a,b,c,d,s="#a6b5bb")=>'<line x1="'+a+'" y1="'+b+'" x2="'+c+'" y2="'+d+'" stroke="'+s+'"/>';
const text=(x,y,z,a="middle")=>'<text x="'+x+'" y="'+y+'" text-anchor="'+a+'">'+z+'</text>';
const low=Math.min(0,...g.map(q=>pct(q.X_Hem))),high=Math.max(1,...g.map(q=>pct(q.X_Hem)));
const X=q=>73+775*T(q)/end,Y=q=>108-90*(pct(q.X_Hem)-low)/(high-low);
let trace="M"+X(g[0])+" "+Y(g[0]);
for(let i=1;i<=last;i++)trace+="H"+X(g[i])+"V"+Y(g[i]);
let graph=line(73,108,848,108)+line(73,18,73,108);
for(let i=0;i<=2;i++){
 let y=108-i*45;
 graph+=text(65,y+4,num(low+(high-low)*i/2,1),"end")+line(73,y,848,y,"#e5ebed");
}
for(let i=0;i<=4;i++)graph+=text(73+i*775/4,135,num(end*i/4,2)+" "+unit);
graph+='<path d="'+trace+'" stroke="#006f68" fill="none" stroke-width="2.6"/>';
slider.max=last;
$("identity").textContent=data.series+" 组  /  "+l[0].length+" 壳  /  "+last+" 个接受步";
$("hash").textContent=data.solver+" · 输入 SHA-256  "+data.template;
$("keys").innerHTML=keys.map((k,i)=>'<span><i style="background:'+data.phases[k]+'"></i>'+labels[i]+'</span>').join("");
for(const n of [1,5,10,20,30,50,70,90,99]){
 const i=g.findIndex(q=>q.X_Hem>=n/100);
 let opt=new Option(n+"%"+(i<0?" · 未达到":""),String(n));opt.disabled=i<0;opt.dataset.i=i;$("marks").add(opt);
}
function draw(idx,mark){
 const i=Math.max(0,Math.min(last,idx)),q=g[i],rows=l[i],mode=$("basis").value;
 slider.value=i;$("prev").disabled=i===0;$("next").disabled=i===last;
 $("time").textContent="第 "+i+" 步  ·  "+num(q.t_h,4)+" h  /  "+num(q.t_d,5)+" d";
 $("metrics").innerHTML=[["整粒赤铁矿净消耗",num(pct(q.X_Hem),3),"%"],["颗粒半径",num(q.R_um,3),"µm"],
 ["孔隙度",num(pct(q.porosity),3),"%"],["全釜累计释硫",num(q.cumulative_S_release_mol_vessel*1e6,4),"µmol"]]
 .map(a=>"<div><span>"+a[0]+"</span><b>"+a[1]+"<small>"+a[2]+"</small></b></div>").join("");
 if(!mark)$("marks").value="";
 $("note").textContent=mark?mark+"% 首次跨越区间为 "+num(g[Math.max(0,i-1)].t_s,4)+" 至 "+num(q.t_s,4)+" s，显示上界状态。":
 "滑块按接受态排序，间隔不等时。下方横轴按实际物理时间绘制。";
 $("trend").innerHTML=graph+line(X(q),10,X(q),110,"#953d2b")+'<circle cx="'+X(q)+'" cy="'+Y(q)+'" r="4" fill="#b54b36"/>';
 let svg="",max=mode==="normal"?1:q.R_um;
 for(let k=0;k<=4;k++)svg+=text(65,166-37.5*k,k*25,"end")+text(73+775*k/4,193,num(max*k/4));
 for(const row of rows){
  let a=mode==="depth"?row.depth_near_um:row.inner_um,b=mode==="depth"?row.depth_far_um:row.outer_um;
  if(mode==="normal"){a=row.r_R_low;b=row.r_R_high}
  const x=73+775*a/max,w=775*(b-a)/max;
  let y=162;
  keys.forEach((name,j)=>{
   const p=row[name+"_vol_pct"],h=p*1.5;
   y-=h;
   if(p>0)svg+='<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" fill="'+data.phases[name]+'"><title>第 '+(row.shell+1)+' 壳 · '+labels[j]+' '+num(p,4)+'%</title></rect>';
  });
  svg+=line(x,12,x,162,"#ffffff");
 }
 $("profile").innerHTML=svg+line(73,162,848,162)+line(73,162,73,12);
 $("shells").innerHTML=rows.map(r=>"<tr><td>"+(r.shell+1)+"</td><td>"+num(r.inner_um)+" – "+num(r.outer_um)+"</td>"+
 [r.pH,r.pe,r.Pore_vol_pct,pct(r.X_Hem),...keys.slice(0,5).map(k=>r[k+"_wt_pct"])].map(v=>"<td>"+num(v,3)+"</td>").join("")+"</tr>").join("");
}
$("prev").onclick=()=>draw(+slider.value-1);$("next").onclick=()=>draw(+slider.value+1);
slider.oninput=()=>draw(+slider.value);$("basis").onchange=()=>draw(+slider.value,$("marks").value);
$("marks").onchange=e=>{const o=e.target.selectedOptions[0];if(o.value)draw(+o.dataset.i,o.value);else draw(+slider.value)};
$("trend").onclick=e=>{const area=$("trend").getBoundingClientRect(),t=((e.clientX-area.left)*880/area.width-73)*end/775;
 let i=0;while(i<last&&T(g[i+1])<=t)i++;draw(i)};
draw(last);
</script></body></html>"""
