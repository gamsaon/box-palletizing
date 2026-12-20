"""Self-contained chart of development scores and learning curves. No network requests."""
import json
import os
from pathlib import Path
from hour_data import read, scenes
from hour_report import NAMES,history

DOC = scenes.BASE / 'runs' / 'scene_hour' / 'scene_hour_review.html'


def write(root,summary,records):
    target=DOC if root==scenes.BASE/'runs'/'scene_hour' else root/DOC.name
    p=read(root/'progress.json')
    labels=read(root/'settings.json')['labels']
    specs={x['key']:x['dims_mm'] for x in labels if x['pose']=='upright'}
    data={k:summary.get(k) for k in ['stage','updated','smoke','saved','started','quality','stop',
                                     'choice','comparisons','diagnostics','result','elapsed','warnings','checks','fusion_bound']}
    data.update(names=NAMES,specs=specs,training=records,root=str(root),start=p['start'],end=p.get('end'),
                frames=p['done']*104,size=p['bytes'],detail={})
    for name in summary.get('comparisons',{}):
        report=read(root/'evaluation'/(name+'.json'))
        data['detail'][name]={k:report[k]['subsets'] for k in ('direct','combined')}
        data['detail'][name]['missed']=report['missed']
    payload=json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('</','<\\/')
    tmp=target.with_suffix('.part')
    tmp.write_text(PAGE.replace('/*DATA*/',payload))
    os.replace(tmp,target)
    return target


PAGE=r"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>가상 투입구 · 13종 검증</title>
<style>
:root{--ink:#162d3e;--bg:#f4f6f8;--line:#d9e1e8;--light:#536777;--blue:#185eaf;--green:#006c5f;--rust:#a13a16}
*{box-sizing:border-box}body{margin:0;color:var(--ink);background:var(--bg);font:15px/1.65 system-ui,"Noto Sans CJK KR",sans-serif;font-variant-numeric:tabular-nums;word-break:keep-all}
main{max-width:1190px;margin:0 auto;padding:35px 28px 64px}
header{border-top:5px solid var(--ink);padding:20px 0 14px}
h1,h2,h3,p{margin:0}h1{font-size:34px;letter-spacing:-1.5px;line-height:1.4}h2{font-size:21px;letter-spacing:-.6px}h3{font-size:16px}
small,.dim,footer{font-size:13px;color:var(--light)}header>p{margin-top:4px}
.flex{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
.kicker{font-size:13px;color:var(--green);font-weight:750;letter-spacing:.6px}
section{border:1px solid var(--line);background:#fff;border-radius:12px;padding:21px 24px;margin-top:16px}
.stats{display:grid;grid-template-columns:repeat(4,1fr);margin:6px 0 12px;gap:12px}
.stat{border-bottom:2px solid var(--line);padding:14px 15px 16px;background:white;border-radius:6px}
.num{font-size:30px;letter-spacing:-1px;font-weight:750;line-height:1.35;margin-top:4px}
.positive{color:var(--green)}.warn{color:var(--rust)}.active{color:var(--blue)}
.note{margin-top:8px;color:var(--light);font-size:14px}
select,button{border:1px solid #b8c9d7;border-radius:7px;background:white;color:var(--ink);padding:8px 12px;max-width:100%;font:inherit;font-size:14px}
label{display:inline-flex;align-items:center;gap:6px;max-width:100%;font-size:14px}
table{border-collapse:collapse;width:100%;font-size:14px;white-space:nowrap}
th,td{border-bottom:1px solid #e4e9ed;text-align:right;padding:8px 10px}th{color:#465d70;font-size:13px;background:#f4f7fa}th:first-child,td:first-child{text-align:left}
tr:last-child td{border-bottom:0}tr.best{background:#e5f6ef;font-weight:650}
.scroll{overflow:auto;margin:12px 0 3px}.hidden{display:none!important}
.plots{display:grid;grid-template-columns:1fr 1fr;gap:18px;margin-top:14px}
svg{display:block;width:100%;height:auto;overflow:visible}svg text{font:12px system-ui;fill:#516579}
.legend{font-size:13px;margin:12px 0;display:flex;align-items:center;gap:16px;flex-wrap:wrap}
.dot{display:inline-block;width:11px;height:11px;vertical-align:0;margin-right:5px;border-radius:20px}
.flag{padding:10px 14px;background:#f1f5f9;margin-top:12px;border-radius:5px;border-left:3px solid var(--blue)}
.mini{display:flex;gap:8px;flex-wrap:wrap;margin-top:10px}
details{padding:10px 0}summary{cursor:pointer;font-weight:650}
footer{margin-top:16px;overflow-wrap:anywhere}
@media(max-width:760px){main{padding:16px 10px}section{padding:16px 12px}.stats{grid-template-columns:1fr 1fr;gap:7px}.stat{padding:12px 8px}.num{font-size:24px}h1{font-size:25px}.plots{grid-template-columns:1fr}.flex{align-items:flex-start}}
@media print{body{background:white;font-size:12px}main{padding:0}section,.stat{break-inside:avoid}select{border:0}.scroll{overflow:visible}table{font-size:11px}.plots{grid-template-columns:1fr 1fr}tr,td,th{padding:3px 6px}#refresh{display:none}}
</style></head>
<body><main>
<header><div class="flex"><div class="kicker">협동로봇설계　/　NERO · D435i　/　② + ④</div><div class="dim" id="date"></div></div>
<h1>13종 물체를 얼마나 잘 구분할까?</h1><p id="stage"></p><p class="dim" id="refresh"></p></header>
<div class="stats" id="stats"></div>
<section><h2>위치를 바꿔 확인한 실촬영 결과</h2>
<p class="note">한 칸에서 학습하고 반대 칸에서 평가했다. 영상 단독은 RGB와 깊이로 규격을 고른다. 결합은 상자 전용 모델과 기하 보정을 추가한다.</p>
<div id="overview" class="scroll"></div><p id="decision" class="flag"></p><p id="uncertainty" class="note"></p><p id="upper" class="note"></p></section>
<section id="curves"><div class="flex"><h2>과적합 확인</h2><label>내부 검증<select id="run"></select></label></div>
<div class="scroll" id="gap"></div><p class="note" id="cinfo"></p>
<div class="legend"><span><i class="dot" style="background:#185eaf"></i>학습용 실촬영</span><span><i class="dot" style="background:#007663"></i>검증용 실촬영</span><span><i class="dot" style="background:#9c6435"></i>검증용 합성</span><span>회색 띠는 선택된 회차</span></div>
<div class="plots"><div><h3>정답률이 높을수록 좋음</h3><div id="acc"></div></div><div><h3>손실이 낮을수록 좋음</h3><div id="loss"></div></div></div>
<p id="curveSummary" class="flag"></p>
<details><summary>각 회차의 수치 확인</summary><div id="numbers" class="scroll"></div></details>
<p class="note">같은 위치의 52배치를 반으로 나눴다. 두 집합 모두 13종이 들어 있고 같은 배치의 30장은 분리하지 않았다. 학습 손실이 줄 때 검증 손실이 최솟값보다 0.01 넘게 오르는지 본다. 이런 역전이 반복되거나 격차가 5%p를 넘으면서 역전되면 과적합을 의심한다. 격차만으로 확정하지 않는다.</p>
</section>
<section id="classes"><div class="flex"><h2>어디에서 틀렸을까?</h2>
<div class="mini"><select id="candidate" aria-label="비교 후보"></select><select id="metric" aria-label="판정 방식"><option value="direct">영상 단독</option><option value="combined">결합</option></select><select id="kind" aria-label="분류 기준"><option value="key">규격별</option><option value="color">색상별</option><option value="zone">위치별</option><option value="pose">자세별</option></select></div></div>
<p class="note">모든 길이는 mm 단위의 기준 치수다. 직육면체는 두 변과 높이, 원기둥은 지름과 높이, 육각기둥은 대면 거리와 높이를 표시했다.</p>
<div id="byclass" class="scroll"></div><details><summary id="mTitle">오답 배치</summary><div class="scroll" id="mistakes"></div></details></section>
<section id="general"><h2>다른 조건에서도 맞힐까?</h2><p class="note">색상과 각도는 실촬영 일부를 제외하고 새로 학습했다. 합성에는 양쪽 색과 모든 각도가 들어 있다. 나머지 입력 변화는 저장한 영상에서 모의 시험했다.</p><div class="scroll" id="tests"></div></section>
<section><h2>결과를 읽을 때</h2><p id="dataset"></p>
<p class="note">실촬영은 104개 배치에서 연속 30장씩 기록했다. 한 배치에서 16장 이상을 맞히면 과반으로 센다. 같은 배경과 물체를 여러 번 사용했으므로 이 수치에는 장소와 촬영 조건의 영향이 남는다.</p>
<p class="note">위치별 내부 선택은 반대편 칸의 실물 평가 결과를 조건 선택에 사용하지 않았다. 공통 후보는 같은 자료를 여러 조건으로 비교해 골랐다. 마지막 전체 학습의 정답률은 검증 표에 넣지 않았다. 실물 로봇과 현장 모델은 그대로다.</p>
<p id="end" class="note"></p></section>
<footer id="source"></footer></main>
<script>
const D=/*DATA*/;
const get=id=>document.getElementById(id), put=(id,s)=>get(id).textContent=s;
const fmt=x=>Number(x).toLocaleString('ko-KR'), pc=x=>(100*x).toFixed(2)+'%',sg=x=>(x>0?'+':'')+x;
const cell=x=>String(x).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
function table(id,head,rows,highlight=-1){
get(id).innerHTML='<table><thead><tr>'+head.map(s=>'<th>'+cell(s)+'</th>').join('')+'</tr></thead><tbody>'+rows.map((r,i)=>'<tr class="'+(i===highlight?'best':'')+'">'+r.map(x=>'<td>'+cell(x)+'</td>').join('')+'</tr>').join('')+'</tbody></table>'}
const R=D.comparisons||{},pick=D.choice,cur=pick||R.nested||R.baseline, ids=Object.keys(R);
put('date',(D.updated||'')+' KST');put('stage',(D.smoke?'축소 시험용 · ':'')+D.stage);
if(!D.elapsed){put('refresh','학습 중에는 45초마다 새로 불러옵니다.');setTimeout(()=>location.reload(),45000)}
const tiles=[['새 합성 영상',fmt(D.frames)+'개',fmt(D.frames/2)+'장면 · '+(D.size/1e9).toFixed(2)+' GB'],['영상 단독',cur?pc(cur.direct/3120):'—',cur?D.names[cur.name]+' · '+fmt(cur.direct)+'장':'검증 대기'],['결합',cur?pc(cur.combined/3120):'—','유지 기준 3,114장'],['과적합 의심',D.checks?D.warnings+'회':'—',fmt(D.checks||0)+'회 중간 점검']];
get('stats').innerHTML=tiles.map((t,i)=>'<div class="stat"><div>'+t[0]+'</div><div class="num '+(i===1?'active':'')+'">'+t[1]+'</div><small>'+t[2]+'</small></div>').join('');
table('overview',['조건','영상 단독','이전 대비','과반 / 104','직육면체','원기둥','육각기둥','결합'],ids.map(k=>{const v=R[k];return [D.names[k]||k,fmt(v.direct)+' / 3,120',sg(v.direct-2916)+'장',v.majority,fmt(v.families.B),v.families.C,v.families.H,fmt(v.combined)]}),pick?ids.indexOf(pick.name):-1);
put('decision',pick?(pick.qualified?'두 조건을 충족했다. ':'두 조건을 함께 만족하지 못했다. ')+D.names[pick.name]+' 조건은 영상 단독 '+sg(pick.delta.delta)+'장, 결합 '+sg(pick.combined_delta.delta)+'장이다.':'영상 단독 2,916장 초과와 결합 3,114장 이상을 함께 확인한다.');
if(pick){let d=pick.delta;put('uncertainty','배치별 개선 '+d.improved+'개 · 동일 '+d.tied+'개 · 하락 '+d.worse+'개. 배치 단위로 10,000회 재표집한 정답률 차이의 95% 구간은 '+d.ci95_pp.map(x=>sg(x.toFixed(2))).join(' ~ ')+'%p다. 후보를 고른 영향은 남는다.')}
if(D.fusion_bound)put('upper','기존 결합 규칙에서 각 영상에 가능한 13개 판정을 모두 대입한 계산 상한은 '+fmt(D.fusion_bound.max_correct)+'장이다. 이 자료에 한정한 상한이다.');
if(D.diagnostics?.gap)table('gap',['실촬영 위치 교차','학습 위치','반대 위치','격차','학습 손실','반대 위치 손실'],['old','new'].map(k=>{let v=D.diagnostics.gap[k];return [k==='old'?'이전 모델':'선택 후보',pc(v.train.acc),pc(v.held.acc),v.gap_pp.toFixed(2)+'%p',v.train.nll.toFixed(4),v.held.nll.toFixed(4)]}));
const runs={};(D.training||[]).sort((a,b)=>a.finished-b.finished).forEach(v=>(runs[v.model]??=[]).push(v));
const names=Object.keys(runs),colors=['#185eaf','#007663','#9c6435'];
function plot(el,rows,key){
 const W=490,H=225,L=55,T=16,B=31,R=20,fields=['train','val','sim'],values=rows.flatMap(a=>fields.map(k=>a[k][key]));
 const acc=key==='acc',lo=acc?Math.max(0,Math.floor((Math.min(...values)-.04)*10)/10):0;
 const hi=acc?1:Math.max(.05,Math.ceil(Math.max(...values)*20)/20);
 const x=i=>L+(W-L-R)*(rows.length===1?.5:i/(rows.length-1)),y=v=>T+(H-B-T)*(hi-v)/(hi-lo);
 let svg='<svg viewBox="0 0 '+W+' '+H+'" role="img" aria-label="'+(acc?'정답률':'손실')+' 추이">';
 const bx=x(rows.at(-1).best-1);
 svg+='<rect x="'+(bx-10)+'" y="'+T+'" width="20" height="'+(H-T-B)+'" rx="4" fill="#edf0f2"/>';
 for(let i=0;i<=4;i++){let v=lo+(hi-lo)*i/4;svg+='<path d="M '+L+' '+y(v)+' H '+(W-R)+'" stroke="#dae3ec"/><text x="'+(L-8)+'" y="'+(y(v)+4)+'" text-anchor="end">'+(acc?(v*100).toFixed(1)+'%':v.toFixed(3))+'</text>'}
 rows.forEach((r,i)=>svg+='<text x="'+x(i)+'" y="'+(H-8)+'" text-anchor="middle">'+r.epoch+'회</text>');
 fields.forEach((f,j)=>{
 svg+='<polyline fill="none" stroke="'+colors[j]+'" stroke-width="2.5" points="'+rows.map((r,i)=>x(i)+','+y(r[f][key])).join(' ')+'"/>';
 rows.forEach((r,i)=>svg+='<circle cx="'+x(i)+'" cy="'+y(r[f][key])+'" r="4" fill="'+colors[j]+'" stroke="white"><title>'+r.epoch+'회 · '+['학습','검증','합성'][j]+' '+(acc?pc(r[f][key]):r[f][key].toFixed(4))+'</title></circle>')});
 get(el).innerHTML=svg+'</svg>';
}
function renderCurves(){
 const r=runs[get('run').value],last=r.at(-1),best=r[last.best-1],warn=r.filter(a=>a.warning).length;
 plot('acc',r,'acc');plot('loss',r,'nll');
 put('cinfo','한 회는 해당 학습에 배정된 자료 전체를 적어도 한 번 사용한 기간이다. 이 조건의 학습에는 실촬영 '+fmt(last.train_real)+'장, 합성 '+fmt(last.train_synthetic)+'장이 들어갔다.');
 put('curveSummary','선택 시점 '+last.best+'회 · 검증 정답률 '+pc(best.val.acc)+' · 검증 손실 '+best.val.nll.toFixed(3)+' · 과적합 의심 '+warn+'회. '+(last.stop?'개선 정체로 조기 종료했다.':''));
 table('numbers',['회차','학습','실촬영 검증','합성 검증','격차','학습 손실','검증 손실','관찰'],r.map(a=>[a.epoch,pc(a.train.acc),pc(a.val.acc),pc(a.sim.acc),a.gap_pp.toFixed(2)+'%p',a.train.nll.toFixed(4),a.val.nll.toFixed(4),a.warning?'과적합 의심':a.reversal?'손실 역전':a.gap_flag?'격차 관찰':'—']),last.best-1);
}
function option(id,k,v){get(id).add(new Option(v,k))}
if(!names.length)get('curves').className='hidden';
else{names.forEach(n=>{let [,z,k,h]=n.split('_');option('run',n,z+'번 · '+D.names[k]+' · '+(h==='0'?'첫 분할':'반대 분할')+' ('+runs[n].filter(a=>a.warning).length+'회 의심)')});
 const most=names.slice().sort((a,b)=>runs[b].filter(r=>r.warning).length-runs[a].filter(r=>r.warning).length)[0];
 let pref=D.elapsed?most:D.training.at(-1).model;
 get('run').value=names.includes(location.hash.slice(1))?location.hash.slice(1):pref;
 get('run').onchange=()=>{history.replaceState(null,'','#'+get('run').value);renderCurves()};renderCurves()}
function label(k){
 const fixed={'black':'검정','white':'흰색',upright:'세움',_side:'옆면 1',_other:'옆면 2','2':'②','4':'④'};
 if(fixed[k])return fixed[k];
 const a=D.specs[k];if(!a)return k;
 return (k.startsWith('box')?'직육면체 ':k.startsWith('cyl')?'원기둥 ':'육각기둥 ')+a.join(' × ');
}
function compare(){
 const k=get('kind').value,m=get('metric').value,n=get('candidate').value;
 const ref=D.detail.baseline[m][k],candidate=D.detail[n][m][k];
 table('byclass',['대상','이전 정답','선택 정답','변화','정답률','과반 배치'],Object.keys(ref).sort().map(z=>{
 const [hit,c,maj,g]=candidate[z];return [label(z),fmt(ref[z][0]),fmt(hit)+' / '+fmt(c),sg(hit-ref[z][0]),pc(hit/c),maj+' / '+g]}));
 const misses=D.detail[n].missed.filter(r=>r[m]<30).sort((a,b)=>a[m]-b[m]);
 put('mTitle','오답이 한 장이라도 있는 배치 '+misses.length+'개');
 table('mistakes',['정답 규격','위치','색상','자세','정답 / 30','영상 단독 오답'],misses.map(r=>[label(r.key),label(r.zone),label(r.color),label(r.pose),r[m],Object.entries(r.miss).map(([k,v])=>label(k)+' ('+v+')').join(', ')||'없음']));
}
if(!R.baseline)get('classes').className='hidden';
else{ids.forEach(k=>option('candidate',k,D.names[k]||k));get('candidate').value=cur.name;
['candidate','metric','kind'].forEach(k=>get(k).onchange=compare);compare()}
const g=D.diagnostics||{},extra=[],tests={rotate45:'45° 회전',rotate90:'90° 회전',depth_patch:'일부 깊이 누락',depth_noise:'깊이 잡음',depth_missing:'깊이 전체 누락',dim:'밝기 −10%',bright:'밝기 +10%'};
function addTest(title,v,n,majority){extra.push([title,fmt(v)+' / '+fmt(n),pc(v/n),majority])}
if(g.synthetic){addTest('합성 별도 검증 · 이전',g.synthetic.before,g.synthetic.n,'—');addTest('합성 별도 검증 · 새 모델',g.synthetic.after,g.synthetic.n,'—')}
if(g.color)addTest('두 색상 분리',g.color.correct,g.color.n,g.color.majority+' / 104');
if(g.angle)addTest('상자 각도 3구간 분리',g.angle.correct,g.angle.n,g.angle.majority+' / 64');
for(const [k,r] of Object.entries(g.perturb||{}))addTest(tests[k],r[0],r[1],r[2]+' / 104');
if(!extra.length)get('general').className='hidden';else table('tests',['영상 단독 시험','정답','정답률','과반 배치'],extra);
put('dataset',D.start+' ~ '+D.end+' KST 수집. 각 칸에 한 물체씩 배치했다. '+(D.quality?'학습용 전체 자료는 새 합성 '+fmt(D.quality.new)+'개, 이전 합성 '+fmt(D.quality.prior)+'개, 실촬영 '+fmt(D.quality.real)+'장이다.':'현재 자료를 검사하고 있다.'));
put('end',D.stop||'');put('source','scene_hour · '+D.root+' · 원본 자료, 중간 가중치와 검증 기록');
</script></body></html>"""
