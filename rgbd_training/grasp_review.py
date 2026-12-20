"""Offline checks and a self-contained two-sheet grasp overlay review."""
import argparse
import base64
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

import grasp_preview as gp
from pick_geometry import SIDE_HEX_CLEARANCE_MM, SIDE_HEX_EXTRA_MM

SEED = 7309263851
DOC = Path('/home/operator/documents/palletizing/보고서/물체 인식과 이송/grasp_review.html')


def singles(path):
    selected = {}
    for meta in sorted(path.glob('trial_*.json')):
        r = json.loads(meta.read_text())
        selected[int(r['step'])] = meta.with_suffix('.npz')
    if set(selected) != set(range(105)):
        raise ValueError('완료된 실물 104건과 빈 판 한 건이 필요합니다.')
    return [selected[i] for i in range(105)]


def pairs():
    return [Path(r['rgbd']) for r in json.loads(gp.PAIRS.read_text())['selected']]


def percentiles(xs):
    if not xs:
        return None
    return [round(float(v), 3) for v in np.percentile(xs, [50, 95, 100])]


def invariants(result, frame):
    """Check math and units. These identities cannot verify the real mounting."""
    assert result['preview_only'] and not result['motion_allowed'] and not result['calibration_verified']
    if result.get('axis_ambiguous'):
        assert 'tcp_mm' not in result and 'orientation_xyzw' not in result
        assert result['status'] == 'review'
        return
    if result['status'] not in ('candidate', 'review'):
        assert 'tcp_mm' not in result and 'base_center_mm' not in result
        return
    c = np.array(result['base_center_mm'])
    p = np.array(result['tcp_mm'])
    up = np.array(result['up_base'])
    x = np.array(result['closing_axis_base'])
    h = result['nominal_height_mm']
    q = np.array(result['orientation_xyzw'])
    r = Rotation.from_quat(q).as_matrix()
    sides = np.array(result['sides_base_mm'])
    assert np.isclose(np.linalg.norm(q), 1)
    np.testing.assert_allclose(r[:, 2], -up, atol=1e-8)
    np.testing.assert_allclose(r[:, 0], x, atol=1e-8)
    mid = c
    tip_min = frame.floor_clearance
    if result.get('grasp_feature') == 'opposite_ridges':
        mid = c + (result['ridge_height_mm'] - h/2) * up
        lines = np.asarray(result['ridge_lines_base_mm'])
        assert lines.shape == (2, 2, 3)
        # Each endpoint of the closing diameter must lie on a real mesh
        # segment, rather than on a plane joining two adjacent vertices.
        for line, point in zip(lines, sides, strict=True):
            direction = line[1] - line[0]
            t = (point-line[0]) @ direction / (direction @ direction)
            assert 0 <= t <= 1
            np.testing.assert_allclose(line[0] + t*direction, point, atol=1e-7)
            assert abs(direction @ x) < 1e-7
        np.testing.assert_allclose((mid - p) @ up + result['groove_above_ridge_mm'], frame.groove)
        assert np.isclose(result['span_mm'] * np.cos(np.pi/6), result['across_flats_mm'])
        # Determine the exception independently from the horizontal mesh edge.
        axis = lines[0, 1] - lines[0, 0]
        dims = (h, round(float(np.linalg.norm(axis)), 6))
        if abs(axis @ up) < 1e-7 and dims in SIDE_HEX_CLEARANCE_MM:
            assert np.isclose(result['across_flats_mm'], h)
            assert np.isclose(result['groove_above_ridge_mm'], -SIDE_HEX_EXTRA_MM)
            tip_min = SIDE_HEX_CLEARANCE_MM[dims]
    np.testing.assert_allclose(sides.mean(0), mid)
    np.testing.assert_allclose(sides[1]-sides[0], x * result['span_mm'], atol=1e-8)
    np.testing.assert_allclose(c - up*h/2, result['floor_mm'])
    np.testing.assert_allclose(c + up*(h/2+frame.approach), result['hover_mm'])
    np.testing.assert_allclose(p + up*frame.groove, result['groove_mm'])
    np.testing.assert_allclose(p, c + up*(result['tip_height_mm']-h/2))
    # Round-trip from the proposed base frame using the independent inverse.
    np.testing.assert_allclose(gp.pixels(frame.rotation.T @ (c-frame.translation)),
                               result['center_px'], atol=1e-7)
    assert result['tip_height_mm'] >= tip_min - 1e-7
    assert result['tip_height_mm'] + frame.tcp - gp.G2_BODY_FACE_MM >= h + frame.floor_clearance - 1e-7


def simulate(net, cycles, seed):
    """Independent random single exposures, not repeated 15-frame bursts.

    The ray-caster returns the true FOOT, not the projected 3-D centre.
    Only RGB + noisy height + sheet number enter the prediction path.
    """
    import collect_scenes as scenes
    import supply_scene as render
    names, _, plan = scenes.plan(cycles, seed)
    errors, exact_errors, angles, span_err = [], [], [], []
    counts = Counter()
    for cycle in range(cycles):
        frames, zones, scoring = [], [], []
        for name, label in names.items():
            _, yaw, light, rs = plan[name][cycle]
            image, _, _, meta = render.render(label['zone'], label['key'], label['pose'],
                                                label['color'], yaw, np.random.default_rng(rs), light)
            frames.append(image)
            zones.append(label['zone'])
            scoring.append((label, yaw, meta))
        records, xy, raw = net.observations(frames, zones)
        for i, zone in enumerate(zones):
            one = slice(i, i+1)
            r = net.resolve(zone, frames[one], records[one], xy[one], raw[one], None, None)
            invariants(r, net.transform)
            counts['total'] += 1
            if 'tcp_mm' not in r:
                continue
            counts['predicted'] += 1
            lab, yaw, meta = scoring[i]
            h = float(meta['height_mm'])
            uv = np.array(meta['center_px']) + gp.SHEETS[zone][:2]
            ray = render.M @ np.r_[uv, 1.]
            truth = ray * (-render.D / (ray @ render.normal)) + render.normal*h/2
            error = float(np.linalg.norm(r['camera_center_mm'] - truth))
            errors.append(error)
            key = lab['key']
            side = lab['pose'] != 'upright'
            exact = (r['key'] == key and (r['posture'] == 'side') == side and
                     np.isclose(r['nominal_height_mm'], h) and r['color'] == lab['color'])
            if not exact:
                continue
            counts['exact'] += 1
            exact_errors.append(error)
            dims = lab['dims_mm']
            span = dims[0]
            if key.startswith('hex'):
                # Measure directly from the separate ray-caster's mesh.
                mesh = render._solid(key, lab['pose'])[0]
                span = np.ptp(mesh[:, 0])
                assert r.get('grasp_feature') == 'opposite_ridges'
                counts['hex_side' if side else 'hex_upright'] += 1
            span_err.append(abs(span - r['span_mm']))
            if key.startswith('cyl'):
                continue
            # Compare against the actual vertex radii of the rendered cap.
            # A lying prism has only one horizontal pair of opposite ridges.
            dirs = [yaw]
            if key.startswith('hex') and not side:
                cap = mesh[mesh[:, 2] == np.max(mesh[:, 2])]
                dirs = yaw + np.degrees(np.arctan2(cap[:, 1], cap[:, 0]))
            elif key.startswith('box') and dims[0] == dims[1]:
                dirs.append(yaw + 90)
            x = net.transform.rotation.T @ np.array(r['closing_axis_base'])
            rot = np.radians(dirs)
            choices = np.outer(np.cos(rot), render.U) + np.outer(np.sin(rot), render.V)
            angles.append(float(np.degrees(np.arccos(np.clip(np.max(np.abs(choices @ x)), 0., 1.)))))
    assert counts['total'] == cycles * 104
    assert max(span_err) < 1e-7
    return dict(seed=seed, **counts, center_mm=percentiles(errors), matched_mm=percentiles(exact_errors),
                angular_n=len(angles), angle_deg=percentiles(angles), span_mm=percentiles(span_err))


def score(src, net, dual=False):
    result = []
    for path in src:
        video = gp.read_video(path)
        output = net.estimate(video)
        row = json.loads(path.with_suffix('.json').read_text())
        case = row['case']
        for i, zone in enumerate(gp.ZONES):
            r = output[zone]
            invariants(r, net.transform)
            occupied = case is not None and (dual or case['zone'] == zone)
            stream = gp.LiveSheet(zone)
            jobs = [work for sample in video if (work := stream.observe(sample))]
            assert len(jobs) <= 1
            result.append(dict(step=row['step'], rgbd=path.as_uri(), triggered=bool(jobs), result=r, expected=(
                dict(key=case['key'], posture=case['pose'], height=case['nominal_mm'],
                     color=case['colors'][i] if dual else case['color']) if occupied else None)))
            if not dual:
                old = row['summary'][i]['checked']
                assert (old['direct'], old['color'], old['pose'], old['direct_votes']) == (
                    r['key'], r['color'], r['posture'], r['votes'])
            if occupied:
                # Lossless camera crop. The viewer projects the overlays separately.
                a, b, c, d = gp.SHEETS[zone]
                pic = video[len(video)//2][1][b:d, a:c]
                ok, image = cv2.imencode('.png', pic)
                if not ok:
                    raise IOError('검토용 이미지 생성 실패')
                result[-1].update(data=base64.b64encode(image).decode('ascii'), origin=[a, b])
    return result


def summary(rows):
    pos = [row for row in rows if row['expected']]
    predicted = [row['result'] for row in pos if 'tcp_mm' in row['result']]
    scores = Counter()
    for row in pos:
        r, t = row['result'], row['expected']
        scores[r['status']] += 1
        scores['triggers'] += int(row['triggered'])
        correct = True
        for k in ('key', 'color', 'posture'):
            valid = t[k] == r[k]
            scores[k] += int(valid)
            correct &= valid
        ok = r.get('nominal_height_mm') == t['height']
        scores['height'] += int(ok)
        scores['full'] += int(correct and ok)
        row['match'] = bool(correct and ok)
    blank = [row['result'] for row in rows if not row['expected']]
    return dict(n=len(pos), centers=sum('center_px' in r['result'] for r in pos),
                hold=sum(not r.get('match') and r['result']['status'] != 'candidate' for r in pos),
                poses=len(predicted), empty=len(blank),
                false_points=sum('center_px' in r for r in blank),
                blank_triggers=sum(x['triggered'] for x in rows if not x['expected']), **scores,
                center_spread_mm=percentiles([r['center_spread_mm'] for r in predicted]),
                yaw_spread_deg=percentiles([r['yaw_spread_deg'] for r in predicted
                                            if r.get('yaw_spread_deg') is not None]))



PAGE = """<!doctype html>
<html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>NERO 파지 좌표 검토</title>
<style>
*{box-sizing:border-box}body{background:#edf2f6;color:#152b3f;word-break:keep-all;font:16px/1.6 'Noto Sans CJK KR',sans-serif;margin:0}
main{max-width:1190px;margin:0 auto;padding:34px 22px 50px}h1{font-size:clamp(25px,4vw,38px);margin:0 0 6px;letter-spacing:-.045em}
h2{font-size:20px;margin:0 0 8px}p{margin:6px 0 14px}small{font-size:14px;color:#53687e}b{font-weight:700}
article,section{background:white;padding:22px;border:1px solid #d7e3eb;border-radius:15px;margin-top:18px}
header{font-size:13px;color:#006d67;font-weight:750;letter-spacing:.08em}
.warn{color:#82400b;background:#fff1d8;border-radius:9px;padding:11px 15px;margin:12px 0 0}
nav{display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin:13px 0}
select,button{border:1px solid #b5cbd9;background:white;color:#173753;padding:8px 11px;border-radius:8px;font:inherit;font-size:15px;cursor:pointer}
button{background:#113753;color:white;border-color:#113753}button:disabled{opacity:.47}
table{width:100%;border-collapse:collapse;text-align:right;font-variant-numeric:tabular-nums}td,th{padding:7px 6px;border-bottom:1px solid #e3eaf1}
th{font-size:14px;color:#627487}td:first-child,th:first-child{text-align:left}
#jump{max-width:100%}.grid{display:grid;grid-template-columns:1.12fr 1fr;gap:22px;align-items:center}.source{overflow-wrap:anywhere}
canvas{width:100%;border-radius:10px;display:block;background:#b2bdc6}
a{color:#005d81}summary{cursor:pointer}.source,pre,code{white-space:pre-wrap;word-break:break-all;overflow-wrap:anywhere;font-size:13px}
pre{background:#12283e;color:#def1ff;border-radius:8px;padding:15px;max-height:340px;overflow:auto}
.good,.flag{display:inline-block;border-radius:6px;background:#e1f6f2;color:#046254;font-size:14px;font-weight:700;padding:3px 9px}
.flag{color:#843708;background:#ffe8ce}#page{font-size:14px;color:#455e74}
#legend{font-size:14px;margin-top:6px}#legend span{margin-right:14px}#legend span:nth-child(1){color:#be3035}
#legend span:nth-child(2){color:#007047}#legend span:nth-child(3){color:#005ca8}#legend span:nth-child(4){color:#986000}
.scroll{overflow:auto}.stats td,.stats th{white-space:nowrap}.desc{color:#51667d;font-size:14px;margin:12px 0 2px}
@media(max-width:860px){.grid{grid-template-columns:1fr}section,article{padding:14px}main{padding:18px 12px}.stats{font-size:14px}}
</style>
<main>
<header>BOX PALLETIZING　/　D435i　·　G2　/　2026. 12. 18</header>
<h1>파지 위치와 방향 검토</h1>
<div>무늬판 ②와 ④에서 물체를 인식한 뒤 G2의 양쪽 팁이 어디에 놓이는지 확인합니다.</div>
<div class="warn"><b>실물 구동 전 검증이 필요합니다.</b> D435i와 NERO 사이의 변환값은 이전 카메라 보정에서 추정했습니다. 저장 영상만 사용하며 로봇을 구동하지 않습니다.</div>
<section>
<h2>촬영 결과</h2><div class="scroll"><table class="stats"><thead><tr><th>검증 유형</th><th>물체 수</th><th>중심 산출</th><th>규격</th><th>색</th><th>자세</th><th>높이 포함 일치</th><th>재확인</th><th>팁 좌표 보류</th></tr></thead><tbody id="score"></tbody></table></div>
<p class="desc" id="explain"></p><p class="desc" id="jitter"></p>
<p class="desc">정답은 촬영 안내에 적힌 규격·색·자세·바닥면 기준입니다. 재확인 규칙을 만들 때 이 데이터를 참고했습니다. 동일한 자료에서 경고를 검토한 결과만으로 새 배치의 성공률을 예측할 수 없습니다.</p>
</section>
<article>
<h2>물체별로 확인하기</h2>
<nav><select id="set" aria-label="시험 종류"><option value="new">한 개씩 촬영</option><option value="pair">두 개 동시 촬영</option></select>
<select id="filter" aria-label="선택 조건"><option value="all">전체 결과</option><option value="hex">육각기둥 모서리</option><option value="wrong">안내와 다른 결과</option><option value="warn">재확인 표시</option><option value="hold">팁 좌표 보류</option></select>
<select id="jump" aria-label="회차"></select>
<button id="prev">이전</button><button id="next">다음</button><span id="page"></span></nav>
<div id="record"><div class="grid">
<div><canvas id="pic" width="896" height="592"></canvas>
<div id="legend"><span>＋ 물체 중심</span><span>→ ← 닫힘 방향</span><span>□ 투영 윤곽</span><span>● 모서리</span></div>
<label><input id="lines" type="checkbox" checked> 표시 겹치기</label>　<small>15장 중 8번째 원본</small></div>
<div><span id="state"></span><h2 id="title"></h2><div id="target"></div>
<div id="prediction"></div><p id="reason"></p><p class="desc" id="faces"></p>
<table><thead><tr><th>base_link 추정값 · mm</th><th>X</th><th>Y</th><th>Z</th></tr></thead><tbody id="xyz"></tbody></table>
<p id="grip"></p><small id="ref"></small></div></div>
<details><summary>촬영 파일과 세부 좌표 보기</summary><p id="link" class="source"></p><pre id="raw"></pre></details>
</div></article>
<section><h2>좌표를 읽는 방법</h2>
<p>규격과 놓인 자세를 정한 다음 그 규격의 입체 윤곽을 영상에 투영해 중심과 방향을 구합니다. 높이는 판 위에 놓인 면에 따른 규격값입니다. 화면의 접근점과 팁 끝 중앙은 모두 그리퍼 끝점인 tcp_link의 후보 위치입니다. 상황에 따라 바닥과 그리퍼 본체의 간격을 확보하기 위해 물체의 절반 높이보다 위에 홈을 맞춥니다.</p>
<p>각도는 NERO 기준 X축에서 본 닫힘선의 방향이며 180°마다 같습니다. 원기둥은 지름을 가로지르는 예시 방향입니다. 육각기둥은 양쪽 팁의 홈을 서로 마주 보는 모서리에 맞춥니다. 세웠을 때는 위에서 본 육각형의 반대편 두 꼭짓점을 잇고, 눕혔을 때는 길이축에 직각으로 양옆 모서리를 잇습니다. 노란 선은 선택한 모서리, 노란 점은 홈을 맞출 위치입니다.</p>
<p>엔드팁 설계 모델에서 가로·세로 홈의 각도는 각각 120°입니다. 두 홈의 방향을 각 자세의 모서리와 대조했습니다. 모서리 간격은 정육각형의 대변 거리에 2/√3을 곱한 물체 치수입니다. 대변 거리 51, 61, 69 mm의 모서리 간격은 각각 58.9, 70.4, 79.7 mm입니다. 실제 G2 개방량은 팁 홈의 깊이와 형상을 반영해 별도로 확인해야 합니다. 대변 51 mm를 눕히면 모서리 높이는 25.5 mm이고 기존 바닥 이격을 유지한 팁 홈 중심은 30.0 mm입니다. 4.5 mm 차이가 있어 확인 표시를 붙였습니다. 실제 접촉과 파지력, 주변 간섭, 역기구학은 아직 검증하지 않았습니다.</p>
<p id="plane"></p>
<p>현재 팁 치수와 접근 간격을 가져와 사용했습니다. 두 물체를 함께 놓은 결과도 각 칸의 독립적인 기하 계산입니다. 다른 물체나 검사대와의 간섭까지 확인하려면 보정한 좌표와 MoveIt 경로 검증이 필요합니다.</p>
<h2>가상 배치에서 확인한 오차</h2><p id="sim"></p>
<p class="desc">실물 시험과 분리한 단일 영상 검사입니다. 실제 카메라 내부 정보와 인쇄물 배경을 쓴 모의 장면에서 무작위 위치·각도·조명·노이즈를 사용했습니다. 원기둥은 각도 계산에서 제외합니다. 이 수치는 실제 NERO의 절대 오차나 실물 파지 성공률을 뜻하지 않습니다.</p>
</section>
</main>
<script id="data" type="application/json">__PAYLOAD__</script>
<script>
const data=JSON.parse(document.getElementById('data').textContent), el=id=>document.getElementById(id), print=(id,v)=>el(id).textContent=v;
const posture={side:'누움',upright:'세움'},color={black:'검정',white:'흰색'},zone={2:'②',4:'④'},f=v=>v==null?'—':v.toFixed(1);
function tableRow(id,values){
 const tr=el(id).insertRow(); for(const v of values)tr.insertCell().textContent=v;
}
for(const [i,name] of [['new','한 개씩'],['pair','두 개씩']]){
 const m=data[i].summary;tableRow('score',[name,m.n,m.centers,m.key,m.color,m.posture,m.full,m.review,m.n-m.poses]);
}
let n=data.new.summary, p=data.pair.summary, s=data.sim;
print('explain','한 개씩 촬영한 빈칸 '+n.empty+'건에서 중심 오검출은 '+n.false_points+'건입니다. 두 개씩 촬영한 '+(p.n/2)+'회는 앞선 판정 방식 검토에 쓴 녹화입니다. 두 시험 모두 로봇 기준 실측 좌표가 없습니다.');
print('jitter','방향 보류를 제외한 단독 '+n.poses+'건에서 각 물체의 15장 중 채택한 윤곽별 중심과 대표 중심의 최대 차이를 계산했습니다. 이 차이의 중앙값은 '+n.center_spread_mm[0]+' mm, 95백분위는 '+n.center_spread_mm[1]+' mm입니다. 정지 영상의 반복성을 보여 줍니다.');
print('plane','현재 변환값의 판 중심 높이는 ② '+f(data.floor[0])+' mm, ④ '+f(data.floor[1])+' mm입니다. 이전 D435 설정의 판 높이는 '+f(data.floor[2])+' mm입니다. 이 차이에는 설치 조건과 보정 차이가 섞일 수 있습니다. 새 카메라의 외부 보정 후 별도의 기준점에서 다시 확인해야 합니다.');
print('sim',s.total+'건 중 중심과 방향 후보 '+s.predicted+'건, 규격·색·자세·지지면 일치 '+s.exact+'건. 카메라 기준 중심 오차의 중앙값 '+s.center_mm[0]+' mm, 95백분위 '+s.center_mm[1]+' mm, 최대 '+s.center_mm[2]+' mm. 지지면까지 일치한 비원형 '+s.angular_n+'건의 닫힘선 각도 오차는 중앙값 '+s.angle_deg[0]+'°, 95백분위 '+s.angle_deg[1]+'°, 최대 '+s.angle_deg[2]+'°입니다.');
let list=[],index=0,generation=0;
function reset(){
 const selected=el('filter').value;
 list=data[el('set').value].rows.filter(r=>selected=='all'||selected=='hex'&&r.result.grasp_feature=='opposite_ridges'||selected=='wrong'&&!r.match||selected=='warn'&&r.result.status=='review'||selected=='hold'&&!r.result.tcp_mm);
 el('jump').replaceChildren(...list.map((row,i)=>new Option(row.step+'회 '+zone[row.result.zone]+' '+(row.result.name||'미확정'),i)));
 index=0;update();
}
function update(){
 const ticket=++generation, row=list[index];
 el('record').hidden=!row;
 for(const b of ['prev','next'])el(b).disabled=list.length<2;
 print('page',row?(index+1)+' / '+list.length:'해당 결과 없음');
 if(!row)return;
 const r=row.result,t=row.expected;
 el('jump').value=index;
 el('state').className=r.status=='review'||!row.match?'flag':'good';
 print('state',!row.match?'안내와 다름':r.status=='review'?'안내와 일치 · 재확인':'안내와 일치');
 print('title',zone[r.zone]+' '+(color[r.color]||'')+' '+(r.name||'미확정')+' mm');
 print('target','촬영 안내　'+color[t.color]+' · '+posture[t.posture]+' · 높이 '+t.height+' mm');
 print('prediction','영상 판정　'+(posture[r.posture]||'—')+' · 높이 '+(r.nominal_height_mm||'—')+' mm · 규격 '+r.votes+'/15표');
 print('reason',r.notes.join(' · ')||'규격과 도형 대조 완료');
 print('faces',r.ridge_lines_px?'모서리 높이 '+f(r.ridge_height_mm)+' mm  ·  팁 홈 높이 '+f(r.groove_height_mm)+' mm':
               r.status=='review'&&r.contour_height_mm?'윤곽 기준 '+r.contour_height_mm+' mm  ·  변 길이 기준 '+r.edge_height_mm+' mm':'');
 el('xyz').replaceChildren();
 for(const [a,k] of [['물체 중심','base_center_mm'],['접근점','hover_mm'],['팁 끝 중앙','tcp_mm']])tableRow('xyz',[a,...(r[k]||[null,null,null]).map(f)]);
 print('grip',r.tcp_mm?'닫힘 '+f(r.closing_deg)+'°　·　'+(r.ridge_lines_px?'모서리 간격 ':'폭 ')+f(r.span_mm)+' mm　·　'+r.mode:'파지점과 접근점 보류');
 print('ref','모델 높이 '+f(r.model_height_mm)+' mm　·　내부 깊이로 본 높이 '+f(r.depth_median_mm)+' mm');
 const link=document.createElement('a');link.href=row.rgbd;link.textContent=decodeURIComponent(row.rgbd.split('/').pop());
 el('link').replaceChildren(link,'　'+decodeURIComponent(new URL(row.rgbd).pathname));
 print('raw',JSON.stringify(r,null,2));
 const canvas=el('pic'),ctx=canvas.getContext('2d'),im=new Image();
 ctx.clearRect(0,0,canvas.width,canvas.height);
 im.onload=()=>{
  if(generation!==ticket)return;
  ctx.drawImage(im,0,0,canvas.width,canvas.height);
  if(!el('lines').checked||!r.center_px)return;
  const xy=p=>p.map((v,i)=>(v-row.origin[i])*4+1.5);
  function path(points,col,w){
   ctx.beginPath();ctx.moveTo(...points[0]);for(const p of points.slice(1))ctx.lineTo(...p);
   ctx.lineJoin='round';ctx.lineCap='round';ctx.strokeStyle='#102232';ctx.lineWidth=w+5;ctx.stroke();
   ctx.strokeStyle=col;ctx.lineWidth=w;ctx.stroke();
  }
  path([...r.outline_px,r.outline_px[0]].map(xy),'#48b5ff',5);
  for(const edge of r.ridge_lines_px||[])path(edge.map(xy),'#ffca43',5);
  if(r.sides_px)for(let j=0;j<2;j++){
   const [x,y]=xy(r.sides_px[j]), [a,b]=xy(r.sides_px[1-j]),norm=Math.hypot(a-x,b-y),dx=(a-x)/norm,dy=(b-y)/norm;
   const p=(l,v)=>[x+l*dx-v*dy,y+l*dy+v*dx];
   const end=r.ridge_lines_px?0:11;
   path([p(-56,0),p(end,0)],'#63f697',8);path([p(end-17,-15),p(end,0),p(end-17,15)],'#63f697',8);
   if(r.ridge_lines_px){
    ctx.beginPath();ctx.arc(x,y,7,0,Math.PI*2);ctx.fillStyle='#ffca43';ctx.fill();
    ctx.strokeStyle='#102232';ctx.lineWidth=3;ctx.stroke();
   }
  }
  const [x,y]=xy(r.center_px);path([[x-18,y],[x+18,y]],'#ff5656',6);path([[x,y-18],[x,y+18]],'#ff5656',6);
 };
 im.src='data:image/png;base64,'+row.data;
}
el('prev').onclick=()=>{index=(index+list.length-1)%list.length;update()};
el('next').onclick=()=>{index=(index+1)%list.length;update()};
el('set').onchange=el('filter').onchange=reset;
el('jump').onchange=()=>{index=+el('jump').value;update()};
el('lines').onchange=update;
if(location.hash=='#hex')el('filter').value='hex';
reset();
</script></html>"""


def render(path, single, dual, sim):
    frame = gp.PreviewFrame.load()
    def pack(rows):
        return dict(summary=summary(rows), rows=[r for r in rows if r['expected']])
    data = dict(new=pack(single), pair=pack(dual), sim=sim,
                floor=[float(frame.sheet_center(z)[2]) for z in gp.ZONES]+[frame.prior_floor_z])
    # Preserve nanosecond stamps exactly for browser JSON inspection.
    def encode(obj):
        if isinstance(obj, dict):
            return {k: (str(v) if k.endswith('_ns') else encode(v)) for k, v in obj.items()}
        if isinstance(obj, list):
            return [encode(v) for v in obj]
        return obj
    payload = json.dumps(encode(data), ensure_ascii=False, allow_nan=False,
                         separators=(',', ':')).replace('<', '\\u003c')
    path.write_text(PAGE.replace('__PAYLOAD__', payload), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description='D435i 저장 영상과 가상 배치에서 파지 후보만 검증합니다.')
    parser.add_argument('--output', type=Path, help='저장할 새 HTML 파일')
    parser.add_argument('--cycles', type=int, default=24)
    args = parser.parse_args()
    if args.cycles < 1 or (args.output and args.output.exists()):
        parser.error('양수 회차와 기존 기록을 덮어쓰지 않는 경로가 필요합니다.')
    gp.core.torch.set_num_threads(2)
    model = gp.Estimator('cpu')
    one = score(singles(gp.SINGLES), model)
    print('단독', summary(one), flush=True)
    two = score(pairs(), model, True)
    print('동시', summary(two), flush=True)
    sim = simulate(model, args.cycles, SEED)
    print('가상', sim, flush=True)
    if args.output:
        render(args.output, one, two, sim)
        print(args.output.resolve())


if __name__ == '__main__':
    main()
