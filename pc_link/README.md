# 물체 인계와 세 PC 통신

저장소 또는 [parcel_link.zip](https://github.com/gamsaon/box-palletizing/raw/refs/heads/main/docs/통신/parcel_link.zip)을 푼 폴더에서 `pc_link`가 보이는 위치를 기준으로 실행합니다.

| 목적 | 입력과 처리 | 실행 조건 |
|---|---|---|
| ②·④ 두 칸 인계 | 가상 RGB-D 관측 2개를 저장하고 물체별 요청과 응답을 대조 | Python 3 표준 라이브러리, 임시 DB |
| ①~④ 네 칸 실습 | `supply_four.json`의 물체 4개와 검사 결과를 재생 | 단위 시험은 Python 3만 필요. PC 간 송수신은 ROS 2 Humble 필요 |

## 장비 없이 두 칸 인계 확인하기

```bash
python3 -B pc_link/test_auto_supply.py
python3 -B pc_link/test_auto_station.py
python3 -B pc_link/test_pair_link.py
```

각 명령 끝에 `OK`가 표시됩니다. 세 시험은 ROS 2, 네트워크, 카메라, 로봇을 사용하지 않습니다.

1. `auto_supply.py`는 같은 시점에 확정한 ②·④ 관측을 이 순서로 묶습니다. `nero_feed.py`와 `auto_station.py`는 11묶음 22개를 가정해 저장, 응답 유실과 재전송을 모의 시험합니다. `stored`는 DB 저장 완료만 뜻합니다.
2. 모의 투입 순서는 **④ → ②**입니다. 첫 묶음 `Demo_01`에서 `NERO_01_4`는 첫 투입 받침 `PLATE_1`, `NERO_01_2`는 다음 받침 `PLATE_3`과 대응합니다. 투입 받침은 1 → 3 → 2 순으로 반복합니다. 공급 칸 번호와 받침 번호는 별개입니다.
3. `inspection_result.py`는 시험 묶음과 물체 ID로 원본을 찾습니다. 판정이 미확정이거나 요청한 ID·받침과 결과가 다르면 전달을 보류합니다. 추정 치수에는 규격표를 출처로 표시하고 Panda의 실제 파지 자세는 비워 둡니다.

### 물체별 요청과 응답

[pair_link.py](pair_link.py)는 ROS 2 `std_msgs/msg/String`에 담던 JSON을 메모리에서 검사합니다. 원래 토픽은 `/palletizing/nero/pair/` 아래 `request`, `reply`, `status`입니다. 공개 모듈은 토픽을 열지 않습니다.

- 요청은 `session`, `token`, `event`, `batch`, `zone`, `object_id`를 사용합니다. 회전대 연동 모의시험에서는 `trial`, `index_seq`, `plate`를 함께 지정합니다. 응답은 요청의 필드를 그대로 복사하고 `sender`와 `evidence`를 더합니다.
- [test_pair_link.py](test_pair_link.py)는 물체마다 투입 준비(`INPUT_READY`), 파지 확인(`GRIP_VERIFIED`), 안착 확인(`PLACEMENT_VERIFIED`), 다음 받침 확인(`TRAY_CLEAR`)을 차례로 가정합니다. 회전대 모드의 마지막 응답에는 다음 회차와 받침도 필요합니다.
- `Pending`은 요청 한 건을 관리하고 같은 토큰의 응답을 한 번만 받습니다. 호출자가 단계 순서와 대기 종료를 결정합니다. `sender`는 역할 이름이며, 메시지 검증만으로 발신자 신원이나 실제 장비 상태를 확인할 수 없습니다.

## 네 칸 실습

먼저 다음 두 명령으로 저장 및 보고 처리를 확인합니다. 두 시험 모두 ROS 2 없이 실행할 수 있습니다.

```bash
python3 -B pc_link/test_parcel_link.py
python3 -B pc_link/test_station.py
```

아래 `station.py`와 `parcel_link.py`의 공급 예제는 모두 **네 칸**을 사용합니다. 두 칸 데이터는 전용 모의시험에서만 `pair=True`로 검증합니다. 두 형식을 섞으면 수신 검사를 통과하지 못합니다.

### 세 PC 연결 · NERO, 검사, Panda

세 PC에 같은 배포본을 풀고 담당 PC의 안내서를 엽니다.

| PC | 예시 유선 IPv4 | 실행 안내 | 주고받는 내용 |
|---|---|---|---|
| NERO | 192.168.10.11 | [nero_pc.md](../docs/통신/nero_pc.md) | 공급 네 칸 송신, 검사·반출 결과 수신 |
| 검사 | 192.168.10.12 | [inspection_pc.md](../docs/통신/inspection_pc.md) | NERO 물체 수신, Panda에 치수와 라벨 전달, 검사대 완료 보고 |
| Panda | 192.168.10.13 | [panda_pc.md](../docs/통신/panda_pc.md) | 분류 결과 수신, 양쪽에 반출·적재 결과 송신 |

**처음 시험하는 순서**는 세 PC의 `check`와 `listen` → NERO의 `replay` → 검사의 `forward` → Panda의 `show`입니다. NERO에서 회전과 적재를 확인하려면 검사·Panda가 `report`를 보내고 NERO에서 `history`를 조회합니다. 세 PC 모두 같은 배치명을 사용합니다. Ubuntu 22.04·ROS 2 Humble 통신은 Python으로 직접 실행합니다. 검사 PC에서 USB를 사용할 때만 별도 [turntable_bridge.zip](https://github.com/gamsaon/box-palletizing/raw/refs/heads/main/docs/통신/turntable_bridge.zip)을 빌드합니다.

### PC 간 보고 규격

`station.py`는 `stations.json`에서 3개 IP와 도메인을 읽습니다. `listen` 한 개가 자기 PC의 물체 채널과 완료 보고를 받습니다. 수신 창을 켜 둔 채 두 번째 창에서 송신합니다.

- `report --batch demo-101`은 한 줄에 JSON 하나를 읽습니다. 기본값은 시험입니다. 실제 확인이 끝난 신호에만 `--live`를 사용합니다. `--to nero`는 허용된 수신처 중 NERO에만 보냅니다.
- 모든 보고는 `event`, `session`, `index_seq`를 가집니다. 회전은 `station`과 `request_id`를 더합니다. 물체 보고에는 `object_id`와 `plate`를 더합니다. `LABEL_CONFIRMED`에는 `label`을, `PANDA_PLACED`에는 `destination`을 더합니다. 각 PC 안내서에 복사할 수 있는 예제가 있습니다.
- IP 사이의 토픽은 예를 들어 `/parcel/report_v1/from_192_168_10_12/to_192_168_10_11/snapshot`과 같은 경로의 `receipt`입니다. 메시지 형식은 `std_msgs/msg/String` 안의 JSON이며 도메인은 49입니다. 수신기는 `$HOME/palletizing_data/reports.sqlite3`에 저장한 후 해시를 포함한 응답을 보냅니다.
- 동일 경로·시험 구분·배치·보드 세션·회차·신호에서 동일 내용은 중복, 다른 내용은 충돌입니다. 작은 받침의 자전은 같은 회차에 여러 번 가능하므로 요청 번호로도 구분합니다. 이력은 수신 순으로 보관합니다. 수신 자체가 실물 순서 검증이나 동작 허가를 의미하지 않습니다.
- 검사 PC의 `relay`는 보드의 확인된 이벤트를 PC 간 보고로 전달합니다. Panda에 ID·치수·라벨을 저장할 때에는 별도로 `forward`를 실행합니다.

### 기존 개별 IP 명령을 쓰는 경우

아래 1~7절은 `parcel_link.py`로 물체와 판정 데이터만 다루는 방법입니다. `station.py listen`을 실행했다면 같은 주소의 `receive`를 추가로 띄우지 않습니다. 기존 명령은 `--local-ip` 및 `--peer-ip`를 직접 받습니다.

`stored`는 수신 PC의 SQLite 저장이 끝났다는 뜻입니다. 실제 촬영, 판 인수, 팔 퇴피와 로봇 동작은 별도입니다. 이 프로그램은 제어 명령을 보내지 않습니다.

## 1. 각 PC 준비

압축을 푼 뒤 **`pc_link`가 보이는 상위 폴더**에서 터미널을 엽니다. 새 터미널마다 아래 첫 줄을 실행합니다. 각 예시 IP는 `ip` 출력에서 확인한 실제 유선 주소로 바꿉니다. `/24` 같은 접두 길이는 생략합니다.

```bash
source /opt/ros/humble/setup.bash
ip -br -4 addr
python3 -c 'import rclpy, std_msgs, sqlite3'
```

**한 PC에서 먼저 확인하려면** 아래 명령 하나를 실행합니다. 로컬 주소와 도메인 98, 임시 DB를 사용하므로 실습망이나 운영 데이터가 필요 없습니다. 네 행과 `PASS`가 출력되는지 확인합니다.

```bash
python3 -B pc_link/test_humble.py
```

## 2. 세 PC를 연결하는 첫 시험

### ① Panda PC · 터미널 1

검사 PC가 보낸 결과만 받습니다. `READY`가 뜨면 창을 열어 둡니다.

```bash
python3 -B pc_link/parcel_link.py receive --panda \
  --local-ip 192.168.10.13 --peer-ip 192.168.10.12
```

### ② 검사 PC · 터미널 1

NERO가 보낸 물체 정보를 받습니다. `READY`를 확인하고 이 창도 유지합니다.

```bash
python3 -B pc_link/parcel_link.py receive \
  --local-ip 192.168.10.12 --peer-ip 192.168.10.11
```

### ③ NERO 노트북

첫 시험에서는 저장된 측정값 네 건을 재생합니다. Humble이 설치된 환경에서 실행합니다.

```bash
python3 -B pc_link/parcel_link.py send \
  --local-ip 192.168.10.11 --peer-ip 192.168.10.12 \
  --batch demo-001 --replay pc_link/supply_four.json
```

### ④ 검사 PC · 터미널 2

같은 사용자 계정에서 수신한 배치를 확인합니다. 예제 파일의 가상 판정 네 건을 공급 순서와 다르게 보냅니다. 프로그램이 ID를 기준으로 검사 PC의 공급 DB에서 크기를 찾습니다.

```bash
python3 -B pc_link/parcel_link.py show --batch demo-001
python3 -B pc_link/parcel_link.py forward \
  --local-ip 192.168.10.12 --peer-ip 192.168.10.13 \
  --batch demo-001 --decision pc_link/inspection_results.json
```

### ⑤ Panda PC · 터미널 2

```bash
python3 -B pc_link/parcel_link.py show --panda --batch demo-001
```

첫 시험에서 예상하는 값입니다. 분류 결과와 판 번호는 시험을 위해 지정했습니다. 홈 기준으로 물리 판은 1 → 3 → 2 → 1 순으로 투입에 사용합니다.

| ID | 규격 | 공급 실측 치수 (mm) | 라벨 |
|---|---|---|---|
| OBJ_004 | H1 | 52.7 × 68.5 | F · FRAGILE · 취급주의 |
| OBJ_002 | B3 | 54.1 × 58.0 × 72.4 | H · HEAVY · 중량물 |
| OBJ_001 | B1 | 41.6 × 43.7 × 69.0 | N · NORMAL · 일반 |
| OBJ_003 | C4 | 79.7 × 45.5 | N · NORMAL · 일반 |

두 수신기는 Ctrl+C로 종료합니다. 데이터는 각 PC에 남습니다. 같은 배치에 같은 예제를 다시 보내면 `duplicate`가 표시됩니다.

## 3. 실제 검사 결과를 한 개씩 보내기

검사 PC에서는 ②의 수신기를 유지합니다. 아래 명령의 `run-001`을 실제 공급 배치로, `OBJ_001`을 검사 중인 물체 ID로 바꿉니다. `--plate`는 실제 물리 받침 번호를 알 때만 지정합니다. 현재 정지 위치와 물리 판 번호는 구분합니다.

**직접 확정한 라벨 보내기**

```bash
python3 -B pc_link/parcel_link.py forward \
  --local-ip 192.168.10.12 --peer-ip 192.168.10.13 \
  --batch run-001 --id OBJ_001 --label F --plate 2
```

**검사 프로그램의 판정 받아 보내기**

`--decision -`는 표준 입력으로 한 줄에 JSON 한 건을 받습니다. 아래 예시는 한 건을 보냅니다. 실제 연결에서는 `printf` 부분을 검사 프로그램의 출력으로 바꿉니다. 프로그램이 한 건씩 출력할 때마다 줄바꿈과 버퍼 비우기를 수행하세요.

```bash
printf '%s\n' '{"batch":"run-001","id":"OBJ_001","plate":2,"status":"confirmed","label":"F"}' | \
python3 -B pc_link/parcel_link.py forward \
  --local-ip 192.168.10.12 --peer-ip 192.168.10.13 \
  --batch run-001 --decision -
```

- `label_decision.py`가 출력하는 `label`, `status`, `reason`을 그대로 사용할 수 있습니다. ID가 없는 단건 판정은 명령에 `--id OBJ_001`을 추가합니다. 여러 물체를 연속 처리할 때는 각 JSON에 해당 ID를 넣습니다.
- `confirmed` 결과만 전송합니다. `hold`와 `retry`는 건너뜁니다. 모두 보류된 입력은 성공으로 표시하지 않습니다. 잘못된 ID·배치·라벨 또는 송신 오류가 있으면 중단합니다. 앞서 상대 PC에 저장된 건은 유지됩니다.
- 기본적으로 현재 검사 PC가 받은 해당 배치의 최신 네 칸 기록을 봅니다. 공급 기록이 갱신됐다면 `--source-revision`으로 원래 공급 버전을 선택합니다. 여러 공급 장치가 있거나 수신·송신 인터페이스가 다르면 `--source-ip`로 원래 공급 IP를 지정합니다.
- 같은 물체의 판정을 정정할 때는 같은 공급 기록을 선택하고 `--revision 2`처럼 검사 버전만 올립니다. 판 번호도 다시 넣습니다. 새 물체 묶음에는 새 배치명을 사용합니다.
- `--decision`에 파일을 주면 JSON 한 건 또는 배열을 순차 처리합니다. 매번 저장 확인을 기다린 다음 나머지 결과를 보냅니다. 저장 응답을 못 받으면 원문·배치·버전을 유지한 채 재시도합니다.

### Panda 담당자가 읽을 값

`show --panda`의 각 출력 줄은 한 물체입니다. 배치와 판정 버전은 `batch`, `revision`에, 아래 값은 `objects[0]`에 들어 있습니다. 수신 터미널의 실시간 요약에는 같은 값이 `object`에 표시됩니다.

| 필드 | 의미 |
|---|---|
| `id`, `type` | 공급 개체 번호와 팀 규격. 같은 규격의 물체도 ID별로 관리 |
| `size_mm` | 상자는 두 수평 변과 수직 변, 원기둥은 지름과 축 길이, 육각기둥은 대변 간격과 축 길이 |
| `size_source`, `nominal_mm` | `measured`이면 공급 시점 실측값. `catalogue`이면 실측이 없어 규격값 사용. `nominal_mm`에는 항상 팀 규격을 저장하며 상자는 오름차순 세 변 |
| `label_code`, `label`, `status` | N·H·F와 NORMAL·HEAVY·FRAGILE, 판정 상태 confirmed |
| `location` | PLATE_1, PLATE_2, PLATE_3 또는 미지정 시 null |
| `source` | 공급 원문의 종류, 버전, SHA-256과 공급 당시 자세. 과거 재생은 `kind=replay`, 네 칸 확정 입력은 `kind=grid` |

공급 후 물체를 세우거나 회전할 수 있어 검사대의 현재 `height`와 `pose`는 `null`입니다. 누운 기둥의 두 번째 치수는 축 길이입니다. 파지·적재 전에 현재 판과 자세를 따로 확인합니다.

- 검사 PC의 기본 DB는 `$HOME/palletizing_data/inbox.sqlite3`, Panda PC의 기본 DB는 `$HOME/palletizing_data/panda.sqlite3`입니다. `--db`로 바꿨다면 수신과 조회에 같은 파일을 씁니다. `forward --db`는 검사 PC가 받은 원본 DB를 읽습니다.
- Panda PC의 `latest_results` 뷰는 송신 IP·수신 IP·배치·물체 ID별 가장 최근 결과를 보여 줍니다. `inspection_results` 테이블에는 수정 이력도 남습니다. `size_mm` 열은 JSON 배열입니다. 재생 자료는 `source_kind`로 구분할 수 있습니다.
- `python3 -B pc_link/parcel_link.py show --panda --batch run-001 --all-revisions`로 수정 이력 전체를 봅니다.
- 검사 PC에서 Panda PC로 보내는 ROS 토픽은 `/parcel/inspection_v1/from_192_168_10_12/to_192_168_10_13/snapshot`과 끝부분이 `receipt`인 저장 응답입니다. 별도 자동 동작을 연결하려면 저장 이력에서 재생 입력과 중복을 구분해야 합니다.

## 4. NERO 담당자용 실시간 입력

기존 비전 환경에서만 사용합니다. 공급 카메라·보정·인식 모델이 준비된 노트북에서 기존 `supply-grid` 화면을 중복 실행하지 않도록 합니다. 이 명령은 한 배치를 위해 새 화면과 송신기를 함께 시작합니다. 전송 시험 때는 2절의 재생 예제를 먼저 사용합니다.

```bash
set -o pipefail
./inspection_demo/run_field.sh supply-grid | \
  python3 -B pc_link/parcel_link.py watch --local-ip 192.168.10.11 --peer-ip 192.168.10.12 --batch run-001
```

네 칸이 모두 확정된 경우에만 묶어 보냅니다. 이후 같은 확정값이 반복되면 생략합니다. 한 칸을 다시 확정하면 네 칸의 최신 상태를 묶어 보냅니다. 전체 초기화로 새 물체를 투입할 때에는 송신기를 종료하고 새 `--batch`를 부여합니다. 새 배치에서 같은 물체 번호가 다시 생길 수 있으므로 배치와 ID를 함께 봅니다.

- `send --grid FILE`은 확정된 화면 JSON 한 건을 검사합니다. `--replay`는 과거 기록 전용이며 저장할 때 `kind=replay`로 표시합니다. 파일명 `-`는 표준 입력입니다.
- `send --file FILE`은 공통 필드 6개를 가진 JSON 객체 한 건 또는 1–6개 목록을 보냅니다. `inspection_reply.json`의 위치와 라벨은 예시입니다. 팀의 검사 프로그램에서 확정한 값으로 교체합니다.
- 공급용 `send`와 `watch`는 **배치 전체 상태**를 전송합니다. `--revision`은 1부터 시작합니다. 같은 배치를 수정할 때는 숫자를 올리고 유지할 물체를 모두 포함합니다. `watch`는 네 칸의 가장 최근 확정 시각(ns)을 사용합니다. 같은 방향·배치에서 수동 번호와 시각 번호를 혼용하지 않습니다.

### 공급 시점 데이터와 판정 의미

| 필드 | 의미 |
|---|---|
| `id`, `type` | 개체 번호와 규격 코드. B1–B6 직육면체, C1–C4 원기둥, H1–H3 육각기둥, 미확정 UNKNOWN |
| `height` | 현재 수직인 변의 팀 규격 높이(mm). 결정할 수 없으면 `null` |
| `pose` | 작업 셀 중심 기준 밑면 중심 x·y·z(mm)와 반시계 yaw(°). 네 칸 자동 전송은 공통 좌표 변환 확인 전이라 `null` |
| `location`, `label` | 공급은 TABLE과 UNKNOWN. 검사 결과는 예를 들어 PLATE_1과 NORMAL, HEAVY, FRAGILE 중 하나 |
| `observation` | 인식 기록과 자동 전송에 추가하는 관측값. 칸, 확정 시각, 자세, 측정 방식, 상태, NERO `base_link` 기준 `xy_mm`와 파지축 단위벡터 `axis_base`를 보관 |

`dims_mm` 순서는 상자의 두 수평 변·높이, 원기둥의 지름·축 길이, 육각기둥의 대변 간격·축 길이입니다. 누운 기둥의 실측 높이는 첫 번째 값입니다. `observation.height_mm`는 해당 방향의 실측 높이입니다. 윤곽 추정이면 `status=estimated`로 표시하고 두 실측 필드를 비웁니다. 파지축을 공통 좌표의 yaw로 사용하지 않습니다.

## 5. 수신 데이터 보관과 장애 확인

일반 `receive`의 기본 파일은 `$HOME/palletizing_data/inbox.sqlite3`입니다. `receive --panda`는 별도 파일을 씁니다. 실행 중에는 같은 폴더의 SQLite 보조 파일을 유지합니다.

- `deliveries`에 수신 시각(UTC), IP, 배치, 버전, 종류, SHA-256, 원문을 보관합니다. `objects`에는 물체별 행과 전체 데이터가 들어갑니다. `latest_objects`는 송신 IP·수신 IP·배치별 최신 전송에 포함된 물체를 조회하는 뷰입니다.
- `stored`는 전체 기록 완료, `duplicate`는 같은 키와 같은 내용이 이미 저장됨을 뜻합니다. 일부 물체에서 오류가 나면 해당 전송 전체를 취소합니다.
- `conflict`는 같은 키에 다른 내용이 도착한 경우입니다. `stale`은 이미 더 높은 버전이 있는 경우입니다. `invalid`는 형식 오류, `storage_error`는 저장 실패입니다.
- 기본 10초 동안 0.5초마다 재전송합니다. `no matching receipt`는 저장 여부가 불명확하다는 뜻입니다. 수신기와 `show`부터 확인하고 같은 원문·배치·버전으로 다시 보냅니다. 아예 다른 IP로 전환하면 저장 키가 바뀝니다.
- `--local-ip`는 자기 유선 주소, `--peer-ip`는 상대 주소입니다. 둘 다 생략하면 이 PC 안에서만 시험합니다. 양쪽 모두 `--domain 49`가 기본입니다. 주소 방향, 도메인 일치, 양방향 UDP 통신과 방화벽 정책을 확인합니다. 신뢰하는 실습망에서 사용합니다. 자체 암호화와 상대 인증은 구현하지 않았습니다.

두 경로의 통신 형식은 ROS 2 `std_msgs/msg/String` 안의 JSON v1입니다. `RELIABLE`, `VOLATILE`, 깊이 16을 사용합니다. 공급 토픽은 `/parcel/data_v1/from_192_168_10_11/to_192_168_10_12/snapshot`과 끝을 `receipt`로 바꾼 저장 응답입니다. 역방향은 주소를 바꿉니다. 프로그램은 프로세스 안에서 Fast DDS의 [인터페이스 지정](https://fast-dds.docs.eprosima.com/en/2.6.x/fastdds/transport/whitelist.html), [초기 상대 주소](https://fast-dds.docs.eprosima.com/en/2.6.x/fastdds/discovery/simple.html), [멀티캐스트 비활성화](https://fast-dds.docs.eprosima.com/en/2.6.x/fastdds/transport/disabling_multicast.html) 설정을 만듭니다. `FeedParcel`과 촬영·투입 완료 처리는 이 통신 모듈에 연결하지 않았습니다.

## 6. 검사 PC에서 NERO로 회신하기

기존의 양방향 시험을 계속할 때 사용합니다. NERO에서 아래 수신기를 먼저 실행합니다.

```bash
python3 -B pc_link/parcel_link.py receive --local-ip 192.168.10.11 --peer-ip 192.168.10.12
```

검사 PC에서 다음 명령으로 가상 결과 한 건을 돌려보냅니다.

```bash
python3 -B pc_link/parcel_link.py send --local-ip 192.168.10.12 --peer-ip 192.168.10.11 \
  --batch demo-001 --file pc_link/inspection_reply.json
```

## 7. 기존 네 칸 실습의 검증 범위

2026-12-16 노트북에서 Ubuntu 22.04.5 LTS와 ROS 2 Humble의 세 환경을 분리해 확인했습니다. 아래는 당시 버전의 기록입니다. 두 칸 오프라인 시험에는 ROS 2 송수신과 실물 동작이 포함되지 않습니다.

| 시험 | 결과 |
|---|---|
| `python3 -B pc_link/test_parcel_link.py` | 단위 시험 15개 통과. 원문 손상, 치수 검증, 보류·미등록 ID, 중복·버전 충돌, 수정 이력 포함 |
| `python3 -B pc_link/test_humble.py` | 한 PC의 로컬 주소에서 NERO → 검사 → Panda 네 물체 전달, 재전송, 수신기 종료 후 조회 통과 |
| 세 IP 시험 | 172.19.0.2 → 172.19.0.3 → 172.19.0.4. 네 ID를 다른 순서로 판정. Panda 수신기 재시작, 중복·충돌, 판정 한 건 정정 후 최신 4건과 이력 5건 확인. 세 DB 무결성 통과 |
| 전체 저장소 추가 시험 | `test_grid_link.py`로 13종 30자세를 합성 입력. 같은 규격 네 개의 ID와 미확정 차단 확인 |
| 배포판 혼합 | Jazzy와 Humble의 이전 두 IP 시험에서 버퍼 경고가 발생해 공정 통신 시험은 양쪽 Humble을 사용합니다. |

실제 검사 PC·Panda PC 사이의 유선망, 실시간 카메라 판정과 실물 동작은 현장 확인이 남았습니다. 예제 파일은 실제 라벨 인식 결과와 구분하세요.

개발자용 전체 저장소에는 한 노트북에서 세 IP를 가상으로 구성하는 `test_lan.sh`와 NERO 노트북의 Humble 환경을 위한 `run_humble.sh`도 있습니다. NERO 노트북에서만 필요할 경우 위 명령의 `python3 -B pc_link/parcel_link.py` 부분을 `bash pc_link/run_humble.sh`로 바꿉니다. 검사 PC·Panda PC의 일반 통신은 네트워크 ZIP에서 직접 실행합니다.
