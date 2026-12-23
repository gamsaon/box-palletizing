# Panda PC · 검사 결과 수신과 반출 보고

이 문서는 네 칸 ROS 2 실습용입니다. ②·④ 두 칸 인계는 [README.md](../../pc_link/README.md)에서 장비 없이 시험할 수 있습니다.

검사 PC가 보낸 물체 ID·치수·라벨·물리 판 번호를 저장합니다. Panda 동작 결과를 **NERO 노트북과 검사 PC 두 곳**으로 돌려보냅니다. 별도 검사대 USB 설정은 필요 없습니다.

## 1. 이 PC에서 한 번 준비

세 PC의 통신용 유선 포트를 같은 스위치에 연결합니다. Ubuntu의 **설정 → 네트워크 → 유선 → IPv4 → 수동**에서 아래 전용 실습망 예시를 사용합니다. 로봇 제어용 포트의 기존 주소는 유지합니다.

| 이 PC의 유선 주소 | 넷마스크 | 게이트웨이·DNS | 같은 망의 다른 PC |
|---|---|---|---|
| **192.168.10.13** | 255.255.255.0 | 전용망은 비워 둠 | 192.168.10.11 · 192.168.10.12 |

[parcel_link.zip](https://github.com/gamsaon/box-palletizing/raw/refs/heads/main/docs/통신/parcel_link.zip)을 내려받고 홈의 빈 `pallet_team` 폴더에 풉니다. `$HOME/pallet_team/pc_link/station.py`가 보여야 합니다. 이미 저장소를 받은 경우 저장소 최상위 폴더에서 실행해도 됩니다.

주소가 다르면 세 PC의 [stations.json](https://github.com/gamsaon/box-palletizing/blob/main/pc_link/stations.json)에서 세 주소를 실제 값으로 똑같이 바꿉니다. `/24`는 파일에 쓰지 않습니다. PC 간 ROS 2 도메인 49는 이 파일을 읽어 설정합니다. 재시작해야 반영됩니다.

## 2. 수신 터미널

Ubuntu 22.04와 ROS 2 Humble 기준입니다. 일반 데이터 전송은 별도 빌드와 Docker 없이 실행합니다. 새 터미널을 열 때마다 첫 두 줄을 실행합니다.

```bash
cd "$HOME/pallet_team"
source /opt/ros/humble/setup.bash
ip -br -4 addr
python3 -B pc_link/station.py panda check
python3 -B pc_link/station.py panda listen
```

`check`는 이 PC의 주소 사용 여부와 ROS 모듈을 확인합니다. `READY`가 뜨면 창을 유지하고 다음 명령은 두 번째 터미널에서 실행합니다. 기존 `parcel_link.py receive`를 같은 역할로 중복 실행하지 않습니다.

## 3. 검사 PC에서 보낸 네 물체 확인

검사 PC의 시험 전송이 끝난 뒤 두 번째 터미널에서 실행합니다.

```bash
python3 -B pc_link/station.py panda show --batch demo-101
python3 -B pc_link/station.py panda history --batch demo-101
```

`show`는 ID별 최신 판정입니다. `history`는 수신한 회전과 공정 보고입니다. 시험용 결과는 아래와 같습니다.

| 물체 ID | 규격 | 공급 실측 mm | 라벨 | 물리 판 |
|---|---|---|---|---|
| OBJ_004 | H1 | 52.7 × 68.5 | F · 취급주의 | 1 |
| OBJ_002 | B3 | 54.1 × 58.0 × 72.4 | H · 중량물 | 3 |
| OBJ_001 | B1 | 41.6 × 43.7 × 69.0 | N · 일반 | 2 |
| OBJ_003 | C4 | 79.7 × 45.5 | N · 일반 | 1 재사용 |

`$HOME/palletizing_data/panda.sqlite3`의 `latest_results`에 최신값이 남고 `inspection_results`에는 수정 이력이 남습니다. 수신 창의 각 JSON은 `object`, 조회 명령의 각 JSON은 `objects[0]`에서 읽습니다. 프로그램에서 읽을 때는 배치와 ID를 함께 사용합니다.

| 읽을 필드 | 용도 |
|---|---|
| `id`, `type`, `location` | 물체 ID·규격·판 번호 |
| `size_mm`, `size_source` | 상자는 수평 두 변과 높이, 원기둥은 지름과 축 길이, 육각기둥은 대변 간격과 축 길이. measured는 실측, catalogue는 규격값 |
| `label_code`, `label` | N·H·F와 NORMAL·HEAVY·FRAGILE |
| `source.kind`, `height`, `pose` | replay는 예제, grid는 공급 화면 확정 기록. 검사 후 실제 높이와 자세는 별도 측정 전 null |

## 4. 이 PC에서 NERO로 보내는 방법

검사 PC의 두 회전 보고가 도착한 뒤 아래 명령으로 **버퍼에 놓았다는 시험 보고**를 보냅니다. 수신처 두 곳에서 각각 `stored`가 표시됩니다. NERO만 확인할 때는 `--to nero`를 붙입니다.

```bash
printf '%s\n' '{"event":"PANDA_PLACED","session":"demo01","index_seq":2,"object_id":"OBJ_004","plate":1,"destination":"BUFFER"}' | \
  python3 -B pc_link/station.py panda report --batch demo-101
```

실제 Panda 프로그램에서는 파지 확인 후 `PANDA_PICKED`, 팔 퇴피 확인 후 `PANDA_CLEAR`, 목적지 놓기 확인 후 `PANDA_PLACED`를 각각 한 줄씩 출력합니다. 앞의 두 신호에는 `destination`을 넣지 않습니다. 마지막에는 `BUFFER` 또는 `PALLET` 중 하나를 사용합니다. 검사 PC에서 빈 판을 확인하고 보내는 `PLATE_EMPTY`와 구분합니다.

실제 결과를 보내는 프로그램의 표준 출력을 다음 명령의 표준 입력에 연결합니다. 배치명, 세션, 회차, 물체 ID와 원래 물리 판 번호는 현장 값으로 맞춥니다.

```bash
python3 -B pc_link/station.py panda report --batch run-001 --live
```

보고 이력은 `$HOME/palletizing_data/reports.sqlite3`입니다. 수신기에는 Panda 제어 기능이 없습니다. 실행 전 인계 위치에서 새 관측과 동작 가능 상태를 따로 확인합니다.

### 확인과 재시도

- 세 수신 창을 먼저 열고 **NERO 공급 전송 → 검사 PC에서 분류 전송 → Panda 조회** 순서로 확인합니다. 회전·반출 보고는 별도로 보냅니다. 새 시험은 모두 같은 새 배치명을 씁니다.
- `stored`는 상대가 저장했다는 응답이고 `duplicate`는 이미 같은 내용이 저장됐다는 뜻입니다. 같은 키에 다른 내용이 오면 `conflict`입니다. 저장 응답만으로 모터를 돌리거나 공급 칸을 해제하지 않습니다.
- 응답이 없으면 수신 창, 실제 유선 주소, 세 PC의 설정 파일, 양방향 UDP 정책을 확인합니다. 저장 여부를 조회한 후 처음과 같은 내용을 재전송합니다. 인증·암호화를 별도로 구현하지 않아 신뢰하는 실습망에서만 사용합니다.
- `report`는 표준 입력으로 JSON 한 줄씩 받습니다. 기본 `mode=test`입니다. 실제 확인 결과에만 `--live`를 붙이고 예시의 세션·회차·ID·판 번호를 실제 값으로 바꿉니다. `session`은 검사 PC의 현재 보드 세션, `index_seq`는 마지막으로 완료한 큰 원판 회전 횟수, `plate`는 물리 판 번호입니다. 같은 물체라도 판이 이동하면 회차가 달라집니다.
- 보고는 수신 기록입니다. 카메라 확인, 빈 판 확인, 이동 명령과 실행 허가는 따로 처리합니다. 양쪽에서 모의 신호와 실물 결과를 섞지 않습니다.
