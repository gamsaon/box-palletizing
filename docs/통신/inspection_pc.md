# 검사 PC · 공급 수신, 회전대 연결과 결과 전송

이 문서는 네 칸 ROS 2 실습용입니다. ②·④ 두 칸 인계는 [README.md](../../pc_link/README.md)에서 장비 없이 시험할 수 있습니다.

NERO에서 받은 네 개의 ID·치수를 저장합니다. 검사 결과가 확정되면 해당 ID의 치수와 라벨을 Panda로 보냅니다. 투입 인수와 원판 회전 결과는 NERO에서도 확인할 수 있습니다.

## 1. 이 PC에서 한 번 준비

세 PC의 통신용 유선 포트를 같은 스위치에 연결합니다. Ubuntu의 **설정 → 네트워크 → 유선 → IPv4 → 수동**에서 아래 전용 실습망 예시를 사용합니다. 로봇 제어용 포트의 기존 주소는 유지합니다.

| 이 PC의 유선 주소 | 넷마스크 | 게이트웨이·DNS | 같은 망의 다른 PC |
|---|---|---|---|
| **192.168.10.12** | 255.255.255.0 | 전용망은 비워 둠 | 192.168.10.11 · 192.168.10.13 |

[parcel_link.zip](https://github.com/gamsaon/box-palletizing/raw/refs/heads/main/docs/통신/parcel_link.zip)을 내려받고 홈의 빈 `pallet_team` 폴더에 풉니다. `$HOME/pallet_team/pc_link/station.py`가 보여야 합니다. 이미 저장소를 받은 경우 저장소 최상위 폴더에서 실행해도 됩니다.

주소가 다르면 세 PC의 [stations.json](https://github.com/gamsaon/box-palletizing/blob/main/pc_link/stations.json)에서 세 주소를 실제 값으로 똑같이 바꿉니다. `/24`는 파일에 쓰지 않습니다. PC 간 ROS 2 도메인 49는 이 파일을 읽어 설정합니다. 재시작해야 반영됩니다.

## 2. 수신 터미널

Ubuntu 22.04와 ROS 2 Humble 기준입니다. 일반 데이터 전송은 별도 빌드와 Docker 없이 실행합니다. 새 터미널을 열 때마다 첫 두 줄을 실행합니다.

```bash
cd "$HOME/pallet_team"
source /opt/ros/humble/setup.bash
ip -br -4 addr
python3 -B pc_link/station.py inspection check
python3 -B pc_link/station.py inspection listen
```

`check`는 이 PC의 주소 사용 여부와 ROS 모듈을 확인합니다. `READY`가 뜨면 창을 유지하고 다음 명령은 두 번째 터미널에서 실행합니다. 기존 `parcel_link.py receive`를 같은 역할로 중복 실행하지 않습니다.

## 3. NERO에서 받은 데이터 확인과 Panda 전송

NERO 담당자가 `demo-101`을 보낸 뒤 두 번째 터미널에서 실행합니다.

```bash
python3 -B pc_link/station.py inspection show --batch demo-101
python3 -B pc_link/station.py inspection history --batch demo-101
python3 -B pc_link/station.py inspection forward --batch demo-101 --decision pc_link/inspection_results.json
```

`show`에는 네 물체의 원문, `history`에는 NERO의 놓기 보고가 보입니다. 마지막 명령은 예제 판정 4건을 **ID별로** Panda에 보냅니다. 공급 원문은 `$HOME/palletizing_data/inbox.sqlite3`, 완료 보고는 `$HOME/palletizing_data/reports.sqlite3`입니다.

## 4. 이 PC에서 NERO로 보내는 방법

보드 없이 실행하는 송수신 시험입니다. 인수는 NERO로, 회전 완료는 NERO와 Panda로 전송합니다. **NERO만 접속 중이면** `report`에 `--to nero`를 추가합니다.

```bash
printf '%s\n' '{"event":"LOAD_ACCEPTED","session":"demo01","index_seq":0,"object_id":"OBJ_004","plate":1}' | \
  python3 -B pc_link/station.py inspection report --batch demo-101
printf '%s\n' '{"event":"INDEX_DONE","session":"demo01","index_seq":1,"station":1,"request_id":2}' \
  '{"event":"INDEX_DONE","session":"demo01","index_seq":2,"station":2,"request_id":4}' | \
  python3 -B pc_link/station.py inspection report --batch demo-101
```

두 회전이 끝나면 예제에서 물리 1번 판이 인계 위치에 도착합니다. Panda 담당자가 보낸 반출 결과도 `inspection history`에서 확인합니다.

## 5. 실제 판정 프로그램에서 Panda로 전송

실제 공급 배치를 먼저 저장합니다. 판정 프로그램에서 새 결과가 확정될 때마다 다음 형식의 JSON 한 줄을 출력하고 버퍼를 비웁니다. 아래 값은 입력 형식 예시입니다.

```json
{"batch":"run-001","id":"OBJ_004","plate":1,"status":"confirmed","label":"F"}
```

아래 명령에 파이프로 연결하거나 실행 후 JSON을 한 줄씩 입력합니다. 입력을 끝내려면 빈 줄에서 Ctrl+D를 누릅니다.

```bash
python3 -B pc_link/station.py inspection forward --batch run-001 --decision -
```

- N·H·F 또는 NORMAL·HEAVY·FRAGILE을 사용합니다. `hold`와 `retry`는 건너뜁니다. 공급 DB에 없는 ID는 전송을 중단합니다.
- 크기는 원본 공급 기록에서 찾습니다. 공급 칸이 갱신됐다면 `--source-revision`에 원래 공급 버전을 지정합니다. 판정을 정정할 때는 `--revision 2`처럼 버전을 올립니다.
- `forward`가 Panda의 치수·라벨 DB를 갱신합니다. 아래의 `LABEL_CONFIRMED` 보고는 공정 이력에만 들어갑니다.

## 6. 실제 검사대 연결과 완료 보고

검사대는 **이 PC에만 USB로 연결**합니다. [turntable_bridge.zip](https://github.com/gamsaon/box-palletizing/raw/refs/heads/main/docs/통신/turntable_bridge.zip)과 [turntable.md](turntable.md) 순서로 Humble 패키지를 한 번 빌드하고 조회 전용으로 모드와 판 번호부터 확인합니다. 시리얼 포트는 한 프로그램만 열고 115200 8N1을 사용합니다. 제공받은 펌웨어 소스의 기본 설정은 BENCH입니다. 번호 있는 연동은 ROBOT 모드와 물리 판 배치를 확인한 뒤 사용합니다.

`/inspection/state`의 현재 `session`을 확인해 아래에 입력합니다. 새 터미널에서 실행합니다. 왼쪽 프로그램은 검사 PC 내부 도메인 32를 읽고 오른쪽 프로그램은 세 PC 데이터 도메인 49로 확인된 결과를 전송합니다. `--live`는 실물 운전 기록에만 사용합니다. 아래는 시험 모드입니다.

```bash
cd "$HOME/pallet_team"
source /opt/ros/humble/setup.bash
read -r -p '현재 검사대 session 입력 > ' BOARD_SESSION
set -o pipefail
ROS_DOMAIN_ID=32 ROS_LOCALHOST_ONLY=1 PYTHONUNBUFFERED=1 \
  ros2 topic echo /inspection/events std_msgs/msg/String --field data --full-length | \
  python3 -B pc_link/station.py inspection relay --batch demo-101 --session "$BOARD_SESSION"
```

| 검사 PC의 관측 | 자동 전달 대상 |
|---|---|
| `LOAD_ACCEPTED`, `SPIN_PULSES_DONE` | NERO |
| `INDEX_DONE`, `LABEL_CONFIRMED`, `PLATE_EMPTY` | NERO와 Panda |
| `INDEX_ACK` | 접수 단계라서 전달하지 않음 |

`relay`는 실행 이후에 발생한 이벤트만 봅니다. 정지·오류·세션 변경·수신 실패 시 중단합니다. 재기동하면 물리 판과 점유를 다시 확인합니다. `FACE_CAPTURED`는 카메라 프로그램이 직접 `report`로 보냅니다. 조회 전용 모드에서는 동작 완료 이벤트가 발생하지 않습니다.

LAN 수신기는 다른 PC의 보고를 기록합니다. 검사 PC가 실제 관측과 퇴피를 확인해 `/nero/object_data`, `/inspection/observation`, `/inspection/pick_confirmed`를 만드는 단계는 [turntable.md](turntable.md)를 따릅니다. LAN 보고를 USB 동작 요청으로 자동 변환하지 않습니다.

### 확인과 재시도

- 세 수신 창을 먼저 열고 **NERO 공급 전송 → 검사 PC에서 분류 전송 → Panda 조회** 순서로 확인합니다. 회전·반출 보고는 별도로 보냅니다. 새 시험은 모두 같은 새 배치명을 씁니다.
- `stored`는 상대가 저장했다는 응답이고 `duplicate`는 이미 같은 내용이 저장됐다는 뜻입니다. 같은 키에 다른 내용이 오면 `conflict`입니다. 저장 응답만으로 모터를 돌리거나 공급 칸을 해제하지 않습니다.
- 응답이 없으면 수신 창, 실제 유선 주소, 세 PC의 설정 파일, 양방향 UDP 정책을 확인합니다. 저장 여부를 조회한 후 처음과 같은 내용을 재전송합니다. 인증·암호화를 별도로 구현하지 않아 신뢰하는 실습망에서만 사용합니다.
- `report`는 표준 입력으로 JSON 한 줄씩 받습니다. 기본 `mode=test`입니다. 실제 확인 결과에만 `--live`를 붙이고 예시의 세션·회차·ID·판 번호를 실제 값으로 바꿉니다. `session`은 검사 PC의 현재 보드 세션, `index_seq`는 마지막으로 완료한 큰 원판 회전 횟수, `plate`는 물리 판 번호입니다. 같은 물체라도 판이 이동하면 회차가 달라집니다.
- 보고는 수신 기록입니다. 카메라 확인, 빈 판 확인, 이동 명령과 실행 허가는 따로 처리합니다. 양쪽에서 모의 신호와 실물 결과를 섞지 않습니다.
