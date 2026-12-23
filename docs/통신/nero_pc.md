# NERO PC · 공급 전송과 검사·적재 보고 수신

이 문서는 네 칸 ROS 2 실습용입니다. ②·④ 두 칸 인계는 [README.md](../../pc_link/README.md)에서 장비 없이 시험할 수 있습니다.

이 PC가 공급 물체 네 개의 ID와 치수를 검사 PC로 보냅니다. 검사 PC와 Panda PC가 각각 이 PC에 완료 결과를 돌려줍니다.

## 1. 이 PC에서 한 번 준비

세 PC의 통신용 유선 포트를 같은 스위치에 연결합니다. Ubuntu의 **설정 → 네트워크 → 유선 → IPv4 → 수동**에서 아래 전용 실습망 예시를 사용합니다. 로봇 제어용 포트의 기존 주소는 유지합니다.

| 이 PC의 유선 주소 | 넷마스크 | 게이트웨이·DNS | 같은 망의 다른 PC |
|---|---|---|---|
| **192.168.10.11** | 255.255.255.0 | 전용망은 비워 둠 | 192.168.10.12 · 192.168.10.13 |

[parcel_link.zip](https://github.com/gamsaon/box-palletizing/raw/refs/heads/main/docs/통신/parcel_link.zip)을 내려받고 홈의 빈 `pallet_team` 폴더에 풉니다. `$HOME/pallet_team/pc_link/station.py`가 보여야 합니다. 이미 저장소를 받은 경우 저장소 최상위 폴더에서 실행해도 됩니다.

주소가 다르면 세 PC의 [stations.json](https://github.com/gamsaon/box-palletizing/blob/main/pc_link/stations.json)에서 세 주소를 실제 값으로 똑같이 바꿉니다. `/24`는 파일에 쓰지 않습니다. PC 간 ROS 2 도메인 49는 이 파일을 읽어 설정합니다. 재시작해야 반영됩니다.

## 2. 수신 터미널

Ubuntu 22.04와 ROS 2 Humble 기준입니다. 일반 데이터 전송은 별도 빌드와 Docker 없이 실행합니다. 새 터미널을 열 때마다 첫 두 줄을 실행합니다.

```bash
cd "$HOME/pallet_team"
source /opt/ros/humble/setup.bash
ip -br -4 addr
python3 -B pc_link/station.py nero check
python3 -B pc_link/station.py nero listen
```

`check`는 이 PC의 주소 사용 여부와 ROS 모듈을 확인합니다. `READY`가 뜨면 창을 유지하고 다음 명령은 두 번째 터미널에서 실행합니다. 기존 `parcel_link.py receive`를 같은 역할로 중복 실행하지 않습니다.

## 3. 공급 데이터와 놓기 보고 시험

다른 두 PC의 수신 창이 준비된 뒤 아래 순서로 실행합니다. 첫 명령은 네 물체를 재생하고 두 번째 명령은 1번 판의 물체 하나를 놓았다는 시험 보고를 전송합니다.

```bash
python3 -B pc_link/station.py nero replay --batch demo-101
printf '%s\n' '{"event":"NERO_PLACED","session":"demo01","index_seq":0,"object_id":"OBJ_004","plate":1}' | \
  python3 -B pc_link/station.py nero report --batch demo-101
```

검사 PC가 보고를 보내고 Panda가 반출을 보낸 뒤 아래 명령으로 도착 내역을 봅니다. 같은 배치를 사용합니다.

```bash
python3 -B pc_link/station.py nero history --batch demo-101
```

| 보내는 PC | 이 PC에서 확인하는 신호 |
|---|---|
| 검사 | `LOAD_ACCEPTED` 안착·퇴피 확인, `INDEX_DONE` 원판 정지 확인, `SPIN_PULSES_DONE` 작은 받침 펄스 출력 완료, `LABEL_CONFIRMED` 분류 결과 |
| Panda | `PANDA_PICKED` 집기, `PANDA_CLEAR` 퇴피, `PANDA_PLACED` 버퍼 또는 팔레트 놓기 |

수신 창에도 송신 PC·배치·세션·회차·ID가 표시됩니다. 회전 보고에는 물체 ID 대신 보드 요청 번호와 정지 위치를 넣습니다. 보고 기록은 `$HOME/palletizing_data/reports.sqlite3`에 남습니다. 검사 PC가 기존 6필드 형식으로 별도 회신한 물체는 `nero show --batch demo-101`으로 봅니다.

## 4. 실제 프로그램에 연결

네 칸 모두 확정된 화면의 출력 JSON을 한 줄씩 `nero watch --batch run-001`의 표준 입력에 전달합니다. 기존 비전 개발 환경에서 카메라를 단독으로 사용 중일 때만 아래 예시를 사용합니다. 같은 화면을 두 번 열지 않습니다.

```bash
set -o pipefail
./inspection_demo/run_field.sh supply-grid | \
  bash pc_link/run_humble.sh nero watch --batch run-001
```

보여 줄 면을 준비했을 때 `FACE_READY`, 놓기 확인 후 `NERO_PLACED`, 팔이 빠진 뒤 `NERO_CLEAR`를 각각 검사 PC로 보냅니다. 3절의 JSON에서 이벤트와 실측값을 바꾸고 `report --batch run-001 --live`를 사용합니다. 한 배치 동안 물체 ID를 유지합니다. 이송이 끝나도 원래 칸, 확정 시각, 인수 보고를 모두 대조해야 합니다. 현재 수신기는 공급 화면 초기화를 수행하지 않습니다.

### 확인과 재시도

- 세 수신 창을 먼저 열고 **NERO 공급 전송 → 검사 PC에서 분류 전송 → Panda 조회** 순서로 확인합니다. 회전·반출 보고는 별도로 보냅니다. 새 시험은 모두 같은 새 배치명을 씁니다.
- `stored`는 상대가 저장했다는 응답이고 `duplicate`는 이미 같은 내용이 저장됐다는 뜻입니다. 같은 키에 다른 내용이 오면 `conflict`입니다. 저장 응답만으로 모터를 돌리거나 공급 칸을 해제하지 않습니다.
- 응답이 없으면 수신 창, 실제 유선 주소, 세 PC의 설정 파일, 양방향 UDP 정책을 확인합니다. 저장 여부를 조회한 후 처음과 같은 내용을 재전송합니다. 인증·암호화를 별도로 구현하지 않아 신뢰하는 실습망에서만 사용합니다.
- `report`는 표준 입력으로 JSON 한 줄씩 받습니다. 기본 `mode=test`입니다. 실제 확인 결과에만 `--live`를 붙이고 예시의 세션·회차·ID·판 번호를 실제 값으로 바꿉니다. `session`은 검사 PC의 현재 보드 세션, `index_seq`는 마지막으로 완료한 큰 원판 회전 횟수, `plate`는 물리 판 번호입니다. 같은 물체라도 판이 이동하면 회차가 달라집니다.
- 보고는 수신 기록입니다. 카메라 확인, 빈 판 확인, 이동 명령과 실행 허가는 따로 처리합니다. 양쪽에서 모의 신호와 실물 결과를 섞지 않습니다.
