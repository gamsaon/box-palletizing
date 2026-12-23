# 검사대 USB와 ROS 2 연결

검사 PC에서 **Python이 입력을 검사하고 다음 단계의 조건을 관리**한다. 펌웨어는 모터 펄스와 근접센서 CH1을 처리한다. USB는 Python 노드 한 개만 연다. 물체가 인식되거나 데이터가 저장돼도 원판을 자동으로 돌리지 않는다.

| 어디를 수정할지 | 담당 |
|---|---|
| `src/parcel_interfaces/scripts/inspection_flow.py` | 입력 신호에 따른 상태 변경, 안착·검사·반출 확인, 회전 요청 허용 조건 |
| `src/parcel_interfaces/scripts/turntable_serial` | pySerial 송수신, 요청 번호, 센서 대조, ROS 2 서비스와 토픽 |
| `src/parcel_interfaces/scripts/bench_tracker.py` · `object_data.py` | 판별 점유·물체 ID·치수·자세 검증과 별도 반출 조건 |

## 1. 검사 PC에 처음 설치하기

Ubuntu 22.04와 ROS 2 Humble을 기준으로 한다. Docker는 필요 없다. 이 안내에서는 다운로드한 `turntable_bridge.zip`을 홈에 두었다고 가정한다. 기존 작업공간에 같은 이름의 패키지가 있으면 새 터미널에서 이번 작업공간만 불러온다.

```bash
cd "$HOME"
unzip turntable_bridge.zip
cd "$HOME/turntable_bridge"
source /opt/ros/humble/setup.bash
python3 -c 'import serial, rclpy, std_msgs; print(serial.VERSION)'
colcon build --base-paths src --packages-select parcel_interfaces --symlink-install
source install/local_setup.bash
```

pySerial 또는 colcon이 없다면 해당 PC에서 필요한 패키지만 준비한다.

```bash
sudo apt install python3-serial python3-colcon-common-extensions
```

**보드를 연결하기 전에** 가상 시리얼 시험을 실행한다. 가상 포트와 시험 전용 ROS 이름을 쓰며 실제 장치를 열지 않는다.

```bash
cd "$HOME/turntable_bridge"
source /opt/ros/humble/setup.bash
source install/local_setup.bash
python3 -B src/parcel_interfaces/test/test_turntable_serial.py
```

`BENCH` 한 줄과 `ROBOT` 두 줄(일반 인계, 판독 실패 반출)이 `passed`로 끝나고 `Read-only: STATUS and WHERE only`가 출력되면 통과다.

## 2. USB로 연결해 조회만 하기

검사대가 정지해 있을 때 시작한다. USB 포트를 열면 보드가 재기동될 수 있다. Arduino 시리얼 모니터와 동봉된 `bench_pc.py`가 같은 포트를 쓰고 있으면 먼저 닫는다. 여러 장치가 있으면 검사대의 USB 식별자를 대조한다.

두 터미널 모두 아래 준비 명령을 실행한다. 여기서는 검사 PC 내부 전용으로 도메인 32를 사용한다.

```bash
cd "$HOME/turntable_bridge"
source /opt/ros/humble/setup.bash
source install/local_setup.bash
export ROS_DOMAIN_ID=32 ROS_LOCALHOST_ONLY=1
```

**터미널 1**에서 연결된 장치를 확인한다.

```bash
python3 -m serial.tools.list_ports -v
ls -l /dev/serial/by-id/
```

아래 명령을 실행하고 입력란에 확인한 검사대의 전체 포트 경로를 붙여 넣는다. `/dev/serial/by-id/` 아래의 고정 이름을 우선 사용한다.

```bash
read -r -p '검사대 USB 경로 입력 > ' PORT
test -c "$PORT" && ros2 run parcel_interfaces turntable_serial \
  --ros-args -p "port:=$PORT" -p read_only:=true
```

**터미널 2**에서 두 번 조회한다.

```bash
ros2 service call /turntable/command parcel_interfaces/srv/TurntableCommand "{command: STATUS}"
ros2 service call /turntable/command parcel_interfaces/srv/TurntableCommand "{command: WHERE}"
ros2 topic echo /inspection/state std_msgs/msg/String --field data --full-length --once
```

- `STATUS`의 `success=True`와 `mode`를 먼저 확인한다. `false`면 새 응답이 없다. 경로, 권한, 중복 실행, 재기동 중인지 확인한다.
- `WHERE`의 `AT,UNKNOWN`과 `UNHOMED`는 홈 설정 전 나올 수 있다. `AT,2`는 펌웨어가 검사 위치를 2번으로 계산한 결과다. 센서 하나로 붙여 둔 실물 번호를 읽을 수는 없다.
- `board_station`과 `board_index_seq`는 보드의 원시 보고다. 새 연결에서 `READY`를 읽어도 Python이 홈과 판 번호를 대조하기 전까지는 `stopped=false`로 유지한다.
- 읽기 전용 노드는 USB에 `STATUS`와 `WHERE`만 보낸다. 이 모드에서는 `STOP`도 전송하지 않는다. 프로세스 종료는 정지 명령이 아니다.
- 첫 현장 확인은 여기까지다. 실물의 모드, 판 배치와 양쪽 팔 퇴피 확인 방법을 먼저 기록한다.

## 3. 펌웨어 모드와 판 위치

개발 당시 펌웨어의 `RotaryInspectionBench/BenchConfig.h`는 `OperatingMode::Bench`다. 실제로 업로드된 모드는 위 조회 결과를 따른다. 통합 운전에는 보드 담당이 같은 파일의 `kOperatingMode`를 `OperatingMode::Robot`으로 선택해 빌드하고 올린 뒤 `mode=ROBOT`을 확인해야 한다. 원본 ZIP과 실제 보드에는 이번 작업으로 변경한 내용이 없다.

115200 baud, 8N1, ASCII, 송신 LF, 수신 CRLF 또는 LF. BENCH는 단발 명령에 번호를 붙이지 않는다. ROBOT은 HOME·INDEX·SPIN에만 1부터 증가하는 번호를 붙인다. `session`은 연결 구간, `request_id`는 동작 번호, `index_seq`는 큰 원판의 누적 회전 횟수다. 물체 ID와 각각 따로 관리한다.

| 보드 station | NERO 투입판 | 카메라 검사판 | Panda 인계판 |
|---|---|---|---|
| 0 · HOME | 1 | 2 | 3 |
| 1 | 3 | 1 | 2 |
| 2 | 2 | 3 | 1 |

현재 소스의 회전 방향은 LOW이고 검사판 순서는 2 → 1 → 3이다. 홈 탐색 때 **실제 2번 판이 다음에 센서로 들어오는 배치**인지 확인해야 한다. 방향이나 판 번호를 변경하면 펌웨어와 추적기의 표를 함께 재검증한다.

## 4. 무엇이 들어오면 어떤 작업을 하는가

토픽 자료형은 모두 `std_msgs/msg/String` 안의 JSON이다. 송신측은 정지 확인 후 촬영을 시작할 때의 `/inspection/state`에서 `session`과 `last_id`를 기록한다. 후자를 `after`로 보낸다. 재기동 전 데이터와 이전 회차의 관측은 거절한다.

| 수신 | Python의 판단 | 발행 결과 |
|---|---|---|
| `/nero/object_data` | 현재 옮기는 하나의 ObjectData를 받는다. TABLE·NERO는 이송 후보, PLATE_n은 실제 투입판·ID·안착 자세를 대조한다. | `NERO_OBJECT` 또는 `NERO_PLACED` |
| `/inspection/observation` 투입판 | 안착을 새로 확인한 검사 PC가 같은 ID·판의 자세와 놓기 성공, NERO 퇴피를 전달한다. | `LOAD_ACCEPTED` 또는 `LOAD_PENDING` |
| `/inspection/observation` 검사판 | 규격·라벨이 확정되고 작은 받침 정지를 별도로 확인한다. | `LABEL_CONFIRMED` 또는 `LABEL_PENDING` |
| `/inspection/observation` 인계판 | 회전 후 다시 측정한 현재 자세, ID, 규격, 라벨을 확인한다. | `EXIT_OBSERVED`와 `can_plan=true`이면 후보 계산 가능 |
| `/inspection/pick_confirmed` | Panda 파지·퇴피와 검사 PC의 빈 판 확인이 모두 모였을 때 해당 ID의 점유를 해제한다. | `PLATE_EMPTY` |
| 입력 형식·시점·ID 오류 | 입력을 거절하고 원인을 알린다. | `REJECT` |

`/inspection/state`는 현재 상태와 판별 물체 목록을 주기적으로 보낸다. `/inspection/events`는 변경 시점에만 보낸다. 아래 명령으로 변화를 확인한다.

```bash
ros2 topic echo /inspection/events std_msgs/msg/String --field data --full-length
```

### 입력 형식 예시

아래 수치와 식별자는 모의 자료다. 실물에서는 각 확인 주체가 측정한 값과 실제 판 번호를 넣는다. NERO의 네 칸 묶음은 별도 저장 경로다. 이 토픽에는 **선택한 한 물체**만 해당 위치에 안착한 시점의 자세로 보낸다. 좌표는 팀 공통 기준의 mm, z는 받침면, yaw는 도 단위다. `height`는 자세에 해당하는 팀 규격 높이다. 라벨은 N → NORMAL, H → HEAVY, F → FRAGILE, 미판정 → UNKNOWN이다.

`/nero/object_data`에 보내는 안착 보고 예시

```json
{"id":"OBJ_004","type":"C2","height":60,"pose":{"x":12,"y":0,"z":135,"yaw":0},"location":"PLATE_1","label":"UNKNOWN"}
```

`/inspection/observation`에 보내는 투입 확인 예시

```json
{"source":"vision","session":"example","after":1,"released":true,"nero_clear":true,"object":{"id":"OBJ_004","type":"C2","height":60,"pose":{"x":12,"y":0,"z":135,"yaw":0},"location":"PLATE_1","label":"UNKNOWN"}}
```

검사 위치에서는 같은 구조에 `tray_stopped`를 넣고 새 관측과 판정으로 `object`를 갱신한다. 인계 위치에서도 새 자세를 넣어 다시 보낸다. `after`는 SPIN을 포함해 동작마다 갱신한다.

`/inspection/pick_confirmed`에 보내는 반출 확인 예시

```json
{"source":"panda","session":"example","after":4,"id":"OBJ_004","picked":true,"arm_clear":true,"empty":true}
```

### 라벨을 읽지 못한 물체의 별도 반출

검사 PC 안에서 다음 세 상태를 구분한다. 가상 시리얼 시험에서 확인할 수 있다. 실물 시연에서는 세 번째 물체의 등급을 확정하지 못해 멈췄다.

| 관측 | 프로그램의 응답 | 후속 처리 |
|---|---|---|
| 검사 중에 `label=UNKNOWN`만 수신 | `LABEL_PENDING` | 판독이 끝날 때까지 대기 |
| 검사 위치에서 규격이 확인된 물체에 `label=UNKNOWN`, `status=unclassified`, `tray_stopped=true` 수신 | `REMOVAL_REQUIRED` | 물체 ID와 치수를 실제 받침 번호에 연결해 보존. 일반 적재 계획은 금지 |
| 한 칸 이송 후 인계 위치에서 같은 물체의 새 자세를 확인 | `REMOVAL_READY`, `can_remove=true`, `can_plan=false` | 별도 반출 후보로만 취급 |

별도 반출 확인에는 위의 Panda 응답에 `"destination":"REJECT"`를 추가한다. 물체와 회차가 맞고 파지·퇴피·빈 판 확인이 모두 있어야 해당 판을 비운다. 여기서 `REJECT`는 목적지 값이다. 잘못된 메시지를 거절했을 때의 이벤트 이름도 같으므로 필드를 구분한다.

이 분기는 검사 PC 내부의 상태 처리까지 제공한다. 네 칸 실습의 `relay`는 별도 반출 요청을 Panda에 전달하지 않는다. 실물에서 별도 반출 동작을 하려면 별도 지령과 경로 검증이 필요하다.

## 5. 명령과 완료 조건

조회 전용 시험과 별개로 동작 요청을 받는 기존 서비스는 `/turntable/command`이며 형식은 `parcel_interfaces/srv/TurntableCommand`다. 기본 `read_only` 값은 false다. 움직임을 요청하는 쪽은 매번 STATUS의 최신 `session`과 `next_id`를 확인하고 두 팔이 빠져 있음을 확인한 뒤에만 `arm_clear`를 설정한다. BENCH의 단발 시험에는 물체 추적과 공정 연동을 사용하지 않는다.

| 서비스 요청 | ROBOT 처리 |
|---|---|
| HOME | 실제 판 배치 확인 후 원점 탐색을 요청한다. 접수와 완료를 구분한다. |
| INDEX | 투입 안착 확인과 `parcel_placed`가 필요하다. 검사판에 물체가 있으면 검사 완료, 인계판은 비어 있어야 한다. |
| SPIN | 검사 위치의 작은 받침만 자전한다. `SPIN_PULSES_DONE`은 펄스 출력 완료다. 별도 관측 전까지 실제 한 바퀴 회전이나 라벨 판독 성공은 미확정이다. |
| STOP | 진행 요청을 중단하고 정지 위치와 자세를 무효화한다. 이후 판 상태를 대조하고 홈을 다시 잡는다. |

`INDEX_ACK`는 접수다. 같은 요청의 DONE, 이후 새 STATUS에서 READY·CH1·예상 위치·회차·오류 없음·반복 해제, WHERE의 판 번호까지 맞아야 `INDEX_DONE`을 보낸다. INDEX로 모든 이전 판 좌표를, SPIN으로 해당 검사판 좌표를 무효화한다. 연속 운전 RUN은 ROS 서비스에 노출하지 않는다. 오류, 통신 끊김, 시간 초과는 완료 처리하지 않는다. 재접속 시 자동 재전송하지 않는다.

## 6. 실제 통합 전 남은 일

- 이 연결부가 자동으로 하는 일은 상태 조회와 수신 데이터 검증이다. 검사 PC의 상위 Python 프로그램이 카메라, NERO, Panda의 실제 결과를 모아 위 입력을 만들고 동작별로 서비스를 호출해야 한다. USB 보드는 두 팔의 퇴피·놓기·라벨을 직접 알 수 없다.
- 실제 데이터 저장은 도메인 49, 공정 모의시험은 97, 이 문서의 보드 확인은 검사 PC 내부 32다. [inspection_pc.md](https://github.com/gamsaon/box-palletizing/blob/main/docs/통신/inspection_pc.md) 6절의 `relay`를 별도 실행하면 확인된 완료 보고를 32에서 49로 전달한다. 저장 응답에는 모터를 연결하지 않는다. 실제 배치와 물체를 선택하고 양쪽 팔과 카메라의 확인 신호를 모으는 과정이 남아 있다.
- 네 번째 투입 뒤 마지막 반출 회전에는 새 투입이 없다. 현행 INDEX는 이 요청을 차단한다. 빈 투입판 확인과 공급 종료를 명시하는 별도 회차를 팀에서 정한다. 빈 판에 `parcel_placed=true`를 보내지 않는다.
- 물체 장부는 프로세스 메모리에 있다. 재시작 또는 통신 이상 후 실물 점유·판 번호·배치·ID를 다시 대조한다. `can_plan`은 좌표 후보 계산 여부다. 실제 로봇에 실행을 지시하지 않는다.

## 검증 범위

2026-12-16에 Ubuntu 22.04·ROS 2 Humble 격리 환경에서 설치·가상 USB와 ROS 2 서비스·토픽을 시험했다. 원본 Python 시험 12건과 공정 순서 시험 8건이 통과했다. 추가로 원본 C++과 스케치에 가상 시간·핀·시리얼을 연결해 BENCH와 ROBOT에서 HOME, INDEX, SPIN, STOP을 확인했다. ROBOT은 시험용 소스 사본에서 모드만 바꿨다. 실제 보드용 빌드·업로드, USB 실물 연결과 기구 동작, 실시간 카메라와 두 팔의 연속 운전은 미검증이다.
