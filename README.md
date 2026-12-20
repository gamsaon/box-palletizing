# 상자 적재 · NERO, 회전 검사대, Panda

[**프로젝트 보고서**](docs/project_report.md) · [현장 시연 기록](docs/field_demo.md) · [장비 없는 실행 예제](examples/pick_demo/README.md)

## 카메라 인식부터 NERO·G2 집기까지

D435i의 컬러와 깊이로 ②·④에 놓인 물체를 확인합니다. 13개 규격에서 모양·색·자세를 고르고 윤곽과 높이를 대조합니다. 파지점과 그리퍼가 닫힐 방향을 정한 뒤 MoveIt으로 접근, 하강, 파지, 수직 인양을 계획합니다.

**[실행 방법과 소스 안내](examples/pick_demo/README.md)** · [인식](rgbd_training/grasp_preview.py) · [파지점 계산](inspection_demo/pick_geometry.py) · [실물 집기](inspection_demo/camera_pick.py)

![합성 장면에서 추정한 물체 중심과 집기 방향](examples/pick_demo/preview.png)

위 그림은 합성 RGB-D를 이 프로젝트의 학습 모델로 처리한 결과입니다. 빨간 십자는 중심, 화살표는 집게가 닫히는 방향입니다. 두 번째 줄의 흰 상자는 방향이 불확실해 집기 좌표를 보류했습니다.

Python 3.12 환경에서 [실행 안내](examples/pick_demo/README.md)에 따라 의존성을 설치한 뒤 아래 명령으로 확인할 수 있습니다. 기본 예제에는 카메라, ROS, 로봇이 필요 없습니다.

```bash
python3 examples/pick_demo/run.py --test
```

공개 예제는 두 칸의 인식부터 파지점·개도·인양 높이 계산까지 재현합니다. 실물 집기 소스는 현장 보정, 외부 드라이버, MoveIt과 작업자의 단계별 확인을 사용합니다. 이 예제는 아래 세 PC 통신 실습과 독립적으로 동작합니다.

합성 영상에서 ②·④를 인식하면 두 물체의 ID가 임시 SQLite에 한 번씩 저장됩니다. 이어서 ④를 먼저 처리하고 ②를 다시 확인하는 과정을 모의합니다. 같은 데이터의 재전송과 빈칸 확인까지 검사합니다.

## 제작 과정과 실물 시험

[project_report.md](docs/project_report.md)에 무늬판을 쓴 이유, 학습 데이터 구성, YOLO와 RGB-D CNN 비교, 실물 41건의 단계별 집계와 중단 사유를 정리했습니다. 인식 시험 104건과 모의 경로 검사 84건은 실물 운전과 따로 집계했습니다.

[field_demo.md](docs/field_demo.md)에서 검은 상자가 공급판에서 회전 검사대를 거쳐 흰 팔레트에 놓이기까지의 과정을 볼 수 있습니다. 영상의 경과 시각을 따라 NERO 투입 3건, 자전 검사 2건, Panda 반출·적층 1건이 각각 언제 확인됐는지 정리했습니다.

## 세 PC 통신 실습

아래 통신 실습은 초기 네 칸 예제를 사용합니다. 위 두 칸 재생과 독립적으로, 세 PC가 같은 물체 ID로 공급·검사·반출 결과를 주고받습니다. **각자 아래 표에서 자기 PC의 안내를 여세요.**

| 담당 | 예시 유선 주소 | 설정·실행 안내 | 전달하는 데이터 |
|---|---|---|---|
| NERO 노트북 | 192.168.10.11 | [nero_pc.md](docs/통신/nero_pc.md) | 검사 PC에 네 물체의 ID·치수와 놓기 보고를 전달하고 두 PC의 결과를 받습니다. |
| 검사 PC | 192.168.10.12 | [inspection_pc.md](docs/통신/inspection_pc.md) | NERO에 인수·회전 완료를, Panda에 ID·치수·라벨과 회전 결과를 보냅니다. |
| Panda PC | 192.168.10.13 | [panda_pc.md](docs/통신/panda_pc.md) | NERO와 검사 PC에 집기·퇴피·목적지 놓기 결과를 보냅니다. |

## 팀 실습 시작

1. **세 PC 공통**으로 [parcel_link.zip](https://github.com/gamsaon/box-palletizing/raw/refs/heads/main/docs/통신/parcel_link.zip)을 풉니다. Ubuntu 22.04와 ROS 2 Humble에서는 Docker나 빌드 없이 실행합니다. [stations.json](pc_link/stations.json)의 IP를 실제 유선망에 맞춰 세 PC에 똑같이 설정합니다.
2. 각자 `check`를 실행하고 `listen`이 `READY`를 표시하면 창을 유지합니다. 첫 시험은 배치 `demo-101`로 NERO의 `replay` → 검사의 `forward` → Panda의 `show` 순서입니다. 검사와 Panda가 `report`를 보내면 NERO의 `history`에 도착합니다.
3. **검사 PC에서 USB까지 연결할 때** [turntable_bridge.zip](https://github.com/gamsaon/box-palletizing/raw/refs/heads/main/docs/통신/turntable_bridge.zip)을 한 번 빌드합니다. [turntable.md](docs/통신/turntable.md)에서 읽기 전용 조회부터 진행합니다. 제공된 펌웨어 소스의 기본 모드는 BENCH입니다. 실제 업로드 모드는 보드에서 확인합니다.

| 도메인 | 역할 |
|---|---|
| 49 | PC 간 물체·판정과 완료 보고. [station.py](pc_link/station.py)에서 저장과 응답을 처리합니다. |
| 32 | 검사 PC 내부 pySerial과 ROS 2. [inspection_flow.py](ps_ws/src/parcel_interfaces/scripts/inspection_flow.py)에서 입력에 따라 조건을 검사합니다. 검사의 `relay`가 완료 보고만 49로 보냅니다. |
| 97 | [process_signals.md](docs/통신/process_signals.md)의 74단계 모의시험입니다. 실제 장치를 사용하지 않습니다. |

2026-12-16에 격리된 세 IP에서 물체 4건의 송수신과 보고 재전송을 확인했습니다. 가상 펌웨어 시험에서는 도메인 32의 결과 7건이 NERO에, 3건이 Panda에 저장됐습니다. `stored`는 수신 PC의 저장 확인입니다. 네트워크 보고가 모터를 구동하지 않습니다. 실제 세 PC의 유선망, 현장 카메라·로봇 연동과 마지막 빈 투입판 회전은 확인이 남았습니다.

## 통신만 먼저 확인하기

`pc_link`가 보이는 폴더에서 실행합니다. 로컬 주소와 임시 DB를 사용하므로 다른 PC나 로봇이 필요 없습니다.

```bash
source /opt/ros/humble/setup.bash
python3 -B pc_link/test_humble.py
```

| 단계 | 동작 |
|---|---|
| NERO → 검사 PC | 공급 네 칸의 확정 ID와 규격·실측 치수를 한 묶음으로 저장 |
| 검사 PC → Panda PC | 확정 라벨 N·H·F를 ID로 연결하고, 검사 완료 순서로 크기·라벨·판 번호를 한 건씩 전달 |
| Panda PC | SQLite에 저장 후 확인 응답. `show --panda`로 ID별 최신 결과를 조회하고 정정 이력도 보존 |

2026-12-16 한 노트북에서 세 IP를 분리해 검사 순서 변경, 중복 재전송, 충돌, 수신기 재시작, 보류 건 제외와 정정 이력을 검증했습니다. [verification.json](docs/통신/verification.json)에 세 DB의 행 수와 무결성 결과가 있습니다. 실제 세 PC의 유선 통신, 카메라 판정과 로봇 동작은 현장 확인이 남았습니다. 인증과 암호화를 별도로 구현하지 않아 신뢰하는 실습망 전용입니다.

## 개발자용 추가 검증

```bash
python3 -B pc_link/test_parcel_link.py
python3 -B pc_link/test_station.py
python3 -B pc_link/test_process_signals.py
python3 -B pc_link/test_grid_link.py
IMAGE=cobot-humble:local bash pc_link/test_lan.sh
```

앞의 두 명령은 물체와 완료 보고 단위 시험입니다. 공정 순서와 인식 연동 시험은 전체 저장소와 OpenCV·NumPy·SciPy를 사용합니다. 마지막 명령만 개발 노트북에서 Docker로 세 PC를 모의합니다. 이때 `IMAGE`에는 `rclpy`, `std_msgs`, `rmw_fastrtps_cpp`가 있는 Ubuntu 22.04 / Humble 이미지를 지정합니다.

## 폴더와 자료

| 위치 | 내용 |
|---|---|
| [pc_link](pc_link/) | ROS 2 IP 송수신, 네 칸 확정값 변환, 수신 SQLite, 재현 시험 |
| [rgbd_training](rgbd_training/) | D435i 촬영, 합성, 13종 RGB-D 학습과 추론, 파지점 검토 화면 |
| [inspection_demo](inspection_demo/) | 파지 후보, MoveIt 경로, G2 고정 개도, NERO 실물 코드와 설정 양식 |
| [ps_ws](ps_ws/) | 공정 메시지·서비스·액션 및 모의 공정, NERO–D435 보정 패키지 |
| [workcell](workcell/) | 작업 셀·물체·검사대 모델, 버퍼 배치와 팔레트 순서 계산, 라벨 판정 |
| [gazebo_demo](gazebo_demo/) | 분류된 물체를 무작위로 공급하는 Panda·MoveIt 2 적재 시험과 과거 모의 결과 |
| [communication_design](communication_design/) | 공정 구성·순서 설계도. 장비 주소는 설계 예시이며 실제 주소는 현장에서 지정 |
| [nero_inspection_plan.md](nero_inspection_plan.md) | 한 면 촬영, 검사판 인수, 판 번호와 물체 ID 인계 설계 |
| [progress.txt](docs/계획/progress.txt) · [tasks.txt](docs/계획/tasks.txt) | 실측·모의·구현 범위와 다음 시험의 완료 기준 |

## 현장 환경과 배포 범위

세 PC의 네 칸 통신 실습은 `pc_link`만으로 시험합니다. 독립 ROS 2 JSON 통신 모듈이며 `FeedParcel` 등 장비 동작 액션에 저장 응답을 연결하지 않았습니다. 상세 메시지 형식과 검증 범위는 [README.md](pc_link/README.md)에 있습니다.

현장 스크립트와 시뮬레이션은 원래 설치된 워크스페이스, 외부 메시·SDK, Docker 이미지와 모델에 의존합니다. 배포본의 `/home/operator` 경로와 `SET_*` 문자는 예시입니다. 현장 설정 양식 [field_setup.example.yaml](inspection_demo/field_setup.example.yaml)에는 빈 칸과 설계 예시가 있습니다. 각 장비의 좌표·보정·장치 매핑을 별도로 확인해야 합니다.

원본 영상, 장치 일련번호, 현장 보정 파일과 수신 DB, 외부 모델·SDK, 채팅 기록 및 별도 VLA 실험은 제외했습니다. 네 칸 통신 실습은 네 물체의 측정값을 추린 예제입니다. 두 칸 인계 예제는 합성 입력과 임시 DB만 쓰며 외부 진행 신호를 보내지 않습니다. 집기 예제에는 프로젝트에서 학습한 네 모델 파일과 합성 기준면이 포함됩니다. 별도 라이선스가 있는 자료는 원래 조건을 따릅니다.
