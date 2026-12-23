# D435i 영상에서 NERO·G2가 물체를 집기까지

실험에서는 무늬가 있는 두 칸 **②와 ④**를 사용했다. 각 칸에서 물체 한 개를 찾으면 15쌍의 컬러·깊이 영상으로 규격과 놓인 자세를 확인한다. 그 뒤 손끝이 닿을 위치와 닫힘 방향을 계산한다.

![실제 인식 모델과 표시 코드를 사용한 합성 검증 화면](preview.png)

파란 선은 모델의 외곽선, 빨간 십자는 중심, 초록 화살표는 닫힘 방향이다. 노란 선은 육각기둥에서 선택한 모서리다. 아래쪽 흰 상자는 규격이 맞아도 집는 축이 모호해 손끝 좌표가 없다.

## 1. 장비 없이 실행하기

저장소 최상위 폴더에서 실행한다. Ubuntu의 Python 3.12와 CPU 전용 PyTorch로 검증했다. 설치 후 실행할 때는 인터넷이 필요 없다.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0
python -m pip install -r examples/pick_demo/requirements.txt
python examples/pick_demo/run.py --test
```

[run.py](run.py)는 임시 폴더에 예제용 설정과 코드, 모델을 구성한다. [synthetic.py](synthetic.py)는 점무늬 배경과 입체 도형을 카메라에 투영해 각 장면마다 640×480 컬러와 깊이 영상을 15쌍씩 만든다. 추정기가 받는 입력은 시간, 영상과 칸 정보다. 예상 규격은 추정한 뒤에만 대조한다. 실행이 끝나면 임시 설정은 사라진다.

화면을 그린 결과가 필요하면 아래 명령을 실행한다. 모의 제어기를 사용하는 창 시험이 함께 실행되며 출력 파일 이름은 기존 파일과 달라야 한다.

```bash
python -m pip install PyQt5==5.15.11
python examples/pick_demo/run.py --gui-test --preview my_pick_preview.png
```

| 장면 | ② | ④ | 확인한 동작 |
|---|---|---|---|
| 1 | 검정 B2 직육면체 42×45×80 mm | 검정 C3 원기둥 Ø72×110 mm | 짧은 폭과 지름에 맞춘 개도 계산 |
| 2 | 검정 H2 육각기둥 대변 61, 길이 50 mm | 빈칸 | 마주 보는 모서리와 빈칸 판정 |
| 3 | 검정 H2 누움 | 흰색 H3 누움, 대변 69, 길이 90 mm | 팁과 바닥의 간격을 각각 3.5, 7.5 mm로 계산 |
| 4 | 흰색 B2 세움 | 흰색 C3 세움 | B2 방향 보류와 C3 파지 후보를 분리 |

예제에서 여섯 칸은 파지 후보, 한 칸은 방향 확인 대기, 한 칸은 비어 있다. `votes`는 한 장면 안에서 같은 규격으로 분류한 프레임 수다. 이 네 장면으로 전체 13개 규격의 정확도나 실물 성공률을 추산할 수 없다.

- `preview TCP`는 예제에서 그리퍼 양쪽 끝의 중앙 위치를 mm로 표시한다. `closing`은 닫힘축 각도다.
- `pick Z`와 `lift Z`는 가상 베이스를 기준으로 한 팁 끝의 높이다. 물체 바닥 높이와 다르다.
- `G2`는 명령 개도다. 실제 접촉 후 팁 간격이나 힘을 나타내지 않는다.
- `motion_allowed=False`가 유지된다. 이 실행에는 MoveIt 계획, ROS 발행, CAN 연결, 모터 기동이 없다.

### 두 물체를 인계하는 순서

위 명령을 실행하면 네 장면에 이어 [pair_replay.py](pair_replay.py)가 첫 장면의 상자와 원기둥을 다시 그린다. 기존 녹화 영상이나 진행 신호를 읽지 않는다.

1. 두 칸에서 15쌍씩 처리한 결과를 [auto_supply.py](../../pc_link/auto_supply.py)에서 ID와 팀 규격으로 변환한다. 합성 관측은 `isolated`로 구분한다.
2. [nero_feed.py](../../pc_link/nero_feed.py)와 [auto_station.py](../../pc_link/auto_station.py)가 같은 프로세스 안에서 요청과 저장 응답을 주고받는다. ②의 `NERO_01_2`와 ④의 `NERO_01_4`를 임시 SQLite에 저장한 후 첫 응답을 누락시킨다. 재전송해도 두 건만 남고 각 ID로 다시 조회할 수 있어야 한다.
3. [pair_cycle.py](../../rgbd_training/pair_cycle.py)에서 ④의 처리와 원위치 복귀를 모의한다. ④가 비고 ②에 같은 상자가 남은 영상을 새로 그려 ②를 확인한다. 이어서 [local_vision.py](../../rgbd_training/local_vision.py)가 두 칸의 무늬판이 보이고 15프레임 모두에서 빈 상태가 유지됐는지 확인해야 새 묶음을 받을 수 있다.

정상 실행 시 아래 두 줄을 볼 수 있다. 첫 줄의 순서는 저장 목록, 두 번째 줄의 순서는 모의 집기 순서다.

```text
Pair replay | SQLite 2 -> 4 | 2 IDs | duplicate ignored | no motion
Pair replay | simulated pickup 4 -> 2 | both empty | waiting for batch 2
```

`--test`는 13개 규격의 26가지 자세를 두 칸에서 일곱 각도로 바꿔 파지점 계산을 검증한다. 육각기둥은 모서리가 G2 팁 설계의 V자 홈과 나란한지도 검사한다. 이 시험은 도형과 좌표 계산을 검증하며 364가지 실물 파지 시험을 뜻하지 않는다.

두 칸의 인식 상태를 고정하고 해제하는 과정, 가림과 오래된 프레임의 처리, 검증용 배치 52쌍과 단일 물체 104건의 구성도 검사한다. 배치 구성 검사는 정답표의 조합과 촬영 조건을 확인한다. 공개 예제로 현장 사진 104건을 다시 분류하지는 않는다. `--gui-test`는 모의 입력으로 보정창, 키보드 조작과 부하 표시를 확인한다.

### 하부 촬영과 안착 위치 미리보기

저장소 최상위에서 아래 명령을 실행한다. 지름 72 mm, 높이 110 mm 원기둥을 이미 들어 올렸다고 가정하고 하부 카메라 위 3초 정지와 안착 전 손끝 위치를 표시한다. `q`와 Enter로 모의를 중단할 수 있다.

```bash
python inspection_demo/transfer_preview.py --model C3 --bottom-z 165
```

[transfer_preview.yaml](../../inspection_demo/transfer_preview.yaml)과 [field_setup.example.yaml](../../inspection_demo/field_setup.example.yaml)의 설계 예시만 읽는다. 이 명령은 카메라를 켜거나 로봇을 움직이지 않는다. 실제 위치, 충돌, 도달 여부는 따로 확인해야 한다.

[bottom_camera.py](../../pc_link/bottom_camera.py)는 별도 ROS 2 하부 촬영 모듈이다. 촬영 요청 후 새 영상 저장을 확인하면 요청 ID와 촬영 응답을 돌려준다. 영상 미리보기는 양쪽에 모두 `--video`를 지정한 경우에 사용한다. 촬영 응답의 `PENDING`은 라벨 판독 전 상태다. 기본 예제는 이 모듈을 실행하지 않는다.

## 2. 노트북에서 사용한 코드의 흐름

| 단계 | 처리 | 구현 |
|---|---|---|
| 입력 | D435i 컬러와 컬러에 정렬한 깊이를 묶고 인쇄물 기준면과 비교한다. | [capture.py](../../rgbd_training/capture.py), [recording.py](../../rgbd_training/recording.py), [prepare.py](../../rgbd_training/prepare.py) |
| 학습 | 실물 윤곽을 맞추고 합성 장면, 조명·각도 변화, 추가 촬영 자료로 분류와 자세 추정을 학습했다. | [annotate.py](../../rgbd_training/annotate.py), [supply_scene.py](../../rgbd_training/supply_scene.py), [color_pose_train.py](../../rgbd_training/color_pose_train.py), [field_finetune.py](../../rgbd_training/field_finetune.py) |
| 규격·자세 | 검정·흰색 모델 중 하나와 공통 모델의 추정값을 얻는다. 상자 전용 분류와 도형·높이 대조 규칙을 함께 평가하고 최종 `checked` 판정에 투표한다. | [field_verify.py](../../rgbd_training/field_verify.py), [field_fusion.py](../../rgbd_training/field_fusion.py), [field_hierarchy.py](../../rgbd_training/field_hierarchy.py) |
| 좌표 | 물체 중심과 방향을 윤곽·투영으로 재검토한다. 규격과 자세가 맞아도 가려짐이나 모호한 방향 때문에 보류할 수 있다. | [pose_targets.py](../../rgbd_training/pose_targets.py), [grasp_preview.py](../../rgbd_training/grasp_preview.py) |
| 현장 관측 | 칸을 선택한 뒤 새 영상을 모은다. 물체 이동, 시야 가림, 기준판과 입력 상태를 감시한다. | [hover_camera.py](../../rgbd_training/hover_camera.py), [hover_tf.py](../../rgbd_training/hover_tf.py) |
| 집기 계획 | 실시간 광학 좌표를 베이스로 바꾸고 규격별 팁 높이, 손목 방향과 개도를 계산한다. | [hover_target.py](../../inspection_demo/hover_target.py), [pick_geometry.py](../../inspection_demo/pick_geometry.py), [g2_effort.py](../../inspection_demo/g2_effort.py) |
| 실물 실행 | 화면에서 경로를 검토한다. G2 열기, 상공 접근, 수직 하강, 닫기와 지지 확인, 수직 인양을 나눠 처리한다. | [moveit_window.py](../../rgbd_training/moveit_window.py), [camera_hover.py](../../inspection_demo/camera_hover.py), [camera_pick.py](../../inspection_demo/camera_pick.py), [pick_gripper.py](../../inspection_demo/pick_gripper.py) |

초기 YOLO 분할 실험은 [train.py](../../rgbd_training/train.py)와 [surfaces.py](../../rgbd_training/surfaces.py)에 남아 있다. 위에서 실행한 최종 RGB-D 분류 경로에는 초기 외부 YOLO 가중치가 필요 없다. 훈련 원본 영상과 실험별 중간 저장물이 없어 모든 과거 훈련 실행을 이 저장소만으로 재현할 수는 없다.

### 학습·검증 소스

| 작업 | 관련 코드 |
|---|---|
| 장면 배치와 합성 | [scene_hour.py](../../rgbd_training/scene_hour.py), [verify_scenes.py](../../rgbd_training/verify_scenes.py) |
| 증강·학습과 색상별 모델 비교 | [augment_catalog.py](../../rgbd_training/augment_catalog.py), [train_hour.py](../../rgbd_training/train_hour.py), [run_color_pose.py](../../rgbd_training/run_color_pose.py) |
| 각도와 위치에 따른 오차 검사 | [angle_audit.py](../../rgbd_training/angle_audit.py), [audit_scene_centers.py](../../rgbd_training/audit_scene_centers.py), [rotation_replay.py](../../rgbd_training/rotation_replay.py) |

학습용 코드는 실험 기록으로 공개했다. 기준면, 촬영 데이터, 이전 단계의 학습 결과와 GPU 환경이 필요한 작업이 포함된다. [프로젝트 보고서](../../docs/project_report.md)에는 개발 과정과 최종 시험을 구분해 정리했다.

### G2 명령을 계산한 예

상자와 원기둥은 외폭에서 5 mm, 육각기둥은 마주 보는 모서리 사이 폭에서 15 mm를 한 번 뺀다. 이 프로젝트에서 장착한 팁의 영점 간격은 26.44 mm다. 지름 72 mm 원기둥은 목표 팁 간격 67 mm, G2 개도 명령 40.56 mm가 된다. 실물에서는 사람이 물체 지지를 확인한 뒤 인양한다. 누운 대변 51 mm 육각기둥은 팁 홈 높이가 맞지 않아 보류한다.

## 3. 모델과 실물 설정의 구분

[models](models/)에는 이 프로젝트에서 학습한 검정·흰색·공통 모델 각 8개 상태와 상자 분류기 묶음을 네 파일로 저장했다. 공개용으로 카메라 식별 정보와 참조 파일 연결을 합성 기준으로 바꾸고 가중치 텐서는 원본과 같은지 확인했다. [manifest.json](manifest.json)은 모델별 SHA-256, [paper.npz](paper.npz)와 판정 코드의 해시를 담는다. 예제 카메라는 평면 위 820 mm에 수직으로 놓았다고 가정한다.

**실물은 별도 현장 설정이 필요하다.** 공개 예제의 가상 좌표와 기준면을 실물 설정으로 사용하지 않는다. 한 물체를 선택해 집는 화면은 [compare.sh](../../rgbd_training/compare.sh)의 `live --hover --gui` 경로다. [start_nero.sh](../../inspection_demo/start_nero.sh)와 [run_field.sh](../../inspection_demo/run_field.sh)는 실물 기동·동작 명령을 포함한다. 장비 없이 확인할 때는 위의 `run.py`를 사용한다.

| 필요한 항목 | 현장 구성 |
|---|---|
| 센서와 컴퓨터 | 노트북의 ROS 2 Jazzy, RealSense 드라이버, PyQt5, 카메라 노드와 정렬 깊이. 실물용 Python은 ROS 모듈을 읽을 수 있어야 한다. |
| 카메라 | [supply_d435i.example.yaml](../../inspection_demo/supply_d435i.example.yaml)과 같은 구조의 별도 `supply_d435i.yaml`, 해당 카메라의 `supply_paper_<serial>.npz`, 인쇄물 좌표, `camera_link_in_optical`의 이동량·쿼터니언. |
| 로봇과 도구 | [field_setup.example.yaml](../../inspection_demo/field_setup.example.yaml) 구조의 별도 `field_setup.yaml`, 절대 경로로 지정한 로봇–카메라 보정 JSON, 검증한 외부 변환과 보정량, HOME, 팁·작업대 치수와 충돌 모델. |
| 실물 가중치 | `rgbd_training/runs/field_finetune/exports/{black,white,joint}.pt`, `rgbd_training/runs/field_finetune/evaluation/exploration.json`, `rgbd_training/runs/scene_hour/box_catalog.pt`. 현장 기준면·기기·판정 코드와 함께 검증된 조합이 필요하다. |
| 제어 환경 | ROS 2 Humble과 MoveIt 2가 있는 현장 컨테이너, NERO·G2 드라이버, 로봇 모델과 셀 메시, 두 CAN 어댑터. 외부 SDK 및 전용 기반 이미지는 포함하지 않았다. |

공개본에서 `/home/operator`와 `SET_*`는 자리표시자다. 원래 장치의 번호나 보정값을 공개하지 않는다. 이 집기 경로는 물체를 들어 올리는 단계에서 끝난다. [이송 모의시험](../../inspection_demo/README.md)에서는 따로 만든 가상 응답을 사용해 ④와 ②의 인계 순서를 확인한다. 검사대 안착, 다른 PC의 진행 허가와 Panda 적재는 이 예제의 검증 범위 밖이다.
