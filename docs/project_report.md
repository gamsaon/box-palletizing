# RGB-D 기반 택배 인식·검사·적재

공급판에서 물체를 집어 회전 검사대에 올리는 작업을 맡았다. 같은 상자도 어느 면을 바닥에 뒀는지에 따라 손끝이 들어갈 높이와 그리퍼를 닫을 방향이 달라졌다. **한 개씩 새로 놓은 104건에서 규격은 모두 맞혔지만, 파지 자세를 정해 경로 검사까지 넘긴 것은 84건이었다.**

[합성 영상으로 직접 확인하기](../examples/pick_demo/README.md) · [검은 상자의 시연 기록](field_demo.md) · [참고문헌](#참고문헌)

## 1. 한 물체의 이동

```mermaid
flowchart LR
  A["공급판 ②·④<br/>D435i 컬러·깊이"] --> B["NERO PC<br/>규격·자세·ID"]
  B --> C["NERO와 G2<br/>파지·인양"]
  C --> D["하부 카메라<br/>밑면 촬영"]
  D --> E["회전 검사대<br/>안착·나머지 면 검사"]
  E --> F["Panda<br/>반출·적재"]
  F -.->|빈 받침 확인| B
```

두 칸의 규격을 먼저 확정하고 각 물체에 묶음 번호와 칸 번호를 조합한 ID를 붙였다. 목록에는 ②, ④ 순으로 저장하고 NERO는 ④를 먼저 집는다. 팔이 복귀하면 ④가 비었는지, ②의 규격·높이·자세·색이 이전과 같은지 다시 확인한다. 위치는 새 영상에서 구한다. 같은 규격이 두 개 들어와도 목록 순서나 규격만으로 대상을 고르지 않는다.

밑면은 받침에 내려놓는 순간 가려진다. 그래서 파지한 채로 하부 카메라 위에서 멈췄다가 물체를 올려놓았다. 촬영 응답, 라벨 판정, 놓임 확인, 다음 빈 받침 확인을 따로 기록했다. [두 칸 처리](../rgbd_training/pair_cycle.py)와 [검사 PC의 저장 확인](../pc_link/auto_station.py)은 별도 단계다.

### 팔과 그리퍼의 통신

처음에는 G2를 NERO 손목에 연결했다. 노트북 쪽 CAN에서 팔의 관절 상태를 읽을 수 있었지만, G2에 보낸 조회에 대응하는 개도와 부하 응답은 확인할 수 없었다. 손목 내부의 신호 전달 방식이나 펌웨어가 원인인지는 확인하지 못했다. 이후 USB-CAN 어댑터 두 개를 사용해 팔과 그리퍼를 분리했다. 각 장치의 상태를 따로 읽을 수 있어 팔이 정지했을 때와 그리퍼가 접촉했을 때를 구분하기 쉬웠다.

## 2. 바닥과 높이

평평한 종이를 70 mm 높이에 놓았을 때는 69.98 mm가 나왔다. 같은 자리에 높이 70 mm인 검은 상자를 세우자 두 차례 측정의 중앙값은 61.6 mm와 61.1 mm였다. 넓은 평면에서 확인한 결과를 작은 윗면에 그대로 적용하기 어려웠다.

**빈 판 비교**에서는 D435i를 고정하고 바닥별로 90장씩 촬영했다. 두 조건에서 공통으로 보이는 13,653개 화소를 비교했다.

| 지표 | 초록판 | 무광 무늬판 |
|---|---:|---:|
| 평면에서 벗어난 거리의 RMS 중앙값 | 2.927 mm | 1.035 mm |
| 같은 화소에서 시간에 따른 깊이 표준편차의 중앙값 | 2.628 mm | 0.573 mm |
| 유효 깊이 비율 | 100% | 100% |

**상자 높이 비교**에서는 기존 초록판 영상을 다시 처리했다. 빈 판을 기준으로 높이를 구하고 윗면 가장자리의 화소를 덜어 냈다. 검은 상자 한 개를 네 위치에 옮긴 영상에서 평균 절대오차가 6.86 mm에서 1.26 mm로, 흑백 상자 네 개를 동시에 놓은 영상에서는 8.37 mm에서 1.88 mm로 줄었다. 기준면과 윗면 추정법을 함께 바꾼 결과다. 조건별 328회는 서로 겹치는 영상 구간을 포함한다.

기존 D435와 NERO의 좌표 보정은 33개 자세로 계산하고 따로 남긴 다섯 자세에서 보정판 위치 RMS 4.894 mm를 얻었다. D435i에서 실제 손끝이 물체 중심에 얼마나 가까이 갔는지는 별도 실측이 필요하다.

## 3. 형상과 규격

### 처음에 상자를 놓친 이유

육각기둥 위주로 학습했을 때 세운 모습과 누운 모습은 잘 찾았지만 상자 영상 75장까지 모두 육각기둥으로 판정했다. 세 형상을 함께 학습한 뒤에도 ④의 상자 영상 960장 중 493장을 육각기둥으로 분류했다. 그래서 검출된 위치에 등록한 도형을 투영해 실제 윤곽과 깊이가 맞는지 비교했다.

개발 중 ④에 물체를 한 개씩 놓은 52개 배치에서 각 방법을 비교했다. 한 배치의 30장 중 16장 이상 맞힌 경우를 한 건으로 셌다.

| 판정 방법 | 형상 3종 | 규격 13종 | 그중 상자 6종 |
|---|---:|---:|---:|
| 컬러와 높이를 넣은 4채널 YOLO | 31/52 | 형상만 출력 | — |
| YOLO 검출 후 윤곽·깊이 대조 | 51/52 | 40/52 | 20/32 |
| 4채널 RGB-D CNN | 43/52 | 37/52 | 23/32 |
| 윤곽·깊이 대조와 CNN 결합 | 51/52 | 45/52 | 25/32 |

형상 판단이 같을 때는 CNN으로 크기를 골랐다. 결합 후 규격 판정이 바뀐 아홉 건은 모두 상자였다. 일곱 건을 바로잡고 두 건은 새로 틀렸다. 이 자료를 보면서 결합 기준을 정했으므로 최종 시험은 물체를 새로 놓고 진행했다.

### 촬영과 학습

직육면체 6종, 원기둥 4종, 육각기둥 3종을 바닥에 닿는 면에 따라 26가지 자세로 나눴다. 검정과 흰색, 두 공급 위치를 조합해 104개 배치를 촬영했다. 배치당 컬러와 깊이 영상 30쌍씩 총 3,120쌍을 얻었다. 이 중 일정 간격으로 고른 10장의 중앙값 영상에 입체 모델을 맞춰 윗면과 옆면을 표시했다. 두 면의 경계가 불분명한 부분은 학습에서 제외했다.

[합성 장면 생성](../rgbd_training/scene_hour.py)에서는 위치와 방향을 바꿔 한 시간 동안 두 칸짜리 46,800장면을 만들었다. 양쪽을 따로 잘라 얻은 93,600개에 초기 시험분 6,240개를 더하고 검증용 3,120개를 뺐다. 실제 촬영분 3,120개, 기본 합성 96,720개, 밝기·스티커·깊이 결측을 바꾼 추가 합성 14,607개를 합쳐 학습 입력은 114,447개였다.

최종 CNN에는 RGB 세 채널, 높이, 물체 영역을 입력했다. 검정 전용·흰색 전용·공통 모델과 [형상 판정](../rgbd_training/field_hierarchy.py)을 결합했다. 스티커가 있는 합성 영상 2,496장에서는 추가 학습 후 **물체 규격** 정답이 2,216장에서 2,471장으로 늘었다. 취급 라벨 판독은 검사 PC에서 별도로 수행했다.

## 4. 인식에서 경로 계획까지

한 개씩 새로 놓은 104건에서는 배치당 15쌍을 사용했다. ②에 세운 검은색 66 × 66 × 70 mm 상자 한 건에서 자세가 틀렸다. 가로·세로와 높이가 비슷한 이 상자는 윤곽과 분류 결과가 일치하지 않았다.

| 확인 단계 | 결과 | 보류하거나 확인하지 못한 부분 |
|---|---:|---|
| 물체 중심·규격·색상 | 104/104 | 반대쪽 빈칸도 104건 모두 유지 |
| 자세까지 일치하고 손끝 좌표 산출 | 103/104 | 상자 한 건의 파지축 미확정 |
| 파지 후보 채택 | 84/104 | 바닥에 닿은 면 불확실 10건, 윤곽·자세 불일치 6건, 육각기둥 모서리와 팁 홈 높이 불일치 4건 |
| MoveIt 모의 환경에서 접근부터 복귀까지 경로 확보 | 75/84 | 재검사 결과. ②에서 37/42, ④에서 38/42 |

좌표를 구하지 못한 한 건은 윤곽·자세 불일치 여섯 건에 포함된다. 75건은 경로 계산 결과다. 직접 잡았을 때의 지지 상태나 이송 중 미끄러짐은 영상과 경로 계산만으로 확인할 수 없었다.

## 5. 실물 운전

물체를 선택한 시점부터 한 건으로 셌다. 팔을 움직이기 전에 멈춘 경우와 같은 규격을 다시 시도한 경우도 포함한다. 파지와 놓임에는 작업자 확인이 들어갔다.

| 물체 | 선택 | 파지 확인 | 놓임 확인 후 복귀 | 다음 투입 준비 완료 |
|---|---:|---:|---:|---:|
| 직육면체 | 14 | 11 | 11 | 6 |
| 원기둥 | 9 | 9 | 8 | 7 |
| 육각기둥 | 18 | 10 | 9 | 8 |
| **합계** | **41** | **30** | **28** | **21** |

단독 운전 18건 중 8건, 연동 운전 23건 중 13건이 다음 투입 준비까지 끝났다. 실물에서 선택한 규격은 13종 중 10종이다. 이 집계로 Panda까지의 적재 성공률이나 무인 처리량을 산출하기는 어렵다.

### 중단된 20건

파지 확인 전에 11건, 파지 확인 후 복귀 전에 2건, 복귀 후에 7건이 멈췄다. 한 작업에 여러 경고가 있었을 때 마지막 중단 사유만 한 번 집계했다. 앞 절의 영상 판정 보류 20건과는 서로 다른 시험이다.

| 마지막 중단 사유 | 단독 | 연동 | 합계 |
|---|---:|---:|---:|
| 경로·관절값·끝점 검사 | 4 | 2 | 6 |
| 복귀 후 빈 받침 확인 중 상대 장비 중단 | 0 | 5 | 5 |
| 작업자 중지 요청 | 3 | 0 | 3 |
| 물체 이동 또는 가림 판정 | 2 | 0 | 2 |
| 투입 승인 전 상대 측 중단·제어 비활성 | 0 | 2 | 2 |
| 이송 확인 취소 또는 화면 표시 불일치 | 1 | 0 | 1 |
| 취급 라벨 판정 보류 | 0 | 1 | 1 |
| **합계** | **10** | **10** | **20** |

### 팔이 먼저 돌아와도 다음 투입이 늦어진 이유

시연에서 첫 상자를 선택하고 팔이 돌아오기까지 108.19초, 다음 투입을 준비하기까지 117.13초가 걸렸다. 세 번째 물체인 긴 원기둥에서는 각각 94.74초와 167.94초였다. **팔은 13.45초 빨리 돌아왔지만 다음 투입은 50.81초 늦어졌다.** 이때 받침 세 개가 모두 차 있었다.

완료한 연동 13건에서 전체 2,737.70초 중 1,283.66초(46.89%)를 빈 받침 확인에 썼다. 이 시간에는 다른 장비의 검사·회전·반출이 겹칠 수 있다. 다음 시험에서는 물체 ID와 받침 번호를 기준으로 세 장비의 시작·종료 시각을 함께 기록해야 어느 구간을 줄일 수 있을지 판단할 수 있다.

## 자료와 재현 범위

- [인식·파지 예제](../examples/pick_demo/README.md)는 합성 영상과 공개 모델 파일 네 개를 사용한다. 원본 시험 영상을 포함하지 않아 위 실물 표를 그대로 재계산할 수는 없다.
- [이송 미리보기](../inspection_demo/transfer_preview.py)는 이미 물체를 들었다고 가정하고 예시 위치를 계산한다. 실물 도달 가능성, 촬영 성공과 안착은 따로 확인해야 한다.
- [현장 시연](field_demo.md)은 영상과 운전 기록을 대조한 결과다. 원본 영상, 현장 좌표 파일, 개별 기기 식별 정보는 제외했다.

## 참고문헌

아래에는 설계와 구현 과정에서 참고한 공개 자료를 분야별로 묶었다. 표의 측정값과 운전 건수는 프로젝트에서 기록한 결과다.

### 로봇·통신·경로 계획

- AgileX Robotics. [nero_description.urdf](https://github.com/agilexrobotics/agx_arm_urdf/blob/680fa925cd00db7e2628563d2edc5540963045de/nero/urdf/nero_description.urdf). agx_arm_urdf, 2026.
- DISCOVER Robotics. [Environment Preparation](https://docs.discover-robotics.com/document/en/airbot-play/sdk/quickstart/environment.html#joint-limit-values). AIRBOT Play SDK, AIRBOT Documentation.
- DISCOVER Robotics. [AIRBOT Play Hardware](https://github.com/DISCOVER-Robotics/AIRBOT-Play-Hardware/releases/tag/%E7%A1%AC%E4%BB%B6%E9%A9%B1%E5%8A%A8%E5%BA%93v0.2.9). ver. 0.2.9.2, 2026. 1. 8.
- AgileX Robotics. [NERO User Manual](https://cdn.shopify.com/s/files/1/0551/0630/6141/files/NERO_USER_MANUAL_2732ff89-040d-4b89-9b02-a09019f21b18.pdf?v=1792486598#page=13). ver. 1.0.0, 2025. 12. 18.
- Linux Kernel Developers. [SocketCAN – Controller Area Network](https://docs.kernel.org/networking/can.html). Linux Kernel Documentation.
- S. Macenski et al. [Robot Operating System 2: Design, Architecture, and Uses in the Wild](https://arxiv.org/abs/2211.07752). Science Robotics, vol. 7, no. 66, eabm6074, 2022.
- C. Liechti. [pySerial API](https://pyserial.readthedocs.io/en/latest/pyserial_api.html). pySerial 3.5 Documentation, serial.Serial.
- MoveIt. [Move Group C++ Interface](https://moveit.picknik.ai/humble/doc/examples/move_group_interface/move_group_interface_tutorial.html). MoveIt 2 Documentation, ROS 2 Humble.
- I. A. Şucan, M. Moll, and L. E. Kavraki. [The Open Motion Planning Library](https://doi.org/10.1109/MRA.2012.2205651). IEEE Robotics & Automation Magazine, vol. 19, no. 4, pp. 72–82, 2012.

### 카메라·좌표 보정

- OpenCV. [Detection of ChArUco Boards](https://docs.opencv.org/4.x/df/d4a/tutorial_charuco_detection.html). OpenCV 4.x Tutorials.
- F. C. Park and B. J. Martin. [Robot Sensor Calibration: Solving AX = XB on the Euclidean Group](https://doi.org/10.1109/70.326576). IEEE Transactions on Robotics and Automation, vol. 10, no. 5, pp. 717–721, 1994.
- OpenCV. [Camera Calibration and 3D Reconstruction](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html). OpenCV 4.x, calibrateHandEye 및 좌표 투영.
- A. Grunnet-Jepsen et al. [Intel® RealSense™ Self-Calibration for D400 Series Depth Cameras](https://dev.realsenseai.com/download/9277/). Intel RealSense, rev. 2.7, §§ 2.1–2.3, Figs. 3, 7.
- RealSense. [Librealsense Post-Processing Filters](https://github.com/realsenseai/librealsense/blob/master/doc/post-processing-filters.md). RealSense SDK 2.0, librealsense.

### 영상 학습·시뮬레이션·적재

- Ultralytics. [Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26). Ultralytics Documentation, YOLO26n-seg.
- jinijn6734. [nero_detect_robot](https://github.com/jinijn6734/nero_detect_robot/tree/a709e96df359f2d330e0fe4868915cb5ff051102). YOLO26n-seg 형상 검출용 RGB 초기 가중치, 2026. 12. 14.
- J. Tobin et al. [Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World](https://arxiv.org/abs/1703.06907). Proc. IEEE/RSJ Int. Conf. on Intelligent Robots and Systems, pp. 23–30, 2017.
- A. Paszke et al. [PyTorch: An Imperative Style, High-Performance Deep Learning Library](https://proceedings.neurips.cc/paper_files/paper/2019/hash/bdbca288fee7f92f2bfa9f7012727740-Abstract.html). Advances in Neural Information Processing Systems, vol. 32, 2019.
- I. Loshchilov and F. Hutter. [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101). International Conference on Learning Representations, 2019.
- N. Koenig and A. Howard. [Design and Use Paradigms for Gazebo, an Open-Source Multi-Robot Simulator](https://doi.org/10.1109/IROS.2004.1389727). Proc. IEEE/RSJ Int. Conf. on Intelligent Robots and Systems, vol. 3, pp. 2149–2154, 2004.
- J. M. Huertas Arango, G. Pantoja-Benavides, S. Valero, and D. Álvarez-Martínez. [Approaches for the On-Line Three-Dimensional Knapsack Problem with Buffering and Repacking](https://doi.org/10.3390/math12203223). Mathematics, vol. 12, no. 20, 3223, 2024.
