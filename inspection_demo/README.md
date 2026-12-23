# 두 칸 이송과 받침 인계 모의시험

[인식 예제](../examples/pick_demo/README.md)의 Python 환경에서 저장소 최상위 폴더를 기준으로 실행한다. 아래 세 명령은 NumPy, SciPy, OpenCV, PyYAML을 사용한다. 카메라, ROS 2, MoveIt, 모델 가중치, 네트워크는 필요 없다.

```bash
python3 -B inspection_demo/local_transfer.py
python3 -B inspection_demo/test_local_transfer.py
python3 -B inspection_demo/test_transfer_preview.py
```

[local_transfer.py](local_transfer.py)는 첫 묶음에서 ④에 누운 H3 육각기둥, ②에 세운 B2 상자가 있다고 가정한다. 물체 ID와 규격이 두 칸 모두 확정되어야 시작한다. ④를 처리한 뒤 새 모의 관측에서 ④가 비고 ②의 정보가 유지되는지 확인한다. [pair_replay.py](../examples/pick_demo/pair_replay.py)는 합성 RGB-D 영상에서 물체를 식별하고 저장하는 과정을 따로 보여 준다.

| 순서 | 물체 ID | 투입 받침 | 회전 후 다음 받침 |
|---|---|---|---|
| ④ | `NERO_01_4` | `PLATE_1` | `PLATE_3` |
| ② | `NERO_01_2` | `PLATE_3` | `PLATE_2` |

[local_cycle.py](local_cycle.py)의 단계 중 투입 준비, 잡힘, 놓임, 다음 받침 비움에 해당하는 네 시점에 [pair_link.py](../pc_link/pair_link.py)로 응답을 대조한다. 한 프로세스에서 만든 가상 응답이며, 이전 응답을 재사용하거나 검사대 세션·받침 번호가 달라지면 중단한다. 중간의 이송과 촬영은 성공했다고 가정한다. 이 모의시험으로 실제 구동이나 장비 간 통신을 검증할 수 없다.

[local_route.py](local_route.py)는 육각기둥을 감싸는 직육면체를 90° 세우는 동안 가장 낮은 모서리가 기준면에 닿도록 중심 높이를 계산한다. 처음과 끝을 포함해 31개 자세를 계산하며, 높이는 가상 기준면에서 물체 중심까지의 거리다. H3의 시작 높이는 34.5 mm, 끝 높이는 45.0 mm이고 중간 표본의 최대는 약 56.7 mm다. 이 값에는 로봇 좌표, 손끝 높이, 역기구학, 장애물이나 충돌 여유가 포함되지 않는다.

[test_local_transfer.py](test_local_transfer.py)는 물체 변경, 미확정 상태, 오래된 응답과 잘못된 확인값, 회전 중 모서리 높이를 검사한다. [test_transfer_preview.py](test_transfer_preview.py)는 별도 미리보기에서 정지 시간과 안착 전 좌표를 검사한다. [test_supply_grid.py](test_supply_grid.py)는 별도 ROS 2·MoveIt 격리 환경용이다. 위 세 명령은 현장 실행기를 시작하지 않으며 [field_setup.example.yaml](field_setup.example.yaml)의 예시 설정을 사용한다.
