"""카메라 제어 노트북에서 한 이벤트씩 호출한다. 이 모듈은 USB와 ROS를 스스로 열지 않는다."""

from dataclasses import replace
import re

from object_data import ObjectData


# BenchConfig.h의 kPlateAtStation과 일치해야 한다. HOME 때 센서에 진입하는 팔은 2번.
INSPECTION_ORDER = ("PLATE_2", "PLATE_1", "PLATE_3")


def _request_id(raw: str) -> int:
    if not re.fullmatch(r"[1-9][0-9]{0,9}", raw) or int(raw) > 4294967295:
        raise ValueError("잘못된 USB 요청 번호")
    return int(raw)


class BenchTracker:
    """검사판의 물체와 원판 위치를 분리한다. 한 PC 프로세스에서 순서대로 사용한다."""

    def __init__(self):
        self.plates: dict[str, ObjectData] = {}
        self.incoming: ObjectData | None = None
        self.picked_ids: set[str] = set()
        self.robot_mode = False
        self.last_id = 0
        self.station: int | None = None
        self.index_seq: int | None = None
        self._sent: tuple[int, str] | None = None
        self._expected: str | None = None

    @property
    def stopped(self):
        return self.station is not None and not self._sent and not self._expected

    def _plate(self, offset: int) -> str | None:
        # 다음 검사판이 지금 투입점에, 직전 검사판이 지금 인계점에 있다.
        if self.stopped:
            return INSPECTION_ORDER[(self.station + offset) % 3]
        return None

    def _clear_poses(self, only: str | None = None):
        for plate, obj in self.plates.items():
            if only is None or only == plate:
                self.plates[plate] = replace(obj, pose=None)

    def lose_position(self):
        """정지·통신 장애 시 점유 기록은 남기고 좌표와 회전 기준을 무효화한다."""
        self._sent = self._expected = None
        self.station = self.index_seq = None
        self._clear_poses()

    def receive_nero(self, message: str | ObjectData) -> None:
        """NERO가 보낸 단일 ObjectData JSON을 적용한다. 장착 완료 메시지만 보내도 된다."""
        item = message if isinstance(message, ObjectData) else ObjectData.from_json(message)
        if item.id in self.picked_ids:
            raise ValueError("이미 Panda에 넘긴 ID")
        for old in self.plates.values():
            if item.id == old.id:
                if old == item:
                    return  # 동일 안착 메시지를 재수신
                raise ValueError("이미 검사대에 등록된 ID")
        if self.incoming:
            if self.incoming.id != item.id:
                raise ValueError("진행 중인 NERO 물체와 다른 ID")
            if self.incoming.type != "UNKNOWN" and self.incoming.type != item.type:
                raise ValueError("동일 물체의 규격 불일치")
            if item.location == "NERO" and self.incoming.height != item.height:
                raise ValueError("이송 중에는 직전 안착 높이를 유지하세요")
            if self.incoming.location == "NERO" and item.location == "TABLE":
                raise ValueError("이전 작업대 메시지")
        if item.location in ("TABLE", "NERO"):
            self.incoming = item
            return
        if item.location != self._plate(1):
            raise ValueError("정지한 투입점의 물리 검사판 번호와 불일치")
        if item.location in self.plates or item.pose is None:
            raise ValueError("빈 검사판과 실제 안착 pose가 필요합니다")
        self.plates[item.location] = item
        self.incoming = None

    def _require_current(self, after: int):
        # after는 촬영을 시작할 때 기록한 마지막 완료 명령 ID다.
        if not self.stopped or type(after) is not int or self.last_id != after:
            raise ValueError("회전 중이거나 이전 정지 시점의 데이터입니다")

    def observe(self, item: ObjectData, after: int) -> None:
        """검사 또는 인계 카메라의 정지 후 재관측. NERO 안착 메시지와 구별한다."""
        self._require_current(after)
        old = self.plates.get(item.location)
        if not old or old.id != item.id:
            raise ValueError("관측 물체 ID 또는 물리 판 번호 불일치")
        if old.type != "UNKNOWN" and old.type != item.type:
            raise ValueError("규격 불일치")
        if old.type != "UNKNOWN" and old.height != item.height:
            raise ValueError("수평 회전 전후 높이 변화 확인 필요")
        # 재관측 실패 시 pose=null 또는 label=UNKNOWN도 그대로 반영하여 인계를 막는다.
        self.plates[item.location] = item

    def confirm_pick(self, object_id: str, after: int, *, remove_unreadable: bool = False) -> ObjectData:
        """Panda가 집고 판이 비었음을 확인한 후에만 호출한다."""
        self._require_current(after)
        plate = self._plate(-1)
        item = self.plates.get(plate)
        expected = ["LABEL_UNKNOWN"] if remove_unreadable else []
        if not item or item.id != object_id or item.handoff_issues(plate, self.stopped) != expected:
            raise ValueError("인계 가능한 물체와 다릅니다")
        self.picked_ids.add(item.id)
        del self.plates[plate]
        return replace(item, location="PANDA", pose=None)

    def snapshot(self) -> dict:
        """같은 시점의 정지 상태·판 번호·물체를 함께 내보낸다."""
        exit_plate = self._plate(-1)
        item = self.plates.get(exit_plate)
        issues = (item.handoff_issues(exit_plate, self.stopped) if item else
                  ["EXIT_EMPTY"] if self.stopped else ["NOT_STOPPED"])
        return {
            "stopped": self.stopped, "station": self.station if self.stopped else None,
            "index_seq": self.index_seq, "last_id": self.last_id,
            "plate_at_entry": self._plate(1), "plate_at_inspection": self._plate(0),
            "plate_at_exit": exit_plate,
            "incoming": self.incoming.as_dict() if self.incoming else None,
            "objects": {p: obj.as_dict() for p, obj in self.plates.items()},
            "handoff_issues": issues, "can_plan": not issues,
        }

    def before_send(self, command: str) -> None:
        """USB로 보내기 직전에 호출. 명령 전송부터 ACK까지도 인계를 허용하지 않는다."""
        if command in ("STATUS", "WHERE"):
            return
        if command == "STOP":
            self.lose_position()
            return
        parts = command.split(",")
        if len(parts) != 2 or parts[0] not in ("HOME", "INDEX", "SPIN"):
            raise ValueError("Robot USB 명령 형식을 확인하세요")
        verb, raw = parts
        request = _request_id(raw)
        if not self.robot_mode:
            raise ValueError("BOOT,ROBOT 또는 Robot STATUS 확인 필요")
        if self._expected or self._sent or request <= self.last_id:
            raise ValueError("이전 동작의 완료 또는 새 요청 번호가 필요합니다")
        if verb != "HOME" and not self.stopped:
            raise ValueError("HOME 필요")
        if verb == "INDEX" and self._plate(-1) in self.plates:
            raise ValueError("인계점의 물체를 먼저 인계하세요")
        self._clear_poses(self._plate(0) if verb == "SPIN" else None)
        self._sent = (request, verb)

    def _ack(self, request: int, verb: str):
        if request <= self.last_id:
            return  # 이미 처리한 ACK
        if self._expected or (self._sent and self._sent != (request, verb)):
            raise ValueError("예상하지 않은 ACK")
        self._sent = None
        if verb == "HOME":
            expected = "HOME,0,0"
        elif self.stopped and verb == "INDEX":
            expected = f"INDEX,{(self.station + 1) % 3},{self.index_seq + 1}"
        elif self.stopped and verb == "SPIN":
            number = self._plate(0)[-1]
            expected = f"SPIN{number}_PULSES,{self.station},{self.index_seq}"
        else:
            raise ValueError("HOME 필요 또는 알 수 없는 동작")
        self._clear_poses(self._plate(0) if verb == "SPIN" else None)
        self.last_id = request
        self._expected = f"DONE,{request},{expected}"

    def on_board(self, line: str) -> None:
        """Robot 펌웨어의 USB 응답 한 줄. 미확정 위치는 STATUS만으로 복구하지 않는다."""
        try:
            self._read_frame(line.strip())
        except ValueError:
            self.lose_position()
            raise

    def _read_frame(self, line: str):
        parts = line.split(",")
        kind = parts[0]
        if kind == "BOOT" and len(parts) == 2:
            self.lose_position()
            self.last_id = 0
            self.robot_mode = parts[1] == "ROBOT"
        elif kind == "STATUS" and len(parts) in (8, 10):
            self.robot_mode = len(parts) == 10 and parts[8] == "ROBOT"
            if not self.robot_mode:
                self.lose_position()
                return
            board_id = int(parts[9])
            if (parts[1] in ("UNHOMED", "FAULT") or board_id != self.last_id
                    or (self.stopped and parts[1:4] != ["READY", str(self.station), str(self.index_seq)])):
                self.lose_position()
                self.last_id = board_id
        elif kind == "AT" and len(parts) == 2:
            if self.stopped and parts[1] != self._plate(0)[-1]:
                raise ValueError("WHERE와 검사판 순서 불일치")
        elif kind == "FAULT" and len(parts) == 5:
            request = int(parts[1])
            if request == 0 or request >= self.last_id:
                self.last_id = max(self.last_id, request)
                self.lose_position()
        elif kind == "STOPPED":
            self.lose_position()
        elif kind == "ERR" and len(parts) == 3:
            # 다른 요청을 거절한 ERR는 이미 접수된 명령의 ACK를 취소하지 않는다.
            if self._sent and int(parts[1]) in (0, self._sent[0]):
                self._sent = None
                if parts[2] in ("HOME_REQUIRED", "STALE_ID", "ID_CONFLICT", "MODE", "BUSY"):
                    self.lose_position()
        elif kind == "ACK" and len(parts) == 3:
            self._ack(_request_id(parts[1]), parts[2])
        elif kind == "DONE" and len(parts) == 5:
            request = _request_id(parts[1])
            if request < self.last_id or (request == self.last_id and not self._expected):
                return  # 완료 응답 재전송. STOP 뒤 옛 좌표를 되살리지 않는다.
            if line != self._expected:
                raise ValueError("ACK와 DONE의 요청 번호, 동작 또는 위치가 다릅니다")
            self.station, self.index_seq = int(parts[3]), int(parts[4])
            self._expected = None
        else:
            raise ValueError("Robot USB 응답 형식 오류")
