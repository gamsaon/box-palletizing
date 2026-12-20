#!/usr/bin/env bash
# Only a fresh, interactive power-on may offer the separate, confirmed HOME procedure.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
dir=$(pwd -P)
field="$dir/run_field.sh"
driver=nero-review-drivers
moveit=nero-review-moveit
plot=nero-g2-plot
legacy_recorder=nero-grip-feedback
mode=on
console=false
operation=''
abort_start() {
    local action=기동
    if [[ $mode == disconnect || $mode == stop ]]; then action=종료; fi
    printf '%s 중단 · %s\n' "$action" "$*" >&2
    exit 1
}
case "${1:-}" in
    --help|-h)
        echo 'start_nero.sh [--check|--status|--stop] · CAN·G2 제어판·MoveIt·실시간 부하 그래프. 기본은 모터 순차 기동.'
        echo '터미널에서 NERO 0/7→7/7 및 G2 OFF→ON 완료 시 HOME 경로를 미리 봅니다.'
        echo 'RViz에서 경로와 상부 판 간섭을 확인하고 HOME을 직접 입력해야 재점검 후 이동합니다.'
        echo '이미 켜진 팔, G2 단독 재기동, 비터미널 실행 및 아래 옵션에서는 HOME을 요청하지 않습니다.'
        echo '그래프는 화면에만 표시하며 파지 기록 창은 시작하지 않습니다.'
        python3 -B -c 'from g2_effort import GripStop as G; print(f"카메라 집기 · {G.CAMERA_GAPS} / 수동 파지 · SDK 접촉 +{G.THRESHOLD:g} 초과 1회 · 유지 목표 +{G.HOLD_TARGET:g} · 개도 보정 최대 ±{G.TRIM_MM:g} mm")'
        echo '보정 한계나 접촉 상실 시 자동 재개하지 않습니다. 물체 지지와 실제 정지를 직접 확인하세요.'
        echo '--status 현재 모터 상태만 읽기 · --check 창 준비와 점검만 · --stop 모터 OFF 확인 후 창과 드라이버 종료'
        echo '--connect-gui 통합 모니터 전용 · CAN과 MoveIt 준비 후 빈손 승인 시 G2 3.1 → 71 mm 1회 · HOME 자동 요청 없음'
        echo '--console-prepare / --console-connect 통합 제어창 전용 · 별도 창 없는 준비 / 승인 후 기동 및 빈손 개폐'
        echo '--console-auto-on / --console-home-stroke 단독 운전 전용 · 현재 개도 유지 기동 / 같은 연결에서 HOME 정지 후 빈손 개폐'
        echo '--console-disconnect 통합 제어창 전용 · G2 → NERO 비활성 확인 후 MoveIt과 드라이버 종료'
        echo '--console-arm-on / --console-arm-off / --console-g2-on / --console-g2-off / --console-g2-recover'
        echo '--console-g2-open / --console-g2-grip 통합 제어창에서 각각 1회 승인'
        echo '상부 판과 작업 반경은 현장에서 먼저 확인하세요. --stop은 모터를 끄지 않습니다.'
        exit 0 ;;
    --check) mode=check ;;
    --console-prepare|--console-connect|--console-auto-on|--console-home-stroke|--console-disconnect|--console-arm-on|--console-arm-off|--console-g2-on|--console-g2-off|--console-g2-recover|--console-g2-open|--console-g2-grip)
        [[ ! -t 0 && ! -t 1 ]] || abort_start '통합 제어창에서 요청하세요.'
        console=true
        case "$1" in
            --console-prepare) mode=prepare ;;
            --console-connect) mode=connect ;;
            --console-auto-on) mode=connect; operation=auto-on ;;
            --console-disconnect) mode=disconnect ;;
            *) mode=single; operation=${1#--console-} ;;
        esac ;;
    --connect-gui)
        [[ ! -t 0 && ! -t 1 ]] || abort_start '통합 모니터에서 로봇 연결을 누르세요.'
        mode=connect ;;
    --status) mode=status ;;
    --stop) mode=stop ;;
    '') ;;
    *) abort_start 'start_nero.sh [--check|--status|--stop]' ;;
esac
[[ $# -eq 0 || ( $# -eq 1 && $mode != on ) ]] || abort_start '인수를 확인하세요.'
[[ -n ${DISPLAY:-} && -d /tmp/.X11-unix ]] || abort_start '데스크톱 터미널에서 실행하세요.'
[[ -n ${XDG_RUNTIME_DIR:-} ]] || abort_start '사용자 로그인 세션이 필요합니다.'
exec 9>"$XDG_RUNTIME_DIR/nero_start.lock"
flock -n 9 || abort_start '이미 기동 점검 중입니다.'
trap 'echo "요청 중단 · 모터 상태를 현장에서 확인하세요." >&2; exit 130' INT TERM
export XAUTHORITY="${XAUTHORITY:-$HOME/.Xauthority}"
if [[ $mode == disconnect ]]; then
    echo '연결 종료 · 실행 중인 서비스와 모터 상태 확인 중'
elif [[ $mode == single ]]; then
    echo "통합 제어창 · $operation · 승인 전 장비 상태 점검"
elif [[ $operation == auto-on ]]; then
    echo '단독 운전 · CAN과 MoveIt 준비 후 승인하면 NERO와 G2를 기동하고 현재 개도를 유지합니다.'
elif [[ $mode == connect ]]; then
    echo 'CAN 연결 · MoveIt 준비 후 승인하면 빈 G2만 한 번 닫고 엽니다. 팔 경로 요청 없음.'
else
    echo '상부 판 주의 · 실제 간섭과 작업 반경을 먼저 확인하세요. G2는 현재 개도를 유지합니다.'
fi
if [[ $mode == check || $mode == prepare ]]; then echo '점검 전용 · 모터 기동 요청 없음'; fi
active() {
    if [[ $mode != disconnect ]]; then
        systemctl --user is-active --quiet "$1.service"
        return
    fi
    # A missing session bus must not be mistaken for a successful stop.
    local status
    status=$(systemctl --user show -p ActiveState --value "$1.service") ||
        abort_start "$1 서비스 상태 확인 실패"
    case "$status" in
        active) return 0 ;;
        inactive) return 1 ;;
        *) abort_start "$1 서비스 상태 확인 필요 · $status" ;;
    esac
}
panel() { docker exec nero-field-nero-g2 python3 -B "$dir/power_on.py" "$1"; }
confirm_connection() {
    local request reply
    request="NERO_CONNECT $1 $(python3 -B -c 'import secrets; print(secrets.token_hex(16))')" ||
        abort_start '연결 승인 준비 실패'
    printf '%s\n' "$request"
    IFS= read -r reply && [[ $reply == "$request" ]] || abort_start '승인 취소 · 장비 요청 없음'
}
find_adapters() {
    local path
    arm=''
    jaw=''
    for path in /sys/class/net/can*; do
        [[ -r $path/device/../serial ]] || continue
        case "$(<"$path/device/../serial")" in
            SET_NERO_CAN_USB_SERIAL) arm=${path##*/} ;;
            SET_G2_CAN_USB_SERIAL) jaw=${path##*/} ;;
        esac
    done
    [[ -n $arm && -n $jaw ]] || abort_start '등록한 NERO·G2 USB 어댑터를 찾지 못했습니다.'
}
check_driver_args() {
    local args=(nero-g2 "$arm" "$jaw")
    if [[ $console == true ]]; then args+=(--headless); fi
    docker inspect --format '{{json .Config.Cmd}}' nero-field-nero-g2 |
        python3 -B -c 'import json,sys; args=sys.argv[1:]; sys.exit(json.load(sys.stdin)[-len(args):] != args)' "${args[@]}" ||
        abort_start '기존 드라이버와 CAN 배선 또는 실행 모드가 다릅니다. 기존 제어창에서 장비 상태와 모터 OFF를 확인한 뒤 전환하세요.'
}
no_other_controller() {
    local running
    running=$(docker ps --format '{{.Names}}') || abort_start '제어 프로그램 확인 실패'
    if grep -Eq '^nero-field-(driver|g2|nero-g2|nero-g2-moveit|motion)$' <<< "$running"; then
        abort_start '다른 제어 프로그램이 실행 중입니다.'
    fi
}
check_idle_g2() {
    if active "$driver"; then abort_start '기동된 드라이버가 있어 CAN 재설정 보류'; fi
    no_other_controller
    /home/operator/environments/python/nero/bin/python -B - "$jaw" <<'PY'
import sys
import can
with can.Bus(interface='socketcan', channel=sys.argv[1], ignore_config=True) as bus:
    if bus.recv(.35) is not None:
        sys.exit('G2 CAN에 통신이 있습니다. 사용 중인 어댑터 재설정 보류')
PY
}
reset_idle_g2() {
    # Do not reset an arm or an in-use adapter. Revalidate the serial inside
    # the same network namespace immediately before the single link restart.
    check_idle_g2
    echo "G2 $jaw CAN 경고 · 이 어댑터 한 개만 1 Mbit/s로 다시 연결할 수 있습니다."
    confirm_connection reset
    check_idle_g2
    docker run --rm --network host --user 0:0 --cap-drop=ALL --cap-add=NET_ADMIN --read-only \
        --entrypoint /bin/bash nero-inspection-field:humble -ec '
        dev=$1
        [[ $2 == reset-g2 && $(cat "/sys/class/net/$dev/device/../serial") == SET_G2_CAN_USB_SERIAL ]]
        ip -details link show "$dev" | grep -Eq "can state (ERROR-WARNING|ERROR-PASSIVE|BUS-OFF)"
        ip link set "$dev" down
        ip link set "$dev" type can bitrate 1000000
        ip link set "$dev" up' can "$jaw" reset-g2 ||
        abort_start "$jaw CAN 재설정 실패 · 실제 전원과 배선을 확인하세요."
    ip -details link show "$jaw" | grep -q 'can state ERROR-ACTIVE' ||
        abort_start "$jaw CAN 경고 지속 · 자동 재시도 없음"
}
if [[ $mode == status ]]; then
    active "$driver" || abort_start '통합 드라이버가 없습니다. 모터 상태 미확인.'
    panel status
    exit
fi
# The integrated console can close one owned session. It must never start a
# service, reconfigure CAN, install a pending binary or send a motion command.
disconnect_inventory() {
    local running name unit stamp
    running=$(docker ps --format '{{.Names}}') || abort_start '제어 프로그램 확인 실패'
    if grep -Eq '^nero-field-(driver|g2|nero-g2-moveit|motion)$' <<< "$running"; then
        abort_start '다른 제어 또는 동작 진행 중'
    fi
    for name in nero-g2 moveit; do
        unit=$moveit
        if [[ $name == nero-g2 ]]; then unit=$driver; fi
        stamp=''
        if active "$unit"; then
            grep -qx "nero-field-$name" <<< "$running" || abort_start "$name 컨테이너 미확인"
            stamp=$(docker inspect --format '{{.Id}}/{{.State.StartedAt}}' "nero-field-$name") ||
                abort_start "$name 세션 미확인"
            [[ -n $stamp ]] || abort_start "$name 세션 정보 없음"
        elif grep -qx "nero-field-$name" <<< "$running"; then
            abort_start "별도로 실행된 $name 확인 필요"
        fi
        if [[ $name == nero-g2 ]]; then live_driver=$stamp; else live_scene=$stamp; fi
    done
}
same_disconnect_session() {
    disconnect_inventory
    [[ $live_driver == "$expected_driver" && $live_scene == "$expected_scene" ]] ||
        abort_start '종료 중 드라이버 또는 MoveIt 세션 변경'
}
# A silent adapter does not establish motor OFF. Use both registered RX
# counters only to veto the operator's separate *physical power off* path.
can_snapshot() {
    local dev n idx
    find_adapters
    for dev in "$arm" "$jaw"; do
        read -r n < "/sys/class/net/$dev/statistics/rx_packets" || return 1
        read -r idx < "/sys/class/net/$dev/ifindex" || return 1
        [[ $n =~ ^[0-9]+$ && $idx =~ ^[0-9]+$ ]] || return 1
        printf '%s/%s/%s ' "$dev" "$idx" "$n"
    done
}
disconnect_state() {
    local report rc=0
    report=$(panel status) || rc=$?
    echo "$report"
    case "$rc/$report" in
        '0/OK NERO 0/7 · G2 OFF · 개도 '*) state=off ;;
        '0/OK NERO 7/7 · G2 OFF · 개도 '*) state=arm ;;
        '0/OK NERO 7/7 · G2 ON · 개도 '*) state=both ;;
        '1/BLOCK G2 오류 · 모터 상태 점검 필요 · G2 제어판에서 모터 상태 확인 필요'|\
        '1/BLOCK G2 제어 OFF · 모터 ON · G2 제어판에서 모터 상태 확인 필요') state=recover ;;
        '3/WAIT 초기 피드백 대기'|'1/BLOCK NERO 관절 피드백 없음') state=silent ;;
        *) abort_start "종료 상태 미확인 · $report" ;;
    esac
}
check_silence() {
    disconnect_state
    [[ $state == silent && $(can_snapshot) == "$quiet_snapshot" ]] ||
        abort_start 'CAN 수신 또는 모터 상태 변경 · 종료 보류'
}
disable_once() {
    local reply
    same_disconnect_session
    reply=$(docker exec -i nero-field-nero-g2 python3 -B "$dir/power_on.py" "$1") ||
        abort_start "$1 · $reply · 재시도 없음"
    [[ $reply == "$2" ]] || abort_start "$1 응답 미확인 · $reply"
    echo "$reply"
    disconnect_state
}
prepare_disconnect() {
    local previous
    find_adapters
    check_driver_args
    disconnect_state
    previous=$state
    if [[ $state == silent ]]; then
        quiet_snapshot=$(can_snapshot) || abort_start '두 CAN 수신 상태 확인 필요'
        sleep .6
        check_silence
        confirm_connection disconnected-power-off
        same_disconnect_session
        check_silence
        echo '사용자가 양쪽 실물 전원 차단 확인 · 모터 피드백 미확인 · 프로그램만 종료'
        return
    fi
    if [[ $state != off ]]; then
        [[ -n $expected_scene ]] || abort_start 'MoveIt 세션 미확인 · 모터 전환 보류'
        confirm_connection disconnect
        same_disconnect_session
        disconnect_state
        [[ $state == "$previous" ]] || abort_start '승인 중 모터 상태 변경'
        # The panel enforces rest, empty grasp, controller ownership and
        # scene checks independently on each operation. No close/open cycle.
        if [[ $state == both || $state == recover ]]; then
            local op=g2-off
            if [[ $state == recover ]]; then op=g2-recover; fi
            disable_once "$op" 'OK G2 제어 OFF · 모터 OFF · 기동 및 개폐 없음'
            [[ $state == arm || ( $previous == recover && $state == off ) ]] ||
                abort_start 'G2 모터 OFF 또는 팔 상태 미확인'
        fi
        if [[ $state == arm ]]; then
            disable_once arm-off 'OK NERO 0/7 · G2 OFF · 새 피드백 확인'
        fi
    fi
    [[ $state == off ]] || abort_start 'NERO·G2 모터 OFF 미확인'
}
if [[ $mode == disconnect ]]; then
    disconnect_inventory
    expected_driver=$live_driver
    expected_scene=$live_scene
    quiet_snapshot=''
    check_owner() {
        [[ $(systemctl --user show -p WorkingDirectory --value "$1.service") == "$dir" ]] ||
            abort_start "$1 실행 위치가 달라 종료 보류"
    }
    for unit in "$driver" "$moveit"; do
        if active "$unit"; then check_owner "$unit"; fi
    done
    if [[ -n $expected_driver ]]; then
        prepare_disconnect
    else
        echo '통합 드라이버 없음 · 모터 상태 미확인'
    fi
    for unit in "$legacy_recorder" "$plot" "$moveit" "$driver"; do
        if ! active "$unit"; then continue; fi
        same_disconnect_session
        check_owner "$unit"
        if [[ -n $expected_driver && ( $unit == "$moveit" || $unit == "$driver" ) ]]; then
            if [[ -n $quiet_snapshot ]]; then
                check_silence
            else
                disconnect_state
                [[ $state == off ]] || abort_start '모터 상태 변경 · 드라이버 유지'
            fi
        fi
        systemctl --user stop "$unit.service" || abort_start "$unit 종료 실패"
        if active "$unit"; then abort_start "$unit 종료 미확인"; fi
        if [[ $unit == "$moveit" ]]; then expected_scene=''; fi
        if [[ $unit == "$driver" ]]; then expected_driver=''; fi
    done
    same_disconnect_session
    [[ -z $live_driver && -z $live_scene ]] || abort_start '종료되지 않은 서비스 확인 필요'
    echo 'OK DISCONNECTED'
    exit 0
fi
if [[ $mode == stop ]]; then
    # Do not withdraw control from enabled motors or assume that no reply means OFF.
    require_off() {
        local report
        report=$(panel status) || abort_start "비활성 상태 미확인 · $report"
        echo "$report"
        [[ $report == 'OK NERO 0/7 · G2 OFF · 개도 '* ]] ||
            abort_start '장비 절차에 따라 NERO 7축과 G2를 먼저 비활성화하세요. 창을 유지합니다.'
    }
    if active "$driver"; then
        require_off
    else
        echo '통합 드라이버 없음 · 모터 상태 미확인. 남은 표시 창만 정리합니다.'
    fi
    for unit in "$legacy_recorder" "$plot" "$moveit"; do
        if active "$unit"; then systemctl --user stop "$unit.service"; fi
    done
    if active "$driver"; then
        require_off
        systemctl --user stop "$driver.service"
    fi
    echo '통합 실행 창 종료 · 모터 기동 또는 이동 요청 없음'
    exit 0
fi
start_window() {
    local name=$1
    shift
    if active "$name"; then return; fi
    systemd-run --user --collect --quiet --unit="$name" --working-directory="$dir" \
        --property=KillSignal=SIGINT --property=TimeoutStopSec=25s \
        --setenv=DISPLAY --setenv=XAUTHORITY "$field" "$@"
}
find_adapters
printf 'NERO %s · G2 %s\n' "$arm" "$jaw"
if [[ $mode == connect || $mode == prepare ]]; then
    # Preserve the old scene if an already-up adapter cannot pass startup.
    # A DOWN adapter may still be configured by the normal offline path below.
    for dev in "$arm" "$jaw"; do
        if ip -brief link show "$dev" | grep -qw UP; then
            ip -details link show "$dev" | grep -qw 'bitrate 1000000' || abort_start "$dev 1 Mbit/s 확인 필요"
            if ! ip -details link show "$dev" | grep -q 'can state ERROR-ACTIVE'; then
                [[ $dev == "$jaw" ]] || abort_start "$dev NERO CAN 오류 · 기존 장면 유지"
                reset_idle_g2
            fi
        fi
    done
fi
if active "$driver"; then
    # A staged build must never replace a live session's executable or
    # prevent that session's normal shutdown checks.
    if [[ -e build/gripper_node_next && $operation != g2-off && $operation != arm-off &&
          $operation != g2-recover && $operation != g2-open ]]; then
        abort_start '새 G2 드라이버 적용 대기 · 기존 드라이버 동작 중. 모터 OFF 확인과 연결 종료 후 다시 준비하세요.'
    fi
    check_driver_args
else
    [[ $mode != single ]] || abort_start '통합 제어창에서 연결 준비부터 진행하세요.'
    if active "$moveit"; then
        [[ $mode == connect || $mode == prepare ]] || abort_start '기존 MoveIt의 드라이버 연결을 먼저 확인하세요.'
        # The user can close this project's orphaned MoveIt only. Never call
        # --stop here, as it can also terminate the hardware driver.
        no_other_controller
        previous=$(docker inspect --format '{{.Id}}/{{.State.StartedAt}}' nero-field-moveit)
        [[ -n $previous ]] || abort_start '기존 MoveIt 세션 확인 필요'
        confirm_connection cleanup
        no_other_controller
        if active "$driver" || ! active "$moveit" ||
            [[ $(docker inspect --format '{{.Id}}/{{.State.StartedAt}}' nero-field-moveit) != "$previous" ]]; then
            abort_start '기존 연결 변경 · 종료 요청 없음'
        fi
        systemctl --user stop "$moveit.service"
    fi
    existing=$(docker ps --format '{{.Names}}')
    if grep -Eq '^nero-field-(driver|g2|nero-g2|nero-g2-moveit|moveit|motion)$' <<< "$existing"; then
        abort_start '별도 제어 프로그램이 실행 중입니다.'
    fi
    # Only configure a DOWN adapter after verifying its serial in the network namespace.
    docker run --rm --network host --user 0:0 --cap-drop=ALL --cap-add=NET_ADMIN --read-only \
        --entrypoint /bin/bash nero-inspection-field:humble -ec '
        for dev in "$1" "$2"; do
            serial=SET_NERO_CAN_USB_SERIAL
            if [[ $dev == "$2" ]]; then serial=SET_G2_CAN_USB_SERIAL; fi
            [[ $(cat "/sys/class/net/$dev/device/../serial") == "$serial" ]]
            if ! ip -brief link show "$dev" | grep -qw UP; then
                ip link set "$dev" type can bitrate 1000000
                ip link set "$dev" up
            fi
        done' can "$arm" "$jaw"
fi
for dev in "$arm" "$jaw"; do
    ip -brief link show "$dev" | grep -qw UP || abort_start "$dev 연결 끊김"
    ip -details link show "$dev" | grep -qw 'bitrate 1000000' || abort_start "$dev 1 Mbit/s 확인 필요"
    ip -details link show "$dev" | grep -q 'can state ERROR-ACTIVE' || abort_start "$dev CAN 상태 확인 필요"
done
if ! active "$driver"; then
    [[ $operation != home-stroke ]] || abort_start '단독 운전 드라이버 종료 · 자동 재기동 없음'
    /home/operator/environments/python/nero/bin/python -B - "$arm" "$jaw" <<'PY'
import sys, time
import can
from g2_can_bridge import verify_g2
with can.Bus(interface='socketcan', channel=sys.argv[1], ignore_config=True) as bus:
    ids = {0x2a1, 0x2a5, 0x2a6, 0x2a7, 0x2a9, *range(0x261,0x268)}
    end = time.monotonic()+.5
    while time.monotonic()<end:
        m = bus.recv(.04)
        if m and m.is_rx and not m.is_extended_id and len(m.data)==8:
            if 0x261<=m.arbitration_id<=0x267 and m.data[5] & 0x40:
                sys.exit('이미 활성화된 NERO 모터가 있습니다. 제어 상태를 확인하세요.')
            ids.discard(m.arbitration_id)
    if ids:
        sys.exit('NERO 7축 피드백 불완전 · 전원과 CAN 확인 필요')
with can.Bus(interface='socketcan', channel=sys.argv[2], ignore_config=True) as bus:
    if bus.recv(.35) is not None:
        sys.exit('G2 CAN이 이미 사용 중입니다. 다른 제어기를 확인하세요.')
    verify_g2(bus, 7, 0x707)
PY
    if [[ -e build/gripper_node_next ]]; then
        no_other_controller
        if active "$driver" || [[ ! -f build/gripper_node_next || ! -x build/gripper_node_next ||
                                  -L build/gripper_node_next || ! -O build/gripper_node_next ]]; then
            abort_start '기존 드라이버 또는 대기 중인 G2 실행 파일 확인 필요'
        fi
        python3 -B -c 'import os; os.replace("build/gripper_node_next", "build/gripper_node")'
        echo 'G2 새 드라이버 적용 · 다음 단계에서 실행 파일과 장비 상태를 점검합니다.'
    fi
    if [[ $console == true ]]; then
        start_window "$driver" nero-g2 "$arm" "$jaw" --headless
    else
        start_window "$driver" nero-g2 "$arm" "$jaw"
    fi
fi
if [[ $console == false ]]; then start_window "$plot" g2-plot; fi
# Only wait for startup discovery. A rejected check aborts this invocation.
panel_report=''
home_session=''
driver_session() {
    docker inspect --format '{{.Id}}/{{.State.StartedAt}}' nero-field-nero-g2
}
remember_session() {
    session=$(driver_session)
    scene_session=''
    if [[ $operation != g2-recover ]]; then
        scene_session=$(docker inspect --format '{{.Id}}/{{.State.StartedAt}}' nero-field-moveit)
        [[ -n $scene_session ]] || abort_start 'MoveIt 세션 확인 필요'
    fi
    [[ -n $session ]] || abort_start '기동 세션 확인 필요'
}
same_session() {
    if [[ $console == false ]]; then active "$plot" || abort_start '부하 그래프 종료'; fi
    active "$driver" && [[ $(driver_session) == "$session" ]] ||
        abort_start '통합 드라이버 변경 · 다시 점검하세요.'
    if [[ $operation != g2-recover ]]; then
        active "$moveit" &&
            [[ $(docker inspect --format '{{.Id}}/{{.State.StartedAt}}' nero-field-moveit) == "$scene_session" ]] ||
            abort_start 'MoveIt 변경 · 다시 점검하세요.'
    fi
    local running
    running=$(docker ps --format '{{.Names}}') || abort_start '동작 실행 여부 미확인'
    if grep -qx 'nero-field-motion' <<< "$running"; then abort_start '다른 동작 진행 중'; fi
}
auto_session_id() {
    # Bind the two short-lived requests to the original containers and start
    # times. This identifier does not replace either one-shot approval.
    python3 -B -c 'import hashlib, sys; print(hashlib.sha256(b"\0".join(s.encode() for s in sys.argv[1:])).hexdigest())' \
        "$session" "$scene_session"
}
run_stroke() {
    local result report
    echo 'G2 빈손 점검 중 · 3.1 mm 닫힘 확인 후 71 mm 열기 · 팔 경로 요청 없음'
    result=$(docker exec -i nero-field-nero-g2 python3 -B "$dir/power_on.py" "$1") ||
        abort_start "G2 개폐 중단 · $result"
    [[ $result =~ ^OK\ G2\ 닫힘\ [0-9]+\.[0-9]+\ mm\ ·\ 열림\ [0-9]+\.[0-9]+\ mm$ ]] ||
        abort_start "개폐 결과 미확인 · $result"
    echo "$result"
    same_session
    report=$(panel status) || abort_start "최종 연결 상태 미확인 · $report"
    [[ $report == 'OK NERO 7/7 · G2 ON · 개도 '* ]] || abort_start "모터 상태 확인 필요 · $report"
    echo "$report"
}
wait_panel() {
    local until_time=$((SECONDS+18)) status answer
    while (( SECONDS < until_time )); do
        active "$driver" || abort_start "패널 종료 · journalctl --user -u $driver -n 15"
        if [[ $1 == check ]]; then active "$moveit" || abort_start "MoveIt 종료 · journalctl --user -u $moveit -n 15"; fi
        if docker inspect --format '{{.State.Running}}' nero-field-nero-g2 2>/dev/null | grep -qx true; then
            if answer=$(panel "$1"); then
                panel_report=$answer
                echo "$answer"
                return
            else
                status=$?
                if [[ $status != 3 ]]; then
                    echo "$answer" >&2
                    abort_start '상태 확인 후 같은 명령을 다시 실행하세요. 자동 재기동 없음.'
                fi
                # Only MoveIt discovery may take time after a valid status reply.
                if [[ $answer != 'WAIT MoveIt '* ]]; then home_session=''; fi
            fi
        else
            home_session=''
        fi
        sleep .3
    done
    abort_start '실측 피드백 또는 MoveIt 연결 시간 초과'
}
if [[ $mode != single ]]; then wait_panel status; fi
if [[ $mode == on && -t 0 && -t 1 && $panel_report == 'OK NERO 0/7 · G2 OFF · 개도 '* ]]; then
    home_session=$(driver_session) || abort_start '기동 중 드라이버 연결 변경'
fi
# A binary replaced by build-g2 does not update the running process.
docker exec nero-field-nero-g2 /bin/bash -c '
    for proc in /proc/[0-9]*; do
        if [[ -r $proc/comm && $(<"$proc/comm") == gripper_node ]]; then
            exec cmp -s "$proc/exe" "$1"
        fi
    done
    exit 1' verify "$dir/build/gripper_node" ||
    abort_start '실행 중인 G2 드라이버와 새 빌드가 일치하는지 확인할 수 없습니다. 모터 OFF 확인 후 ./start_nero.sh --stop 으로 종료하고 다시 점검하세요.'
if [[ $mode == single ]]; then
    remember_session
    same_session
    if [[ $operation == home-stroke ]]; then
        [[ ${NERO_AUTO_SESSION:-} =~ ^[0-9a-f]{64}$ && $NERO_AUTO_SESSION == "$(auto_session_id)" ]] ||
            abort_start '단독 운전의 드라이버 또는 MoveIt 연결이 달라 HOME 개폐를 보류합니다.'
    fi
    # Recovery intentionally admits an inactive G2 whose motor reports ON.
    # Its existing panel checks the mismatch and rest before requesting OFF.
    if [[ $operation != g2-recover ]]; then
        if ! checked=$(panel check); then
            # Only the intentional open action may ask about a stopped,
            # unlifted failed pick. A new approval is still mandatory.
            [[ $operation == g2-open && $checked == 'BLOCK MoveIt 현재 자세 검사 실패' ]] ||
                abort_start "모터 점검 실패 · $checked"
            checked=$(panel check-release) || abort_start "파지 복구 개방 보류 · $checked"
            operation=g2-release
        fi
        echo "$checked"
        case "$operation/$checked" in
            'arm-on/OK 점검만 완료 · NERO 0/7, G2 OFF'|\
            'arm-off/OK 점검만 완료 · NERO 7/7, G2 OFF'|\
            'g2-on/OK 점검만 완료 · NERO 7/7, G2 OFF'|\
            'g2-off/OK 점검만 완료 · NERO 7/7, G2 ON'|\
            'g2-open/OK 점검만 완료 · NERO 7/7, G2 ON'|\
            'home-stroke/OK 점검만 완료 · NERO 7/7, G2 ON'|\
            'g2-release/OK 복구 개방 점검 완료'|\
            'g2-grip/OK 점검만 완료 · NERO 7/7, G2 ON') ;;
            *) abort_start 'NERO → G2 순서로 기동하고, 종료할 때는 G2 → NERO 순서로 진행하세요.' ;;
        esac
    fi
    confirm_connection "$operation"
    same_session
    if [[ $operation == home-stroke ]]; then
        report=$(panel check) || abort_start "HOME 개폐 전 점검 실패 · $report"
        [[ $report == "$checked" ]] || abort_start '승인 중 모터 상태 변경 · 개폐 보류'
        same_session
        run_stroke home-stroke
        same_session
        echo 'OK HOME STROKE'
        exit 0
    fi
    result=$(docker exec -i nero-field-nero-g2 python3 -B "$dir/power_on.py" "$operation") ||
        abort_start "$operation · $result · 이전 요청 자동 재개 없음"
    [[ $result == 'OK '* ]] || abort_start "응답 미확인 · $result"
    echo "$result"
    exit 0
fi
python3 -B -c 'from g2_effort import GripStop as G; print(f"G2 개도 {G.MIN_EXCLUSIVE_MM:g} mm 초과 {G.OPEN_MM:g} mm 이하 · 카메라 집기 · {G.CAMERA_GAPS} · 수동 파지 SDK 접촉 +{G.THRESHOLD:g} 초과 1회 · 부하 목표 +{G.HOLD_TARGET:g} · 개도 보정 최대 ±{G.TRIM_MM:g} mm")'
if [[ $console == true ]]; then
    echo 'MoveIt 준비 · 작업대와 현재 관절 자세 검사 중'
    start_window "$moveit" moveit
else
    if [[ $mode == connect ]]; then echo 'MoveIt과 RViz 준비 · 작업대와 현재 관절 자세 검사 중'; fi
    start_window "$moveit" moveit --rviz
fi
wait_panel check
if [[ $mode == connect ]]; then
    # A new explicit empty-jaw approval is needed even when already enabled.
    case "$panel_report" in
        'OK 점검만 완료 · NERO 7/7, G2 ON') need_power=false ;;
        'OK 점검만 완료 · NERO 0/7, G2 OFF'|'OK 점검만 완료 · NERO 7/7, G2 OFF') need_power=true ;;
        *) abort_start "기동 점검 결과 미확인 · $panel_report" ;;
    esac
    checked=$panel_report
    remember_session
    if [[ $operation == auto-on ]]; then
        same_session
        confirm_connection auto-on
    else
        confirm_connection cycle
    fi
    same_session
    panel_report=$(panel check) || abort_start "기동 전 점검 실패 · $panel_report"
    [[ $panel_report == "$checked" ]] || abort_start '승인 중 모터 상태 변경 · 다시 점검하세요.'
    if [[ $need_power == true ]]; then
        if [[ $operation == auto-on ]]; then same_session; fi
        echo '실물 모터 기동 요청 · NERO와 G2 상태 확인 중'
        if [[ $operation == auto-on ]]; then
            # Keep the approval pipe open while waiting for the NERO status
            # timer to resume. A cancelled request must not later enable G2.
            result=$(docker exec -i nero-field-nero-g2 python3 -B "$dir/power_on.py" console-on) ||
                abort_start "$result · 기동 상태에서 NERO와 G2를 확인하세요."
        else
            result=$(panel on) || abort_start "$result · 일부 모터가 켜졌을 수 있습니다. 현장 확인 필요"
        fi
        echo "$result"
    fi
    report=$(panel status) || abort_start "기동 상태 미확인 · $report"
    [[ $report == 'OK NERO 7/7 · G2 ON · 개도 '* ]] || abort_start "모터 상태 확인 필요 · $report"
    same_session
    if [[ $operation == auto-on ]]; then
        stamp=$(auto_session_id) || abort_start '단독 운전 연결 확인 실패'
        echo "$report"
        echo "OK AUTO ON $stamp"
    else
        run_stroke stroke
    fi
    exit 0
fi
if [[ $mode == on ]]; then
    active "$plot" && active "$moveit" && active "$driver" || abort_start '기동 창 상태를 확인하세요.'
    echo '실물 모터 기동 요청 · NERO 7축 확인 후 G2 현재 개도 유지'
    if ! result=$(panel on); then
        echo "$result" >&2
        abort_start '일부 모터가 켜졌을 수 있습니다. 현장 상태 확인 후 다시 실행하세요.'
    fi
    echo "$result"
    if [[ -t 0 && -t 1 && -n $home_session && $panel_report == 'OK 점검만 완료 · NERO 0/7, G2 OFF' &&
          $result == 'OK NERO 0/7→7/7 · G2 OFF→ON · 새 피드백 확인' ]]; then
        active "$plot" && active "$moveit" && active "$driver" &&
            [[ $(driver_session) == "$home_session" ]] || abort_start '기동 연결 변경 · HOME 요청 없음'
        echo 'HOME 경로 미리보기 · 상부 판과 작업 반경을 확인하고 HOME을 직접 입력해야 이동합니다.'
        "$field" home
    fi
fi
