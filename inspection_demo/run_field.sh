#!/usr/bin/env bash
# One terminal per device/service. No hardware is exposed to the setup or test commands.
set -eo pipefail
dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
workspace=/home/operator/environments/docker/cobot_design/ps_ws
vendor=/home/operator/environments/ros/ros2_jazzy_ws/src/agx_arm_ros
archive=/home/operator/보관/development_environments/docker/ros2_ws
cell='/home/operator/development/projects/cobot_design/택배 적제'
image=nero-inspection-field:humble
mode=${1:-help}
shift || true
case "$mode" in
    help|-h|--help)
        echo 'run_field.sh setup | setup-shape | shape-camera | shape-center [--headless] [--frames N] | shape-hover [--shape B|C|H] [--preview|--preview-move|--grasp-target] | shape-grasp-plan [--help] | check | cad-origin | camera | camera-view | driver [CAN] | g2 CAN | nero-g2 NERO_CAN G2_CAN | g2-view [--live] | wrist-check CAN | wrist-plan CAN --stroke-mm N [--rviz] | perception | moveit [--rviz] | measure [--view] [--reference-mm X Y Z] [--reference-yaw-deg A] | hover [--execute] | transfer --execute | enable-arm | disable-arm | test'
        echo 'wrist-check CAN [--seconds N] [--query-g2 [--motor-id ID] [--feedback-id ID]]'
        echo 'build-g2 · 하드웨어 없이 통합용 G2 드라이버 빌드 및 검사'
        echo 'nero-g2-moveit NERO_CAN G2_CAN [--pickup-tips] · G2 실측 개도 + NERO 실물 MoveIt RViz와 G2 제어판'
        echo 'g2-sample --count N · 읽기 전용, 다음 G2 최종 명령 직후 부하 표본과 중앙값 출력'
        echo 'g2-plot · G2 부하와 팁 간격 실시간 그래프. ROS 수신 전용'
        echo 'grip-feedback · G2 상태 대조와 빈손·파지·이송 기록. ROS·CAN 수신 전용'
        echo 'test-grip-feedback · 물리 CAN이 없는 격리 환경에서 파지 기록 검사'
        echo 'g2-trial · 지름 63 mm 원기둥, NERO 수신 전용 + G2 수동 1회 측정'
        echo 'test-g2-trial · CAN이 없는 격리 환경에서 G2 시험 창 검사'
        echo 'test-power · 물리 CAN이 없는 격리 환경에서 NERO·G2 기동과 패널 검사'
        echo 'home · 현재 개도 유지, MoveIt 홈 경로 표시 후 HOME 입력으로 1회 실행'
        echo 'test-home · 물리 CAN이 없는 격리 환경에서 홈 경로·취소·실행 검사'
        echo '②·④ 수동 집기 전용 GUI는 rgbd_training/compare.sh live --hover --gui 를 사용합니다.'
        echo 'slot-camera-tf · field_setup.yaml에서 선택한 보정으로 공급 D435와 NERO 기준 좌표 연결'
        echo 'slot-pick A|B [--calibration JSON] [--execute [--grip-test]] · 연장 팁으로 선택한 자리의 물체 중심에 접근'
        echo 'side-entry A|B [--calibration JSON] [--panel] [--hover-only] · --hover-only는 현재 개도로 상공까지만 이동. 기본은 옆면까지 하강'
        echo 'g2, nero-g2, nero-g2-moveit 선택 옵션: --sdk-can VCAN --motor-id ID --feedback-id ID (G2 전용 CAN에서 이미 설정된 주소 사용)'
        echo 'side-entry station [--panel] · 빈 그리퍼로 검사대 중심 위 정렬. 기본 계획 전용, --panel은 검토 후 수동 실행'
        echo 'one-cycle A|B [--execute] · 기동·상태 확인, --execute는 현장에서 정지한 빈 받침과 작업 구역 확인 후 한 개만 이송'
        echo 'one-cycle object --panel [--ready|--hold-above] · 기본은 열린 팁 접근, --ready는 준비 자세 계획, --hold-above는 파지 후 검사대 상공 정지'
        echo 'test-cycle [--station] · 실물과 분리된 MoveIt 모의 시험. 기본은 한 개 이송, --station은 빈손 정렬'
        echo 'supply-camera · D435i 영상과 IMU. ②·④ 두 칸 미리보기 전용, 실물 제어와 별도 네임스페이스'
        echo 'supply-grid [--temporal] [--headless] [--frames N] · D435i ②·④ 배치와 물체 치수 표시 전용'
        echo 'supply-yolo [--headless] [--frames N] · D435i 컬러 단독, ②·④ 원본과 검출 윤곽, 무늬 유지'
        echo 'supply-capture · supply-camera 켠 뒤 ②·④ 자동 촬영. 저장한 작업부터 이어서 진행'
        echo 'supply-preview [--replay | --check] · ②·④ RGB-D 모양·면 시험, L 실시간, R 저장 사진, ←/→ 이동, G 규격 대조, F 면 표시, Q 종료'
        echo 'supply-train · 현재까지 모은 무늬 원본으로 RGB-D 시험 재학습. 면 학습은 검토한 표시만 사용'
        echo 'supply-depth · D435i 시간 필터·누적 깊이·점군·기울기. 2·4 칸 확대, T 누적/전체 깊이, A/D 회전, Q 종료'
        echo 'test-supply-grid [--observed] · 격리 MoveIt에서 ②·④ 접근과 하강만 계획. --observed는 관측 JSON 한 건을 표준 입력으로 읽음'
        exit ;;
    build-g2)
        mkdir -p "$dir/build"
        # Leave a live driver's binary intact for the normal OFF/stop checks.
        # A rebuild while an update is pending must replace that update too.
        output=gripper_node
        sessions=$(docker ps --format '{{.Names}}')
        if [[ -e "$dir/build/gripper_node_next" ]] ||
           grep -Eq '^nero-field-(g2|nero-g2|nero-g2-moveit)$' <<< "$sessions"; then
            output=gripper_node_next
            echo 'G2 드라이버 빌드 후 다음 신규 연결에 적용 · 기존 실행 유지'
        fi
        exec docker run --rm --init --network none --user "$(id -u):$(id -g)" \
            -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 -e "G2_OUTPUT=$output" \
            -v "$archive:/workspaces/ros2_ws:ro" -v "$dir/build:/output" \
            --entrypoint /bin/bash "$image" -ec '
                source /opt/ros/humble/setup.bash
                sdk=/workspaces/ros2_ws/vendor/airbot_hardware_sysroot/usr/lib/cmake/airbot_hardware
                cmake -S /workspaces/ros2_ws/src/airbot_gripper_control -B /tmp/g2 \
                    -Dairbot_hardware_DIR="$sdk" -DBUILD_TESTING=ON -DCMAKE_INSTALL_PREFIX=/tmp/install
                cmake --build /tmp/g2 -j2
                /tmp/g2/test_guard
                staged=$(mktemp /output/gripper_node.XXXXXX)
                install -m755 /tmp/g2/gripper_node "$staged"
                mv -fT "$staged" "/output/$G2_OUTPUT"
            ' ;;
    wrist-check)
        exec /home/operator/environments/python/nero/bin/python -B "$dir/wrist_can_check.py" "$@" ;;
    setup-shape)
        exec docker build -t nero-shape-center:humble - < "$dir/shape_center.Dockerfile" ;;
    supply-capture)
        if systemctl --user is-active --quiet nero-supply-capture; then
            echo 'D435i | RGB-D Capture 창이 이미 열려 있습니다.'
            exit 0
        fi
        source /opt/ros/jazzy/setup.bash
        export ROS_DOMAIN_ID=32 ROS_LOCALHOST_ONLY=0 PYTHONDONTWRITEBYTECODE=1
        export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
        export FASTRTPS_DEFAULT_PROFILES_FILE="$workspace/src/nero_g2_calibration/scripts/fastdds_udp.xml"
        unset ROS_AUTOMATIC_DISCOVERY_RANGE ROS_STATIC_PEERS
        exec /usr/bin/python3 -B -u "$dir/../rgbd_training/capture.py" ;;
    supply-preview)
        source /opt/ros/jazzy/setup.bash
        export ROS_DOMAIN_ID=32 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
        export FASTRTPS_DEFAULT_PROFILES_FILE="$workspace/src/nero_g2_calibration/scripts/fastdds_udp.xml"
        unset ROS_AUTOMATIC_DISCOVERY_RANGE ROS_STATIC_PEERS
        export YOLO_OFFLINE=true PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
        exec /home/operator/environments/python/yolo_env/bin/python -B -u "$dir/../rgbd_training/preview.py" "$@" ;;
    supply-train)
        # A new, isolated snapshot for each run. No changes to the field weights.
        train_root=$(cd -- "$dir/../rgbd_training" && pwd -P)
        py=/home/operator/environments/python/yolo_env/bin/python
        tag=paper_$(date +%Y%m%d_%H%M%S)
        dataset="$train_root/$tag"
        weights="$train_root/runs/$tag/weights/best.pt"
        work=$(mktemp -d)
        trap 'rm -rf -- "$work"' EXIT
        export YOLO_OFFLINE=true YOLO_CONFIG_DIR="$work/ultralytics" MPLCONFIGDIR="$work/mpl"
        export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
        unset PYTHONPATH PYTHONHOME
        cd "$train_root"
        "$py" -B -u prepare.py "$dataset"
        "$py" -B -u train.py "$dataset" --name "$tag"
        "$py" -B -u evaluate.py "$dataset" "$weights"
        "$py" -B -u surfaces.py "$dataset" "$weights"
        echo "검증 결과 폴더 $train_root/runs/$tag"
        exit 0 ;;
    shape-center|supply-grid|supply-depth|supply-yolo) image=nero-shape-center:humble; network=host ;;
    shape-hover|shape-camera|supply-camera)
        source /home/operator/environments/ros/ros2_jazzy_ws/nero_env.bash
        export ROS_DOMAIN_ID=32 ROS_LOCALHOST_ONLY=0 PYTHONDONTWRITEBYTECODE=1
        unset ROS_AUTOMATIC_DISCOVERY_RANGE ROS_STATIC_PEERS
        export FASTRTPS_DEFAULT_PROFILES_FILE="$workspace/src/nero_g2_calibration/scripts/fastdds_udp.xml"
        if [[ $mode == shape-camera || $mode == supply-camera ]]; then
            rs_share=/home/operator/environments/ros/realsense_ws/install
            source "$rs_share/realsense2_camera_msgs/share/realsense2_camera_msgs/local_setup.bash"
            source "$rs_share/realsense2_camera/share/realsense2_camera/local_setup.bash"
            source_config="$dir/field_setup.yaml"
            name=d435
            imu=()
            if [[ $mode == supply-camera ]]; then
                source_config="$dir/supply_d435i.yaml"
                name=d435i
                imu=(enable_accel:=true enable_gyro:=true unite_imu_method:=0)
            fi
            serial=$(python3 -c 'import sys,yaml; print(yaml.safe_load(open(sys.argv[1]))["camera_serial"])' "$source_config")
            exec ros2 launch realsense2_camera rs_launch.py camera_namespace:=nero_supply "camera_name:=$name" "${imu[@]}" \
                "serial_no:=_$serial" enable_color:=true enable_depth:=true enable_sync:=true \
                align_depth.enable:=true rgb_camera.color_profile:=640,480,15 depth_module.depth_profile:=640,480,15
        fi
        exec python3 -u "$dir/shape_hover.py" "$@" ;;
    setup)
        context=$(mktemp -d)
        trap 'rm -rf -- "$context"' EXIT
        sdk=/home/operator/environments/python/nero/lib/python3.12/site-packages
        mkdir "$context/python" "$context/vendor"
        cp -r "$sdk/pyAgxArm" "$sdk/can" /usr/lib/python3/dist-packages/{wrapt,typing_extensions.py,packaging} "$context/python/"
        find "$context/python" -type d -name __pycache__ -prune -exec rm -r -- {} +
        find "$context/python" -name '*.so' -delete
        cp -r "$vendor/src/agx_arm_msgs" "$vendor/src/agx_arm_ctrl" "$context/vendor/"
        git -c advice.detachedHead=false clone --quiet --depth 1 --branch 0.2.0 \
            https://github.com/PickNikRobotics/topic_based_ros2_control.git "$context/vendor/topic_based_ros2_control"
        [[ $(git -C "$context/vendor/topic_based_ros2_control" rev-parse HEAD) == 37a98e652818ac4b884786558a2f3c0373415c16 ]]
        rm -rf -- "$context/vendor/topic_based_ros2_control/.git"
        cp "$vendor/src/agx_arm_moveit/scripts/agx_arm_control_gate" "$context/control_gate"
        docker build --network none -t "$image" -f "$dir/field.Dockerfile" "$context"
        exit ;;
    g2-view)
        network=none
        if [[ ${1:-} == --live ]]; then network=host; fi ;;
    one-cycle|g2-trial)
        if [[ $mode == g2-trial ]]; then
            [[ $# == 0 ]] || { echo 'g2-trial에는 추가 인수를 지정하지 마세요.' >&2; exit 2; }
        else
            [[ ((${1:-} == A || ${1:-} == B) && ($# == 1 || ($# == 2 && $2 == --execute))) ||
                (${1:-} == object && ${2:-} == --panel && ($# == 2 || ($# == 3 && ($3 == --hold-above || $3 == --ready)))) ]] || {
                echo 'one-cycle A|B [--execute] 또는 one-cycle object --panel [--ready|--hold-above]' >&2; exit 2; }
        fi
        network=host
        # Match physical buses even when USB enumeration changes.
        arm=; jaw=
        for dev in /sys/class/net/can*; do
            [[ -r "$dev/device/../serial" ]] || continue
            case "$(<"$dev/device/../serial")" in
                SET_NERO_CAN_USB_SERIAL) arm=${dev##*/} ;;
                SET_G2_CAN_USB_SERIAL) jaw=${dev##*/} ;;
            esac
        done
        for dev in "$arm" "$jaw"; do
            [[ -n $dev ]] && ip -brief link show "$dev" | grep -qw UP &&
                ip -details link show "$dev" | grep -Eq 'bitrate 1000000 ' || {
                    echo 'NERO·G2 USB 일련번호 및 CAN UP 1 Mbit/s 확인 필요' >&2; exit 1; }
        done
        printf 'NERO %s · G2 %s\n' "$arm" "$jaw"
        # Startup never arms the robot. Only the check invocation can start
        # missing services. Execution cannot wait for a later power-on.
        if [[ $mode == g2-trial ]]; then
            set -- "$arm" "$jaw"
        elif [[ $# == 1 || $1 == object ]]; then
            start_cell_service() {
                local unit="nero-review-$1"; shift
                if systemctl --user is-active --quiet "$unit.service"; then return; fi
                systemd-run --user --collect --unit="$unit" --working-directory="$dir" \
                    --property=KillSignal=SIGINT --property=TimeoutStopSec=25s \
                    --setenv=DISPLAY --setenv=XAUTHORITY "$dir/run_field.sh" "$@"
            }
            start_cell_service camera shape-camera
            start_cell_service tf slot-camera-tf
            if [[ $1 == object ]]; then
                start_cell_service vision shape-center --object-only
            else
                start_cell_service vision shape-center --roi 143 118 368 272
            fi
            start_cell_service drivers nero-g2-moveit "$arm" "$jaw" --pickup-tips
        fi ;;
    camera-hover)
        # Never let a newly loaded grasp evaluator run against a driver that
        # is still holding the previous setpoint. Opening and shutdown remain available.
        if [[ -e "$dir/build/gripper_node_next" &&
              ( ${2:-} == pick || ${2:-} == teach ) ]]; then
            echo '새 G2 부하 기준 적용 대기 · 기존 세션을 안전하게 종료한 뒤 새 드라이버로 연결하세요.' >&2
            exit 2
        fi
        [[ ( $# == 2 || ( $# == 3 && $3 == --center-only ) ) && $1 =~ ^/tmp/nero_hover_live_[[:alnum:]_]+$ &&
           -d $1 && -O $1 && ! -L $1 && -f $1/camera.json && -f $1/watch.json &&
           ( ( ( $2 == plan || $2 == execute ) && -t 0 && -t 1 ) ||
             ( ( $2 == view || $2 == gui || $2 == pick || $2 == teach ) &&
               ! -t 0 && -n ${DISPLAY:-} && -d /tmp/.X11-unix ) ) ]] ||
            { echo '실시간 카메라와 연결된 상공 또는 묶음 GUI를 확인하세요.' >&2; exit 2; }
        if [[ $2 == teach ]]; then
            [[ $# == 3 && ! -t 1 ]] || { echo '위치 확인은 원기둥 중심 모드 전용입니다.' >&2; exit 2; }
            files=(camera.json watch.json field.json)
            for file in "${files[@]}"; do
                [[ -f $1/$file && -O $1/$file && ! -L $1/$file ]] ||
                    { echo "실물 묶음 세션 파일 확인 필요 · $file" >&2; exit 2; }
            done
        fi
        session=$1
        shift
        network=host ;;
    home-gui|open-gui|reset-home-gui)
        [[ $# == 0 && ! -t 0 && -n ${DISPLAY:-} && -d /tmp/.X11-unix ]] ||
            { echo '상공 정렬 창에서 홈 경로 보기를 선택하세요.' >&2; exit 2; }
        if [[ $mode == reset-home-gui ]]; then
            status=$("$dir/start_nero.sh" --status </dev/null) &&
                [[ ${status##*$'\n'} == 'OK NERO 7/7 · G2 ON · '* ]] ||
                { echo "HOME 보류 · ${status##*$'\n'}" >&2; exit 2; }
        fi
        network=host ;;
    home|test-home)
        [[ $# == 0 ]] || { echo 'home 및 test-home에는 추가 인수를 지정하지 마세요.' >&2; exit 2; }
        if [[ $mode == home ]]; then network=host; else network=none; fi ;;
    check|test|test-cycle|test-supply-grid|test-g2-trial|test-power|test-grip-feedback|cad-origin) network=none ;;
    grip-feedback) network=host ;;
    camera|camera-view|driver|g2|nero-g2|nero-g2-moveit|wrist-plan|perception|moveit|measure|hover|transfer|enable-arm|disable-arm|shape-grasp-plan|slot-pick|slot-camera-tf|side-entry|g2-sample|g2-plot) network=host ;;
    *) echo "Unknown command: $mode" >&2; exit 2 ;;
esac
if ! docker image inspect "$image" >/dev/null 2>&1; then
    build_mode=setup
    if [[ $image == nero-shape-center:humble ]]; then build_mode=setup-shape; fi
    echo "먼저 $dir/run_field.sh $build_mode 을 실행하세요." >&2; exit 1
fi
opts=(--rm --init -i --network "$network" -w "$dir" --user "$(id -u):$(id -g)"
    -e PYTHONDONTWRITEBYTECODE=1 -e ROS_DOMAIN_ID=32 -e ROS_LOCALHOST_ONLY=0
    -e RMW_IMPLEMENTATION=rmw_fastrtps_cpp -e ROS_LOG_DIR=/tmp/field-ros-log
    -e "FASTRTPS_DEFAULT_PROFILES_FILE=/workspaces/ps_ws/src/nero_g2_calibration/scripts/fastdds_udp.xml"
    -v "$dir:$dir:ro")
if [[ $image == nero-shape-center:humble ]]; then
    profile=src/nero_g2_calibration/scripts/fastdds_udp.xml
    opts+=(-v "$workspace/$profile:/workspaces/ps_ws/$profile:ro" -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1)
    if [[ $mode == supply-grid || $mode == supply-depth || $mode == supply-yolo ]]; then
        opts+=(-e "SUPPLY_CAMERA=${SUPPLY_CAMERA:-d435i}")
        if [[ $mode != supply-yolo ]]; then
            calibration_path=$(python3 -c 'import sys,yaml; print(yaml.safe_load(open(sys.argv[1]))["calibration_file"])' "$dir/field_setup.yaml")
            [[ -f $calibration_path && $calibration_path == /* ]] || { echo 'D435 보정 파일을 확인하세요.' >&2; exit 2; }
            opts+=(-v "$calibration_path:$calibration_path:ro")
        fi
        font=/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc
        if [[ -r $font ]]; then opts+=(-v "$font:$font:ro"); fi
    fi
else
    opts+=(-v "$workspace:/workspaces/ps_ws:ro" -v "$workspace/calibration_runs:$workspace/calibration_runs:ro"
        -v "$vendor:$vendor:ro" -v "$cell:$cell:ro"
        -v "$cell:/home/operator/courses/택배 적제:ro"
        -v "$archive:/workspaces/ros2_ws:ro"
        -v "$archive/rosbackup/airbot-20260921-164232/workspaces/airbot_ws/src/airbot_description:$archive/rosbackup/airbot-20260921-164232/workspaces/airbot_ws/src/airbot_description:ro")
fi
case "$mode" in
    cad-origin|perception|measure|hover|transfer|shape-grasp-plan|slot-pick|slot-camera-tf|side-entry|one-cycle|home|home-gui|open-gui|reset-home-gui|test-home|camera-hover)
        calibration_path=$(python3 -c 'import sys, yaml; print(yaml.safe_load(open(sys.argv[1]))["calibration_file"] or "")' "$dir/field_setup.yaml")
        if [[ $calibration_path == /* && -f $calibration_path && $calibration_path != "$workspace/calibration_runs/"* ]]; then
            opts+=(-v "$calibration_path:$calibration_path:ro")
        fi ;;
esac
if [[ $mode == slot-camera-tf ]]; then
    [[ $# == 0 && $calibration_path == /* && -f $calibration_path ]] || {
        echo '②·④ 수동 집기 전용 GUI는 rgbd_training/compare.sh live --hover --gui 를 사용합니다.'
        echo 'slot-camera-tf · field_setup.yaml의 calibration_file에 보정 JSON 절대 경로를 먼저 지정하세요.' >&2
        exit 2
    }
    set -- "$calibration_path"
fi
if [[ $mode == shape-grasp-plan || $mode == slot-pick || $mode == side-entry ]]; then
    plan_args=()
    while (( $# )); do
        case "$1" in
            --calibration|--calibration=*)
                if [[ $1 == --calibration ]]; then
                    shift
                    [[ $# -gt 0 ]] || { echo '--calibration에 JSON 경로가 필요합니다.' >&2; exit 2; }
                    selected=$1
                else
                    selected=${1#--calibration=}
                fi
                selected=$(realpath -e -- "$selected")
                opts+=(-v "$selected:/tmp/grasp-calibration.json:ro")
                plan_args+=(--calibration /tmp/grasp-calibration.json) ;;
            *) plan_args+=("$1") ;;
        esac
        shift
    done
    set -- "${plan_args[@]}"
fi
if [[ -t 0 && -t 1 ]]; then opts+=(-t); fi
if [[ $network == none ]]; then
    opts+=(-e ROS_DOMAIN_ID=119)
else
    case "$mode" in
        grip-feedback)
            mkdir -p "$dir/../log"
            opts+=(--name nero-field-grip-feedback -v "$dir/../log:/trial-results" -e GRIP_POSITION) ;;
        g2-trial)
            mkdir -p "$dir/../log"
            opts+=(--name nero-field-g2 -v "$dir/../log:/trial-results") ;;
        camera-hover)
            opts+=(--name nero-field-motion -v "$session:/run/nero-hover:ro")
            if [[ $1 == gui || $1 == view || $1 == pick || $1 == teach ]]; then
                opts+=(-e NERO_HOVER_GUI=1)
            fi
            if [[ $1 == execute || $1 == gui || $1 == teach ]]; then
                mkdir -p "$dir/../log"
                opts+=(-v "$dir/../log:/trial-results")
            fi ;;
        home-gui|open-gui|reset-home-gui) opts+=(--name nero-field-motion -e NERO_HOVER_GUI=1) ;;
        transfer|hover|slot-pick|side-entry|one-cycle|home) opts+=(--name nero-field-motion) ;;
        camera|driver|g2|g2-plot|nero-g2|nero-g2-moveit|wrist-plan|moveit|perception|shape-center|supply-grid|supply-depth|supply-yolo|slot-camera-tf)
            opts+=(--name "nero-field-$mode") ;;
    esac
fi
if [[ ${NERO_CONSOLE:-} == 1 ]]; then
    case "$mode" in
        camera-hover|home-gui|open-gui|reset-home-gui) opts+=(-e NERO_CONSOLE=1) ;;
    esac
fi
gui=false
case "$mode" in
    camera-hover)
        # Only the live, embedded post-lift survey may open its own RViz.
        if [[ ${1:-} == teach && ${NERO_CONSOLE:-} == 1 && $network == host ]]; then
            gui=true
            # Qt's XCB client looks up the local Xauthority cookie by host name.
            opts+=(--hostname "$(hostname)")
        fi ;;
    nero-g2|nero-g2-moveit)
        gui=true
        if [[ $mode == nero-g2 && " $* " == *" --headless "* ]]; then
            gui=false
            opts+=(-e QT_QPA_PLATFORM=offscreen)
        fi
        font=/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc
        if [[ -r $font ]]; then opts+=(-v "$font:/usr/local/share/fonts/NotoSansCJK-Regular.ttc:ro"); fi ;;
    g2|g2-view|camera-view) gui=true ;;
    side-entry|one-cycle|g2-trial|g2-plot|grip-feedback)
        opts+=(-e LIBGL_ALWAYS_SOFTWARE=1)
        font=/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc
        if [[ -r $font ]]; then opts+=(-v "$font:/usr/local/share/fonts/NotoSansCJK-Regular.ttc:ro"); fi
        if [[ $mode == g2-trial || $mode == g2-plot || $mode == grip-feedback ]]; then gui=true; fi
        if [[ $mode == g2-plot ]]; then opts+=(-e G2_PLOT_POSITION); fi
        for arg in "$@"; do [[ $arg != --panel ]] || gui=true; done ;;
    shape-center|supply-grid|supply-depth|supply-yolo)
        gui=true
        for arg in "$@"; do [[ $arg != --headless ]] || gui=false; done ;;
    moveit|wrist-plan|measure)
        for arg in "$@"; do
            if [[ $arg == --rviz || $arg == --view ]]; then gui=true; fi
        done ;;
esac
if [[ $gui == true ]]; then
    [[ -n ${DISPLAY:-} && -d /tmp/.X11-unix ]] || { echo '데스크톱 터미널에서 실행하세요.' >&2; exit 2; }
    opts+=(-e DISPLAY -e "XAUTHLOCALHOSTNAME=$(hostname)" -e QT_X11_NO_MITSHM=1 -v /tmp/.X11-unix:/tmp/.X11-unix:ro)
    auth=${XAUTHORITY:-$HOME/.Xauthority}
    if [[ -f $auth ]]; then opts+=(-v "$auth:/tmp/field.xauth:ro" -e XAUTHORITY=/tmp/field.xauth); fi
fi
if [[ $mode == camera ]]; then
    opts+=(-v /dev/bus/usb:/dev/bus/usb --device-cgroup-rule 'c 189:* rmw' -v /run/udev:/run/udev:ro)
    for node in /dev/video* /dev/media* /dev/hidraw*; do
        [[ ! -c "$node" ]] || opts+=(--device "$node")
    done
    for gid in $(id -G); do opts+=(--group-add "$gid"); done
fi
if [[ $image == nero-shape-center:humble ]]; then
    entry=shape_center.py
    if [[ $mode == supply-grid ]]; then entry=supply_grid.py; fi
    if [[ $mode == supply-depth ]]; then entry=supply_depth.py; fi
    if [[ $mode == supply-yolo ]]; then entry=supply_yolo.py; fi
    exec docker run "${opts[@]}" --entrypoint /bin/bash "$image" -c '
        source /opt/ros/humble/setup.bash
        exec python3 -u "$@"
    ' "$mode" "$entry" "$@"
fi
exec docker run "${opts[@]}" --entrypoint /bin/bash "$image" -c '
    set -eo pipefail
    source /opt/ros/humble/setup.bash
    source /opt/nero/install/local_setup.bash
    source /workspaces/ps_ws/install/local_setup.bash
    source /workspaces/ros2_ws/install/airbot_gripper_control/share/airbot_gripper_control/local_setup.bash
    if [[ $1 == test-supply-grid ]]; then
        shift
        exec python3 -u test_supply_grid.py "$@"
    fi
    if [[ $1 == g2-plot ]]; then
        exec python3 -u g2_plot.py
    fi
    if [[ $1 == grip-feedback ]]; then
        exec python3 -u grip_feedback.py
    fi
    if [[ $1 == test-grip-feedback ]]; then
        export QT_QPA_PLATFORM=offscreen
        exec python3 -u test_grip_feedback.py -v
    fi
    if [[ $1 == g2-trial ]]; then
        shift
        exec python3 -u g2_trial.py "$@"
    fi
    if [[ $1 == test-g2-trial ]]; then
        export QT_QPA_PLATFORM=offscreen
        exec python3 -u test_g2_trial.py
    fi
    if [[ $1 == home ]]; then exec python3 -u nero_home.py; fi
    if [[ $1 == home-gui || $1 == open-gui || $1 == reset-home-gui ]]; then exec python3 -u camera_hover.py "$1"; fi
    if [[ $1 == test-home ]]; then exec python3 -u test_nero_home.py; fi
    if [[ $1 == camera-hover ]]; then shift; exec python3 -u camera_hover.py "$@"; fi
    if [[ $1 == test-power ]]; then
        export QT_QPA_PLATFORM=offscreen
        exec python3 -u test_g2_startup.py -v
    fi
    if [[ $1 == one-cycle || $1 == test-cycle ]]; then
        entry=one_cycle.py
        if [[ $1 == test-cycle ]]; then entry=test_cycle.py; fi
        shift
        exec python3 -u "$entry" "$@"
    fi
    if [[ $1 == g2-sample ]]; then
        shift
        exec python3 -u g2_effort.py "$@"
    fi
    if [[ $1 == shape-grasp-plan ]]; then
        shift
        exec python3 -u shape_hover.py --plan-grasp "$@"
    fi
    if [[ $1 == slot-camera-tf ]]; then
        exec ros2 run nero_g2_calibration publish_calibration --ros-args -p "calibration_file:=$2" -p camera_link_frame:=d435_link
    fi
    if [[ $1 == side-entry ]]; then
        shift
        exec python3 -u side_entry.py "$@"
    fi
    if [[ $1 == slot-pick ]]; then
        shift
        exec python3 -u slot_pick.py "$@"
    fi
    exec python3 -u field_runtime.py "$@"
' field "$mode" "$@"
