#!/usr/bin/env bash
# Compare the same two RGB-D regions. Only explicit live mode can start a camera.
set -eo pipefail
dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
# This export stops at the supervised pickup. Default to the isolated CPU demo.
if (( $# == 0 )) || [[ $# == 1 && $1 == demo ]]; then
    exec python3 -B "$dir/../examples/pick_demo/run.py"
fi
if [[ $1 != live || ( ${2:-} != --hover && ${2:-} != --grasp ) ]]; then
    echo 'Usage: compare.sh demo | live --grasp | live --hover --gui' >&2
    exit 2
fi
app="$dir/hover_camera.py"
if [[ $2 == --grasp ]]; then app="$dir/grasp_window.py"; fi
py=/home/operator/environments/python/yolo_env/bin/python
unset PYTHONPATH PYTHONHOME
export PYTHONDONTWRITEBYTECODE=1 YOLO_OFFLINE=true OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
if [[ $1 != live || " $* " == *" --help "* || " $* " == *" -h "* ]]; then
    exec "$py" -B -u "$app" "$@"
fi

source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=32 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export FASTRTPS_DEFAULT_PROFILES_FILE=/home/operator/environments/docker/cobot_design/ps_ws/src/nero_g2_calibration/scripts/fastdds_udp.xml
unset ROS_AUTOMATIC_DISCOVERY_RANGE ROS_STATIC_PEERS
project=$(dirname -- "$dir")
field="$project/inspection_demo"
unit=nero-supply-camera.service
for file in "$app" "$field/run_field.sh" "$FASTRTPS_DEFAULT_PROFILES_FILE"; do
    [[ -r $file ]] || { echo "필요한 파일을 읽을 수 없습니다  $file" >&2; exit 1; }
done

# Check the reference before opening USB. A manually launched ROS publisher
# should be reused too, even when there is no user service.
stream=$(PYTHONPATH="$dir:$PYTHONPATH" "$py" -B - "$field/supply_d435i.yaml" <<'PY'
import sys
import time
import yaml
from capture import TOPIC, rclpy
from recording import SERIAL

with open(sys.argv[1], encoding='utf-8') as cfg:
    if str(yaml.safe_load(cfg)['camera_serial']) != SERIAL:
        raise SystemExit('인쇄물 기준과 카메라 일련번호가 다릅니다.')
rclpy.init(args=[])
try:
    node = rclpy.create_node('supply_compare_probe', enable_rosout=False,
                             start_parameter_services=False)
    try:
        deadline = time.monotonic() + 1.5
        while time.monotonic() < deadline:
            if node.count_publishers(TOPIC + 'color/image_raw'):
                print('published')
                break
            time.sleep(.05)
        else:
            print('absent')
    finally:
        node.destroy_node()
finally:
    rclpy.try_shutdown()
PY
)
if [[ $stream == published ]] || systemctl --user is-active --quiet "$unit"; then
    echo '기존 D435i 영상을 사용합니다. 종료해도 카메라는 유지됩니다.'
    exec "$py" -B -u "$app" "$@"
fi
[[ $stream == absent ]] || { echo 'D435i 영상 상태를 확인할 수 없습니다.' >&2; exit 1; }

echo 'D435i 카메라를 시작합니다. 비교 창을 닫으면 함께 종료됩니다.'
systemd-run --user --quiet --collect --unit="$unit" --working-directory="$project" \
    --property=KillSignal=SIGINT --property=TimeoutStopSec=10s "$field/run_field.sh" supply-camera
invocation=$(systemctl --user show "$unit" --property=InvocationID --value)
function stop_owned_camera() {
    if [[ -n $invocation && $(systemctl --user show "$unit" --property=InvocationID --value) == "$invocation" ]]; then
        systemctl --user stop "$unit"
    fi
}
trap stop_owned_camera EXIT
"$py" -B -u "$app" "$@"
