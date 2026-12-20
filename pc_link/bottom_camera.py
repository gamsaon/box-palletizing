"""Optional lower camera transport, separate from the arm domain.

On the inspection PC: python3 bottom_camera.py peer --topic /camera/image_raw
A fresh image after FACE_READY is saved before FACE_CAPTURED. A captured image
does not imply successful label classification. No robot interfaces.
"""
import argparse
import base64
from collections import deque
import json
import os
from pathlib import Path
import re
import select
import sys
import time

ROOT = '/parcel/bottom/'
LABELS = ('NORMAL', 'HEAVY', 'FRAGILE', 'UNKNOWN', 'PENDING')


def encode(packet):
    return json.dumps(packet, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def request(data):
    if (type(data) is not dict or set(data) != {'event','ticket','object_id','video','purpose'}
            or data['event'] != 'FACE_READY' or data['purpose'] not in ('calibration','field')
            or type(data['video']) is not bool or type(data['ticket']) is not str
            or not re.fullmatch('[0-9a-f]{32}', data['ticket'])
            or type(data['object_id']) is not str
            or not re.fullmatch(r'[A-Za-z0-9_.:-]{1,80}', data['object_id'])):
        raise ValueError('촬영 요청 형식 오류')
    return data


def matches(sent, reply):
    if not sent or type(reply) is not dict:
        return False
    return (set(reply) == {'event','ticket','object_id','purpose','captured','label'}
            and reply['event'] == 'FACE_CAPTURED' and reply['captured'] is True
            and reply['label'] in LABELS
            and all(reply[key] == sent[key] for key in ('ticket','object_id','purpose')))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('role', choices=('peer','receiver'))
    p.add_argument('--topic', default='/camera/image_raw')
    p.add_argument('--output', type=Path, default=Path.home()/'lower_captures')
    p.add_argument('--video', action='store_true',
                   help='Enable optional preview on this endpoint. Both peers must opt in.')
    p.add_argument('--domain', default=49, type=int)
    args = p.parse_args()
    if args.domain in (32,119) or not 0 <= args.domain <= 232:
        p.error('장비 및 격리 영역과 분리된 통신 도메인을 사용하세요.')
    os.environ['ROS_DOMAIN_ID'] = str(args.domain)
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from std_msgs.msg import String
    from sensor_msgs.msg import CompressedImage, Image
    rclpy.init(args=[])
    node = rclpy.create_node('bottom_'+args.role, enable_rosout=False, start_parameter_services=False)
    def send(data):
        print(encode(data), flush=True)

    def unpack(msg):
        try:
            return json.loads(msg.data) if len(msg.data) <= 2048 else None
        except (TypeError, ValueError, RecursionError):
            return None

    if args.role == 'peer':
        from cv_bridge import CvBridge
        import cv2
        bridge = CvBridge()
        result = node.create_publisher(String, ROOT+'face_captured', 3)
        video = (node.create_publisher(CompressedImage, ROOT+'image/compressed', qos_profile_sensor_data)
                 if args.video else None)
        seen = deque(maxlen=256)
        pending = None
        last_image = 0.
        def receive(m):
            nonlocal pending
            try:
                packet = request(unpack(m))
            except ValueError:
                return
            if packet['ticket'] in seen:
                return
            pending = packet, node.get_clock().now().nanoseconds
            seen.append(packet['ticket'])

        def frame(m):
            nonlocal pending, last_image
            stamp = m.header.stamp.sec*10**9 + m.header.stamp.nanosec
            now = node.get_clock().now().nanoseconds
            if not 0 <= now-stamp < 1_000_000_000:
                return
            preview = video is not None and video.get_subscription_count() and time.monotonic()-last_image >= .125
            if pending and now-pending[1] > 10_000_000_000:
                pending = None
            shot = pending and stamp > pending[1]
            if not shot and not preview:
                return
            try:
                bgr = bridge.imgmsg_to_cv2(m, 'bgr8')
                if shot:
                    pkt, _ = pending
                    args.output.mkdir(parents=True, exist_ok=True)
                    path = args.output/(pkt['ticket']+'.png')
                    ok, data = cv2.imencode('.png', bgr)
                    if not ok:
                        raise OSError('PNG 인코딩 실패')
                    with path.open('xb') as file:
                        file.write(data.tobytes())
                        file.flush()
                        os.fsync(file.fileno())
                    reply = dict(event='FACE_CAPTURED', ticket=pkt['ticket'], object_id=pkt['object_id'],
                                 purpose=pkt['purpose'], captured=True, label='PENDING')
                    pending = None
                    result.publish(String(data=encode(reply)))
                    send(dict(reply, file=str(path.resolve())))
                if preview:
                    small = cv2.resize(bgr, (640, max(1, round(640*m.height/m.width))))
                    msg = bridge.cv2_to_compressed_imgmsg(small, dst_format='jpg')
                    msg.header = m.header
                    video.publish(msg)
                    last_image = time.monotonic()
            except Exception as exc:
                pending = None
                print(str(exc), file=sys.stderr, flush=True)

        node.create_subscription(String, ROOT+'face_ready', receive, 3)
        node.create_subscription(Image, args.topic, frame, qos_profile_sensor_data)
    else:
        ask = node.create_publisher(String, ROOT+'face_ready', 3)
        pending = None
        issued = deque(maxlen=256)
        def received(m):
            nonlocal pending
            data = unpack(m)
            # Deliver exactly one acknowledgement of the latest local request.
            # The GUI independently checks the request, timeout and peer count.
            if matches(pending, data):
                pending = None
                send({'reply':data})
        def image(m):
            if 0 < len(m.data) <= 800000:
                send({'jpeg':base64.b64encode(m.data).decode('ascii')})
        node.create_subscription(String, ROOT+'face_captured', received, 3)
        if args.video:
            node.create_subscription(CompressedImage, ROOT+'image/compressed', image, qos_profile_sensor_data)

    heartbeat = 0.
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=.04)
            if args.role != 'receiver':
                continue
            if time.monotonic() > heartbeat:
                send(dict(peers=ask.get_subscription_count(), senders=node.count_publishers(ROOT+'face_captured')))
                heartbeat = time.monotonic()+.5
            if select.select([sys.stdin], [], [], 0)[0]:
                line = sys.stdin.readline(2048)
                if not line:
                    return
                try:
                    packet = request(json.loads(line))
                except (ValueError, RecursionError):
                    send(dict(error='촬영 요청 형식 오류'))
                    continue
                if packet['ticket'] in issued:
                    send(dict(error='이미 보낸 촬영 요청입니다.'))
                    continue
                if ask.get_subscription_count() == 1 and node.count_publishers(ROOT+'face_captured') == 1:
                    pending = packet
                    issued.append(packet['ticket'])
                    ask.publish(String(data=encode(packet)))
                else:
                    send(dict(error='검사 PC 송수신기 한 대를 확인하세요.'))
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
