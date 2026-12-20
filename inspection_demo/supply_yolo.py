"""Colour-only YOLO preview on the two D435i sheets. No depth, locks or robot output."""
import argparse
import json
from pathlib import Path
import time

import cv2
from cv_bridge import CvBridge
import numpy as np
import rclpy
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
import yaml

from shape_center import MODEL_NAME, ShapeModel, unique_instances
from supply_grid import PrintedFloor, ZONES

WINDOW = "D435i | YOLO RGB"
TOPIC = "/nero_supply/d435i/color/image_raw"
COLORS = {"B": (253, 206, 75), "C": (91, 221, 141), "H": (234, 120, 247)}
OFFSET = np.array([265, 118])
SCALE = 2


def observations(detect, image, paper):
    """Run at camera resolution. Retain all instances with centres on a sheet."""
    if image.shape[:2] != paper.inside.shape:
        raise ValueError("Colour resolution differs from the paper reference")
    groups = {n: [] for n in ZONES}
    for obj, contours, mask in unique_instances(detect(image), (0, 0, image.shape[1], image.shape[0])):
        if not contours or not mask.any():
            continue
        u, v = np.rint(np.reshape(obj["bbox_px"], (2, 2)).mean(0)).astype(int)
        for n, area in zip(ZONES, paper.masks):
            if 0 <= v < area.shape[0] and 0 <= u < area.shape[1] and area[v, u]:
                other = sorted(set(obj.get("also_detected_as", [])) - {obj["class"]})
                groups[n].append((dict(label=obj["class"], score=obj["confidence"],
                                      other=other, xy=[int(u), int(v)]), contours))
                break
    return image, groups


def report(result):
    _, groups = result
    return {"raw": {z: [label for label, _ in items] for z, items in groups.items()}}


class View:
    def __init__(self):
        from PIL import ImageFont
        font = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
        self.font = {n: ImageFont.truetype(font, n) for n in (17, 19, 23)}
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        cv2.moveWindow(WINDOW, 110, 110)

    def draw(self, result, paper, age):
        from PIL import Image as Picture, ImageDraw
        canvas = np.full((836, 1120, 3), (35, 26, 18), np.uint8)
        texts = [(18, 12, "YOLO   /   컬러 단독", 23, "#ffffff"),
                 (282, 17, "B  직육면체", 17, "#4bcefd"), (427, 17, "C  원기둥", 17, "#8ddd5b"),
                 (560, 17, "H  육각기둥", 17, "#f778ea"),
                 (765, 17, "깊이 · ID 고정 없음          Q  종료", 17, "#bfcfdf")]
        rgb, groups = result
        for i, name in enumerate(("카메라 원본", "원본 YOLO 검출")):
            left = 16+i*552
            tile = cv2.resize(rgb[118:460, 265:533], (536, 684), interpolation=cv2.INTER_LINEAR)
            counts = "     ".join(f"{n}번 {len(groups[n])}개" for n in ZONES)
            texts.append((left, 61, name, 19, "#ffffff"))
            if not i:
                canvas[96:780, left:left+536] = tile
                continue
            texts.append((left+299, 62, counts, 17, "#8beddf"))
            for n, q in zip(ZONES, paper.corners):
                poly = (q-OFFSET)*SCALE
                cv2.polylines(tile, [poly], True, (100, 217, 206), 1, cv2.LINE_AA)
                cv2.putText(tile, str(n), (21, int(poly[0, 1])+24),
                            cv2.FONT_HERSHEY_SIMPLEX, .75, (245, 230, 90), 2, cv2.LINE_AA)
                for obj, contours in groups[n]:
                    color = COLORS[obj["label"]]
                    points = [((p-OFFSET)*SCALE).astype(np.int32) for p in contours]
                    cv2.polylines(tile, points, True, (10, 10, 10), 4, cv2.LINE_AA)
                    cv2.polylines(tile, points, True, color, 2, cv2.LINE_AA)
                    x, y = (obj["xy"]-OFFSET)*SCALE
                    label = "/".join([obj["label"], *obj["other"]])+f' {obj["score"]:.2f}'
                    size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .49, 1)[0][0]
                    x = int(np.clip(x-size//2, 7, tile.shape[1]-size-8))
                    cv2.rectangle(tile, (x-5, y-13), (x+size+5, y+10), (26, 21, 13), -1)
                    cv2.putText(tile, label, (x, y+5), cv2.FONT_HERSHEY_SIMPLEX, .49, color, 1, cv2.LINE_AA)
            canvas[96:780, left:left+536] = tile
        texts.append((16, 795, "숫자는 첫 후보의 신뢰도    /    B/H는 같은 물체에 두 후보가 겹친 경우", 17, "#bfcfdf"))
        status = "컬러 신호 대기" if age > 2 else "LIVE   " + time.strftime("%H:%M:%S", time.gmtime(time.time()+32400))
        texts.append((926, 795, status, 17, "#ff977a" if age > 2 else "#7ff2c7"))
        view = Picture.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        pen = ImageDraw.Draw(view)
        for x, y, msg, size, color in texts:
            pen.text((x, y), msg, font=self.font[size], fill=color, anchor="lt")
        cv2.imshow(WINDOW, cv2.cvtColor(np.asarray(view), cv2.COLOR_RGB2BGR))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--frames", type=int)
    args = parser.parse_args()
    if args.frames is not None and args.frames < 1:
        parser.error("--frames must be positive")
    cv2.setNumThreads(1)
    profile = yaml.safe_load(Path(__file__).with_name("supply_d435i.yaml").read_text())
    paper = PrintedFloor(profile)
    model = ShapeModel()
    view = None if args.headless else View()
    bridge = CvBridge()
    rclpy.init(args=[])
    node = rclpy.create_node("supply_yolo_color")
    latest = []
    qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE)
    sub = node.create_subscription(Image, TOPIC, lambda msg: latest.append(msg), qos)
    last, log, count, result = time.monotonic(), 0., 0, None
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=.1)
            now = time.monotonic()
            if latest:
                msg = latest.pop()
                if msg.header.frame_id != profile["optical_frame"]:
                    raise ValueError("Unexpected colour frame")
                result = observations(model.detect, bridge.imgmsg_to_cv2(msg, "bgr8"), paper)
                last = now
                count += 1
                if args.headless or now-log >= 1.:
                    print(json.dumps(dict(model=MODEL_NAME, frame=count,
                                          stamp_ns=msg.header.stamp.sec*10**9+msg.header.stamp.nanosec,
                                          **report(result))), flush=True)
                    log = now
            if view:
                if result is not None:
                    view.draw(result, paper, now-last)
                if cv2.waitKey(1) & 255 in (27, 81, 113):
                    break
                if result is not None and cv2.getWindowProperty(WINDOW, cv2.WND_PROP_AUTOSIZE) < 0:
                    break
            if args.frames and count >= args.frames:
                break
            if args.headless and now-last > 8:
                raise TimeoutError("No recent D435i colour message")
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_subscription(sub)
        node.destroy_node()
        rclpy.try_shutdown()
        if view:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
