"""On-demand VLM analysis of the latest camera frame as a ROS 2 service.

Caches the newest frame from ``image_topic`` and serves ``/vlm/analyze``
(``amiga_vlm_interfaces/srv/VlmAnalyze``): snapshot the frame at call time,
send it with the prompt to Ollama, and optionally persist the frame + a JSON
report under ``incidents_dir``.

Runs a MultiThreadedExecutor: the camera subscription keeps updating while an
inference is in flight, and analyze calls serialize among themselves (one VLM
request at a time protects the GPU).

Talks to Ollama's native /api/chat endpoint and expects a non-thinking model
(qwen3-vl:8b-instruct)
"""

import base64
import json
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import requests
import rclpy
from cv_bridge import CvBridge
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image

from amiga_vlm_interfaces.srv import VlmAnalyze


class VlmAnalyzeServer(Node):
    def __init__(self):
        super().__init__("vlm_analyze_server")

        self.declare_parameter("image_topic", "/camera/image_raw")
        self.declare_parameter("service_name", "/vlm/analyze")
        self.declare_parameter("vlm_url", "http://localhost:11434/api/chat")
        self.declare_parameter("model", "qwen3-vl:8b-instruct")
        self.declare_parameter(
            "default_prompt",
            "You are observing a front-view camera mounted on an agricultural robot traversing an orchard. "
            "Please describe this scene and elaborate on any obstructions in front of the robot that blocks "
            "it's path forward, if any",
        )
        self.declare_parameter("max_tokens", 512)
        self.declare_parameter("keep_alive", "30m")
        self.declare_parameter("jpeg_quality", 90)
        self.declare_parameter("vlm_max_image_side", 1024)
        self.declare_parameter("http_timeout_sec", 120.0)
        self.declare_parameter("incidents_dir", "/vlm_incidents")

        self._image_topic: str = self.get_parameter("image_topic").value
        self._vlm_url: str = self.get_parameter("vlm_url").value
        self._model: str = self.get_parameter("model").value
        self._default_prompt: str = self.get_parameter("default_prompt").value
        self._max_tokens: int = int(self.get_parameter("max_tokens").value)
        self._keep_alive: str = self.get_parameter("keep_alive").value
        self._jpeg_quality: int = int(self.get_parameter("jpeg_quality").value)
        self._max_side: int = int(self.get_parameter("vlm_max_image_side").value)
        self._http_timeout: float = float(self.get_parameter("http_timeout_sec").value)
        self._incidents_dir = Path(self.get_parameter("incidents_dir").value)

        self._bridge = CvBridge()
        self._frame_lock = threading.Lock()
        self._latest_bgr = None
        self._latest_stamp = None  # builtin_interfaces/Time of the cached frame

        image_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )
        # Separate groups: frames keep flowing while an analyze call is busy;
        # analyze calls themselves run one at a time.
        self._sub_group = MutuallyExclusiveCallbackGroup()
        self._srv_group = MutuallyExclusiveCallbackGroup()

        self.create_subscription(
            Image, self._image_topic, self._on_image, image_qos,
            callback_group=self._sub_group,
        )
        self.create_service(
            VlmAnalyze, self.get_parameter("service_name").value,
            self._on_analyze, callback_group=self._srv_group,
        )

        self.get_logger().info(
            f"image_topic={self._image_topic} vlm={self._vlm_url} "
            f"model={self._model} incidents_dir={self._incidents_dir}"
        )

    def _on_image(self, msg: Image) -> None:
        try:
            bgr = self._bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as e:  # noqa: BLE001
            self.get_logger().warn(f"cv_bridge conversion failed: {e}")
            return
        with self._frame_lock:
            self._latest_bgr = bgr
            self._latest_stamp = msg.header.stamp

    def _on_analyze(
        self, request: VlmAnalyze.Request, response: VlmAnalyze.Response
    ) -> VlmAnalyze.Response:
        # Snapshot immediately: this is the frame at the moment of the 
        # triggering event, even if inference takes a while
        with self._frame_lock:
            frame = None if self._latest_bgr is None else self._latest_bgr.copy()
            stamp = self._latest_stamp

        response.success = False
        response.answer = ""
        response.image_path = ""
        response.report_path = ""

        if frame is None:
            response.error = f"No frames received yet on {self._image_topic}"
            return response

        prompt = request.prompt.strip() or self._default_prompt
        wall_time = datetime.now(timezone.utc)

        try:
            answer, latency = self._infer(frame, prompt)
        except Exception as e:  # noqa: BLE001
            response.error = f"VLM request failed: {e}"
            self.get_logger().error(response.error)
            # Still save the frame on failure if asked to: the picture at the
            # moment of the incident is worth keeping even without an answer.
            if request.save:
                try:
                    img, rep = self._save_incident(
                        frame, stamp, wall_time, request.context, prompt,
                        answer=None, latency=None, error=str(e),
                    )
                    response.image_path, response.report_path = img, rep
                except OSError as save_err:
                    self.get_logger().error(f"Saving incident failed too: {save_err}")
            return response

        response.success = True
        response.answer = answer
        response.error = ""
        self.get_logger().info(f"Analysis done in {latency}s ({len(answer)} chars)")

        if request.save:
            try:
                img, rep = self._save_incident(
                    frame, stamp, wall_time, request.context, prompt,
                    answer=answer, latency=latency, error=None,
                )
                response.image_path, response.report_path = img, rep
                self.get_logger().info(f"Incident saved: {rep}")
            except OSError as e:
                response.error = f"Analysis ok but saving failed: {e}"
                self.get_logger().error(response.error)
        return response

    def _infer(self, bgr, prompt):
        """Returns (answer, latency_sec); raises on any failure."""
        h, w = bgr.shape[:2]
        scale = self._max_side / max(h, w)
        if scale < 1.0:
            bgr = cv2.resize(bgr, (round(w * scale), round(h * scale)),
                             interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", bgr,
                               [int(cv2.IMWRITE_JPEG_QUALITY), self._jpeg_quality])
        if not ok:
            raise RuntimeError("JPEG encode failed")

        payload = {
            "model": self._model,
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                    "images": [base64.b64encode(buf.tobytes()).decode()],
                }
            ],
            "think": False,
            "stream": False,
            "keep_alive": self._keep_alive,
            "options": {"num_predict": self._max_tokens},
        }
        t0 = time.time()
        r = requests.post(self._vlm_url, json=payload, timeout=self._http_timeout)
        r.raise_for_status()
        msg = r.json().get("message", {})
        answer = (msg.get("content") or "").strip()
        if not answer:
            if msg.get("thinking"):
                raise RuntimeError(
                    f"{self._model} spent the token budget 'thinking' and returned "
                    "no answer; use a non-thinking model (qwen3-vl:8b-instruct) "
                    "or raise max_tokens"
                )
            raise RuntimeError("VLM returned an empty answer")
        return answer, round(time.time() - t0, 1)

    def _save_incident(self, frame, stamp, wall_time, context, prompt,
                       answer, latency, error):
        slug = re.sub(r"[^A-Za-z0-9_-]+", "-", context.strip())[:40].strip("-")
        name = wall_time.strftime("%Y%m%dT%H%M%S.%f")[:-3] + "Z"
        if slug:
            name += "_" + slug
        out = self._incidents_dir / name
        out.mkdir(parents=True, exist_ok=True)

        image_path = out / "frame.jpg"
        ok, buf = cv2.imencode(".jpg", frame,
                               [int(cv2.IMWRITE_JPEG_QUALITY), self._jpeg_quality])
        if not ok:
            raise OSError("JPEG encode failed for incident frame")
        image_path.write_bytes(buf.tobytes())

        report = {
            "time_utc": wall_time.isoformat(),
            "frame_stamp_sec": None if stamp is None
            else stamp.sec + stamp.nanosec / 1e9,
            "context": context,
            "prompt": prompt,
            "answer": answer,
            "error": error,
            "model": self._model,
            "latency_sec": latency,
            "image": image_path.name,
        }
        report_path = out / "report.json"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return str(image_path), str(report_path)


def main() -> None:
    rclpy.init()
    node = VlmAnalyzeServer()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
