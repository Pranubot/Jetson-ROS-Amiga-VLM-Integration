"""Trigger a VLM incident report whenever ANY ROS 2 action fails.

Every action server exposes a hidden status topic
(``<action_name>/_action/status``, type ``action_msgs/msg/GoalStatusArray``).
This node periodically scans the graph for such topics, subscribes to all of
them, and when any goal reaches ABORTED, calls the ``/vlm/analyze`` service with 
``save: true`` so the frame at that instant plus the VLM's assessment land in the 
incidents directory.

No knowledge of the individual action types is needed; new action servers are
picked up automatically within ``rescan_period_sec``.

Notes:
- Status topics are latched (transient local), so on (re)start we would
  receive failures from before this node existed; the first message from each
  topic only primes the seen-goals set and never triggers.
- VLM calls are serialized: one in flight, a small queue for bursts, further
  failures during a full queue are logged and dropped.
"""

import threading
from collections import deque

import rclpy
from action_msgs.msg import GoalStatus, GoalStatusArray
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
)

from amiga_vlm_interfaces.srv import VlmAnalyze

STATUS_NAMES = {
    GoalStatus.STATUS_ABORTED: "aborted",
    GoalStatus.STATUS_CANCELED: "canceled",
}

DEFAULT_PROMPT = (
    "A robot action just failed. This image is the agricultural robot's front camera "
    "view at the moment of failure. Describe the scene and note anything that could "
    "explain the failure, such as obstacles, blocked paths, terrain issues, or nearby " 
    "people or equipment." 
)


class ActionFailMonitor(Node):
    def __init__(self):
        super().__init__("action_fail_monitor")

        self.declare_parameter("analyze_service", "/vlm/analyze")
        self.declare_parameter("rescan_period_sec", 5.0)
        self.declare_parameter("trigger_on_canceled", False)
        self.declare_parameter("prompt", DEFAULT_PROMPT)
        self.declare_parameter("max_queue", 5)

        self._service_name: str = self.get_parameter("analyze_service").value
        self._on_canceled: bool = bool(self.get_parameter("trigger_on_canceled").value)
        self._prompt: str = self.get_parameter("prompt").value
        self._max_queue: int = int(self.get_parameter("max_queue").value)

        self._client = self.create_client(VlmAnalyze, self._service_name)

        self._subs = {}          # status topic -> subscription
        self._seen = {}          # status topic -> set of terminal goal-id bytes
        self._primed = set()     # topics whose latched first message was consumed
        self._lock = threading.Lock()
        self._pending = deque()  # queued context strings
        self._inflight = None    # outstanding service future

        period = float(self.get_parameter("rescan_period_sec").value)
        self.create_timer(period, self._rescan)
        self._rescan()

        self.get_logger().info(
            f"Watching all action status topics; failures -> {self._service_name} "
            f"(canceled counts: {self._on_canceled})"
        )

    # discovery

    def _rescan(self) -> None:
        try:
            topics = self.get_topic_names_and_types()
        except Exception as e:  # noqa: BLE001
            self.get_logger().warn(f"Topic scan failed: {e}")
            return

        for name, types in topics:
            if "action_msgs/msg/GoalStatusArray" not in types:
                continue
            if name in self._subs:
                continue
            qos = QoSProfile(  # match rcl_action's status-topic QoS
                history=HistoryPolicy.KEEP_LAST,
                depth=10,
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
            )
            self._seen[name] = set()
            self._subs[name] = self.create_subscription(
                GoalStatusArray, name,
                lambda msg, topic=name: self._on_status(topic, msg), qos,
            )
            self.get_logger().info(f"Watching {name}")

        # Also retry queued work in case the service came up late
        self._pump()

    # status handling 

    def _on_status(self, topic: str, msg: GoalStatusArray) -> None:
        first = topic not in self._primed
        self._primed.add(topic)
        seen = self._seen[topic]

        for status in msg.status_list:
            if status.status not in STATUS_NAMES and status.status != GoalStatus.STATUS_SUCCEEDED:
                continue  # not terminal
            goal_id = bytes(status.goal_info.goal_id.uuid)
            if goal_id in seen:
                continue
            seen.add(goal_id)
            if len(seen) > 5000:  # bound memory over long runs
                seen.clear()
                seen.add(goal_id)
            if first:
                continue  # latched history from before we started
            if status.status == GoalStatus.STATUS_ABORTED or (
                self._on_canceled and status.status == GoalStatus.STATUS_CANCELED
            ):
                action = topic.removesuffix("/_action/status")
                word = STATUS_NAMES[status.status]
                context = f"action {action} {word} (goal {goal_id.hex()[:8]})"
                self.get_logger().warn(f"Failure detected: {context}")
                self._enqueue(context)

    # VLM call plumbing 

    def _enqueue(self, context: str) -> None:
        with self._lock:
            if len(self._pending) >= self._max_queue:
                dropped = self._pending.popleft()
                self.get_logger().warn(f"Report queue full; dropping oldest: {dropped}")
            self._pending.append(context)
        self._pump()

    def _pump(self) -> None:
        with self._lock:
            if self._inflight is not None or not self._pending:
                return
            if not self._client.service_is_ready():
                self.get_logger().warn(
                    f"{self._service_name} not available yet; will retry "
                    f"({len(self._pending)} report(s) queued)",
                    throttle_duration_sec=30.0,
                )
                return  # the rescan timer calls _pump() again
            context = self._pending.popleft()
            req = VlmAnalyze.Request()
            req.prompt = self._prompt
            req.context = context
            req.save = True
            future = self._client.call_async(req)
            self._inflight = future
        # Outside the lock: if the future is somehow already done, the callback runs inline and re-enters _pump, which needs the lock
        future.add_done_callback(lambda fut, ctx=context: self._on_done(ctx, fut))

    def _on_done(self, context: str, fut) -> None:
        try:
            res = fut.result()
            if res.success:
                self.get_logger().info(f"Incident report for '{context}': {res.report_path}")
            else:
                self.get_logger().error(f"Analysis failed for '{context}': {res.error}")
        except Exception as e:  # noqa: BLE001
            self.get_logger().error(f"Service call failed for '{context}': {e}")
        with self._lock:
            self._inflight = None
        self._pump()


def main() -> None:
    rclpy.init()
    node = ActionFailMonitor()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
