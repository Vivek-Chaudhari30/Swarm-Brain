"""Export the shared actor to ONNX for onboard / ground-station deployment.

TODO(Phase 4): trace the actor with fixed K and M, export with opset >= 17, verify against
onnxruntime, and feed the ROS 2 / Crazyswarm2 (or cflib) bridge.
"""


def export_onnx(*args: object, **kwargs: object) -> None:
    """Not implemented until Phase 4."""
    raise NotImplementedError("ONNX export is planned for Phase 4.")
