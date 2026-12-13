"""gauss-gate: Zero-sync GPU Gaussian manifold, dynamic CUSUM detection, and orthogonal counter-steering."""

from gauss_gate.architectures import (
    ResolvedLayer,
    detect_architecture,
    get_decoder_layers,
    get_module_device_and_dtype,
    resolve_eos_token_id,
    resolve_target_layer,
)
from gauss_gate.dynamic_detector import (
    DetectorConfig,
    DetectorStepResult,
    DynamicCUSUMDetector,
    GateAction,
)
from gauss_gate.engine import (
    GaussGateEngine,
    GenerationReport,
    collect_layer_activations,
)
from gauss_gate.manifold import GaussianManifold, ManifoldScores
from gauss_gate.steering import (
    GaussGateLogitsProcessor,
    OrthogonalCounterSteerer,
    SteeringConfig,
)

__all__ = [
    "DetectorConfig",
    "DetectorStepResult",
    "DynamicCUSUMDetector",
    "GateAction",
    "GaussGateEngine",
    "GaussGateLogitsProcessor",
    "GaussianManifold",
    "GenerationReport",
    "ManifoldScores",
    "OrthogonalCounterSteerer",
    "ResolvedLayer",
    "SteeringConfig",
    "collect_layer_activations",
    "detect_architecture",
    "get_decoder_layers",
    "get_module_device_and_dtype",
    "resolve_eos_token_id",
    "resolve_target_layer",
]
