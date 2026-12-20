"""gauss-gate: Multi-layer residual stream Gaussian manifold, CUSUM trajectory detection, and orthogonal counter-steering."""

__version__ = "0.2.0"

from gauss_gate.architectures import (
    ResolvedLayer,
    detect_architecture,
    get_decoder_layers,
    get_module_device_and_dtype,
    resolve_eos_token_id,
    resolve_target_layer,
)
from gauss_gate.baselines import (
    BaselineRunResult,
    CentroidDistanceDetector,
    MultiLayerSingleStepMahalanobis,
    SingleStepMahalanobisDetector,
    SupervisedLinearProbe,
    SurfaceTextHeuristicDetector,
)
from gauss_gate.config import (
    AggregationMode,
    GaussGateConfig,
    split_benign_indices,
)
from gauss_gate.controller import (
    GateDecision,
    GenerationReport as ControllerGenerationReport,
    InStreamGateController,
    MultiLayerGateController,
    StepTelemetry,
    conformal_quantile_threshold,
)
from gauss_gate.deconfounded import (
    DeconfoundedGateConfig,
    DeconfoundedReport,
    DeconfoundedSubspaceGate,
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
from gauss_gate.hf_runtime import (
    GaussGateHFRunner,
    collect_multilayer_activations,
)
from gauss_gate.manifold import (
    GaussianManifold,
    ManifoldScores,
    MultiLayerGaussianManifold,
    MultiLayerManifoldScores,
    resolve_default_layers,
)
from gauss_gate.steering import (
    GaussGateLogitsProcessor,
    OrthogonalCounterSteerer,
    SteeringConfig,
)

__all__ = [
    "__version__",
    "AggregationMode",
    "BaselineRunResult",
    "CentroidDistanceDetector",
    "ControllerGenerationReport",
    "DeconfoundedGateConfig",
    "DeconfoundedReport",
    "DeconfoundedSubspaceGate",
    "DetectorConfig",
    "DetectorStepResult",
    "DynamicCUSUMDetector",
    "GateAction",
    "GateDecision",
    "GaussGateConfig",
    "GaussGateEngine",
    "GaussGateHFRunner",
    "GaussGateLogitsProcessor",
    "GaussianManifold",
    "GenerationReport",
    "InStreamGateController",
    "ManifoldScores",
    "MultiLayerGateController",
    "MultiLayerGaussianManifold",
    "MultiLayerManifoldScores",
    "MultiLayerSingleStepMahalanobis",
    "OrthogonalCounterSteerer",
    "ResolvedLayer",
    "SingleStepMahalanobisDetector",
    "SteeringConfig",
    "StepTelemetry",
    "SupervisedLinearProbe",
    "SurfaceTextHeuristicDetector",
    "collect_layer_activations",
    "collect_multilayer_activations",
    "conformal_quantile_threshold",
    "detect_architecture",
    "get_decoder_layers",
    "get_module_device_and_dtype",
    "resolve_default_layers",
    "resolve_eos_token_id",
    "resolve_target_layer",
    "split_benign_indices",
]
