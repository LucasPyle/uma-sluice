"""uma-sluice: Cross-process Apple Silicon unified memory broker & GPU wired-budget splitter."""

from .calibrate import CalibratedKVProfile, ProfileRegistry, calibrate_callable, config_fingerprint, fit_kv_samples
from .client import AsyncBroker, AsyncLease, Broker, Lease
from .daemon import SluiceDaemon, __version__, default_socket_path
from .engine import AdmissionOutcome, SluiceEngine
from .gate import GateConfig, SluiceGateServer
from .kv import KVEstimate, MODEL_PRESETS, estimate_kv_from_config, estimate_kv_from_file, estimate_kv_from_preset
from .privacy import (
    BACKEND_CAPABILITIES,
    IsolationReceipt,
    PrivacyMode,
    TemplateVerification,
    derive_principal_salt,
    prepare_isolated_request,
    validate_allowlist,
    verify_template_nonce_position,
)
from .types import (
    AdmissionDenied,
    BrokerUnavailable,
    Budgets,
    LeaseRecord,
    PressureLevel,
    Priority,
    ProcessIdentity,
    ReclaimCommand,
    ReclaimLevel,
    SluiceError,
    TelemetrySnapshot,
    ThermalState,
)
from .units import GB, GIB, KB, KIB, MB, MIB, TB, TIB, format_bytes, gb_to_bytes, gib_to_bytes, parse_bytes

GiB = GIB
MiB = MIB
KiB = KIB
TiB = TIB

__all__ = [
    "__version__",
    "AdmissionDenied",
    "AdmissionOutcome",
    "AsyncBroker",
    "AsyncLease",
    "BACKEND_CAPABILITIES",
    "Broker",
    "BrokerUnavailable",
    "Budgets",
    "CalibratedKVProfile",
    "GB",
    "GIB",
    "GateConfig",
    "GiB",
    "IsolationReceipt",
    "KB",
    "KIB",
    "KVEstimate",
    "KiB",
    "Lease",
    "LeaseRecord",
    "MB",
    "MIB",
    "MODEL_PRESETS",
    "MiB",
    "PressureLevel",
    "Priority",
    "PrivacyMode",
    "ProcessIdentity",
    "ProfileRegistry",
    "ReclaimCommand",
    "ReclaimLevel",
    "SluiceDaemon",
    "SluiceEngine",
    "SluiceError",
    "SluiceGateServer",
    "TB",
    "TIB",
    "TelemetrySnapshot",
    "TemplateVerification",
    "ThermalState",
    "TiB",
    "calibrate_callable",
    "config_fingerprint",
    "default_socket_path",
    "derive_principal_salt",
    "estimate_kv_from_config",
    "estimate_kv_from_file",
    "estimate_kv_from_preset",
    "fit_kv_samples",
    "format_bytes",
    "gb_to_bytes",
    "gib_to_bytes",
    "parse_bytes",
    "prepare_isolated_request",
    "validate_allowlist",
    "verify_template_nonce_position",
]
