"""uma-sluice: Cross-process Apple Silicon unified memory broker & GPU wired-budget splitter."""

from .client import AsyncBroker, AsyncLease, Broker, Lease
from .daemon import SluiceDaemon, __version__, default_socket_path
from .engine import AdmissionOutcome, SluiceEngine
from .kv import KVEstimate, estimate_kv_from_config, estimate_kv_from_file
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
    "Broker",
    "BrokerUnavailable",
    "Budgets",
    "GB",
    "GIB",
    "GiB",
    "KB",
    "KIB",
    "KiB",
    "KVEstimate",
    "Lease",
    "LeaseRecord",
    "MB",
    "MIB",
    "MiB",
    "PressureLevel",
    "Priority",
    "ProcessIdentity",
    "ReclaimCommand",
    "ReclaimLevel",
    "SluiceDaemon",
    "SluiceEngine",
    "SluiceError",
    "TB",
    "TIB",
    "TiB",
    "TelemetrySnapshot",
    "default_socket_path",
    "estimate_kv_from_config",
    "estimate_kv_from_file",
    "format_bytes",
    "gb_to_bytes",
    "gib_to_bytes",
    "parse_bytes",
]
