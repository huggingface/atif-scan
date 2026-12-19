"""Public Python API for composing ATIF review checks."""

from .checks import CheckSpec, Context, Detection, Detector, Severity, Status
from .data.loader import TraceError, parse_trace
from .data.model import Channel, Content, Locator, Observation, Step, Surface, ToolCall, Trace
from .detectors import (
    ObservationDetector,
    RegexDetector,
    SurfaceDetector,
    TraceCheck,
    builtin_detectors,
)
from .engine import Assessment, Engine
from .output.document import document, report, to_json
from .output.text import to_text
from .reader import load_bytes, load_trace
from .rules import All, Allowance, AnyOf, Not, Ref, Requires, Rule

__all__ = [
    "All",
    "Allowance",
    "AnyOf",
    "Assessment",
    "Channel",
    "CheckSpec",
    "Content",
    "Context",
    "Detection",
    "Detector",
    "Engine",
    "Locator",
    "Not",
    "Observation",
    "ObservationDetector",
    "Ref",
    "RegexDetector",
    "Requires",
    "Rule",
    "Severity",
    "Status",
    "Step",
    "Surface",
    "SurfaceDetector",
    "ToolCall",
    "Trace",
    "TraceCheck",
    "TraceError",
    "builtin_detectors",
    "document",
    "load_bytes",
    "load_trace",
    "parse_trace",
    "report",
    "to_json",
    "to_text",
]
