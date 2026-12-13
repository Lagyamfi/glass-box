"""Glass Box pipeline: record and validate traces of harness + model behaviour."""
from .trace import SCHEMA_VERSION, Trace

__version__ = "0.1.0"
__all__ = ["SCHEMA_VERSION", "Trace", "__version__"]
