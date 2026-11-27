"""refcnt_eviction — reference-count-aware KV cache eviction for prefix caching."""

from .metrics import eviction_efficiency
from .policy import RefCntAwarePolicy

__version__ = "0.1.0"

__all__ = ["RefCntAwarePolicy", "eviction_efficiency", "__version__"]
