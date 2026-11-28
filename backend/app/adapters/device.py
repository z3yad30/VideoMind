import logging

logger = logging.getLogger(__name__)


def resolve_torch_device(requested: str | None) -> str | None:
    """Map the EMBED_DEVICE setting to a value accepted by sentence-transformers.

    Returns None for "auto" so the library picks the best available device. An explicit
    CUDA request falls back to CPU, with a warning, when PyTorch cannot see a CUDA GPU
    (for example, when the CPU-only PyTorch build is installed).
    """
    value = (requested or "auto").strip().casefold()
    if value in {"", "auto"}:
        return None
    if value.startswith("cuda"):
        try:
            import torch

            available = bool(torch.cuda.is_available())
        except ImportError:
            available = False
        if not available:
            logger.warning(
                "EMBED_DEVICE=%s requested but PyTorch cannot use a CUDA GPU "
                "(CPU-only build or missing driver); using cpu",
                value,
            )
            return "cpu"
    return value
