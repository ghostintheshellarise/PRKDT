"""Compute backends for PRKDT (NumPy CPU, MLX Apple Silicon)."""

from __future__ import annotations

from typing import Literal, Optional

BackendName = Literal["auto", "numpy", "mlx"]


def mlx_available() -> bool:
    try:
        import mlx.core as mx  # noqa: F401

        return True
    except Exception:
        return False


def resolve_backend(name: BackendName = "auto") -> Literal["numpy", "mlx"]:
    if name == "numpy":
        return "numpy"
    if name == "mlx":
        if not mlx_available():
            raise ImportError(
                "backend='mlx' requested but mlx is not installed. "
                "On Apple Silicon: pip install 'prkdt[mlx]' or pip install mlx"
            )
        return "mlx"
    # auto
    return "mlx" if mlx_available() else "numpy"


def mlx_device_info() -> Optional[dict]:
    if not mlx_available():
        return None
    import mlx.core as mx

    info: dict = {
        "default_device": str(mx.default_device()),
        "metal_available": mx.metal.is_available() if hasattr(mx, "metal") else None,
    }
    try:
        info["gpu_available"] = mx.is_available(mx.gpu)
    except Exception:
        info["gpu_available"] = None
    return info


__all__ = ["BackendName", "mlx_available", "resolve_backend", "mlx_device_info"]
