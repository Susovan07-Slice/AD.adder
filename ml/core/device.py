"""Hardware device detection, CPU fallback, and mixed-precision helpers."""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from typing import Any, Literal

import torch


@dataclass(frozen=True)
class DeviceInfo:
    """Snapshot of the selected compute device and capabilities."""

    device_type: Literal["cuda", "cpu"]
    device_name: str
    cuda_available: bool
    vram_total_gb: float | None
    use_mixed_precision: bool
    recommended_batch_size: int


class DeviceManager:
    """Manage GPU/CPU selection, mixed precision, and memory cleanup."""

    def __init__(
        self,
        requested_device: Literal["auto", "cuda", "cpu"] = "auto",
        use_mixed_precision: bool = True,
        gpu_batch_size: int = 32,
        cpu_batch_size: int = 8,
    ) -> None:
        cuda_ok = bool(torch.cuda.is_available())
        if requested_device == "cuda" and cuda_ok:
            selected: Literal["cuda", "cpu"] = "cuda"
        elif requested_device == "auto" and cuda_ok:
            selected = "cuda"
        else:
            selected = "cpu"

        if selected == "cuda":
            props = torch.cuda.get_device_properties(0)
            name = props.name
            vram_gb: float | None = round(props.total_memory / (1024**3), 2)
            amp = bool(use_mixed_precision)
            batch_size = gpu_batch_size
        else:
            name = "CPU"
            vram_gb = None
            amp = False
            batch_size = cpu_batch_size

        self.info = DeviceInfo(
            device_type=selected,
            device_name=name,
            cuda_available=cuda_ok,
            vram_total_gb=vram_gb,
            use_mixed_precision=amp,
            recommended_batch_size=batch_size,
        )
        self.torch_device = torch.device(selected)

    def autocast_context(self) -> AbstractContextManager[Any]:
        """Return an FP16 autocast context on CUDA or a no-op context on CPU."""
        if self.info.device_type == "cuda" and self.info.use_mixed_precision:
            return torch.amp.autocast(device_type="cuda", dtype=torch.float16)
        return nullcontext()

    def clear_cache(self) -> None:
        """Release cached CUDA allocator memory when running on GPU."""
        if self.info.device_type == "cuda":
            torch.cuda.empty_cache()

    def vram_allocated_mb(self) -> float:
        """Return currently allocated CUDA memory in megabytes (0.0 on CPU)."""
        if self.info.device_type != "cuda":
            return 0.0
        return round(torch.cuda.memory_allocated(0) / (1024**2), 2)
