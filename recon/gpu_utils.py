# -*- coding: utf-8 -*-
"""GPU capability probe and lightweight helpers.

The current PyCOLMAP wheel is CPU-only (`pycolmap.has_cuda == False`), so SfM
feature extraction / matching / BA stay on CPU.  The CPU plane-sweep MVS is the
dominant cost in this project and is implemented again with PyTorch CUDA in
`mvs.py`; this module only reports what is available.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class GpuInfo:
    available: bool = False
    torch_available: bool = False
    name: str = ""
    cuda_version: str = ""
    torch_version: str = ""
    total_memory_gb: float = 0.0
    reason: str = ""

    @property
    def short_name(self) -> str:
        if not self.available:
            return "CPU"
        name = self.name.replace("NVIDIA GeForce ", "")
        return name.strip() or "CUDA GPU"


@lru_cache(maxsize=1)
def probe_gpu() -> GpuInfo:
    try:
        import torch
    except Exception as exc:
        return GpuInfo(reason=f"未安装 PyTorch：{exc}")
    if not torch.cuda.is_available():
        return GpuInfo(torch_available=True,
                       torch_version=torch.__version__,
                       reason="PyTorch 未检测到可用的 CUDA 设备")
    try:
        props = torch.cuda.get_device_properties(0)
        return GpuInfo(
            available=True,
            torch_available=True,
            name=torch.cuda.get_device_name(0),
            cuda_version=str(torch.version.cuda or ""),
            torch_version=torch.__version__,
            total_memory_gb=round(float(props.total_memory) / 1024 ** 3, 1),
        )
    except Exception as exc:
        return GpuInfo(torch_available=True,
                       torch_version=torch.__version__,
                       reason=f"CUDA 设备查询失败：{exc}")
