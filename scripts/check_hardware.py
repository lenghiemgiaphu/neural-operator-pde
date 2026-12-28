"""Print GPU, RAM, CPU and disk facts to copy into docs/decisions.md."""
import json
import os
import platform
import shutil

import psutil
import torch

info = {
    "os": platform.platform(),
    "python": platform.python_version(),
    "torch": torch.__version__,
    "cpu_logical": os.cpu_count(),
    "ram_total_gb": round(psutil.virtual_memory().total / 2**30, 1),
    "ram_free_gb": round(psutil.virtual_memory().available / 2**30, 1),
    "disk_free_gb": round(shutil.disk_usage(".").free / 2**30, 1),
    "cuda": torch.cuda.is_available(),
}
if info["cuda"]:
    p = torch.cuda.get_device_properties(0)
    info["gpu"] = p.name
    info["vram_gb"] = round(p.total_memory / 2**30, 1)
print(json.dumps(info, indent=2))
