"""Select one GPU and measure a LingLoop memory plan before starting the server."""

import csv
import json
import os
import platform
import re
import subprocess
from dataclasses import dataclass

MIB = 1024 * 1024
RESERVE_MIB = 256
DEVICE_LINE = re.compile(r"^\s*(\w+): (.*) \((\d+) MiB, (\d+) MiB free\)\s*$")
DEVICE_PREFIXES = ("CUDA", "ROCm", "HIP", "Vulkan", "MTL")
MEASURE_MARKER = "cmd_child_to_router:state:"


class PlanError(ValueError):
    pass


@dataclass(frozen=True)
class Device:
    name: str
    description: str
    total_mib: int
    free_mib: int

    @property
    def unified(self):
        return self.name.startswith("MTL") and (
            self.description.casefold().startswith("apple ") or platform.machine().lower() in ("arm64", "aarch64")
        )


def select_device(binary, requested):
    result = subprocess.run([str(binary), "--list-devices"], capture_output=True, text=True, check=True)
    devices = []
    for line in result.stdout.splitlines():
        match = DEVICE_LINE.match(line)
        if match and match[1].startswith(DEVICE_PREFIXES) and (requested is None or requested == match[1]):
            devices.append(Device(match[1], match[2], int(match[3]), int(match[4])))
    if not devices:
        reason = f"GPU {requested} is unavailable" if requested else "No supported GPU found"
        raise ValueError(f"{reason}. Run lingloop devices to list available GPUs.")
    return max(devices, key=lambda device: available_mib(device))


def physical_unified_mib(device):
    if device.unified:
        try:
            return int(subprocess.check_output(["/usr/sbin/sysctl", "-n", "hw.memsize"], text=True)) // MIB
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    return device.total_mib


def preferred_quant(device):
    small = physical_unified_mib(device) <= (12 if device.unified else 8) * 1024
    return "iq3" if small else "q4"


def nvidia_free_mib(description):
    # NVML includes other desktop clients that CUDA inside WSL may miss.
    try:
        report = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.free", "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.DEVNULL, timeout=5,
        )
        name = description.casefold().removeprefix("nvidia ")
        matches = [int(free) for model, free in csv.reader(report.splitlines(), skipinitialspace=True)
                   if model.casefold().removeprefix("nvidia ") == name]
        return min(matches, default=None)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def available_mib(device):
    system_free = None
    if os.name == "nt":
        from .windows_gpu import dedicated_free_mib

        system_free = dedicated_free_mib(device.description, device.total_mib)
    if system_free is None and device.name.startswith("CUDA"):
        system_free = nvidia_free_mib(device.description)
    return min(device.free_mib, system_free) if system_free is not None else device.free_mib


def measure(cmd, env, device, host_weight_limit_mib):
    # The pinned server already has an allocation-free measurement worker for
    # its model router. The worker exits without binding the HTTP port.
    probe_env = dict(env, LLAMA_SERVER_ROUTER_PORT="0", LLAMA_SERVER_CHILD_ROLE="measure")
    result = subprocess.run(cmd + ["--offline"], env=probe_env, capture_output=True, text=True,
                            errors="replace", timeout=120)
    for line in result.stdout.splitlines():
        if MEASURE_MARKER not in line:
            continue
        message, _ = json.JSONDecoder().raw_decode(line.split(MEASURE_MARKER, 1)[1].lstrip())
        if message.get("state") != "measuring":
            continue
        payload = message["payload"]
        if payload.get("result") != "measured" or result.returncode:
            raise PlanError(payload.get("error", f"Memory measurement failed ({result.returncode})"))
        buffers = payload["max"]["devices"]
        rows = [row for row in buffers if row["kind"] == "device" and row["name"] == device.name]
        if len(rows) != 1 or rows[0]["model"] <= 0:
            raise PlanError(f"No GPU model placement reported for {device.name}")
        host_weights = sum(row["model"] for row in buffers if row["kind"] != "device")
        if host_weight_limit_mib is not None and host_weights > host_weight_limit_mib * MIB:
            raise PlanError(f"Host model weights exceed the placement allowance on {device.name}")
        row = rows[0]
        required = sum(row[key] for key in ("model", "context", "compute"))
        budget = row["free"] // MIB if row["total"] > 0 else device.free_mib
        context = (row["context"] + MIB - 1) // MIB
        return (required + MIB - 1) // MIB + RESERVE_MIB, budget, context
    detail = result.stderr.strip().splitlines()
    raise PlanError(detail[-1] if detail else f"No memory measurement returned ({result.returncode})")
