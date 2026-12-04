"""Read system-wide dedicated GPU usage on Windows, including other processes."""

import ctypes
import re
import subprocess
import sys
from ctypes import wintypes
from typing import Optional
from uuid import UUID


MIB = 1024 * 1024
DXGI_ERROR_NOT_FOUND = 0x887A0002


class AdapterDescription(ctypes.Structure):
    _fields_ = [
        ("description", wintypes.WCHAR * 128),
        ("vendor_id", wintypes.UINT),
        ("device_id", wintypes.UINT),
        ("subsystem_id", wintypes.UINT),
        ("revision", wintypes.UINT),
        ("dedicated_video_memory", ctypes.c_size_t),
        ("dedicated_system_memory", ctypes.c_size_t),
        ("shared_system_memory", ctypes.c_size_t),
        ("luid_low", wintypes.DWORD),
        ("luid_high", wintypes.LONG),
        ("flags", wintypes.UINT),
    ]


def _com_method(pointer, index, result, *args):
    vtable = ctypes.cast(pointer, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    return ctypes.WINFUNCTYPE(result, ctypes.c_void_p, *args)(vtable[index])


def _release(pointer):
    _com_method(pointer, 2, wintypes.ULONG)(pointer)


def _adapter_descriptions():
    # IID_IDXGIFactory1 in little-endian GUID byte order.
    iid = (ctypes.c_ubyte * 16).from_buffer_copy(UUID("770aae78-f26f-4dba-a829-253c83d1b387").bytes_le)
    create_factory = ctypes.WinDLL("dxgi.dll").CreateDXGIFactory1
    create_factory.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    create_factory.restype = ctypes.c_long
    factory = ctypes.c_void_p()
    if create_factory(ctypes.byref(iid), ctypes.byref(factory)) != 0:
        return []

    descriptions = []
    try:
        # IDXGIFactory1::EnumAdapters1 follows the inherited IDXGIFactory methods.
        enum_adapters = _com_method(factory, 12, ctypes.c_long, wintypes.UINT, ctypes.POINTER(ctypes.c_void_p))
        for index in range(64):
            adapter = ctypes.c_void_p()
            status = enum_adapters(factory, index, ctypes.byref(adapter))
            if status & 0xffffffff == DXGI_ERROR_NOT_FOUND:
                return descriptions
            if status != 0:
                return []
            try:
                desc = AdapterDescription()
                # IDXGIAdapter1::GetDesc1 follows the inherited IDXGIAdapter methods.
                get_desc = _com_method(adapter, 10, ctypes.c_long, ctypes.POINTER(AdapterDescription))
                if get_desc(adapter, ctypes.byref(desc)) != 0:
                    return []
                descriptions.append(desc)
            finally:
                _release(adapter)
    finally:
        _release(factory)
    return []


def _normalize(description):
    return re.sub(r"[^a-z0-9]+", "", description.casefold())


def dedicated_free_mib(description: str, total_mib: int) -> Optional[int]:
    """Return physical dedicated VRAM minus Windows' system-wide usage, when identifiable."""
    if sys.platform != "win32" or total_mib <= 0:
        return None
    try:
        adapters = [adapter for adapter in _adapter_descriptions()
                    if _normalize(adapter.description) == _normalize(description)]
        if len(adapters) != 1 or not adapters[0].dedicated_video_memory:
            return None
        adapter = adapters[0]
        luid = f"luid_0x{adapter.luid_high & 0xffffffff:08x}_0x{adapter.luid_low:08x}"
        # Read only this adapter. The instance names include its LUID and physical node.
        command = ("$ErrorActionPreference='Stop'; "
                   "$rows=@(Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory "
                   f"| Where-Object {{$_.Name -eq '{luid}_phys_0'}}); "
                   "if ($rows.Count -eq 1) { $rows[0].DedicatedUsage }")
        query = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command],
                               capture_output=True, text=True, check=True, timeout=8,
                               creationflags=subprocess.CREATE_NO_WINDOW)
        dedicated_total = min(total_mib * MIB, adapter.dedicated_video_memory)
        dedicated_used = int(query.stdout.strip())
        if dedicated_used >= 0:
            return max(0, (dedicated_total - dedicated_used) // MIB)
    except (AttributeError, OSError, ValueError, subprocess.SubprocessError):
        pass
    return None
