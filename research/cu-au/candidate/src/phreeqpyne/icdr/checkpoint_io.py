"""JSON publication resilient to transient Windows file sharing conflicts."""
from __future__ import annotations
import json
import os
from pathlib import Path
import time
import uuid


def open_shared_binary(path):
    """Request delete sharing and close promptly; publication also retries."""
    if os.name != 'nt':
        return open(path, 'rb')
    import ctypes
    from ctypes import wintypes
    import msvcrt
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                       wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    create.restype = wintypes.HANDLE
    handle = create(str(Path(path).resolve()), 0x80000000, 7, None, 3, 0x80, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except BaseException:
        close = kernel.CloseHandle
        close.argtypes = [wintypes.HANDLE]
        close(handle)
        raise
    return os.fdopen(fd, 'rb')


def read_json_shared(path):
    with open_shared_binary(path) as stream:
        return json.loads(stream.read().decode('utf-8-sig'))


def atomic_json(path, data):
    """Retry publication only; never retry a numerical step or alter its state."""
    path = Path(path)
    pending = path.with_name(f'.{path.stem}.{os.getpid()}.{uuid.uuid4().hex}.pending')
    pending.write_text(json.dumps(data, ensure_ascii=False), encoding='utf8')
    delays = (.02, .04, .08, .16, .32, .5, .5)
    for attempt in range(len(delays) + 1):
        try:
            os.replace(pending, path)
            return
        except OSError as error:
            if getattr(error, 'winerror', None) not in (5, 32, 33) or attempt == len(delays):
                raise
            time.sleep(delays[attempt])
