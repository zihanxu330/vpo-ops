"""Small synchronous driver interface. Device 0, one calling thread per detector."""
from contextlib import ExitStack
import ctypes as ct
import ctypes.util
import os
import sys
import threading
from time import perf_counter_ns
from .build import read_module

P = ct.c_void_p
U = ct.c_uint
I = ct.c_int
Z = ct.c_size_t
S = ct.c_char_p
REF = ct.byref
LAUNCH = (P, U, U, U, U, U, U, U, P, P, P)


def _library(hip):
    if sys.platform == "win32" and not hip:
        return ct.WinDLL("nvcuda.dll")
    if not hip:
        return ct.CDLL("libcuda.so.1")
    override = os.environ.get("VPO_HIP_LIBRARY")
    if override:
        return ct.CDLL(override)
    if sys.platform == "win32":
        names = ["amdhip64_7.dll", "amdhip64_6.dll", "amdhip64.dll"]
    else:
        names = [ctypes.util.find_library("amdhip64"), "/opt/rocm/lib/libamdhip64.so",
                 "libamdhip64.so"]
    for name in filter(None, names):
        try:
            return ct.CDLL(name)
        except OSError:
            continue
    raise RuntimeError("No HIP runtime found. Set VPO_HIP_LIBRARY to libamdhip64.so")


class Device:
    def __init__(self, backend):
        if ct.sizeof(P) != 8 or sys.byteorder != "little":
            raise RuntimeError("GPU requires a little-endian 64-bit host")
        image = ct.create_string_buffer(read_module(backend))
        self.hip = backend == "hip"
        self.lib = _library(self.hip)
        self.owner = threading.get_ident()
        self.module, self.kernel = P(), P()
        self.buffer, self.capacity = P(), 0
        with ExitStack() as undo:
            if self.hip:
                self._call("hipInit", (U,), 0)
                previous = I()
                self._call("hipGetDevice", (P,), REF(previous))
                self._call("hipSetDevice", (I,), 0)
                undo.callback(self._call, "hipSetDevice", (I,), previous)
                self.prefix = "hip"
            else:
                self._call("cuInit", (U,), 0)
                context = P()
                self._call("cuDevicePrimaryCtxRetain", (P, I), REF(context), 0)
                undo.callback(self._call, "cuDevicePrimaryCtxRelease_v2", (I,), 0)
                self._call("cuCtxPushCurrent_v2", (P,), context)
                undo.callback(self._call, "cuCtxPopCurrent_v2", (P,), REF(P()))
                self.context = context
                self.prefix = "cu"
            self._call(self.prefix + "ModuleLoadData", (P, P), REF(self.module), image)
            undo.callback(self._call, self.prefix + "ModuleUnload", (P,), self.module)
            self._call(self.prefix + "ModuleGetFunction", (P, P, S),
                       REF(self.kernel), self.module, b"vpo_ghost")
            undo.callback(self._free)
            self.cleanup = undo.pop_all()

    def _call(self, name, signature, *args):
        fn = getattr(self.lib, name)
        fn.argtypes = signature
        fn.restype = I
        status = fn(*args)
        if status:
            if self.hip:
                describe = self.lib.hipGetErrorString
                describe.argtypes, describe.restype = (I,), S
                message = describe(status)
            else:
                detail = S()
                self.lib.cuGetErrorString(status, REF(detail))
                message = detail.value
            raise RuntimeError(f"{name} failed ({status}): {message!r}")

    def _free(self):
        if self.buffer:
            self._call("hipFree" if self.hip else "cuMemFree_v2", (P,), self.buffer)
            self.buffer, self.capacity = P(), 0

    def _check_thread(self):
        if threading.get_ident() != self.owner:
            raise RuntimeError("Device must be used and closed on its owning thread")

    def info(self):
        self._check_thread()
        name, version = ct.create_string_buffer(256), I()
        self._call(self.prefix + "DeviceGetName", (P, I, I), name, len(name), 0)
        query = "hipRuntimeGetVersion" if self.hip else "cuDriverGetVersion"
        self._call(query, (P,), REF(version))
        return {"device": name.value.decode("utf-8", "replace"), "version_api": query,
                "version_value": version.value}

    def _events(self):
        if not hasattr(self, "events"):
            destroy = "hipEventDestroy" if self.hip else "cuEventDestroy_v2"
            create = "hipEventCreateWithFlags" if self.hip else "cuEventCreate"
            events = P(), P()
            for e in events:
                self._call(create, (P, U), REF(e), 0)
                self.cleanup.callback(self._call, destroy, (P,), e)
            self.events = events
        return self.events

    def launch(self, buf, first, words, timings=None):
        self._check_thread()
        if self.hip:
            current = I()
            self._call("hipGetDevice", (P,), REF(current))
            if current.value != 0:
                raise RuntimeError("HIP device changed during detector lifetime")
        else:
            current = P()
            self._call("cuCtxGetCurrent", (P,), REF(current))
            if current.value != self.context.value:
                raise RuntimeError("CUDA context changed during detector lifetime")
        if buf.nbytes > self.capacity:
            self._free()
            self._call("hipMalloc" if self.hip else "cuMemAlloc_v2",
                       (P, Z), REF(self.buffer), buf.nbytes)
            self.capacity = buf.nbytes
        if timings is not None:
            start, end = self._events()
            t0 = perf_counter_ns()
        if self.hip:
            self._call("hipMemcpy", (P, P, Z, I), self.buffer, buf.ctypes.data, buf.nbytes, 1)
        else:
            self._call("cuMemcpyHtoD_v2", (P, P, Z), self.buffer, buf.ctypes.data, buf.nbytes)
        if timings is not None:
            timings["upload_call_ms"] = (perf_counter_ns() - t0) / 1e6
        count = len(buf) - first
        params = (self.buffer, U(first), U(words), U(count))
        argv = (P * len(params))(*(ct.addressof(value) for value in params))
        entry = "hipModuleLaunchKernel" if self.hip else "cuLaunchKernel"
        if timings is not None:
            self._call(self.prefix + "EventRecord", (P, P), start, None)
        self._call(entry, LAUNCH, self.kernel, (count + 255) // 256, 1, 1,
                   256, 1, 1, 0, None, argv, None)
        if timings is not None:
            self._call(self.prefix + "EventRecord", (P, P), end, None)
            self._call(self.prefix + "EventSynchronize", (P,), end)
            elapsed = ct.c_float()
            self._call(self.prefix + "EventElapsedTime", (P, P, P), REF(elapsed), start, end)
            timings["kernel_event_ms"] = elapsed.value
            t0 = perf_counter_ns()
        # Synchronous copy waits for completion and propagates device faults.
        host = buf.ctypes.data + 4 * first
        device = self.buffer.value + 4 * first
        if self.hip:
            self._call("hipMemcpy", (P, P, Z, I), host, device, count * 4, 2)
        else:
            self._call("cuMemcpyDtoH_v2", (P, P, Z), host, device, count * 4)
        if timings is not None:
            timings["download_call_ms"] = (perf_counter_ns() - t0) / 1e6

    def close(self):
        self._check_thread()
        self.cleanup.close()
