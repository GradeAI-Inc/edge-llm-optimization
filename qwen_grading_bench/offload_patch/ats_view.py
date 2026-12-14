"""Zero-copy CUDA view of any host tensor on ATS systems (GB10/GH200), via DLPack.

GPU kernels dereference the host virtual address directly; the OS services page
faults, so the backing memory may be pageable, file-backed, or swapped out.
"""
import ctypes
import torch

class _DLDevice(ctypes.Structure):
    _fields_ = [("device_type", ctypes.c_int), ("device_id", ctypes.c_int)]

class _DLDataType(ctypes.Structure):
    _fields_ = [("code", ctypes.c_uint8), ("bits", ctypes.c_uint8), ("lanes", ctypes.c_uint16)]

class _DLTensor(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("device", _DLDevice), ("ndim", ctypes.c_int),
                ("dtype", _DLDataType), ("shape", ctypes.POINTER(ctypes.c_int64)),
                ("strides", ctypes.POINTER(ctypes.c_int64)), ("byte_offset", ctypes.c_uint64)]

_DELETER = ctypes.CFUNCTYPE(None, ctypes.c_void_p)

class _DLManagedTensor(ctypes.Structure):
    _fields_ = [("dl_tensor", _DLTensor), ("manager_ctx", ctypes.c_void_p), ("deleter", _DELETER)]

_keep = []          # host tensors + ctypes structs live for the process lifetime (weights never free)
_noop = _DELETER(lambda p: None)
_PyCapsule_New = ctypes.pythonapi.PyCapsule_New
_PyCapsule_New.restype = ctypes.py_object
_PyCapsule_New.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]


def ats_cuda_view(host: torch.Tensor, device_id: int = 0) -> torch.Tensor:
    assert host.device.type == "cpu" and host.is_contiguous()
    flat = host.view(-1).view(torch.uint8)
    n = flat.numel()
    shape = (ctypes.c_int64 * 1)(n)
    m = _DLManagedTensor()
    m.dl_tensor.data = flat.data_ptr()
    m.dl_tensor.device = _DLDevice(2, device_id)          # kDLCUDA
    m.dl_tensor.ndim = 1
    m.dl_tensor.dtype = _DLDataType(1, 8, 1)               # uint8
    m.dl_tensor.shape = shape
    m.dl_tensor.strides = None
    m.dl_tensor.byte_offset = 0
    m.deleter = _noop
    _keep.append((host, shape, m))
    cap = _PyCapsule_New(ctypes.addressof(m), b"dltensor", None)
    return torch.from_dlpack(cap).view(host.dtype).view(host.shape)
