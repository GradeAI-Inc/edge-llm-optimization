"""Storage-backed weight offload for vLLM's prefetch offloader (active when BENCH_MMAP_OFFLOAD_DIR is set).

Offloaded parameters live in files on NVMe instead of pinned RAM. Each one is a MAP_SHARED
mapping (shape/stride metadata, written once at load, then flushed out of the page cache). Before
an offloaded layer runs, its bytes are read with O_DIRECT (parallel, bypassing the page cache so
nothing thrashes) into a pinned staging buffer and copied to the layer's static GPU buffer.
"""
import os

_DIR = os.environ.get("BENCH_MMAP_OFFLOAD_DIR")

if _DIR:
    import ctypes, itertools, sys, threading
    from concurrent.futures import ThreadPoolExecutor

    _libc = ctypes.CDLL("libc.so.6", use_errno=True)
    _libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    _libc.msync.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    _MS_SYNC, _MADV_PAGEOUT = 4, 21
    _PAGE = os.sysconf("SC_PAGE_SIZE")
    _ALIGN = 4096
    _CHUNK = 64 << 20
    _THREADS = int(os.environ.get("BENCH_OFFLOAD_READ_THREADS", "8"))
    _seq = itertools.count()
    _files = {}            # data_ptr of a file-backed tensor -> (path, nbytes)
    _stats = {"bytes": 0, "read_bytes": 0, "read_secs": 0.0}

    def _round(n):
        return (n + _ALIGN - 1) // _ALIGN * _ALIGN

    def _span(t):
        """Elements of backing storage `t` needs for its shape and strides."""
        if t.numel() == 0:
            return 0
        return 1 + sum((s - 1) * st for s, st in zip(t.shape, t.stride()))

    def _file_backed(like):
        """New CPU tensor with the same shape AND strides as `like` (kernels such as DeepGEMM
        require their scale layouts), backed by a shared mmap file."""
        import torch
        nbytes = _span(like) * like.element_size()
        path = os.path.join(_DIR, f"p{os.getpid()}_{next(_seq):06d}.bin")
        flat = torch.from_file(path, shared=True, size=max(nbytes, 1), dtype=torch.uint8)
        t = flat[:nbytes].view(like.dtype).as_strided(like.shape, like.stride())
        _files[t.data_ptr()] = (path, nbytes)
        _stats["bytes"] += nbytes
        return t

    def _flush(t):
        """Write freshly filled pages to NVMe and drop them from RAM."""
        if t.numel() == 0:
            return
        addr = t.data_ptr(); start = addr - addr % _PAGE
        length = addr + _span(t) * t.element_size() - start
        _libc.msync(start, length, _MS_SYNC)
        _libc.madvise(start, length, _MADV_PAGEOUT)

    def _store(src):
        """File-backed copy of `src` (same layout), flushed to NVMe."""
        dst = _file_backed(src)
        dst.copy_(src)
        _flush(dst)
        return dst

    _fds = {}
    _pool = None

    def _read_direct(path, nbytes, dst_u8):
        """O_DIRECT read of the first `nbytes` of `path` into pinned uint8 tensor `dst_u8`."""
        global _pool
        if _pool is None:
            _pool = ThreadPoolExecutor(_THREADS)
        fd = _fds.get(path)
        if fd is None:
            fd = _fds[path] = os.open(path, os.O_RDONLY | os.O_DIRECT)
        n = _round(nbytes)
        mv = memoryview(dst_u8.numpy())

        def read(off):
            want = min(_CHUNK, n - off)
            got = os.preadv(fd, [mv[off:off + want]], off)
            if got < min(want, nbytes - off):
                raise IOError(f"short O_DIRECT read of {path} at {off}: {got}/{want}")

        list(_pool.map(read, range(0, n, _CHUNK)))

    def _patch():
        import time
        import torch
        from vllm.model_executor.offloader import prefetch as P

        def _offload_to_cpu_internal(self):
            param = self._param
            self._cpu_storage = _store(param.data)
            self.offloaded_bytes = _span(self._cpu_storage) * self._cpu_storage.element_size()
            param.data = self._cpu_storage

        def _update_cpu_storage_from_param(self):
            src = self._param.data
            if src.device.type == "cpu" and src.data_ptr() in _files:
                self._cpu_storage = src
                return
            self._cpu_storage = _store(src)

        P._CpuParamOffloader._offload_to_cpu_internal = _offload_to_cpu_internal
        P._CpuParamOffloader._update_cpu_storage_from_param = _update_cpu_storage_from_param

        staging = {}  # two pinned buffers, each sized for the largest offloaded layer

        def _layer_bytes(mod):
            return sum(_round(_span(po._cpu_storage) * po._cpu_storage.element_size())
                       for po in mod._param_offloaders.values())

        def start_onload_to_static(self):
            if not staging:
                size = max(_layer_bytes(m) for m in _all_modules)
                staging["bufs"] = [torch.empty(size, dtype=torch.uint8, pin_memory=True) for _ in range(2)]
                staging["events"] = [None, None]
                staging["next"] = 0
                print(f"[mmap-offload] pid {os.getpid()}: staging 2 x {size/2**30:.2f} GiB pinned",
                      file=sys.stderr, flush=True)
            i = staging["next"]; staging["next"] ^= 1
            buf = staging["bufs"][i]
            if staging["events"][i] is not None:
                staging["events"][i].synchronize()  # last H2D out of this buffer is done

            t0 = time.time(); off = 0; pairs = []
            for po in self._param_offloaders.values():
                cs = po._cpu_storage
                path, nbytes = _files[cs.data_ptr()]
                _read_direct(path, nbytes, buf[off:off + _round(nbytes)])
                pairs.append((po._gpu_buffer, buf[off:off + nbytes].view(cs.dtype).as_strided(cs.shape, cs.stride())))
                off += _round(nbytes)
            _stats["read_bytes"] += off; _stats["read_secs"] += time.time() - t0

            self._prefetch_in_capture = torch.cuda.is_current_stream_capturing()
            fork_event = torch.cuda.Event()
            torch.cuda.current_stream().record_event(fork_event)
            self.copy_stream.wait_event(fork_event)
            with torch.cuda.stream(self.copy_stream):
                for gpu_buffer, host in pairs:
                    gpu_buffer.copy_(host, non_blocking=True)
            self._copy_done_event.record(self.copy_stream)
            ev = torch.cuda.Event(); ev.record(self.copy_stream); staging["events"][i] = ev
            self._event_valid_for_eager = not torch.cuda.is_current_stream_capturing()

        P._ModuleOffloader.start_onload_to_static = start_onload_to_static
        _all_modules = []

        orig_post = P.PrefetchOffloader.post_init

        def post_init(self):
            _all_modules[:] = self.module_offloaders  # orig post_init starts the first prefetches
            out = orig_post(self)
            live = sum(_layer_bytes(m) for m in self.module_offloaders)
            print(f"[mmap-offload] pid {os.getpid()}: {len(self.module_offloaders)} layers, "
                  f"{live/2**30:.1f} GiB on NVMe in {_DIR}", file=sys.stderr, flush=True)

            def report():
                while True:
                    time.sleep(60)
                    b, s = _stats["read_bytes"], _stats["read_secs"]
                    if s:
                        print(f"[mmap-offload] read {b/2**30:.0f} GiB in {s:.0f}s = {b/2**30/s:.1f} GiB/s",
                              file=sys.stderr, flush=True)
            threading.Thread(target=report, daemon=True).start()
            return out

        P.PrefetchOffloader.post_init = post_init

    def _patch_loader_utils():
        """Post-load quantization moves offloaded params to the GPU and back; land them back in
        file-backed storage per layer instead of anonymous RAM (which piles up across layers)."""
        import contextlib
        from vllm.model_executor.model_loader import utils as U

        @contextlib.contextmanager
        def device_loading_context(module, target_device):
            if target_device.type == "cpu":
                yield module
                return
            cpu_params = set()
            for name, p in module.named_parameters():
                if p.device.type == "cpu":
                    cpu_params.add(name)
                    p.data = p.data.to(target_device)
            try:
                yield module
            finally:
                for name, p in module.named_parameters():
                    if name in cpu_params:
                        p.data = _store(p.data)

        U.device_loading_context = device_loading_context

    _PATCHES = {"vllm.model_executor.offloader.prefetch": _patch,
                "vllm.model_executor.model_loader.utils": _patch_loader_utils}

    class _Hook:
        """Patch each target module the moment it is imported, in every process."""
        def find_spec(self, name, path=None, target=None):
            if name not in _PATCHES or getattr(self, "_busy", False):
                return None
            import importlib.util
            self._busy = True
            try:
                spec = importlib.util.find_spec(name)
            finally:
                self._busy = False
            loader = spec.loader
            orig_exec = loader.exec_module

            def exec_module(module):
                orig_exec(module)
                _PATCHES[name]()

            loader.exec_module = exec_module
            return spec

    sys.meta_path.insert(0, _Hook())
