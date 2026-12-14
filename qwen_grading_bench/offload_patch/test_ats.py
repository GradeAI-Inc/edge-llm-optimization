import sys, time, torch, os
sys.path.insert(0, "/patch")
from ats_view import ats_cuda_view
n = 4 << 30
p = "/store/test.bin"
h = torch.from_file(p, shared=True, size=n, dtype=torch.uint8)
h.copy_(torch.randint(0, 255, (n,), dtype=torch.uint8)); ref = h.sum(dtype=torch.int64).item()
d = ats_cuda_view(h)
for i in range(3):
    torch.cuda.synchronize(); t0 = time.time(); g = d.sum(dtype=torch.int64).item(); t1 = time.time()
    print(f"pass {i}: correct={g == ref} {n/1e9/(t1-t0):.1f} GB/s (page-cache resident)")
w = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
hb = torch.from_file("/store/test2.bin", shared=True, size=4096*4096, dtype=torch.bfloat16).view(4096, 4096); hb.copy_(w.cpu())
print("bf16 matmul through ATS view matches:", torch.allclose(ats_cuda_view(hb) @ w, w @ w, atol=1e-2, rtol=1e-2))
del d, h
# cold: evict the file's pages, then fault them in from the GPU
fd = os.open(p, os.O_RDONLY); os.fsync(fd); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)
h2 = torch.from_file(p, shared=True, size=n, dtype=torch.uint8); d2 = ats_cuda_view(h2)
torch.cuda.synchronize(); t0 = time.time(); g = d2.sum(dtype=torch.int64).item(); t1 = time.time()
print(f"cold (evicted) pass: correct={g == ref} {n/1e9/(t1-t0):.2f} GB/s from NVMe via GPU faults")
os.remove(p); os.remove("/store/test2.bin")
