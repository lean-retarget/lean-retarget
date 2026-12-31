# Matrix symbols follow the mathematical and CUDA notation.
# ruff: noqa: E501, N803, N806
"""Dual feasible active-set proposals, with complete QP KKT validation.

The primal Hessian is factored once. The CUDA kernel solves only the passive
dual principal submatrices; singular, cycling and capacity cases remain explicit
failures for the existing interior-point fallback.
"""

import ctypes as ct
import hashlib
import os
import tempfile
from functools import lru_cache
from pathlib import Path

import torch

from .qp import inequalities

SOURCE = r"""
#define C @C@
#define K @K@
#define N @N@
#define MATRIX_FREE @MATRIX_FREE@
#define LI(i,j) ((i)*((i)+1)/2+(j))
#define LSIZE (K*(K+1)/2)
#if @THREADS@ == 32
#define SYNC __syncwarp()
#else
#define SYNC __syncthreads()
#endif
__device__ __forceinline__ double gram_entry(const double* values,int i,int j) {
#if MATRIX_FREE
    double sum=0.;
    for(int h=0;h<N;h++) sum+=values[i*N+h]*values[j*N+h];
    return sum;
#else
    return values[i*C+j];
#endif
}
extern "C" __global__ void solve_active(const double* allM,const double* allb,
    double* out,int* used,int* infos,int* peaks,int max_solves,double tolerance) {
    int batch=blockIdx.x,tid=threadIdx.x;
    const double* M=allM+(size_t)batch*C*(MATRIX_FREE ? N : C);const double* b=allb+batch*C;
    extern __shared__ double work[];
    double* L=work;double* z=L+LSIZE;double* rhs=z+C;
    double* target=rhs+K;double* gradient=target+K;double* weighted=gradient+C;
    __shared__ int ids[K],mask[C],k,need_solve,done,info,count,peak;
    if(tid==0) {k=0;need_solve=0;done=0;info=0;count=0;peak=0;}
    for(int r=tid;r<C;r+=blockDim.x) {z[r]=0.;mask[r]=0;}
    SYNC;
    for(int cycle=0;cycle<2*max_solves+2;cycle++) {
        if(!need_solve) {
#if MATRIX_FREE
            for(int h=tid;k>0 && h<N;h+=blockDim.x) {
                double value=0.;
                for(int j=0;j<k;j++) value+=M[ids[j]*N+h]*z[ids[j]];
                weighted[h]=value;
            }
            SYNC;
#endif
            for(int r=tid;r<C;r+=blockDim.x) {
                double value=b[r];
#if MATRIX_FREE
                if(k>0) for(int h=0;h<N;h++) value-=M[r*N+h]*weighted[h];
#else
                for(int j=0;j<k;j++) value-=M[r*C+ids[j]]*z[ids[j]];
#endif
                gradient[r]=value;
            }
            SYNC;
            if(tid==0) {
                int best=-1;double value=tolerance;
                for(int r=0;r<C;r++) if(!mask[r] && gradient[r]>value) {best=r;value=gradient[r];}
                if(best<0) done=1;
                else if(k>=K) info=2;
                else {ids[k++]=best;mask[best]=1;need_solve=1;if(k>peak) peak=k;}
            }
            SYNC;
            if(done || info) break;
        }
        if(tid==0) {if(count>=max_solves) info=3;else count++;}
        SYNC;
        if(info) break;
        for(int ij=tid;ij<k*k;ij+=blockDim.x) {
            int i=ij/k,j=ij%k;
            if(i>=j) L[LI(i,j)]=gram_entry(M,ids[i],ids[j]);
        }
        SYNC;
        for(int j=0;j<k;j++) {
            if(tid==0) {
                double value=L[LI(j,j)];
                if(!(value>1e-18) || !isfinite(value)) info=1;
                else L[LI(j,j)]=sqrt(value);
            }
            SYNC;
            if(info) break;
            for(int i=tid;i<k;i+=blockDim.x) if(i>j) L[LI(i,j)]/=L[LI(j,j)];
            SYNC;
            for(int ij=tid;ij<k*k;ij+=blockDim.x) {
                int i=ij/k,h=ij%k;
                if(i>=h && h>j) L[LI(i,h)]-=L[LI(i,j)]*L[LI(h,j)];
            }
            SYNC;
        }
        for(int j=tid;j<k;j+=blockDim.x) rhs[j]=b[ids[j]];
        SYNC;
        if(info) break;
        for(int j=0;j<k;j++) {
            if(tid==0) rhs[j]/=L[LI(j,j)];
            SYNC;
            for(int i=tid;i<k;i+=blockDim.x) if(i>j) rhs[i]-=L[LI(i,j)]*rhs[j];
            SYNC;
        }
        for(int j=k-1;j>=0;j--) {
            if(tid==0) target[j]=rhs[j]/L[LI(j,j)];
            SYNC;
            for(int i=tid;i<k;i+=blockDim.x) if(i<j) rhs[i]-=L[LI(j,i)]*target[j];
            SYNC;
        }
        if(tid==0) {
            double fraction=1.;int negative=0;
            for(int j=0;j<k;j++) {
                if(!isfinite(target[j])) {info=4;break;}
                if(target[j]<=0.) {
                    negative=1;double old=z[ids[j]],denominator=old-target[j];
                    fraction=fmin(fraction,denominator>0. ? old/denominator : 0.);
                }
            }
            if(!info) {
                int kept=0;
                for(int j=0;j<k;j++) {
                    int row=ids[j];double value=negative ? z[row]+fraction*(target[j]-z[row]) : target[j];
                    if(value>1e-14) {z[row]=value;ids[kept++]=row;}
                    else {z[row]=0.;mask[row]=0;}
                }
                k=kept;need_solve=negative && k>0;
            }
        }
        SYNC;
        if(info) break;
    }
    if(tid==0 && !done && !info) info=3;
    SYNC;
    for(int r=tid;r<C;r+=blockDim.x) out[batch*C+r]=info ? 0./0. : z[r];
    if(tid==0) {used[batch]=count;infos[batch]=info;peaks[batch]=peak;}
}
"""


def checked(code, operation):
    if code:
        raise RuntimeError(f"{operation} failed with CUDA/NVRTC status {code}")


def compile_cubin(nv, source, name):
    """CUBIN (or PTX on older NVRTC) of a CUDA source for the current device.

    Compiling takes about 0.2 s per kernel; the result is kept in the temporary directory under
    a hash of the source, the compile flags and the NVRTC version. When the NVRTC shipped with
    torch predates the GPU's SASS architecture (for example CUDA 12.8 NVRTC on sm_121), fall back
    to compute-capability PTX that the CUDA driver JIT-compiles at cuModuleLoadData time.
    """
    major, minor = torch.cuda.get_device_capability()
    arch = f"{major}{minor}"
    base_flags = [b"--std=c++14", b"--fmad=true"]
    candidates = [[f"--gpu-architecture=sm_{arch}".encode(), *base_flags]]
    for ptx_arch in (arch, "120"):
        candidate = [f"--gpu-architecture=compute_{ptx_arch}".encode(), *base_flags]
        if candidate not in candidates:
            candidates.append(candidate)
    version = ct.c_int(), ct.c_int()
    nv.nvrtcVersion.argtypes = [ct.POINTER(ct.c_int), ct.POINTER(ct.c_int)]
    checked(nv.nvrtcVersion(ct.byref(version[0]), ct.byref(version[1])), "NVRTC version")
    toolchain = f"nvrtc-{version[0].value}.{version[1].value}".encode()
    first_error = None
    for flags in candidates:
        is_cubin = flags[0].startswith(b"--gpu-architecture=sm_")
        digest = hashlib.sha256(b"\0".join([source, *flags, toolchain])).hexdigest()[:24]
        suffix = "cubin" if is_cubin else "ptx"
        path = Path(tempfile.gettempdir()) / f"leanretarget_nvrtc_{digest}.{suffix}"
        if path.exists():
            return path.read_bytes()
        program = ct.c_void_p()
        checked(nv.nvrtcCreateProgram(ct.byref(program), source, name, 0, None, None), "create program")
        options = (ct.c_char_p * len(flags))(*flags)
        status = nv.nvrtcCompileProgram(program, len(options), options)
        if status:
            size = ct.c_size_t()
            nv.nvrtcGetProgramLogSize(program, ct.byref(size))
            log = ct.create_string_buffer(size.value)
            nv.nvrtcGetProgramLog(program, log)
            nv.nvrtcDestroyProgram(ct.byref(program))
            if first_error is None:
                first_error = log.value.decode()
            continue
        if is_cubin:
            size = ct.c_size_t()
            checked(nv.nvrtcGetCUBINSize(program, ct.byref(size)), "cubin size")
            blob = ct.create_string_buffer(size.value)
            checked(nv.nvrtcGetCUBIN(program, blob), "get cubin")
        else:
            size = ct.c_size_t()
            checked(nv.nvrtcGetPTXSize(program, ct.byref(size)), "ptx size")
            blob = ct.create_string_buffer(size.value)
            checked(nv.nvrtcGetPTX(program, blob), "get ptx")
        nv.nvrtcDestroyProgram(ct.byref(program))
        # Solves on several GPUs start together: publish the file atomically.
        partial = path.with_name(f"{path.name}.{os.getpid()}")
        partial.write_bytes(blob.raw)
        os.replace(partial, path)
        return blob.raw
    raise RuntimeError(first_error or "NVRTC compilation failed")


class CudaActiveQp:
    def __init__(
        self,
        n,
        m,
        threads=64,
        capacity=32,
        matrix_free=False,
    ):
        self.n = n
        self.m = m
        self.threads = threads
        self.count = m + 2 * n
        self.capacity = min(capacity, n, self.count)
        self.matrix_free = matrix_free
        self.eye = torch.eye(n, device="cuda", dtype=torch.float64)
        self.driver = ct.CDLL("libcuda.so.1")
        nv = ct.CDLL(
            str(Path(torch.__file__).parent.parent / "nvidia/cuda_nvrtc/lib/libnvrtc.so.12")
        )
        cu = self.driver
        nv.nvrtcCreateProgram.argtypes = [
            ct.POINTER(ct.c_void_p),
            ct.c_char_p,
            ct.c_char_p,
            ct.c_int,
            ct.c_void_p,
            ct.c_void_p,
        ]
        nv.nvrtcCompileProgram.argtypes = [ct.c_void_p, ct.c_int, ct.POINTER(ct.c_char_p)]
        for name in ["nvrtcGetProgramLogSize", "nvrtcGetCUBINSize", "nvrtcGetPTXSize"]:
            getattr(nv, name).argtypes = [ct.c_void_p, ct.POINTER(ct.c_size_t)]
        for name in ["nvrtcGetProgramLog", "nvrtcGetCUBIN", "nvrtcGetPTX"]:
            getattr(nv, name).argtypes = [ct.c_void_p, ct.c_void_p]
        nv.nvrtcDestroyProgram.argtypes = [ct.POINTER(ct.c_void_p)]
        cu.cuModuleLoadData.argtypes = [ct.POINTER(ct.c_void_p), ct.c_void_p]
        cu.cuModuleGetFunction.argtypes = [ct.POINTER(ct.c_void_p), ct.c_void_p, ct.c_char_p]
        cu.cuLaunchKernel.argtypes = [
            ct.c_void_p,
            *([ct.c_uint] * 7),
            ct.c_void_p,
            ct.POINTER(ct.c_void_p),
            ct.c_void_p,
        ]
        source = (
            SOURCE.replace("@C@", str(self.count))
            .replace("@K@", str(self.capacity))
            .replace("@N@", str(n))
            .replace("@THREADS@", str(threads))
            .replace("@MATRIX_FREE@", str(int(matrix_free)))
        )
        cubin = compile_cubin(nv, source.encode(), b"lean_ik_active.cu")
        self.module = ct.c_void_p()
        checked(cu.cuModuleLoadData(ct.byref(self.module), cubin), "load active module")
        self.function = ct.c_void_p()
        checked(
            cu.cuModuleGetFunction(ct.byref(self.function), self.module, b"solve_active"),
            "active function",
        )
        k = self.capacity
        self.shared_bytes = 8 * (
            k * (k + 1) // 2 + 2 * self.count + 2 * k + (n if matrix_free else 0)
        )
        # Opt in to larger workspaces (CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8).
        cu.cuFuncSetAttribute.argtypes = [ct.c_void_p, ct.c_int, ct.c_int]
        checked(
            cu.cuFuncSetAttribute(self.function, 8, self.shared_bytes),
            "set active QP maximum dynamic shared memory",
        )

    def __call__(
        self, P, c, A, lower, lo, hi, iterations=32, tol=1e-9, dual_tol=1e-7,
        precomputed_factor=None,
    ):
        B, n = c.shape
        if n != self.n or A.shape != (B, self.m, n):
            raise ValueError("Active QP shape changed")
        G, h = inequalities(A, lower, lo, hi)
        if precomputed_factor is None:
            factor, pinfo = torch.linalg.cholesky_ex(P, check_errors=False)
        else:
            factor = precomputed_factor
            pinfo = torch.zeros(B, device=c.device, dtype=torch.int32)
        inverse_L = torch.linalg.solve_triangular(factor, self.eye.expand(B, -1, -1), upper=False)
        transformed = (inverse_L @ c[:, :, None]).squeeze(-1)
        free = -(inverse_L.transpose(1, 2) @ transformed[:, :, None]).squeeze(-1)
        K = G @ inverse_L.transpose(1, 2)
        matrix = K.contiguous() if self.matrix_free else (K @ K.transpose(1, 2)).contiguous()
        b = ((G @ free[:, :, None]).squeeze(-1) - h).contiguous()
        z, used, info, peak = self._dual(matrix, b, iterations, tol)
        weighted = K.transpose(1, 2) @ z[:, :, None]
        x = free - (inverse_L.transpose(1, 2) @ weighted).squeeze(-1)
        slack = h - (G @ x[:, :, None]).squeeze(-1)
        violation = (-slack).clamp_min(0).amax(-1)
        dual = (
            ((P @ x[:, :, None]).squeeze(-1) + c + (G.transpose(1, 2) @ z[:, :, None]).squeeze(-1))
            .abs()
            .amax(-1)
        )
        gap = (z * slack).abs().sum(-1)
        stats = dict(
            violation=violation,
            dual=dual,
            gap=gap,
            iterations=used,
            factor_info=torch.maximum(info, pinfo),
            active=peak,
        )
        return x, stats

    def _dual(self, matrix, b, iterations, tol):
        B = len(b)
        z = torch.empty_like(b)
        used = torch.empty(B, device=b.device, dtype=torch.int32)
        info = torch.empty_like(used)
        peak = torch.empty_like(used)
        values = [ct.c_void_p(v.data_ptr()) for v in [matrix, b, z, used, info, peak]] + [
            ct.c_int(iterations),
            ct.c_double(min(tol, 1e-10)),
        ]
        parameters = (ct.c_void_p * len(values))(*[ct.addressof(v) for v in values])
        stream = ct.c_void_p(torch.cuda.current_stream().cuda_stream)
        checked(
            self.driver.cuLaunchKernel(
                self.function,
                B,
                1,
                1,
                self.threads,
                1,
                1,
                self.shared_bytes,
                stream,
                parameters,
                None,
            ),
            "launch active QP",
        )
        return z, used, info, peak


@lru_cache(maxsize=None)
def cuda_active_solver(n, m, threads=64, matrix_free=False):
    return CudaActiveQp(n, m, threads, matrix_free=matrix_free)
