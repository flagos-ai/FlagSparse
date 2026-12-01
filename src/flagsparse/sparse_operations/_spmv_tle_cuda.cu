// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
// One external Raw entry point for FlagTree 0.6 autoalias / 0.7 named calls.
// Global address-space pointers match the official TLE CUDA Raw ABI.
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#pragma clang fp contract(off)

typedef __attribute__((address_space(1))) const void *GConst;
typedef __attribute__((address_space(1))) void *GMutable;
template <typename T> using GP = __attribute__((address_space(1))) T *;
template <typename T> using GCP = __attribute__((address_space(1))) const T *;

template <typename T>
static __device__ __forceinline__ T fs_load(GConst ptr, long long pos, int type) {
  // Load scalar bits, not a CUDA wrapper-class lvalue in address_space(1).
  // This avoids binding its copy-constructor's generic-space reference.
  if (type == 0) return T(__half2float(__ushort_as_half(((GCP<unsigned short>)ptr)[pos])));
  if (type == 1) return T(__bfloat162float(__ushort_as_bfloat16(((GCP<unsigned short>)ptr)[pos])));
  if (type == 2) return T(((GCP<float>)ptr)[pos]);
  return T(((GCP<double>)ptr)[pos]);
}
template <typename T>
static __device__ __forceinline__ void fs_store(GMutable ptr, long long pos, T value, int type) {
  if (type == 0) ((GP<unsigned short>)ptr)[pos] = __half_as_ushort(__float2half_rn(float(value)));
  else if (type == 1) ((GP<unsigned short>)ptr)[pos] = __bfloat16_as_ushort(__float2bfloat16_rn(float(value)));
  else if (type == 2) ((GP<float>)ptr)[pos] = float(value);
  else ((GP<double>)ptr)[pos] = double(value);
}
static __device__ __forceinline__ long long fs_index(GConst ptr, long long pos, int bits) {
  return bits == 64 ? ((GCP<long long>)ptr)[pos] : ((GCP<int>)ptr)[pos];
}
static __device__ __forceinline__ float fs_add(float a, float b) { return __fadd_rn(a, b); }
static __device__ __forceinline__ double fs_add(double a, double b) { return __dadd_rn(a, b); }
static __device__ __forceinline__ float fs_mul(float a, float b) { return __fmul_rn(a, b); }
static __device__ __forceinline__ double fs_mul(double a, double b) { return __dmul_rn(a, b); }

// PTX uses a global-space address, avoiding a generic-pointer conversion at
// the Raw call boundary. f64 atomic availability is checked by the resolver.
static __device__ __forceinline__ void fs_atomic(GMutable ptr, long long pos, float value) {
  float old;
  unsigned long long addr = (unsigned long long)(((GP<float>)ptr) + pos);
  asm volatile("atom.global.add.f32 %0, [%1], %2;" : "=f"(old) : "l"(addr), "f"(value) : "memory");
}
static __device__ __forceinline__ void fs_atomic(GMutable ptr, long long pos, double value) {
  double old;
  unsigned long long addr = (unsigned long long)(((GP<double>)ptr) + pos);
  asm volatile("atom.global.add.f64 %0, [%1], %2;" : "=d"(old) : "l"(addr), "d"(value) : "memory");
}

template <typename T, bool Complex>
static __device__ __forceinline__ void fs_product(GConst A, GConst X, long long p,
    long long col, long long xs, int type, bool conj, T &re, T &im) {
  if (Complex) {
    const T ar = fs_load<T>(A, 2*p, type);
    T ai = fs_load<T>(A, 2*p+1, type);
    if (conj) ai = -ai;
    const T xr = fs_load<T>(X, 2*col*xs, type);
    const T xi = fs_load<T>(X, 2*col*xs+1, type);
    re = fs_add(fs_mul(ar, xr), -fs_mul(ai, xi));
    im = fs_add(fs_mul(ar, xi), fs_mul(ai, xr));
  } else {
    re = fs_mul(fs_load<T>(A, p, type), fs_load<T>(X, col*xs, type));
    im = T(0);
  }
}

static __device__ __forceinline__ long long fs_owner(GConst P, long long p, long long m, int bits) {
  // upper_bound(P, p)-1: repeated row pointers correctly skip empty rows.
  long long lo=0, hi=m;
  while (lo < hi) {
    const long long mid=lo+(hi-lo+1)/2;
    if (fs_index(P, mid, bits) <= p) lo=mid;
    else hi=mid-1;
  }
  return lo;
}

template <typename T, bool Complex, bool Diagnostics>
static __device__ __forceinline__ void fs_flush(GMutable Y, long long owner, bool valid,
    T re, T im, long long ys, int lane, unsigned long long &flushes,
    unsigned long long &runs, unsigned long long &atoms) {
  const unsigned mask=0xffffffffu;
  const long long previous=__shfl_up_sync(mask, owner, 1);
  const int previous_valid=__shfl_up_sync(mask, int(valid), 1);
  int head=!valid || lane==0 || !previous_valid || previous!=owner;
  const long long next=__shfl_down_sync(mask, owner, 1);
  const int next_valid=__shfl_down_sync(mask, int(valid), 1);
  const bool tail=valid && (lane==31 || !next_valid || next!=owner);
  if (Diagnostics) {
    flushes += __ballot_sync(mask,valid) != 0;
    const unsigned count=__popc(__ballot_sync(mask,tail));
    runs += count;
    atoms += count*(Complex ? 2 : 1);
  }
  // Associative segmented inclusive scan; the head flag travels with sums.
  #pragma unroll
  for (int d=1; d<32; d*=2) {
    const T left_re=__shfl_up_sync(mask, re, d);
    const T left_im=__shfl_up_sync(mask, im, d);
    const int left_head=__shfl_up_sync(mask, head, d);
    if (lane>=d) {
      if (!head) { re=fs_add(left_re,re); if (Complex) im=fs_add(left_im,im); }
      head |= left_head;
    }
  }
  if (tail) {
    fs_atomic(Y, (Complex ? 2 : 1)*owner*ys, re);
    if (Complex) fs_atomic(Y, 2*owner*ys+1, im);
  }
}

static __device__ __forceinline__ void fs_counter(GMutable ptr, int pos, unsigned long long value) {
  unsigned long long old;
  const unsigned long long address=(unsigned long long)(((GP<unsigned long long>)ptr)+pos);
  asm volatile("atom.global.add.u64 %0, [%1], %2;" : "=l"(old) : "l"(address), "l"(value) : "memory");
}

template <typename T, bool Complex, bool Diagnostics>
static __device__ __forceinline__ void fs_execute(GConst A, GConst I, GConst P, GConst X,
    GMutable Y, GMutable Counters, long long m, long long z, long long xs, long long ys,
    int type, int ibits, int pbits, int ytype, int mode, int q,
    bool reuse_owner, bool flush_chunk, bool conj) {
  const int lane=threadIdx.x & 31;
  const long long warp=(long long)blockIdx.x*(blockDim.x/32)+(threadIdx.x/32);
  const long long total_warps=(long long)gridDim.x*(blockDim.x/32);
  const unsigned mask=0xffffffffu;
  if (mode==0) {
    // Each hardware warp owns its independent row loop. No CTA-wide maximum
    // row bound, shared accumulator, or inter-warp barrier is used.
    for (long long row=warp; row<m; row+=total_warps) {
      const long long b=fs_index(P,row,pbits), e=fs_index(P,row+1,pbits);
      T re=T(0), im=T(0);
      for (long long p=b+lane; p<e; p+=32) {
        T pr,pi;
        fs_product<T,Complex>(A,X,p,fs_index(I,p,ibits),xs,type,conj,pr,pi);
        re=fs_add(re,pr); if (Complex) im=fs_add(im,pi);
      }
      #pragma unroll
      for (int d=16; d; d/=2) {
        re=fs_add(re,__shfl_down_sync(mask,re,d));
        if (Complex) im=fs_add(im,__shfl_down_sync(mask,im,d));
      }
      if (lane==0) {
        fs_store(Y,(Complex?2:1)*row*ys,re,ytype);
        if (Complex) fs_store(Y,2*row*ys+1,im,ytype);
      }
    }
  } else {
    unsigned long long searches=0, chunks=0, flushes=0, runs=0, atoms=0, reuses=0;
    // A lane keeps a row owner/cursor across rounds. Warp-wide flush on any
    // owner change keeps every lane at the same collective sequence, even
    // for unsorted COO and the last partially populated warp.
    for (long long first=warp*q; first<z; first+=total_warps*q) {
      bool active=false;
      long long owner=-1, end=0;
      T re=T(0), im=T(0);
      for (int k=0; k<q; k+=32) {
        const long long p=first+k+lane;
        const bool valid=p<z;
        bool searched=false, reused=false;
        long long next_owner=-1, next_end=0;
        if (valid) {
          if (mode==2) next_owner=fs_index(P,p,pbits);
          else if (reuse_owner && active && p<end) { next_owner=owner; next_end=end; reused=true; }
          else { next_owner=fs_owner(P,p,m,pbits); next_end=fs_index(P,next_owner+1,pbits); searched=true; }
        }
        if (Diagnostics) {
          searches += __popc(__ballot_sync(mask,searched));
          reuses += __popc(__ballot_sync(mask,reused));
          chunks += __ballot_sync(mask,valid) != 0;
        }
        const bool changed=valid!=active || (valid && next_owner!=owner);
        if (__ballot_sync(mask,changed || flush_chunk)) {
          fs_flush<T,Complex,Diagnostics>(Y,owner,active,re,im,ys,lane,flushes,runs,atoms);
          re=T(0); im=T(0);
        }
        owner=next_owner; end=next_end; active=valid;
        if (valid) {
          T pr,pi;
          fs_product<T,Complex>(A,X,p,fs_index(I,p,ibits),xs,type,conj,pr,pi);
          re=fs_add(re,pr); if (Complex) im=fs_add(im,pi);
        }
      }
      fs_flush<T,Complex,Diagnostics>(Y,owner,active,re,im,ys,lane,flushes,runs,atoms);
    }
    if (Diagnostics && lane==0) {
      fs_counter(Counters,0,searches); fs_counter(Counters,1,chunks);
      fs_counter(Counters,2,flushes); fs_counter(Counters,3,runs);
      fs_counter(Counters,4,atoms); fs_counter(Counters,5,reuses);
    }
  }
}

template <typename T, bool Complex>
static __device__ __forceinline__ void fs_dispatch(GConst A, GConst I, GConst P, GConst X,
    GMutable Y, GMutable Counters, long long m, long long z, long long xs, long long ys,
    int type, int ibits, int pbits, int ytype, int mode, int q,
    bool reuse, bool flush, bool conj, bool diagnostic) {
  if (diagnostic) fs_execute<T,Complex,true>(A,I,P,X,Y,Counters,m,z,xs,ys,type,ibits,pbits,ytype,mode,q,reuse,flush,conj);
  else fs_execute<T,Complex,false>(A,I,P,X,Y,Counters,m,z,xs,ys,type,ibits,pbits,ytype,mode,q,reuse,flush,conj);
}

extern "C" __device__ void flagsparse_w1_spmv(
    GConst A, GConst I, GConst P, GConst X, GMutable Y, GMutable Counters,
    long long M, long long Z, long long XS, long long YS,
    int Type, int IBits, int PBits, int YType, int Compute64, int Complex,
    int Mode, int Q, int OwnerReuse, int FlushChunk, int Conjugate, int Diagnostics) {
  if (Compute64) {
    if (Complex) fs_dispatch<double,true>(A,I,P,X,Y,Counters,M,Z,XS,YS,Type,IBits,PBits,YType,Mode,Q,OwnerReuse,FlushChunk,Conjugate,Diagnostics);
    else fs_dispatch<double,false>(A,I,P,X,Y,Counters,M,Z,XS,YS,Type,IBits,PBits,YType,Mode,Q,OwnerReuse,FlushChunk,Conjugate,Diagnostics);
  } else {
    if (Complex) fs_dispatch<float,true>(A,I,P,X,Y,Counters,M,Z,XS,YS,Type,IBits,PBits,YType,Mode,Q,OwnerReuse,FlushChunk,Conjugate,Diagnostics);
    else fs_dispatch<float,false>(A,I,P,X,Y,Counters,M,Z,XS,YS,Type,IBits,PBits,YType,Mode,Q,OwnerReuse,FlushChunk,Conjugate,Diagnostics);
  }
}
