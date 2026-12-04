// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
// FlagTree 0.7.1a1+hcu3.6 TLE Raw device entry, for a full HIP wave64.
// The Python resolver must check the HCU compiler, wave width and atomics.
// All six pointers use the same global-address-space ABI as the CUDA entry.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)

typedef __attribute__((address_space(1))) const void *GConst;
typedef __attribute__((address_space(1))) void *GMutable;
template <typename T> using GP = __attribute__((address_space(1))) T *;
template <typename T> using GCP = __attribute__((address_space(1))) const T *;
enum { HCU_WAVE_SIZE = 64 };

// BF16 conversion is expressed with bits to avoid version-dependent HIP
// wrapper-class constructors and device-library symbols in the Raw closure.
static __device__ __forceinline__ float hcu_bf16_load(unsigned short bits) {
  return __uint_as_float(static_cast<unsigned>(bits) << 16);
}
static __device__ __forceinline__ unsigned short hcu_bf16_store(float value) {
  unsigned bits = __float_as_uint(value);
  if ((bits & 0x7fffffffu) > 0x7f800000u)
    return static_cast<unsigned short>((bits >> 16) | 0x0040u);
  return static_cast<unsigned short>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

template <typename T>
static __device__ __forceinline__ T hcu_load(GConst ptr, long long pos, int type) {
  if (type == 0) return T(__half2float(__ushort_as_half(((GCP<unsigned short>)ptr)[pos])));
  if (type == 1) return T(hcu_bf16_load(((GCP<unsigned short>)ptr)[pos]));
  if (type == 2) return T(((GCP<float>)ptr)[pos]);
  return T(((GCP<double>)ptr)[pos]);
}
template <typename T>
static __device__ __forceinline__ void hcu_store(GMutable ptr, long long pos, T value, int type) {
  if (type == 0) ((GP<unsigned short>)ptr)[pos] = __half_as_ushort(__float2half_rn(float(value)));
  else if (type == 1) ((GP<unsigned short>)ptr)[pos] = hcu_bf16_store(float(value));
  else if (type == 2) ((GP<float>)ptr)[pos] = float(value);
  else ((GP<double>)ptr)[pos] = double(value);
}
static __device__ __forceinline__ long long hcu_index(GConst ptr, long long pos, int bits) {
  return bits == 64 ? ((GCP<long long>)ptr)[pos] : ((GCP<int>)ptr)[pos];
}
template <typename T>
static __device__ __forceinline__ T hcu_add(T a, T b) { return a + b; }
template <typename T>
static __device__ __forceinline__ T hcu_mul(T a, T b) { return a * b; }

// HIP's atomicAdd takes a generic pointer. The explicit cast emits the
// global-to-generic address-space conversion, without NVIDIA inline PTX.
// Caller capability checks include FP64 atomic support when T is double.
template <typename T>
static __device__ __forceinline__ void hcu_atomic(GMutable ptr, long long pos, T value) {
  atomicAdd((T *)(((GP<T>)ptr) + pos), value);
}

template <typename T, bool Complex>
static __device__ __forceinline__ void hcu_product(GConst A, GConst X, long long p,
    long long col, long long xs, int type, bool conj, T &re, T &im) {
  if (Complex) {
    const T ar = hcu_load<T>(A, 2*p, type);
    T ai = hcu_load<T>(A, 2*p+1, type);
    if (conj) ai = -ai;
    const T xr = hcu_load<T>(X, 2*col*xs, type);
    const T xi = hcu_load<T>(X, 2*col*xs+1, type);
    re = hcu_add(hcu_mul(ar, xr), -hcu_mul(ai, xi));
    im = hcu_add(hcu_mul(ar, xi), hcu_mul(ai, xr));
  } else {
    re = hcu_mul(hcu_load<T>(A, p, type), hcu_load<T>(X, col*xs, type));
    im = T(0);
  }
}
static __device__ __forceinline__ long long hcu_owner(GConst P, long long p, long long m, int bits) {
  // upper_bound(P, p)-1 also handles consecutive empty CSR rows.
  long long lo=0, hi=m;
  while (lo < hi) {
    const long long mid=lo+(hi-lo+1)/2;
    if (hcu_index(P, mid, bits) <= p) lo=mid;
    else hi=mid-1;
  }
  return lo;
}

template <typename T, bool Complex, bool Diagnostics>
static __device__ __forceinline__ void hcu_flush(GMutable Y, long long owner, bool valid,
    T re, T im, long long ys, int lane, unsigned long long &flushes,
    unsigned long long &runs, unsigned long long &atoms) {
  // Every lane, including invalid tail lanes, reaches every collective.
  // HIP's non-_sync shuffles support DTK's existing full-wave SIMD model;
  // no optional warp-sync builtin macro or truncated 32-bit mask is needed.
  const long long previous=__shfl_up(owner, 1, HCU_WAVE_SIZE);
  const int previous_valid=__shfl_up(int(valid), 1, HCU_WAVE_SIZE);
  int head=!valid || lane==0 || !previous_valid || previous!=owner;
  const long long next=__shfl_down(owner, 1, HCU_WAVE_SIZE);
  const int next_valid=__shfl_down(int(valid), 1, HCU_WAVE_SIZE);
  const bool tail=valid && (lane==HCU_WAVE_SIZE-1 || !next_valid || next!=owner);
  if (Diagnostics) {
    flushes += __ballot(valid) != 0ull;
    const unsigned count=__popcll(__ballot(tail));
    runs += count;
    atoms += count*(Complex ? 2 : 1);
  }
  // Associative segmented inclusive scan. The head flag must travel with
  // the sum, including across lane 31/32 and invalid-lane boundaries.
  #pragma unroll
  for (int d=1; d<HCU_WAVE_SIZE; d*=2) {
    const T left_re=__shfl_up(re, d, HCU_WAVE_SIZE);
    const T left_im=__shfl_up(im, d, HCU_WAVE_SIZE);
    const int left_head=__shfl_up(head, d, HCU_WAVE_SIZE);
    if (lane>=d) {
      if (!head) { re=hcu_add(left_re,re); if (Complex) im=hcu_add(left_im,im); }
      head |= left_head;
    }
  }
  if (tail) {
    hcu_atomic(Y, (Complex ? 2 : 1)*owner*ys, re);
    if (Complex) hcu_atomic(Y, 2*owner*ys+1, im);
  }
}
static __device__ __forceinline__ void hcu_counter(GMutable ptr, int pos, unsigned long long value) {
  atomicAdd((unsigned long long *)(((GP<unsigned long long>)ptr)+pos), value);
}

template <typename T, bool Complex, bool Diagnostics>
static __device__ __forceinline__ void hcu_execute(GConst A, GConst I, GConst P, GConst X,
    GMutable Y, GMutable Counters, long long m, long long z, long long xs, long long ys,
    int type, int ibits, int pbits, int ytype, int mode, int q,
    bool reuse_owner, bool flush_chunk, bool conj) {
  const int lane=threadIdx.x % HCU_WAVE_SIZE;
  const long long wave=(long long)blockIdx.x*(blockDim.x/HCU_WAVE_SIZE)+(threadIdx.x/HCU_WAVE_SIZE);
  const long long total_waves=(long long)gridDim.x*(blockDim.x/HCU_WAVE_SIZE);
  if (mode==0) {
    // Each wave owns an independent row. The loop trip count is uniform
    // within that wave; invalid NNZ lanes still reach the final reduction.
    for (long long row=wave; row<m; row+=total_waves) {
      const long long b=hcu_index(P,row,pbits), e=hcu_index(P,row+1,pbits);
      T re=T(0), im=T(0);
      for (long long base=b; base<e; base+=HCU_WAVE_SIZE) {
        const long long p=base+lane;
        if (p<e) {
          T pr,pi;
          hcu_product<T,Complex>(A,X,p,hcu_index(I,p,ibits),xs,type,conj,pr,pi);
          re=hcu_add(re,pr); if (Complex) im=hcu_add(im,pi);
        }
      }
      #pragma unroll
      for (int d=HCU_WAVE_SIZE/2; d; d/=2) {
        re=hcu_add(re,__shfl_down(re,d,HCU_WAVE_SIZE));
        if (Complex) im=hcu_add(im,__shfl_down(im,d,HCU_WAVE_SIZE));
      }
      if (lane==0) {
        hcu_store(Y,(Complex?2:1)*row*ys,re,ytype);
        if (Complex) hcu_store(Y,2*row*ys+1,im,ytype);
      }
    }
  } else {
    unsigned long long searches=0, chunks=0, flushes=0, runs=0, atoms=0, reuses=0;
    // A wave-uniform vote selects each flush. Invalid lanes never return
    // early; unsorted COO owners and partial final waves remain converged.
    for (long long first=wave*q; first<z; first+=total_waves*q) {
      bool active=false;
      long long owner=-1, end=0;
      T re=T(0), im=T(0);
      for (int k=0; k<q; k+=HCU_WAVE_SIZE) {
        const long long p=first+k+lane;
        const bool valid=k+lane<q && p<z;
        bool searched=false, reused=false;
        long long next_owner=-1, next_end=0;
        if (valid) {
          if (mode==2) next_owner=hcu_index(P,p,pbits);
          else if (reuse_owner && active && p<end) { next_owner=owner; next_end=end; reused=true; }
          else { next_owner=hcu_owner(P,p,m,pbits); next_end=hcu_index(P,next_owner+1,pbits); searched=true; }
        }
        if (Diagnostics) {
          searches += __popcll(__ballot(searched));
          reuses += __popcll(__ballot(reused));
          chunks += __ballot(valid) != 0ull;
        }
        const bool changed=valid!=active || (valid && next_owner!=owner);
        const unsigned long long needs_flush=__ballot(changed || flush_chunk);
        if (needs_flush != 0ull) {
          hcu_flush<T,Complex,Diagnostics>(Y,owner,active,re,im,ys,lane,flushes,runs,atoms);
          re=T(0); im=T(0);
        }
        owner=next_owner; end=next_end; active=valid;
        if (valid) {
          T pr,pi;
          hcu_product<T,Complex>(A,X,p,hcu_index(I,p,ibits),xs,type,conj,pr,pi);
          re=hcu_add(re,pr); if (Complex) im=hcu_add(im,pi);
        }
      }
      hcu_flush<T,Complex,Diagnostics>(Y,owner,active,re,im,ys,lane,flushes,runs,atoms);
    }
    if (Diagnostics && lane==0) {
      hcu_counter(Counters,0,searches); hcu_counter(Counters,1,chunks);
      hcu_counter(Counters,2,flushes); hcu_counter(Counters,3,runs);
      hcu_counter(Counters,4,atoms); hcu_counter(Counters,5,reuses);
    }
  }
}
template <typename T, bool Complex>
static __device__ __forceinline__ void hcu_dispatch(GConst A, GConst I, GConst P, GConst X,
    GMutable Y, GMutable Counters, long long m, long long z, long long xs, long long ys,
    int type, int ibits, int pbits, int ytype, int mode, int q,
    bool reuse, bool flush, bool conj, bool diagnostic) {
  if (diagnostic) hcu_execute<T,Complex,true>(A,I,P,X,Y,Counters,m,z,xs,ys,type,ibits,pbits,ytype,mode,q,reuse,flush,conj);
  else hcu_execute<T,Complex,false>(A,I,P,X,Y,Counters,m,z,xs,ys,type,ibits,pbits,ytype,mode,q,reuse,flush,conj);
}

extern "C" __device__ void flagsparse_w1_spmv(
    GConst A, GConst I, GConst P, GConst X, GMutable Y, GMutable Counters,
    long long M, long long Z, long long XS, long long YS,
    int Type, int IBits, int PBits, int YType, int Compute64, int Complex,
    int Mode, int Q, int OwnerReuse, int FlushChunk, int Conjugate, int Diagnostics) {
  if (Compute64) {
    if (Complex) hcu_dispatch<double,true>(A,I,P,X,Y,Counters,M,Z,XS,YS,Type,IBits,PBits,YType,Mode,Q,OwnerReuse,FlushChunk,Conjugate,Diagnostics);
    else hcu_dispatch<double,false>(A,I,P,X,Y,Counters,M,Z,XS,YS,Type,IBits,PBits,YType,Mode,Q,OwnerReuse,FlushChunk,Conjugate,Diagnostics);
  } else {
    if (Complex) hcu_dispatch<float,true>(A,I,P,X,Y,Counters,M,Z,XS,YS,Type,IBits,PBits,YType,Mode,Q,OwnerReuse,FlushChunk,Conjugate,Diagnostics);
    else hcu_dispatch<float,false>(A,I,P,X,Y,Counters,M,Z,XS,YS,Type,IBits,PBits,YType,Mode,Q,OwnerReuse,FlushChunk,Conjugate,Diagnostics);
  }
}
