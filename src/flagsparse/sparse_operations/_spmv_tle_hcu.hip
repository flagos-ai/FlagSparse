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


// AlphaSparse CSR families: separate helpers, unchanged legacy modes 0..2.
// The sole exported Raw ABI is retained for the FlagTree 0.6 parser.
#if defined(FLAGSPARSE_ALPHA_RAW)
#ifndef FLAGSPARSE_HCU_ALPHA_TILE
#define FLAGSPARSE_HCU_ALPHA_TILE 1024
#endif
#ifndef FLAGSPARSE_HCU_ALPHA_SCRATCH_BYTES
#define FLAGSPARSE_HCU_ALPHA_SCRATCH_BYTES 32784
#endif
enum { ALPHA_WAVE = 64, ALPHA_TILE = FLAGSPARSE_HCU_ALPHA_TILE };
static __device__ __forceinline__ unsigned char *alpha_scratch() {
  // One CTA-local arena shared by disjoint modes/phases, never a global pool.
  __shared__ __align__(16) unsigned char storage[FLAGSPARSE_HCU_ALPHA_SCRATCH_BYTES];
  return storage;
}
template <typename T> static __device__ __forceinline__ T alpha_down(T v, int d) { return __shfl_down(v,d,ALPHA_WAVE); }
template <typename T> static __device__ __forceinline__ T alpha_up(T v, int d) { return __shfl_up(v,d,ALPHA_WAVE); }
template <typename T> static __device__ __forceinline__ T alpha_lane(T v, int l) { return __shfl(v,l,ALPHA_WAVE); }
static __device__ __forceinline__ bool alpha_any(bool v) { return __ballot(v)!=0ull; }
static __device__ __forceinline__ long long alpha_min(long long a, long long b) { return a<b?a:b; }

template <typename T, bool C>
static __device__ __forceinline__ void alpha_put(GMutable Y, long long row, long long ys,
    T re, T im, int yt, bool atomic) {
  if (atomic) {
    hcu_atomic(Y, (C?2:1)*row*ys, re);
    if (C) hcu_atomic(Y, 2*row*ys+1, im);
  } else {
    hcu_store(Y, (C?2:1)*row*ys, re, yt);
    if (C) hcu_store(Y, 2*row*ys+1, im, yt);
  }
}
static __device__ __forceinline__ int alpha_width(long long nnz, long long rows) {
  long long mean=nnz/(rows>0?rows:1);
  return mean<4?2:mean<8?4:mean<16?8:mean<32?16:mean<64?32:ALPHA_WAVE;
}
static __device__ __forceinline__ long long alpha_predict(GConst P, long long p,
    long long seed, long long m, int bits) {
  long long row=seed;
  if (p<hcu_index(P,row+1,bits)) return row;
  for (int k=0;k<3 && row+1<m;++k) {
    ++row;
    if (p<hcu_index(P,row+1,bits)) return row;
  }
  long long lo=row, step=1, hi=row;
  while (hi<m-1 && hcu_index(P,hi+1,bits)<=p) {
    lo=hi+1;
    long long remain=m-1-row;
    hi=row+alpha_min(step,remain);
    if (step>=remain) break;
    step=step>remain/2?remain:step*2;
  }
  while(lo<hi) {
    long long mid=lo+(hi-lo)/2;
    if (hcu_index(P,mid+1,bits)<=p) lo=mid+1; else hi=mid;
  }
  return lo;
}
// Reverse segmented scan: sums belong to segment HEADS, not tails.
// Every physical lane calls every shuffle, including padding lanes.
template <typename T, bool C>
static __device__ __forceinline__ void alpha_select_flush(GMutable Y, long long row,
    bool live, bool force, T &re, T &im, long long ys, bool all) {
  int lane=threadIdx.x%ALPHA_WAVE;
  long long previous=alpha_up(row,1);
  int previous_live=alpha_up(int(live),1);
  bool head=live && (lane==0 || !previous_live || previous!=row);
  T sr=live?re:T(0), si=live?im:T(0);
  for(int d=1;d<ALPHA_WAVE;d*=2) {
    long long other=alpha_down(row,d);
    int valid=alpha_down(int(live),d);
    T rr=alpha_down(sr,d), ii=alpha_down(si,d);
    if(lane+d<ALPHA_WAVE && live && valid && other==row) {
      sr=hcu_add(sr,rr); if(C) si=hcu_add(si,ii);
    }
  }
  if(head && (force||all)) alpha_put<T,C>(Y,row,ys,sr,si,0,true);
  re=head && !force && !all?sr:T(0);
  if(C) im=head && !force && !all?si:T(0);
}

template <typename T, bool C>
static __device__ __forceinline__ void alpha_selective(GConst A,GConst I,GConst P,GConst X,
    GMutable Y,long long m,long long z,long long xs,long long ys,int type,int ib,int pb,
    int q,bool predictive,bool all) {
  int lane=threadIdx.x%ALPHA_WAVE;
  long long worker=(long long)blockIdx.x*(blockDim.x/ALPHA_WAVE)+threadIdx.x/ALPHA_WAVE;
  long long begin=worker*q, end=alpha_min(begin+q,z);
  if(begin>=end) return; // warp-uniform, no CTA barrier
  long long seed=lane==0?hcu_owner(P,begin,m,pb):0;
  seed=alpha_lane(seed,0);
  long long owner=seed, rowend=hcu_index(P,seed+1,pb), predict=seed;
  bool live=false; T re=T(0),im=T(0);
  for(long long base=begin;base<end;base+=ALPHA_WAVE) {
    long long p=base+lane; bool nextlive=p<end;
    long long next=owner, nextend=rowend;
    if(nextlive && (!live || p>=rowend)) {
      next=predictive?alpha_predict(P,p,predict,m,pb):hcu_owner(P,p,m,pb);
      nextend=hcu_index(P,next+1,pb);
    }
    bool changed=live && (!nextlive || next!=owner);
    if(alpha_any(changed)) alpha_select_flush<T,C>(Y,owner,live,changed,re,im,ys,all);
    owner=next; rowend=nextend; live=nextlive;
    if(live) {
      T rr,ii; hcu_product<T,C>(A,X,p,hcu_index(I,p,ib),xs,type,false,rr,ii);
      re=hcu_add(re,rr); if(C) im=hcu_add(im,ii);
    }
    int last=int(alpha_min(ALPHA_WAVE,end-base))-1;
    predict=alpha_lane(owner,last);
  }
  alpha_select_flush<T,C>(Y,owner,live,true,re,im,ys,true);
}

// One thread per row, keeping the original unrolled independent chains.
template <typename T, bool C>
static __device__ __forceinline__ void alpha_scalar(GConst A,GConst I,GConst P,GConst X,
    GMutable Y,long long m,long long xs,long long ys,int type,int ib,int pb,int yt,int unroll) {
  long long row=(long long)blockIdx.x*blockDim.x+threadIdx.x;
  if(row>=m) return;
#if defined(FLAGSPARSE_HCU_NON_MODE) && FLAGSPARSE_HCU_NON_MODE == 16
  constexpr int slots = FLAGSPARSE_HCU_NON_Q;
#else
  constexpr int slots = 8;
#endif
  T re[slots]={}, im[slots]={};
  long long start=hcu_index(P,row,pb), end=hcu_index(P,row+1,pb);
  for(long long p=start;p<end;p+=unroll) {
    #pragma unroll
    for(int j=0;j<slots;++j) if(j<unroll && p+j<end) {
      T rr,ii; hcu_product<T,C>(A,X,p+j,hcu_index(I,p+j,ib),xs,type,false,rr,ii);
      re[j]=hcu_add(re[j],rr); if(C) im[j]=hcu_add(im[j],ii);
    }
  }
  T rr=T(0),ii=T(0);
  #pragma unroll
  for(int j=0;j<slots;++j) { rr=hcu_add(rr,re[j]); if(C) ii=hcu_add(ii,im[j]); }
  alpha_put<T,C>(Y,row,ys,rr,ii,yt,false);
}

#if defined(FLAGSPARSE_HCU_VECTOR_PAIR)
// A points to a contiguous 16-bit view; its storage offset may be odd.
// Peel one scalar before issuing naturally aligned pairs. Never read across
// a row end, even if the next row is in the same allocation.
typedef unsigned short HcuPair __attribute__((ext_vector_type(2), may_alias));
typedef int HcuCols __attribute__((ext_vector_type(2), may_alias));
static __device__ __forceinline__ float hcu_unpack(unsigned short a, int type) {
  return type == 0 ? __half2float(__ushort_as_half(a)) : hcu_bf16_load(a);
}
static __device__ __forceinline__ float hcu_pair_dot(
    GConst A, GConst I, GConst X, long long b, long long e, long long xs,
    int type, int ib, int sub, int width) {
  float sum=0;
  const bool peel=b<e && ((((uintptr_t)A >> 1) ^ (uintptr_t)b) & 1);
  if(peel && sub==0)
    sum=hcu_load<float>(A,b,type)*hcu_load<float>(X,hcu_index(I,b,ib)*xs,type);
  long long p=b+int(peel)+2*sub;
  for(;p+1<e;p+=2*width) {
    long long i,j;
    if(ib==32 && !((((uintptr_t)I >> 2) ^ (uintptr_t)p) & 1)) {
      HcuCols cols=*(GCP<HcuCols>)(((GCP<int>)I)+p);
      i=cols[0]; j=cols[1];
    } else {
      i=hcu_index(I,p,ib); j=hcu_index(I,p+1,ib);
    }
    HcuPair bits=*(GCP<HcuPair>)(((GCP<unsigned short>)A)+p);
    float u=hcu_load<float>(X,i*xs,type), v=hcu_load<float>(X,j*xs,type);
    sum+=hcu_unpack(bits[0],type)*u;
    sum+=hcu_unpack(bits[1],type)*v;
  }
  if(p<e)
    sum+=hcu_load<float>(A,p,type)*hcu_load<float>(X,hcu_index(I,p,ib)*xs,type);
  return sum;
}
#endif

// Whole-row partition, vector, corrected bucket consumers and native transpose.
template <typename T, bool C>
static __device__ __forceinline__ void alpha_vector(GConst A,GConst I,GConst P,GConst X,
    GMutable Y,GMutable Aux,long long m,long long z,long long xs,long long ys,
    int type,int ib,int pb,int yt,int mode,int width,bool aligned,bool conj) {
  int lane=threadIdx.x%ALPHA_WAVE;
  long long warp=(long long)blockIdx.x*(blockDim.x/ALPHA_WAVE)+threadIdx.x/ALPHA_WAVE;
  long long nw=(long long)gridDim.x*(blockDim.x/ALPHA_WAVE);
  long long first=0,last=m;
  if(mode==18) {
    long long cut=z/nw*warp+(z%nw)*warp/nw;
    long long next=z/nw*(warp+1)+(z%nw)*(warp+1)/nw;
    first=warp==0?0:(z?hcu_owner(P,cut,m,pb):m);
    last=warp+1==nw?m:(z?hcu_owner(P,next,m,pb):m);
    if(!width) width=alpha_width(hcu_index(P,last,pb)-hcu_index(P,first,pb),last-first);
  } else if(!width) width=alpha_width(z,m);
#if defined(FLAGSPARSE_HCU_NON_MODE) && (FLAGSPARSE_HCU_NON_MODE == 17 || FLAGSPARSE_HCU_NON_MODE == 18)
  // All reviewed widths, including partition-local widths, are powers of two.
  // Keep the group arithmetic in 32 bits even for int64 CSR positions.
  int shift=__builtin_ctz((unsigned)width);
  int groups=ALPHA_WAVE>>shift, sub=lane&(width-1), group=lane>>shift;
#else
  int groups=ALPHA_WAVE/width, sub=lane%width, group=lane/width;
#endif
  long long base=mode==18?first:warp*groups;
  long long stride=mode==18?groups:nw*groups;
  for(;base<last;base+=stride) {
    long long item=base+group;
    bool live=item<last;
    long long row=live?(mode==25?((GCP<long long>)Aux)[item]:item):0;
    long long b=live?hcu_index(P,row,pb):0,e=live?hcu_index(P,row+1,pb):0;
    T re=T(0),im=T(0);
#if defined(FLAGSPARSE_HCU_VECTOR_WAVE)
    // In a short-row wave a single extreme outlier otherwise holds every
    // other subgroup idle. Elect exactly one owner, broadcast its bounds,
    // and redistribute the whole row. No global queue or atomics. Multiple
    // long rows keep their original independent subgroup reductions.
    bool delegated=false;
    if(width<ALPHA_WAVE) {
      unsigned long long heads=__ballot(live && sub==0 && e-b>=8*ALPHA_WAVE);
      if(heads && !(heads & (heads-1))) {
        int leader=__builtin_ctzll(heads);
        long long lo=alpha_lane(b,leader), hi=alpha_lane(e,leader);
        long long owner=alpha_lane(row,leader);
        T sum=T(0);
#if defined(FLAGSPARSE_HCU_VECTOR_PAIR)
        sum=hcu_pair_dot(A,I,X,lo,hi,xs,type,ib,lane,ALPHA_WAVE);
#else
        for(long long pos=lo+lane;pos<hi;pos+=ALPHA_WAVE) {
          T rr,ii;
          hcu_product<T,false>(A,X,pos,hcu_index(I,pos,ib),xs,type,false,rr,ii);
          sum=hcu_add(sum,rr);
        }
#endif
        #pragma unroll
        for(int d=ALPHA_WAVE/2;d;d/=2) sum=hcu_add(sum,alpha_down(sum,d));
        if(lane==0) alpha_put<T,false>(Y,owner,ys,sum,T(0),yt,false);
        delegated=live && row==owner;
        if(delegated) e=b;
      }
    }
    live=live && !delegated;
#endif
    // Native transpose retains source-row x reuse, including complex lanes.
    T xr=T(0),xi=T(0);
    if(mode==26 && live) {
      xr=hcu_load<T>(X,(C?2:1)*row*xs,type);
      if(C) xi=hcu_load<T>(X,2*row*xs+1,type);
    }
#if defined(FLAGSPARSE_HCU_VECTOR_PAIR)
    re=hcu_pair_dot(A,I,X,b,e,xs,type,ib,sub,width);
#elif defined(FLAGSPARSE_HCU_NON_MODE) && (FLAGSPARSE_HCU_NON_MODE == 17 || FLAGSPARSE_HCU_NON_MODE == 18)
    long long start=aligned && width>=16 && e-b>width?b & -((long long)width):b;
    // Issue two independent column gathers before consuming either product.
    // Retain the original per-lane addition order and handle alignment padding.
    long long p=start+sub;
    if(p<b) p+=width;
    for(; e-p>width; p+=2*width) {
      long long i0=hcu_index(I,p,ib),i1=hcu_index(I,p+width,ib);
      T r0,i0v,r1,i1v;
      hcu_product<T,C>(A,X,p,i0,xs,type,false,r0,i0v);
      hcu_product<T,C>(A,X,p+width,i1,xs,type,false,r1,i1v);
      re=hcu_add(hcu_add(re,r0),r1);
      if(C) im=hcu_add(hcu_add(im,i0v),i1v);
    }
    if(p<e) {
      T rr,ii;
      hcu_product<T,C>(A,X,p,hcu_index(I,p,ib),xs,type,false,rr,ii);
      re=hcu_add(re,rr); if(C) im=hcu_add(im,ii);
    }
#else
    long long start=aligned && width>=16 && e-b>width?b/width*width:b;
    for(long long p=start+sub;p<e;p+=width) if(p>=b && live) {
      T rr,ii;
      if(mode==26) {
        T ar=hcu_load<T>(A,(C?2:1)*p,type);
        rr=hcu_mul(ar,xr); ii=T(0);
        if(C) {
          T ai=hcu_load<T>(A,2*p+1,type); if(conj) ai=-ai;
          rr=hcu_add(rr,-hcu_mul(ai,xi)); ii=hcu_add(hcu_mul(ar,xi),hcu_mul(ai,xr));
        }
        alpha_put<T,C>(Y,hcu_index(I,p,ib),ys,rr,ii,yt,true);
      } else {
        hcu_product<T,C>(A,X,p,hcu_index(I,p,ib),xs,type,false,rr,ii);
        re=hcu_add(re,rr); if(C) im=hcu_add(im,ii);
      }
    }
#endif
    for(int d=width/2;d;d/=2) {
      T rr=alpha_down(re,d),ii=alpha_down(im,d);
      if(sub+d<width) { re=hcu_add(re,rr); if(C) im=hcu_add(im,ii); }
    }
    if(mode!=26 && live && sub==0) alpha_put<T,C>(Y,row,ys,re,im,yt,false);
  }
}

// Line-enhance owns a resident row group. Each consumer retains its private
// sum across ALL producer rounds; only the final reduction writes output.
template <typename T,bool C>
static __device__ __forceinline__ void alpha_line(GConst A,GConst I,GConst P,GConst X,
    GMutable Y,long long lo,long long hi,long long xs,long long ys,
    int type,int ib,int pb,int yt,int q,int width,bool coalesced) {
  T *real=(T*)alpha_scratch(), *imag=real+ALPHA_TILE;
  int tid=threadIdx.x,sub=tid%width;
  long long row=lo+tid/width;
  bool live=row<hi;
  long long b=live?hcu_index(P,row,pb):0,e=live?hcu_index(P,row+1,pb):0;
  long long begin=hcu_index(P,lo,pb),end=hcu_index(P,hi,pb);
  T re=T(0),im=T(0);
  for(long long base=begin;base<end;base+=q) {
    long long stop=alpha_min(base+q,end);
#if defined(FLAGSPARSE_HCU_NON_MODE) && FLAGSPARSE_HCU_NON_MODE == 22
    // Only the intersection [base,stop) is read by the consumers below.
    for(int k=tid;k<stop-base;k+=blockDim.x) {
      T rr,ii;
      hcu_product<T,C>(A,X,base+k,hcu_index(I,base+k,ib),xs,type,false,rr,ii);
#else
    for(int k=tid;k<q;k+=blockDim.x) {
      T rr=T(0),ii=T(0);
      if(base+k<stop) hcu_product<T,C>(A,X,base+k,hcu_index(I,base+k,ib),xs,type,false,rr,ii);
#endif
      real[k]=rr; if(C) imag[k]=ii;
    }
    __syncthreads();
    long long first=b>base?b:base,last=e<stop?e:stop;
    for(long long p=first+sub;live && p<last;p+=width) {
      re=hcu_add(re,real[p-base]); if(C) im=hcu_add(im,imag[p-base]);
    }
    __syncthreads(); // every thread has finished consuming before reuse
  }
  for(int d=width/2;d;d/=2) {
    T rr=alpha_down(re,d),ii=alpha_down(im,d);
    if(sub+d<width) { re=hcu_add(re,rr); if(C) im=hcu_add(im,ii); }
  }
  if(coalesced) {
    // CTA-wide leader compaction, not just a shuffle inside each warp.
    if(sub==0) { real[tid/width]=re; if(C) imag[tid/width]=im; }
    __syncthreads();
    if(lo+tid<hi) alpha_put<T,C>(Y,lo+tid,ys,real[tid],C?imag[tid]:T(0),yt,false);
    __syncthreads();
  } else if(live && sub==0) alpha_put<T,C>(Y,row,ys,re,im,yt,false);
}

// Continuous producer plus independent subgroup consumers. The producer's
// shared products stay in COMPUTE precision; no half intermediate narrowing.
template <typename T,bool C>
static __device__ __forceinline__ void alpha_window(GConst A,GConst I,GConst P,GConst X,
    GMutable Y,long long lo,long long hi,long long begin,long long end,long long xs,long long ys,
    int type,int ib,int pb,int yt,int q,int width,bool atomic,bool coalesced) {
  T *real=(T*)alpha_scratch();
  T *imag=real+ALPHA_TILE;
  int sub=threadIdx.x%width, allgroups=blockDim.x/width;
  T *output_re=imag+ALPHA_TILE,*output_im=output_re+blockDim.x;
  for(long long base=begin;base<end;base+=q) {
    long long stop=alpha_min(base+q,end);
    for(int k=threadIdx.x;k<q;k+=blockDim.x) {
      T rr=T(0),ii=T(0);
      if(base+k<stop) hcu_product<T,C>(A,X,base+k,hcu_index(I,base+k,ib),xs,type,false,rr,ii);
      real[k]=rr; if(C) imag[k]=ii;
    }
    __syncthreads();
    for(long long first=lo;first<hi;first+=allgroups) {
      long long row=first+threadIdx.x/width; bool live=row<hi;
      long long b=live?hcu_index(P,row,pb):0,e=live?hcu_index(P,row+1,pb):0;
      b=b>base?b:base; e=e<stop?e:stop;
      T rr=T(0),ii=T(0);
      for(long long p=b+sub;live && p<e;p+=width) {
        rr=hcu_add(rr,real[p-base]); if(C) ii=hcu_add(ii,imag[p-base]);
      }
      for(int d=width/2;d;d/=2) {
        T r=alpha_down(rr,d),i=alpha_down(ii,d);
        if(sub+d<width) { rr=hcu_add(rr,r); if(C) ii=hcu_add(ii,i); }
      }
      // Keep products intact for subsequent row strips. A separate shared
      // slice compacts ALL CTA leaders to consecutive output threads.
      if(coalesced) {
        if(sub==0) { output_re[threadIdx.x/width]=rr; if(C) output_im[threadIdx.x/width]=ii; }
        __syncthreads();
        row=first+threadIdx.x; live=threadIdx.x<allgroups && row<hi;
        if(live) { rr=output_re[threadIdx.x]; if(C) ii=output_im[threadIdx.x]; }
      } else live=live && sub==0;
      if(live) {
        if(!atomic) {
          rr=hcu_add(rr,hcu_load<T>(Y,(C?2:1)*row*ys,yt));
          if(C) ii=hcu_add(ii,hcu_load<T>(Y,2*row*ys+1,yt));
        }
        alpha_put<T,C>(Y,row,ys,rr,ii,yt,atomic);
      }
      if(coalesced) __syncthreads();
    }
    __syncthreads(); // every CTA thread, after all private consumer loops
  }
}
static __device__ __forceinline__ long long alpha_corank(GConst P,long long d,long long m,int pb) {
  long long lo=0,hi=m;
  while(lo<hi) {
    long long mid=lo+(hi-lo+1)/2;
    if(hcu_index(P,mid,pb)<=d-mid) lo=mid; else hi=mid-1;
  }
  return lo;
}
template <typename T,bool C>
static __device__ __forceinline__ void alpha_merge_emit(GMutable Y,GMutable Aux,
    long long row,long long startrow,long long rowstart,long long rowend,
    long long begin,long long end,long long tid,long long slots,long long ys,
    int yt,T re,T im,bool boundary,T &fr,T &fi,T &lr,T &li) {
  if(!boundary) { alpha_put<T,C>(Y,row,ys,re,im,yt,true); return; }
  if(rowstart>=begin && rowend<end) { alpha_put<T,C>(Y,row,ys,re,im,yt,false); return; }
  if(row==startrow) { fr=re; if(C) fi=im; }
  else { lr=re; if(C) li=im; }
}
// Merge-path event consumption. Full rows and boundary records are disjoint.
// Boundary mode merges thread fragments into two ordered CTA records for fixup.

template <typename T>
static __device__ __forceinline__ T alpha_storage(const unsigned char *ptr, long long index, int type) {
  if(type==0) return T(__half2float(__ushort_as_half(((const unsigned short*)ptr)[index])));
  if(type==1) return T(__uint_as_float(unsigned(((const unsigned short*)ptr)[index])<<16));
  if(type==2) return T(((const float*)ptr)[index]);
  return T(((const double*)ptr)[index]);
}

template <typename T,bool C>
static __device__ __forceinline__ void alpha_merge(GConst A,GConst I,GConst P,GConst X,
    GMutable Y,GMutable Aux,long long m,long long z,long long xs,long long ys,
    int type,int ib,int pb,int yt,int ipt,bool boundary,bool implicit_header) {

  // Bounded CTA staging of ORIGINAL storage bits and both index streams.
  // Payload is packed by storage dtype; allocation is a conservative fixed
  // maximum (not a claim that half inputs halve the allocated shared bytes).
  unsigned char *values=alpha_scratch();
  long long *columns=(long long*)(values+16*ALPHA_TILE);
  long long *pointers=columns+ALPHA_TILE;
  long long offset=boundary && !implicit_header?((GCP<long long>)Aux)[0]:0;
  long long block_begin=(offset+(long long)blockIdx.x*blockDim.x)*ipt;
  long long block_end=alpha_min(block_begin+(long long)blockDim.x*ipt,m+z);
  block_begin=alpha_min(block_begin,m+z);
  long long row_lo=alpha_corank(P,block_begin,m,pb), row_hi=alpha_corank(P,block_end,m,pb);
  long long p_lo=block_begin-row_lo,p_hi=block_end-row_hi;
  for(long long k=threadIdx.x;k<=row_hi-row_lo+1;k+=blockDim.x)
    if(row_lo+k<=m) pointers[k]=hcu_index(P,row_lo+k,pb);
  int bytes=(type<2?2:type==2?4:8)*(C?2:1);
  for(long long k=threadIdx.x;k<p_hi-p_lo;k+=blockDim.x) {
    columns[k]=hcu_index(I,p_lo+k,ib);
    for(int j=0;j<bytes;++j) values[k*bytes+j]=((GCP<unsigned char>)A)[(p_lo+k)*bytes+j];
  }
  __syncthreads();

  long long tid=(long long)blockIdx.x*blockDim.x+threadIdx.x;
  long long slots=implicit_header?2LL*gridDim.x:(boundary?((GCP<long long>)Aux)[1]:0);
  long long begin=(offset+tid)*ipt, end=alpha_min(begin+ipt,m+z);
  long long row=row_lo, right=row_hi;
  while(row<right) { long long mid=row+(right-row+1)/2;
    if(pointers[mid-row_lo]<=alpha_min(begin,m+z)-mid) row=mid; else right=mid-1; }
  long long first=row, last=row, upper=row_hi;
  while(last<upper) { long long mid=last+(upper-last+1)/2;
    if(pointers[mid-row_lo]<=end-mid) last=mid; else upper=mid-1; }
  T fr=T(0),fi=T(0),lr=T(0),li=T(0);
  long long p=alpha_min(begin,m+z)-row;
  T re=T(0),im=T(0); bool has=false;
  for(long long d=begin;d<end;++d) {
    long long stop=pointers[row-row_lo+1];
    if(p==stop) {
      if(has) alpha_merge_emit<T,C>(Y,Aux,row,first,hcu_index(P,row,pb)+row,stop+row,
          begin,end,tid,slots,ys,yt,re,im,boundary,fr,fi,lr,li);
      ++row; re=T(0); im=T(0); has=false;
    } else {
      long long k=p-p_lo, col=columns[k];
      T ar=alpha_storage<T>(values,(C?2:1)*k,type);
      T xr=hcu_load<T>(X,(C?2:1)*col*xs,type);
      T rr=hcu_mul(ar,xr),ii=T(0);
      if(C) {
        T ai=alpha_storage<T>(values,2*k+1,type),xi=hcu_load<T>(X,2*col*xs+1,type);
        rr=hcu_add(rr,-hcu_mul(ai,xi)); ii=hcu_add(hcu_mul(ar,xi),hcu_mul(ai,xr));
      }
      re=hcu_add(re,rr); if(C) im=hcu_add(im,ii); ++p; has=true;
    }
  }
  if(boundary) {
    if(has) alpha_merge_emit<T,C>(Y,Aux,row,first,hcu_index(P,row,pb)+row,
        hcu_index(P,row+1,pb)+row,begin,end,tid,slots,ys,yt,re,im,true,fr,fi,lr,li);

    // All original shared input consumers have finished. Reuse the arena
    // to merge thread boundaries inside the CTA before exporting two records.
    __syncthreads();
    int n=2*blockDim.x,t=threadIdx.x;
    long long *rows=(long long*)alpha_scratch();
    T *sums=(T*)(rows+n);
    rows[2*t]=first; rows[2*t+1]=last;
    sums[(C?2:1)*(2*t)]=fr; sums[(C?2:1)*(2*t+1)]=lr;
    if(C) { sums[4*t+1]=fi; sums[4*t+3]=li; }
    __syncthreads();
    for(int d=1;d<n;d*=2) {
      T rr[2],ii[2];
      for(int j=0;j<2;++j) {
        int k=t+j*blockDim.x;
        rr[j]=sums[(C?2:1)*k]; ii[j]=C?sums[2*k+1]:T(0);
        if(k>=d && rows[k-d]==rows[k]) {
          rr[j]=hcu_add(sums[(C?2:1)*(k-d)],rr[j]);
          if(C) ii[j]=hcu_add(sums[2*(k-d)+1],ii[j]);
        }
      }
      __syncthreads();
      for(int j=0;j<2;++j) {
        int k=t+j*blockDim.x;
        sums[(C?2:1)*k]=rr[j]; if(C) sums[2*k+1]=ii[j];
      }
      __syncthreads();
    }
    GP<long long> owners=((GP<long long>)Aux)+2;
    GP<T> output=(GP<T>)(((GP<unsigned char>)Aux)+16+slots*8);
    long long outslot=2*(long long)blockIdx.x;
    if(t==0) {
      owners[outslot]=row_lo; owners[outslot+1]=row_hi;
      output[(C?2:1)*outslot]=T(0); output[(C?2:1)*(outslot+1)]=T(0);
      if(C) { output[2*outslot+1]=T(0); output[2*outslot+3]=T(0); }
    }
    __syncthreads();
    for(int j=0;j<2;++j) {
      int k=t+j*blockDim.x; long long r=rows[k];
      if(r<m && (k+1==n || rows[k+1]!=r)) {
        T rr=sums[(C?2:1)*k],ii=C?sums[2*k+1]:T(0);
        bool complete=hcu_index(P,r,pb)+r>=block_begin && hcu_index(P,r+1,pb)+r<block_end;
        if(complete) {
          // A row completed by one thread may already have been written.
          rr=hcu_add(rr,hcu_load<T>(Y,(C?2:1)*r*ys,yt));
          if(C) ii=hcu_add(ii,hcu_load<T>(Y,2*r*ys+1,yt));
          alpha_put<T,C>(Y,r,ys,rr,ii,yt,false);
        } else {
          long long s=outslot+(r==row_lo?0:1);
          output[(C?2:1)*s]=rr; if(C) output[2*s+1]=ii;
        }
      }
    }

  } else {
    // Every lane reaches the final segmented collective, including padding.
    alpha_select_flush<T,C>(Y,row,row<m,true,re,im,ys,true);
  }
}

template <typename T,bool C>
static __device__ __forceinline__ void alpha_row_segment(GConst A,GConst I,GConst X,
    GMutable Y,long long row,long long b,long long e,long long xs,long long ys,
    int type,int ib,int yt,int chunk,bool atomic) {
  T re=T(0),im=T(0);
  for(long long base=b;base<e;base+=chunk) {
    long long end=alpha_min(base+chunk,e);
    for(long long p=base+threadIdx.x;p<end;p+=blockDim.x) {
      T rr,ii; hcu_product<T,C>(A,X,p,hcu_index(I,p,ib),xs,type,false,rr,ii);
      re=hcu_add(re,rr); if(C) im=hcu_add(im,ii);
    }
  }
  for(int d=ALPHA_WAVE/2;d;d/=2) {
    re=hcu_add(re,alpha_down(re,d)); if(C) im=hcu_add(im,alpha_down(im,d));
  }
  T *r=(T*)alpha_scratch(), *i=r+8;
  int lane=threadIdx.x%ALPHA_WAVE,warp=threadIdx.x/ALPHA_WAVE;
  if(lane==0) { r[warp]=re; if(C) i[warp]=im; }
  __syncthreads();
  if(threadIdx.x==0) {
    re=T(0); im=T(0);
    for(int w=0;w<blockDim.x/ALPHA_WAVE;++w) { re=hcu_add(re,r[w]); if(C) im=hcu_add(im,i[w]); }
    alpha_put<T,C>(Y,row,ys,re,im,yt,atomic);
  }
  __syncthreads(); // all warp sums have been read before a following row block
}

template <typename T,bool C>
static __device__ __forceinline__ void alpha_long(GConst A,GConst I,GConst P,GConst X,
    GMutable Y,GMutable Aux,long long xs,long long ys,int type,int ib,int yt,int chunk,bool atomic) {
  long long task=blockIdx.x;
  long long row=((GCP<long long>)Aux)[3*task], b=((GCP<long long>)Aux)[3*task+1],
            e=((GCP<long long>)Aux)[3*task+2];
  alpha_row_segment<T,C>(A,I,X,Y,row,b,e,xs,ys,type,ib,yt,chunk,atomic);
}
#if defined(FLAGSPARSE_HCU_NNZ_WAVE)
// One wave owns Q*64 consecutive products. Interior rows have a unique
// writer. The two ordered boundary records per wave are merged by the
// existing run fixup, including rows that span several batches.
template <typename T>
static __device__ __forceinline__ void alpha_nnz_wave(GConst A,GConst I,GConst P,GConst X,
    GMutable Y,GMutable Aux,long long m,long long z,long long xs,long long ys,
    int type,int ib,int pb,int yt,int q,bool implicit) {
  const int lane=threadIdx.x%ALPHA_WAVE;
  const long long wave=((long long)blockIdx.x*blockDim.x+threadIdx.x)/ALPHA_WAVE;
  const long long slots=2LL*gridDim.x*blockDim.x/ALPHA_WAVE;
  const long long first=implicit ? 0 : ((GCP<long long>)Aux)[0];
  const long long begin=(first+wave*ALPHA_WAVE)*q;
  const long long end=alpha_min(begin+ALPHA_WAVE*q,z);
  GP<long long> owner=((GP<long long>)Aux)+2;
  GP<T> partial=(GP<T>)(((GP<unsigned char>)Aux)+16+slots*8);
  const long long slot=2*wave;
  if(begin>=end) {
    if(lane<2) { owner[slot+lane]=m; partial[slot+lane]=T(0); }
    return;
  }
  // Only two lanes search the CSR pointers. Both bounds are inclusive.
  long long bound=0;
  if(lane<2) bound=hcu_owner(P,lane ? end-1 : begin,m,pb);
  const long long lo=alpha_lane(bound,0), hi=alpha_lane(bound,1);
  if(lane<2) owner[slot+lane]=lane ? hi : lo;
  if(lo==hi) {
    T sum=T(0);
    for(long long pos=begin+lane;pos<end;pos+=ALPHA_WAVE) {
      T re,im;
      hcu_product<T,false>(A,X,pos,hcu_index(I,pos,ib),xs,type,false,re,im);
      sum=hcu_add(sum,re);
    }
    for(int d=ALPHA_WAVE/2;d;d/=2) sum=hcu_add(sum,alpha_down(sum,d));
    if(lane==0) { partial[slot]=sum; partial[slot+1]=T(0); }
    return;
  }
  for(long long base=lo;base<=hi;) {
    long long row=base+lane;
    long long b=row<=hi ? hcu_index(P,row,pb) : end;
    long long e=row<=hi ? hcu_index(P,row+1,pb) : end;
    b=b<begin ? begin : b;
    e=alpha_min(e,end);
    T sum=T(0);
    // Keep short rows independent. Redistribute the few long fragments
    // instead of making 63 lanes wait behind one serial inner loop.
    unsigned long long wide=__ballot(e-b>16);
    if(e-b<=16) {
      for(long long pos=b;pos<e;++pos) {
        T re,im;
        hcu_product<T,false>(A,X,pos,hcu_index(I,pos,ib),xs,type,false,re,im);
        sum=hcu_add(sum,re);
      }
    }
    while(wide) {
      int src=__builtin_ctzll(wide);
      long long left=alpha_lane(b,src),right=alpha_lane(e,src);
      T part=T(0);
      for(long long pos=left+lane;pos<right;pos+=ALPHA_WAVE) {
        T re,im;
        hcu_product<T,false>(A,X,pos,hcu_index(I,pos,ib),xs,type,false,re,im);
        part=hcu_add(part,re);
      }
      for(int d=ALPHA_WAVE/2;d;d/=2) part=hcu_add(part,alpha_down(part,d));
      T total=alpha_lane(part,0);
      if(lane==src) sum=total;
      wide&=wide-1;
    }
    if(row==lo) partial[slot]=sum;
    else if(row==hi) partial[slot+1]=sum;
    else if(row<hi && b<e) hcu_store(Y,row*ys,sum,yt);
    base+=ALPHA_WAVE;
    // Jump over long empty-row runs; the caller zeros the accumulator.
    if(base<=hi && !alpha_any(b<e))
      base=hcu_owner(P,hcu_index(P,base,pb),m,pb);
  }
}
#endif

template <typename T,bool C>
static __device__ __forceinline__ void alpha_execute(GConst A,GConst I,GConst P,GConst X,
    GMutable Y,GMutable Aux,long long m,long long z,long long xs,long long ys,
    int type,int ib,int pb,int yt,int mode,int q,int option,int flags,bool conj) {
  if(mode==16) alpha_scalar<T,C>(A,I,P,X,Y,m,xs,ys,type,ib,pb,yt,q);
  else if(mode==17 || mode==18 || mode==25 || mode==26)
    alpha_vector<T,C>(A,I,P,X,Y,Aux,m,z,xs,ys,type,ib,pb,yt,mode,q,option!=0,conj);
  else if(mode==19) alpha_selective<T,C>(A,I,P,X,Y,m,z,xs,ys,type,ib,pb,q,option!=0,flags!=0);
  else if(mode==20 || mode==21) {
#if defined(FLAGSPARSE_HCU_NNZ_WAVE)
    alpha_nnz_wave<T>(A,I,P,X,Y,Aux,m,z,xs,ys,type,ib,pb,yt,q,option!=0);
#else
#if defined(FLAGSPARSE_HCU_MERGE_GRID)
    bool implicit_header=mode==21 && option!=0;
#else
    bool implicit_header=false;
#endif
    alpha_merge<T,C>(A,I,P,X,Y,Aux,m,z,xs,ys,type,ib,pb,yt,q,mode==21,implicit_header);
#endif
  }
  else if(mode==28 || mode==29) alpha_long<T,C>(A,I,P,X,Y,Aux,xs,ys,type,ib,yt,q,mode==28);
  else {
    int width=flags&255; bool coalesced=(flags&256)!=0;
    if(mode==23) {
      long long b=(long long)blockIdx.x*q,e=alpha_min(b+q,z);
      if(b<e) alpha_window<T,C>(A,I,P,X,Y,hcu_owner(P,b,m,pb),hcu_owner(P,e-1,m,pb)+1,
          b,e,xs,ys,type,ib,pb,yt,q,width,true,coalesced);
    } else {
      long long lo=(long long)blockIdx.x*option,hi=alpha_min(lo+option,m);
      if(mode==22) {
        alpha_line<T,C>(A,I,P,X,Y,lo,hi,xs,ys,type,ib,pb,yt,q,width,coalesced);
      } else {
        // Capacity-driven row blocks within a bounded row window. Long rows
        // are exclusively handled by the separately submitted segment grid.
        for(long long r=lo;r<hi;) {
          long long b=hcu_index(P,r,pb),e=hcu_index(P,r+1,pb);
          if(e-b>q) { ++r; continue; }
          long long stop=r+1;
          while(stop<hi && hcu_index(P,stop+1,pb)-b<=q) ++stop;
          e=hcu_index(P,stop,pb);
          if(stop-r==1) {
            // Original adaptive's single-row vector branch bypasses shared
            // product staging; the entire CTA cooperates on this one row.
            alpha_row_segment<T,C>(A,I,X,Y,r,b,e,xs,ys,type,ib,yt,q,false);
          } else {
            int v=stop-r>blockDim.x/width?1:width;
            alpha_window<T,C>(A,I,P,X,Y,r,stop,b,e,xs,ys,type,ib,pb,yt,q,v,false,coalesced);
          }
          r=stop;
        }
      }
    }
  }
}
#endif // FLAGSPARSE_ALPHA_RAW


extern "C" __device__ void flagsparse_w1_spmv(
    GConst A, GConst I, GConst P, GConst X, GMutable Y, GMutable Counters,
    long long M, long long Z, long long XS, long long YS,
    int Type, int IBits, int PBits, int YType, int Compute64, int Complex,
    int Mode, int Q, int OwnerReuse, int FlushChunk, int Conjugate, int Diagnostics) {
#if defined(FLAGSPARSE_ALPHA_RAW)
#if defined(FLAGSPARSE_HCU_NON_MODE)
  // Only Non plans with one Raw mode bind these constants. DTK can remove
  // unrelated modes (including scratch/barriers) before Raw IR extraction.
  Mode=FLAGSPARSE_HCU_NON_MODE;
  Q=FLAGSPARSE_HCU_NON_Q;
#endif
  if (Mode >= 16) {
    if (Compute64) {
      if (Complex) alpha_execute<double,true>(A,I,P,X,Y,Counters,M,Z,XS,YS,Type,IBits,PBits,YType,Mode,Q,OwnerReuse,FlushChunk,Conjugate);
      else alpha_execute<double,false>(A,I,P,X,Y,Counters,M,Z,XS,YS,Type,IBits,PBits,YType,Mode,Q,OwnerReuse,FlushChunk,Conjugate);
    } else {
      if (Complex) alpha_execute<float,true>(A,I,P,X,Y,Counters,M,Z,XS,YS,Type,IBits,PBits,YType,Mode,Q,OwnerReuse,FlushChunk,Conjugate);
      else alpha_execute<float,false>(A,I,P,X,Y,Counters,M,Z,XS,YS,Type,IBits,PBits,YType,Mode,Q,OwnerReuse,FlushChunk,Conjugate);
    }
    return;
  }
#else
  if (Compute64) {
    if (Complex) hcu_dispatch<double,true>(A,I,P,X,Y,Counters,M,Z,XS,YS,Type,IBits,PBits,YType,Mode,Q,OwnerReuse,FlushChunk,Conjugate,Diagnostics);
    else hcu_dispatch<double,false>(A,I,P,X,Y,Counters,M,Z,XS,YS,Type,IBits,PBits,YType,Mode,Q,OwnerReuse,FlushChunk,Conjugate,Diagnostics);
  } else {
    if (Complex) hcu_dispatch<float,true>(A,I,P,X,Y,Counters,M,Z,XS,YS,Type,IBits,PBits,YType,Mode,Q,OwnerReuse,FlushChunk,Conjugate,Diagnostics);
    else hcu_dispatch<float,false>(A,I,P,X,Y,Counters,M,Z,XS,YS,Type,IBits,PBits,YType,Mode,Q,OwnerReuse,FlushChunk,Conjugate,Diagnostics);
  }
#endif
}
