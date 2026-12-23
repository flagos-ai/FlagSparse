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


// AlphaSparse CSR families: separate helpers, unchanged legacy modes 0..2.
// The sole exported Raw ABI is retained for the FlagTree 0.6 parser.
#if defined(FLAGSPARSE_ALPHA_RAW)
enum { ALPHA_WAVE = 32, ALPHA_TILE = 1024 };
static __device__ __forceinline__ unsigned char *alpha_scratch() {
  // One CTA-local arena shared by disjoint modes/phases, never a global pool.
  __shared__ __align__(16) unsigned char storage[32784];
  return storage;
}
template <typename T> static __device__ __forceinline__ T alpha_down(T v, int d) { return __shfl_down_sync(0xffffffffu,v,d); }
template <typename T> static __device__ __forceinline__ T alpha_up(T v, int d) { return __shfl_up_sync(0xffffffffu,v,d); }
template <typename T> static __device__ __forceinline__ T alpha_lane(T v, int l) { return __shfl_sync(0xffffffffu,v,l); }
static __device__ __forceinline__ bool alpha_any(bool v) { return __ballot_sync(0xffffffffu,v)!=0; }
static __device__ __forceinline__ long long alpha_min(long long a, long long b) { return a<b?a:b; }

template <typename T, bool C>
static __device__ __forceinline__ void alpha_put(GMutable Y, long long row, long long ys,
    T re, T im, int yt, bool atomic) {
  if (atomic) {
    fs_atomic(Y, (C?2:1)*row*ys, re);
    if (C) fs_atomic(Y, 2*row*ys+1, im);
  } else {
    fs_store(Y, (C?2:1)*row*ys, re, yt);
    if (C) fs_store(Y, 2*row*ys+1, im, yt);
  }
}
static __device__ __forceinline__ int alpha_width(long long nnz, long long rows) {
  long long mean=nnz/(rows>0?rows:1);
  return mean<4?2:mean<8?4:mean<16?8:mean<32?16:ALPHA_WAVE;
}
static __device__ __forceinline__ long long alpha_predict(GConst P, long long p,
    long long seed, long long m, int bits) {
  long long row=seed;
  if (p<fs_index(P,row+1,bits)) return row;
  for (int k=0;k<3 && row+1<m;++k) {
    ++row;
    if (p<fs_index(P,row+1,bits)) return row;
  }
  long long lo=row, step=1, hi=row;
  while (hi<m-1 && fs_index(P,hi+1,bits)<=p) {
    lo=hi+1;
    long long remain=m-1-row;
    hi=row+alpha_min(step,remain);
    if (step>=remain) break;
    step=step>remain/2?remain:step*2;
  }
  while(lo<hi) {
    long long mid=lo+(hi-lo)/2;
    if (fs_index(P,mid+1,bits)<=p) lo=mid+1; else hi=mid;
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
      sr=fs_add(sr,rr); if(C) si=fs_add(si,ii);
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
  long long seed=lane==0?fs_owner(P,begin,m,pb):0;
  seed=alpha_lane(seed,0);
  long long owner=seed, rowend=fs_index(P,seed+1,pb), predict=seed;
  bool live=false; T re=T(0),im=T(0);
  for(long long base=begin;base<end;base+=ALPHA_WAVE) {
    long long p=base+lane; bool nextlive=p<end;
    long long next=owner, nextend=rowend;
    if(nextlive && (!live || p>=rowend)) {
      next=predictive?alpha_predict(P,p,predict,m,pb):fs_owner(P,p,m,pb);
      nextend=fs_index(P,next+1,pb);
    }
    bool changed=live && (!nextlive || next!=owner);
    if(alpha_any(changed)) alpha_select_flush<T,C>(Y,owner,live,changed,re,im,ys,all);
    owner=next; rowend=nextend; live=nextlive;
    if(live) {
      T rr,ii; fs_product<T,C>(A,X,p,fs_index(I,p,ib),xs,type,false,rr,ii);
      re=fs_add(re,rr); if(C) im=fs_add(im,ii);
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
  T re[8]={}, im[8]={};
  long long start=fs_index(P,row,pb), end=fs_index(P,row+1,pb);
  for(long long p=start;p<end;p+=unroll) {
    #pragma unroll
    for(int j=0;j<8;++j) if(j<unroll && p+j<end) {
      T rr,ii; fs_product<T,C>(A,X,p+j,fs_index(I,p+j,ib),xs,type,false,rr,ii);
      re[j]=fs_add(re[j],rr); if(C) im[j]=fs_add(im[j],ii);
    }
  }
  T rr=T(0),ii=T(0);
  #pragma unroll
  for(int j=0;j<8;++j) { rr=fs_add(rr,re[j]); if(C) ii=fs_add(ii,im[j]); }
  alpha_put<T,C>(Y,row,ys,rr,ii,yt,false);
}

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
    first=warp==0?0:(z?fs_owner(P,cut,m,pb):m);
    last=warp+1==nw?m:(z?fs_owner(P,next,m,pb):m);
    if(!width) width=alpha_width(fs_index(P,last,pb)-fs_index(P,first,pb),last-first);
  } else if(!width) width=alpha_width(z,m);
  int groups=ALPHA_WAVE/width, sub=lane%width;
  long long base=mode==18?first:warp*groups;
  long long stride=mode==18?groups:nw*groups;
  for(;base<last;base+=stride) {
    long long item=base+lane/width;
    bool live=item<last;
    long long row=live?(mode==25?((GCP<long long>)Aux)[item]:item):0;
    long long b=live?fs_index(P,row,pb):0,e=live?fs_index(P,row+1,pb):0;
    T re=T(0),im=T(0);
    // Native transpose retains source-row x reuse, including complex lanes.
    T xr=T(0),xi=T(0);
    if(mode==26 && live) {
      xr=fs_load<T>(X,(C?2:1)*row*xs,type);
      if(C) xi=fs_load<T>(X,2*row*xs+1,type);
    }
    long long start=aligned && width>=16 && e-b>width?b/width*width:b;
    for(long long p=start+sub;p<e;p+=width) if(p>=b && live) {
      T rr,ii;
      if(mode==26) {
        T ar=fs_load<T>(A,(C?2:1)*p,type);
        rr=fs_mul(ar,xr); ii=T(0);
        if(C) {
          T ai=fs_load<T>(A,2*p+1,type); if(conj) ai=-ai;
          rr=fs_add(rr,-fs_mul(ai,xi)); ii=fs_add(fs_mul(ar,xi),fs_mul(ai,xr));
        }
        alpha_put<T,C>(Y,fs_index(I,p,ib),ys,rr,ii,yt,true);
      } else {
        fs_product<T,C>(A,X,p,fs_index(I,p,ib),xs,type,false,rr,ii);
        re=fs_add(re,rr); if(C) im=fs_add(im,ii);
      }
    }
    for(int d=width/2;d;d/=2) {
      T rr=alpha_down(re,d),ii=alpha_down(im,d);
      if(sub+d<width) { re=fs_add(re,rr); if(C) im=fs_add(im,ii); }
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
  long long b=live?fs_index(P,row,pb):0,e=live?fs_index(P,row+1,pb):0;
  long long begin=fs_index(P,lo,pb),end=fs_index(P,hi,pb);
  T re=T(0),im=T(0);
  for(long long base=begin;base<end;base+=q) {
    long long stop=alpha_min(base+q,end);
    for(int k=tid;k<q;k+=blockDim.x) {
      T rr=T(0),ii=T(0);
      if(base+k<stop) fs_product<T,C>(A,X,base+k,fs_index(I,base+k,ib),xs,type,false,rr,ii);
      real[k]=rr; if(C) imag[k]=ii;
    }
    __syncthreads();
    long long first=b>base?b:base,last=e<stop?e:stop;
    for(long long p=first+sub;live && p<last;p+=width) {
      re=fs_add(re,real[p-base]); if(C) im=fs_add(im,imag[p-base]);
    }
    __syncthreads(); // every thread has finished consuming before reuse
  }
  for(int d=width/2;d;d/=2) {
    T rr=alpha_down(re,d),ii=alpha_down(im,d);
    if(sub+d<width) { re=fs_add(re,rr); if(C) im=fs_add(im,ii); }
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
      if(base+k<stop) fs_product<T,C>(A,X,base+k,fs_index(I,base+k,ib),xs,type,false,rr,ii);
      real[k]=rr; if(C) imag[k]=ii;
    }
    __syncthreads();
    for(long long first=lo;first<hi;first+=allgroups) {
      long long row=first+threadIdx.x/width; bool live=row<hi;
      long long b=live?fs_index(P,row,pb):0,e=live?fs_index(P,row+1,pb):0;
      b=b>base?b:base; e=e<stop?e:stop;
      T rr=T(0),ii=T(0);
      for(long long p=b+sub;live && p<e;p+=width) {
        rr=fs_add(rr,real[p-base]); if(C) ii=fs_add(ii,imag[p-base]);
      }
      for(int d=width/2;d;d/=2) {
        T r=alpha_down(rr,d),i=alpha_down(ii,d);
        if(sub+d<width) { rr=fs_add(rr,r); if(C) ii=fs_add(ii,i); }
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
          rr=fs_add(rr,fs_load<T>(Y,(C?2:1)*row*ys,yt));
          if(C) ii=fs_add(ii,fs_load<T>(Y,2*row*ys+1,yt));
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
    if(fs_index(P,mid,pb)<=d-mid) lo=mid; else hi=mid-1;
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
  // The first batch starts at zero and writes exactly two records per CTA.
  // Retain the 16-byte prefix so later batches can pass a 64-bit offset.
  long long offset=(boundary && !implicit_header)?((GCP<long long>)Aux)[0]:0;
  long long block_begin=(offset+(long long)blockIdx.x*blockDim.x)*ipt;
  long long block_end=alpha_min(block_begin+(long long)blockDim.x*ipt,m+z);
  block_begin=alpha_min(block_begin,m+z);
  long long row_lo=alpha_corank(P,block_begin,m,pb), row_hi=alpha_corank(P,block_end,m,pb);
  long long p_lo=block_begin-row_lo,p_hi=block_end-row_hi;
  for(long long k=threadIdx.x;k<=row_hi-row_lo+1;k+=blockDim.x)
    if(row_lo+k<=m) pointers[k]=fs_index(P,row_lo+k,pb);
  int bytes=(type<2?2:type==2?4:8)*(C?2:1);
  for(long long k=threadIdx.x;k<p_hi-p_lo;k+=blockDim.x) {
    columns[k]=fs_index(I,p_lo+k,ib);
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
      if(has) alpha_merge_emit<T,C>(Y,Aux,row,first,fs_index(P,row,pb)+row,stop+row,
          begin,end,tid,slots,ys,yt,re,im,boundary,fr,fi,lr,li);
      ++row; re=T(0); im=T(0); has=false;
    } else {
      long long k=p-p_lo, col=columns[k];
      T ar=alpha_storage<T>(values,(C?2:1)*k,type);
      T xr=fs_load<T>(X,(C?2:1)*col*xs,type);
      T rr=fs_mul(ar,xr),ii=T(0);
      if(C) {
        T ai=alpha_storage<T>(values,2*k+1,type),xi=fs_load<T>(X,2*col*xs+1,type);
        rr=fs_add(rr,-fs_mul(ai,xi)); ii=fs_add(fs_mul(ar,xi),fs_mul(ai,xr));
      }
      re=fs_add(re,rr); if(C) im=fs_add(im,ii); ++p; has=true;
    }
  }
  if(boundary) {
    if(has) alpha_merge_emit<T,C>(Y,Aux,row,first,fs_index(P,row,pb)+row,
        fs_index(P,row+1,pb)+row,begin,end,tid,slots,ys,yt,re,im,true,fr,fi,lr,li);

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
          rr[j]=fs_add(sums[(C?2:1)*(k-d)],rr[j]);
          if(C) ii[j]=fs_add(sums[2*(k-d)+1],ii[j]);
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
        bool complete=fs_index(P,r,pb)+r>=block_begin && fs_index(P,r+1,pb)+r<block_end;
        if(complete) {
          // A row completed by one thread may already have been written.
          rr=fs_add(rr,fs_load<T>(Y,(C?2:1)*r*ys,yt));
          if(C) ii=fs_add(ii,fs_load<T>(Y,2*r*ys+1,yt));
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
      T rr,ii; fs_product<T,C>(A,X,p,fs_index(I,p,ib),xs,type,false,rr,ii);
      re=fs_add(re,rr); if(C) im=fs_add(im,ii);
    }
  }
  for(int d=ALPHA_WAVE/2;d;d/=2) {
    re=fs_add(re,alpha_down(re,d)); if(C) im=fs_add(im,alpha_down(im,d));
  }
  T *r=(T*)alpha_scratch(), *i=r+8;
  int lane=threadIdx.x%ALPHA_WAVE,warp=threadIdx.x/ALPHA_WAVE;
  if(lane==0) { r[warp]=re; if(C) i[warp]=im; }
  __syncthreads();
  if(threadIdx.x==0) {
    re=T(0); im=T(0);
    for(int w=0;w<blockDim.x/ALPHA_WAVE;++w) { re=fs_add(re,r[w]); if(C) im=fs_add(im,i[w]); }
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
template <typename T,bool C>
static __device__ __forceinline__ void alpha_execute(GConst A,GConst I,GConst P,GConst X,
    GMutable Y,GMutable Aux,long long m,long long z,long long xs,long long ys,
    int type,int ib,int pb,int yt,int mode,int q,int option,int flags,bool conj) {
  if(mode==16) alpha_scalar<T,C>(A,I,P,X,Y,m,xs,ys,type,ib,pb,yt,q);
  else if(mode==17 || mode==18 || mode==25 || mode==26)
    alpha_vector<T,C>(A,I,P,X,Y,Aux,m,z,xs,ys,type,ib,pb,yt,mode,q,option!=0,conj);
  else if(mode==19) alpha_selective<T,C>(A,I,P,X,Y,m,z,xs,ys,type,ib,pb,q,option!=0,flags!=0);
  else if(mode==20 || mode==21) alpha_merge<T,C>(A,I,P,X,Y,Aux,m,z,xs,ys,type,ib,pb,yt,q,mode==21,mode==21 && option!=0);
  else if(mode==28 || mode==29) alpha_long<T,C>(A,I,P,X,Y,Aux,xs,ys,type,ib,yt,q,mode==28);
  else {
    int width=flags&255; bool coalesced=(flags&256)!=0;
    if(mode==23) {
      long long b=(long long)blockIdx.x*q,e=alpha_min(b+q,z);
      if(b<e) alpha_window<T,C>(A,I,P,X,Y,fs_owner(P,b,m,pb),fs_owner(P,e-1,m,pb)+1,
          b,e,xs,ys,type,ib,pb,yt,q,width,true,coalesced);
    } else {
      long long lo=(long long)blockIdx.x*option,hi=alpha_min(lo+option,m);
      if(mode==22) {
        alpha_line<T,C>(A,I,P,X,Y,lo,hi,xs,ys,type,ib,pb,yt,q,width,coalesced);
      } else {
        // Capacity-driven row blocks within a bounded row window. Long rows
        // are exclusively handled by the separately submitted segment grid.
        for(long long r=lo;r<hi;) {
          long long b=fs_index(P,r,pb),e=fs_index(P,r+1,pb);
          if(e-b>q) { ++r; continue; }
          long long stop=r+1;
          while(stop<hi && fs_index(P,stop+1,pb)-b<=q) ++stop;
          e=fs_index(P,stop,pb);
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
    if (Complex) fs_dispatch<double,true>(A,I,P,X,Y,Counters,M,Z,XS,YS,Type,IBits,PBits,YType,Mode,Q,OwnerReuse,FlushChunk,Conjugate,Diagnostics);
    else fs_dispatch<double,false>(A,I,P,X,Y,Counters,M,Z,XS,YS,Type,IBits,PBits,YType,Mode,Q,OwnerReuse,FlushChunk,Conjugate,Diagnostics);
  } else {
    if (Complex) fs_dispatch<float,true>(A,I,P,X,Y,Counters,M,Z,XS,YS,Type,IBits,PBits,YType,Mode,Q,OwnerReuse,FlushChunk,Conjugate,Diagnostics);
    else fs_dispatch<float,false>(A,I,P,X,Y,Counters,M,Z,XS,YS,Type,IBits,PBits,YType,Mode,Q,OwnerReuse,FlushChunk,Conjugate,Diagnostics);
  }
#endif
}
