#pragma once

// V1 terminal/parallel_post.h PackUniqueLocal: retain the three producer
// warps, Q ownership, one cursor reservation, compacting and address packing.
// V2 prepares a protected dense LRU and emits its own output format.
constexpr uint32_t kClaimLine = 4;
constexpr uint32_t kMappingLine = 8;
constexpr uint32_t kCursorLine = 12;
constexpr uint32_t kStateWords = 13 * kPostWords;

__simt_vf__ __aicore__ LAUNCH_BOUND(512) inline void PackUniqueLocal(
    __ubuf__ uint32_t* input, uint32_t misses, uint32_t q, __gm__ uint32_t* mapping,
    __ubuf__ uint32_t* ids, __ubuf__ uint32_t* counter, __gm__ uint32_t* slotCursor,
    __gm__ uint64_t* addresses, __ubuf__ uint32_t* lo, __ubuf__ uint32_t* hi,
    __ubuf__ uint32_t* slots, __gm__ uint32_t* lru, uint32_t slotCapacity,
    __ubuf__ uint32_t* error, __gm__ uint32_t* flags, uint32_t outputBase) {
 const uint32_t tid=AscendC::Simt::GetThreadIdx(),lane=tid%32;
 // High-bit owner tags sort above existing prior-window mappings.
 const uint32_t claim=0x80000000U+q;
 if(tid<96){
  for(uint32_t i=tid;i<misses;i+=96)asc_atomic_min(mapping+input[i],claim);
  asc_threadfence();
  if(tid>=32){asc_threadfence_block();if(!lane)*reinterpret_cast<__ubuf__ volatile uint32_t*>(counter+5+tid/32)=1;}
 }
 if(tid<32){
  uint32_t claimed;do{bool done=lane>=2 || *reinterpret_cast<__ubuf__ volatile uint32_t*>(counter+6+lane)==1;claimed=asc_ballot(done);}while(claimed!=UINT32_MAX);
  asc_threadfence_block();
  if(!lane){asc_stcg(flags+kClaimLine*32+q,1U);asc_threadfence();}
  uint32_t ready;
  do{bool done=lane>=q+1 || asc_ldcg(flags+kClaimLine*32+lane)!=0;ready=asc_ballot(done);}while(ready!=UINT32_MAX);
  uint32_t count=0;
  if(misses>64 && misses<=96){
   uint32_t t0=input[lane],t1=input[lane+32],t2=input[lane+64<misses?lane+64:misses-1];
   uint32_t o0=asc_ldcg(mapping+t0),o1=asc_ldcg(mapping+t1),o2=asc_ldcg(mapping+t2);
   bool f0=o0==claim,f1=o1==claim,f2=lane+64<misses && o2==claim;
   uint32_t m0=asc_ballot(f0),m1=asc_ballot(f1),m2=asc_ballot(f2),lower=(1U<<lane)-1;
   uint32_t c0=__popc(m0),c1=__popc(m1);
   if(f0)ids[__popc(m0&lower)]=t0;
   if(f1)ids[c0+__popc(m1&lower)]=t1;
   if(f2)ids[c0+c1+__popc(m2&lower)]=t2;
   count=c0+c1+__popc(m2);
  }else{
  for(uint32_t base=0;base<misses;base+=32){uint32_t i=base+lane,token=i<misses?input[i]:0;
   bool fresh=i<misses && asc_ldcg(mapping+token)==claim;uint32_t mask=asc_ballot(fresh);
   if(fresh)ids[count+__popc(mask&((1U<<lane)-1))]=token;
   count+=__popc(mask);
  }
  }
  asc_threadfence_block();
  uint32_t slotBase=0;if(!lane && count)slotBase=asc_atomic_add(slotCursor,count);slotBase=asc_shfl(slotBase,0);
  if(slotBase>slotCapacity || count>slotCapacity-slotBase){
   if(!lane)asc_atomic_or(error,8U);count=0;
  }
  if(!lane){counter[0]=count;counter[1]=slotBase;}
  asc_threadfence_block();if(!lane)*reinterpret_cast<__ubuf__ volatile uint32_t*>(counter+2)=1;
  for(uint32_t i=lane;i<count;i+=96){uint32_t token=ids[i],ordinal=slotBase+i;
   uint32_t physical=asc_ldcg(lru+ordinal);uint64_t remote=asc_ldcg(addresses+token);
   slots[i]=outputBase+physical;lo[i]=uint32_t(remote);hi[i]=uint32_t(remote>>32);
   asc_stcg(mapping+token,physical);
  }
  asc_threadfence();
  uint32_t finished;do{bool done=lane>=2 || *reinterpret_cast<__ubuf__ volatile uint32_t*>(counter+3+lane)==1;finished=asc_ballot(done);}while(finished!=UINT32_MAX);
  if(!lane){asc_stcg(flags+kMappingLine*32+q,1U);asc_threadfence();}
 }else if(tid<96){
  uint32_t ready;do{bool done=*reinterpret_cast<__ubuf__ volatile uint32_t*>(counter+2)==1;ready=asc_ballot(done);}while(ready!=UINT32_MAX);
  asc_threadfence_block();
  uint32_t count=counter[0],slotBase=counter[1];
  for(uint32_t i=tid;i<count;i+=96){uint32_t token=ids[i],ordinal=slotBase+i;
   uint32_t physical=asc_ldcg(lru+ordinal);uint64_t remote=asc_ldcg(addresses+token);
   slots[i]=outputBase+physical;lo[i]=uint32_t(remote);hi[i]=uint32_t(remote>>32);
   asc_stcg(mapping+token,physical);
  }
  asc_threadfence();asc_threadfence_block();if(!lane)*reinterpret_cast<__ubuf__ volatile uint32_t*>(counter+2+tid/32)=1;
 }
 asc_syncthreads();
}
