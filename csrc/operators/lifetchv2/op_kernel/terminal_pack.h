#pragma once

using namespace AscendC;
#if defined(LIFETCH_V2_MIX_CCU)
#include "post_pack_address.h"
#endif

// V1 pack ABI. Each request owns the original claim and mapping flag lines.
constexpr uint32_t kCursorLine = 28;
constexpr uint32_t kStateWords = 29 * kPostWords;
constexpr uint32_t kMappingFlags = 24 * kPostWords;

__simt_vf__ __aicore__ LAUNCH_BOUND(512) inline void PackUniqueLocal(
 __ubuf__ uint32_t* input, uint32_t misses, uint32_t q,
 __gm__ uint32_t* mapping, __ubuf__ uint32_t* ids, __ubuf__ uint32_t* counter,
 __gm__ uint32_t* cursor, __gm__ uint32_t* lru, uint32_t slotCapacity, uint32_t resident,
 __gm__ uint32_t* changes, __gm__ uint32_t* changeSlots,
 __gm__ uint32_t* flags
#if defined(LIFETCH_V2_MIX_CCU)
 , const __gm__ kvaf::ccu::CcuResolveArgs* lease, const __gm__ lifetchv2::GatherBindings* gather,
 __gm__ uint64_t* addresses, uint32_t owner, uint64_t outputBase, uint32_t step,
 __ubuf__ uint32_t* localSlots
#endif
 ) {
 constexpr uint32_t generation = 1;
 const uint32_t tid=threadIdx.x,lane=tid%32;
 if(tid>=2 && tid<9 && tid!=5)counter[tid]=0;
 asc_syncthreads();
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
  if(!lane){asc_stcg(flags+20*32+q,generation);asc_threadfence();}
  uint32_t ready;
  do{bool done=lane>=q+1 || asc_ldcg(flags+20*32+lane)>=generation;ready=asc_ballot(done);}while(ready!=UINT32_MAX);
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
  uint32_t slotBase=0;if(!lane && count)slotBase=asc_atomic_add(cursor,count);slotBase=asc_shfl(slotBase,0);
  if(!lane){counter[0]=count;counter[1]=slotBase;}
  asc_threadfence_block();if(!lane)*reinterpret_cast<__ubuf__ volatile uint32_t*>(counter+2)=1;
  for(uint32_t i=lane;i<count;i+=96){uint32_t token=ids[i],ordinal=slotBase+i;
   asc_stcg(changes+ordinal,token);
   if (ordinal < slotCapacity) {
    uint32_t physical=asc_ldcg(lru+ordinal);
    if (physical < resident) {
     asc_stcg(mapping+token,physical);asc_stcg(changeSlots+ordinal,physical);
    } else {
     asc_atomic_or(counter+8,static_cast<uint32_t>(lifetchv2::LiduStatus::InvalidCandidate));
    }
   }
  }
  asc_threadfence();
  uint32_t finished;do{bool done=lane>=2 || *reinterpret_cast<__ubuf__ volatile uint32_t*>(counter+3+lane)==1;finished=asc_ballot(done);}while(finished!=UINT32_MAX);
  if(!lane){asc_stcg(flags+kMappingFlags+q,generation);asc_threadfence();}
 }else if(tid<96){
  uint32_t ready;do{bool done=*reinterpret_cast<__ubuf__ volatile uint32_t*>(counter+2)==1;ready=asc_ballot(done);}while(ready!=UINT32_MAX);
  asc_threadfence_block();
  uint32_t count=counter[0],slotBase=counter[1];
  for(uint32_t i=tid;i<count;i+=96){uint32_t token=ids[i],ordinal=slotBase+i;
   asc_stcg(changes+ordinal,token);
   if (ordinal < slotCapacity) {
    uint32_t physical=asc_ldcg(lru+ordinal);
    if (physical < resident) {
     asc_stcg(mapping+token,physical);asc_stcg(changeSlots+ordinal,physical);
    } else {
     asc_atomic_or(counter+8,static_cast<uint32_t>(lifetchv2::LiduStatus::InvalidCandidate));
    }
   }
  }
  asc_threadfence();asc_threadfence_block();if(!lane)*reinterpret_cast<__ubuf__ volatile uint32_t*>(counter+2+tid/32)=1;
 }
#if defined(LIFETCH_V2_MIX_CCU)
 else if (lease) {
    // Warp zero has consumed all input tokens before publishing counter[2].
    // The 13 other warps resolve the packed slice while warps 0..2 install
    // the mappings. An expanded LRU is resolved again from the final list.
    uint32_t ready;
    do {
        ready = asc_ballot(*reinterpret_cast<__ubuf__ volatile uint32_t*>(counter + 2) == 1);
    } while (ready != UINT32_MAX);
    asc_threadfence_block();
    const uint32_t n = counter[0], first = counter[1];
    for (uint32_t i = tid - 96; i < n; i += 416) {
        if (first + i >= slotCapacity) continue;
        const uint32_t physical = asc_ldcg(lru + first + i);
        if (physical < resident && !post_pack::Resolve(lease, gather, addresses, owner, outputBase,
            step, ids[i], physical, reinterpret_cast<__ubuf__ uint64_t*>(input) + 2 * i, localSlots + i))
            asc_atomic_or(counter + 8, uint32_t(lifetchv2::LiduStatus::InvalidTransportAddress));
    }
 }
#endif
 asc_syncthreads();
 if(tid<32){uint32_t ready;
  do{ready=asc_ballot(lane>=4 || asc_ldcg(flags+kMappingFlags+lane)>=generation);}while(ready!=UINT32_MAX);
  if(!lane)counter[13]=asc_ldcg(cursor);
 }
}
