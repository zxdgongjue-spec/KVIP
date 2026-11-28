// SPDX-License-Identifier: Apache-2.0
// Randomize the interleaving of the real device vote with ordinary fourth-arriver
// claims. A failed lane or long row must never start another physical owner early.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <random>
#include <set>

#define __aicore__
#define __gm__
#define __simt_vf__
#define __simt_callee__
#define LAUNCH_BOUND(x)
struct { unsigned x; } threadIdx{};
namespace pipeline_ab { struct Args {uintptr_t updateBindings;}; }
namespace rotating {struct Context {uintptr_t args,rowOwners;uint64_t outputStride; struct {uint32_t batch,resident,history;} shape;};}
struct KvafExecuteBatchGetKernelArgs {uint32_t output_rows;};
namespace terminal_runtime {struct TerminalRowSchedule {uint32_t reserved[29]{},order[32]{},next{};};}
inline uint32_t asc_atomic_add(uint32_t* p,uint32_t n){auto a=*p;*p+=n;return a;}
template<class T> T asc_ldcg(T* p){return *p;}
inline void asc_stcg(uint32_t* p,uint32_t n){*p=n;}
inline void asc_threadfence(){}
inline uint32_t asc_ballot(bool v){return v?1:0;}
namespace kvaf_device {void CleanCacheLines(uint8_t*,uint32_t){}}
namespace Simt {struct Dim3{int x,y,z;};template<auto F, class... A> void VF_CALL(Dim3,A... a){ F(a...); }}
enum class HardEvent {V_S};
constexpr unsigned EVENT_ID0=0;
template<HardEvent> void SetFlag(unsigned){}
template<HardEvent> void WaitFlag(unsigned){}
#include "near_row.h"
int main(){
    std::mt19937 rng(923);
    for(unsigned round=0;round<4000;++round){
        bs20_tail::Schedule s{};
        s.next=16;
        for(unsigned r=0;r<20;++r)s.order[r]=r;
        std::shuffle(s.order,s.order+20,rng);
        std::array<unsigned,64> arrivals{};
        for(unsigned i=0;i<64;++i)arrivals[i]=i;
        std::shuffle(arrivals.begin(),arrivals.end(),rng);
        std::set<unsigned> seen(s.order,s.order+16);
        unsigned ok[16]{},num[16]{};
        auto claimNormal=[&](){auto rank=s.next++;if(rank<20)assert(seen.insert(s.order[rank]).second);};
        for(auto a:arrivals){
            auto team=a/4;
            bool safe=(rng()%5)!=0;
            ok[team]+=safe;
            ++num[team];
            bs20_tail::Vote(&s,team,safe);
            const auto word=s.reserved[team];
            if(num[team]!=4){assert(!(word&bs20_tail::kPublished));continue;}
            assert(word&bs20_tail::kPublished);
            const auto child=word&~bs20_tail::kPublished;
            if(child<20){assert(ok[team]==4);assert(seen.insert(child).second);}
            claimNormal();
        }
        assert(seen.size()==20);
    }
    std::array<uint64_t,24> u{};std::array<int32_t,20> owners;
    std::array<int64_t,80> valid,unpack; valid.fill(1);
    for(int r=0;r<20;++r)owners[r]=r+1;
    for(int i=0;i<80;++i)unpack[i]=i;
    KvafExecuteBatchGetKernelArgs transport{21*128};
    rotating::Context c{uintptr_t(&transport),uintptr_t(owners.data()),128,{20,128,512}};
    pipeline_ab::Args a{uintptr_t(u.data())};
    u[7]=512;u[9]=uintptr_t(owners.data());u[20]=uintptr_t(unpack.data());
    u[21]=uintptr_t(valid.data());u[22]=1;u[23]=2;
    auto direct=[&](){for(threadIdx.x=0;threadIdx.x<32;++threadIdx.x)if(!bs20_tail::LiveDirect(&a,&c))return false;return true;};
    assert(direct());owners[19]=1;assert(!direct());owners[19]=20;
    valid[79]=0;assert(!direct());valid[79]=1;unpack[72]=3;assert(!direct());unpack[72]=72;
    transport.output_rows=20*128;assert(!direct());
    std::cout<<"PASS 4000 actual schedule interleavings; owner, last-Q route and destination bounds\n";
}
