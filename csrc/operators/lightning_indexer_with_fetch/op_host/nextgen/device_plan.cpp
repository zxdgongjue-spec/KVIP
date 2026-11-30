#include "device_plan.h"
#include "mtp_planner.h"
#include <cstring>

namespace nextgen {
int PackDevicePlan(const MtpPacked& p,uint32_t h,const uint32_t* ks,
                   const uint32_t* vis,DevicePlan& dst) {
    if(!ks||!vis||h<8192||h>524288||h%256||p.n<32||p.n>256||
       p.label>7||p.mode>1||p.gate>1||p.merge!=uint32_t(p.label!=0)) return -1;
    uint32_t qsum=0;
    for(uint32_t b=0;b<16;++b){
        if(ks[b]<2048||ks[b]>h||ks[b]>524288||ks[b]%128)return -1;
        uint32_t qn=0;
        for(uint32_t q=0;q<4;++q){
            const uint32_t row=4*b+q,x=vis[row];
            if(x!=p.visible[row])return -3;
            if(x){
                if(q!=qn||x<2048||x>ks[b]||(q&&x!=vis[row-1]+1))return -3;
                ++qn;
            }
        }
        if(qn<2)return -3;
        qsum+=qn;
    }
    if(qsum<56||qsum>64)return -3;
    if(p.offsets[0]!=0||p.offsets[32]!=p.n||p.row_offsets[0]!=0||
       p.row_offsets[64]!=2*p.n)return -2;
    for(uint32_t c=0;c<32;++c){
        if(p.offsets[c]>p.offsets[c+1]||p.offsets[c+1]>p.n)return -2;
        if(!p.merge&&(p.offsets[c]!=c||p.offsets[c+1]!=c+1))return -2;
    }
    for(uint32_t i=0;i<p.n;++i){
        const auto* t=p.tasks[i];
        if(t[0]>=16||t[1]>=2||t[2]>=t[3]||t[3]>ks[t[0]]/128)return -2;
        if(!p.merge&&(i!=2*t[0]+t[1]||t[2]!=0||t[3]!=ks[t[0]]/128))return -2;
    }
    bool seen[512]{};
    for(uint32_t row=0;row<64;++row){
        const uint32_t first=p.row_offsets[row],last=p.row_offsets[row+1];
        if(first>=last||last>2*p.n||last-first>8)return -2;
        uint32_t end=0;
        for(uint32_t j=first;j<last;++j){
            uint32_t id=p.row_ids[j];
            if(id>=2*p.n||seen[id])return -2;
            const auto* t=p.tasks[id/2];
            if(t[0]!=row/4||t[1]!=(row%4)/2||id%2!=row%2||t[2]!=end)return -2;
            end=t[3];seen[id]=true;
        }
        if(end!=ks[row/4]/128)return -2;
    }
    for(uint32_t id=0;id<2*p.n;++id)if(!seen[id])return -2;

    std::memset(&dst,0,sizeof(dst));
    const uint32_t score[]={kScoreMagic,kStageVersion,h,p.n,0};
    const uint32_t local[]={kLocalMagic,kStageVersion,h,p.n};
    const uint32_t global[]={kGlobalMagic,kStageVersion,h,p.n};
    std::memcpy(dst.score_control,score,sizeof(score));
    std::memcpy(dst.local_control,local,sizeof(local));
    std::memcpy(dst.global_control,global,sizeof(global));
    std::memcpy(dst.queue_offsets,p.offsets,sizeof(dst.queue_offsets));
    std::memcpy(dst.tasks,p.tasks,p.n*sizeof(p.tasks[0]));
    std::memcpy(dst.row_offsets,p.row_offsets,sizeof(dst.row_offsets));
    std::memcpy(dst.row_ids,p.row_ids,2*p.n*sizeof(p.row_ids[0]));
    return 0;
}
} // namespace nextgen
