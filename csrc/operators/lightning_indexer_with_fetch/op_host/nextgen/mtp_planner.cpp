#include "mtp_planner.h"
#include "planner_core.hpp"

namespace {
constexpr int Effective=7;
using Visible=std::array<uint32_t,B*Q>;
struct Geometry {
    Lens l{};
    Visible v{};
    std::array<int,C> ends{};
    int total=0,upper=0,lower=0;
};
bool geometry(const uint32_t*ks,const uint32_t*vis,Geometry&g){
    if(!vis||!read_lens(ks,g.l))return false;
    int valid=0;
    for(int b=0;b<B;b++){
        int qn=0;
        for(int q=0;q<Q;q++){
            uint32_t x=vis[b*Q+q];
            if(x){
                if(q!=qn||x<K||x>uint32_t(g.l[b]*TILE)||
                    (q&&x!=vis[b*Q+q-1]+1))return false;
                qn++;
            }
            g.v[b*Q+q]=x;
        }
        if(qn<2)return false;
        valid+=qn;
    }
    if(valid<56||valid>64)return false;
    for(int i=0;i<C;i++){
        int e=ceildiv(int(std::max(g.v[2*i],g.v[2*i+1])),TILE);
        g.ends[i]=e;g.total+=e;g.upper=std::max(g.upper,e);
    }
    g.lower=std::max(ceildiv(g.total,C),ceildiv(g.upper,8));
    return true;
}
bool effective_capacity(const Geometry&g,const std::array<int,C>&order,int target,Plan&p){
    std::array<int,C> load{};
    for(int id:order){
        const int end=g.ends[id],physical=g.l[id/2];
        uint32_t b=id/2,group=id%2;
        if(!end){
            int c=0;
            for(int i=1;i<C;i++)
                if(std::tie(load[i],p.nt[i],i)<std::tie(load[c],p.nt[c],c))c=i;
            if(!p.push(c,{b,group,0,uint32_t(physical)}))return false;
            continue;
        }
        int lo=0,n=0;uint32_t used=0;
        while(lo<end){
            if(n==8)return false;
            int rem=end-lo,fit=-1,largest=-1;
            for(int i=0;i<C;i++)if(!(used&(uint32_t(1)<<i))&&load[i]<target){
                int free=target-load[i];
                if(largest<0||std::make_tuple(-free,p.nt[i],i)<
                    std::make_tuple(load[largest]-target,p.nt[largest],largest))largest=i;
                if(free>=rem&&(fit<0||std::make_tuple(free-rem,p.nt[i],i)<
                    std::make_tuple(target-load[fit]-rem,p.nt[fit],fit)))fit=i;
            }
            int c=fit>=0?fit:largest;
            if(c<0)return false;
            int take=std::min(rem,target-load[c]),hi=lo+take;
            if(!p.push(c,{b,group,uint32_t(lo),uint32_t(hi==end?physical:hi)}))return false;
            load[c]+=take;lo=hi;used|=uint32_t(1)<<c;n++;
        }
    }
    return true;
}
struct MFeatures {
    uint32_t n=0,active=0,max_tiles=0,total_tiles=0,cores=0,candidates=0,
        max_trunks=0,max_shards=0,merge_rows=0;
    std::array<uint32_t,C> loads{};
};
MFeatures mf(const Plan&p,const Geometry&g,bool clip){
    MFeatures f;f.n=p.n;f.max_shards=p.max_shards;
    for(int c=0;c<C;c++){
        int loads=0,rounds[2]={0,0};
        for(int i=p.head[c];i>=0;i=p.next[i]){
            auto t=p.t[i];int id=t.b*2+t.g;
            int end=clip?std::min(int(t.hi),g.ends[id]):int(t.hi);
            int work=std::max(0,end-int(t.lo));
            if(work){++f.active;loads+=work;}
            for(int lane=0;lane<2;lane++){
                int len=std::max(0,std::min(int(t.hi)*TILE,int(g.v[2*id+lane]))-int(t.lo)*TILE);
                f.candidates+=std::min(K,len);
                // Proxy, not exact hardware scan rounds.
                rounds[lane]+=ceildiv(len,8192);
            }
        }
        f.loads[c]=loads;f.total_tiles+=loads;f.cores+=loads>0;
        f.max_tiles=std::max(f.max_tiles,uint32_t(loads));
        f.max_trunks=std::max(f.max_trunks,uint32_t(std::max(rounds[0],rounds[1])));
    }
    for(int id=0;id<C;id++)if(p.shards[id]>1)
        f.merge_rows+=int(g.v[2*id]!=0)+int(g.v[2*id+1]!=0);
    return f;
}
// Cost is the same objective used by select_plan() for final admission.
// Select the cheapest candidate inside the 105% load envelope; minimizing
// task count first can select a worse critical-path plan and cause a false
// fallback to Count (F19: Target=252 costs more than Target=240).
double cost(const MFeatures&f,const Geometry&g,int label,int mode);

struct Choice {
    const Plan* p=nullptr;
    MFeatures f{};
    int label=Count,mode=0,gate=0;
    double predicted=0,base=0;
};
struct PlannerWorkspace {
    Candidates candidates{};
    GenerateWorkspace generate{};
    std::array<MFeatures,9> effective_features{};
    std::array<int,9> effective_targets{};
    std::array<int,C> effective_order{};
    Choice choice{};
};

static_assert(sizeof(PlannerWorkspace) <= 70 * 1024,
              "C2.4 PlannerWorkspace exceeds 70 KiB");

const Plan& effective(const Geometry&g,PlannerWorkspace&ws){
    auto& order=ws.effective_order;
    for(int i=0;i<C;i++)order[i]=i;
    std::sort(order.begin(),order.end(),[&](int a,int b){
        return std::make_tuple(-g.ends[a],a)<std::make_tuple(-g.ends[b],b);
    });
    // generate() has finished; reuse its Plan slots for effective targets.
    auto& plans=ws.generate.seen;
    auto& fs=ws.effective_features;
    auto& targets=ws.effective_targets;
    int n=0;uint32_t best=UINT32_MAX;
    for(int pct:{100,102,105,110,115,120,130,150,200}){
        int target=ceildiv(g.lower*pct,100);
        if(n&&targets[n-1]==target)continue;
        Plan& p=plans[n];p.reset();
        if(!effective_capacity(g,order,target,p))continue;
        auto f=mf(p,g,true);
        fs[n]=f;targets[n++]=target;best=std::min(best,f.max_tiles);
    }
    if(!n){
        base_plan(g.l,plans[0]);
        return plans[0];
    }
    int sel=-1;
    std::tuple<double,uint32_t,uint32_t,uint32_t,int> bestKey{};
    for(int i=0;i<n;i++)if(100*fs[i].max_tiles<=105*best){
        // Keep the existing 105% load-quality envelope, but rank candidates
        // by the production admission objective rather than task count.
        // Remaining fields make exact-cost ties deterministic.
        auto key=std::make_tuple(
            cost(fs[i],g,Effective,1),
            fs[i].n,fs[i].candidates,fs[i].max_tiles,targets[i]);
        if(sel<0||key<bestKey){
            sel=i;bestKey=key;
        }
    }
    return plans[sel];
}
// Frozen engineering proxy, not a fit to the MTP holdout.
// Keep Q4 coefficients for critical path and scan proxy. Budget 45 us for
// incremental cold planning, 40 us for merge metadata H2D, 0.30 us/extra
// task; device clip adds 1 + 0.005*max effective tiles.
// The constant mean term is identical across modes, avoiding a reward for
// reducing total work without reducing critical path.
double cost(const MFeatures&f,const Geometry&g,int label,int mode){
    double v=25.28977509043643+0.16685339451843886*f.max_tiles+
        0.015531602670248825*(double(sum(g.l))/B)+1.7811570487347388*f.max_trunks;
    if(label!=Count){
        v+=8.100773020100553+1.1815789344768906*(int(f.max_shards)-1)+
            12.399691064711648*(double(f.merge_rows)/(B*Q));
        v+=40.+.30*std::max(0,int(f.n)-32);
    }
    if(mode)v+=1.+.005*f.max_tiles;
    if(label!=Count||mode)v+=45.;
    return v;
}
void select_plan(const Geometry&g,bool baseline,PlannerWorkspace&ws){
    auto& candidates=ws.candidates;
    candidates.n=0;
    base_plan(g.l,candidates.p[0]);
    candidates.label[0]=Count;candidates.n=1;
    Choice& out=ws.choice;
    out=Choice{};
    out.p=&candidates.p[0];
    out.f=mf(*out.p,g,false);
    out.base=out.predicted=cost(out.f,g,Count,0);
    if(baseline)return;
    // Model-only lower bound: sum of per-shard ceil(length/8192) is at
    // least ceil(full visible length/8192) for each logical row.
    // There are 64 Vector lanes. This is NOT a hardware time bound.
    int scans=0;for(auto v:g.v)scans+=ceildiv(int(v),8192);
    double optimistic=25.28977509043643+0.16685339451843886*g.lower+
        0.015531602670248825*(double(sum(g.l))/B)+
        1.7811570487347388*ceildiv(scans,B*Q)+45.;
    if(out.base-optimistic+1e-8<std::max(5.,.05*out.base)){
        out.gate=1;return;
    }
    // Audit A4-01: every non-Count label pays at least the fixed Merge
    // and H2D terms, even when the physical plan happens to have no split.
    // The remaining terms are nonnegative. Count+clip is evaluated exactly
    // and separately because it does not pay those fixed Merge terms.
    const double required=std::max(5.,.05*out.base);
    const double split_lower=optimistic+8.100773020100553+40.;
    if(out.base-split_lower+1e-8<required){
        const double count_clip=cost(mf(*out.p,g,true),g,Count,1);
        if(out.base-count_clip+1e-8<required){
            out.gate=1;return;
        }
    }
    auto consider=[&](const Plan&p,int label,int mode){
        auto f=mf(p,g,mode!=0);
        double t=cost(f,g,label,mode);
        if(out.base-t>=std::max(5.,.05*out.base)&&t<out.predicted){
            out.p=&p;out.f=f;out.label=label;out.mode=mode;out.predicted=t;
        }
    };
    generate(g.l,true,candidates,ws.generate);
    for(int i=0;i<candidates.n;i++)for(int mode:{0,1})
        consider(candidates.p[i],candidates.label[i],mode);
    const Plan& e=effective(g,ws);consider(e,Effective,1);
}
}

namespace {
bool pack_mtp(const Choice&ch,const Geometry&g,MtpPacked&out){
    if(!ch.p)return false;
    const Plan& p=*ch.p;out.label=ch.label;out.mode=ch.mode;out.n=p.n;
    out.merge=ch.label!=Count;out.gate=ch.gate;
    std::copy(g.v.begin(),g.v.end(),out.visible);
    std::array<std::array<int,8>,C> ids{};
    std::array<int,C> counts{};
    uint32_t j=0;out.offsets[0]=0;
    for(int c=0;c<C;c++){
        for(int i=p.head[c];i>=0;i=p.next[i]){
            auto t=p.t[i];int id=t.b*2+t.g;
            if(t.b>=B||t.g>=2||t.lo>=t.hi||t.hi>uint32_t(g.l[t.b])||j>=MAX||counts[id]>=8)return false;
            out.tasks[j][0]=t.b;out.tasks[j][1]=t.g;out.tasks[j][2]=t.lo;out.tasks[j][3]=t.hi;
            ids[id][counts[id]++]=j++;
        }
        out.offsets[c+1]=j;
    }
    if(j!=uint32_t(p.n))return false;
    uint32_t r=0;out.row_offsets[0]=0;
    for(int id=0;id<C;id++){
        int n=counts[id];if(!n)return false;
        std::sort(ids[id].begin(),ids[id].begin()+n,[&](int x,int y){return out.tasks[x][2]<out.tasks[y][2];});
        uint32_t end=0;
        for(int k=0;k<n;k++){
            auto t=out.tasks[ids[id][k]];if(t[2]!=end)return false;end=t[3];
        }
        if(end!=uint32_t(g.l[id/2]))return false;
        for(int lane=0;lane<2;lane++){
            for(int k=0;k<n;k++)out.row_ids[r++]=2*ids[id][k]+lane;
            out.row_offsets[2*id+lane+1]=r;
        }
        if(!out.merge&&(n!=1||ids[id][0]!=id))return false;
    }
    if(r!=2*j)return false;
    auto f=ch.f;
    uint32_t fs[]={f.n,f.active,f.max_tiles,f.total_tiles,f.cores,f.candidates,f.max_trunks,f.max_shards,f.merge_rows};
    std::copy(fs,fs+9,out.features);std::copy(f.loads.begin(),f.loads.end(),out.loads);
    out.predicted=ch.predicted;out.base=ch.base;
    return true;
}

}
extern "C" {
uint32_t mtp_workspace_bytes() {
    return static_cast<uint32_t>(sizeof(PlannerWorkspace));
}
__attribute__((noinline)) int mtp_plan(const uint32_t*ks,const uint32_t*vis,int mode,MtpPacked*out){
    if(!out||mode<0||mode>1)return -1;
    thread_local PlannerWorkspace workspace;
    thread_local bool busy=false;
    if(busy)return -3;
    struct BusyReset { bool& flag; ~BusyReset(){flag=false;} };
    busy=true;
    BusyReset reset{busy};
    Geometry g;
    if(!geometry(ks,vis,g))return -1;
    select_plan(g,mode==0,workspace);
    return pack_mtp(workspace.choice,g,*out)?0:-2;
}
}
