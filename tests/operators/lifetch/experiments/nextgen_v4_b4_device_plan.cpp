// C2.1: actual PIC planner; variable request K_b under shared H_cap.
// CPU-only, not a runtime/device certification or a model retune.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <vector>
#include "mtp_planner.h"
#include "device_plan.h"
#include <cstring>
#include <cmath>
#include "runtime_shape.h"

namespace {
void require(bool ok, const char* why) {
    if (!ok) { std::fprintf(stderr, "V0_FAIL %s\n", why); std::exit(1); }
}
using Lengths = std::array<uint32_t,16>;
using Queries = std::array<uint32_t,16>;
using Visibility = std::array<uint32_t,64>;
Lengths fill(uint32_t value) { Lengths x{}; x.fill(value); return x; }
Lengths tiers(std::initializer_list<uint32_t> pattern) {
    require(pattern.size()>0 && 16%pattern.size()==0,"tier size");
    Lengths x{}; size_t i=0;
    for (size_t round=0;round<16/pattern.size();++round)
        for (auto v:pattern) x[i++]=v*1024;
    return x;
}
Visibility visibility(const Lengths& ks,const Queries& qs) {
    Visibility v{};
    for (size_t b=0;b<16;++b) {
        require(qs[b]<=4 && ks[b]>=qs[b],"input geometry");
        for (uint32_t q=0;q<qs[b];++q) v[b*4+q]=ks[b]-qs[b]+q+1;
    }
    return v;
}
void verify_plan(const MtpPacked& p,const Lengths& ks,const Visibility& vis) {
    require(p.n>=32 && p.n<=256 && p.offsets[0]==0 && p.offsets[32]==p.n,"task count/offsets");
    require(std::equal(vis.begin(),vis.end(),p.visible),"visibility");
    std::array<std::vector<std::array<uint32_t,3>>,32> rows;
    for (uint32_t c=0;c<32;++c) {
        require(p.offsets[c]<=p.offsets[c+1] && p.offsets[c+1]<=p.n,"core offsets");
        for (uint32_t i=p.offsets[c];i<p.offsets[c+1];++i) {
            const auto* t=p.tasks[i];
            require(t[0]<16 && t[1]<2 && t[2]<t[3] && t[3]<=ks[t[0]]/128,"task bounds");
            rows[2*t[0]+t[1]].push_back({t[2],t[3],i});
        }
    }
    require(p.row_offsets[0]==0 && p.row_offsets[64]==2*p.n,"row offsets");
    for (uint32_t g=0;g<32;++g) {
        auto& row=rows[g]; std::sort(row.begin(),row.end());
        require(!row.empty() && row.size()<=8,"shard count");
        uint32_t end=0;
        for (const auto& shard:row) {
            require(shard[0]==end,"coverage gap or overlap"); end=shard[1];
        }
        require(end==ks[g/2]/128,"physical coverage");
        for (uint32_t lane=0;lane<2;++lane) {
            uint32_t q=2*g+lane, lo=p.row_offsets[q], hi=p.row_offsets[q+1];
            require(lo<=hi && hi<=2*p.n && hi-lo==row.size(),"row gather length");
            for(uint32_t j=lo;j<hi;++j)
                require(p.row_ids[j]==2*row[j-lo][2]+lane,"row gather ownership/order");
        }
    }
}

struct ActualWork { uint32_t max_tiles=0,total_tiles=0,active_tasks=0,empty_cores=0; };
ActualWork clipped_work(const MtpPacked& p,const Visibility& vis) {
    ActualWork w;
    for(uint32_t c=0;c<32;++c){
        uint32_t load=0;
        for(uint32_t i=p.offsets[c];i<p.offsets[c+1];++i){
            const auto* t=p.tasks[i];
            const uint32_t row=4*t[0]+2*t[1];
            const uint32_t end=std::min(t[3],(std::max(vis[row],vis[row+1])+127U)/128U);
            if(end>t[2]){load+=end-t[2];++w.active_tasks;}
        }
        w.total_tiles+=load; w.max_tiles=std::max(w.max_tiles,load);
        w.empty_cores+=load==0;
    }
    return w;
}
void verify_device_plan(const MtpPacked& p,const Lengths& ks,const Visibility& v,uint32_t h) {
    nextgen::DevicePlan image, again;
    std::memset(&image,0xa5,sizeof(image));
    std::memset(&again,0x5a,sizeof(again));
    require(nextgen::PackDevicePlan(p,h,ks.data(),v.data(),image)==0,"device pack");
    require(nextgen::PackDevicePlan(p,h,ks.data(),v.data(),again)==0,"device repack");
    require(std::memcmp(&image,&again,sizeof(image))==0,"deterministic full image");
    const uint32_t score[]={0x42313631U,2,h,p.n,0};
    const uint32_t local[]={0x42313632U,2,h,p.n};
    const uint32_t global[]={0x42313633U,2,h,p.n};
    require(std::memcmp(image.score_control,score,sizeof(score))==0,"score control");
    require(std::memcmp(image.local_control,local,sizeof(local))==0,"local control");
    require(std::memcmp(image.global_control,global,sizeof(global))==0,"global control");
    require(std::memcmp(image.queue_offsets,p.offsets,sizeof(image.queue_offsets))==0,"queue image");
    require(std::memcmp(image.tasks,p.tasks,p.n*sizeof(p.tasks[0]))==0,"task image");
    require(std::memcmp(image.row_offsets,p.row_offsets,sizeof(image.row_offsets))==0,"row offset image");
    require(std::memcmp(image.row_ids,p.row_ids,2*p.n*sizeof(p.row_ids[0]))==0,"row id image");
    for(uint32_t i=p.n;i<256;++i)for(uint32_t x:image.tasks[i])require(x==0,"task tail");
    for(uint32_t i=2*p.n;i<512;++i)require(image.row_ids[i]==0,"row id tail");

    // Every rejected image must leave output untouched.
    auto reject=[&](const MtpPacked& bad,uint32_t bad_h,const Lengths& bk,const Visibility& bv,int expected){
        require(nextgen::PackDevicePlan(bad,bad_h,bk.data(),bv.data(),again)==expected,"malformed reject");
        require(std::memcmp(&again,&image,sizeof(image))==0,"reject must not publish");
    };
    auto bad=p;bad.n=257;reject(bad,h,ks,v,-1);
    bad=p;bad.offsets[32]=0;reject(bad,h,ks,v,-2);
    bad=p;bad.tasks[0][3]=ks[bad.tasks[0][0]]/128+1;reject(bad,h,ks,v,-2);
    bad=p;bad.row_ids[0]=2*p.n;reject(bad,h,ks,v,-2);
    bad=p;bad.row_ids[0]^=1;reject(bad,h,ks,v,-2);
    bad=p;bad.row_offsets[1]=0;reject(bad,h,ks,v,-2);
    bad=p;bad.visible[0]^=1;reject(bad,h,ks,v,-3);
    auto bk=ks;bk[0]-=1;reject(p,h,bk,v,-1);
    auto too_long=ks;too_long[0]=h+128;reject(p,h,too_long,v,-1);
    auto too_visible=v;too_visible[0]=ks[0]+1;
    auto bad_visible=p;bad_visible.visible[0]=too_visible[0];
    reject(bad_visible,h,ks,too_visible,-3);
    auto bv=v;bv[0]^=1;reject(p,h,ks,bv,-3);
    reject(p,h+1,ks,v,-1);
    uint32_t malformed=12;
    if(h>=8192 && *std::max_element(ks.begin(),ks.end())>h-256){
        reject(p,h-256,ks,v,-1);
        ++malformed;
    }
    std::printf("DEVICE_PLAN_PACK_PASS N=%u H=%u bytes=%zu malformed=%u\n",p.n,h,sizeof(image),malformed);
}

void run(const char* name,const Lengths& logical,const Queries& qs,bool supported,uint32_t forced_h=0){
    const auto v=visibility(logical,qs);
    const uint32_t max_logical=*std::max_element(logical.begin(),logical.end());
    const uint32_t h=forced_h?forced_h:((max_logical+255U)/256U)*256U;
    require(h>=max_logical && h%256==0 && h>=8192 && h<=524288,"physical H");
    const auto ks=fill(h);
    rotating::RuntimeShape shape{};
    shape.batch=16;shape.history=h;shape.resident=16384;shape.indexHeads=32;
    shape.aicCount=32;shape.splitQ=1;shape.rounds=8;shape.tokenBytes=656;
    const uint32_t shape_rc=rotating::PrepareShape(&shape);
    uint32_t expected_total=0;
    for(uint32_t g=0;g<32;++g) expected_total+=(std::max(v[2*g],v[2*g+1])+127U)/128U;
    MtpPacked out[2]{};
    for(int m=0;m<2;++m){
        int rc=mtp_plan(ks.data(),v.data(),m,&out[m]);
        require(rc==(supported?0:-1),"fixed-H return code");
        if(!supported)continue;
        const auto& p=out[m];
        verify_plan(p,ks,v);
        verify_device_plan(p,ks,v,h);
        ActualWork w=clipped_work(p,v);
        require(w.total_tiles==expected_total,"effective coverage");
        if(p.mode==1){
            require(p.features[2]==w.max_tiles && p.features[3]==w.total_tiles &&
                    p.features[1]==w.active_tasks,"clip model work parity");
        }
        if(m==0)require(p.n==32 && p.label==0 && p.mode==0,"count plan");
        std::printf("FIXED_H_PLAN %s input_mode=%d H=%u max_visible=%u shape_rc=%u label=%u clip_mode=%u gate=%u N=%u model_max=%u model_total=%u clipped_max=%u clipped_total=%u active=%u empty_cores=%u predicted=%.3f base=%.3f\n",
            name,m,h,max_logical,shape_rc,p.label,p.mode,p.gate,p.n,p.features[2],p.features[3],
            w.max_tiles,w.total_tiles,w.active_tasks,w.empty_cores,p.predicted,p.base);
    }
    if(!supported){std::printf("FIXED_H_REJECT_PASS %s\n",name);return;}
    const auto a=clipped_work(out[0],v), b=clipped_work(out[1],v);
    if(std::strncmp(name,"F18_",4)==0 || std::strncmp(name,"F19_",4)==0){
        require(shape_rc==0 && h==131072,"B1-compatible shape geometry");
        require(out[1].label==7 && out[1].mode==1 && out[1].merge,
                "B1 dynamic planner selected");
        require(b.max_tiles<a.max_tiles,"B1 dynamic load reduction");
        if(std::strncmp(name,"F18_",4)==0){
            require(b.max_tiles==128,"F18 target-128 regression");
        }else{
            require(out[1].features[0]==61 && out[1].features[2]==240 &&
                    out[1].features[6]==9,"F19 minimum-cost eligible target");
            require(std::abs(out[1].base-240.55052499140845)<0.002 &&
                    std::abs(out[1].predicted-211.80880829240084)<0.002,
                    "F19 planner cost regression");
        }
        std::printf("B1_H128K_DYNAMIC_PROBE %s label=%u mode=%u N=%u max_tiles=%u max_trunks=%u count_max=%u auto_max=%u selected_split=1 predicted=%.3f base=%.3f\n",
            name,out[1].label,out[1].mode,out[1].features[0],out[1].features[2],
            out[1].features[6],a.max_tiles,b.max_tiles,out[1].predicted,out[1].base);
    }
    std::printf("FIXED_H_CASE_PASS %s H=%u shape_rc=%u count_clipped_max=%u auto_clipped_max=%u count_model=%.3f auto_model=%.3f\n",
        name,h,shape_rc,a.max_tiles,b.max_tiles,out[0].predicted,out[1].predicted);
}
}
void run_variable(const char* name,const Lengths& ks,const Queries& qs,
                  bool supported,uint32_t forced_h=0){
    const auto v=visibility(ks,qs);
    const uint32_t max_k=*std::max_element(ks.begin(),ks.end());
    const uint32_t min_k=*std::min_element(ks.begin(),ks.end());
    const uint32_t h=forced_h?forced_h:((max_k+255U)/256U)*256U;
    require(h>=max_k&&h%256==0&&h>=8192&&h<=524288,"variable H_cap");
    uint32_t expected_total=0;
    for(uint32_t g=0;g<32;++g)
        expected_total+=(std::max(v[2*g],v[2*g+1])+127U)/128U;
    MtpPacked out[2]{};
    for(int m=0;m<2;++m){
        const int rc=mtp_plan(ks.data(),v.data(),m,&out[m]);
        require(rc==(supported?0:-1),"variable-K planner return code");
        if(!supported)continue;
        const auto& p=out[m];
        verify_plan(p,ks,v);
        verify_device_plan(p,ks,v,h);
        const ActualWork w=clipped_work(p,v);
        require(w.total_tiles==expected_total,"variable-K effective coverage");
        if(p.mode==1){
            require(p.features[2]==w.max_tiles&&
                    p.features[3]==w.total_tiles&&
                    p.features[1]==w.active_tasks,
                    "variable-K clip model work parity");
        }
        if(m==0)require(p.n==32&&p.label==0&&p.mode==0,
                        "variable-K count baseline");
        std::printf("VARLEN_H_CASE %s mode=%d H_cap=%u min_K=%u max_K=%u N=%u model_max=%u clipped_max=%u active=%u empty_cores=%u\n",
            name,m,h,min_k,max_k,p.n,p.features[2],w.max_tiles,
            w.active_tasks,w.empty_cores);
    }
    if(supported)std::printf("VARLEN_CASE_PASS %s H_cap=%u min_K=%u max_K=%u\n",
        name,h,min_k,max_k);
}
void verify_shape_admission(){
    auto make_shape=[](uint32_t history){
        rotating::RuntimeShape s{};
        s.batch=16;s.history=history;s.resident=16384;s.indexHeads=32;
        s.aicCount=32;s.splitQ=1;s.rounds=8;s.tokenBytes=656;
        return s;
    };
    auto legacy=make_shape(524288);
    require(rotating::PrepareShape(&legacy)==100000,
            "legacy LI history cap must remain unchanged");
    auto nextgen=make_shape(524288);
    require(rotating::PrepareNextgenShape(&nextgen)==0,
            "NextGen 512K shape admission");
    require(nextgen.liCores==32&&nextgen.finalWorkers==4&&
            nextgen.finalCores==64&&nextgen.serviceLanes==8,
            "NextGen derived shape fields");
    auto h128=make_shape(131072);
    require(rotating::PrepareNextgenShape(&h128)==0,
            "NextGen 128K compatibility");
    auto too_large=make_shape(524544);
    require(rotating::PrepareNextgenShape(&too_large)==100000,
            "NextGen history upper bound");
    auto wrong_batch=make_shape(524288);wrong_batch.batch=8;
    require(rotating::PrepareNextgenShape(&wrong_batch)==100000,
            "NextGen batch admission");
    auto wrong_resident=make_shape(524288);wrong_resident.resident=32768;
    require(rotating::PrepareNextgenShape(&wrong_resident)==100000,
            "NextGen resident admission");
    auto wrong_workers=make_shape(524288);wrong_workers.finalWorkers=2;
    require(rotating::PrepareNextgenShape(&wrong_workers)==100000,
            "NextGen final worker admission");
    std::puts("C2_1_NEXTGEN_SHAPE_ADMISSION_PASS");
}
int main(){
    verify_shape_admission();
    auto q4=fill(4);
    run("V01_uniform32k",fill(32768),q4,true);
    run("V02_uniform128k",fill(131072),q4,true);
    auto ratio=fill(32768);std::fill_n(ratio.begin(),8,131072);
    run("V03_ratio4",ratio,q4,true);
    run("V04_four_tier",tiers({16,32,64,128}),q4,true);
    auto rare=fill(32768);rare[0]=rare[1]=196608;
    run("V05_two192k",rare,q4,true);
    auto high=fill(131072);std::fill_n(high.begin(),8,524288);
    run("V06_eight512k",high,q4,true);
    auto extreme=fill(65536);extreme[0]=extreme[1]=524288;
    run("V07_two512k",extreme,q4,true);
    auto single=fill(32768);single[0]=524288;
    run("V08_one512k",single,q4,true);
    auto q56=q4;for(size_t i=0;i<16;i+=2)q56[i]=3;
    run("V09_q56",high,q56,true);
    auto q60=q4;for(size_t i=0;i<16;i+=4)q60[i]=3;
    run("V10_q60",extreme,q60,true);
    auto q0=q4;q0[0]=0;
    run("V11_q0",ratio,q0,false);
    auto q1=q4;q1[0]=1;
    run("V12_q1",ratio,q1,false);
    auto q55=q56;q55[1]=3;
    run("V13_q55",ratio,q55,false);
    auto q2=q4;for(size_t i=0;i<4;++i)q2[i]=2;
    run("V14_q56_q2",ratio,q2,true);
    run("F15_uniform32k_physical128k",fill(32768),q4,true,131072);
    auto nonaligned=fill(65537);nonaligned[0]=131069;nonaligned[1]=2051;
    run("F16_causal_non_aligned",nonaligned,q4,true,131072);
    auto short_ends=tiers({8,16,32,64});
    run("F17_physical128k_all_short",short_ends,q56,true,131072);
    auto one128=fill(8192);one128[0]=131072;
    run("F18_one128k_15short",one128,q4,true,131072);
    auto two128=fill(16384);two128[0]=two128[1]=131072;
    run("F19_two128k_14short_q56",two128,q56,true,131072);

    // C2.1: physical request lengths differ while Score rows share H_cap.
    auto var4=tiers({512,256,128,64});
    run_variable("C21_varlen_4tier_q64",var4,q4,true);
    auto var_hcap=tiers({256,128,64,32});
    run_variable("C21_varlen_hcap512k_allshort_q64",var_hcap,q4,true,524288);
    auto var56q3=q56;
    run_variable("C21_varlen_4tier_q56_q3",var4,var56q3,true);
    auto var56q2=q2;
    run_variable("C21_varlen_4tier_q56_q2",var4,var56q2,true);
    auto var60=q60;
    run_variable("C21_varlen_4tier_q60",var4,var60,true);

    std::puts("B4_DEVICE_PLAN_HOST_CONTRACT_PASS");
    std::puts("C2_1_VARLEN_DEVICE_PLAN_HOST_CONTRACT_PASS");
}
