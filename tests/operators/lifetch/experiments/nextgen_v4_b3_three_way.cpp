// CPU-only exact parity of three frozen O3 planner objects.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <vector>
#include "mtp_planner.h"
extern "C" int legacy_mtp_plan(const uint32_t*,const uint32_t*,int,MtpPacked*);
extern "C" int ni_mtp_plan(const uint32_t*,const uint32_t*,int,MtpPacked*);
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

using Fn=int(*)(const uint32_t*,const uint32_t*,int,MtpPacked*);
constexpr std::array<Fn,3> fns={legacy_mtp_plan,mtp_plan,ni_mtp_plan};
constexpr std::array<const char*,3> names={"legacy","prod_o3","prod_noinline"};
std::FILE* raw=nullptr;
void compare(const MtpPacked& a,const MtpPacked& b){
    require(a.n>=32 && a.n<=256 && a.n==b.n,"task count parity");
#define FIELD(x) require(std::memcmp(&a.x,&b.x,sizeof(a.x))==0,#x " parity")
    FIELD(label); FIELD(mode); FIELD(n); FIELD(merge); FIELD(gate);
    FIELD(offsets); FIELD(visible); FIELD(row_offsets); FIELD(features); FIELD(loads);
    FIELD(predicted); FIELD(base);
#undef FIELD
    require(std::memcmp(a.tasks,b.tasks,a.n*sizeof(a.tasks[0]))==0,"tasks parity");
    require(std::memcmp(a.row_ids,b.row_ids,2*a.n*sizeof(a.row_ids[0]))==0,"row ids parity");
}
void report(const char* name,int m,int rep,int p,std::vector<uint64_t> t){
    require(!t.empty() && t.size()%2==0,"sample count");
    std::sort(t.begin(),t.end());
    size_t n=t.size();
    double p50=(double(t[n/2-1])+double(t[n/2]))/2000.0;
    double p95=double(t[(95*n+99)/100-1])/1000.0;
    std::printf("CPU %s mode=%d rep=%d variant=%s n=%zu p50_us=%.3f p95_us=%.3f\n",
        name,m,rep,names[p],n,p50,p95);
}
void run(const char* name,const Lengths& ks,const Queries& qs,bool supported){
    auto v=visibility(ks,qs);
    std::array<MtpPacked,2> gold{};
    for(int m=0;m<2;++m) for(int p=0;p<3;++p){
        MtpPacked out{};
        int rc=fns[p](ks.data(),v.data(),m,&out);
        require(rc==(supported?0:-1),"return code parity");
        if(!supported) continue;
        verify_plan(out,ks,v);
        if(p==0) gold[m]=out;
        else compare(gold[m],out);
    }
    if(!supported){std::printf("CASE_REJECT_PASS %s\n",name);return;}
    require(gold[1].predicted<=gold[0].predicted+1e-8,"model cost");
    std::printf("CASE_PARITY_PASS %s\n",name);
    std::array<std::array<std::vector<uint64_t>,3>,2> total;
    for(int rep=0;rep<3;++rep){
        std::array<std::array<std::vector<uint64_t>,3>,2> t;
        for(auto& row:t) for(auto& a:row) a.reserve(1000);
        std::array<MtpPacked,3> out{};
        for(int i=0;i<1032;++i) for(int j=0;j<2;++j){
            int m=(i+j+rep)%2;
            for(int k=0;k<3;++k){
                int p=(i+k+rep+m)%3;
                auto start=std::chrono::steady_clock::now();
                int rc=fns[p](ks.data(),v.data(),m,&out[p]);
                auto end=std::chrono::steady_clock::now();
                require(rc==0,"timed planner return");
                if(i>=32) t[m][p].push_back(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count());
            }
            for(int p=0;p<3;++p) compare(gold[m],out[p]);
        }
        for(int m=0;m<2;++m) for(int p=0;p<3;++p){
            require(t[m][p].size()==1000,"round sample count");
            for(size_t i=0;i<t[m][p].size();++i)
                std::fprintf(raw,"%s\t%d\t%d\t%s\t%zu\t%llu\n",name,m,rep+1,names[p],i,
                    static_cast<unsigned long long>(t[m][p][i]));
            total[m][p].insert(total[m][p].end(),t[m][p].begin(),t[m][p].end());
            report(name,m,rep+1,p,t[m][p]);
        }
    }
    for(int m=0;m<2;++m) for(int p=0;p<3;++p) report(name,m,0,p,total[m][p]);
}
}
int main(int argc,char** argv){
    require(argc==2,"usage: compare raw.tsv");
    raw=std::fopen(argv[1],"w");
    require(raw!=nullptr,"raw evidence");
    std::fputs("scenario\tmode\trep\tvariant\tsample\tns\n",raw);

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
    require(std::fclose(raw)==0,"raw close");
    std::puts("B3_THREE_WAY_HARNESS_PASS");
}
