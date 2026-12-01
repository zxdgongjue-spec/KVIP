#pragma once
// LB-P5b1: exact-equivalent fast path for the frozen B16/Q4 planner.
// No CANN, NPU, dynamic allocation, H2D or production integration.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <tuple>

namespace {
constexpr int B=16,C=32,Q=4,K=2048,TILE=128,MIN=16,MAX=256;
enum Label { Count, Split2, Split4, Split8, Fill, Equal, General };
struct Task {
    uint16_t b,g,lo,hi;

    Task() = default;

    Task(uint32_t b_, uint32_t g_, uint32_t lo_, uint32_t hi_) noexcept
        : b(static_cast<uint16_t>(b_)),
          g(static_cast<uint16_t>(g_)),
          lo(static_cast<uint16_t>(lo_)),
          hi(static_cast<uint16_t>(hi_)) {}
};
static_assert(sizeof(Task) == 8);
static_assert(MAX - 1 <= std::numeric_limits<int16_t>::max());
static_assert(524288 / TILE <= std::numeric_limits<uint16_t>::max());
int size(Task t){return int(t.hi-t.lo);}
bool less_task(Task a,Task b){
    if(size(a)!=size(b))return size(a)>size(b);
    return std::tie(a.b,a.g,a.lo,a.hi)<std::tie(b.b,b.g,b.lo,b.hi);
}
bool eq(Task a,Task b){return a.b==b.b&&a.g==b.g&&a.lo==b.lo&&a.hi==b.hi;}
struct Plan {
    // Only the live prefix is initialized/copied; inactive slots are never read.
    std::array<Task,MAX> t;
    std::array<int16_t,MAX> next;
    std::array<int16_t,C> head{},tail{};
    std::array<int,C> load{},trunks{},nt{};
    std::array<uint32_t,C> shards{};
    uint32_t candidates=0,max_shards=0,merge_rows=0,max_load=0,max_trunks=0,max_nt=0;
    int n=0;
    void reset(){
        head.fill(-1);tail.fill(-1);load.fill(0);trunks.fill(0);nt.fill(0);shards.fill(0);
        candidates=0;max_shards=0;merge_rows=0;max_load=0;max_trunks=0;max_nt=0;n=0;
    }
    Plan(){reset();}
    Plan(const Plan& x):Plan(){*this=x;}
    Plan& operator=(const Plan& x){
        if(this==&x)return *this;
        n=x.n;std::copy_n(x.t.begin(),n,t.begin());std::copy_n(x.next.begin(),n,next.begin());
        head=x.head;tail=x.tail;load=x.load;trunks=x.trunks;nt=x.nt;shards=x.shards;
        candidates=x.candidates;max_shards=x.max_shards;merge_rows=x.merge_rows;
        max_load=x.max_load;max_trunks=x.max_trunks;max_nt=x.max_nt;
        return *this;
    }
    bool push(int c,Task x){
        if(n>=MAX||c<0||c>=C||x.b>=B||x.g>=2||x.lo>=x.hi)return false;
        t[n]=x;next[n]=-1;
        if(tail[c]>=0)next[tail[c]]=n;else head[c]=n;
        tail[c]=n++;load[c]+=size(x);trunks[c]+=(size(x)+63)/64;++nt[c];
        max_load=std::max(max_load,uint32_t(load[c]));
        max_trunks=std::max(max_trunks,uint32_t(trunks[c]));
        max_nt=std::max(max_nt,uint32_t(nt[c]));
        uint32_t s=++shards[x.b*2+x.g];
        max_shards=std::max(max_shards,s);if(s==2)merge_rows+=2;
        candidates+=2*std::min(K,size(x)*TILE);
        return true;
    }
};

static_assert(sizeof(Plan) == 3228,
              "C2.4 compact Plan layout changed");

bool same(const Plan&a,const Plan&b){
    if(a.n!=b.n||a.max_load!=b.max_load||a.max_shards!=b.max_shards||a.nt!=b.nt||a.load!=b.load)return false;
    for(int c=0;c<C;c++){
        int j=b.head[c];
        for(int i=a.head[c];i>=0;i=a.next[i],j=b.next[j])
            if(j<0||!eq(a.t[i],b.t[j]))return false;
        if(j>=0)return false;
    }return true;
}
using Lens=std::array<int,B>;
int ceildiv(int a,int b){return (a+b-1)/b;}
int sum(const Lens& l){int s=0;for(int x:l)s+=x;return s;}
bool read_lens(const uint32_t* in,Lens& l){
    if(!in)return false;
    for(int b=0;b<B;b++){
        if(in[b]<K||in[b]>524288||in[b]%TILE)return false;
        l[b]=int(in[b]/TILE);
    }return true;
}
std::array<Task,C> original(const Lens&l){
    std::array<Task,C> a{};
    for(int i=0;i<C;i++)a[i]={uint32_t(i/2),uint32_t(i%2),0,uint32_t(l[i/2])};
    return a;
}
void base_plan(const Lens&l,Plan&p){
    p.reset();auto a=original(l);for(int i=0;i<C;i++)p.push(i,a[i]);
}
void split_plan(const Lens&l,int cap,bool equal,Plan&p){
    std::array<Task,MAX> ts;int n=0,total=sum(l);
    for(auto t:original(l)){
        int k=size(t),s=equal?(k>=2*MIN?2:1):(k*B>total?std::max(1,std::min(cap,k/MIN)):1);
        for(int j=0;j<s;j++)ts[n++]={t.b,t.g,uint32_t(k*j/s),uint32_t(k*(j+1)/s)};
    }
    std::sort(ts.begin(),ts.begin()+n,less_task);p.reset();
    for(int j=0;j<n;j++){
        int c=int(std::min_element(p.load.begin(),p.load.end())-p.load.begin());
        p.push(c,ts[j]);
    }
}
bool paired(const Lens&l,Plan&p){
    int lo=*std::min_element(l.begin(),l.end()),hi=*std::max_element(l.begin(),l.end());
    if(lo==hi)return false;
    int ns=0,nl=0;std::array<int,B> ss{},ll{};
    for(int b=0;b<B;b++){if(l[b]==lo)ss[ns++]=b;else if(l[b]==hi)ll[nl++]=b;else return false;}
    if(ns!=8||nl!=8)return false;
    int target=(lo+hi+1)/2;if(hi-target<MIN)return false;
    for(int i=0;i<16;i++){
        uint32_t b=ll[i/2],s=ss[i/2],g=i%2;
        p.push(i,{b,g,0,uint32_t(target)});
        p.push(i+16,{s,g,0,uint32_t(lo)});
        p.push(i+16,{b,g,uint32_t(target),uint32_t(hi)});
    }return true;
}
bool eight_eight(const Lens&l){
    int lo=*std::min_element(l.begin(),l.end()),hi=*std::max_element(l.begin(),l.end());
    return lo!=hi&&std::count(l.begin(),l.end(),lo)==8&&std::count(l.begin(),l.end(),hi)==8;
}
bool capacity(const std::array<Task,C>&a,int target,int cap,Plan&p){
    std::array<int,C> free;free.fill(target);
    for(auto t:a)if(size(t)<=target){
        int c=int(std::max_element(free.begin(),free.end())-free.begin());
        if(free[c]<size(t)||!p.push(c,t))return false;
        free[c]-=size(t);
    }
    for(auto t:a)if(size(t)>target){
        int length=size(t),begin=0,num=0;uint32_t used=0;
        while(begin<length){
            if(num>=cap)return false;
            int rem=length-begin,best=-1,largest=-1;
            for(int c=0;c<C;c++)if(!(used&(uint32_t(1)<<c))&&free[c]>=MIN){
                if(largest<0||free[c]>free[largest])largest=c;
                if(free[c]>=rem&&(best<0||free[c]<free[best]))best=c;
            }
            if(largest<0)return false;
            int c=best>=0?best:largest;
            int take=best>=0?rem:std::min(free[c],rem-MIN);
            if(take<MIN||!p.push(c,{t.b,t.g,uint32_t(begin),uint32_t(begin+take)}))return false;
            free[c]-=take;used|=uint32_t(1)<<c;num++;begin+=take;
        }
    }
    return std::all_of(p.nt.begin(),p.nt.end(),[](int n){return n>0;});
}
struct Features { uint32_t tasks,max_tiles,max_tasks,max_trunks,candidates,max_shards,merge_rows; };
Features features(const Plan&p){
    return {uint32_t(p.n),p.max_load,p.max_nt,p.max_trunks,p.candidates,p.max_shards,p.merge_rows};
}
double estimate(Features f,const Lens&l){
    double v=25.28977509043643;
    v+=0.16685339451843886*f.max_tiles;
    v+=0.015531602670248825*(double(sum(l))/B);
    v+=1.7811570487347388*f.max_trunks;
    v+=8.100773020100553*int(f.max_shards>1);
    v+=1.1815789344768906*(int(f.max_shards)-1);
    v+=12.399691064711648*(double(f.merge_rows)/(B*Q));
    return v;
}
struct Candidates {
    std::array<Plan,7> p{};
    std::array<int,7> label{};
    int n=0;
    bool contains(const Plan&q)const{for(int i=0;i<n;i++)if(same(p[i],q))return true;return false;}
    void add(int k,const Plan&q){if(!contains(q)){p[n]=q;label[n++]=k;}}
};

// Reused by the per-thread PlannerWorkspace. The seen Plan slots are reused
// by the effective-target search after generate() has completed.
struct GenerateWorkspace {
    std::array<Plan,12> seen{};
    Plan candidate{};
    std::array<int,12> attempted_target{},attempted_cap{};
    std::array<bool,12> succeeded{};
};
// The caller inserts the Count baseline first; this function appends the
// remaining candidates in the original order.
void generate(const Lens&l,bool general,Candidates&a,GenerateWorkspace&w){
    Plan& p=w.candidate;
    for(int cap:{2,4,8}){
        split_plan(l,cap,false,p);
        a.add(cap==2?Split2:cap==4?Split4:Split8,p);
    }
    if(eight_eight(l)){
        p.reset();if(paired(l,p))a.add(Fill,p);
        split_plan(l,2,true,p);a.add(Equal,p);
    }
    if(!general)return;
    int lower=ceildiv(sum(l),B),upper=*std::max_element(l.begin(),l.end());
    // Preserve Python's first-occurrence tie break and dedup across targets.
    auto& seen=w.seen;
    int ns=0,best_index=-1;bool have=false;
    std::tuple<double,int,int,int> key{};
    auto ordered=original(l);std::sort(ordered.begin(),ordered.end(),less_task);
    // Capacity uses cap solely as an early-abort condition. For a fixed
    // target, once a smaller cap succeeds, a larger cap yields the same
    // deterministic queue. Failed attempts are reusable only at same cap.
    auto& attempted_target=w.attempted_target;
    auto& attempted_cap=w.attempted_cap;
    auto& succeeded=w.succeeded;
    int attempts=0;
    for(int cap:{2,4,8})for(int pct:{0,5,10,20}){
        int target=std::max(ceildiv(lower*(100+pct),100),ceildiv(upper,cap));
        if(target>=upper)continue;
        bool skip=false;
        for(int j=0;j<attempts;j++)if(attempted_target[j]==target&&
            (succeeded[j]||attempted_cap[j]==cap)){skip=true;break;}
        if(skip)continue;
        p.reset();bool ok=capacity(ordered,target,cap,p);
        attempted_target[attempts]=target;attempted_cap[attempts]=cap;succeeded[attempts++]=ok;
        if(!ok||a.contains(p))continue;
        bool duplicate=false;for(int i=0;i<ns;i++)if(same(seen[i],p)){duplicate=true;break;}
        if(duplicate)continue;
        seen[ns]=p;
        auto k=std::make_tuple(estimate(features(p),l),p.n,target,cap);
        if(!have||k<key){best_index=ns;key=k;have=true;}
        ++ns;
    }
    if(have)a.add(General,seen[best_index]);
}
} // namespace
