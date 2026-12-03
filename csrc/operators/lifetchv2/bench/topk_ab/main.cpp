#include <acl/acl.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <cstdlib>
#include <stdexcept>
#include <vector>
extern "C" uint32_t aclrtlaunch_v2_topk_ab(uint32_t,void*,void*,void*,void*,uint32_t);
void check(int n){if(n)throw std::runtime_error("ACL "+std::to_string(n));}
template <typename T> void* upload(const std::vector<T>& v){
    void* ptr{};
    const auto bytes=v.size()*sizeof(T);
    check(aclrtMalloc(&ptr,bytes,ACL_MEM_MALLOC_HUGE_FIRST));
    check(aclrtMemcpy(ptr,bytes,v.data(),bytes,ACL_MEMCPY_HOST_TO_DEVICE));
    return ptr;
}
template <typename T> void read(std::vector<T>& v,void* ptr){
    const auto bytes=v.size()*sizeof(T);
    check(aclrtMemcpy(v.data(),bytes,ptr,bytes,ACL_MEMCPY_DEVICE_TO_HOST));
}
int main(int argc,char** argv){
    if (argc != 6) throw std::runtime_error("expected score-path device width warmup iterations");
    const auto device = std::stoi(argv[2]);
    const auto width = std::stoul(argv[3]);
    const auto warmup = std::stoul(argv[4]);
    const auto iterations = std::stoul(argv[5]);
    if (width > 8 || !width || !iterations) throw std::runtime_error("invalid width or sample count");
    constexpr unsigned history=131072,k=2048,q=4;
    std::vector<uint16_t> score(width*q*history);
    std::ifstream file(argv[1],std::ios::binary);
    if(!file.read(reinterpret_cast<char*>(score.data()),q*history*sizeof(uint16_t)))
        throw std::runtime_error("failed to read CPU bench score");
    std::array<std::vector<uint16_t>,q> expected;
    for(unsigned j=0;j<q;++j){
        auto* start=score.data()+j*history;
        for (unsigned offset = 32768; offset < history; offset += 32768) {
            std::vector<uint16_t> prefix(start, start + offset);
            std::nth_element(prefix.begin(), prefix.begin() + k - 1, prefix.end(), std::greater<>());
            const auto cutoff = prefix[k - 1];
            const auto count = std::count_if(start + offset, start + offset + 32768,
                                             [cutoff](uint16_t value) { return value >= cutoff; });
            if (!cutoff || count > 4096)
                throw std::runtime_error("fixture exceeds prototype compaction capacity");
        }
        expected[j].assign(start,start+history);
        std::sort(expected[j].begin(),expected[j].end(),std::greater<>());
        expected[j].resize(k);
    }
    for(unsigned lane=1;lane<width;++lane)
        std::copy_n(score.data(),q*history,score.data()+lane*q*history);
    std::vector<uint32_t> ids(width*q*k,UINT32_MAX);
    std::vector<uint64_t> timings(width*16);
    check(aclInit(nullptr));check(aclrtSetDevice(device));
    aclrtStream stream{};check(aclrtCreateStream(&stream));
    auto* dScore=upload(score);auto* dIds=upload(ids);auto* dTrace=upload(timings);
    size_t errors = 0;
    for (unsigned call = 0; call < warmup + iterations; ++call) {
        check(aclrtlaunch_v2_topk_ab(width,stream,dScore,dIds,dTrace,width));
        check(aclrtSynchronizeStream(stream));
        if (call < warmup) continue;
        read(ids,dIds);
        read(timings,dTrace);
        for(unsigned lane=0;lane<width;++lane){
            for(unsigned j=0;j<q;++j){
                std::vector<uint8_t> seen(history);
                std::vector<uint16_t> actual;
                for(unsigned r=0;r<k;++r){
                    auto token=ids[(lane*q+j)*k+r];
                    if(token>=history||seen[token]++){++errors;continue;}
                    actual.push_back(score[j*history+token]);
                }
                std::sort(actual.begin(),actual.end(),std::greater<>());
                errors+=actual!=expected[j];
            }
            auto* t=timings.data()+lane*16;
            std::printf("sample=%lu lane=%u total=%llu load_and_prefix=%llu select=%llu merge=%llu write=%llu\n",call-warmup,lane,
                (unsigned long long)t[0],(unsigned long long)t[1],(unsigned long long)t[2],
                (unsigned long long)t[3],(unsigned long long)t[5]);
        }
    }
    std::printf("AB width=%lu errors=%zu\n",width,errors);std::fflush(stdout);
    check(aclrtDestroyStream(stream));check(aclrtResetDevice(device));check(aclFinalize());
    return errors!=0;
}
