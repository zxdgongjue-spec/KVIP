#include <acl/acl.h>
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
extern "C" uint32_t aclrtlaunch_native_li_profile(uint32_t, void*, void*, uint32_t);
static void check(int status) {
    if (status) throw std::runtime_error("ACL error " + std::to_string(status));
}
template<class T> void* alloc(size_t size) {
    void* ptr{};
    check(aclrtMalloc(&ptr, size*sizeof(T), ACL_MEM_MALLOC_HUGE_FIRST));
    return ptr;
}
template<class T> void* upload(const std::vector<T>& data) {
    auto ptr=alloc<T>(data.size());
    check(aclrtMemcpy(ptr,data.size()*sizeof(T),data.data(),data.size()*sizeof(T),ACL_MEMCPY_HOST_TO_DEVICE));
    return ptr;
}
template<class T> std::vector<T> load(const std::string& path, size_t count, size_t copies = 1) {
    std::ifstream file(path,std::ios::binary);
    std::vector<T> data(count*copies);
    if (!file.read(reinterpret_cast<char*>(data.data()),count*sizeof(T)))
        throw std::runtime_error("missing or short input " + path);
    for (size_t i=1;i<copies;++i) std::copy_n(data.begin(),count,data.begin()+i*count);
    return data;
}
template<class T> std::vector<T> readback(void* ptr, size_t count) {
    std::vector<T> data(count);
    check(aclrtMemcpy(data.data(),count*sizeof(T),ptr,count*sizeof(T),ACL_MEMCPY_DEVICE_TO_HOST));
    return data;
}
int main(int argc, char** argv) {
    if (argc != 4) return 2;
    constexpr uint32_t bs=32,h=131072,heads=32,topk=2048;
    const auto device=std::stoi(argv[1]);
    const std::string root=std::string(argv[2])+"/";
    auto repeats=std::stoi(argv[3]);
    if (repeats<1) return 2;
    check(aclInit(nullptr)); check(aclrtSetDevice(device));
    aclrtStream stream{};
    check(aclrtCreateStream(&stream));
    std::vector<uint32_t> table(bs*h/128);
    std::iota(table.begin(),table.end(),0);
    auto ids=alloc<int32_t>(bs*4*topk);
    auto stamps=alloc<uint64_t>(64*16);
    auto args = upload(std::vector<uint64_t>{
        reinterpret_cast<uint64_t>(upload(load<uint8_t>(root+"arg0.bin",4*heads*128,bs))),
        reinterpret_cast<uint64_t>(upload(load<uint8_t>(root+"arg1.bin",h*128,bs))),
        reinterpret_cast<uint64_t>(upload(load<uint16_t>(root+"weights16.bin",4*heads,bs))),
        reinterpret_cast<uint64_t>(upload(load<float>(root+"arg3.bin",4*heads,bs))),
        reinterpret_cast<uint64_t>(upload(load<float>(root+"arg4.bin",h,bs))),
        reinterpret_cast<uint64_t>(upload(std::vector<uint32_t>(bs,4))),
        reinterpret_cast<uint64_t>(upload(std::vector<uint32_t>(bs,h))),
        reinterpret_cast<uint64_t>(upload(table)),
        reinterpret_cast<uint64_t>(ids),reinterpret_cast<uint64_t>(stamps),
        reinterpret_cast<uint64_t>(alloc<uint16_t>(bs*4*h))});
    auto clear = [&] {
        check(aclrtMemset(ids,bs*4*topk*sizeof(int32_t),255,bs*4*topk*sizeof(int32_t)));
        check(aclrtMemset(stamps,64*16*sizeof(uint64_t),0,64*16*sizeof(uint64_t)));
    };
    aclrtEvent start{}, stop{};
    check(aclrtCreateEvent(&start)); check(aclrtCreateEvent(&stop));
    for (int tag : {0,1}) {
        clear();
        check(aclrtlaunch_native_li_profile(bs,stream,args,tag));
        check(aclrtSynchronizeStream(stream));
    }
    std::vector<int32_t> reference;
    for (int repeat=0;repeat<repeats;++repeat) for (int tag : {0,1}) {
        clear();
        check(aclrtRecordEvent(start,stream));
        check(aclrtlaunch_native_li_profile(bs,stream,args,tag));
        check(aclrtRecordEvent(stop,stream));
        check(aclrtSynchronizeStream(stream));
        float ms=0;
        check(aclrtEventElapsedTime(&ms,start,stop));
        auto selected=readback<int32_t>(ids,bs*4*topk);
        if (std::any_of(selected.begin(),selected.end(),[](int32_t id){return id<0 || id>=h;}))
            throw std::runtime_error("invalid native TopK output");
        if (!tag) reference=selected;
        else if (selected!=reference) throw std::runtime_error("control/profile TopK mismatch");
        std::cout << "event," << repeat << ',' << tag << ',' << ms*1000 << '\n';
        if (!tag) continue;
        auto raw=readback<uint64_t>(stamps,64*16);
        for (size_t core=0;core<64;++core) {
            auto t=raw.data()+core*16;
            if (!(t[0] && t[0]<=t[1] && t[1]<=t[2] && t[2]<=t[3] && t[3]<=t[4]))
                throw std::runtime_error("missing or unordered AIV boundary at " + std::to_string(core));
            std::cout << "aiv," << repeat << ',' << core;
            for (int i=0;i<5;++i) std::cout << ',' << t[i];
            std::cout << '\n';
        }
    }
    check(aclrtDestroyEvent(start)); check(aclrtDestroyEvent(stop));
    check(aclrtDestroyStream(stream)); check(aclrtResetDevice(device)); check(aclFinalize());
}
