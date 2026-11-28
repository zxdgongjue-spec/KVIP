// SPDX-License-Identifier: Apache-2.0
#include <acl/acl.h>
#include "aclrtlaunch_bs32_tile_replay.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

static void check(aclError rc) {
    if (rc) throw std::runtime_error("ACL status "+std::to_string(rc));
}
int main() {
    check(aclInit(nullptr)); check(aclrtSetDevice(0));
    aclrtStream stream;
    check(aclrtCreateStream(&stream));
    constexpr unsigned slots=320*16, stride=16+slots*2;
    void *in, *out;
    check(aclrtMalloc(&in,320*256*2,ACL_MEM_MALLOC_HUGE_FIRST));
    check(aclrtMalloc(&out,(16+2*stride)*2,ACL_MEM_MALLOC_HUGE_FIRST));
    unsigned trial=0;
    for (unsigned tiles : {1u,297u,320u,9u,301u,13u,7u}) {
        std::vector<uint16_t> raw(tiles*256,1000), got(16+2*stride), ids[2], keys[2];
        bool spill=false;
        for (unsigned t=0;t<tiles;++t) for (unsigned q=0;q<2;++q) {
            unsigned n=trial==0?0:trial==2?16:(t+q)%17;
            if (trial==3 && q==1 && t+1==tiles) n=17;
            if (trial==4 && q==0 && t+1==tiles) n=128;
            if (trial==5 && (t==1 || (q && t+1==tiles))) n=120;
            if (trial==6 && t==3) n=17;
            unsigned valid=(tiles==13 && q)?(tiles-1)*128:tiles*128-3-q;
            spill |= n>16 && t*128<valid && (t*128<113 || std::min((t+1)*128,valid)>389);
            auto tile=raw.data()+t*256+q*128;
            for (unsigned j=0;j<n;++j) tile[(j*19+t)%128]=1001+(j+t+q)%21;
            for (unsigned i=0;i<128;++i) {
                unsigned pos=t*128+i;
                if (pos<valid && (pos<113 || pos>=389) && tile[i]>1010) {
                    ids[q].push_back(pos); keys[q].push_back(tile[i]);
                }
            }
        }
        check(aclrtMemcpy(in,raw.size()*2,raw.data(),raw.size()*2,ACL_MEMCPY_HOST_TO_DEVICE));
        check(aclrtMemset(out,got.size()*2,0xa5,got.size()*2));
        check(ACLRT_LAUNCH_KERNEL(bs32_tile_replay)(1,stream,in,out,tiles));
        check(aclrtSynchronizeStream(stream));
        check(aclrtMemcpy(got.data(),got.size()*2,out,got.size()*2,ACL_MEMCPY_DEVICE_TO_HOST));
        if (bool(got[0])!=spill) throw std::runtime_error("Incorrect pair-wide spill decision");
        for (unsigned q=0;q<2;++q) {
            auto p=got.data()+16+q*stride;
            if (spill ? p[0]!=0xa5a5 : p[0]!=ids[q].size() || !std::equal(ids[q].begin(),ids[q].end(),p+16)
                    || !std::equal(keys[q].begin(),keys[q].end(),p+16+slots))
                throw std::runtime_error("Incorrect ordering, keys, cutoff or fallback: trial "+std::to_string(trial));
        }
        std::printf("tiles=%u path=%s two_Q_order_and_bounds=PASS\n",tiles,spill?"fallback":"local");
        ++trial;
    }
    check(aclrtFree(out)); check(aclrtFree(in)); check(aclrtDestroyStream(stream));
    check(aclrtResetDevice(0)); check(aclFinalize());
}
