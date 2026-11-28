// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"
using namespace AscendC;
#if defined(__CCE_AICORE__)
#include "stream_rank_tiles.h"
template<class T> __aicore__ inline __ubuf__ T* ptr(LocalTensor<T> local) {
    return reinterpret_cast<__ubuf__ T*>(local.GetPhyAddr());
}
__simd_vf__ inline void Seed(__ubuf__ uint16_t* keys, __ubuf__ uint16_t* bits) {
    using namespace MicroAPI;
    auto all=CreateMask<uint16_t,MaskPattern::ALL>();
    RegTensor<uint16_t> key;
    MaskReg hit;
    for (uint16_t q=0;q<2;++q) {
        LoadAlign(key,keys+q*128);
        CompareScalar<uint16_t,CMPMODE::GT>(hit,key,uint16_t(1000),all);
        StoreAlign(bits+q*128,hit);
    }
}
#endif
extern "C" __global__ __aicore__ void bs32_tile_replay(GM_ADDR input, GM_ADDR output, uint32_t tiles) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if defined(__CCE_AICORE__)
    if ASCEND_IS_AIV {
        TPipe pipe;
        TBuf<TPosition::VECCALC> bank;
        pipe.InitBuffer(bank, 128*1024);
        auto raw=bank.Get<uint16_t>(), bits=raw[256], packet=raw[512];
        auto scratch=packet[2*stream_rank::LaneWords], keys=scratch[stream_rank::ScratchWords];
        auto ids=keys[stream_rank::Slots], count=ids[stream_rank::Slots];
        GlobalTensor<uint16_t> in,out;
        in.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(input));
        out.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(output));
        for (uint32_t t=0;t<tiles;++t) {
            DataCopy(raw,in[t*256],256);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0); WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Seed(ptr(raw),ptr(bits));
            PipeBarrier<PIPE_V>();
            stream_rank::Record(ptr(raw),128,ptr(bits),ptr(packet[t*stream_rank::Words]));
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0); WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        }
        PipeBarrier<PIPE_V>();
        auto result=count.ReinterpretCast<uint32_t>();
        uint32_t v=tiles*128-3, v1=tiles==13 ? tiles*128-128 : v-1;
        stream_rank::CheckPair(ptr(packet),tiles,v|(v1<<16),113|(113<<16),389|(389<<16),ptr(result));
        SetFlag<HardEvent::V_S>(EVENT_ID0); WaitFlag<HardEvent::V_S>(EVENT_ID0);
        uint32_t spill=result.GetValue(0);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(out,count,16);
        PipeBarrier<PIPE_ALL>();
        if (!spill) for (uint16_t q=0;q<2;++q) {
            stream_rank::Unpack(ptr(packet[q*stream_rank::LaneWords]),tiles,q?v1:v,
                113,389,1010,ptr(keys),ptr(ids),ptr(scratch),ptr(result));
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            auto dest=out[16+q*(2*stream_rank::Slots+16)];
            DataCopy(dest,count,16); DataCopy(dest[16],ids,stream_rank::Slots);
            DataCopy(dest[16+stream_rank::Slots],keys,stream_rank::Slots);
            PipeBarrier<PIPE_ALL>();
        }
    }
#endif
}
