// SPDX-License-Identifier: Apache-2.0
#include "bridge.h"

extern "C" uint32_t aclrtlaunch_v9_ready_prefix_gate(uint32_t, void*, void*, void*, void*);
extern "C" uint32_t kvip_ready_prefix_forward(void* bindings, void* terminal, void* stream,
        const rotating::RuntimeShape* shape, Hot hot, Tail tail, Forward forward, void* control, void* receipts) {
    return ForwardWithGate(aclrtlaunch_v9_ready_prefix_gate, bindings, terminal, stream, shape,
                           hot, tail, forward, control, receipts);
}
