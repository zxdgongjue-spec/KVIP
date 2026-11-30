// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include "runtime_shape.h"
using Tail = uint32_t (*)(uint32_t, void*, void*);
using Hot = uint32_t (*)(uint32_t, void*, void*, void*);
using Forward = uint32_t (*)(void*, void*, void*, const rotating::RuntimeShape*, Hot, Tail);
using GateNode = uint32_t (*)(uint32_t, void*, void*, void*, void*);
static uint32_t NoLaunch(uint32_t, void*, void*) { return 0; }

inline uint32_t ForwardWithGate(GateNode node, void* bindings, void* terminal, void* stream,
        const rotating::RuntimeShape* shape, Hot hot, Tail tail, Forward forward, void* control, void* receipts) {
    if (!shape || !bindings || !terminal || !stream || !hot || !tail || !forward || !control || !receipts ||
        shape->rounds != 4 || shape->batch != 32 || shape->finalWorkers != 4) return 100000;
    // Call exactly the caller's hot+cold path. NoLaunch generates no graph node.
    uint32_t rc = forward(bindings, terminal, stream, shape, hot, NoLaunch);
    if (!rc) rc = node(shape->batch, stream, terminal, control, receipts);
    if (!rc) rc = tail(64, stream, terminal);
    return rc;
}
