# SPDX-License-Identifier: Apache-2.0
"""Factor the exact timed row's phases; reject changed instrumentation/ABI anchors."""
from pathlib import Path
import sys

from fine_index import instrument_index, two_worker_support


def replace(text, before, after):
    if text.count(before) != 1:
        raise ValueError(f"Expected one terminal source anchor: {before[:100]}")
    return text.replace(before, after)


def slice_(text, start, stop):
    if text.count(start) != 1 or text.count(stop) != 1:
        raise ValueError(f"Unexpected stage boundary: {start!r} .. {stop!r}")
    return text.split(start, 1)[1].split(stop, 1)[0]


def retained_vector(base, out):
    indexer = base.parent / "indexer"
    vector = (indexer / "indexer_vector.h").read_text()
    methods = (indexer / "incremental_methods.h").read_text()
    native = "__aicore__ inline void LoadPublishedLargeIds(uint32_t query) {"
    loader = replace(native + slice_(methods, native, "}\n#endif\n\n// Included in QLIVector.") + "}",
                     native, "__aicore__ inline void LoadPairWinners(uint32_t query, LocalTensor<uint32_t> dst) {")
    loader = replace(loader, "DataCopy(indicesOutLocal_, ids, 2048);", "DataCopy(dst, ids, 2048);")
    anchor = "    __aicore__ inline LocalTensor<uint32_t> TerminalIds()"
    # Only the separately built terminal includes this overlay. No cube writes to its AIV.
    bank = """    __aicore__ inline LocalTensor<uint32_t> PairInputBank() {
        static_assert(sizeof(typename QLIT::qkType) == sizeof(uint32_t), "paired tail cube buffer");
        return resMm1UB_.template ReinterpretCast<uint32_t>();
    }
"""
    (out / "indexer_vector.h").write_text(replace(vector, anchor, bank + loader + "\n" + anchor))


def retained_pack(pack_function, setup, captured):
    signature = """template<bool LargeBatch=true>
__aicore__ inline void PackBounded(GM_ADDR binding, uint32_t b, uint32_t q, RowState& saved,
        uint32_t count, LocalTensor<uint32_t> fullWinners, LocalTensor<uint32_t> postIds,
        LocalTensor<uint32_t> postWork, LocalTensor<uint32_t> postScratch){
"""
    anchor = " auto mapping="
    if pack_function.count(anchor) != 1:
        raise ValueError("Missing native slot mapping")
    body = anchor + pack_function.split(anchor)[1]
    capacity = " uint32_t candidates="
    body = replace(body, capacity + slice_(body, capacity, " auto tailBounds="), " const uint32_t candidates=count;\n")
    # The caller already compacted the two private lists and proved every raw miss fits.
    retry = " for(uint32_t capacityPass="
    body = replace(body, retry + slice_(body, retry, " // Consume the original"), "")
    body = replace(body, "bool capacityCounted=false;", "const bool capacityCounted=true;")
    body = replace(body, "capacityCounted,capacityPass==0,headers", "capacityCounted,false,headers")
    body = replace(body, " if(!postControl.GetValue(14))break;\n }", "")
    body = body.replace("op.TerminalIds()", "fullWinners")
    release = " // The descriptor writes must become visible before this Q destroys its pipe."
    body = replace(body, release + "\n PipeBarrier<PIPE_ALL>();op.FreeEventID();pipe.Destroy();", "")
    return signature + setup + captured + body


def prepare(base, out, batch=20, final_batches=4, final_shape="original"):
    if batch not in (20, 24, 28, 32):
        raise ValueError("Unsupported fixed Q4 batch")
    # Only the isolated tail includes this header from the build directory.
    # Select private prefixes at build time; every variant signals the final WQE.
    header = (base / "terminal_transport.h").read_text()
    if final_shape not in ("original", "quarter") or (final_shape == "quarter" and final_batches != 3):
        raise ValueError("The quarter first Post requires the three-batch final GET plan")
    if final_shape == "quarter":
        header = replace(header, "numerator = 1; numerator < 16; numerator += 5",
                         "numerator = 4; numerator < 16; numerator += 6")
        header = replace(header, "1/16 of each Q's work, then release the rest in thirds",
                         "1/4 of each Q's work, then release two batches of 3/8")
    elif final_batches == 1:
        start = "    constexpr uint32_t kPacingThreshold = 256;"
        stop = "    plan.ends[plan.count++] = own;"
        header = replace(header, start + slice_(header, start, stop), "    TerminalBatches plan{};\n")
    elif final_batches in (2, 3):
        # Both plans retain the small first Post. Release all that remains
        # after its own CQ in the two-batch arm, or in two steps for three.
        step = 16 if final_batches == 2 else 8
        header = replace(header, "numerator += 5", f"numerator += {step}")
        header = replace(header, "then release the rest in thirds", "then release the remaining private work")
    elif final_batches != 4:
        raise ValueError("Expected one to four batches for long final GET lists")
    (out / "terminal_transport.h").write_text(header)
    retained_vector(base, out)
    row = (base/'row_kernel.h').read_text()
    pack = (base/'parallel_post.h').read_text()
    pack = replace(pack,'uint64_t head=asc_ldcg(&queue->sq_producer_index);',
                   'counter[15]=asc_ldcg(&queue->poisoned)!=0;uint64_t head=asc_ldcg(&queue->sq_producer_index);')
    pack = replace(pack,'uint32_t batch,uint32_t query){','uint32_t batch,uint32_t query,__gm__ uint32_t* expected){')
    slot = 'if(!lane && count)slotBase=asc_atomic_add(&row->slots,count);'
    pack = replace(pack,slot,'''if(expected) {
    auto guard=expected+query*4;
    const bool matches=count==asc_ldcg(guard);
    if(!lane)asc_stcg(guard+2,uint32_t(!matches));
    if(!matches) count=0;
    if(!lane && count){asc_atomic_add(&row->slots,count);slotBase=priorSlots+asc_ldcg(guard+1);}
  }else ''' +slot)
    anchor = 'if(!lane)counter[13]=asc_ldcg(&row->slots);'
    pack = replace(pack,anchor,'''if(expected){
    const bool mismatch=lane<4 && asc_ldcg(expected+(query/4*4+lane)*4+2);
    const uint32_t bad=asc_ballot(mismatch);
    if(!lane && bad){asc_atomic_or(error,128U);counter[15]=1;}
  }
  '''+anchor)
    (out/'parallel_post.h').write_text(pack)
    row = replace(row,'update,s.batch,query);','update,s.batch,query,reinterpret_cast<__gm__ uint32_t*>(runtime->reserved[8]));')
    row = replace(row,'#include "terminal_transport.h"', '#include "terminal_transport.h"\n#include "ahead.h"')
    # The timed graph disables general diagnostics. The guarded pair still
    # requires actual per-Q entry, first doorbell, exit, length and slot base.
    for marker in ('ts[0]=', 'ts[4]=', 'ts[10]=', '{ts[20]=', 'kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(ts),256)'):
        row = replace(row, 'if(profile)' + marker, 'if(profile || runtime->reserved[8])' + marker)
    row = replace(row,' if(own){\n  if(profile)ts[13]',''' const bool safe=!postControl.GetValue(15) && (!own ||
        (own<postWork.GetValue(6144+17) && originalHead<=UINT64_MAX-own));
 if(own && safe){
  if(profile)ts[13]''')
    row = replace(row,' rotating::CommitTerminalPost(args,',' if(safe) rotating::CommitTerminalPost(args,')
    row = replace(row,'uint64_t cqError=rotating::CompleteTerminalPost(args,post,batches,originalHead);',
       'uint64_t cqError=safe?rotating::CompleteTerminalPost(args,post,batches,originalHead):rotating::RejectTerminalPost(args,post);\n if(cqError){queue->poisoned=1;kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(queue),sizeof(*queue));}')
    # Keep all rank paths, capacity retry, in-row ownership, alias-safe Index and output publication unchanged.
    body=row.split('uint32_t b, uint32_t q){\n auto runtime=',1)[1]
    setup=' auto runtime='+body.split(' kvaf_device::CleanCacheLines(',1)[0]
    top_setup=' TPipe pipe;'+slice_(body,' TPipe pipe;',' uint32_t topkError=0;')
    # One QLI UB partition at a time, with local finals carried only across the actual switches.
    top_compute=' uint32_t topkError=0;'+slice_(body,' uint32_t topkError=0;',' uint32_t ownError=topkError;')
    pack_list=' auto postWork='+slice_(body,' auto postWork=',' if(profile)ts[14]')
    index=' auto allSources='+slice_(body,' auto allSources=',' ownError|=(indexError<<4);')
    top_context=' kvaf_device::CleanCacheLines('+body.split(' kvaf_device::CleanCacheLines(',1)[1].split(' TPipe pipe;',1)[0]
    prefix='''#pragma once
#if defined(__CCE_AICORE__)
#include "device.h"
namespace bs20_stages {
struct RowState {
 uint32_t generation{},priorJournalCount{},priorSlots{},scan{},topError{},packError{},indexError{};
 uint32_t total{},first{},n{},own{},candidateCount{};
 #if KVIP_FIXED_POST_CORES
 uint32_t slotBase{};
 #endif
 uint64_t head{};
 rotating::TerminalBatches batches{};
 bool safe{},staged{};
};
'''
    # Only unstaged TopK writes its 2048 freshly computed tagged winners to private temporary
    # storage. Where LI already published both lists, pack can use those original lists directly.
    block_start='   op.LoadPublishedLargeIds(query);'
    block_end='  }else{\n   topkError='
    staged_load=block_start+slice_(top_compute,block_start,block_end)
    # Always publish the staged count before the sibling's capacity probe.
    top_compute=replace(top_compute,staged_load,'''   auto meta=op.IncrementalMeta(query);
   kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(meta),128);
   meta[3]=stagedCount-large_li::kStagedBase;
   kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(meta),128);
   saved.staged=true;
''')
    top_commit='''
 if(!saved.staged){
   GlobalTensor<uint32_t> winners,misses;
   winners.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(ctx->selected)+query*2048);
   misses.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(ctx->locations)+query*2048);
   uint32_t count=reinterpret_cast<__gm__ volatile uint32_t*>(rotating::TopKHeader(ctx))[query*32+6];
   SetFlag<HardEvent::V_MTE3>(EVENT_ID0);WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
   DataCopy(winners,op.TerminalIds(),2048);
   if(count)DataCopy(misses,op.TerminalCompact(),(count+7)/8*8);
   SetFlag<HardEvent::MTE3_S>(EVENT_ID0);WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
 }
 saved.topError=topkError;saved.scan=scanHistory;saved.generation=generation;
 saved.priorSlots=priorSlots;saved.priorJournalCount=priorJournalCount;
 if(profile)ts[2]=GetSystemCycle();
 Signal(flags,q,generation);
 op.FreeEventID();pipe.Destroy();
}
'''
    captured=''' const auto generation=saved.generation,priorSlots=saved.priorSlots,priorJournalCount=saved.priorJournalCount;
 uint32_t ownError=saved.topError;
'''
    pack_restore='''
 GlobalTensor<uint32_t> winners,misses;
 uint32_t count=reinterpret_cast<__gm__ volatile uint32_t*>(rotating::TopKHeader(ctx))[query*32+6];
 if(saved.staged){
  op.LoadPublishedLargeIds(query);
  misses.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(runtime->reserved[4])+query*2048);
 }else{
  winners.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(ctx->selected)+query*2048);
  DataCopy(op.TerminalIds(),winners,2048);
  misses.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(ctx->locations)+query*2048);
 }
 if(count)DataCopy(op.TerminalCompact(),misses,(count+7)/8*8);
 SetFlag<HardEvent::MTE2_V>(EVENT_ID5);WaitFlag<HardEvent::MTE2_V>(EVENT_ID5);
'''
    save=''' saved.own=own;saved.total=total;saved.head=originalHead;saved.batches=batches;
 #if KVIP_FIXED_POST_CORES
 saved.slotBase=slotBase;
 #endif
 saved.packError=packError;saved.safe=safe;
 if(profile)ts[14]=GetSystemCycle();
 // The descriptor writes must become visible before this Q destroys its pipe.
 PipeBarrier<PIPE_ALL>();op.FreeEventID();pipe.Destroy();
}
'''
    # The original wide fallback reset the TopK layout. In its own stage, the only
    # private local allocation is already sized for that fallback.
    begin='  pipe.Reset();'
    end='  if(total>kSmallIndexChanges){'
    old_scratch=begin+slice_(index,begin,end)
    index=replace(index,old_scratch,'  auto parallelLocal=local;\n')
    post='''
 auto ts=reinterpret_cast<__gm__ uint64_t*>(r->times)+terminal_runtime::QueryTraceOffset(b,q);
 auto args=reinterpret_cast<__gm__ KvafExecuteBatchGetKernelArgs*>(r->queueArgs)+b*4+q;
 auto c=reinterpret_cast<__gm__ rotating::Context*>(reinterpret_cast<__gm__ pipeline_ab::Args*>(r->pipeline)->context);
 auto post=reinterpret_cast<__gm__ rotating::FinalPost*>(c->owners+c->shape.finalPostOffset)+b*4+q;
#if KVIP_STAGE_FLOW
 bs20_window_gate::BeforePost(r,c,b,q,saved.safe,saved.batches.count);
#endif
#if KVIP_STAGE_ORDER == 2
 if(r->options&1U)ts[15]=GetSystemCycle();
#endif
 if(saved.safe)rotating::CommitTerminalPost(args,saved.head,saved.batches.ends[0],post);
 if((r->options&1U) || r->reserved[8])ts[4]=GetSystemCycle();
}
'''
    scratch=''' TPipe pipe;TBuf<TPosition::VECCALC> tmp;
 pipe.InitBuffer(tmp,kParallelIndexWords*4);
 auto local=tmp.Get<uint32_t>();auto work=reinterpret_cast<__ubuf__ uint32_t*>(local.GetPhyAddr());
'''
    def phase(name):
        return ('template<bool LargeBatch=true>\n__aicore__ inline void '+name+
                '(GM_ADDR binding,uint32_t b,uint32_t q,RowState& saved){\n')
    generated=prefix+phase('Top')+setup+top_context+top_setup+top_compute+top_commit
    pack_function=phase('Pack')+setup+captured+top_setup.replace('if(profile)ts[1]=GetSystemCycle();','')+pack_restore+pack_list+save
    fallback_pack=replace(pack_function, 'if(profile)ts[3]=GetSystemCycle();', '')
    generated+='#if KVIP_STAGE_ORDER != 2\n'+pack_function+'#else\n'
    generated+=fallback_pack + retained_pack(pack_function, setup, captured) + '#endif\n'
    generated+='__aicore__ inline void Post(__gm__ terminal_runtime::Binding* r,uint32_t b,uint32_t q,RowState& saved){\n'+post
    original_index=phase('Index')+setup+captured+' const auto total=saved.total;auto queue=reinterpret_cast<__gm__ KvafBatchGetQueueState*>(args->queue_state);\n'+scratch+index+'''
 saved.indexError=indexError;saved.first=first;saved.n=n;
 if(profile)ts[16]=GetSystemCycle();pipe.Destroy();
}
'''
    # Normally Index and Post share an AIV. Once queue ownership moves, an
    # Index worker must never clean a transport or live-row cache line.
    for cache_clean in (
        "kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(queue),64);",
        "kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(ctx->rows)+uint64_t(b)*sizeof(rotating::Row),128);",
    ):
        original_index = replace(original_index, cache_clean,
                                 "#if !KVIP_FIXED_POST_CORES\n " + cache_clean + "\n#endif")
    generated+=original_index
    generated+='#if KVIP_STAGE_ORDER == 2\n#include "fine_progress.h"\n'
    generated+=instrument_index(original_index)
    generated+=two_worker_support(base,original_index)+'\n#include "pair_index.h"\n'
    generated+='#include "pair_pack.h"\n#endif\n'
    generated+=(Path(__file__).with_name('run_rows.h')).read_text()+'\n}\n#endif\n'
    (out/'stage_rows.h').write_text(generated)
    # Reuse the fixed-BS20 per-call owner-route guard, with the original rank/order initializer.
    row=replace(row,'#include "terminal_schedule.h"', '#include "near_row.h"\n#include "terminal_schedule.h"')
    entry = 'template<bool LargeBatch>\n__aicore__ inline void RunTerminalRow('
    row = replace(row, entry, '#if KVIP_STAGE_FLOW\n#include "window_gate.h"\n#endif\n'+entry)
    first_post = ' if(profile)ts[15]=GetSystemCycle();'
    row = replace(row, first_post, '#if KVIP_STAGE_FLOW\n bs20_window_gate::BeforePost(runtime,ctx,b,q,safe,batches.count);\n#endif\n'+first_post)
    if batch != 20:
        # This warp rechecks the live identity routing for every device call.
        near = Path(__file__).with_name('near_row.h')
        if not near.is_file():
            near = Path(__file__).resolve().parent.parent / 'bs20_overlap_native' / 'near_row.h'
        direct = replace(near.read_text(), 'kBatch = 20;', f'kBatch = {batch};')
        (out/'paired_batch_route.h').write_text(direct)
        row=replace(row, '#include "near_row.h"', '#include "paired_batch_route.h"')
    (out/'row_kernel.h').write_text(row)
    sched=(base/'terminal_schedule.h').read_text()
    sched=replace(sched,'__gm__ rotating::Context* ctx, uint32_t batch) {','__gm__ rotating::Context* ctx, uint32_t batch, __gm__ pipeline_ab::Args* probe=nullptr) {')
    sched=replace(sched,'    if (!row) {\n        asc_stcg(&schedule->next, 16U);','''    if(row<16)asc_stcg(schedule->reserved+row,0U);
    const bool safe=probe && bs20_tail::LiveDirect(probe,ctx);
    if(!row)asc_stcg(schedule->reserved+16,uint32_t(safe));
    if (!row) {
        asc_stcg(&schedule->next, 16U);''')
    sched=replace(sched,'schedule, ctx, batch);','schedule, ctx, batch, static_cast<__gm__ pipeline_ab::Args*>(nullptr));')
    (out/'terminal_schedule.h').write_text(sched)


if __name__=='__main__':
    prepare(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]) if len(sys.argv)>3 else 20,
            int(sys.argv[4]) if len(sys.argv)>4 else 4, sys.argv[5] if len(sys.argv)>5 else "original")
