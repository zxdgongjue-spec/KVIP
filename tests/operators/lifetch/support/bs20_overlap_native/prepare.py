"""Extend only the live timed operator's row routine and team scheduler."""
from pathlib import Path
import sys


def replace(text, before, after):
    if text.count(before) != 1:
        raise ValueError(f"Unexpected timed tail source around {before!r}")
    return text.replace(before, after)


def prepare(base, out):
    row = (base / "row_kernel.h").read_text()
    row = replace(row, '#include "terminal_transport.h"', '#include "terminal_transport.h"\n#include "ahead.h"')
    row = replace(row, 'template<bool LargeBatch>\n__aicore__ inline void RunTerminalRow(GM_ADDR binding, uint32_t b, uint32_t q){', '''#include "near_row.h"
template<bool LargeBatch>
__aicore__ inline void RunTerminalRow(GM_ADDR binding, uint32_t b, uint32_t q,
  joint_tail::Saved* saved=nullptr, uint32_t* child=nullptr, uint32_t team=16){''')
    pack = (base / 'parallel_post.h').read_text()
    # The same KVAF state and SQ head are already loaded here. Read poison
    # before staging ANY WQE, including later invocations in a packed graph.
    mark = 'uint64_t head=asc_ldcg(&queue->sq_producer_index);'
    pack = replace(pack, mark, mark+'counter[15]=asc_ldcg(&queue->poisoned)!=0;')
    (out / 'parallel_post.h').write_text(pack)
    row = replace(row,' if(own){\n  if(profile)ts[13]', ''' const bool transportSafe=!postControl.GetValue(15) &&
     (!own || (own<postWork.GetValue(6144+17) && originalHead<=UINT64_MAX-own));
 if(own && transportSafe){
  if(profile)ts[13]''')
    bell = ' rotating::CommitTerminalPost(args,originalHead,batches.ends[0],post);'
    row = replace(row,bell,' if(transportSafe)'+bell)
    anchor = ' uint64_t cqError=rotating::CompleteTerminalPost(args,post,batches,originalHead);'
    row = replace(row,anchor,''' if constexpr(LargeBatch) {
  if(saved){
   const auto e=reinterpret_cast<__gm__ KvafBatchGetDirectUrmaEntity*>(args->channel_entity);
   const auto cursor=queue->cq_consumer_index;
   const bool valid=transportSafe && e->cq_depth>1 && own<e->sq_depth &&
       originalHead<=UINT64_MAX-own && cursor<=UINT64_MAX-batches.count &&
       args->queue_state && (!own || queue->sq_producer_index==originalHead+batches.ends[0]);
   bool park=(team==16); // already-claimed child owes no scheduling vote
   if(team<16){
    auto schedule=reinterpret_cast<__gm__ bs20_tail::Schedule*>(runtime->reserved[1]);
    const bool eligible=valid && !ownError && total>=priorSlots && total-priorSlots<256;
    *child=bs20_tail::TryClaim(schedule,team,eligible);
    park=*child<bs20_tail::kBatch;
   }
   if(park){
    joint_tail::Begin(*saved,b,q);
    saved->owner=owner;saved->generation=generation;saved->total=total;saved->first=first;
    saved->n=n;saved->scan=scanHistory;saved->topError=topkError;
    saved->packError=packError;saved->indexError=indexError;
    const bool armed=joint_tail::Arm(*saved,originalHead,cursor,own?batches.count:0,batches.ends,own,
      own!=0,KVIP_BS20_CREDIT && e->cq_depth>2?2:1,args->queue_state);
    if(!armed || !valid){
     // Never enter the child's four-Q finish before the parked parent.
     // Account for every doorbell already issued, and quarantine the lease.
     saved->phase=joint_tail::Phase::Prepared;saved->own=own;
     saved->issued=post->pending;saved->error=kvaf_device::kInvalidArgs;saved->stop=true;
    }
    pipe.Destroy();return;
   }
  }
 }
 uint64_t cqError;
 if(!transportSafe) {
    cqError=rotating::RejectTerminalPost(args,post);
 }else{
    cqError=LargeBatch && s.batch==20 && KVIP_BS20_CREDIT && batches.count>1
      ? rotating::CompleteWithLookahead(args,post,batches,originalHead)
      : rotating::CompleteTerminalPost(args,post,batches,originalHead);
    if(cqError){queue->poisoned=1;kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(queue),sizeof(*queue));}
 }''')
    (out / 'row_kernel.h').write_text(row)
    sched = (base / 'terminal_schedule.h').read_text()
    sched = replace(sched,'__gm__ rotating::Context* ctx, uint32_t batch) {',
                    '__gm__ rotating::Context* ctx, uint32_t batch, __gm__ pipeline_ab::Args* probe) {')
    sched = replace(sched, '    if (!row) {\n        asc_stcg(&schedule->next, 16U);', '''    if(row<16) asc_stcg(schedule->reserved+row,0U);
    const uint32_t direct=probe && bs20_tail::LiveDirect(probe,ctx);
    if(!row) asc_stcg(schedule->reserved+16,direct);
    if (!row) {
        asc_stcg(&schedule->next, 16U);''')
    sched = replace(sched,'schedule, ctx, batch);','schedule, ctx, batch, static_cast<__gm__ pipeline_ab::Args*>(nullptr));')
    (out / 'terminal_schedule.h').write_text(sched)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), Path(sys.argv[2]))
