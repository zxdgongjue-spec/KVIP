// Generated into the bs20_stages namespace after factoring the timed row routines.
// first and second are the original logical rows, never raw owner/queue numbers.
__aicore__ inline void DrainPair(__gm__ terminal_runtime::Binding* r,
    const uint32_t* rows,uint32_t q,RowState* state) {
    auto a=reinterpret_cast<__gm__ pipeline_ab::Args*>(r->pipeline);
    auto c=reinterpret_cast<__gm__ rotating::Context*>(a->context);
    joint_tail::Saved saved[2]{};
    joint_tail::Port port[2]={joint_tail::Bind(r,c,rows[0],q),joint_tail::Bind(r,c,rows[1],q)};
    for(uint32_t i=0;i<2;++i){
        auto& t=state[i];auto& s=saved[i];auto& p=port[i];
        joint_tail::Begin(s,rows[i],q);
        s.owner=c->rowOwners?reinterpret_cast<__gm__ uint32_t*>(c->rowOwners)[rows[i]]:rows[i];
        s.generation=t.generation;s.total=t.total;s.first=t.first;s.n=t.n;s.scan=t.scan;
        s.topError=t.topError;s.packError=t.packError;s.indexError=t.indexError;
        const bool consistent=t.safe && p.Depth()>=2 && !p.queue->poisoned &&
            p.Producer()==t.head+(t.own?t.batches.ends[0]:0);
        if(!consistent || !joint_tail::Arm(s,t.head,p.Cursor(),t.own?t.batches.count:0,
                                           t.batches.ends,t.own,t.own!=0,1,p.Key())){
            // A quarantined SQ can retain previously issued work. Preserve pending
            // and the actual consumer and ensure that this Q cannot post again.
            s.phase=joint_tail::Phase::Prepared;s.stop=true;
            s.error=p.queue->last_error?p.queue->last_error:p.Invalid();
            s.issued=p.post->pending;s.own=t.own;
        }
    }
    // One private prefix at a time per row. Neither row waits for the other
    // row's CQ to release its next prefix. Independent error states drain separately.
    while(!joint_tail::Settled(saved[0]) || !joint_tail::Settled(saved[1])){
        for(uint32_t i=0;i<2;++i){
            joint_tail::PollOne(saved[i],port[i]);
            joint_tail::PostOne(saved[i],port[i]);
        }
    }
    // The four Qs of a team must enter the two shared completion joins
    // in the same order, regardless of which private CQE arrived first.
    for(uint32_t i=0;i<2;++i){
        joint_tail::Retire(r,a,c,saved[i],port[i]);
        if(r->reserved[8] && !(r->options&1U)){
            auto ts=reinterpret_cast<__gm__ uint64_t*>(r->times)+terminal_runtime::QueryTraceOffset(rows[i],q);
            ts[10]=GetSystemCycle();kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(ts),256);
        }
    }
}
__aicore__ inline void RunRows(GM_ADDR binding,uint32_t first,uint32_t second,uint32_t q) {
#if KVIP_STAGE_ORDER==2
    RunFine(binding,first,second,q);
#elif KVIP_STAGE_ORDER==1
    const uint32_t rows[2]={first,second};
    RowState states[2]{};
    auto r=reinterpret_cast<__gm__ terminal_runtime::Binding*>(binding);
    for(uint32_t i=0;i<2;++i)Top(binding,rows[i],q,states[i]);
    for(uint32_t i=0;i<2;++i)Pack(binding,rows[i],q,states[i]);
    for(uint32_t i=0;i<2;++i)Post(r,rows[i],q,states[i]);
    for(uint32_t i=0;i<2;++i)Index(binding,rows[i],q,states[i]);
    DrainPair(r,rows,q,states);
#else
    for(uint32_t i=0;i<2;++i)RunTerminalRow<true>(binding,i?second:first,q);
#endif
}
