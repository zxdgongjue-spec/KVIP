#!/usr/bin/env python3
"""V3b: exact Score/TopK; supports standalone binaries and the unified C2 bridge."""
import argparse, ctypes as ct, hashlib, json, os, struct, time
from pathlib import Path
import numpy as np
from b16_score_queue_test import B,Q,C,G,D,TILE,MAGIC,GUARD,SENTINEL,fixture

U=ct.c_uint32
class Packed(ct.Structure):
    _fields_=[("label",U),("mode",U),("n",U),("merge",U),("gate",U),
              ("offsets",U*33),("tasks",(U*4)*256),("visible",U*64),
              ("row_offsets",U*65),("row_ids",U*512),
              ("features",U*9),("loads",U*32),("predicted",ct.c_double),("base",ct.c_double)]
CASES={
    "smoke": (8192,[8192]*8+[4096]*8,[3,4]*8),
    "smoke_q2": (8192,[8192]*8+[4096]*8,[2]*4+[4]*12),
    "v05": (196608,[196608]*2+[32768]*14,[4]*16),
    "v07": (524288,[524288]*2+[65536]*14,[4]*16),
    "v08": (524288,[524288]+[32768]*15,[4]*16),
    "v09": (524288,[524288]*8+[131072]*8,[3,4]*8),
    "v10": (524288,[524288]*2+[65536]*14,[3,4,4,4]*4),
}
def geometry(name, planner):
    h,ks,aq=CASES[name]
    # Smoke / MTP cases also test clipped whole tiles and inactive lanes.
    gap=([0,128,129,255]*4 if name in ("smoke","smoke_q2","v09","v10") else [0]*16)
    vis=[[k-d-n+q+1 if q<n else 0 for q in range(Q)] for k,d,n in zip(ks,gap,aq)]
    lib=ct.CDLL(str(planner.resolve()))
    fn=lib.mtp_plan
    fn.argtypes=[ct.POINTER(U),ct.POINTER(U),ct.c_int,ct.POINTER(Packed)]
    fn.restype=ct.c_int
    out={}
    for mode,label in enumerate(("count","adaptive")):
        v=Packed()
        start=time.perf_counter_ns()
        assert fn((U*B)(*ks),(U*(B*Q))(*(x for row in vis for x in row)),mode,ct.byref(v))==0
        elapsed=(time.perf_counter_ns()-start)/1000
        assert 32<=v.n<=256 and v.offsets[0]==0 and v.offsets[C]==v.n
        assert list(v.visible)==[x for row in vis for x in row]
        queues=[]
        coverage={(b,g):[] for b in range(B) for g in range(2)}
        for c in range(C):
            lo,hi=v.offsets[c:c+2]
            assert 0<=lo<=hi<=v.n
            queue=[tuple(t) for t in v.tasks[lo:hi]]
            queues.append(queue)
            for b,g,a,z in queue:
                assert b<B and g<2 and 0<=a<z<=ks[b]//TILE
                coverage[b,g].append((a,z))
        for (b,g),spans in coverage.items():
            end=0
            assert 1<=len(spans)<=8
            for a,z in sorted(spans):
                assert a==end
                end=z
            assert end==ks[b]//TILE
        # Verify the packed planner row ABI, not just task coverage.
        ro,ri=row_table([t for q in queues for t in q],ks)
        assert ro==list(v.row_offsets) and ri==list(v.row_ids)[:2*v.n]
        if label=="count":assert ri==list(range(B*Q)) and v.n==32
        active=[]
        for queue in queues:
            lengths=[max(0,min(z,(max(vis[b][2*g:2*g+2])+TILE-1)//TILE)-a) for b,g,a,z in queue]
            active.append([sum(x>0 for x in lengths),sum(lengths)])
        out[label]=dict(queues=queues,tasks=v.n,selected_label=v.label,selected_mode=v.mode,
                        gate=v.gate,model=v.predicted,planner_one_call_us=elapsed,
                        active=active,max_clipped_tiles=max(x[1] for x in active))
        print("V3B_PLAN",name,label,json.dumps({k:x for k,x in out[label].items() if k not in ("queues","active")}),flush=True)
    return h,ks,aq,vis,out

K=2048
LOCAL_MAGIC=0x42313632
GLOBAL_MAGIC=0x42313633

def reference(row,lo,hi):
    # Historical P6 cutoff contract: all strictly greater scores first,
    # then earliest physical positions among ties at the cutoff.
    if hi<=lo:return np.empty(0,dtype=np.int64)
    v=row[lo:hi]
    if len(v)<K:return np.arange(lo,hi,dtype=np.int64)
    cut=np.partition(v,len(v)-K)[len(v)-K]
    greater=np.flatnonzero(v>cut)
    equal=np.flatnonzero(v==cut)
    return lo+np.concatenate((greater,equal[:K-len(greater)]))

def row_table(flat,ks):
    rows=[[] for _ in range(B*Q)]
    for i,(b,g,lo,hi) in enumerate(flat):
        for lane in range(2):rows[b*Q+2*g+lane].append((lo,hi,2*i+lane))
    ro=[0];ri=[]
    for row,rs in enumerate(rows):
        rs.sort()
        assert 1<=len(rs)<=8 and rs[0][0]==0 and rs[-1][1]*TILE==ks[row//Q]
        assert all(x[1]==y[0] for x,y in zip(rs,rs[1:]))
        ri.extend(x[2] for x in rs);ro.append(len(ri))
    assert sorted(ri)==list(range(2*len(flat)))
    return ro,ri

def prepare_device_plan(api,torch,dev,label,plan,h,ks,vis):
    """Pack and validate a pinned host DevicePlan; do not enqueue H2D yet."""
    assert api is not None, "DevicePlan staging requires the unified C2 bridge"
    pack=api.kvip_nextgen_pack_device_plan
    pack.argtypes=[ct.POINTER(U),ct.POINTER(U),ct.c_uint32,ct.c_uint32,
                   ct.c_void_p,ct.c_uint32,ct.POINTER(U)]
    pack.restype=ct.c_int32

    host=torch.empty((6688,),dtype=torch.uint8,pin_memory=True)
    host.fill_(0)
    ks_c=(U*B)(*ks)
    flat_visible=[x for row in vis for x in row]
    vis_c=(U*(B*Q))(*flat_visible)
    task_count=U(0)
    adaptive=0 if label=="count" else 1
    pack_start=time.perf_counter_ns()
    rc=pack(ks_c,vis_c,h,adaptive,ct.c_void_p(host.data_ptr()),
            6688,ct.byref(task_count))
    pack_once_us=(time.perf_counter_ns()-pack_start)/1000
    assert rc==0,("kvip_nextgen_pack_device_plan",label,rc)
    n=int(task_count.value)
    flat=[t for q in plan["queues"] for t in q]
    assert n==plan["tasks"]==len(flat)

    raw=host.numpy().tobytes()
    score=struct.unpack_from("<5I",raw,0)
    local=struct.unpack_from("<4I",raw,32)
    global_=struct.unpack_from("<4I",raw,64)
    assert score==(MAGIC,2,h,n,0),(label,"score_control",score)
    assert local==(LOCAL_MAGIC,2,h,n),(label,"local_control",local)
    assert global_==(GLOBAL_MAGIC,2,h,n),(label,"global_control",global_)

    offsets=list(struct.unpack_from("<33I",raw,96))
    expected_offsets=np.cumsum([0]+[len(q) for q in plan["queues"]],
                               dtype=np.uint32).tolist()
    assert offsets==expected_offsets,(label,"queue_offsets",offsets,expected_offsets)
    tasks=list(struct.unpack_from("<%dI"%(4*n),raw,256))
    expected_tasks=[x for task in flat for x in task]
    assert tasks==expected_tasks,(label,"tasks differ from MTP geometry")
    row_offsets=list(struct.unpack_from("<65I",raw,4352))
    row_ids=list(struct.unpack_from("<%dI"%(2*n),raw,4640))
    expected_row_offsets,expected_row_ids=row_table(flat,ks)
    assert row_offsets==expected_row_offsets,(label,"row_offsets")
    assert row_ids==expected_row_ids,(label,"row_ids")

    # Enable the existing Score diagnostic trace for the eager correctness pass.
    # Graph replay disables it later; completion records remain enabled.
    host_view=host.numpy()
    struct.pack_into("<I",host_view,16,1)
    raw=host_view.tobytes()
    device_plan=torch.empty((6688,),dtype=torch.uint8,device=dev)
    digest=hashlib.sha256(raw).hexdigest()
    return device_plan,host,raw,digest,pack_once_us

def enqueue_device_plan(api,host,device_plan,stream,label,n,pack_once_us,
                        raw,digest,async_chain=False):
    """Enqueue H2D after all other device bindings have been prepared."""
    stage=api.kvip_nextgen_stage_device_plan
    stage.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_uint32,ct.c_void_p]
    stage.restype=ct.c_uint32
    h2d_start=time.perf_counter_ns()
    rc=stage(ct.c_void_p(host.data_ptr()),ct.c_void_p(device_plan.data_ptr()),
             6688,ct.c_void_p(stream.npu_stream))
    assert rc==0,("kvip_nextgen_stage_device_plan",label,rc)
    h2d_elapsed_us=(time.perf_counter_ns()-h2d_start)/1000
    if async_chain:
        # No Host synchronize here. The caller queues reset + Score/Local/Global
        # on this same stream and retains the pinned host image until final sync.
        print("V3B_DEVICE_PLAN_H2D_ENQUEUED",label,json.dumps({
            "tasks":n,"bytes":6688,"pack_once_us":pack_once_us,
            "h2d_submit_us":h2d_elapsed_us,"sha256":digest
        }),flush=True)
    else:
        stream.synchronize()
        copied=device_plan.cpu().numpy().tobytes()
        assert copied==raw,(label,"H2D DevicePlan image mismatch")
        print("V3B_DEVICE_PLAN_H2D_PASS",label,json.dumps({
            "tasks":n,"bytes":6688,"pack_once_us":pack_once_us,
            "h2d_submit_sync_once_us":h2d_elapsed_us,"sha256":digest
        }),flush=True)
    return h2d_elapsed_us

def host_oracle():
    # Short, empty, tie, adversarial forbidden suffix, nonaligned boundary.
    row=np.full(8192,0x8100,dtype=np.uint16)
    row[100:400]=0x8200;row[8065:]=0xff00
    assert reference(row,0,0).size==0
    assert np.array_equal(reference(row,128,129),[128])
    want=reference(row,0,8065)
    assert len(want)==K and np.max(want)<8065
    assert np.any(reference(row,0,8192)>=8065)
    for parts in ([(0,8192)],[(0,1024),(1024,4096),(4096,8192)],[(0,4096),(4096,8064),(8064,8192)]):
        ids=np.concatenate([reference(row,lo,min(hi,8065)) for lo,hi in parts])
        # Original position ascending for deterministic cutoff ties.
        order=np.lexsort((ids,-row[ids].astype(np.int32)))
        assert np.array_equal(np.sort(ids[order[:K]]),np.sort(want))
    print("V3B_CPU_ORACLE_PASS",flush=True)

def device_run(a,h,ks,aq,vis,plans):
    import torch, torch_npu, acl
    physical=int(os.environ["ASCEND_RT_VISIBLE_DEVICES"])
    assert physical in (0,6,7) and torch.npu.device_count()==1
    libacl=ct.CDLL(str(a.cann/"lib64/libascendcl.so"))
    mapping=libacl.aclrtGetPhyDevIdByLogicDevId
    mapping.argtypes=[ct.c_int32,ct.POINTER(ct.c_int32)]
    mapping.restype=ct.c_int
    mapped=ct.c_int32(-1)
    assert mapping(0,ct.byref(mapped))==0 and mapped.value==physical
    torch.npu.set_device(0)
    props=torch.npu.get_device_properties(0)
    assert props.cube_core_num==32 and props.vector_core_num==64 and acl.get_soc_name()=="Ascend950DT_9582"
    dev=torch.device("npu:0");stream=torch.npu.current_stream(dev)
    inputs,expected=fixture(torch,np,dev,h,ks)
    for b in range(B):
        for g in range(2):
            end=(max(vis[b][2*g:2*g+2])+TILE-1)//TILE*TILE
            expected[b,2*g:2*g+2,end:]=SENTINEL
    refs=[reference(expected[b,q],0,vis[b][q]) for b in range(B) for q in range(Q)]
    libs=[];fns=[];api=None
    if a.unified_library:
        lib=ct.CDLL(str(a.unified_library.resolve()))
        api=lib
        for sym in ("kvip_nextgen_score_queue","kvip_nextgen_local_topk","kvip_nextgen_global_topk"):
            fn=getattr(lib,sym)
            fn.argtypes=[ct.c_void_p,ct.c_void_p];fn.restype=ct.c_uint32
            fns.append(fn)
        libs.append(lib)
    else:
        for path,sym in ((a.library,"v9_b16_score_clip"),(a.local,"v9_b16_local_topk"),(a.merge,"v9_b16_global_topk")):
            lib=ct.CDLL(str(path.resolve()));fn=getattr(lib,sym)
            fn.argtypes=[ct.c_void_p,ct.c_void_p];fn.restype=ct.c_uint32
            libs.append(lib);fns.append(fn)
    graphs={};states={};samples={};order_exact={}
    def launch(st,s,ops):
        for i in ops:
            rc=fns[i](ct.c_void_p(st["binds"][i].data_ptr()),ct.c_void_p(s.npu_stream))
            if rc:raise RuntimeError(f"stage={i} launch rc={rc}")
    def reset(st):
        for key in ("out","cs","ci","final"):st[key].fill_(0xa5)
        st["status"].zero_()
        for completion in st["completion"]:
            completion.zero_()
            completion[:,0]=st["epoch"]
    def verify_completion(st,index):
        raw=st["completion"][index].cpu().numpy()
        epoch=st["epoch"]
        assert epoch != 0
        assert np.all(raw[:,0]==epoch),("expected epoch",index,raw[:,0],epoch)
        assert np.all(raw[:,1]==epoch),("published epoch",index,raw[:,1],epoch)
        assert np.all(np.isin(raw[:,2],[1,2])),("completion code",index,raw[:,2])
        assert np.all(raw[:,5]==0),("completion error",index,raw[:,5])
        assert np.all(raw[:,6:]==0),("completion reserved",index)
        expected=np.asarray(st["expected_status"][index],dtype=np.uint32)
        assert expected.shape==(B*Q,3)
        assert np.array_equal(raw[:,2:5],expected),(
            "completion payload",index,
            raw[:,2:5].tolist(),expected.tolist())
    def verify_completions(st,ops):
        for index in ops: verify_completion(st,index)
    def guarded(st,key,dtype,shape):
        raw=st[key].cpu().numpy()
        assert np.all(raw[:GUARD]==0xa5) and np.all(raw[-GUARD:]==0xa5),f"{key} guard overwrite"
        return raw[GUARD:-GUARD].view(dtype).reshape(shape)
    def verify(st,trace,label):
        raw=st["out"].cpu().numpy()
        assert np.all(raw[:GUARD]==0xa5) and np.all(raw[-GUARD:]==0xa5),"guard overwrite"
        got=raw[GUARD:-GUARD].view(np.uint16).reshape(B,Q,h)
        for b in range(B):
            for q in range(Q):
                bad=np.flatnonzero(got[b,q]!=expected[b,q])
                if bad.size:
                    i=int(bad[0])
                    raise AssertionError(f"{label} score mismatch b={b} q={q} k={i} got={got[b,q,i]:#x} want={expected[b,q,i]:#x} row_errors={len(bad)}")
        assert bool(torch.all(inputs[8]==-1).item()),"dummy topk overwritten"
        stat=st["status"].cpu().numpy()
        if trace:
            for c,(n,t) in enumerate(plans[label]["active"]):
                want=[1 if n else 2,n,t]
                assert stat[2*c,:3].tolist()==want and stat[2*c+1,:3].tolist()==want,(c,stat[2*c:2*c+2,:3],want)
        else:assert not stat.any(),"trace unexpectedly written"
    def verify_local_candidates(st,label):
        flat=st["flat"];n=len(flat)
        cs=guarded(st,"cs",np.uint16,(n,2,K))
        ci=guarded(st,"ci",np.uint32,(n,2,K))
        local_order=True
        for i,(b,g,lo,hi) in enumerate(flat):
            for lane in range(2):
                q=2*g+lane
                want=reference(expected[b,q],lo*TILE,min(hi*TILE,vis[b][q]))
                count=len(want);got=ci[i,lane,:count].astype(np.int64)
                assert np.array_equal(np.sort(got),np.sort(want)),f"{label} local membership task={i} lane={lane}"
                local_order &= bool(np.array_equal(got,want))
                assert np.array_equal(cs[i,lane,:count],expected[b,q,got]),"candidate pair mismatch"
                assert np.all(cs[i,lane,count:]==0xffff) and np.all(ci[i,lane,count:]==0xffffffff),"candidate padding"
        order_exact[label+"_local"]={"local_order":local_order}
        print("V3B_LOCAL_ORACLE_PASS",label,
              json.dumps({"membership":True,"rank_order_exact":local_order}),flush=True)

    def verify_topk(st,label,merged=True):
        flat=st["flat"];n=len(flat)
        cs=guarded(st,"cs",np.uint16,(n,2,K))
        ci=guarded(st,"ci",np.uint32,(n,2,K))
        local_order=True
        for i,(b,g,lo,hi) in enumerate(flat):
            for lane in range(2):
                q=2*g+lane
                want=reference(expected[b,q],lo*TILE,min(hi*TILE,vis[b][q]))
                count=len(want);got=ci[i,lane,:count].astype(np.int64)
                assert np.array_equal(np.sort(got),np.sort(want)),f"{label} local membership task={i} lane={lane}"
                local_order &= bool(np.array_equal(got,want))
                assert np.array_equal(cs[i,lane,:count],expected[b,q,got]),"candidate pair mismatch"
                assert np.all(cs[i,lane,count:]==0xffff) and np.all(ci[i,lane,count:]==0xffffffff),"candidate padding"
        if merged:
            final=guarded(st,"final",np.uint32,(B*Q,K))
        else:
            assert label=="count" and n==32
            final=ci.reshape(B*Q,K)
        final_order=True
        for row,want in enumerate(refs):
            if not len(want):
                assert np.all(final[row]==0xffffffff),f"invalid query row {row}"
            else:
                assert len(want)==K
                got=final[row].astype(np.int64)
                assert np.array_equal(np.sort(got),np.sort(want)),f"{label} final membership row={row}"
                final_order &= bool(np.array_equal(got,want))
        key=label+("_merge" if merged else "_direct")
        pair=dict(local_order=local_order,final_order=final_order)
        prev=order_exact.get(key,dict(local_order=True,final_order=True))
        order_exact[key]={k:prev[k] and pair[k] for k in pair}
    try:
        for label,plan in plans.items():
            queues=plan["queues"];flat=[t for q in queues for t in q]
            n=len(flat)
            status=torch.zeros((64,16),dtype=torch.int32,device=dev)
            score_completion=torch.zeros((64,16),dtype=torch.int32,device=dev)
            local_completion=torch.zeros((64,16),dtype=torch.int32,device=dev)
            global_completion=torch.zeros((64,16),dtype=torch.int32,device=dev)
            visible=torch.tensor(vis,dtype=torch.int32,device=dev)
            out=torch.empty(B*Q*h*2+2*GUARD,dtype=torch.uint8,device=dev)
            def buffer(size):return torch.empty(size+2*GUARD,dtype=torch.uint8,device=dev)
            cs,ci,final=buffer(n*2*K*2),buffer(n*2*K*4),buffer(B*Q*K*4)
            ro,ri=row_table(flat,ks)
            expected_status = (
                [(1 if active else 2,active,tiles)
                 for active,tiles in plan["active"] for _ in range(2)],
                [],
                [(2 if vis[row//Q][row%Q]==0 else 1,
                  ro[row+1]-ro[row],
                  (vis[row//Q][row%Q]+TILE-1)//TILE)
                 for row in range(B*Q)]
            )
            local_expected=[]
            for queue in queues:
                for sub in range(2):
                    tiles=0
                    for b,g,lo,hi in queue:
                        end=min(hi*TILE,vis[b][2*g+sub])
                        if end>lo*TILE:
                            tiles+=(end+TILE-1)//TILE-lo
                    local_expected.append((1 if tiles else 2,len(queue),tiles))
            expected_status=(expected_status[0],local_expected,expected_status[2])
            assert all(len(x)==B*Q for x in expected_status)

            plan_dev=None;host_plan=None;plan_raw=None;plan_sha256=None;ctrl=None
            plan_pack_once_us=None;plan_h2d_elapsed_us=None
            if a.device_plan:
                (plan_dev,host_plan,plan_raw,plan_sha256,
                 plan_pack_once_us)=prepare_device_plan(
                    api,torch,dev,label,plan,h,ks,vis)
                base=plan_dev.data_ptr()
                offsets_ptr=base+96
                tasks_ptr=base+256
                score_ctrl_ptr=base
                local_ctrl_ptr=base+32
                global_ctrl_ptr=base+64
                row_offsets_ptr=base+4352
                row_ids_ptr=base+4640
                keep=(plan_dev,host_plan,visible)
            else:
                offs=torch.tensor(np.cumsum([0]+[len(q) for q in queues],dtype=np.int32),device=dev)
                tasks=torch.tensor(flat,dtype=torch.int32,device=dev)
                ctrl=torch.tensor([MAGIC,2,h,n,1],dtype=torch.int32,device=dev)
                lc=torch.tensor([LOCAL_MAGIC,2,h,n],dtype=torch.int32,device=dev)
                gc=torch.tensor([GLOBAL_MAGIC,2,h,n],dtype=torch.int32,device=dev)
                row_off=torch.tensor(ro,dtype=torch.int32,device=dev)
                row_ids=torch.tensor(ri,dtype=torch.int32,device=dev)
                offsets_ptr=offs.data_ptr()
                tasks_ptr=tasks.data_ptr()
                score_ctrl_ptr=ctrl.data_ptr()
                local_ctrl_ptr=lc.data_ptr()
                global_ctrl_ptr=gc.data_ptr()
                row_offsets_ptr=row_off.data_ptr()
                row_ids_ptr=row_ids.data_ptr()
                keep=(offs,tasks,visible,lc,gc,row_off,row_ids)

            ptrs=[x.data_ptr() for x in inputs]+[
                out.data_ptr()+GUARD,offsets_ptr,tasks_ptr,score_ctrl_ptr,
                status.data_ptr(),visible.data_ptr(),score_completion.data_ptr()]
            assert len(ptrs)==16
            if a.device_plan:
                assert offsets_ptr==base+96 and tasks_ptr==base+256
                assert score_ctrl_ptr==base and local_ctrl_ptr==base+32
                assert global_ctrl_ptr==base+64
                assert row_offsets_ptr==base+4352 and row_ids_ptr==base+4640
                print("V3B_DEVICE_PLAN_BINDING_PASS",label,
                      "score=0,local=32,global=64,offsets=96,tasks=256,row_offsets=4352,row_ids=4640",
                      flush=True)
            binding=torch.tensor(ptrs,dtype=torch.uint64,device=dev)
            lb_ptrs=[
                out.data_ptr()+GUARD,offsets_ptr,tasks_ptr,local_ctrl_ptr,
                cs.data_ptr()+GUARD,ci.data_ptr()+GUARD,inputs[6].data_ptr(),
                visible.data_ptr(),local_completion.data_ptr()
            ]
            gb_ptrs=[
                cs.data_ptr()+GUARD,ci.data_ptr()+GUARD,tasks_ptr,
                row_offsets_ptr,row_ids_ptr,global_ctrl_ptr,inputs[6].data_ptr(),
                final.data_ptr()+GUARD,visible.data_ptr(),global_completion.data_ptr()
            ]
            assert ptrs[9]==lb_ptrs[0],"Score output must alias Local input"
            assert lb_ptrs[4]==gb_ptrs[0],"Local score output must alias Global input"
            assert lb_ptrs[5]==gb_ptrs[1],"Local index output must alias Global input"
            assert ptrs[15]==score_completion.data_ptr(),"Score completion pointer mismatch"
            assert lb_ptrs[8]==local_completion.data_ptr(),"Local completion pointer mismatch"
            assert gb_ptrs[9]==global_completion.data_ptr(),"Global completion pointer mismatch"
            completion_ptrs=[score_completion.data_ptr(),local_completion.data_ptr(),
                             global_completion.data_ptr()]
            assert len(set(completion_ptrs))==3,"StageStatus buffers must be independent"
            assert all(ptr%64==0 for ptr in completion_ptrs),(
                "StageStatus buffers must be 64-byte aligned",completion_ptrs)
            lb=torch.tensor(lb_ptrs,dtype=torch.uint64,device=dev)
            gb=torch.tensor(gb_ptrs,dtype=torch.uint64,device=dev)
            epoch=((os.getpid() & 0x7fffffff)+len(states)+1) & 0x7fffffff
            if epoch==0:epoch=1
            st=dict(out=out,status=status,ctrl=ctrl,plan_dev=plan_dev,
                    plan_raw=plan_raw,plan_sha256=plan_sha256,
                    plan_pack_once_us=plan_pack_once_us,
                    plan_h2d_elapsed_us=None,
                    cs=cs,ci=ci,final=final,flat=flat,
                    completion=(score_completion,local_completion,global_completion),
                    expected_status=expected_status,epoch=epoch,
                    binds=(binding,lb,gb),keep=keep)
            # Finish all allocations, bindings and output initialization before
            # H2D. In async-chain mode the stream order is then exactly:
            # DevicePlan H2D -> Score -> Local -> Global.
            reset(st)
            if a.device_plan:
                st["plan_h2d_elapsed_us"]=enqueue_device_plan(
                    api,host_plan,plan_dev,stream,label,n,plan_pack_once_us,
                    plan_raw,plan_sha256,async_chain=a.async_chain)
            states[label]=st
            print("V3B_SCORE_BEGIN",a.case,label,flush=True)
            if a.async_chain:
                # H2D was enqueued by enqueue_device_plan() on this same stream.
                # reset(), Score, Local and Global are now queued behind it.
                # The pinned host_plan remains in st["keep"] until final sync.
                launch(st,stream,(0,1,2))
                stream.synchronize()
                verify(st,True,label)
                verify_completions(st,(0,1,2))
                verify_topk(st,label)
                copied=plan_dev.cpu().numpy().tobytes()
                assert copied==plan_raw,(label,"H2D DevicePlan image mismatch after same-stream chain")
                assert st["plan_h2d_elapsed_us"] is not None
                print("V3B_DEVICE_PLAN_H2D_PASS",label,json.dumps({
                    "tasks":n,"bytes":6688,"pack_once_us":plan_pack_once_us,
                    "h2d_submit_us":st["plan_h2d_elapsed_us"],
                    "verified_after_score_local_global":True,
                    "sha256":plan_sha256
                }),flush=True)
                print("V3B_SCORE_PASS",a.case,label,flush=True)
                print("V3B_EAGER_TOPK_PASS",a.case,label,flush=True)
                print("V3B_ASYNC_CHAIN_PASS",label,json.dumps({
                    "same_stream":True,"host_sync_count_between_h2d_and_global":0,
                    "chain_sync_count":1,"tasks":n
                }),flush=True)
            else:
                stream.synchronize()
                launch(st,stream,(0,));stream.synchronize();verify(st,True,label);verify_completion(st,0)
                print("V3B_SCORE_PASS",a.case,label,flush=True)
                launch(st,stream,(1,));stream.synchronize();verify_completion(st,1)
                verify_local_candidates(st,label)
                launch(st,stream,(2,));stream.synchronize();verify_completion(st,2);verify_topk(st,label)
                print("V3B_EAGER_TOPK_PASS",a.case,label,flush=True)
            if a.device_plan:
                plan_dev[16:20].zero_()
            else:
                ctrl[4]=0
            stream.synchronize()
            if a.correctness_only:
                print("V3B_P0C1_POLICY_PASS",a.case,label,
                      json.dumps({"epoch":epoch,"score_status_records":64,
                                  "local_status_records":64,"global_status_records":64,
                                  "separate_stage_status_buffers":True,
                                  "score_oracle":True,"local_oracle":True,
                                  "global_membership_oracle":True}),flush=True)
                continue
            scopes={"score":(0,),"three_stage":(0,1,2)}
            if label=="count":scopes["direct"]=(0,1)
            for scope,ops in scopes.items():
                reset(st);stream.synchronize()
                cap=torch.npu.Stream(device=dev);graph=torch.npu.NPUGraph();cap.wait_stream(stream)
                with torch.npu.graph(graph,stream=cap):launch(st,cap,ops)
                cap.synchronize();graphs[(label,scope)]=(graph,cap)
                for _ in range(3):
                    reset(st);stream.synchronize();graph.replay();stream.synchronize();verify(st,False,label)
                    verify_completions(st,ops)
                    if scope!="score":verify_topk(st,label,scope=="three_stage")
                samples[(label,scope)]=[]
                print("V3B_GRAPH_PASS",a.case,label,scope,flush=True)
        # Equal samples, rotating policy order. No diagnostic reads inside timed region.
        if graphs:
            keys=list(graphs)
            for i in range(60):
                order=keys[i%len(keys):]+keys[:i%len(keys)]
                if i%2:order.reverse()
                for key in order:
                    graph,_=graphs[key]
                    start,end=[torch.npu.Event(enable_timing=True) for _ in range(2)]
                    start.record(stream);graph.replay();end.record(stream);end.synchronize()
                    if i>=10:samples[key].append(start.elapsed_time(end)*1000)
            for (label,scope),(graph,cap) in graphs.items():
                st=states[label];reset(st);stream.synchronize();graph.replay();stream.synchronize()
                verify(st,False,label)
                verify_completions(st,{"score":(0,),"direct":(0,1),"three_stage":(0,1,2)}[scope])
                if scope!="score":verify_topk(st,label,scope=="three_stage")
    finally:
        for graph,cap in graphs.values():graph.reset()
    if a.correctness_only:
        result=dict(status="PASS",case=a.case,physical_npu=physical,history=h,
                    actual_k=ks,actual_q=aq,visibility=vis,
                    scope="P0-C1 strict host-gated Score -> Local TopK -> Global TopK; no Finalize, Fetch, WQE, Resolver, CQ or performance profiling",
                    device_plan_staged=bool(a.device_plan),
                    library_sha256={"unified":hashlib.sha256(a.unified_library.read_bytes()).hexdigest()},
                    order_exact=order_exact,policies={})
        for label,plan in plans.items():
            result["policies"][label]=dict(
                **plan,stage_status_records=64,
                stage_status_payload_verified=True,
                separate_stage_status_buffers=True,
                score_exact=True,local_exact_membership=True,
                global_exact_membership=True,
                rank_order_exact=order_exact.get(label+"_merge",{}),
                device_plan_sha256=states[label]["plan_sha256"],
                device_plan_pack_once_us=states[label]["plan_pack_once_us"])
        a.output.parent.mkdir(parents=True,exist_ok=True)
        a.output.write_text(json.dumps(result,indent=2)+"\n")
        print("V3B_P0C1_CORRECTNESS_PASS",a.case,
              json.dumps({"policies":list(plans),"order_exact":order_exact}),flush=True)
        return
    result=dict(status="PASS",case=a.case,physical_npu=physical,history=h,actual_k=ks,actual_q=aq,
                visibility=vis,
                scope=("DevicePlan Pack + H2D + Score/Local/Global; planner/upload excluded from Kernel P50; Fetch excluded"
                       if a.device_plan else
                       "Score/Local/Global only; same clipping; Count direct separately; planner/upload/Fetch excluded"),
                device_plan_staged=bool(a.device_plan),
                library_sha256=({"unified":hashlib.sha256(a.unified_library.read_bytes()).hexdigest()}
                    if a.unified_library else
                    {k:hashlib.sha256(path.read_bytes()).hexdigest() for k,path in (("score",a.library),("local",a.local),("global",a.merge))}),
                order_exact=order_exact,policies={})
    for label,plan in plans.items():
        result["policies"][label]=dict(**plan,eager_exact_membership=True,graph_exact_replays=3,timing={})
        if a.device_plan:
            result["policies"][label]["device_plan_sha256"]=states[label]["plan_sha256"]
            result["policies"][label]["device_plan_pack_once_us"]=states[label]["plan_pack_once_us"]
            if a.async_chain:
                result["policies"][label]["device_plan_h2d_submit_us"]=states[label]["plan_h2d_elapsed_us"]
                result["policies"][label]["same_stream_async_chain_pass"]=True
            else:
                result["policies"][label]["device_plan_h2d_submit_sync_once_us"]=states[label]["plan_h2d_elapsed_us"]
    for (label,scope),v in samples.items():
        assert len(v)==50 and np.isfinite(v).all() and min(v)>0
        result["policies"][label]["timing"][scope]=dict(raw_us=v,p50_us=float(np.median(v)),p95_us=float(np.percentile(v,95)),p99_us=float(np.percentile(v,99)))
    a.output.write_text(json.dumps(result,indent=2)+"\n")
    print("V3B_CASE_PASS",a.case,json.dumps(dict(order_exact=order_exact,p50_us={k:{s:t["p50_us"] for s,t in v["timing"].items()} for k,v in result["policies"].items()})),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=("host","device"),required=True)
    p.add_argument("--planner",type=Path,required=True)
    p.add_argument("--library",type=Path)
    p.add_argument("--local",type=Path)
    p.add_argument("--merge",type=Path)
    p.add_argument("--unified-library",type=Path)
    p.add_argument("--cann",type=Path)
    p.add_argument("--case",choices=CASES)
    p.add_argument("--output",type=Path)
    p.add_argument("--matrix-out",type=Path)
    p.add_argument("--device-plan",action="store_true",
                   help="Pack and H2D DevicePlan, then bind Score/Local/Global directly to it")
    p.add_argument("--async-chain",action="store_true",
                   help="Enqueue H2D and Score/Local/Global on one stream; synchronize once after Global")
    p.add_argument("--correctness-only",action="store_true",
                   help="Run strict per-stage Host gates and CPU oracles; skip Graph capture and timing")
    a=p.parse_args();assert __debug__
    assert not a.async_chain or a.device_plan,"--async-chain requires --device-plan"
    if a.correctness_only:
        assert a.mode=="device" and a.device_plan and a.unified_library
        assert not a.async_chain,"P0-C1 correctness mode requires a Host gate between every stage"
    if a.mode=="host":
        for name in CASES:geometry(name,a.planner)
        host_oracle()
        print("V3B_HOST_PLAN_PASS",flush=True)
    else:
        assert a.cann
        if a.unified_library:
            assert a.unified_library.is_file()
        else:
            assert not a.device_plan, "--device-plan requires --unified-library"
            assert all(x and x.is_file() for x in (a.library,a.local,a.merge))
        if a.matrix_out is None:
            assert a.case and a.output
            device_run(a,*geometry(a.case,a.planner))
            return
        assert a.case is None and a.output is None and a.matrix_out.is_dir()
        import gc
        from nextgen_v3b_resource_gate import wait_gate
        physical=int(os.environ["ASCEND_RT_VISIBLE_DEVICES"])
        print("V3B_SINGLE_WORKER_BEGIN",os.getpid(),"physical",physical,flush=True)
        for index,case in enumerate(CASES):
            if index:
                # Previous device_run returned after graph.reset(); release
                # unreachable graph/tensor owners before the next fixture.
                import torch
                torch.npu.synchronize()
                gc.collect()
                torch.npu.empty_cache()
                torch.npu.synchronize()
                wait_gate(physical,a.matrix_out/(case+"-npu-before.log"),own_pid=os.getpid())
            a.case=case;a.output=a.matrix_out/(case+".json")
            print("V3B_WORKER_CASE_BEGIN",case,"pid",os.getpid(),flush=True)
            device_run(a,*geometry(case,a.planner))
        print("V3B_SINGLE_WORKER_PASS",os.getpid(),flush=True)
if __name__=="__main__":main()
