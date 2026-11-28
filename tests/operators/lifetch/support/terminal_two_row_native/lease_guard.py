"""Pre-capture bounds and alias checks for isolated four-Q tail trials."""
import ctypes
import struct
import weakref
from math import ceil, isfinite

def disjoint(spans):
    prev_end=0
    for start,size,name in sorted(spans):
        if not start or not size or start<prev_end or start+size >= 1<<64:
            raise ValueError(f"Invalid or aliased terminal span {name}")
        prev_end=start+size

def check_lease(entities,args,required_rows,status_bytes,batch=32):
    count=batch*5
    if status_bytes < 64 or required_rows<1:
        raise ValueError("Missing queue or row bounds")
    if batch not in (20,24,28,32) or len(entities)!=count*192 or len(args)!=count*112:
        raise ValueError(f"Expected a BS{batch} lease with {count} live views")
    extents=[]; common=None; sources=set()
    for i in range(count):
        arg=struct.unpack_from("<10Q8I",args,112*i)
        e=entities[192*i:192*(i+1)]
        sq,sqd=struct.unpack_from("<QQ",e,56)
        depth=struct.unpack_from("<I",e,76)[0]
        stride=struct.unpack_from("<I",e,84)[0]
        cq,cqd=struct.unpack_from("<QQ",e,104)
        cdepth,cstride=struct.unpack_from("<II",e,124)
        remote,remote_size=struct.unpack_from("<QQ",e,8)
        sources.add((remote,remote_size))
        output,capacity=struct.unpack_from("<QQ",e,32)
        if (arg[6]!=output or capacity < required_rows*arg[13] or not arg[13]
            or (common is not None and common!=(output,capacity,arg[13]))
            or depth<2 or depth&(depth-1) or stride!=64 or cdepth<=2 or cstride<4):
            raise ValueError(f"Unusable queue geometry on live view {i}")
        common=(output,capacity,arg[13])
        extents.extend((base,size,f"{i}/{kind}") for base,size,kind in (
            (sq,depth*stride,"SQ"),(sqd,4,"SQ doorbell"),(cq,cdepth*cstride,"CQ"),
            (cqd,4,"CQ doorbell"),(arg[9],64,"cursor"),(arg[7],status_bytes,"status")))
    for remote,remote_size in sources:
        # Conservative numerical check. Repeated read-only source ranges are legal.
        disjoint(extents+[(common[0],common[1],"registered HBM"),(remote,remote_size,"remote source")])

    return extents, common, sources

def span(t,name):
    if not t.is_contiguous():
        raise ValueError(f"Expected contiguous fixed-batch buffer {name}")
    return t.data_ptr(),t.numel()*t.element_size(),name

def checked_workspace(fwd, counter_mhz=None, *, batch=32, validate_only=False):
    """Call once outside graph capture. Workspace and lease must live through graph completion."""
    rot=fwd.rotating;term=fwd.terminal;torch=rot.torch
    count=batch*5
    permitted = (20,24,28,32) if validate_only else (20,32)
    if (batch not in permitted or fwd.batch!=batch or term is None or term.rotating is not rot or
        rot.runtime_shape.finalWorkers!=4 or len(term.queue_views)!=batch*4):
        raise ValueError(f"Expected fixed BS{batch} Q4 direct lease")
    stream=rot.owner.lease.check_stream();stream.synchronize()
    raw=rot.owner.device_args[:count].cpu().contiguous().numpy().tobytes()
    if any(struct.unpack_from("<Q",raw,112*i+64)[0] != term.entity_base+i*192 for i in range(count)):
        raise ValueError("Current lease has unexpected entity addresses")
    copied=term.args.cpu().contiguous().numpy().tobytes()
    if copied!=b"".join(raw[112*i:112*(i+1)] for i in term.queue_views):
        raise ValueError("Terminal binding belongs to a different lease")
    e=torch.empty(count*192,device=rot.device,dtype=torch.uint8)
    snapshot=rot.owner.lease.library.kvip_transport_snapshot
    if snapshot(term.entity_base,e.data_ptr(),e.numel(),stream.npu_stream):
        raise ValueError("Live entity snapshot failed")
    u=fwd.update.bindings.cpu().tolist()
    stride=rot.output_stride if hasattr(rot,"output_stride") else None
    if not isinstance(stride,int) or stride <= 0:
        raise ValueError("Missing verified per-owner output stride")
    output_rows=struct.unpack_from("<I",raw,88)[0]
    if output_rows not in (batch*stride,(batch+1)*stride) or any(
        struct.unpack_from("<I",raw,112*i+88)[0]!=output_rows for i in range(count)):
        raise ValueError(f"Unexpected registered row count for BS{batch}")
    ports,hbm,sources=check_lease(e.cpu().numpy().tobytes(),raw,output_rows,rot.owner.abi_sizes["status"],batch)
    keys,scales,addresses,logical=fwd.update.storage[:4]
    owner_count=output_rows//stride
    if any(t.shape[0]!=owner_count for t in (keys,scales,addresses,logical,rot.hot_valid)):
        raise ValueError("Owner allocation differs between Index, resident bitmap and KV")
    # Partial aliases crossing row boundaries invalidate parking. The two documented exact
    # output aliases are safe only for the identity routes rechecked on each device invocation.
    buffers=[span(v,k) for k,v in (
        ("keys",keys),("scales",scales),("addresses",addresses),("logical map",logical),
        ("owner",fwd.update.storage[4]),("changes",rot.changes),("slots",rot.change_slots),
        ("mapping",rot.mapping),("reserved hot",rot.reserved_hot),("incremental",rot.window_topk_storage),("hot valid",rot.hot_valid),("locations",rot.locations),
        ("selected",rot.arguments[9]),("rows",rot.rows),("journal",rot.mapping_journal),
        ("retirement journal",rot.owners),("private tail status",rot.final_status),("event memory",rot.events),("LRU",rot.lru_slots),("count",rot.change_count),("status",rot.row_status),
        ("output flags",term.flags),("trace",term.times),("capacity",term.capacity),
        ("diagnostic sources",fwd.events_src),("diagnostic slots",fwd.events_dst),("query errors",fwd.query_errors),("Index scratch",fwd.dense_shadow)) if v is not None]
    if u[0:4]!=[x[0] for x in buffers[:4]] or u[19]!=rot.locations.data_ptr():
        raise ValueError("Index binding disagrees with actual buffers")
    for name,value,base in (("public IDs",fwd.update.logical_output,rot.arguments[9]),
                            ("public slots",fwd.update.slot_output,rot.locations)):
        if value.data_ptr()!=base.data_ptr():buffers.append(span(value,name))
    if validate_only:
        if (u[9]!=fwd.update.storage[4].data_ptr() or
            u[22]!=fwd.update.logical_output.data_ptr() or u[23]!=fwd.update.slot_output.data_ptr()):
            raise ValueError("Owner or public output binding differs from validated storage")
        disjoint(ports+buffers+[(hbm[0],hbm[1],"registered HBM")])
        for remote,size in sources:
            disjoint(buffers+[(remote,size,"remote source")])
        return
    work=torch.zeros(128*(1+32*26),device=rot.device,dtype=torch.uint8)
    disjoint(ports+buffers+[span(work,"scheduling mailbox"),(hbm[0],hbm[1],"registered HBM")])
    for remote,size in sources:
        disjoint(buffers+[(remote,size,"remote source"),span(work,"scheduling mailbox")])
    hz=fwd.calibrate_counter_mhz() if counter_mhz is None else counter_mhz
    if not isfinite(hz) or hz<=0:raise ValueError("Invalid device counter calibration")
    return work,ceil(32*hz)

def decode_schedule(words,batch,pairs=()):
    """Follow real physical row IDs. The paired parent's next row came from early admission."""
    if batch!=32 or len(words)!=4 or any(len(row)!=32 for row in words):
        raise ValueError("Invalid terminal schedule geometry")
    meta,order,arrivals,successors=words
    order=order[:batch]
    if meta[0]!=0 or meta[2]!=16 or sorted(order)!=list(range(batch)):
        raise ValueError("Unfinished terminal schedule or invalid order")
    early=dict(pairs)
    if len(early)!=len(pairs) or len(set(early.values()))!=len(pairs):
        raise ValueError("Duplicate early assignment")
    seen=set();teams=[];joins=0
    for root in order[:16]:
        chain=[];row=root
        while row!=batch:
            if not 0<=row<batch or row in seen:
                raise ValueError("Missing or duplicated queue row")
            seen.add(row);chain.append(row)
            if row in early:
                if arrivals[row] or successors[row]:
                    raise ValueError("Early row also took ordinary work")
                row=early[row]
            else:
                if arrivals[row]!=4 or not 1<=successors[row]<=batch+1:
                    raise ValueError("Normal successor was not published by all four arrivals")
                row=successors[row]-1
                joins+=row!=batch
        teams.append(chain)
    if len(seen)!=batch or joins+len(early)!=batch-16 or meta[1]<16+batch:
        raise ValueError("Incomplete four-worker schedule")
    return dict(team_rows=teams,normal_handoffs=joins,early_handoffs=len(early),final_next_rank=meta[1])

def schedule_readback(forward,pairs=()):
    return decode_schedule(forward.terminal.row_schedule.cpu().tolist(),forward.batch,pairs)

class BoundJointTerminal:
    """Explicit test entry for a caller that has already issued LI for this same binding."""
    def __init__(self, forward, library, counter_mhz=None):
        self.fwd=weakref.proxy(forward)
        self.workspace,self.guard_ticks=checked_workspace(forward, counter_mhz)
        self.library=library
        self.function=library.kvip_test_two_rows
        self.function.argtypes=[ctypes.c_uint32,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_uint64]
        self.function.restype=ctypes.c_uint32
        self.pipeline=library.kvip_test_forward_two_rows
        self.pipeline.argtypes=[ctypes.c_void_p]*7+[ctypes.c_uint64]
        self.pipeline.restype=ctypes.c_uint32
        self.library_path=library._name

    def forward(self, launch, hot, bindings, terminal, stream, shape):
        """Record the original hot/LI cold launches, followed by this binding's private two-row tail."""
        return self.pipeline(bindings,terminal,stream,shape,launch,hot,self.workspace.data_ptr(),self.guard_ticks)

    def readback(self):
        """Read after graph completion and the full output checks, once per individual bound state."""
        words=self.workspace.view(self.fwd.torch.int64).reshape(-1,16)[:,0].cpu().tolist()
        if words[0]!=1:
            raise ValueError(f"Two-row kernel did not accept the live owner/output route (mode={words[0]})")
        pairs=[]
        for row in range(32):
            box=words[1+row*26:1+(row+1)*26]
            child=box[24]
            if 1<=child<=32:
                if child==row+1 or any(v!=1 for v in box[4:24]):
                    raise ValueError(f"Incomplete Q1–Q4 handoff from {row} to {child-1}: {box}")
                pairs.append((row,child-1))
        if len({r for pair in pairs for r in pair})!=2*len(pairs):
            raise ValueError("A terminal row was prepared twice")
        return dict(accepted=True,parked_rows=len(pairs),ordered_pairs=pairs,
                    guard_ticks=self.guard_ticks,**schedule_readback(self.fwd,pairs))


    def launch(self):
        stream=self.fwd.rotating.owner.lease.check_stream()
        result=self.function(64,stream.npu_stream,self.fwd.terminal.workspace.data_ptr(),
                             self.workspace.data_ptr(),self.guard_ticks)
        if result:
            raise RuntimeError(f"Experimental terminal launch failed ({result})")
