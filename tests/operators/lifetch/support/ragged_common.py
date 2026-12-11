# SPDX-License-Identifier: Apache-2.0
"""Stable owner/page identity shared by the strong serial and fused arms."""
import numpy as np
from ragged_inputs.case_input import kv_payload, packed_key_pages

PAGE = 128
TOKEN_BYTES = 656


def page_layout(rows):
    count = sum(len(row['page_table']) for row in rows)
    row_of = np.full(count, -1, dtype=np.int32)
    offset = np.empty(count, dtype=np.int32)
    for index, row in enumerate(rows):
        pages = row['page_table']
        if np.any(pages < 0) or np.any(pages >= count) or np.any(row_of[pages] != -1):
            raise ValueError('Invalid physical page allocation')
        row_of[pages] = index
        offset[pages] = np.arange(len(pages), dtype=np.int32)*PAGE
    if np.any(row_of < 0):
        raise ValueError('Incomplete physical page allocation')
    return row_of, offset


def score_inputs(torch, device, rows, history):
    row_of, _ = page_layout(rows)
    lengths = np.array([r['length'] for r in rows], dtype=np.int32)
    if history % PAGE or max(lengths) > history:
        raise ValueError('Invalid graph length cap')
    batch = len(rows)
    table = np.zeros((batch, history // PAGE), dtype=np.int32)
    keys = np.zeros((len(row_of), PAGE, 1, 128), dtype=np.uint8)
    for i, row in enumerate(rows):
        pages = row['page_table']
        keys[pages] = packed_key_pages(row)
        table[i, :len(pages)] = pages
    queries = np.zeros((batch, 4, 32, 128), dtype=np.uint8)
    for q in range(4):
        queries[:, q, :, q] = 0x38  # FP8_E4M3FN(1)
    def upload(values):
        return torch.from_numpy(values).to(device)
    return (upload(queries).view(torch.float8_e4m3fn), upload(keys).view(torch.float8_e4m3fn),
            torch.full((batch,4,32),1/32,device=device,dtype=torch.bfloat16),
            torch.ones((batch,4,32),device=device,dtype=torch.float32),
            torch.ones((len(keys),PAGE,1),device=device,dtype=torch.float32),
            torch.full((batch,),4,device=device,dtype=torch.int32), upload(lengths), upload(table))


def page_bytes(rows, ids, row_of, offset):
    ids = np.asarray(ids, dtype=np.int32)
    tile = np.arange(PAGE, dtype=np.int32)
    chunk = np.zeros((len(ids),PAGE,TOKEN_BYTES), dtype=np.uint8)
    for index in np.unique(row_of[ids]):
        positions = np.flatnonzero(row_of[ids] == index)
        tokens = offset[ids[positions],None] + tile
        valid = tokens < rows[index]['length']
        packed = np.zeros((len(positions),PAGE,TOKEN_BYTES),dtype=np.uint8)
        packed[valid] = kv_payload(rows[index]['source_id'], tokens[valid])
        chunk[positions] = packed
    return chunk


def register_pages(torch, runtime, stream, device, rows, server):
    from execution import upload_kv_pages
    row_of, offset = page_layout(rows)
    pages = len(row_of)
    block_bytes = PAGE*TOKEN_BYTES
    runtime.link_to(server)
    runtime.initialize((pages+2)*block_bytes, block_bytes)
    def source(keys):
        chunk = page_bytes(rows, keys, row_of, offset)
        return torch.from_numpy(chunk).to(device), [i*block_bytes for i in range(len(keys))]
    upload_kv_pages(runtime, stream, pages, block_bytes, source)
    table = runtime.prepare_access_table(list(range(pages)))
    return table, runtime.access_table_view(table, device="npu")
