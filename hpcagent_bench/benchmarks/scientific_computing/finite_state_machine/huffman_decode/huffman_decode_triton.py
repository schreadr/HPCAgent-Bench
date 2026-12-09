import torch

from hpcagent_bench.support.helpers.triton_utilities import FSM_EMIT_TABLE, fsm_run, fsm_table


def huffman_decode(child, bits, counts, N, NI):
    """Chunked parallel scan of the code tree as an automaton; a leaf emits its symbol and returns to the root."""
    NI = int(NI)
    leaf = child >= NI
    table = fsm_table(torch.where(leaf, 0, child))
    emit = torch.where(leaf, child - NI, -1).to(torch.int32).contiguous()
    fsm_run(table, bits, int(N), 0, counts, FSM_EMIT_TABLE, emit=emit, nvalid=NI + 1)
