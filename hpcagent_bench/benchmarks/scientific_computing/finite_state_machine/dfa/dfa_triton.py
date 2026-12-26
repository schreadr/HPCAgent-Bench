from hpcagent_bench.support.helpers.triton_utilities import FSM_EMIT_STATE, fsm_run, fsm_table


def kernel(trans, symbols, counts, N):
    """Chunked parallel scan from state zero; adds every state visit to counts in place."""
    fsm_run(fsm_table(trans), symbols, int(N), 0, counts, FSM_EMIT_STATE, nvalid=trans.shape[0])
