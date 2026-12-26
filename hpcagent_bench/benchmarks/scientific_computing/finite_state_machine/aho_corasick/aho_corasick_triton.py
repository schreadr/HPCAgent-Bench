from hpcagent_bench.support.helpers.triton_utilities import FSM_EMIT_WEIGHT, fsm_run, fsm_table


def aho_corasick(delta, accept, text, matches, N):
    """Chunked parallel scan of the dense automaton; overwrites the total match count."""
    matches.zero_()
    fsm_run(fsm_table(delta), text, int(N), 0, matches, FSM_EMIT_WEIGHT, emit=accept)
