#!/bin/bash
# trace-based per-window cost: the fusing opt-ins one by one and together
cd "$(dirname "$0")"
./trace_eval.sh t_base
./trace_eval.sh t_qfuse STRATA_QFUSE=1
./trace_eval.sh t_qdedup STRATA_VERIFY_QDEDUP=1
./trace_eval.sh t_lfuse STRATA_LFUSE=1
./trace_eval.sh t_convab STRATA_FUSE_CONVAB=1
./trace_eval.sh t_dfple STRATA_DF_PLE=1
./trace_eval.sh t_all5 STRATA_QFUSE=1 STRATA_VERIFY_QDEDUP=1 STRATA_LFUSE=1 STRATA_FUSE_CONVAB=1 STRATA_DF_PLE=1
./trace_eval.sh t_base2
echo QUEUE5 DONE
