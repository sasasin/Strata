#!/bin/bash
# Which change moves the TERMS=6 logits: the current build with the top-k off / BATCH=1 / BATCH=2 against c128_best_a
cd "$(dirname "$0")"
until grep -q "QUEUE_CTX7 DONE" results_queue_ctx7.txt; do sleep 10; done
PE="--env STRATA_HC_UPMIX=1 --env STRATA_PF_F16=2 --env STRATA_PF_DM16=1 --env STRATA_PA_FAST=1 --env STRATA_HC_INJFUSE=1 --env STRATA_HC_COMBFUSE=1 --env STRATA_PF_GEMM=1 --env STRATA_PF_GEMM_WIDE=2"
python3 -I kl_first.py run c128_t6tb0 --base 128 $PE
python3 -I kl_first.py run c128_t6tb1 --base 128 $PE --env STRATA_TOPK_BATCH=1
python3 -I kl_first.py compare c128_best_a c128_t6tb0 c128_t6tb1 c128_t6tb2
python3 -I kl_first.py compare c128_t6tb0 c128_t6tb1 c128_t6tb2
echo QUEUE_CTX8 DONE
