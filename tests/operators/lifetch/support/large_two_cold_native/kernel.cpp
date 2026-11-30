// Keep all experiment symbols separate from the already loaded standard kernels.
#if defined(KVIP_EXPERIMENT_SPLIT_ROLE)
#include "indexer_large_dualrole.cpp"
#if defined(__CCE_AICORE__) && KVIP_BS32_SCORE_WINDOW_ROLES != 1
#error "Split-role device implementation is required"
#endif
#elif defined(KVIP_TEST_WINDOW_RANK1)
#if KVIP_LARGE_MATRIX_LI && KVIP_TEST_SIBLING_TRACE
#define QLIKernel MatrixLITraceKernel
#define v9_li_large_hot v9_li_matrix_trace_unused_hot
#define v9_li_large_threshold_cold v9_li_large_matrix_trace
#elif KVIP_LARGE_MATRIX_LI
#define QLIKernel MatrixLIKernel
#define v9_li_large_hot v9_li_matrix_unused_hot
#define v9_li_large_threshold_cold v9_li_large_matrix
#elif KVIP_BS32_STREAM_RANK && KVIP_TEST_SIBLING_TRACE
#define QLIKernel StreamRankTraceQLIKernel
#define v9_li_large_hot v9_li_bs32_stream_trace_unused_hot
#define v9_li_large_threshold_cold v9_li_large_bs32_stream_rank_trace
#elif KVIP_BS32_STREAM_RANK
#define QLIKernel StreamRankQLIKernel
#define v9_li_large_hot v9_li_bs32_stream_unused_hot
#define v9_li_large_threshold_cold v9_li_large_bs32_stream_rank
#elif KVIP_EXPERIMENT_BS20_ROLL && KVIP_TEST_SIBLING_TRACE
#define QLIKernel Rolling20TraceQLIKernel
#define v9_li_large_hot v9_li_rolling20_trace_unused_hot
#define v9_li_large_threshold_cold v9_li_large_rolling20_trace
#elif KVIP_EXPERIMENT_BS20_ROLL
#define QLIKernel Rolling20QLIKernel
#define v9_li_large_hot v9_li_rolling20_unused_hot
#define v9_li_large_threshold_cold v9_li_large_rolling20
#elif KVIP_TEST_SIBLING_TRACE
#define QLIKernel FixedRankTraceQLIKernel
#define v9_li_large_hot v9_li_four_ranks_trace_unused_hot
#define v9_li_large_threshold_cold v9_li_large_four_ranks_trace
#else
#define QLIKernel FixedRankQLIKernel
#define v9_li_large_hot v9_li_four_ranks_unused_hot
#define v9_li_large_threshold_cold v9_li_large_four_ranks
#endif
#include "indexer_large.cpp"
#else
#define KVIP_EXPERIMENT_TWO_COLD 1
#if KVIP_TEST_SIBLING_TRACE
#define QLIKernel TwoColdTraceQLIKernel
#define v9_li_large_hot v9_li_two_cold_trace_unused_hot
#define v9_li_large_threshold_cold v9_li_large_two_cold_trace
#else
#define QLIKernel TwoColdQLIKernel
#define v9_li_large_hot v9_li_two_cold_unused_hot
#define v9_li_large_threshold_cold v9_li_large_two_cold
#endif
#include "indexer_large.cpp"
#endif
