#include "../lightning_indexer.cpp"
extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    run_model(args);
}
