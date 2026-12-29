// quantize IN OUT: writes a Q4_K_M copy, the format used for the real model.
#include "llama.h"

int main(int argc, char ** argv) {
    if (argc != 3) return 2;
    llama_backend_init();
    auto params  = llama_model_quantize_default_params();
    params.ftype = LLAMA_FTYPE_MOSTLY_Q4_K_M;
    return llama_model_quantize(argv[1], argv[2], &params) == 0 ? 0 : 1;
}
