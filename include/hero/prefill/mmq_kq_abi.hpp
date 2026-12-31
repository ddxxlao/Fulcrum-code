#pragma once

#define HERO_KQ_ABI_VERSION 1

#if defined(_WIN32)
#define HERO_KQ_LIB_NAME "hero_kq.dll"
#else
#define HERO_KQ_LIB_NAME "libhero_kq.so"
#endif

extern "C" {
typedef int (*hero_kq_abi_fn)();
typedef int (*hero_kq_init_fn)(int device);
typedef int (*hero_kq_run_fn)(int device, int ggml_type, const void* mmq_args, void* stream);
}

namespace hero::prefill::mmq::kq {

bool wanted();

bool available();

int run(int ggml_type, const void* mmq_args, void* stream);

int abi_args_size();
}
