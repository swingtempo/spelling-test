// whisper_bridge.c — minimal C shim over the whisper.cpp C API for use from
// Python via ctypes.
//
// Why a shim: whisper_full_with_state() takes `struct whisper_full_params` BY
// VALUE, which is painful (and layout-fragile) to mirror in ctypes. This shim
// hides the structs behind opaque handles. The model is loaded ONCE into a
// context (whisper_init_from_file_with_params); further states (for
// concurrent requests) are created via whisper_init_state():
//
//   void* wb_init(const char* path, int use_gpu, int gpu_device);
//   void* wb_new_state(void* ctx);
//   int   wb_transcribe(void* ctx, void* state, const float* samples, int n,
//                       const char* language, int n_threads, int beam_size);
//   int   wb_n_segments(void* state);
//   const char* wb_segment_text(void* state, int i);
//   int64_t wb_segment_t0(void* state, int i);   // ms
//   int64_t wb_segment_t1(void* state, int i);   // ms
//   const char* wb_system_info(void);
//   void  wb_free_state(void* state);
//   void  wb_free(void* ctx);
//
// Build (see start.sh):
//   g++ -O2 -shared -fPIC -I <whisper.cpp>/include whisper_bridge.c \
//       -o <whisper.cpp>/build/bin/whisper_bridge.so \
//       -L <whisper.cpp>/build/bin -lwhisper -Wl,-rpath,'$ORIGIN'

#include <cstring>

#include "whisper.h"

extern "C" {

void * wb_init(const char * path, int use_gpu, int gpu_device) {
    struct whisper_context_params cp = whisper_context_default_params();
    cp.use_gpu    = (use_gpu != 0);
    cp.gpu_device = gpu_device;
    return whisper_init_from_file_with_params(path, cp);
}

void * wb_new_state(void * ctx) {
    return whisper_init_state((struct whisper_context *)ctx);
}

// Runs one full transcription on the given state.
// language: e.g. "en", or ""/NULL for auto-detect. beam_size <= 0 -> greedy.
int wb_transcribe(void * ctx, void * state, const float * samples, int n,
                  const char * language, int n_threads, int beam_size) {
    if (!ctx || !state || !samples || n <= 0) return -1;

    const int beam = (beam_size > 0) ? beam_size : 5;
    struct whisper_full_params p =
        whisper_full_default_params(WHISPER_SAMPLING_BEAM_SEARCH);
    p.n_threads      = (n_threads > 0) ? n_threads : 1;
    p.beam_search.beam_size = beam;
    p.suppress_blank = (beam == 0);
    p.language       = (language && language[0]) ? language : "en";
    p.no_timestamps  = true;

    return whisper_full_with_state((struct whisper_context *)ctx,
                                   (struct whisper_state *)state,
                                   p, samples, n);
}

int wb_n_segments(void * state) {
    return whisper_full_n_segments_from_state((struct whisper_state *)state);
}

const char * wb_segment_text(void * state, int i) {
    return whisper_full_get_segment_text_from_state((struct whisper_state *)state, i);
}

int64_t wb_segment_t0(void * state, int i) {
    return whisper_full_get_segment_t0_from_state((struct whisper_state *)state, i);
}

int64_t wb_segment_t1(void * state, int i) {
    return whisper_full_get_segment_t1_from_state((struct whisper_state *)state, i);
}

const char * wb_system_info(void) {
    return whisper_print_system_info();
}

// Names of the ggml backends with at least one device, joined by ';' (e.g.
// "cpu;vulkan"). The whisper banner above omits the vulkan features in this
// build, so the registered backends are the reliable detection source.
static void xcat(char * dst, size_t n, const char * src) {
    size_t i = 0;
    while (i < n - 1 && dst[i]) i++;
    while (src[0] && i < n - 1) dst[i++] = src++[0];
    dst[i] = 0;
}

const char * wb_backend_names(void) {
    static char out[256];
    out[0] = 0;
    for (size_t i = 0; i < ggml_backend_reg_count(); i++) {
        auto * reg = ggml_backend_reg_get(i);
        const char * name = ggml_backend_reg_name(reg);
        if (name && ggml_backend_reg_dev_count(reg) > 0) {
            xcat(out, sizeof(out), name);
            xcat(out, sizeof(out), ";");
        }
    }
    return out;
}

// A real GPU probe: walk the devices exactly like whisper's own
// whisper_backend_init_gpu() does, and ACTUALLY initialize the selected GPU
// (whisper does the same thing a moment later when creating the context; if
// our probe succeeds, the context uses this GPU as its default backend; if it
// fails, the context would silently run on CPU). Returns e.g.
// "Vulkan0 (ok)" or "Vulkan0 (init failed)" or "cpu".
const char * wb_probe_gpu(int gpu_device, char * out_name, int name_cap) {
    static char out[96];
    out[0] = 0;
    ggml_backend_dev_t sel = nullptr;
    int cnt = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        enum ggml_backend_dev_type t = ggml_backend_dev_type(dev);
        if (t != GGML_BACKEND_DEVICE_TYPE_GPU && t != GGML_BACKEND_DEVICE_TYPE_IGPU) continue;
        if (cnt == gpu_device) sel = dev;
        if (++cnt > gpu_device) break;
    }
    if (!sel) { xcat(out, sizeof(out), "cpu (no GPU device found)"); return out; }
    const char * name = ggml_backend_dev_name(sel);
    ggml_backend_t probe = ggml_backend_dev_init(sel, nullptr);
    if (probe) {
        xcat(out, sizeof(out), name);
        xcat(out, sizeof(out), " (ok)");
        if (out_name && name_cap > 0) {
            strncpy(out_name, name, (size_t)(name_cap - 1));
            out_name[name_cap - 1] = 0;
        }
        ggml_backend_free(probe);
    } else {
        xcat(out, sizeof(out), name);
        xcat(out, sizeof(out), " (init failed - will run on CPU)");
    }
    return out;
}

void wb_free_state(void * state) {
    if (state) whisper_free_state((struct whisper_state *)state);
}

void wb_free(void * ctx) {
    if (ctx) whisper_free((struct whisper_context *)ctx);
}

}
