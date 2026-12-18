// Copyright 2025 Egidijus Vaišvila
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//

package llm

// A loaded model: hyperparameters from the GGUF metadata and every weight
// tensor in its own GPU storage buffer (GPU layouts in quant.odin).

import "core:fmt"
import "core:log"
import "core:os"
import "core:strings"
import "core:time"

import "vendor:wgpu"

import "../renderer"

MAX_LAYERS :: 64

Arch :: enum {
    Unknown,
    Qwen3,  // "qwen3": transformer, GQA, QK-norm, NEOX RoPE
    Qwen35, // "qwen35": gated delta net + gated attention every 4th layer
    Lfm2,   // "lfm2": short convolutions + GQA
}

Settings :: struct {
    max_sequences:   int, // requests decoded together in one batch
    context_size:    int, // tokens per sequence (prompt + reply)
    frame_budget_ms: f32, // GPU time per frame for inference (the minimum when adaptive)
    // Adaptive budget: up to max_frame_budget_ms while the frame time stays
    // within max_frame_slowdown (e.g. 0.1 = 10%) of the frame time without
    // inference - vsync slack and idle GPU time go to the model. 0: fixed.
    max_frame_budget_ms: f32,
    max_frame_slowdown:  f32,
    // Prefix reuse (on unless this is set): a request takes the free sequence
    // slot whose KV cache already holds the longest start of its prompt and
    // reads only the rest.
    no_prefix_reuse: bool,
    // f32 math everywhere, even when the device has ShaderF16 (the prompt
    // matmuls use f16 tiles there: faster, ~1e-3 relative rounding).
    no_f16: bool,
    generic_decode: bool, // Q4_K / Q6_K decoding through the generic matmul (w_quad) instead of matmul_q4k / q6k.wgsl (comparisons)
}

DEFAULT_SETTINGS :: Settings{max_sequences = 4, context_size = 1024, frame_budget_ms = 2}

Hparams :: struct {
    n_layer:     int,
    n_embd:      int,
    n_ff:        int,
    n_vocab:     int,
    n_ctx_train: int,
    n_head:      [MAX_LAYERS]int, // per layer (0 in layers without attention)
    n_head_kv:   [MAX_LAYERS]int,
    head_dim_k:  int,
    head_dim_v:  int,
    rope_base:   f32,
    rope_dims:   int,
    rms_eps:     f32,
}

Tensor :: struct {
    name:   string,
    type:   Ggml_Type,
    dims:   [4]int,
    n_dims: int,
    buffer: wgpu.Buffer,
    bytes:  int, // GPU layout size
    aux:    int, // word offset of the layout's second section (see quant.odin)
}

Model :: struct {
    gguf:      Gguf,
    arch:      Arch,
    arch_name: string,
    name:      string,
    hp:        Hparams,
    tokenizer: Tokenizer,
    sched:     ^Scheduler, // nil when the architecture has no GPU pass yet
    settings:  Settings,
    tensors:   map[string]Tensor, // names point into the GGUF header
    gpu_bytes: int,
    params:    int,
    load_time: f64, // seconds
}

Info :: struct {
    name:         string,
    architecture: string,
    supported:    bool, // the architecture can run (forward pass implemented)
    layers:       int,
    embedding:    int,
    vocab:        int,
    context_length: int, // trained context length
    parameters:   int,
    file_bytes:   int,
    gpu_bytes:    int,
    load_seconds: f64,
}

arch_from_name :: proc(name: string) -> Arch {
    switch name {
    case "qwen3":  return .Qwen3
    case "qwen35": return .Qwen35
    case "lfm2":   return .Lfm2
    }
    return .Unknown
}

// Integer metadata that is a scalar for some models and per layer for others.
@(private)
read_per_layer :: proc(g: ^Gguf, key: string, out: []int) {
    #partial switch v in g.metadata[key] {
    case []i64:
        for i in 0..<len(out) {
            out[i] = int(v[i]) if i < len(v) else 0
        }
    case:
        n := gguf_get_int(g, key)
        for i in 0..<len(out) {
            out[i] = n
        }
    }
}

@(private)
read_hparams :: proc(g: ^Gguf, arch: string) -> (hp: Hparams, ok: bool) {
    key :: proc(arch, name: string) -> string {
        return fmt.tprintf("%s.%s", arch, name)
    }
    hp.n_layer = gguf_get_int(g, key(arch, "block_count"))
    if hp.n_layer <= 0 || hp.n_layer > MAX_LAYERS {
        log.errorf("llm: %d layers not supported (max %d)", hp.n_layer, MAX_LAYERS)
        return hp, false
    }
    hp.n_embd = gguf_get_int(g, key(arch, "embedding_length"))
    hp.n_ff = gguf_get_int(g, key(arch, "feed_forward_length"))
    hp.n_ctx_train = gguf_get_int(g, key(arch, "context_length"))
    read_per_layer(g, key(arch, "attention.head_count"), hp.n_head[:hp.n_layer])
    read_per_layer(g, key(arch, "attention.head_count_kv"), hp.n_head_kv[:hp.n_layer])
    head := hp.n_head[0]
    for l in 0..<hp.n_layer {
        head = max(head, hp.n_head[l])
    }
    hp.head_dim_k = gguf_get_int(g, key(arch, "attention.key_length"), hp.n_embd / max(head, 1))
    hp.head_dim_v = gguf_get_int(g, key(arch, "attention.value_length"), hp.head_dim_k)
    hp.rope_base = f32(gguf_get_float(g, key(arch, "rope.freq_base"), 10000))
    hp.rope_dims = gguf_get_int(g, key(arch, "rope.dimension_count"), hp.head_dim_k)
    hp.rms_eps = f32(gguf_get_float(g, key(arch, "attention.layer_norm_rms_epsilon"), 1e-6))
    hp.n_vocab = gguf_get_int(g, key(arch, "vocab_size"))
    if tokens, has := g.metadata["tokenizer.ggml.tokens"].([]string); has && hp.n_vocab == 0 {
        hp.n_vocab = len(tokens)
    }
    return hp, hp.n_embd > 0
}

// Loads a GGUF model: reads the header, then streams every tensor from the
// file into its GPU buffer (one tensor in memory at a time).
load :: proc(path: string, settings := DEFAULT_SETTINGS) -> (model: ^Model, ok: bool) {
    start := time.now()
    device := renderer.get_device()
    queue := renderer.get_queue()
    if device == nil {
        log.error("llm: load needs the renderer (call it after the game started)")
        return nil, false
    }

    g := gguf_open(path) or_return
    m := new(Model)
    m.gguf = g
    m.settings = settings
    if m.settings.max_sequences <= 0 do m.settings.max_sequences = DEFAULT_SETTINGS.max_sequences
    if m.settings.context_size <= 0 do m.settings.context_size = DEFAULT_SETTINGS.context_size
    if m.settings.frame_budget_ms <= 0 do m.settings.frame_budget_ms = DEFAULT_SETTINGS.frame_budget_ms
    m.arch_name = gguf_get_string(&m.gguf, "general.architecture")
    m.arch = arch_from_name(m.arch_name)
    m.name = gguf_get_string(&m.gguf, "general.name", m.arch_name)
    hp, hp_ok := read_hparams(&m.gguf, m.arch_name)
    m.hp = hp
    if !hp_ok {
        log.errorf("llm: %s: missing hyperparameters for architecture '%s'", path, m.arch_name)
        destroy(m)
        return nil, false
    }

    if !tokenizer_init(&m.tokenizer, &m.gguf) {
        destroy(m)
        return nil, false
    }

    // Every tensor must have a format the kernels read.
    unsupported: [dynamic]string
    defer delete(unsupported)
    for &t in m.gguf.tensors {
        if !type_supported(t.type) {
            append(&unsupported, fmt.tprintf("%s (%v)", t.name, t.type))
        }
    }
    if len(unsupported) > 0 {
        log.errorf("llm: %s: %d tensors in formats not supported yet, e.g. %s", path, len(unsupported), unsupported[0])
        destroy(m)
        return nil, false
    }

    max_binding := renderer.get_limits().maxStorageBufferBindingSize
    f, err := os.open(path)
    if err != nil {
        log.errorf("llm: can't open %s (%v)", path, err)
        destroy(m)
        return nil, false
    }
    defer os.close(f)
    raw: [dynamic]u8
    defer delete(raw)
    packed: [dynamic]u8
    defer delete(packed)

    for &gt in m.gguf.tensors {
        elements := gt.dims[0] * gt.dims[1] * gt.dims[2] * gt.dims[3]
        bytes, aux := gpu_layout_size(gt.type, elements)
        if u64(bytes) > max_binding {
            log.errorf("llm: tensor %s needs %d MB, the GPU binds at most %d MB", gt.name, bytes >> 20, max_binding >> 20)
            destroy(m)
            return nil, false
        }
        if !gguf_read_tensor(&m.gguf, f, &gt, &raw) {
            log.errorf("llm: %s: can't read tensor %s", path, gt.name)
            destroy(m)
            return nil, false
        }
        resize(&packed, bytes)
        for &b in packed do b = 0
        repack(gt.type, raw[:], elements, packed[:], aux)

        label := strings.clone_to_cstring(gt.name, context.temp_allocator)
        buffer := wgpu.DeviceCreateBuffer(device, &wgpu.BufferDescriptor{
            label = string(label),
            size  = u64(bytes),
            usage = {.Storage, .CopyDst, .CopySrc},
        })
        wgpu.QueueWriteBuffer(queue, buffer, 0, raw_data(packed), uint(bytes))
        m.tensors[gt.name] = Tensor{
            name = gt.name, type = gt.type, dims = gt.dims, n_dims = gt.n_dims,
            buffer = buffer, bytes = bytes, aux = aux,
        }
        m.gpu_bytes += bytes
        m.params += elements
    }

    if m.arch == .Qwen3 {
        sched, sched_ok := scheduler_create(m)
        if !sched_ok {
            destroy(m)
            return nil, false
        }
        m.sched = sched
    } else {
        log.warnf("llm: %s (%s) loaded, but this architecture can't run yet", m.name, m.arch_name)
    }

    m.load_time = time.duration_seconds(time.since(start))
    append(&state.models, m)
    log.infof("llm: loaded %s (%s, %d tensors, %d MB weights + %d MB cache / work buffers) in %.2f s",
        m.name, m.arch_name, len(m.tensors), m.gpu_bytes >> 20,
        m.sched.stats.work_bytes >> 20 if m.sched != nil else 0, m.load_time)
    return m, true
}

destroy :: proc(m: ^Model) {
    if m == nil {
        return
    }
    for i := 0; i < len(state.models); i += 1 {
        if state.models[i] == m {
            ordered_remove(&state.models, i)
            break
        }
    }
    if m.sched != nil {
        scheduler_destroy(m.sched)
    }
    for _, t in m.tensors {
        if t.buffer != nil {
            wgpu.BufferDestroy(t.buffer)
            wgpu.BufferRelease(t.buffer)
        }
    }
    delete(m.tensors)
    tokenizer_destroy(&m.tokenizer)
    gguf_destroy(&m.gguf)
    free(m)
}

info :: proc(m: ^Model) -> Info {
    return Info{
        name         = m.name,
        architecture = m.arch_name,
        supported    = m.sched != nil,
        layers       = m.hp.n_layer,
        embedding    = m.hp.n_embd,
        vocab        = m.hp.n_vocab,
        context_length = m.hp.n_ctx_train,
        parameters   = m.params,
        file_bytes   = int(m.gguf.file_size),
        gpu_bytes    = m.gpu_bytes,
        load_seconds = m.load_time,
    }
}

find_tensor :: proc(m: ^Model, name: string) -> ^Tensor {
    if t, found := &m.tensors[name]; found {
        return t
    }
    return nil
}
