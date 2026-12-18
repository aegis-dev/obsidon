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

// The GPU forward pass.
//
// A pass runs a batch of rows; each row is one token of one sequence at one
// position (prompt rows and decode rows mix freely). Every buffer is fixed, so
// the whole pass is built once as a list of dispatches (pipeline, bind group,
// grid rule) and replayed: a pass only uploads its row table, then encodes the
// list. Only rows listed as outputs get logits.

import "core:fmt"
import "core:log"
import "core:math"
import "core:strings"

import "vendor:wgpu"

import "../renderer"

PRELUDE_WGSL     :: string(#load("wgsl/prelude.wgsl"))
WEIGHTS_WGSL     :: string(#load("wgsl/weights.wgsl"))
MATMUL_WGSL      :: string(#load("wgsl/matmul.wgsl"))
MATMUL_TILED_WGSL :: string(#load("wgsl/matmul_tiled.wgsl"))
MATMUL_TILED_F16_WGSL :: string(#load("wgsl/matmul_tiled_f16.wgsl"))
MATMUL_TILED_WIDE_F16_WGSL :: string(#load("wgsl/matmul_tiled_wide_f16.wgsl"))
EMBED_WGSL       :: string(#load("wgsl/embed.wgsl"))
RMS_NORM_WGSL    :: string(#load("wgsl/rms_norm.wgsl"))
ROPE_WGSL        :: string(#load("wgsl/rope.wgsl"))
KV_STORE_WGSL    :: string(#load("wgsl/kv_store.wgsl"))
ATTENTION_WGSL   :: string(#load("wgsl/attention.wgsl"))
ATTENTION_TILED_WGSL :: string(#load("wgsl/attention_tiled.wgsl"))
ELEMENTWISE_WGSL :: string(#load("wgsl/elementwise.wgsl"))
SAMPLE_WGSL      :: string(#load("wgsl/sample.wgsl"))
MATMUL_Q4K_WGSL  :: string(#load("wgsl/matmul_q4k.wgsl"))
MATMUL_Q6K_WGSL  :: string(#load("wgsl/matmul_q6k.wgsl"))

WORKGROUP :: 256
MATMUL_OUTS :: 4 // matmul.wgsl OUTS
MATMUL_Q4K_OUTS :: 64 // matmul_q4k.wgsl OUTS
MATMUL_Q6K_OUTS :: 64 // matmul_q6k.wgsl OUTS
MATMUL_ROWS :: 8 // matmul.wgsl ROWS (section R8)
SMALL_SECTIONS := [3]string{"R1", "R2", "R4"} // matmul.wgsl for passes of 1, 2, 3-4 rows
MATMUL_TILE :: 64 // matmul_tiled.wgsl TO = TR; matmul_tiled_f16.wgsl TR
MATMUL_TILE_WIDE :: 128 // matmul_tiled_wide_f16.wgsl TO
WIDE_MIN_ROWS :: 128 // passes with this many rows use the wide tiles (f16)
TILED_MIN_ROWS :: MATMUL_ROWS + 1 // passes with this many rows use the tiled kernels
ATTENTION_QUERIES :: 16 // attention_tiled.wgsl Q_PER_WG
PARAMS_STRIDE :: 256 // uniform offset alignment
MATMUL_CHUNK_BYTES :: 8 << 20 // bigger weight matrices are split into dispatches of about this size
MAX_CONTEXT :: 4096 // attention keeps a row's scores in workgroup memory
MAX_DISPATCHES :: 4096

// Uniform block of every kernel (prelude.wgsl `Params`).
Kernel_Params :: struct {
    n:        u32,
    k:        u32,
    aux:      u32,
    rows_sel: u32,
    heads:    u32,
    kv_heads: u32,
    ctx:      u32,
    extra:    u32,
    eps:      f32,
    scale:    f32,
    pad0:     f32,
    pad1:     f32,
}
#assert(size_of(Kernel_Params) == 48)

ROWS_ALL :: 0 // Info[0]: rows in the pass
ROWS_OUT :: 1 // Info[1]: rows that get logits

// How a dispatch's workgroup count follows the pass's row count.
Grid :: enum {
    Threads,     // one thread per value: rows * per_row threads
    Matmul,      // x = ceil(per_row / MATMUL_OUTS), y = ceil(rows / MATMUL_ROWS)
    Workgroups,  // x = rows * per_row workgroups
    Heads_Rows,  // x = per_row (heads), y = rows
}

Dispatch :: struct {
    label:      string,
    pipeline:   wgpu.ComputePipeline,
    bind_group: wgpu.BindGroup,
    // The tiled kernel for passes of TILED_MIN_ROWS rows or more (matmul,
    // attention): x = tiled_x, y = ceil(rows / tiled_rows). Its own bind
    // group: automatic layouts belong to one pipeline.
    tiled_pipeline:   wgpu.ComputePipeline,
    tiled_bind_group: wgpu.BindGroup,
    tiled_x:          int,
    tiled_rows:       int,
    // f16 matmuls: wider tiles for passes of WIDE_MIN_ROWS rows and more
    wide_pipeline:    wgpu.ComputePipeline,
    wide_bind_group:  wgpu.BindGroup,
    wide_x:           int,
    // Matmul: kernels for passes of 1, 2 or 4 rows (decoding; SMALL_SECTIONS)
    small: [3]struct { pipeline: wgpu.ComputePipeline, bind_group: wgpu.BindGroup, outs: int }, // outs: per workgroup
    grid:       Grid,
    rows_sel:   int,
    per_row:    int,
    // Estimated memory traffic (bytes), the frame budget's cost model:
    // cost_fixed + rows * cost_row (x the rows' average position for attention).
    cost_fixed: f64,
    cost_row:   f64,
    per_position: bool,
}

// One row of a pass.
Pass_Row :: struct {
    token: Token,
    pos:   int,
    slot:  int,
}

Gpu_Context :: struct {
    m:         ^Model,
    max_rows:  int,
    slots:     int,
    n_ctx:     int,

    // Activations, [row][values]
    x, h, q, k, v, attn, gate, up: wgpu.Buffer,
    x_out, h_out, logits:          wgpu.Buffer, // output rows only
    info:      wgpu.Buffer, // u32: rows, output rows
    rows:      wgpu.Buffer, // vec4<u32> per row: token, position, slot, 0
    out_index: wgpu.Buffer, // u32 per output row: its row in the pass
    samp:      wgpu.Buffer, // vec4<u32> per output row: temperature, min_p, seed, step (sample.wgsl)
    tokens:    wgpu.Buffer, // u32 per output row: the sampled token
    choices:   wgpu.Buffer, // CHOICE_STRIDE u32 per output row: count, then the allowed tokens (decisions)
    penalties: wgpu.Buffer, // PENALTY_STRIDE u32 per output row: seen tokens and the penalties (sample.wgsl)
    probs:     wgpu.Buffer, // CHOICE_STRIDE f32 per output row: the allowed tokens' probabilities
    cycles:    wgpu.Buffer, // RoPE: inv_freq / 2pi
    params:    wgpu.Buffer,
    k_cache:   [MAX_LAYERS]wgpu.Buffer,
    v_cache:   [MAX_LAYERS]wgpu.Buffer,
    gpu_bytes: int, // activations + caches

    pipelines: map[string]wgpu.ComputePipeline,
    graph:     [dynamic]Dispatch,
    params_cpu: [dynamic]u8,
}

@(private)
make_storage :: proc(c: ^Gpu_Context, label: string, bytes: int, usage: wgpu.BufferUsageFlags = {}) -> wgpu.Buffer {
    size := u64(max(16, (bytes + 15) / 16 * 16))
    c.gpu_bytes += int(size)
    return wgpu.DeviceCreateBuffer(renderer.get_device(), &wgpu.BufferDescriptor{
        label = label,
        size  = size,
        usage = {.Storage, .CopyDst, .CopySrc} + usage,
    })
}

// Text after "//#name" up to the next marker (the part before any marker is common).
@(private)
wgsl_section :: proc(source: string, name: string) -> string {
    if name == "" {
        end := strings.index(source, "//#")
        return source if end < 0 else source[:end]
    }
    marker := fmt.tprintf("//#%s\n", name)
    start := strings.index(source, marker)
    if start < 0 {
        // CRLF checkouts
        marker = fmt.tprintf("//#%s\r\n", name)
        start = strings.index(source, marker)
    }
    assert(start >= 0, "llm: missing WGSL section")
    rest := source[start + len(marker):]
    end := strings.index(rest, "//#")
    return rest if end < 0 else rest[:end]
}

@(private)
get_pipeline :: proc(c: ^Gpu_Context, kernel: string, section: string, weights: Ggml_Type = .F32, has_weights := false) -> wgpu.ComputePipeline {
    key := fmt.tprintf("%s/%s/%v/%v", kernel, section, weights, has_weights)
    if p, found := c.pipelines[key]; found {
        return p
    }
    source: string
    switch kernel {
    case "matmul":      source = MATMUL_WGSL
    case "matmul_tiled": source = MATMUL_TILED_WGSL
    case "matmul_tiled_f16": source = MATMUL_TILED_F16_WGSL
    case "matmul_tiled_wide_f16": source = MATMUL_TILED_WIDE_F16_WGSL
    case "embed":       source = EMBED_WGSL
    case "rms_norm":    source = RMS_NORM_WGSL
    case "rope":        source = ROPE_WGSL
    case "kv_store":    source = KV_STORE_WGSL
    case "attention":   source = ATTENTION_WGSL
    case "attention_tiled": source = ATTENTION_TILED_WGSL
    case "elementwise": source = ELEMENTWISE_WGSL
    case "sample":      source = SAMPLE_WGSL
    case "matmul_q4k":  source = MATMUL_Q4K_WGSL
    case "matmul_q6k":  source = MATMUL_Q6K_WGSL
    case: panic("llm: unknown kernel")
    }
    b := strings.builder_make(context.temp_allocator)
    if strings.has_suffix(kernel, "_f16") {
        strings.write_string(&b, "enable f16;\n") // must come first in the module
    }
    strings.write_string(&b, PRELUDE_WGSL)
    strings.write_string(&b, wgsl_section(source, ""))
    if section != "" {
        strings.write_string(&b, wgsl_section(source, section))
    }
    if has_weights {
        strings.write_string(&b, wgsl_section(WEIGHTS_WGSL, fmt.tprintf("%v", weights)))
    }
    text, _ := strings.replace_all(strings.to_string(b), "{{MAX_CTX}}", fmt.tprintf("%d", c.n_ctx), context.temp_allocator)
    label := strings.clone(key, context.temp_allocator)
    module := renderer.create_module(text, label)
    pipeline := wgpu.DeviceCreateComputePipeline(renderer.get_device(), &wgpu.ComputePipelineDescriptor{
        label   = label,
        compute = {module = module, entryPoint = "main"},
    })
    wgpu.ShaderModuleRelease(module)
    c.pipelines[strings.clone(key)] = pipeline
    return pipeline
}

// Adds a dispatch: `buffers` are bound to bindings 1, 2, ... in order (binding
// 0 is the dispatch's own Kernel_Params); nil entries are skipped (bindings
// the kernel variant doesn't declare).
@(private)
add_dispatch :: proc(c: ^Gpu_Context, label: string, pipeline: wgpu.ComputePipeline, params: Kernel_Params,
                     grid: Grid, rows_sel: int, per_row: int, buffers: []wgpu.Buffer, cost_fixed := 0.0, cost_row := 0.0) {
    p := params
    p.rows_sel = u32(rows_sel)
    offset := len(c.params_cpu)
    assert(offset + PARAMS_STRIDE <= MAX_DISPATCHES * PARAMS_STRIDE, "llm: too many dispatches")
    resize(&c.params_cpu, offset + PARAMS_STRIDE)
    (^Kernel_Params)(&c.params_cpu[offset])^ = p

    bind_group := make_bind_group(c, label, pipeline, offset, buffers)
    append(&c.graph, Dispatch{
        label = strings.clone(label), pipeline = pipeline, bind_group = bind_group,
        grid = grid, rows_sel = rows_sel, per_row = per_row, cost_fixed = cost_fixed, cost_row = cost_row,
    })
}

// Gives the last dispatch a tiled variant for big passes (same parameters).
@(private)
add_tiled :: proc(c: ^Gpu_Context, pipeline: wgpu.ComputePipeline, buffers: []wgpu.Buffer, x: int, rows_per_group: int) {
    d := &c.graph[len(c.graph) - 1]
    d.tiled_pipeline = pipeline
    d.tiled_bind_group = make_bind_group(c, d.label, pipeline, len(c.params_cpu) - PARAMS_STRIDE, buffers)
    d.tiled_x = x
    d.tiled_rows = rows_per_group
}

// Bind group of a dispatch: its Kernel_Params slot at `offset`, then `buffers`.
@(private)
make_bind_group :: proc(c: ^Gpu_Context, label: string, pipeline: wgpu.ComputePipeline, offset: int, buffers: []wgpu.Buffer) -> wgpu.BindGroup {
    entries := make([dynamic]wgpu.BindGroupEntry, context.temp_allocator)
    append(&entries, wgpu.BindGroupEntry{binding = 0, buffer = c.params, offset = u64(offset), size = size_of(Kernel_Params)})
    for buffer, i in buffers {
        if buffer != nil {
            append(&entries, wgpu.BindGroupEntry{binding = u32(i + 1), buffer = buffer, size = wgpu.WHOLE_SIZE})
        }
    }
    layout := wgpu.ComputePipelineGetBindGroupLayout(pipeline, 0)
    defer wgpu.BindGroupLayoutRelease(layout)
    return wgpu.DeviceCreateBindGroup(renderer.get_device(), &wgpu.BindGroupDescriptor{
        label      = label,
        layout     = layout,
        entryCount = uint(len(entries)),
        entries    = raw_data(entries),
    })
}

@(private)
layer_tensor :: proc(m: ^Model, layer: int, name: string) -> ^Tensor {
    t := find_tensor(m, fmt.tprintf("blk.%d.%s", layer, name))
    if t == nil {
        log.panicf("llm: missing tensor blk.%d.%s", layer, name)
    }
    return t
}

@(private)
add_matmul :: proc(c: ^Gpu_Context, label: string, w: ^Tensor, x: wgpu.Buffer, y: wgpu.Buffer, rows_sel := ROWS_ALL) {
    k, n := w.dims[0], w.dims[1]
    assert(k % 4 == 0)
    // Q4_K / Q6_K: passes of 1-4 rows (decoding) use their own kernels -
    // units of weights for 4 outputs per thread, the activations loaded once.
    decode_kernel := ""
    decode_outs := MATMUL_OUTS
    if !c.m.settings.generic_decode {
        #partial switch w.type {
        case .Q4_K: decode_kernel, decode_outs = "matmul_q4k", MATMUL_Q4K_OUTS
        case .Q6_K: decode_kernel, decode_outs = "matmul_q6k", MATMUL_Q6K_OUTS
        }
    }
    pipeline := get_pipeline(c, "matmul", "R8", w.type, true)
    // f16 tiles when the device has ShaderF16 (Llm_Settings.no_f16 forces f32).
    tiled_kernel := "matmul_tiled_f16" if renderer.has_f16() && !c.m.settings.no_f16 else "matmul_tiled"
    tiled := get_pipeline(c, tiled_kernel, "", w.type, true)
    chunks := max(1, (w.bytes + MATMUL_CHUNK_BYTES - 1) / MATMUL_CHUNK_BYTES)
    per_chunk := ((n + chunks - 1) / chunks + MATMUL_OUTS - 1) / MATMUL_OUTS * MATMUL_OUTS
    for first := 0; first < n; first += per_chunk {
        last := min(first + per_chunk, n)
        share := f64(last - first) / f64(n)
        add_dispatch(c, label, pipeline, {n = u32(n), k = u32(k), aux = u32(w.aux), extra = u32(first), kv_heads = u32(last)},
            .Matmul, rows_sel, last - first, {c.info, w.buffer, x, y}, f64(w.bytes) * share, f64(k + n) * 4 * share)
        add_tiled(c, tiled, {c.info, w.buffer, x, y}, (last - first + MATMUL_TILE - 1) / MATMUL_TILE, MATMUL_TILE)
        if tiled_kernel == "matmul_tiled_f16" {
            d := &c.graph[len(c.graph) - 1]
            d.wide_pipeline = get_pipeline(c, "matmul_tiled_wide_f16", "", w.type, true)
            d.wide_bind_group = make_bind_group(c, label, d.wide_pipeline, len(c.params_cpu) - PARAMS_STRIDE, {c.info, w.buffer, x, y})
            d.wide_x = (last - first + MATMUL_TILE_WIDE - 1) / MATMUL_TILE_WIDE
        }
        d := &c.graph[len(c.graph) - 1]
        for &small, i in d.small {
            if decode_kernel != "" {
                small.pipeline, small.outs = get_pipeline(c, decode_kernel, SMALL_SECTIONS[i]), decode_outs
            } else {
                small.pipeline, small.outs = get_pipeline(c, "matmul", SMALL_SECTIONS[i], w.type, true), MATMUL_OUTS
            }
            small.bind_group = make_bind_group(c, label, small.pipeline, len(c.params_cpu) - PARAMS_STRIDE, {c.info, w.buffer, x, y})
        }
    }
}

@(private)
add_rms_norm :: proc(c: ^Gpu_Context, label: string, w: ^Tensor, x: wgpu.Buffer, y: wgpu.Buffer, n: int, heads := 1, rows_sel := ROWS_ALL) {
    assert(w.type == .F32 || w.type == .BF16) // F32 layout on the GPU
    params := Kernel_Params{n = u32(n), heads = u32(heads), eps = c.m.hp.rms_eps}
    if x == nil {
        add_dispatch(c, label, get_pipeline(c, "rms_norm", "IN_PLACE"), params, .Workgroups, rows_sel, heads,
            {nil, w.buffer, nil, y}, 0, f64(n * heads) * 8)
    } else {
        add_dispatch(c, label, get_pipeline(c, "rms_norm", "COPY"), params, .Workgroups, rows_sel, heads,
            {nil, w.buffer, x, y}, 0, f64(n * heads) * 8)
    }
}

@(private)
add_elementwise :: proc(c: ^Gpu_Context, label: string, section: string, n: int, buffers: []wgpu.Buffer, rows_sel := ROWS_ALL) {
    add_dispatch(c, label, get_pipeline(c, "elementwise", section), {n = u32(n)}, .Threads, rows_sel, n, buffers, 0, f64(n) * 12)
}

// Builds the Qwen3 pass: buffers, KV caches, the dispatch list.
gpu_context_create :: proc(m: ^Model, max_rows: int, slots: int, n_ctx: int) -> (c: ^Gpu_Context, ok: bool) {
    if m.arch != .Qwen3 {
        log.errorf("llm: no GPU forward pass for '%s' yet", m.arch_name)
        return nil, false
    }
    if n_ctx > MAX_CONTEXT || n_ctx < 1 {
        log.errorf("llm: context size %d not supported (1 .. %d)", n_ctx, MAX_CONTEXT)
        return nil, false
    }
    c = new(Gpu_Context)
    c.m = m
    c.max_rows = max_rows
    c.slots = slots
    c.n_ctx = n_ctx
    hp := &m.hp
    d, hd, hdv, ff := hp.n_embd, hp.head_dim_k, hp.head_dim_v, hp.n_ff
    n_head, n_kv := hp.n_head[0], hp.n_head_kv[0]
    R := max_rows

    c.x = make_storage(c, "llm x", R * d * 4)
    c.h = make_storage(c, "llm h", R * d * 4)
    c.q = make_storage(c, "llm q", R * n_head * hd * 4)
    c.k = make_storage(c, "llm k", R * n_kv * hd * 4)
    c.v = make_storage(c, "llm v", R * n_kv * hdv * 4)
    c.attn = make_storage(c, "llm attn", R * n_head * hdv * 4)
    c.gate = make_storage(c, "llm gate", R * ff * 4)
    c.up = make_storage(c, "llm up", R * ff * 4)
    c.x_out = make_storage(c, "llm x out", R * d * 4)
    c.h_out = make_storage(c, "llm h out", R * d * 4)
    // Logits only for output rows: at most one per sequence slot in a pass.
    c.logits = make_storage(c, "llm logits", slots * hp.n_vocab * 4)
    c.info = make_storage(c, "llm info", 16)
    c.rows = make_storage(c, "llm rows", R * 16)
    c.out_index = make_storage(c, "llm out index", R * 4)
    c.samp = make_storage(c, "llm sampling", R * 16)
    c.tokens = make_storage(c, "llm tokens", R * 4)
    c.choices = make_storage(c, "llm choices", R * CHOICE_STRIDE * 4)
    c.penalties = make_storage(c, "llm penalties", slots * PENALTY_STRIDE * 4)
    c.probs = make_storage(c, "llm choice probs", R * CHOICE_STRIDE * 4)
    // Params: one 256-byte slot per dispatch (bind groups point into it, so
    // it exists first; sized generously, checked in add_dispatch).
    c.params = wgpu.DeviceCreateBuffer(renderer.get_device(), &wgpu.BufferDescriptor{
        label = "llm params", size = MAX_DISPATCHES * PARAMS_STRIDE, usage = {.Uniform, .CopyDst},
    })
    for l in 0..<hp.n_layer {
        c.k_cache[l] = make_storage(c, "llm k cache", slots * n_ctx * hp.n_head_kv[l] * hd * 2)
        c.v_cache[l] = make_storage(c, "llm v cache", slots * n_ctx * hp.n_head_kv[l] * hdv * 2)
    }

    // RoPE turns per position for each pair, from f64.
    cycles := make([]f32, hp.rope_dims / 2, context.temp_allocator)
    for j in 0..<len(cycles) {
        inv_freq := math.pow(f64(hp.rope_base), -2 * f64(j) / f64(hp.rope_dims))
        cycles[j] = f32(inv_freq / (2 * math.PI))
    }
    c.cycles = make_storage(c, "llm rope", len(cycles) * 4)
    wgpu.QueueWriteBuffer(renderer.get_queue(), c.cycles, 0, raw_data(cycles), uint(len(cycles) * 4))


    embd := find_tensor(m, "token_embd.weight")
    add_dispatch(c, "embed", get_pipeline(c, "embed", "", embd.type, true), {n = u32(d), aux = u32(embd.aux)},
        .Threads, ROWS_ALL, d / 4, {c.info, c.rows, embd.buffer, c.x}, 0, f64(d) * 5)

    for l in 0..<hp.n_layer {
        n_head, n_kv = hp.n_head[l], hp.n_head_kv[l]
        add_rms_norm(c, "attn norm", layer_tensor(m, l, "attn_norm.weight"), c.x, c.h, d)
        add_matmul(c, "q", layer_tensor(m, l, "attn_q.weight"), c.h, c.q)
        add_matmul(c, "k", layer_tensor(m, l, "attn_k.weight"), c.h, c.k)
        add_matmul(c, "v", layer_tensor(m, l, "attn_v.weight"), c.h, c.v)
        add_rms_norm(c, "q norm", layer_tensor(m, l, "attn_q_norm.weight"), nil, c.q, hd, n_head)
        add_rms_norm(c, "k norm", layer_tensor(m, l, "attn_k_norm.weight"), nil, c.k, hd, n_kv)
        rope := get_pipeline(c, "rope", "")
        add_dispatch(c, "rope q", rope, {k = u32(hd), heads = u32(n_head), extra = u32(hp.rope_dims)},
            .Threads, ROWS_ALL, n_head * hp.rope_dims / 2, {c.info, c.rows, c.cycles, c.q}, 0, f64(n_head * hp.rope_dims) * 8)
        add_dispatch(c, "rope k", rope, {k = u32(hd), heads = u32(n_kv), extra = u32(hp.rope_dims)},
            .Threads, ROWS_ALL, n_kv * hp.rope_dims / 2, {c.info, c.rows, c.cycles, c.k}, 0, f64(n_kv * hp.rope_dims) * 8)
        add_dispatch(c, "kv store", get_pipeline(c, "kv_store", ""),
            {n = u32(n_kv * hd), k = u32(n_kv * hdv), ctx = u32(n_ctx)},
            .Threads, ROWS_ALL, max(n_kv * hd, n_kv * hdv) / 2, {c.info, c.rows, c.k, c.v, c.k_cache[l], c.v_cache[l]},
            0, f64(n_kv * (hd + hdv)) * 6)
        add_dispatch(c, "attention", get_pipeline(c, "attention", ""),
            {n = u32(hdv), k = u32(hd), heads = u32(n_head), kv_heads = u32(n_kv), ctx = u32(n_ctx), scale = 1 / math.sqrt(f32(hd))},
            .Heads_Rows, ROWS_ALL, n_head, {nil, c.rows, c.q, c.k_cache[l], c.v_cache[l], c.attn},
            0, f64(n_head * (hd + hdv)) * 2) // keys + values per position
        c.graph[len(c.graph) - 1].per_position = true
        group := n_head / n_kv
        if hd == 128 && hdv == 128 && n_head % n_kv == 0 && ATTENTION_QUERIES % group == 0 {
            add_tiled(c, get_pipeline(c, "attention_tiled", ""), {c.info, c.rows, c.q, c.k_cache[l], c.v_cache[l], c.attn},
                n_kv, ATTENTION_QUERIES / group)
        }
        add_matmul(c, "attn out", layer_tensor(m, l, "attn_output.weight"), c.attn, c.h)
        add_elementwise(c, "residual", "ADD", d, {c.info, c.h, c.x})
        add_rms_norm(c, "ffn norm", layer_tensor(m, l, "ffn_norm.weight"), c.x, c.h, d)
        add_matmul(c, "gate", layer_tensor(m, l, "ffn_gate.weight"), c.h, c.gate)
        add_matmul(c, "up", layer_tensor(m, l, "ffn_up.weight"), c.h, c.up)
        add_elementwise(c, "swiglu", "SWIGLU", ff, {c.info, c.up, c.gate})
        add_matmul(c, "down", layer_tensor(m, l, "ffn_down.weight"), c.gate, c.h)
        add_elementwise(c, "residual", "ADD", d, {c.info, c.h, c.x})
    }

    add_elementwise(c, "gather", "GATHER", d, {c.info, c.out_index, c.x, c.x_out}, ROWS_OUT)
    add_rms_norm(c, "output norm", find_tensor(m, "output_norm.weight"), c.x_out, c.h_out, d, rows_sel = ROWS_OUT)
    output := find_tensor(m, "output.weight")
    if output == nil {
        output = embd // tied embeddings
    }
    add_matmul(c, "logits", output, c.h_out, c.logits, ROWS_OUT)
    add_dispatch(c, "sample", get_pipeline(c, "sample", ""), {n = u32(hp.n_vocab)}, .Workgroups, ROWS_OUT, 1,
        {nil, c.logits, c.samp, c.tokens, c.choices, c.probs, c.penalties}, 0, f64(hp.n_vocab) * 8)
    wgpu.QueueWriteBuffer(renderer.get_queue(), c.params, 0, raw_data(c.params_cpu), uint(len(c.params_cpu)))
    return c, true
}

gpu_context_destroy :: proc(c: ^Gpu_Context) {
    for d in c.graph {
        wgpu.BindGroupRelease(d.bind_group)
        if d.tiled_bind_group != nil {
            wgpu.BindGroupRelease(d.tiled_bind_group)
        }
        if d.wide_bind_group != nil {
            wgpu.BindGroupRelease(d.wide_bind_group)
        }
        for small in d.small {
            if small.bind_group != nil {
                wgpu.BindGroupRelease(small.bind_group)
            }
        }
        delete(d.label)
    }
    delete(c.graph)
    for key, p in c.pipelines {
        wgpu.ComputePipelineRelease(p)
        delete(key)
    }
    delete(c.pipelines)
    release :: proc(b: wgpu.Buffer) {
        if b != nil {
            wgpu.BufferDestroy(b)
            wgpu.BufferRelease(b)
        }
    }
    for b in ([]wgpu.Buffer{c.x, c.h, c.q, c.k, c.v, c.attn, c.gate, c.up, c.x_out, c.h_out, c.logits,
                            c.info, c.rows, c.out_index, c.samp, c.tokens, c.choices, c.probs, c.penalties, c.cycles, c.params}) {
        release(b)
    }
    for l in 0..<MAX_LAYERS {
        release(c.k_cache[l])
        release(c.v_cache[l])
    }
    delete(c.params_cpu)
    free(c)
}

// Sampling settings of an output row (sample.wgsl).
Sample_Row :: struct {
    temperature: f32, // 0: argmax
    min_p:       f32,
    seed:        u32,
    step:        u32,
}
#assert(size_of(Sample_Row) == 16)

// Decisions: an output row may only pick among up to MAX_CHOICES tokens
// (sample.wgsl). Per row: [count, token 0, token 1, ...]; count 0 = any token.
CHOICE_STRIDE :: 16
MAX_CHOICES   :: CHOICE_STRIDE - 1
Choice_Row    :: [CHOICE_STRIDE]u32

// Penalties of an output row (sample.wgsl): [count, repeat penalty (f32 bits),
// 0, 0, then count pairs of (token | PENALTY_SEEN for the repeat penalty, f32
// bits of a value to subtract)]. count 0 = none.
PENALTY_SEEN       :: u32(1) << 31
PENALTY_HEADER     :: 4
PENALTY_STRIDE     :: 512
MAX_PENALTY_TOKENS :: (PENALTY_STRIDE - PENALTY_HEADER) / 2
Penalty_Row        :: [PENALTY_STRIDE]u32

// Uploads a pass's row table. `outputs` lists the rows (indices into `rows`)
// that get logits, in the order of the logits rows; `sampling` (optional) has
// one entry per output (none: argmax), `choices` (optional) the allowed tokens
// per output (none: any). The upload is a queue write that lands before the
// next submit: a pass may span several submits, but its tables must not be
// uploaded again until it finished.
gpu_pass_upload :: proc(c: ^Gpu_Context, rows: []Pass_Row, outputs: []int, sampling: []Sample_Row = nil, choices: []Choice_Row = nil,
                        penalties: []Penalty_Row = nil) {
    assert(len(rows) > 0 && len(rows) <= c.max_rows && len(outputs) <= len(rows) && len(outputs) <= c.slots)
    queue := renderer.get_queue()
    info := [4]u32{u32(len(rows)), u32(len(outputs)), 0, 0}
    wgpu.QueueWriteBuffer(queue, c.info, 0, &info, size_of(info))
    table := make([][4]u32, len(rows), context.temp_allocator)
    for r, i in rows {
        assert(r.pos < c.n_ctx && r.slot < c.slots)
        table[i] = {u32(r.token), u32(r.pos), u32(r.slot), 0}
    }
    wgpu.QueueWriteBuffer(queue, c.rows, 0, raw_data(table), uint(len(table) * 16))
    if len(outputs) > 0 {
        index := make([]u32, len(outputs), context.temp_allocator)
        for o, i in outputs {
            index[i] = u32(o)
        }
        wgpu.QueueWriteBuffer(queue, c.out_index, 0, raw_data(index), uint(len(index) * 4))
        samp := make([]Sample_Row, len(outputs), context.temp_allocator)
        copy(samp, sampling)
        wgpu.QueueWriteBuffer(queue, c.samp, 0, raw_data(samp), uint(len(samp) * size_of(Sample_Row)))
        allowed := make([]Choice_Row, len(outputs), context.temp_allocator)
        copy(allowed, choices)
        wgpu.QueueWriteBuffer(queue, c.choices, 0, raw_data(allowed), uint(len(allowed) * size_of(Choice_Row)))
        // Penalties: only the header of rows without any (most passes), whole rows otherwise.
        for i in 0..<len(outputs) {
            if i < len(penalties) && penalties[i][0] > 0 {
                wgpu.QueueWriteBuffer(queue, c.penalties, u64(i * size_of(Penalty_Row)), &penalties[i], size_of(Penalty_Row))
            } else {
                none := [PENALTY_HEADER]u32{}
                wgpu.QueueWriteBuffer(queue, c.penalties, u64(i * size_of(Penalty_Row)), &none, size_of(none))
            }
        }
    }
}

// Estimated memory traffic of dispatch `i` for a pass of `rows` / `outputs`
// rows whose average position (+1) is `positions`.
gpu_dispatch_cost :: proc(c: ^Gpu_Context, i: int, rows: int, outputs: int, positions: f64) -> f64 {
    d := &c.graph[i]
    n := rows if d.rows_sel == ROWS_ALL else outputs
    if n == 0 {
        return 0
    }
    fixed := d.cost_fixed
    tiled := n >= TILED_MIN_ROWS && d.tiled_pipeline != nil
    if d.grid == .Matmul {
        tile := d.tiled_rows if tiled else MATMUL_ROWS
        fixed *= f64((n + tile - 1) / tile) // weights are read once per tile of rows
    }
    per_row := d.cost_row * (positions if d.per_position else 1)
    if tiled && d.per_position {
        per_row /= f64(ATTENTION_QUERIES) // keys and values read once per block of queries
    }
    return fixed + f64(n) * per_row
}

// Records dispatches [first, last) of the pass into a compute pass.
gpu_pass_encode :: proc(c: ^Gpu_Context, pass: wgpu.ComputePassEncoder, rows: int, outputs: int, first := 0, last := -1) {
    last := last if last >= 0 else len(c.graph)
    for d in c.graph[first:last] {
        n := rows if d.rows_sel == ROWS_ALL else outputs
        if n == 0 {
            continue
        }
        x, y: u32 = 1, 1
        pipeline, bind_group := d.pipeline, d.bind_group
        switch d.grid {
        case .Threads:
            x = u32((n * d.per_row + WORKGROUP - 1) / WORKGROUP)
        case .Matmul:
            x = u32((d.per_row + MATMUL_OUTS - 1) / MATMUL_OUTS)
            y = u32((n + MATMUL_ROWS - 1) / MATMUL_ROWS)
            if n <= 4 && d.small[0].pipeline != nil {
                small := d.small[0 if n == 1 else (1 if n == 2 else 2)]
                pipeline, bind_group = small.pipeline, small.bind_group
                x = u32((d.per_row + small.outs - 1) / small.outs)
            }
        case .Workgroups:
            x = u32(n * d.per_row)
        case .Heads_Rows:
            x = u32(d.per_row)
            y = u32(n)
        }
        if n >= TILED_MIN_ROWS && d.tiled_pipeline != nil {
            pipeline, bind_group = d.tiled_pipeline, d.tiled_bind_group
            x = u32(d.tiled_x)
            y = u32((n + d.tiled_rows - 1) / d.tiled_rows)
            if n >= WIDE_MIN_ROWS && d.wide_pipeline != nil {
                pipeline, bind_group = d.wide_pipeline, d.wide_bind_group
                x = u32(d.wide_x)
            }
        }
        assert(x <= 65535 && y <= 65535)
        wgpu.ComputePassEncoderSetPipeline(pass, pipeline)
        wgpu.ComputePassEncoderSetBindGroup(pass, 0, bind_group)
        wgpu.ComputePassEncoderDispatchWorkgroups(pass, x, y, 1)
    }
}

// Runs one whole pass now and waits for it (tests / tools: stalls the frame).
// Returns the logits of the output rows (len(outputs) * vocab), temp allocated.
gpu_forward_blocking :: proc(c: ^Gpu_Context, rows: []Pass_Row, outputs: []int) -> []f32 {
    gpu_pass_upload(c, rows, outputs)
    device := renderer.get_device()
    encoder := wgpu.DeviceCreateCommandEncoder(device, nil)
    pass := wgpu.CommandEncoderBeginComputePass(encoder, nil)
    gpu_pass_encode(c, pass, len(rows), len(outputs))
    wgpu.ComputePassEncoderEnd(pass)
    wgpu.ComputePassEncoderRelease(pass)
    commands := wgpu.CommandEncoderFinish(encoder, nil)
    wgpu.QueueSubmit(renderer.get_queue(), {commands})
    wgpu.CommandBufferRelease(commands)
    wgpu.CommandEncoderRelease(encoder)
    if len(outputs) == 0 {
        wgpu.DevicePoll(device, true)
        return nil
    }
    logits := make([]f32, len(outputs) * c.m.hp.n_vocab, context.temp_allocator)
    read_buffer_blocking(c.logits, 0, ([^]u8)(raw_data(logits))[:len(logits) * 4])
    return logits
}
