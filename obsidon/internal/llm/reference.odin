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

// CPU reference forward pass: plain f32 code, one token at a time, written to
// be read and trusted rather than fast. It checks the GPU kernels and is
// itself checked against llama.cpp run in f32 (examples/llm --reference-test):
// it agrees to ~0.001 nats. Against llama.cpp's default CPU path the gap is
// ~0.3 nats, which is llama.cpp's own rounding (8-bit activations, f16 KV):
// it moves by 0.2 nats between its own flash attention settings.
// Weights are read from the GGUF file into RAM (raw blocks) for this.

import "base:runtime"

import "core:log"
import "core:math"
import "core:os"
import "core:thread"

Ref_Weight :: struct {
    type: Ggml_Type,
    dims: [4]int,
    raw:  []u8,
}

Reference :: struct {
    m:       ^Model,
    weights: map[string]Ref_Weight,
    n_ctx:   int,
    // KV cache per layer: [position][kv head][head dim]
    k_cache: [][]f32,
    v_cache: [][]f32,
    pool:    thread.Pool,
    threads: int,
}

reference_create :: proc(m: ^Model, n_ctx: int) -> (r: ^Reference, ok: bool) {
    if m.arch != .Qwen3 {
        log.errorf("llm: no reference forward pass for '%s'", m.arch_name)
        return nil, false
    }
    r = new(Reference)
    r.m = m
    r.n_ctx = n_ctx
    f, err := os.open(m.gguf.path)
    if err != nil {
        free(r)
        return nil, false
    }
    defer os.close(f)
    for &t in m.gguf.tensors {
        buf: [dynamic]u8
        if !gguf_read_tensor(&m.gguf, f, &t, &buf) {
            delete(buf)
            reference_destroy(r)
            return nil, false
        }
        r.weights[t.name] = Ref_Weight{type = t.type, dims = t.dims, raw = buf[:]}
    }
    hp := &m.hp
    r.k_cache = make([][]f32, hp.n_layer)
    r.v_cache = make([][]f32, hp.n_layer)
    for l in 0..<hp.n_layer {
        r.k_cache[l] = make([]f32, n_ctx * hp.n_head_kv[l] * hp.head_dim_k)
        r.v_cache[l] = make([]f32, n_ctx * hp.n_head_kv[l] * hp.head_dim_v)
    }
    r.threads = max(1, min(os.get_processor_core_count(), 16))
    thread.pool_init(&r.pool, context.allocator, r.threads)
    thread.pool_start(&r.pool)
    return r, true
}

reference_destroy :: proc(r: ^Reference) {
    if r.threads > 0 {
        thread.pool_join(&r.pool)
        thread.pool_destroy(&r.pool)
    }
    for _, w in r.weights {
        delete(w.raw)
    }
    delete(r.weights)
    for l in 0..<len(r.k_cache) {
        delete(r.k_cache[l])
        delete(r.v_cache[l])
    }
    delete(r.k_cache)
    delete(r.v_cache)
    free(r)
}

@(private)
ref_weight :: proc(r: ^Reference, name: string) -> ^Ref_Weight {
    if w, found := &r.weights[name]; found {
        return w
    }
    log.panicf("llm reference: missing tensor %s", name)
}

@(private)
layer_weight :: proc(r: ^Reference, layer: int, name: string) -> ^Ref_Weight {
    buf: [64]u8
    return ref_weight(r, bprint_layer(buf[:], layer, name))
}

@(private)
bprint_layer :: proc(buf: []u8, layer: int, name: string) -> string {
    n := copy(buf, "blk.")
    if layer >= 10 {
        buf[n] = u8('0' + layer / 10)
        n += 1
    }
    buf[n] = u8('0' + layer % 10)
    n += 1
    buf[n] = '.'
    n += 1
    n += copy(buf[n:], name)
    return string(buf[:n])
}

// Dot product of row `row` of `w` with `x` (len = row length).
@(private)
row_dot :: proc(w: ^Ref_Weight, row: int, x: []f32) -> f32 {
    n := w.dims[0]
    #partial switch w.type {
    case .Q8_0:
        blocks := n / 32
        base := row * blocks * 34
        sum: f32
        for b in 0..<blocks {
            block := w.raw[base + b * 34:]
            d := f16_to_f32(u16(block[0]) | u16(block[1]) << 8)
            s: f32
            xb := x[b * 32:]
            for j in 0..<32 {
                s += f32(i8(block[2 + j])) * xb[j]
            }
            sum += d * s
        }
        return sum
    case:
        // A stack buffer: this runs on thread pool workers, whose temp
        // allocator isn't set up (the allocation came back empty).
        chunk: [256]f32
        sum: f32
        for j0 := 0; j0 < n; j0 += len(chunk) {
            m := min(len(chunk), n - j0)
            dequantize(w.type, w.raw, row * n + j0, chunk[:m])
            for j in 0..<m {
                sum += chunk[j] * x[j0 + j]
            }
        }
        return sum
    }
}

@(private)
Matvec_Task :: struct {
    w:     ^Ref_Weight,
    x:     []f32,
    out:   []f32,
    first: int,
    last:  int,
}

// out[o] = sum_i W[o, i] * x[i], rows split across the thread pool.
@(private)
matvec :: proc(r: ^Reference, w: ^Ref_Weight, x: []f32, out: []f32) {
    assert(len(x) == w.dims[0] && len(out) == w.dims[1])
    rows := w.dims[1]
    run :: proc(t: ^Matvec_Task) {
        for o in t.first..<t.last {
            t.out[o] = row_dot(t.w, o, t.x)
        }
    }
    if rows < 256 || r.threads <= 1 {
        t := Matvec_Task{w = w, x = x, out = out, first = 0, last = rows}
        run(&t)
        return
    }
    tasks := make([]Matvec_Task, r.threads, context.temp_allocator)
    chunk := (rows + r.threads - 1) / r.threads
    for i in 0..<r.threads {
        tasks[i] = Matvec_Task{w = w, x = x, out = out, first = min(i * chunk, rows), last = min((i + 1) * chunk, rows)}
        thread.pool_add_task(&r.pool, context.allocator, proc(task: thread.Task) {
            run((^Matvec_Task)(task.data))
        }, &tasks[i])
    }
    for thread.pool_num_outstanding(&r.pool) > 0 {
        thread.yield()
    }
    for {
        _, got := thread.pool_pop_done(&r.pool)
        if !got {
            break
        }
    }
}

@(private)
rms_norm :: proc(x: []f32, weight: ^Ref_Weight, eps: f32, out: []f32) {
    ss: f64
    for v in x {
        ss += f64(v) * f64(v)
    }
    scale := f32(1 / math.sqrt(ss / f64(len(x)) + f64(eps)))
    w := make([]f32, len(x), context.temp_allocator)
    dequantize(weight.type, weight.raw, 0, w)
    for i in 0..<len(x) {
        out[i] = x[i] * scale * w[i]
    }
}

// NEOX rotary embedding: pairs (i, i + dims/2) of the first `dims` values.
@(private)
rope_neox :: proc(x: []f32, pos: int, dims: int, base: f32) {
    half := dims / 2
    for i in 0..<half {
        theta := f64(pos) * math.pow(f64(base), -2 * f64(i) / f64(dims))
        c, s := f32(math.cos(theta)), f32(math.sin(theta))
        a, b := x[i], x[i + half]
        x[i] = a * c - b * s
        x[i + half] = a * s + b * c
    }
}

@(private)
silu :: #force_inline proc(x: f32) -> f32 {
    return x / (1 + math.exp(-x))
}

// Runs `token` at position `pos` (positions 0..pos-1 must have run before)
// and writes the logits (len = vocab).
reference_forward :: proc(r: ^Reference, token: Token, pos: int, logits: []f32) {
    runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()
    m := r.m
    hp := &m.hp
    assert(pos < r.n_ctx)
    d := hp.n_embd
    hd := hp.head_dim_k
    temp := context.temp_allocator

    x := make([]f32, d, temp)
    embd := ref_weight(r, "token_embd.weight")
    dequantize(embd.type, embd.raw, int(token) * d, x)
    h := make([]f32, d, temp)

    for l in 0..<hp.n_layer {
        n_head, n_kv := hp.n_head[l], hp.n_head_kv[l]
        group := n_head / n_kv

        // Attention
        rms_norm(x, layer_weight(r, l, "attn_norm.weight"), hp.rms_eps, h)
        q := make([]f32, n_head * hd, temp)
        k := make([]f32, n_kv * hd, temp)
        v := make([]f32, n_kv * hp.head_dim_v, temp)
        matvec(r, layer_weight(r, l, "attn_q.weight"), h, q)
        matvec(r, layer_weight(r, l, "attn_k.weight"), h, k)
        matvec(r, layer_weight(r, l, "attn_v.weight"), h, v)
        q_norm := layer_weight(r, l, "attn_q_norm.weight")
        k_norm := layer_weight(r, l, "attn_k_norm.weight")
        for i in 0..<n_head {
            head := q[i * hd:(i + 1) * hd]
            rms_norm(head, q_norm, hp.rms_eps, head)
            rope_neox(head, pos, hp.rope_dims, hp.rope_base)
        }
        for i in 0..<n_kv {
            head := k[i * hd:(i + 1) * hd]
            rms_norm(head, k_norm, hp.rms_eps, head)
            rope_neox(head, pos, hp.rope_dims, hp.rope_base)
        }
        copy(r.k_cache[l][pos * n_kv * hd:], k)
        copy(r.v_cache[l][pos * n_kv * hp.head_dim_v:], v)

        attn := make([]f32, n_head * hp.head_dim_v, temp)
        scores := make([]f32, pos + 1, temp)
        scale := 1 / math.sqrt(f32(hd))
        for i in 0..<n_head {
            kv := i / group
            qh := q[i * hd:(i + 1) * hd]
            best := f32(-math.F32_MAX)
            for p in 0..=pos {
                kh := r.k_cache[l][(p * n_kv + kv) * hd:]
                s: f32
                for j in 0..<hd {
                    s += qh[j] * kh[j]
                }
                scores[p] = s * scale
                best = max(best, scores[p])
            }
            sum: f32
            for p in 0..=pos {
                scores[p] = math.exp(scores[p] - best)
                sum += scores[p]
            }
            out := attn[i * hp.head_dim_v:(i + 1) * hp.head_dim_v]
            for p in 0..=pos {
                vh := r.v_cache[l][(p * n_kv + kv) * hp.head_dim_v:]
                wgt := scores[p] / sum
                for j in 0..<hp.head_dim_v {
                    out[j] += wgt * vh[j]
                }
            }
        }
        o := make([]f32, d, temp)
        matvec(r, layer_weight(r, l, "attn_output.weight"), attn, o)
        for i in 0..<d {
            x[i] += o[i]
        }

        // Feed forward (SwiGLU)
        rms_norm(x, layer_weight(r, l, "ffn_norm.weight"), hp.rms_eps, h)
        gate := make([]f32, hp.n_ff, temp)
        up := make([]f32, hp.n_ff, temp)
        matvec(r, layer_weight(r, l, "ffn_gate.weight"), h, gate)
        matvec(r, layer_weight(r, l, "ffn_up.weight"), h, up)
        for i in 0..<hp.n_ff {
            gate[i] = silu(gate[i]) * up[i]
        }
        matvec(r, layer_weight(r, l, "ffn_down.weight"), gate, o)
        for i in 0..<d {
            x[i] += o[i]
        }
    }

    rms_norm(x, ref_weight(r, "output_norm.weight"), hp.rms_eps, h)
    output := r.weights["output.weight"] or_else r.weights["token_embd.weight"] // tied embeddings
    matvec(r, &output, h, logits)
}
