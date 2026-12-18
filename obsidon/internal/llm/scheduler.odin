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

// Requests and the per-frame scheduler.
//
// Requests wait in a queue until a sequence slot (a KV cache region) is free.
// Running requests share forward passes (continuous batching): each pass
// takes the next prompt chunk of requests still reading their prompt and one
// row for every request that is generating. A pass is spread over frames:
// every frame encodes as many of its dispatches as fit the GPU time budget
// and submits them after the frame's rendering. The last slice samples the
// next tokens on the GPU and copies them to a mappable buffer; the map
// completes in a later frame and the pass's tokens are handed out. Nothing
// waits on the GPU: frame() only polls.

import "core:log"
import "core:math"
import "core:slice"
import "core:time"

import "vendor:wgpu"

import "../renderer"

PASS_ROWS :: 128 // rows per forward pass (prompt chunks + one per generating request); prompts read
                 // fastest in big passes (tiled kernels: 641 tokens/s at 64 rows, 804 at 128)

Status :: enum u8 {
    Invalid,   // no such request (released, or a zero handle)
    Queued,    // waiting for a sequence slot
    Running,   // reading its prompt or generating
    Done,      // finished: end of turn, max_tokens or the context is full
    Cancelled,
    Failed,    // prompt too long for the context, or the model can't run
}

Params :: struct {
    max_tokens:  int, // reply length limit (0: 128)
    temperature: f32, // 0: always the most likely token
    min_p:       f32, // drop tokens less likely than min_p x the best one
    seed:        u64,
    // Penalties on tokens already seen (applied to the logits before the
    // temperature, like llama.cpp; not for decisions). Seen: the reply so far,
    // the tokens of `penalty_text` and the last `penalty_last_n` prompt tokens -
    // at most MAX_PENALTY_TOKENS different ones, the reply's first.
    repeat_penalty:    f32,    // > 1: a seen token's logit is divided by it (positive) or multiplied (negative); 0 / 1: off
    presence_penalty:  f32,    // subtracted once from a seen token's logit
    frequency_penalty: f32,    // subtracted per time a token was seen
    penalty_last_n:    int,    // the prompt's last N tokens count as seen (0: none)
    penalty_text:      string, // text the reply shouldn't copy (tokenized when queued; not kept)
    // DRY ("don't repeat yourself", llama.cpp's): a token that would continue a
    // run of n >= dry_allowed_length tokens repeated from the reply so far or
    // penalty_text loses dry_multiplier x dry_base^(n - dry_allowed_length) -
    // common words stay free, copied phrases get cut off after a few tokens.
    dry_multiplier:     f32, // 0: off (llama.cpp suggests 0.8)
    dry_base:           f32, // 0: 1.75
    dry_allowed_length: int, // 0: 2
    // Prefix reuse: a request without a real match in any slot (MIN_PREFIX_REUSE
    // tokens) takes the free slot with the lowest cache priority, then the least
    // recently used - so one-off prompts don't push out prompts that come back
    // (a fixed instruction, a conversation that grows).
    cache_priority:     int,
}

MIN_PREFIX_REUSE :: 16 // a shorter common start (the chat template's first tokens) isn't worth keeping a slot over

DEFAULT_PARAMS :: Params{max_tokens = 128, temperature = 0.7, min_p = 0.05}

Request :: struct {
    generation:  u32,  // bumped on reuse: stale handles see .Invalid
    in_use:      bool, // not released
    status:      Status,
    params:      Params,
    prompt:      [dynamic]Token,
    prompt_done: int,  // prompt tokens already in the KV cache
    output:      [dynamic]Token,
    text:        [dynamic]u8,
    slot:        int,  // sequence slot while running, else -1
    // Decisions (decide): the allowed first tokens; the answer is one of them
    choices:     [dynamic]Token,
    choice:      int,  // index into choices once done, else -1
    probs:       [MAX_CHOICES]f32,
    penalty:     [dynamic]Token, // the tokens of params.penalty_text
    // Timing (request_info)
    reused:      int,       // prompt tokens found in the slot's KV cache
    queued_at:   time.Tick,
    admitted_at: time.Tick, // got a slot
    first_at:    time.Tick, // first output token back
    done_at:     time.Tick,
}

// Where a request's time went (seconds; 0 while that phase hasn't ended).
Request_Info :: struct {
    prompt_tokens: int,
    reused_tokens: int, // of them, found in a slot's KV cache (prefix reuse): not read again
    output_tokens: int,
    wait:          f64, // queued until a slot was free
    prompt:        f64, // reading the prompt, until the first output token
    generate:      f64, // the rest of the reply
}

Handle :: struct {
    model:      ^Model,
    index:      u32,
    generation: u32,
}

Stats :: struct {
    queued:           int,
    running:          int,
    generated_tokens: int, // since load
    prompt_tokens:    int, // read (prefix reuse skips some)
    reused_tokens:    int, // prompt tokens found in a slot's KV cache, not read again
    passes:           int,
    gpu_ms_frame:     f32, // measured GPU time of the last timed frame slice
    budget_ms:        f32, // the frame budget in use (adaptive or fixed)
    frame_ms_idle:    f32, // frame time without inference (adaptive budget's reference)
    frame_ms_busy:    f32, // frame time with inference
    frames_encoding:  int, // frames that submitted work of a pass
    frames_reading:   int, // frames that only waited for a pass's tokens to come back
    tokens_per_second: f32, // generated tokens, recent average
    work_bytes:       int,  // KV cache + activations on the GPU
}

@(private)
Phase :: enum {
    Idle,     // no pass
    Encoding, // a pass is being encoded, slice by slice
    Reading,  // the pass's tokens are being copied back
}

// Timing one frame slice. The timestamps are resolved only once the GPU said
// the slice's work is done: resolving earlier reads unwritten queries on some
// drivers (seen on AMD / Vulkan: most readings came back empty or stale).
@(private)
Timing :: enum {
    Idle,      // free to time the next slice
    Written,   // a timed slice was submitted, waiting for its work to finish
    Resolving, // resolve + copy submitted, waiting for the map
}

Scheduler :: struct {
    gpu:        ^Gpu_Context,
    requests:   [dynamic]Request,
    queue:      [dynamic]int, // waiting request indices, oldest first
    slot_owner: []int,        // request per sequence slot, -1 free
    slot_cache: [][dynamic]Token, // per slot: the tokens its KV cache holds (positions 0 ..)
    slot_used:  []int,        // per slot: the pass that last wrote it (least recently used goes first)
    slot_priority: []int,     // per slot: the cache priority of the request that last held it

    // The pass in flight
    phase:         Phase,
    rows:          [dynamic]Pass_Row,
    outputs:       [dynamic]int, // row index per output
    output_req:    [dynamic]int, // request per output
    next_dispatch: int,

    // Token readback: PASS_ROWS u32 tokens, then CHOICE_STRIDE f32
    // probabilities per output row
    tokens_staging: wgpu.Buffer,
    map_done:       bool,
    map_ok:         bool,

    // GPU time per frame slice (timestamp queries), the budget's calibration
    timing:          Timing,
    query_set:       wgpu.QuerySet,
    query_resolve:   wgpu.Buffer,
    query_staging:   wgpu.Buffer,
    work_done:       bool, // the timed slice finished on the GPU
    query_done:      bool, // its timestamps are mapped
    query_ok:        bool,
    query_estimate:  f64,  // estimated ns of the timed slice
    query_rows:      int,  // rows of its pass (picks the cost scale)
    last_tick:       u64,  // end of the last good reading: older readings are stale
    timestamp_period: f32,
    // Learned cost scales (ns per byte of estimated traffic): small passes are
    // bound by memory bandwidth, big prompt passes more by arithmetic.
    ns_per_byte:     [2]f64,

    stats:      Stats,
    rate_time:  time.Time,
    rate_count: int,

    // Adaptive frame budget (adapt_budget)
    budget_ms:   f32,
    ceiling_ms:  f32,      // after a cut: growth stops here for a while
    last_frame:  time.Time,
    idle_ms:     f64,      // frame interval EMAs
    busy_ms:     f64,
    busy_frames: int,
}

scheduler_create :: proc(m: ^Model) -> (s: ^Scheduler, ok: bool) {
    gpu := gpu_context_create(m, PASS_ROWS, m.settings.max_sequences, m.settings.context_size) or_return
    s = new(Scheduler)
    s.gpu = gpu
    s.slot_owner = make([]int, m.settings.max_sequences)
    s.slot_cache = make([][dynamic]Token, m.settings.max_sequences)
    s.slot_priority = make([]int, m.settings.max_sequences)
    s.slot_used = make([]int, m.settings.max_sequences)
    for &o in s.slot_owner do o = -1
    device := renderer.get_device()
    s.tokens_staging = wgpu.DeviceCreateBuffer(device, &wgpu.BufferDescriptor{
        label = "llm tokens readback", size = PASS_ROWS * 4 + PASS_ROWS * CHOICE_STRIDE * 4, usage = {.MapRead, .CopyDst},
    })
    if renderer.has_timestamps() {
        s.query_set = wgpu.DeviceCreateQuerySet(device, &wgpu.QuerySetDescriptor{label = "llm timing", type = .Timestamp, count = 2})
        s.query_resolve = wgpu.DeviceCreateBuffer(device, &wgpu.BufferDescriptor{
            label = "llm timing resolve", size = 16, usage = {.QueryResolve, .CopySrc},
        })
        s.query_staging = wgpu.DeviceCreateBuffer(device, &wgpu.BufferDescriptor{
            label = "llm timing readback", size = 16, usage = {.MapRead, .CopyDst},
        })
        s.timestamp_period = wgpu.QueueGetTimestampPeriod(renderer.get_queue())
    }
    s.ns_per_byte = {1.0 / 20.0, 1.0 / 20.0} // 20 GB/s until measured
    s.stats.work_bytes = gpu.gpu_bytes
    s.rate_time = time.now()
    s.budget_ms = m.settings.frame_budget_ms
    s.ceiling_ms = max(m.settings.max_frame_budget_ms, m.settings.frame_budget_ms)
    return s, true
}

scheduler_destroy :: proc(s: ^Scheduler) {
    // Wait for mappings in flight before freeing what their callbacks write.
    device := renderer.get_device()
    for (s.phase == .Reading && !s.map_done) || (s.timing == .Written && !s.work_done) || (s.timing == .Resolving && !s.query_done) {
        wgpu.DevicePoll(device, true)
        wgpu.InstanceProcessEvents(renderer.get_instance())
    }
    for &r in s.requests {
        delete(r.prompt)
        delete(r.output)
        delete(r.text)
        delete(r.choices)
        delete(r.penalty)
    }
    delete(s.requests)
    delete(s.queue)
    delete(s.slot_owner)
    for c in s.slot_cache {
        delete(c)
    }
    delete(s.slot_cache)
    delete(s.slot_priority)
    delete(s.slot_used)
    delete(s.rows)
    delete(s.outputs)
    delete(s.output_req)
    release :: proc(b: wgpu.Buffer) {
        if b != nil {
            wgpu.BufferDestroy(b)
            wgpu.BufferRelease(b)
        }
    }
    release(s.tokens_staging)
    release(s.query_resolve)
    release(s.query_staging)
    if s.query_set != nil {
        wgpu.QuerySetRelease(s.query_set) // (wgpu-native: Destroy + Release removes it twice)
    }
    gpu_context_destroy(s.gpu)
    free(s)
}

// ---------------------------------------------------------------------------
// Requests
// ---------------------------------------------------------------------------

// Queues a request; returns at once. A zero handle when the model can't run.
generate :: proc(m: ^Model, prompt: string, params := DEFAULT_PARAMS) -> Handle {
    return queue_request(m, prompt, params, nil)
}

// Queues a decision: the reply's first token, restricted to the first tokens
// of `answers` (at most MAX_CHOICES, all different, e.g. "A", "B", "C"). One
// forward pass over the prompt, no generation loop. Temperature 0: the most
// likely answer; above 0: an answer drawn by its probability (seeded).
decide :: proc(m: ^Model, prompt: string, answers: []string, params := Params{}) -> Handle {
    return queue_request(m, prompt, params, answers)
}

@(private)
queue_request :: proc(m: ^Model, prompt: string, params: Params, answers: []string) -> Handle {
    s := m.sched
    if s == nil {
        return {}
    }
    index := -1
    for &r, i in s.requests {
        if !r.in_use {
            index = i
            break
        }
    }
    if index < 0 {
        append(&s.requests, Request{})
        index = len(s.requests) - 1
    }
    r := &s.requests[index]
    r.generation += 1
    r.in_use = true
    r.params = params
    if r.params.max_tokens <= 0 {
        r.params.max_tokens = DEFAULT_PARAMS.max_tokens
    }
    clear(&r.prompt)
    clear(&r.output)
    clear(&r.text)
    clear(&r.choices)
    clear(&r.penalty)
    r.params.penalty_text = ""
    if params.penalty_text != "" {
        tokenize(&m.tokenizer, params.penalty_text, &r.penalty, add_bos = false)
    }
    r.choice = -1
    r.probs = {}
    r.prompt_done = 0
    r.slot = -1
    r.reused = 0
    r.queued_at = time.tick_now()
    r.admitted_at, r.first_at, r.done_at = {}, {}, {}
    tokenize(&m.tokenizer, prompt, &r.prompt, add_bos = m.tokenizer.add_bos)
    answers_ok := true
    if answers != nil {
        r.params.max_tokens = 1
        first := make([dynamic]Token, context.temp_allocator)
        for a in answers {
            clear(&first)
            tokenize(&m.tokenizer, a, &first, add_bos = false)
            if len(first) == 0 || slice.contains(r.choices[:], first[0]) {
                log.warnf("llm: decision answer %q is empty or starts like another one", a)
                answers_ok = false
                break
            }
            append(&r.choices, first[0])
        }
        if len(answers) == 0 || len(answers) > MAX_CHOICES {
            log.warnf("llm: a decision needs 1..%d answers, got %d", MAX_CHOICES, len(answers))
            answers_ok = false
        }
    }
    if !answers_ok {
        r.status = .Failed
    } else if len(r.prompt) == 0 || len(r.prompt) >= s.gpu.n_ctx {
        log.warnf("llm: prompt of %d tokens doesn't fit the context (%d)", len(r.prompt), s.gpu.n_ctx)
        r.status = .Failed
    } else {
        r.status = .Queued
        append(&s.queue, index)
    }
    return Handle{model = m, index = u32(index), generation = r.generation}
}

@(private)
request_of :: proc(h: Handle) -> ^Request {
    if h.model == nil || h.model.sched == nil || int(h.index) >= len(h.model.sched.requests) {
        return nil
    }
    r := &h.model.sched.requests[h.index]
    return r if r.in_use && r.generation == h.generation else nil
}

request_info :: proc(h: Handle) -> (info: Request_Info) {
    r := request_of(h)
    if r == nil {
        return
    }
    span :: proc(a, b: time.Tick) -> f64 {
        return time.duration_seconds(time.tick_diff(a, b)) if a != {} && b != {} else 0
    }
    info.prompt_tokens = len(r.prompt)
    info.reused_tokens = r.reused
    info.output_tokens = len(r.output)
    info.wait = span(r.queued_at, r.admitted_at)
    info.prompt = span(r.admitted_at, r.first_at)
    info.generate = span(r.first_at, r.done_at)
    return
}

status :: proc(h: Handle) -> Status {
    r := request_of(h)
    return r.status if r != nil else .Invalid
}

// The reply so far, without a trailing partial UTF-8 character. Valid until
// the request changes (next frame) or is released.
text :: proc(h: Handle) -> string {
    r := request_of(h)
    if r == nil {
        return ""
    }
    n := len(r.text)
    // Cut an unfinished multi-byte character at the end.
    for back := 1; back <= min(3, n); back += 1 {
        b := r.text[n - back]
        if b & 0xC0 != 0x80 { // lead byte (or ASCII)
            need := 1 if b < 0x80 else (2 if b & 0xE0 == 0xC0 else (3 if b & 0xF0 == 0xE0 else 4))
            if need > back {
                n -= back
            }
            break
        }
    }
    return string(r.text[:n])
}

// The decision's answer: an index into the answers, -1 until it is done.
choice :: proc(h: Handle) -> int {
    r := request_of(h)
    return r.choice if r != nil && r.status == .Done else -1
}

// The answers' probabilities (the model's softmax over just those tokens);
// empty until the decision is done. Valid until the request is released.
choice_probs :: proc(h: Handle) -> []f32 {
    r := request_of(h)
    if r == nil || r.status != .Done || len(r.choices) == 0 {
        return nil
    }
    return r.probs[:len(r.choices)]
}

tokens_generated :: proc(h: Handle) -> int {
    r := request_of(h)
    return len(r.output) if r != nil else 0
}

cancel :: proc(h: Handle) {
    r := request_of(h)
    if r == nil || (r.status != .Queued && r.status != .Running) {
        return
    }
    s := h.model.sched
    if r.status == .Queued {
        for i := 0; i < len(s.queue); i += 1 {
            if s.queue[i] == int(h.index) {
                ordered_remove(&s.queue, i)
                break
            }
        }
    }
    // The slot is free at once: a pass in flight skips rows whose slot has no
    // owner, and slots are only handed out between passes.
    r.status = .Cancelled
    r.done_at = time.tick_now()
    free_slot(s, r)
}

// Frees the request (cancels it if it still runs).
release :: proc(h: Handle) {
    r := request_of(h)
    if r == nil {
        return
    }
    cancel(h)
    r.in_use = false
}

@(private)
free_slot :: proc(s: ^Scheduler, r: ^Request) {
    if r.slot >= 0 {
        s.slot_owner[r.slot] = -1
        r.slot = -1
    }
}

// ---------------------------------------------------------------------------
// The frame step
// ---------------------------------------------------------------------------

scheduler_frame :: proc(m: ^Model) {
    s := m.sched
    if s == nil {
        return
    }
    adapt_budget(m, s)
    // Callbacks of finished mappings run in here; never waits.
    wgpu.DevicePoll(renderer.get_device(), false)
    wgpu.InstanceProcessEvents(renderer.get_instance())

    if s.timing == .Written && s.work_done {
        resolve_timing(s)
    } else if s.timing == .Resolving && s.query_done {
        read_timing(s)
    }
    if s.phase == .Reading && s.map_done {
        finish_pass(m, s)
    } else if s.phase == .Reading {
        s.stats.frames_reading += 1
    }
    if s.phase == .Idle {
        admit(m, s)
        start_pass(m, s)
    }
    if s.phase == .Encoding {
        encode_slice(m, s)
        s.stats.frames_encoding += 1
    }

    s.stats.queued = len(s.queue)
    s.stats.running = 0
    for o in s.slot_owner {
        if o >= 0 do s.stats.running += 1
    }
    if elapsed := time.duration_seconds(time.since(s.rate_time)); elapsed >= 1 {
        s.stats.tokens_per_second = f32(f64(s.rate_count) / elapsed)
        s.rate_count = 0
        s.rate_time = time.now()
    }
}

// The frame budget: fixed (frame_budget_ms), or adaptive - grows slowly
// while frames with inference stay within max_frame_slowdown of the frame
// time without it, is cut when they get slower. Under vsync a frame that
// misses the refresh doubles, so after a cut growth stops just below the
// budget that was too much, and that ceiling only rises again slowly.
@(private)
adapt_budget :: proc(m: ^Model, s: ^Scheduler) {
    now := time.now()
    dt := time.duration_milliseconds(time.diff(s.last_frame, now))
    first := s.last_frame == {}
    s.last_frame = now
    lo := m.settings.frame_budget_ms
    hi := m.settings.max_frame_budget_ms
    if hi <= lo || m.settings.max_frame_slowdown <= 0 {
        s.budget_ms = lo // fixed (llm_set_frame_budget may have changed it)
        s.stats.budget_ms = lo
        return
    }
    if first || dt <= 0 || dt > 250 {
        return // first frame, or a hitch (loading): not a frame time
    }
    busy := len(s.queue) > 0 || s.phase != .Idle
    for o in s.slot_owner {
        busy = busy || o >= 0
    }
    if !busy {
        s.idle_ms = dt if s.idle_ms == 0 else s.idle_ms * 0.95 + dt * 0.05
        s.busy_frames = 0
    } else {
        s.busy_ms = dt if s.busy_frames == 0 else s.busy_ms * 0.8 + dt * 0.2
        s.busy_frames += 1
        if s.idle_ms > 0 && s.busy_frames >= 8 && s.busy_frames % 4 == 0 {
            if s.busy_ms <= s.idle_ms * f64(1 + m.settings.max_frame_slowdown) {
                s.budget_ms = min(s.budget_ms + 0.1 * lo, s.ceiling_ms, hi)
            } else {
                s.ceiling_ms = max(s.budget_ms * 0.85, lo)
                s.budget_ms = max(s.budget_ms * 0.7, lo)
                s.busy_frames = 0 // let the frame time settle
            }
        }
    }
    s.ceiling_ms = min(s.ceiling_ms + 0.002 * lo, hi) // a cut is forgotten over a few seconds
    s.budget_ms = clamp(s.budget_ms, lo, hi)
    s.stats.budget_ms = s.budget_ms
    s.stats.frame_ms_idle = f32(s.idle_ms)
    s.stats.frame_ms_busy = f32(s.busy_ms)
}

// Queued requests take free slots, oldest first: the slot whose KV cache
// holds the longest start of the prompt (that part isn't read again; at least
// MIN_PREFIX_REUSE tokens), else the one with the lowest cache priority, then
// the least recently used. The prompt's last token is always read (its row
// gives the first output).
@(private)
admit :: proc(m: ^Model, s: ^Scheduler) {
    for len(s.queue) > 0 {
        index := s.queue[0]
        r := &s.requests[index]
        best, best_common, best_match := -1, -1, -1
        for slot in 0..<len(s.slot_owner) {
            if s.slot_owner[slot] >= 0 {
                continue
            }
            common := 0
            if !m.settings.no_prefix_reuse {
                cache := s.slot_cache[slot][:]
                for common < len(cache) && common < len(r.prompt) - 1 && cache[common] == r.prompt[common] {
                    common += 1
                }
            }
            match := common if common >= MIN_PREFIX_REUSE else 0
            better := best < 0 || match > best_match
            if best >= 0 && match == best_match {
                if match > 0 {
                    better = s.slot_used[slot] < s.slot_used[best]
                } else {
                    p, bp := s.slot_priority[slot], s.slot_priority[best]
                    better = p < bp || (p == bp && s.slot_used[slot] < s.slot_used[best])
                }
            }
            if better {
                best, best_common, best_match = slot, common, match
            }
        }
        if best < 0 {
            return // no free slot
        }
        ordered_remove(&s.queue, 0)
        r.slot = best
        r.status = .Running
        r.prompt_done = best_common
        r.reused = best_common
        r.admitted_at = time.tick_now()
        s.slot_priority[best] = r.params.cache_priority
        s.slot_owner[best] = index
        resize(&s.slot_cache[best], best_common) // later positions get overwritten
        s.stats.reused_tokens += best_common
    }
}

// Builds the next pass from the running requests and uploads its tables.
@(private)
start_pass :: proc(m: ^Model, s: ^Scheduler) {
    clear(&s.rows)
    clear(&s.outputs)
    clear(&s.output_req)
    sampling := make([dynamic]Sample_Row, context.temp_allocator)
    choices := make([dynamic]Choice_Row, context.temp_allocator)
    penalties := make([dynamic]Penalty_Row, context.temp_allocator)

    // Generating requests first (one row each, latency), then prompt chunks.
    for pass_kind in 0..<2 {
        for index, slot in s.slot_owner {
            if index < 0 || len(s.rows) >= PASS_ROWS {
                continue
            }
            r := &s.requests[index]
            prompt_left := len(r.prompt) - r.prompt_done
            if pass_kind == 0 && prompt_left == 0 {
                pos := len(r.prompt) + len(r.output) - 1
                append(&s.rows, Pass_Row{token = r.output[len(r.output) - 1], pos = pos, slot = slot})
                add_output(m, s, r, index, len(s.rows) - 1, &sampling, &choices, &penalties)
            } else if pass_kind == 1 && prompt_left > 0 {
                n := min(prompt_left, PASS_ROWS - len(s.rows))
                for i in 0..<n {
                    p := r.prompt_done + i
                    append(&s.rows, Pass_Row{token = r.prompt[p], pos = p, slot = slot})
                }
                if n == prompt_left { // the prompt's last token: sample the first reply token
                    add_output(m, s, r, index, len(s.rows) - 1, &sampling, &choices, &penalties)
                }
            }
        }
    }
    if len(s.rows) == 0 {
        return
    }
    gpu_pass_upload(s.gpu, s.rows[:], s.outputs[:], sampling[:], choices[:], penalties[:])
    s.next_dispatch = 0
    s.phase = .Encoding
}

@(private)
add_output :: proc(m: ^Model, s: ^Scheduler, r: ^Request, index: int, row: int, sampling: ^[dynamic]Sample_Row,
                   choices: ^[dynamic]Choice_Row, penalties: ^[dynamic]Penalty_Row) {
    append(&s.outputs, row)
    append(&s.output_req, index)
    append(sampling, Sample_Row{
        temperature = max(r.params.temperature, 0),
        min_p       = r.params.min_p,
        seed        = u32(r.params.seed) ~ u32(r.params.seed >> 32),
        step        = u32(len(r.output)),
    })
    allowed: Choice_Row
    allowed[0] = u32(len(r.choices))
    for t, i in r.choices {
        allowed[1 + i] = u32(t)
    }
    append(choices, allowed)
    append(penalties, penalty_row(m, r))
}

// The penalized tokens of a generating request (Params.repeat_penalty & co.):
// the seen ones - the reply first, then the penalty text, then the prompt's
// tail - marked for the repeat penalty, with presence + frequency + DRY folded
// into one value to subtract; end-of-turn tokens never (the reply must stop).
@(private)
penalty_row :: proc(m: ^Model, r: ^Request) -> (row: Penalty_Row) {
    p := r.params
    seen_on := (p.repeat_penalty > 0 && p.repeat_penalty != 1) || p.presence_penalty != 0 || p.frequency_penalty != 0
    if (!seen_on && p.dry_multiplier <= 0) || len(r.choices) > 0 {
        return
    }
    row[1] = transmute(u32)(p.repeat_penalty if p.repeat_penalty > 0 else 1)
    Entry :: struct {
        token: Token,
        seen:  bool,
        sub:   f32, // subtracted from the logit
    }
    entries := make([dynamic]Entry, context.temp_allocator)
    entry :: proc(entries: ^[dynamic]Entry, t: Token) -> ^Entry {
        for &e in entries {
            if e.token == t {
                return &e
            }
        }
        if len(entries) >= MAX_PENALTY_TOKENS {
            return nil
        }
        append(entries, Entry{token = t})
        return &entries[len(entries) - 1]
    }
    stop :: proc(m: ^Model, t: Token) -> bool {
        return t == m.tokenizer.eos || t == m.tokenizer.eot || t < 0
    }
    if p.dry_multiplier > 0 {
        dry(m, r, &entries)
    }
    if seen_on {
        sources := [3][]Token{r.output[:], r.penalty[:], r.prompt[max(len(r.prompt) - p.penalty_last_n, 0):]}
        for src in sources {
            for t in src {
                if stop(m, t) {
                    continue
                }
                if e := entry(&entries, t); e != nil {
                    e.sub += p.frequency_penalty + (0 if e.seen else p.presence_penalty)
                    e.seen = true
                }
            }
        }
    }
    for e, i in entries {
        row[PENALTY_HEADER + 2 * i] = u32(e.token) | (PENALTY_SEEN if e.seen else 0)
        row[PENALTY_HEADER + 2 * i + 1] = transmute(u32)e.sub
    }
    row[0] = u32(len(entries))
    return

    // DRY: for every place in the reply / the penalty text where the reply's
    // last n tokens occurred before, the token that followed them there.
    dry :: proc(m: ^Model, r: ^Request, entries: ^[dynamic]Entry) {
        p := r.params
        base := p.dry_base if p.dry_base > 0 else 1.75
        allowed := p.dry_allowed_length if p.dry_allowed_length > 0 else 2
        out := r.output[:]
        if len(out) == 0 {
            return
        }
        DRY_MAX_MATCH :: 40
        best := make(map[Token]int, 16, context.temp_allocator)
        // src[j] follows a run src[j-n .. j-1] == the reply's last n tokens.
        scan :: proc(src: []Token, out: []Token, self: bool, best: ^map[Token]int) {
            for j in 1..<len(src) {
                if self && j >= len(out) {
                    break // the reply itself: only earlier positions
                }
                n := 0
                for n < DRY_MAX_MATCH && n < j && n < len(out) && src[j - 1 - n] == out[len(out) - 1 - n] {
                    n += 1
                }
                if n > 0 && n > best[src[j]] {
                    best[src[j]] = n
                }
            }
        }
        scan(r.penalty[:], out, false, &best)
        scan(out, out, true, &best)
        for t, n in best {
            if n < allowed || stop(m, t) {
                continue
            }
            if e := entry(entries, t); e != nil {
                e.sub += p.dry_multiplier * math.pow(base, f32(n - allowed))
            }
        }
    }
}

// Encodes the next dispatches of the pass that fit this frame's budget and
// submits them. The last slice also copies the sampled tokens back.
@(private)
encode_slice :: proc(m: ^Model, s: ^Scheduler) {
    c := s.gpu
    rows, outputs := len(s.rows), len(s.outputs)
    scale := s.ns_per_byte[cost_class(rows)]
    positions: int
    for r in s.rows {
        positions += r.pos + 1
    }
    avg_positions := f64(positions) / f64(max(rows, 1))
    budget := f64(s.budget_ms) * 1e6 / scale // bytes this frame
    first := s.next_dispatch
    last := first
    spent: f64
    for last < len(c.graph) {
        cost := gpu_dispatch_cost(c, last, rows, outputs, avg_positions)
        if last > first && spent + cost > budget {
            break
        }
        spent += cost
        last += 1
    }

    device := renderer.get_device()
    encoder := wgpu.DeviceCreateCommandEncoder(device, nil)
    timed := s.query_set != nil && s.timing == .Idle
    writes := wgpu.PassTimestampWrites{querySet = s.query_set, beginningOfPassWriteIndex = 0, endOfPassWriteIndex = 1}
    pass := wgpu.CommandEncoderBeginComputePass(encoder, &wgpu.ComputePassDescriptor{
        label = "llm", timestampWrites = &writes if timed else nil,
    })
    gpu_pass_encode(c, pass, rows, outputs, first, last)
    wgpu.ComputePassEncoderEnd(pass)
    wgpu.ComputePassEncoderRelease(pass)

    done := last == len(c.graph)
    if done && outputs > 0 {
        wgpu.CommandEncoderCopyBufferToBuffer(encoder, c.tokens, 0, s.tokens_staging, 0, u64(outputs * 4))
        wgpu.CommandEncoderCopyBufferToBuffer(encoder, c.probs, 0, s.tokens_staging, PASS_ROWS * 4, u64(outputs * CHOICE_STRIDE * 4))
    }
    commands := wgpu.CommandEncoderFinish(encoder, nil)
    wgpu.QueueSubmit(renderer.get_queue(), {commands})
    wgpu.CommandBufferRelease(commands)
    wgpu.CommandEncoderRelease(encoder)

    if timed {
        s.timing = .Written
        s.work_done = false
        s.query_estimate = spent * scale
        s.query_rows = rows
        wgpu.QueueOnSubmittedWorkDone(renderer.get_queue(), {mode = .AllowProcessEvents, callback = on_work_done, userdata1 = s})
    }
    s.next_dispatch = last
    if done {
        s.phase = .Reading
        s.map_done = false
        if outputs > 0 {
            wgpu.BufferMapAsync(s.tokens_staging, {.Read}, 0, uint(PASS_ROWS * 4 + outputs * CHOICE_STRIDE * 4), {mode = .AllowProcessEvents, callback = on_tokens_map, userdata1 = s})
        } else {
            s.map_done = true // prompt chunk without outputs: nothing to read
            s.map_ok = true
        }
    }
}

@(private)
on_tokens_map :: proc "c" (status: wgpu.MapAsyncStatus, message: string, userdata1: rawptr, userdata2: rawptr) {
    s := (^Scheduler)(userdata1)
    s.map_done = true
    s.map_ok = status == .Success
}

@(private)
on_work_done :: proc "c" (status: wgpu.QueueWorkDoneStatus, message: string, userdata1: rawptr, userdata2: rawptr) {
    (^Scheduler)(userdata1).work_done = true
}

@(private)
on_query_map :: proc "c" (status: wgpu.MapAsyncStatus, message: string, userdata1: rawptr, userdata2: rawptr) {
    s := (^Scheduler)(userdata1)
    s.query_done = true
    s.query_ok = status == .Success
}

@(private)
cost_class :: proc(rows: int) -> int {
    return 0 if rows <= MATMUL_ROWS else 1
}

// The timed slice is done on the GPU: copy its timestamps back.
@(private)
resolve_timing :: proc(s: ^Scheduler) {
    encoder := wgpu.DeviceCreateCommandEncoder(renderer.get_device(), nil)
    wgpu.CommandEncoderResolveQuerySet(encoder, s.query_set, 0, 2, s.query_resolve, 0)
    wgpu.CommandEncoderCopyBufferToBuffer(encoder, s.query_resolve, 0, s.query_staging, 0, 16)
    commands := wgpu.CommandEncoderFinish(encoder, nil)
    wgpu.QueueSubmit(renderer.get_queue(), {commands})
    wgpu.CommandBufferRelease(commands)
    wgpu.CommandEncoderRelease(encoder)
    s.timing = .Resolving
    s.query_done = false
    wgpu.BufferMapAsync(s.query_staging, {.Read}, 0, 16, {mode = .AllowProcessEvents, callback = on_query_map, userdata1 = s})
}

// Measured GPU time of a slice vs its estimate: adjusts the cost scale.
@(private)
read_timing :: proc(s: ^Scheduler) {
    s.timing = .Idle
    if !s.query_ok {
        return
    }
    ticks := wgpu.BufferGetConstMappedRangeSlice(s.query_staging, 0, 2, u64)
    begin, end := ticks[0], ticks[1]
    wgpu.BufferUnmap(s.query_staging)
    // Some passes' timestamps never get written (the query set keeps the
    // previous ones); timestamps only grow, so such a reading starts before the
    // last good one ended.
    if end <= begin || begin <= s.last_tick || s.query_estimate <= 0 {
        return
    }
    s.last_tick = end
    measured := f64(end - begin) * f64(s.timestamp_period)
    s.stats.gpu_ms_frame = f32(measured / 1e6)
    ratio := clamp(measured / s.query_estimate, 0.25, 4)
    s.ns_per_byte[cost_class(s.query_rows)] *= math.pow(ratio, 0.5) // smooth: a few slices to converge
}

// Hands the pass's sampled tokens to their requests.
@(private)
finish_pass :: proc(m: ^Model, s: ^Scheduler) {
    s.phase = .Idle
    s.stats.passes += 1
    tokens: []u32
    probs: []f32
    if len(s.outputs) > 0 {
        if s.map_ok {
            tokens = wgpu.BufferGetConstMappedRangeSlice(s.tokens_staging, 0, uint(len(s.outputs)), u32)
            probs = wgpu.BufferGetConstMappedRangeSlice(s.tokens_staging, PASS_ROWS * 4, uint(len(s.outputs) * CHOICE_STRIDE), f32)
        } else {
            log.error("llm: reading back sampled tokens failed")
        }
    }
    // What every slot's KV cache holds now (the pass wrote these rows).
    for row in s.rows {
        cache := &s.slot_cache[row.slot]
        if row.pos <= len(cache) {
            resize(cache, row.pos)
            append(cache, row.token)
        } else {
            clear(cache) // lost track: no reuse from this slot
        }
        s.slot_used[row.slot] = s.stats.passes
    }
    // Prompt progress of every request in the pass.
    for row in s.rows {
        index := s.slot_owner[row.slot]
        if index < 0 {
            continue
        }
        r := &s.requests[index]
        if row.pos < len(r.prompt) && row.pos >= r.prompt_done {
            r.prompt_done = row.pos + 1
            s.stats.prompt_tokens += 1
        }
    }
    for index, i in s.output_req {
        r := &s.requests[index]
        if r.status != .Running || tokens == nil {
            continue
        }
        tok := Token(tokens[i])
        append(&r.output, tok)
        if len(r.output) == 1 {
            r.first_at = time.tick_now()
        }
        s.stats.generated_tokens += 1
        s.rate_count += 1
        if len(r.choices) > 0 {
            r.choice, _ = slice.linear_search(r.choices[:], tok)
            copy(r.probs[:], probs[i * CHOICE_STRIDE:][:len(r.choices)])
            r.status = .Done if r.choice >= 0 else .Failed
            r.done_at = time.tick_now()
            continue
        }
        t := &m.tokenizer
        stop := tok == t.eos || tok == t.eot
        if !stop {
            token_to_text(t, tok, &r.text)
        }
        full := len(r.prompt) + len(r.output) >= s.gpu.n_ctx
        if stop || len(r.output) >= r.params.max_tokens || full {
            r.status = .Done
            r.done_at = time.tick_now()
        }
    }
    if tokens != nil {
        wgpu.BufferUnmap(s.tokens_staging)
    }
    // Requests that ended (done, cancelled, released) give their slot back.
    for &r in s.requests {
        if r.slot >= 0 && r.status != .Running {
            free_slot(s, &r)
        }
    }
}
