package llm_bench

// Test bench for the embedded LLM (obsidon/llm.odin).
//
//     odin build examples/llm -out:bin/llm_bench.exe -o:speed
//     bin/llm_bench.exe --model=../models/Qwen3-0.6B-Q8_0.gguf [--check] [--tokenize-test=FILE.json]
//
// Loads the model, prints what it is and quits. --check reads every weight
// tensor back from the GPU and compares it with the file (upload / repacking).
// --tokenize-test compares the tokenizer with llama.cpp's tokens recorded by
// make_tokenizer_cases.py (tokenizer_qwen3.json) and checks the round trip.
// --reference-test=FILE.json runs the CPU reference forward pass on llama.cpp's
// greedy continuations (make_reference_cases.py, reference_qwen3.json) and
// compares the log-probabilities of llama.cpp's top 5 tokens at every step.
// --gpu-test=FILE.json does the same with the GPU forward pass, and checks
// batching (one batch == token by token, two sequences in one pass).
// --schedule-test=FILE.json runs requests through the frame scheduler while
// frames keep coming: llama.cpp's greedy texts must come out exactly, same
// seeds the same text, a cancel must stick; frame times with and without
// inference are compared. --budget=MS sets the GPU time per frame;
// --max-budget=MS [--slowdown=F] makes it adaptive (up to MS while frames get
// at most F slower, default 0.1).
// --chat-test=FILE.json writes replies to conversations (system, turns of
// {assistant, text}, samples, max_tokens): every sample's text, seeded 1..n, and
// the time - for working on chat prompts with the game's engine and sampler.
// --decide-test=FILE.json runs one-pass decisions (llm_decide) on lettered
// cases (Space Sim Neo's tools/piloteval/export_choices.py: system, user,
// answers, accept) through the scheduler and reports the accuracy per track,
// the position bias and the speed; --decide-out=FILE.json saves every pick.
// The first cases are cross-checked against an unrestricted greedy token.
// --prefix-test=FILE.json runs the first 16 lettered cases one after another
// without and with prefix reuse: picks and probabilities must agree, fewer
// prompt tokens are read.
// --gpu-vs-cpu=FILE.json feeds the reference cases' prompts and steps through
// the CPU reference pass and the GPU pass of the loaded model (any weight
// format, e.g. Q4_K_M) and compares them: the GPU decoders against the CPU's.
// --profile times every dispatch of one pass (GPU timestamps, blocking) for
// 1 and 64 rows and prints the time per kernel kind with its throughput.

import "core:encoding/json"
import "core:fmt"
import "core:log"
import "core:math"
import "core:os"
import "core:slice"
import "core:strconv"
import "core:strings"
import "core:time"

import obsidon "../../obsidon"
import "../../obsidon/internal/llm"
import "../../obsidon/internal/renderer"
import "vendor:wgpu"

Bench_Scene :: struct {
    using scene: obsidon.Scene,
    model_path:  string,
    check:       bool,
    tokenize_test: string,
    reference_test: string,
    gpu_test:       string,
    schedule_test:  string,
    decide_test:    string,
    chat_test:      string,
    chat:           Chat_Test,
    profile:        bool,
    shader_check:   string,
    dot4_bench:     bool,
    no_f16:         bool,
    generic_decode: bool,
    gpu_vs_cpu:     string,
    prefix_test:    string,
    pre:            Prefix_Test,
    decide_out:     string,
    cross_checks:   int,
    dec:            Decide_Test,
    budget_ms:      f32,
    max_budget_ms:  f32,
    slowdown:       f32,
    sched:          Schedule_Test,
    model:       ^obsidon.Llm_Model,
    failed:      bool,
}

main :: proc() {
    context.logger = log.create_console_logger(.Info)

    scene := new(Bench_Scene)
    scene.model_path = "models/Qwen3-0.6B-Q8_0.gguf"
    scene.cross_checks = DECIDE_CROSS_CHECKS
    for arg in obsidon.command_line_args()[1:] {
        if strings.has_prefix(arg, "--model=") {
            scene.model_path = arg[len("--model="):]
        } else if strings.has_prefix(arg, "--prefix-test=") {
            scene.prefix_test = arg[len("--prefix-test="):]
        } else if strings.has_prefix(arg, "--gpu-vs-cpu=") {
            scene.gpu_vs_cpu = arg[len("--gpu-vs-cpu="):]
        } else if arg == "--no-f16" {
            scene.no_f16 = true
        } else if arg == "--generic-decode" {
            scene.generic_decode = true
        } else if strings.has_prefix(arg, "--shader-check=") {
            scene.shader_check = arg[len("--shader-check="):]
        } else if arg == "--dot4-bench" {
            scene.dot4_bench = true
        } else if arg == "--profile" {
            scene.profile = true
        } else if arg == "--check" {
            scene.check = true
        } else if strings.has_prefix(arg, "--schedule-test=") {
            scene.schedule_test = arg[len("--schedule-test="):]
        } else if strings.has_prefix(arg, "--chat-test=") {
            scene.chat_test = arg[len("--chat-test="):]
        } else if strings.has_prefix(arg, "--decide-test=") {
            scene.decide_test = arg[len("--decide-test="):]
        } else if strings.has_prefix(arg, "--cross-checks=") {
            scene.cross_checks, _ = strconv.parse_int(arg[len("--cross-checks="):])
        } else if strings.has_prefix(arg, "--decide-out=") {
            scene.decide_out = arg[len("--decide-out="):]
        } else if strings.has_prefix(arg, "--max-budget=") {
            v, _ := strconv.parse_f64(arg[len("--max-budget="):])
            scene.max_budget_ms = f32(v)
        } else if strings.has_prefix(arg, "--slowdown=") {
            v, _ := strconv.parse_f64(arg[len("--slowdown="):])
            scene.slowdown = f32(v)
        } else if strings.has_prefix(arg, "--budget=") {
            v, _ := strconv.parse_f64(arg[len("--budget="):])
            scene.budget_ms = f32(v)
        } else if strings.has_prefix(arg, "--gpu-test=") {
            scene.gpu_test = arg[len("--gpu-test="):]
        } else if strings.has_prefix(arg, "--reference-test=") {
            scene.reference_test = arg[len("--reference-test="):]
        } else if strings.has_prefix(arg, "--tokenize-test=") {
            scene.tokenize_test = arg[len("--tokenize-test="):]
        }
    }
    scene.on_create = bench_create
    scene.on_update = bench_update
    scene.on_draw = bench_draw
    scene.on_destroy = bench_destroy

    settings := obsidon.default_settings("Obsidon LLM bench")
    settings.window_mode = .Windowed
    settings.window_width = 640
    settings.window_height = 360
    obsidon.run_game(settings, scene)
    if scene.failed {
        os.exit(1)
    }
}

bench_create :: proc(s: ^obsidon.Scene) {
    scene := cast(^Bench_Scene)s
    settings := obsidon.LLM_DEFAULT_SETTINGS
    if scene.budget_ms > 0 {
        settings.frame_budget_ms = scene.budget_ms
    }
    settings.no_f16 = scene.no_f16
    settings.generic_decode = scene.generic_decode
    if scene.max_budget_ms > 0 {
        settings.max_frame_budget_ms = scene.max_budget_ms
        settings.max_frame_slowdown = scene.slowdown if scene.slowdown > 0 else 0.1
    }
    model, ok := obsidon.llm_load(scene.model_path, settings)
    if !ok {
        scene.failed = true
        return
    }
    scene.model = model
    info := obsidon.llm_info(model)
    fmt.printfln("model: %s (%s)", info.name, info.architecture)
    fmt.printfln("  layers %d, embedding %d, vocab %d, trained context %d", info.layers, info.embedding, info.vocab, info.context_length)
    fmt.printfln("  %.0fM parameters, file %d MB, GPU %d MB, loaded in %.2f s",
        f64(info.parameters) / 1e6, info.file_bytes >> 20, info.gpu_bytes >> 20, info.load_seconds)
    hp := model.hp
    fmt.printfln("  heads %d / kv %d, head dim %d / %d, ff %d, rope base %.0f dims %d, rms eps %g",
        hp.n_head[0], hp.n_head_kv[0], hp.head_dim_k, hp.head_dim_v, hp.n_ff, hp.rope_base, hp.rope_dims, hp.rms_eps)
    if scene.check && !check_upload(model) {
        scene.failed = true
    }
    if scene.tokenize_test != "" && !tokenize_test(model, scene.tokenize_test) {
        scene.failed = true
    }
    if scene.reference_test != "" && !reference_test(model, scene.reference_test) {
        scene.failed = true
    }
    if scene.gpu_test != "" && !gpu_test(model, scene.gpu_test) {
        scene.failed = true
    }
    if scene.gpu_vs_cpu != "" && !gpu_vs_cpu_test(model, scene.gpu_vs_cpu) {
        scene.failed = true
    }
    if scene.shader_check != "" {
        // Compiles a WGSL compute shader (entry "main") and builds its pipeline:
        // does this device / compiler accept a language feature? Errors are reported.
        source, err := os.read_entire_file(scene.shader_check, context.allocator)
        if err == nil {
            module := renderer.create_module(string(source), "shader check")
            pipeline := wgpu.DeviceCreateComputePipeline(renderer.get_device(), &wgpu.ComputePipelineDescriptor{
                label = "shader check", compute = {module = module, entryPoint = "main"},
            })
            fmt.printfln("shader check: %s compiled (pipeline %v)", scene.shader_check, pipeline != nil)
        }
    }
    if scene.dot4_bench {
        dot4_bench()
    }
    if scene.profile && !profile_pass(model) {
        scene.failed = true
    }
}

// Tolerances. f32 kernels (--no-f16, or no ShaderF16): exact against llama.cpp
// in f32 up to the f16 KV cache (0.012 nats measured). With f16 prompt tiles
// (the default where available) inputs are rounded to f16: 0.040 nats
// measured, greedy picks and PilotEval answers unchanged.
// Batch vs token by token: passes of 9+ rows use the tiled kernels (another
// summation order; f16 tiles), ~0.005 (f32) / ~0.05 (f16) on logits of
// magnitude ~10-20; a real batching bug is far bigger.
f16_tiles :: proc(model: ^obsidon.Llm_Model) -> bool {
    return renderer.has_f16() && !model.settings.no_f16
}
gpu_tolerance :: proc(model: ^obsidon.Llm_Model) -> f64 {
    return 0.06 if f16_tiles(model) else 0.02
}
batch_tolerance :: proc(model: ^obsidon.Llm_Model) -> f32 {
    return 0.1 if f16_tiles(model) else 0.02
}

// Prompt rows of one sequence, in passes of at most max_rows rows; returns
// the logits after the last token.
gpu_prefill :: proc(c: ^llm.Gpu_Context, tokens: []obsidon.Llm_Token, slot: int, first_pos := 0) -> []f32 {
    logits: []f32
    for start := 0; start < len(tokens); start += c.max_rows {
        end := min(start + c.max_rows, len(tokens))
        rows := make([]llm.Pass_Row, end - start, context.temp_allocator)
        for i in start..<end {
            rows[i - start] = {token = tokens[i], pos = first_pos + i, slot = slot}
        }
        outputs := []int{end - start - 1} if end == len(tokens) else nil
        logits = llm.gpu_forward_blocking(c, rows, outputs)
    }
    return logits
}

max_abs_diff :: proc(a, b: []f32) -> f32 {
    worst: f32
    for i in 0..<min(len(a), len(b)) {
        worst = max(worst, abs(a[i] - b[i]))
    }
    return worst
}

gpu_test :: proc(model: ^obsidon.Llm_Model, path: string) -> bool {
    data, err := os.read_entire_file(path, context.allocator)
    if err != nil {
        fmt.printfln("gpu test: can't read %s", path)
        return false
    }
    defer delete(data)
    cases: []Reference_Case
    if json.unmarshal(data, &cases) != nil {
        fmt.printfln("gpu test: %s is not valid", path)
        return false
    }
    c, ok := llm.gpu_context_create(model, max_rows = 64, slots = 2, n_ctx = 512)
    if !ok {
        return false
    }
    defer llm.gpu_context_destroy(c)
    vocab := model.hp.n_vocab
    lp := make([]f64, vocab)
    defer delete(lp)
    prompt_logits := make([][]f32, len(cases))
    defer {
        for l in prompt_logits do delete(l)
        delete(prompt_logits)
    }

    ok_all := true
    steps_total, argmax_same, near_ties := 0, 0, 0
    worst: f64
    prefill_tokens, decode_steps: int
    prefill_seconds, decode_seconds: f64
    for cs, ci in cases {
        prompt := obsidon.llm_tokenize(model, cs.prompt, context.temp_allocator)
        t0 := time.now()
        logits := gpu_prefill(c, prompt, 0)
        prefill_seconds += time.duration_seconds(time.since(t0))
        prefill_tokens += len(prompt)
        prompt_logits[ci] = slice_clone(logits)
        pos := len(prompt)
        ours := make([dynamic]obsidon.Llm_Token, context.temp_allocator)
        case_worst: f64
        for step, si in cs.steps {
            log_softmax(logits, lp)
            best := 0
            for i in 1..<vocab {
                if lp[i] > lp[best] do best = i
            }
            append(&ours, obsidon.Llm_Token(best))
            for t in step.top {
                case_worst = max(case_worst, abs(lp[int(t[0])] - t[1]))
            }
            steps_total += 1
            if obsidon.Llm_Token(best) == step.id {
                argmax_same += 1
            } else if len(step.top) >= 2 && step.top[0][1] - step.top[1][1] < gpu_tolerance(model) {
                near_ties += 1
            } else {
                fmt.printfln("gpu test: step %d picks %d, llama.cpp %d", si, best, step.id)
                ok_all = false
            }
            if si + 1 < len(cs.steps) {
                t1 := time.now()
                logits = llm.gpu_forward_blocking(c, {{token = step.id, pos = pos, slot = 0}}, {0})
                decode_seconds += time.duration_seconds(time.since(t1))
                decode_steps += 1
                pos += 1
            }
        }
        worst = max(worst, case_worst)
        fmt.printfln("gpu test: %d prompt tokens, %d steps, max log-prob diff %.4f: %q", len(prompt), len(cs.steps),
            case_worst, obsidon.llm_detokenize(model, ours[:], allocator = context.temp_allocator))
        if case_worst > gpu_tolerance(model) {
            ok_all = false
        }
    }

    // Batching: case 0's prompt one token per pass (slot 1) == one batch.
    {
        prompt := obsidon.llm_tokenize(model, cases[0].prompt, context.temp_allocator)
        logits: []f32
        for tok, i in prompt {
            outputs := []int{0} if i == len(prompt) - 1 else nil
            logits = llm.gpu_forward_blocking(c, {{token = tok, pos = i, slot = 1}}, outputs)
        }
        diff := max_abs_diff(logits, prompt_logits[0])
        fmt.printfln("gpu test: token by token vs one batch: max logit diff %.6f", diff)
        ok_all = ok_all && diff < batch_tolerance(model)
    }
    // Two sequences in one pass: cases 2 (slot 0) and 3 (slot 1) == run alone.
    if len(cases) >= 4 {
        a := obsidon.llm_tokenize(model, cases[2].prompt, context.temp_allocator)
        b := obsidon.llm_tokenize(model, cases[3].prompt, context.temp_allocator)
        rows := make([dynamic]llm.Pass_Row, context.temp_allocator)
        for tok, i in a do append(&rows, llm.Pass_Row{token = tok, pos = i, slot = 0})
        for tok, i in b do append(&rows, llm.Pass_Row{token = tok, pos = i, slot = 1})
        logits := llm.gpu_forward_blocking(c, rows[:], {len(a) - 1, len(a) + len(b) - 1})
        da := max_abs_diff(logits[:vocab], prompt_logits[2])
        db := max_abs_diff(logits[vocab:], prompt_logits[3])
        fmt.printfln("gpu test: two sequences in one pass vs alone: max logit diff %.6f / %.6f", da, db)
        ok_all = ok_all && da < batch_tolerance(model) && db < batch_tolerance(model)
    }

    fmt.printfln("gpu test: %s - %d / %d greedy picks same (%d near ties), max log-prob diff %.4f (%s, tolerance %.2f)",
        "PASS" if ok_all else "FAIL", argmax_same, steps_total, near_ties, worst, "f16 tiles" if f16_tiles(model) else "f32", gpu_tolerance(model))
    fmt.printfln("gpu test: prefill %.0f tokens/s, decode %.1f ms/token (blocking, one sequence, includes readback); KV + activations %d MB",
        f64(prefill_tokens) / prefill_seconds, decode_seconds * 1000 / f64(max(decode_steps, 1)), c.gpu_bytes >> 20)
    return ok_all
}

slice_clone :: proc(s: []f32) -> []f32 {
    out := make([]f32, len(s))
    copy(out, s)
    return out
}

Reference_Step :: struct {
    id:  obsidon.Llm_Token,
    top: [][2]f64, // [token id, log-probability]
}

Reference_Case :: struct {
    prompt:  string,
    content: string,
    steps:   []Reference_Step,
}

// Log-probabilities of every token from the logits.
log_softmax :: proc(logits: []f32, out: []f64) {
    best := f64(logits[0])
    for v in logits {
        best = max(best, f64(v))
    }
    sum: f64
    for v in logits {
        sum += math.exp(f64(v) - best)
    }
    log_sum := best + math.ln(sum)
    for v, i in logits {
        out[i] = f64(v) - log_sum
    }
}

// Teacher forcing: the prompt, then llama.cpp's chosen tokens one by one; at
// every step our log-probabilities of llama.cpp's top 5 tokens must agree.
REFERENCE_TOLERANCE :: 0.01 // nats; the reference is llama.cpp in f32 (make_reference_cases.py)

reference_test :: proc(model: ^obsidon.Llm_Model, path: string) -> bool {
    data, err := os.read_entire_file(path, context.allocator)
    if err != nil {
        fmt.printfln("reference test: can't read %s", path)
        return false
    }
    defer delete(data)
    cases: []Reference_Case
    if json.unmarshal(data, &cases) != nil {
        fmt.printfln("reference test: %s is not valid", path)
        return false
    }
    ref, ok := llm.reference_create(model, 512)
    if !ok {
        return false
    }
    defer llm.reference_destroy(ref)
    logits := make([]f32, model.hp.n_vocab)
    defer delete(logits)
    lp := make([]f64, model.hp.n_vocab)
    defer delete(lp)

    start := time.now()
    passes, steps_total, argmax_same, near_ties := 0, 0, 0, 0
    worst: f64
    ok_all := true
    for c in cases {
        prompt := obsidon.llm_tokenize(model, c.prompt, context.temp_allocator)
        pos := 0
        for tok in prompt {
            llm.reference_forward(ref, tok, pos, logits)
            pos += 1
            passes += 1
        }
        ours := make([dynamic]obsidon.Llm_Token, context.temp_allocator)
        case_worst: f64
        for step, si in c.steps {
            log_softmax(logits, lp)
            best := 0
            for i in 1..<len(lp) {
                if lp[i] > lp[best] do best = i
            }
            append(&ours, obsidon.Llm_Token(best))
            for t in step.top {
                diff := abs(lp[int(t[0])] - t[1])
                case_worst = max(case_worst, diff)
            }
            steps_total += 1
            if obsidon.Llm_Token(best) == step.id {
                argmax_same += 1
            } else if len(step.top) >= 2 && step.top[0][1] - step.top[1][1] < REFERENCE_TOLERANCE {
                near_ties += 1 // llama.cpp itself is undecided here
            } else {
                fmt.printfln("reference test: step %d picks %d, llama.cpp %d", si, best, step.id)
                ok_all = false
            }
            if si + 1 < len(c.steps) {
                llm.reference_forward(ref, step.id, pos, logits)
                pos += 1
                passes += 1
            }
        }
        worst = max(worst, case_worst)
        text := obsidon.llm_detokenize(model, ours[:], allocator = context.temp_allocator)
        fmt.printfln("reference test: %d prompt tokens, %d steps, max log-prob diff %.4f: %q",
            len(prompt), len(c.steps), case_worst, text)
        if case_worst > REFERENCE_TOLERANCE {
            ok_all = false
        }
    }
    seconds := time.duration_seconds(time.since(start))
    fmt.printfln("reference test: %s - %d / %d greedy picks same (%d near ties), max log-prob diff %.4f, %d passes in %.1f s (%.0f ms each)",
        "PASS" if ok_all else "FAIL", argmax_same, steps_total, near_ties, worst, passes, seconds, seconds * 1000 / f64(passes))
    return ok_all
}

Tokenizer_Case :: struct {
    text: string,
    ids:  []obsidon.Llm_Token,
}

// Our tokens == llama.cpp's for every case, and detokenizing gives the text back.
tokenize_test :: proc(model: ^obsidon.Llm_Model, path: string) -> bool {
    data, err := os.read_entire_file(path, context.allocator)
    if err != nil {
        fmt.printfln("tokenize test: can't read %s", path)
        return false
    }
    defer delete(data)
    cases: []Tokenizer_Case
    if json.unmarshal(data, &cases) != nil {
        fmt.printfln("tokenize test: %s is not valid", path)
        return false
    }
    start := time.now()
    passed, total_tokens := 0, 0
    for c in cases {
        ids := obsidon.llm_tokenize(model, c.text, context.temp_allocator)
        text := obsidon.llm_detokenize(model, ids, special = true, allocator = context.temp_allocator)
        same := len(ids) == len(c.ids)
        for i in 0..<min(len(ids), len(c.ids)) {
            same = same && ids[i] == c.ids[i]
        }
        total_tokens += len(ids)
        if same && text == c.text {
            passed += 1
            continue
        }
        fmt.printfln("tokenize test: FAIL %q", c.text)
        fmt.printfln("  llama.cpp %v", c.ids)
        fmt.printfln("  ours      %v", ids)
        if text != c.text {
            fmt.printfln("  round trip %q", text)
        }
    }
    fmt.printfln("tokenize test: %d / %d cases match llama.cpp (%d tokens, %.1f ms)",
        passed, len(cases), total_tokens, time.duration_milliseconds(time.since(start)))
    prompt := obsidon.llm_chat_prompt(model, "You are a pilot.", "Hi!", context.temp_allocator)
    fmt.printfln("chat prompt: %q -> %d tokens", prompt, len(obsidon.llm_tokenize(model, prompt, context.temp_allocator)))
    // Conversations: one user turn == llm_chat_prompt; history as the template renders it.
    one := [1]obsidon.Llm_Turn{{text = "Hi!"}}
    same_one := obsidon.llm_chat_prompt_turns(model, "You are a pilot.", one[:], context.temp_allocator) == prompt
    talk := [3]obsidon.Llm_Turn{{text = "Hi!"}, {assistant = true, text = "o7."}, {text = "Where are you?"}}
    multi := obsidon.llm_chat_prompt_turns(model, "You are a pilot.", talk[:], context.temp_allocator)
    think := "<think>\n\n</think>\n\n" if strings.has_suffix(prompt, "<think>\n\n</think>\n\n") else ""
    want := fmt.tprintf("<|im_start|>system\nYou are a pilot.<|im_end|>\n<|im_start|>user\nHi!<|im_end|>\n<|im_start|>assistant\no7.<|im_end|>\n<|im_start|>user\nWhere are you?<|im_end|>\n<|im_start|>assistant\n%s", think)
    same_multi := multi == want
    fmt.printfln("chat prompt turns: one turn == llm_chat_prompt %v, conversation as the template %v", same_one, same_multi)
    if !same_multi {
        fmt.printfln("  got  %q", multi)
        fmt.printfln("  want %q", want)
    }
    return passed == len(cases) && same_one && same_multi
}

// Every tensor: GPU layout read back and dequantized == the file dequantized.
check_upload :: proc(model: ^obsidon.Llm_Model) -> bool {
    start := time.now()
    f, err := os.open(model.gguf.path)
    if err != nil {
        return false
    }
    defer os.close(f)
    raw: [dynamic]u8
    defer delete(raw)
    gpu: [dynamic]u8
    defer delete(gpu)
    a: [dynamic]f32
    defer delete(a)
    b: [dynamic]f32
    defer delete(b)

    checked, bad := 0, 0
    total_elements := 0
    for &gt in model.gguf.tensors {
        t := llm.find_tensor(model, gt.name)
        elements := gt.dims[0] * gt.dims[1] * gt.dims[2] * gt.dims[3]
        if !llm.gguf_read_tensor(&model.gguf, f, &gt, &raw) {
            fmt.printfln("check: can't read %s", gt.name)
            bad += 1
            continue
        }
        resize(&gpu, t.bytes)
        if !llm.read_buffer_blocking(t.buffer, 0, gpu[:]) {
            fmt.printfln("check: can't read back %s", gt.name)
            bad += 1
            continue
        }
        resize(&a, elements)
        resize(&b, elements)
        llm.dequantize(gt.type, raw[:], 0, a[:])
        llm.dequantize_gpu_layout(t.type, gpu[:], t.aux, 0, b[:])
        mismatches := 0
        for i in 0..<elements {
            if a[i] != b[i] && !(math.is_nan(a[i]) && math.is_nan(b[i])) {
                mismatches += 1
            }
        }
        if mismatches > 0 {
            fmt.printfln("check: %s: %d of %d values differ", gt.name, mismatches, elements)
            bad += 1
        }
        checked += 1
        total_elements += elements
    }
    fmt.printfln("check: %d tensors, %.0fM values compared, %d bad (%.1f s)",
        checked, f64(total_elements) / 1e6, bad, time.duration_seconds(time.since(start)))
    return bad == 0
}

bench_update :: proc(s: ^obsidon.Scene) -> ^obsidon.Scene {
    scene := cast(^Bench_Scene)s
    if scene.schedule_test != "" && !scene.failed && scene.model != nil {
        if !schedule_test_update(scene) {
            return nil // keeps running
        }
    }
    if scene.prefix_test != "" && !scene.failed && scene.model != nil {
        if !prefix_test_update(scene) {
            return nil
        }
    }
    if scene.decide_test != "" && !scene.failed && scene.model != nil {
        if !decide_test_update(scene) {
            return nil
        }
    }
    if scene.chat_test != "" && !scene.failed && scene.model != nil {
        if !chat_test_update(scene) {
            return nil
        }
    }
    obsidon.quit_game()
    return nil
}

Schedule_Test :: struct {
    frame:        int,
    started:      bool,
    cases:        []Reference_Case,
    greedy:       [dynamic]obsidon.Llm_Request,
    seeded:       [3]obsidon.Llm_Request, // seed 7, seed 7, seed 8
    cancelled:    obsidon.Llm_Request,
    penalized:    [4]obsidon.Llm_Request, // greedy, huge penalties: presence / + text / DRY on a loop / DRY + text
    baseline:     [dynamic]f64, // frame times (ms)
    inference:    [dynamic]f64,
    gpu_slices:   [dynamic]f64, // measured GPU ms of inference slices (sampled per frame)
    start_time:   time.Time,
}

BASELINE_FRAMES :: 120
PENALTY_TEXT :: "I sell rare minerals, fuel cells and ship parts to traders across the sector."
SCHEDULE_TIMEOUT_FRAMES :: 60 * 120

percentile :: proc(values: []f64, p: f64) -> f64 {
    if len(values) == 0 do return 0
    sorted := slice.clone(values, context.temp_allocator)
    slice.sort(sorted)
    return sorted[min(len(sorted) - 1, int(p * f64(len(sorted))))]
}

// One frame of the schedule test; true when finished.
schedule_test_update :: proc(scene: ^Bench_Scene) -> bool {
    t := &scene.sched
    model := scene.model
    t.frame += 1
    dt := obsidon.get_delta_time() * 1000
    if t.frame < 5 {
        return false // startup frames
    }
    if !t.started && t.frame < 5 + BASELINE_FRAMES {
        append(&t.baseline, dt)
        return false
    }
    if !t.started {
        data, err := os.read_entire_file(scene.schedule_test, context.allocator)
        if err != nil || json.unmarshal(data, &t.cases) != nil {
            fmt.printfln("schedule test: can't read %s", scene.schedule_test)
            scene.failed = true
            return true
        }
        for c in t.cases {
            append(&t.greedy, obsidon.llm_generate(model, c.prompt, {max_tokens = len(c.steps), temperature = 0}))
        }
        chat := obsidon.llm_chat_prompt(model, "You are a space trader. Answer in one sentence.", "What do you sell?", context.temp_allocator)
        t.seeded[0] = obsidon.llm_generate(model, chat, {max_tokens = 40, temperature = 0.8, min_p = 0.05, seed = 7})
        t.seeded[1] = obsidon.llm_generate(model, chat, {max_tokens = 40, temperature = 0.8, min_p = 0.05, seed = 7})
        t.seeded[2] = obsidon.llm_generate(model, chat, {max_tokens = 40, temperature = 0.8, min_p = 0.05, seed = 8})
        t.cancelled = obsidon.llm_generate(model, chat, {max_tokens = 200, temperature = 0.8, seed = 9})
        t.penalized[0] = obsidon.llm_generate(model, chat, {max_tokens = 40, temperature = 0, presence_penalty = 1000})
        t.penalized[1] = obsidon.llm_generate(model, chat, {max_tokens = 40, temperature = 0, presence_penalty = 1000,
            penalty_text = PENALTY_TEXT})
        // DRY: case 3's greedy reply loops ("the reactor is still under maintenance...").
        loop_prompt := t.cases[3].prompt if len(t.cases) > 3 else chat
        t.penalized[2] = obsidon.llm_generate(model, loop_prompt, {max_tokens = 40, temperature = 0, dry_multiplier = 1000})
        t.penalized[3] = obsidon.llm_generate(model, chat, {max_tokens = 40, temperature = 0, dry_multiplier = 1000,
            penalty_text = PENALTY_TEXT})
        t.start_time = time.now()
        t.started = true
        fmt.printfln("schedule test: %d requests queued (%d sequence slots)", len(t.greedy) + 8, model.settings.max_sequences)
        return false
    }
    append(&t.inference, dt)
    if g := f64(obsidon.llm_stats(model).gpu_ms_frame); g > 0 {
        append(&t.gpu_slices, g)
    }
    if t.frame == 5 + BASELINE_FRAMES + 30 {
        obsidon.llm_cancel(t.cancelled)
    }

    finished :: proc(r: obsidon.Llm_Request) -> bool {
        st := obsidon.llm_status(r)
        return st != .Queued && st != .Running
    }
    all_done := finished(t.cancelled)
    for r in t.greedy do all_done = all_done && finished(r)
    for r in t.seeded do all_done = all_done && finished(r)
    for r in t.penalized do all_done = all_done && finished(r)
    if !all_done && t.frame < SCHEDULE_TIMEOUT_FRAMES {
        if t.frame % 120 == 0 {
            st := obsidon.llm_stats(model)
            fmt.printfln("schedule test: frame %d, running %d, queued %d, %d tokens, %.1f tokens/s, GPU %.2f ms/frame, budget %.1f ms",
                t.frame, st.running, st.queued, st.generated_tokens, st.tokens_per_second, st.gpu_ms_frame, st.budget_ms)
        }
        return false
    }

    ok := all_done
    if !all_done {
        fmt.println("schedule test: timed out")
    }
    for r, i in t.greedy {
        got := obsidon.llm_text(r)
        want := t.cases[i].content
        same := got == want && obsidon.llm_status(r) == .Done
        fmt.printfln("schedule test: greedy %d %s: %q", i, "same as llama.cpp" if same else "DIFFERS", got)
        if !same {
            fmt.printfln("  llama.cpp: %q", want)
            ok = false
        }
    }
    a, b, c := obsidon.llm_text(t.seeded[0]), obsidon.llm_text(t.seeded[1]), obsidon.llm_text(t.seeded[2])
    fmt.printfln("schedule test: seed 7: %q", a)
    fmt.printfln("schedule test: seed 7: %q", b)
    fmt.printfln("schedule test: seed 8: %q", c)
    if a != b || a == "" {
        fmt.println("schedule test: the same seed gave different replies")
        ok = false
    }
    if a == c {
        fmt.println("schedule test: note: seeds 7 and 8 gave the same reply")
    }
    if obsidon.llm_status(t.cancelled) != .Cancelled {
        fmt.printfln("schedule test: cancelled request is %v", obsidon.llm_status(t.cancelled))
        ok = false
    }
    // Penalties: the reply's tokens (re-tokenized) never repeat, and the second
    // reply holds none of the penalty text's tokens.
    {
        p0, p1 := obsidon.llm_text(t.penalized[0]), obsidon.llm_text(t.penalized[1])
        toks0 := obsidon.llm_tokenize(model, p0, context.temp_allocator)
        toks1 := obsidon.llm_tokenize(model, p1, context.temp_allocator)
        banned := obsidon.llm_tokenize(model, PENALTY_TEXT, context.temp_allocator)
        repeats, copied := 0, 0
        for tk, i in toks0 {
            if slice.contains(toks0[:i], tk) do repeats += 1
        }
        for tk in toks1 {
            if slice.contains(banned, tk) do copied += 1
        }
        fmt.printfln("schedule test: presence penalty: %q - %d repeated tokens", p0, repeats)
        fmt.printfln("schedule test: penalty text: %q - %d tokens of the text", p1, copied)
        // DRY (allowed length 2): no run of 3 tokens repeated in the reply / taken from the text.
        p2, p3 := obsidon.llm_text(t.penalized[2]), obsidon.llm_text(t.penalized[3])
        runs := proc(a, b: []obsidon.Llm_Token, self: bool) -> int {
            n := 0
            for i in 0..<max(len(a) - 2, 0) {
                for j in 0..<max(len(b) - 2, 0) {
                    if (!self || j < i) && a[i] == b[j] && a[i + 1] == b[j + 1] && a[i + 2] == b[j + 2] {
                        n += 1
                        break
                    }
                }
            }
            return n
        }
        toks2 := obsidon.llm_tokenize(model, p2, context.temp_allocator)
        toks3 := obsidon.llm_tokenize(model, p3, context.temp_allocator)
        loops, taken := runs(toks2, toks2, true), runs(toks3, banned, false)
        fmt.printfln("schedule test: DRY on a looping prompt: %q - %d repeated 3-token runs", p2, loops)
        fmt.printfln("schedule test: DRY + penalty text: %q - %d 3-token runs of the text", p3, taken)
        if repeats > 0 || copied > 0 || loops > 0 || taken > 0 || p0 == "" || p1 == "" || p2 == "" || p3 == "" {
            fmt.println("schedule test: penalties FAIL")
            ok = false
        }
    }
    seconds := time.duration_seconds(time.since(t.start_time))
    st := obsidon.llm_stats(model)
    fmt.printfln("schedule test: %d tokens generated, %d prompt tokens, %d passes in %.1f s (%d frames): %.1f tokens/s; budget %.1f ms, last measured slice %.2f ms",
        st.generated_tokens, st.prompt_tokens, st.passes, seconds, len(t.inference), f64(st.generated_tokens) / seconds,
        model.settings.frame_budget_ms, st.gpu_ms_frame)
    fmt.printfln("schedule test: frames encoding %d, waiting for tokens %d", st.frames_encoding, st.frames_reading)
    fmt.printfln("schedule test: frame ms without inference p50 %.2f p99 %.2f max %.2f; with inference p50 %.2f p99 %.2f max %.2f",
        percentile(t.baseline[:], 0.5), percentile(t.baseline[:], 0.99), percentile(t.baseline[:], 1),
        percentile(t.inference[:], 0.5), percentile(t.inference[:], 0.99), percentile(t.inference[:], 1))
    fmt.printfln("schedule test: measured GPU ms per frame slice p50 %.2f p99 %.2f max %.2f (budget %.1f, now %.1f; frame ms idle %.2f, busy %.2f)",
        percentile(t.gpu_slices[:], 0.5), percentile(t.gpu_slices[:], 0.99), percentile(t.gpu_slices[:], 1),
        model.settings.frame_budget_ms, st.budget_ms, st.frame_ms_idle, st.frame_ms_busy)
    for r in t.greedy do obsidon.llm_release(r)
    for r in t.seeded do obsidon.llm_release(r)
    obsidon.llm_release(t.cancelled)
    for r in t.penalized do obsidon.llm_release(r)
    fmt.printfln("schedule test: %s", "PASS" if ok else "FAIL")
    scene.failed = !ok
    return true
}

bench_draw :: proc(s: ^obsidon.Scene) {}

bench_destroy :: proc(s: ^obsidon.Scene) {
    scene := cast(^Bench_Scene)s
    if scene.model != nil {
        obsidon.llm_destroy(scene.model)
    }
}

// ---------------------------------------------------------------------------
// --decide-test: one-pass decisions
// ---------------------------------------------------------------------------

Choice_Case :: struct {
    id:        string,
    track:     string, // "decision" or "chat"
    digested:  bool,
    reverse:   bool,
    tactical:  bool,
    system:    string,
    user:      string,
    answers:   []string,
    accept:    []int,
}

Decide_Test :: struct {
    frame:      int,
    started:    bool,
    cases:      []Choice_Case,
    requests:   [dynamic]obsidon.Llm_Request,
    greedy:     [dynamic]obsidon.Llm_Request, // unrestricted first token of the first cases
    prompt_tokens: int,
    start_time: time.Time,
}

DECIDE_CROSS_CHECKS :: 12 // default; --cross-checks=N (0: pure decision latency)

decide_test_update :: proc(scene: ^Bench_Scene) -> bool {
    t := &scene.dec
    model := scene.model
    t.frame += 1
    if t.frame < 5 {
        return false
    }
    if !t.started {
        data, err := os.read_entire_file(scene.decide_test, context.allocator)
        if err != nil || json.unmarshal(data, &t.cases) != nil {
            fmt.printfln("decide test: can't read %s", scene.decide_test)
            scene.failed = true
            return true
        }
        for c, i in t.cases {
            prompt := obsidon.llm_chat_prompt(model, c.system, c.user, context.temp_allocator)
            t.prompt_tokens += len(obsidon.llm_tokenize(model, prompt, context.temp_allocator))
            append(&t.requests, obsidon.llm_decide(model, prompt, c.answers))
            if i < scene.cross_checks {
                append(&t.greedy, obsidon.llm_generate(model, prompt, {max_tokens = 1, temperature = 0}))
            }
        }
        t.start_time = time.now()
        t.started = true
        fmt.printfln("decide test: %d decisions queued, %d prompt tokens (%.0f per case)", len(t.cases), t.prompt_tokens, f64(t.prompt_tokens) / f64(len(t.cases)))
        return false
    }
    finished :: proc(r: obsidon.Llm_Request) -> bool {
        st := obsidon.llm_status(r)
        return st != .Queued && st != .Running
    }
    done := 0
    all_done := true
    for r in t.requests {
        if finished(r) do done += 1
    }
    all_done = done == len(t.requests)
    for r in t.greedy do all_done = all_done && finished(r)
    if !all_done {
        if t.frame % 300 == 0 {
            fmt.printfln("decide test: %d / %d done, %.0f s", done, len(t.requests), time.duration_seconds(time.since(t.start_time)))
        }
        return false
    }
    seconds := time.duration_seconds(time.since(t.start_time))

    ok := true
    // Cross-check: when the unrestricted greedy token is one of the answers,
    // the decision must be that answer; the probabilities sum to 1.
    agree, comparable := 0, 0
    for g, i in t.greedy {
        first := obsidon.llm_text(g)
        pick := obsidon.llm_decision(t.requests[i])
        for a, k in t.cases[i].answers {
            if first == a {
                comparable += 1
                if k == pick {
                    agree += 1
                } else {
                    fmt.printfln("decide test: case %d: greedy token %q, decision %d", i, first, pick)
                }
            }
        }
    }
    fmt.printfln("decide test: cross-check: %d / %d greedy first tokens that are answers agree with the decision", agree, comparable)
    if agree != comparable || (comparable == 0 && scene.cross_checks > 0) {
        ok = false
    }

    Tally :: struct { right, total: f64 }
    tallies: map[string]Tally
    defer delete(tallies)
    first_picks, decisions: f64
    prob_sum: f64
    sure_right, sure_total: f64
    out := strings.builder_make(context.temp_allocator)
    strings.write_string(&out, "[\n")
    for c, i in t.cases {
        r := t.requests[i]
        pick := obsidon.llm_decision(r)
        probs := obsidon.llm_decision_probs(r)
        if obsidon.llm_status(r) != .Done || pick < 0 || len(probs) != len(c.answers) {
            fmt.printfln("decide test: case %d (%s) is %v", i, c.id, obsidon.llm_status(r))
            ok = false
            continue
        }
        sum: f32
        for p in probs do sum += p
        if abs(sum - 1) > 0.01 {
            fmt.printfln("decide test: case %d probabilities sum to %.3f", i, sum)
            ok = false
        }
        right := slice.contains(c.accept, pick)
        key := c.track
        if strings.has_prefix(c.track, "decision") {
            key = fmt.tprintf("%s %s %s", c.track, "tactical" if c.tactical else "high-level", "digested" if c.digested else "raw")
            first_picks += 1 if pick == 0 else 0
            decisions += 1
        }
        tl := tallies[key]
        tl.total += 1
        tl.right += 1 if right else 0
        tallies[key] = tl
        prob_sum += f64(probs[pick])
        if probs[pick] >= 0.8 {
            sure_total += 1
            sure_right += 1 if right else 0
        }
        fmt.sbprintf(&out, "{{\"id\": %q, \"track\": %q, \"digested\": %v, \"reverse\": %v, \"tactical\": %v, \"pick\": %d, \"right\": %v, \"probs\": [",
            c.id, c.track, c.digested, c.reverse, c.tactical, pick, right)
        for p, k in probs {
            fmt.sbprintf(&out, "%s%.4f", ", " if k > 0 else "", p)
        }
        fmt.sbprintf(&out, "]}}%s\n", "," if i + 1 < len(t.cases) else "")
    }
    strings.write_string(&out, "]\n")
    keys := make([dynamic]string, context.temp_allocator)
    for k in tallies do append(&keys, k)
    slice.sort(keys[:])
    for k in keys {
        tl := tallies[k]
        fmt.printfln("decide test: %-32s %3.0f%% (%.0f / %.0f)", k, 100 * tl.right / tl.total, tl.right, tl.total)
    }
    fmt.printfln("decide test: decisions pick the first option %.0f%%; mean probability of the pick %.2f; picks at p >= 0.8: %.0f%% right (%.0f of them)",
        100 * first_picks / max(decisions, 1), prob_sum / f64(len(t.cases)), 100 * sure_right / max(sure_total, 1), sure_total)
    st := obsidon.llm_stats(model)
    fmt.printfln("decide test: %d decisions in %.1f s (%.2f per s), %d prompt tokens (%.0f tokens/s), %d passes, budget %.1f ms per frame",
        len(t.cases), seconds, f64(len(t.cases)) / seconds, t.prompt_tokens, f64(t.prompt_tokens) / seconds, st.passes, model.settings.frame_budget_ms)
    if scene.decide_out != "" {
        if os.write_entire_file(scene.decide_out, transmute([]u8)strings.to_string(out)) != nil {
            fmt.printfln("decide test: can't write %s", scene.decide_out)
        }
    }
    for r in t.requests do obsidon.llm_release(r)
    for r in t.greedy do obsidon.llm_release(r)
    fmt.printfln("decide test: %s", "PASS" if ok else "FAIL")
    scene.failed = !ok
    return true
}

// ---------------------------------------------------------------------------
// --profile: GPU time per dispatch
// ---------------------------------------------------------------------------

wait_gpu :: proc() {
    done := false
    on_done :: proc "c" (status: wgpu.QueueWorkDoneStatus, message: string, userdata1: rawptr, userdata2: rawptr) {
        (^bool)(userdata1)^ = true
    }
    wgpu.QueueOnSubmittedWorkDone(renderer.get_queue(), {mode = .AllowProcessEvents, callback = on_done, userdata1 = &done})
    for !done {
        wgpu.DevicePoll(renderer.get_device(), true)
        wgpu.InstanceProcessEvents(renderer.get_instance())
    }
}

// Kernel kind of a dispatch label: "blk.12.attn_q" -> "attn_q".
kernel_kind :: proc(label: string) -> string {
    if strings.has_prefix(label, "blk.") {
        rest := label[4:]
        if i := strings.index_byte(rest, '.'); i >= 0 {
            return rest[i + 1:]
        }
    }
    return label
}

profile_pass :: proc(model: ^obsidon.Llm_Model) -> bool {
    if !renderer.has_timestamps() {
        fmt.println("profile: no timestamp queries on this device")
        return false
    }
    c, ok := llm.gpu_context_create(model, max_rows = 256, slots = 1, n_ctx = 512)
    if !ok {
        return false
    }
    defer llm.gpu_context_destroy(c)
    device := renderer.get_device()
    queue := renderer.get_queue()
    n := len(c.graph)
    queries := wgpu.DeviceCreateQuerySet(device, &wgpu.QuerySetDescriptor{label = "profile", type = .Timestamp, count = u32(2 * n)})
    defer wgpu.QuerySetRelease(queries)
    resolve := wgpu.DeviceCreateBuffer(device, &wgpu.BufferDescriptor{label = "profile resolve", size = u64(16 * n), usage = {.QueryResolve, .CopySrc}})
    defer { wgpu.BufferDestroy(resolve); wgpu.BufferRelease(resolve) }
    period := f64(wgpu.QueueGetTimestampPeriod(queue))
    fmt.printfln("profile: %d dispatches per pass", n)

    for rows in ([]int{1, 2, 4, 8, 64, 128, 256}) {
        // Positions 100.. so attention has some context, like a prompt chunk.
        table := make([]llm.Pass_Row, rows, context.temp_allocator)
        for i in 0..<rows {
            table[i] = {token = obsidon.Llm_Token(1000 + i), pos = 100 + i, slot = 0}
        }
        outputs := []int{rows - 1}
        best := make([]f64, n, context.temp_allocator)
        wall_best := f64(1e30)
        for rep in 0..<4 { // first run warms up; keep the fastest per dispatch
            llm.gpu_pass_upload(c, table, outputs)
            start := time.now()
            encoder := wgpu.DeviceCreateCommandEncoder(device, nil)
            for i in 0..<n {
                writes := wgpu.PassTimestampWrites{querySet = queries, beginningOfPassWriteIndex = u32(2 * i), endOfPassWriteIndex = u32(2 * i + 1)}
                pass := wgpu.CommandEncoderBeginComputePass(encoder, &wgpu.ComputePassDescriptor{timestampWrites = &writes})
                llm.gpu_pass_encode(c, pass, rows, len(outputs), i, i + 1)
                wgpu.ComputePassEncoderEnd(pass)
                wgpu.ComputePassEncoderRelease(pass)
            }
            commands := wgpu.CommandEncoderFinish(encoder, nil)
            wgpu.QueueSubmit(queue, {commands})
            wgpu.CommandBufferRelease(commands)
            wgpu.CommandEncoderRelease(encoder)
            wait_gpu()
            wall := time.duration_milliseconds(time.since(start))
            // Resolve only after the work is done (stale readings otherwise, see Lessons).
            encoder = wgpu.DeviceCreateCommandEncoder(device, nil)
            wgpu.CommandEncoderResolveQuerySet(encoder, queries, 0, u32(2 * n), resolve, 0)
            commands = wgpu.CommandEncoderFinish(encoder, nil)
            wgpu.QueueSubmit(queue, {commands})
            wgpu.CommandBufferRelease(commands)
            wgpu.CommandEncoderRelease(encoder)
            ticks := make([]u64, 2 * n, context.temp_allocator)
            if !llm.read_buffer_blocking(resolve, 0, ([^]u8)(raw_data(ticks))[:16 * n]) {
                return false
            }
            if rep == 0 {
                continue
            }
            wall_best = min(wall_best, wall)
            for i in 0..<n {
                ms := f64(ticks[2 * i + 1] - ticks[2 * i]) * period / 1e6
                best[i] = ms if rep == 1 else min(best[i], ms)
            }
        }
        // The whole pass in one compute pass (as the scheduler encodes it): the
        // real GPU time, gaps between dispatches included.
        one_pass := f64(1e30)
        for rep in 0..<4 {
            llm.gpu_pass_upload(c, table, outputs)
            encoder := wgpu.DeviceCreateCommandEncoder(device, nil)
            writes := wgpu.PassTimestampWrites{querySet = queries, beginningOfPassWriteIndex = 0, endOfPassWriteIndex = 1}
            pass := wgpu.CommandEncoderBeginComputePass(encoder, &wgpu.ComputePassDescriptor{timestampWrites = &writes})
            llm.gpu_pass_encode(c, pass, rows, len(outputs))
            wgpu.ComputePassEncoderEnd(pass)
            wgpu.ComputePassEncoderRelease(pass)
            commands := wgpu.CommandEncoderFinish(encoder, nil)
            wgpu.QueueSubmit(queue, {commands})
            wgpu.CommandBufferRelease(commands)
            wgpu.CommandEncoderRelease(encoder)
            wait_gpu()
            encoder = wgpu.DeviceCreateCommandEncoder(device, nil)
            wgpu.CommandEncoderResolveQuerySet(encoder, queries, 0, 2, resolve, 0)
            commands = wgpu.CommandEncoderFinish(encoder, nil)
            wgpu.QueueSubmit(queue, {commands})
            wgpu.CommandBufferRelease(commands)
            wgpu.CommandEncoderRelease(encoder)
            ticks: [2]u64
            if !llm.read_buffer_blocking(resolve, 0, ([^]u8)(&ticks)[:16]) {
                return false
            }
            if rep > 0 {
                one_pass = min(one_pass, f64(ticks[1] - ticks[0]) * period / 1e6)
            }
        }
        Kind :: struct { ms: f64, count: int, bytes: f64, flops: f64 }
        kinds: map[string]Kind
        defer delete(kinds)
        order := make([dynamic]string, context.temp_allocator)
        total: f64
        for d, i in c.graph {
            kind := kernel_kind(d.label)
            if kind not_in kinds {
                append(&order, kind)
            }
            k := kinds[kind]
            k.ms += best[i]
            k.count += 1
            r := rows if d.rows_sel == llm.ROWS_ALL else len(outputs)
            k.bytes += llm.gpu_dispatch_cost(c, i, rows, len(outputs), 100 + f64(rows) / 2)
            if d.grid == .Matmul {
                k.flops += 2 * f64(d.per_row) * f64(r) * f64(c.m.hp.n_embd if strings.contains(kind, "down") == false else c.m.hp.n_ff)
            }
            kinds[kind] = k
            total += best[i]
        }
        slice.sort_by(order[:], proc(a, b: string) -> bool { return a < b })
        fmt.printfln("profile: %d row(s): GPU %.2f ms (sum of dispatches), %.2f ms in one compute pass (%+.1f us per dispatch), wall %.2f ms (one pass per dispatch) -> %.0f tokens/s",
            rows, total, one_pass, 1000 * (one_pass - total) / f64(n), wall_best, f64(rows) / (one_pass / 1000))
        fmt.printfln("  %-16s %5s %9s %6s %9s %9s", "kernel", "count", "ms", "%", "GB/s*", "GFLOP/s")
        for kind in order {
            k := kinds[kind]
            fmt.printfln("  %-16s %5d %9.3f %5.1f%% %9.1f %9.1f", kind, k.count, k.ms, 100 * k.ms / total, k.bytes / (k.ms * 1e6), k.flops / (k.ms * 1e6))
        }
    }
    fmt.println("  (* GB/s: the scheduler's traffic estimate per ms, weights once per 8-row tile)")
    return true
}

// ---------------------------------------------------------------------------
// --prefix-test: prefix reuse must not change answers
// ---------------------------------------------------------------------------

PREFIX_CASES :: 16

Prefix_Test :: struct {
    frame:    int,
    cases:    []Choice_Case,
    phase:    int, // 0: reuse off (reference), 1: reuse on, 2: done
    index:    int,
    request:  obsidon.Llm_Request,
    picks:    [2][PREFIX_CASES]int,
    probs:    [2][PREFIX_CASES][llm.MAX_CHOICES]f32,
    start:    time.Time,
    seconds:  [2]f64,
    read:     [2]int, // prompt tokens read
    reused:   [2]int,
    stats0:   obsidon.Llm_Stats,
}

prefix_test_update :: proc(scene: ^Bench_Scene) -> bool {
    t := &scene.pre
    model := scene.model
    t.frame += 1
    if t.frame < 5 {
        return false
    }
    if t.cases == nil {
        data, err := os.read_entire_file(scene.prefix_test, context.allocator)
        if err != nil || json.unmarshal(data, &t.cases) != nil || len(t.cases) < PREFIX_CASES {
            fmt.printfln("prefix test: can't read %d cases from %s", PREFIX_CASES, scene.prefix_test)
            scene.failed = true
            return true
        }
    }
    if t.request.model != nil {
        st := obsidon.llm_status(t.request)
        if st == .Queued || st == .Running {
            return false
        }
        if st != .Done {
            fmt.printfln("prefix test: case %d is %v", t.index, st)
            scene.failed = true
            return true
        }
        t.picks[t.phase][t.index] = obsidon.llm_decision(t.request)
        copy(t.probs[t.phase][t.index][:], obsidon.llm_decision_probs(t.request))
        obsidon.llm_release(t.request)
        t.request = {}
        t.index += 1
    }
    if t.index == PREFIX_CASES {
        st := obsidon.llm_stats(model)
        t.seconds[t.phase] = time.duration_seconds(time.since(t.start))
        t.read[t.phase] = st.prompt_tokens - t.stats0.prompt_tokens
        t.reused[t.phase] = st.reused_tokens - t.stats0.reused_tokens
        t.phase += 1
        t.index = 0
    }
    if t.phase == 2 {
        ok := true
        worst: f32
        for i in 0..<PREFIX_CASES {
            if t.picks[0][i] != t.picks[1][i] {
                fmt.printfln("prefix test: case %d picks %d without reuse, %d with", i, t.picks[0][i], t.picks[1][i])
                ok = false
            }
            for k in 0..<len(t.cases[i].answers) {
                worst = max(worst, abs(t.probs[0][i][k] - t.probs[1][i][k]))
            }
        }
        ok = ok && worst < 0.01 && t.reused[1] > 0
        for phase in 0..<2 {
            fmt.printfln("prefix test: reuse %s: %d prompt tokens read, %d reused, %.1f s",
                "off" if phase == 0 else "on ", t.read[phase], t.reused[phase], t.seconds[phase])
        }
        fmt.printfln("prefix test: same picks, max probability difference %.5f", worst)
        fmt.printfln("prefix test: %s", "PASS" if ok else "FAIL")
        scene.failed = !ok
        return true
    }
    if t.index == 0 {
        model.settings.no_prefix_reuse = t.phase == 0
        t.stats0 = obsidon.llm_stats(model)
        t.start = time.now()
    }
    c := t.cases[t.index]
    prompt := obsidon.llm_chat_prompt(model, c.system, c.user, context.temp_allocator)
    t.request = obsidon.llm_decide(model, prompt, c.answers)
    return false
}

// ---------------------------------------------------------------------------
// --gpu-vs-cpu: the GPU pass against the CPU reference on the same weights
// ---------------------------------------------------------------------------

// GPU vs CPU reference on the same weights: 0.03 nats with f32 tiles, 0.06 with f16 (see gpu_tolerance).

gpu_vs_cpu_test :: proc(model: ^obsidon.Llm_Model, path: string) -> bool {
    data, err := os.read_entire_file(path, context.allocator)
    if err != nil {
        fmt.printfln("gpu vs cpu: can't read %s", path)
        return false
    }
    defer delete(data)
    cases: []Reference_Case
    if json.unmarshal(data, &cases) != nil {
        return false
    }
    ref, ok := llm.reference_create(model, 512)
    if !ok {
        return false
    }
    defer llm.reference_destroy(ref)
    c, cok := llm.gpu_context_create(model, max_rows = 64, slots = 1, n_ctx = 512)
    if !cok {
        return false
    }
    defer llm.gpu_context_destroy(c)
    cpu := make([]f32, model.hp.n_vocab)
    defer delete(cpu)
    lc := make([]f64, model.hp.n_vocab)
    defer delete(lc)
    lg := make([]f64, model.hp.n_vocab)
    defer delete(lg)
    steps, same := 0, 0
    worst: f64
    for rc in cases {
        prompt := obsidon.llm_tokenize(model, rc.prompt, context.temp_allocator)
        tokens := make([dynamic]obsidon.Llm_Token, context.temp_allocator)
        append(&tokens, ..prompt)
        for st in rc.steps[:len(rc.steps) - 1] {
            append(&tokens, st.id)
        }
        // CPU: token by token; GPU: the prompt as one batch, then token by token.
        gpu := gpu_prefill(c, prompt, 0)
        for pos in 0..<len(tokens) {
            llm.reference_forward(ref, tokens[pos], pos, cpu)
            if pos >= len(prompt) {
                gpu = llm.gpu_forward_blocking(c, {{token = tokens[pos], pos = pos, slot = 0}}, {0})
            }
            if pos < len(prompt) - 1 {
                continue
            }
            log_softmax(cpu, lc)
            log_softmax(gpu, lg)
            top := make([dynamic]int, context.temp_allocator)
            for _ in 0..<5 {
                best := -1
                for i in 0..<len(lc) {
                    if !slice.contains(top[:], i) && (best < 0 || lc[i] > lc[best]) do best = i
                }
                append(&top, best)
            }
            gbest := 0
            for i in 1..<len(lg) {
                if lg[i] > lg[gbest] do gbest = i
            }
            steps += 1
            same += 1 if gbest == top[0] else 0
            for t in top {
                worst = max(worst, abs(lc[t] - lg[t]))
            }
        }
    }
    pass := worst < (0.06 if f16_tiles(model) else 0.03) && same == steps
    fmt.printfln("gpu vs cpu: %s - %d / %d greedy picks same, max log-prob diff %.4f (CPU top 5; %s)", "PASS" if pass else "FAIL", same, steps, worst, "f16 tiles" if f16_tiles(model) else "f32")
    return pass
}

// ---------------------------------------------------------------------------
// --dot4-bench: packed int8 dot products (dot4I8Packed) vs f32 FMAs, same
// number of multiply-adds; tells whether the driver has a native instruction.
// ---------------------------------------------------------------------------

DOT4_I8_WGSL :: `
@group(0) @binding(0) var<storage, read_write> Out: array<i32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    var a0 = id.x; var a1 = id.x * 3u; var a2 = id.x * 5u; var a3 = id.x * 7u;
    let b = 0x01020304u ^ id.x;
    var s0 = 0; var s1 = 0; var s2 = 0; var s3 = 0;
    for (var i = 0u; i < 1024u; i++) {
        s0 += dot4I8Packed(a0, b); s1 += dot4I8Packed(a1, b);
        s2 += dot4I8Packed(a2, b); s3 += dot4I8Packed(a3, b);
        a0 += 0x01010101u; a1 += 0x01010101u; a2 += 0x01010101u; a3 += 0x01010101u;
    }
    Out[id.x] = s0 + s1 + s2 + s3;
}`

DOT4_F32_WGSL :: `
@group(0) @binding(0) var<storage, read_write> Out: array<i32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    var a0 = vec4<f32>(f32(id.x)); var a1 = a0 * 3.0; var a2 = a0 * 5.0; var a3 = a0 * 7.0;
    let b = vec4<f32>(1.0, 2.0, 3.0, 4.0);
    var s0 = vec4<f32>(0.0); var s1 = s0; var s2 = s0; var s3 = s0;
    for (var i = 0u; i < 1024u; i++) {
        s0 = fma(a0, b, s0); s1 = fma(a1, b, s1); s2 = fma(a2, b, s2); s3 = fma(a3, b, s3);
        a0 += vec4<f32>(1.0); a1 += vec4<f32>(1.0); a2 += vec4<f32>(1.0); a3 += vec4<f32>(1.0);
    }
    Out[id.x] = i32(dot(s0 + s1 + s2 + s3, vec4<f32>(1.0)));
}`

DOT4_F16_WGSL :: `enable f16;
@group(0) @binding(0) var<storage, read_write> Out: array<i32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    var a0 = vec4<f16>(f16(id.x & 7u)); var a1 = a0 * 0.5h; var a2 = a0 * 0.25h; var a3 = a0 * 0.125h;
    let b = vec4<f16>(0.001h, 0.002h, 0.003h, 0.004h);
    var s0 = vec4<f16>(0.0h); var s1 = s0; var s2 = s0; var s3 = s0;
    for (var i = 0u; i < 1024u; i++) {
        s0 = fma(a0, b, s0); s1 = fma(a1, b, s1); s2 = fma(a2, b, s2); s3 = fma(a3, b, s3);
        a0 += vec4<f16>(0.001h); a1 += vec4<f16>(0.001h); a2 += vec4<f16>(0.001h); a3 += vec4<f16>(0.001h);
    }
    Out[id.x] = i32(dot(vec4<f32>(s0 + s1 + s2 + s3), vec4<f32>(1.0)));
}`

dot4_bench :: proc() {
    device := renderer.get_device()
    queue := renderer.get_queue()
    threads :: 256 * 4096
    out := wgpu.DeviceCreateBuffer(device, &wgpu.BufferDescriptor{label = "dot4 out", size = threads * 4, usage = {.Storage}})
    defer { wgpu.BufferDestroy(out); wgpu.BufferRelease(out) }
    queries := wgpu.DeviceCreateQuerySet(device, &wgpu.QuerySetDescriptor{type = .Timestamp, count = 2})
    defer wgpu.QuerySetRelease(queries)
    resolve := wgpu.DeviceCreateBuffer(device, &wgpu.BufferDescriptor{size = 16, usage = {.QueryResolve, .CopySrc}})
    defer { wgpu.BufferDestroy(resolve); wgpu.BufferRelease(resolve) }
    period := f64(wgpu.QueueGetTimestampPeriod(queue))
    names := [3]string{"dot4I8Packed", "f32 fma     ", "f16 fma     "}
    for src, k in ([]string{DOT4_I8_WGSL, DOT4_F32_WGSL, DOT4_F16_WGSL}) {
        if k == 2 && !renderer.has_f16() {
            continue
        }
        module := renderer.create_module(src, "dot4 bench")
        pipeline := wgpu.DeviceCreateComputePipeline(device, &wgpu.ComputePipelineDescriptor{compute = {module = module, entryPoint = "main"}})
        layout := wgpu.ComputePipelineGetBindGroupLayout(pipeline, 0)
        entry := wgpu.BindGroupEntry{binding = 0, buffer = out, size = wgpu.WHOLE_SIZE}
        group := wgpu.DeviceCreateBindGroup(device, &wgpu.BindGroupDescriptor{layout = layout, entryCount = 1, entries = &entry})
        best := f64(1e30)
        for rep in 0..<4 {
            encoder := wgpu.DeviceCreateCommandEncoder(device, nil)
            writes := wgpu.PassTimestampWrites{querySet = queries, beginningOfPassWriteIndex = 0, endOfPassWriteIndex = 1}
            pass := wgpu.CommandEncoderBeginComputePass(encoder, &wgpu.ComputePassDescriptor{timestampWrites = &writes})
            wgpu.ComputePassEncoderSetPipeline(pass, pipeline)
            wgpu.ComputePassEncoderSetBindGroup(pass, 0, group)
            wgpu.ComputePassEncoderDispatchWorkgroups(pass, threads / 256, 1, 1)
            wgpu.ComputePassEncoderEnd(pass)
            wgpu.ComputePassEncoderRelease(pass)
            commands := wgpu.CommandEncoderFinish(encoder, nil)
            wgpu.QueueSubmit(queue, {commands})
            wgpu.CommandBufferRelease(commands)
            wgpu.CommandEncoderRelease(encoder)
            wait_gpu()
            encoder = wgpu.DeviceCreateCommandEncoder(device, nil)
            wgpu.CommandEncoderResolveQuerySet(encoder, queries, 0, 2, resolve, 0)
            commands = wgpu.CommandEncoderFinish(encoder, nil)
            wgpu.QueueSubmit(queue, {commands})
            wgpu.CommandBufferRelease(commands)
            wgpu.CommandEncoderRelease(encoder)
            ticks: [2]u64
            llm.read_buffer_blocking(resolve, 0, ([^]u8)(&ticks)[:16])
            if rep > 0 {
                best = min(best, f64(ticks[1] - ticks[0]) * period / 1e6)
            }
        }
        macs := f64(threads) * 1024 * 16
        fmt.printfln("dot4 bench: %s %.2f ms, %.0f G multiply-adds/s", names[k], best, macs / (best * 1e6))
        wgpu.BindGroupRelease(group)
        wgpu.BindGroupLayoutRelease(layout)
        wgpu.ComputePipelineRelease(pipeline)
        wgpu.ShaderModuleRelease(module)
    }
}

// ---------------------------------------------------------------------------
// --chat-test: written replies to conversations (prompt work)
// ---------------------------------------------------------------------------

Chat_Case :: struct {
    id:         string,
    system:     string,
    turns:      []obsidon.Llm_Turn,
    samples:    int, // default 3
    max_tokens: int, // default 60
    prefill:    string, // the reply's first words, written for the model (it continues)
    // Penalties (Llm_Params): on the reply's own tokens and those of penalty_text
    repeat_penalty:    f32,
    presence_penalty:  f32,
    frequency_penalty: f32,
    penalty_text:      string,
    dry_multiplier:     f32,
    dry_base:           f32,
    dry_allowed_length: int,
}

Chat_Test :: struct {
    frame:      int,
    started:    bool,
    cases:      []Chat_Case,
    requests:   [dynamic]obsidon.Llm_Request,
    owner:      [dynamic]int,
    start_time: time.Time,
}

chat_test_update :: proc(scene: ^Bench_Scene) -> bool {
    t := &scene.chat
    model := scene.model
    t.frame += 1
    if t.frame < 5 {
        return false
    }
    if !t.started {
        data, err := os.read_entire_file(scene.chat_test, context.allocator)
        if err != nil || json.unmarshal(data, &t.cases) != nil {
            fmt.printfln("chat test: can't read %s", scene.chat_test)
            scene.failed = true
            return true
        }
        for c, i in t.cases {
            prompt := obsidon.llm_chat_prompt_turns(model, c.system, c.turns, context.temp_allocator)
            prompt = strings.concatenate({prompt, c.prefill}, context.temp_allocator)
            n := c.samples if c.samples > 0 else 3
            for k in 0..<n {
                params := obsidon.LLM_DEFAULT_PARAMS
                params.max_tokens = c.max_tokens if c.max_tokens > 0 else 60
                params.seed = u64(k + 1)
                params.repeat_penalty = c.repeat_penalty
                params.presence_penalty = c.presence_penalty
                params.frequency_penalty = c.frequency_penalty
                params.penalty_text = c.penalty_text
                params.dry_multiplier = c.dry_multiplier
                params.dry_base = c.dry_base
                params.dry_allowed_length = c.dry_allowed_length
                append(&t.requests, obsidon.llm_generate(model, prompt, params))
                append(&t.owner, i)
            }
        }
        t.start_time = time.now()
        t.started = true
        return false
    }
    for r in t.requests {
        st := obsidon.llm_status(r)
        if st == .Queued || st == .Running {
            return false
        }
    }
    last := -1
    for r, k in t.requests {
        i := t.owner[k]
        if i != last {
            c := t.cases[i]
            fmt.printfln("chat test: == %s", c.id)
            if len(c.turns) > 0 {
                fmt.printfln("chat test:    > %s", c.turns[len(c.turns) - 1].text)
            }
            last = i
        }
        fmt.printfln("chat test:    %q", strings.concatenate({t.cases[i].prefill, obsidon.llm_text(r)}, context.temp_allocator))
        obsidon.llm_release(r)
    }
    fmt.printfln("chat test: %d replies in %.1f s", len(t.requests), time.duration_seconds(time.since(t.start_time)))
    return true
}
