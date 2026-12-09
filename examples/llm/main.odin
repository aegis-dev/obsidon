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

import "core:encoding/json"
import "core:fmt"
import "core:log"
import "core:math"
import "core:os"
import "core:strings"
import "core:time"

import obsidon "../../obsidon"
import "../../obsidon/internal/llm"

Bench_Scene :: struct {
    using scene: obsidon.Scene,
    model_path:  string,
    check:       bool,
    tokenize_test: string,
    model:       ^obsidon.Llm_Model,
    failed:      bool,
}

main :: proc() {
    context.logger = log.create_console_logger(.Info)

    scene := new(Bench_Scene)
    scene.model_path = "models/Qwen3-0.6B-Q8_0.gguf"
    for arg in obsidon.command_line_args()[1:] {
        if strings.has_prefix(arg, "--model=") {
            scene.model_path = arg[len("--model="):]
        } else if arg == "--check" {
            scene.check = true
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
    model, ok := obsidon.llm_load(scene.model_path)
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
    return passed == len(cases)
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
    obsidon.quit_game()
    return nil
}

bench_draw :: proc(s: ^obsidon.Scene) {}

bench_destroy :: proc(s: ^obsidon.Scene) {
    scene := cast(^Bench_Scene)s
    if scene.model != nil {
        obsidon.llm_destroy(scene.model)
    }
}
