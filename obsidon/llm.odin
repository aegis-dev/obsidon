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

package obsidon

// Embedded language models (GGUF files, llama.cpp's format).
//
// The model runs on the renderer's GPU device as compute work queued with the
// frames, so it never stalls the game:
//
//     model, ok := obsidon.llm_load("models/Qwen3-0.6B-Q8_0.gguf")
//     info := obsidon.llm_info(model)
//     ...
//     obsidon.llm_destroy(model)
//
// Load after the game started (in Scene.on_create or later). Supported weight
// formats so far: F32, F16, BF16, Q8_0, Q4_K, Q6_K (Q4_K_M files).

import "internal/llm"

Llm_Model    :: llm.Model
Llm_Info     :: llm.Info

// max_sequences: requests decoded together; context_size: tokens per request
// (prompt + reply); frame_budget_ms: GPU time per frame spent on inference.
Llm_Settings :: llm.Settings

LLM_DEFAULT_SETTINGS :: llm.DEFAULT_SETTINGS

// Loads a GGUF model and uploads its weights to the GPU. Returns false (and
// logs why) for missing files, unknown formats or tensors too big to bind.
llm_load :: proc(path: string, settings := LLM_DEFAULT_SETTINGS) -> (^Llm_Model, bool) {
    return llm.load(path, settings)
}

llm_destroy :: proc(model: ^Llm_Model) {
    llm.destroy(model)
}

llm_info :: proc(model: ^Llm_Model) -> Llm_Info {
    return llm.info(model)
}

Llm_Token :: llm.Token

// The model's tokens for `text`. Special tokens written in the text
// (e.g. <|im_start|>) become their ids.
llm_tokenize :: proc(model: ^Llm_Model, text: string, allocator := context.allocator) -> []Llm_Token {
    out := make([dynamic]Llm_Token, allocator)
    llm.tokenize(&model.tokenizer, text, &out, add_bos = model.tokenizer.add_bos)
    return out[:]
}

// Text of tokens. `special`: include control tokens (<|im_end|> ...).
llm_detokenize :: proc(model: ^Llm_Model, tokens: []Llm_Token, special := false, allocator := context.allocator) -> string {
    return llm.detokenize(&model.tokenizer, tokens, special, allocator)
}

// A prompt in the model's chat format: one system and one user message, ready
// for the assistant's reply. Thinking models are asked to answer directly.
llm_chat_prompt :: proc(model: ^Llm_Model, system, user: string, allocator := context.allocator) -> string {
    return llm.chat_prompt(&model.tokenizer, system, user, allocator)
}

// One turn of a conversation for llm_chat_prompt_turns: the user's, or a reply
// the assistant gave (assistant = true).
Llm_Turn :: llm.Turn

// A prompt in the model's chat format for a whole conversation: the system
// message, then the turns in order (normally ending with the user's), ready for
// the assistant's next reply. llm_chat_prompt is the one-turn case. Prompts of
// a growing conversation share their start, so prefix reuse reads only the new
// turns.
llm_chat_prompt_turns :: proc(model: ^Llm_Model, system: string, turns: []Llm_Turn, allocator := context.allocator) -> string {
    return llm.chat_prompt_turns(&model.tokenizer, system, turns, allocator)
}

// ---------------------------------------------------------------------------
// Requests: queued, run over the next frames, never blocking.
//
//     request := obsidon.llm_generate(model, obsidon.llm_chat_prompt(model, system, question))
//     ... later frames:
//     if obsidon.llm_status(request) == .Done {
//         reply := obsidon.llm_text(request)
//         obsidon.llm_release(request)
//     }
// ---------------------------------------------------------------------------

Llm_Request :: llm.Handle
Llm_Status  :: llm.Status
Llm_Stats   :: llm.Stats

// max_tokens: reply length limit; temperature: 0 = always the most likely
// token (repeatable), ~0.7 for varied replies; min_p: drops unlikely tokens;
// seed: the same seed and prompt give the same reply.
Llm_Params :: llm.Params

LLM_DEFAULT_PARAMS :: llm.DEFAULT_PARAMS

// Queues a request and returns at once. Its status turns .Done (or .Failed)
// some frames later; llm_text streams the reply meanwhile.
llm_generate :: proc(model: ^Llm_Model, prompt: string, params := LLM_DEFAULT_PARAMS) -> Llm_Request {
    return llm.generate(model, prompt, params)
}

llm_status :: proc(request: Llm_Request) -> Llm_Status {
    return llm.status(request)
}

// The reply so far (complete UTF-8 only). Valid until the next frame.
llm_text :: proc(request: Llm_Request) -> string {
    return llm.text(request)
}

llm_cancel :: proc(request: Llm_Request) {
    llm.cancel(request)
}

// Frees the request's memory; cancels it if it still runs. Every request
// must be released (the handle is invalid afterwards).
llm_release :: proc(request: Llm_Request) {
    llm.release(request)
}

// ---------------------------------------------------------------------------
// Decisions: one forward pass over the prompt, no generation loop.
//
//     prompt := obsidon.llm_chat_prompt(model, system,
//         "...\nA) trade\nB) mine\nC) hunt\nAnswer with the letter only.")
//     request := obsidon.llm_decide(model, prompt, {"A", "B", "C"})
//     ... later frames:
//     if obsidon.llm_status(request) == .Done {
//         pick := obsidon.llm_decision(request)          // 0..2
//         sure := obsidon.llm_decision_probs(request)[pick]
//         obsidon.llm_release(request)
//     }
//
// The answer is the reply's first token, restricted to the first tokens of
// `answers` (up to LLM_MAX_CHOICES, each starting differently: short labels).
// It costs about as much as reading the prompt and shares the passes and the
// frame budget with chat requests. temperature 0 (default): the most likely
// answer; above 0: drawn by probability (seeded).
// ---------------------------------------------------------------------------

LLM_MAX_CHOICES :: llm.MAX_CHOICES

llm_decide :: proc(model: ^Llm_Model, prompt: string, answers: []string, params := Llm_Params{}) -> Llm_Request {
    return llm.decide(model, prompt, answers, params)
}

// Index into the answers once the request is .Done, else -1.
llm_decision :: proc(request: Llm_Request) -> int {
    return llm.choice(request)
}

// The answers' probabilities (the model's softmax over just those answers)
// once .Done, else empty. Valid until the request is released.
llm_decision_probs :: proc(request: Llm_Request) -> []f32 {
    return llm.choice_probs(request)
}

// Where a request's time went: prompt tokens (and how many prefix reuse found
// in a slot's KV cache), output tokens, seconds waiting for a slot, reading the
// prompt and generating. Valid until the request is released.
Llm_Request_Info :: llm.Request_Info

llm_request_info :: proc(request: Llm_Request) -> Llm_Request_Info {
    return llm.request_info(request)
}

llm_stats :: proc(model: ^Llm_Model) -> Llm_Stats {
    return model.sched.stats if model.sched != nil else {}
}

// GPU time per frame spent on inference (Llm_Settings.frame_budget_ms; the
// minimum when the budget is adaptive), from the next frame on.
llm_set_frame_budget :: proc(model: ^Llm_Model, ms: f32) {
    if ms > 0 {
        model.settings.frame_budget_ms = ms
    }
}

// Adaptive budget: inference may take up to max_ms per frame as long as frames
// get at most `slowdown` slower (0.1 = 10%) than without inference - vsync
// slack and idle GPU time go to the model. max_ms 0: the fixed budget.
llm_set_adaptive_budget :: proc(model: ^Llm_Model, max_ms: f32, slowdown: f32) {
    model.settings.max_frame_budget_ms = max_ms
    model.settings.max_frame_slowdown = slowdown
}
