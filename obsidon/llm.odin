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
// formats so far: F32, F16, BF16, Q8_0.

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

llm_stats :: proc(model: ^Llm_Model) -> Llm_Stats {
    return model.sched.stats if model.sched != nil else {}
}

// GPU time per frame spent on inference (Llm_Settings.frame_budget_ms), from
// the next frame on: e.g. more while a player waits for a reply.
llm_set_frame_budget :: proc(model: ^Llm_Model, ms: f32) {
    if ms > 0 {
        model.settings.frame_budget_ms = ms
    }
}
