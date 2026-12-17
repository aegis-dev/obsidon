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

// Tokenizer: GPT-2 style byte-level BPE (tokenizer.ggml.model = "gpt2") as used
// by Qwen, LFM and most current models.
//
// Encoding: special tokens (control / user defined, e.g. <|im_start|>) are cut
// out of the text first; the rest is split by the model's pre-tokenizer
// (a regex in llama.cpp, written out by hand here), each piece's bytes are
// mapped to printable runes (GPT-2 byte mapping) and merged pairwise by merge
// rank until no merge applies. Matches llama.cpp's llama_tokenize with
// parse_special = true.

import "core:log"
import "core:slice"
import "core:strings"
import "core:unicode"
import "core:unicode/utf8"

Token :: i32

TOKEN_NONE :: Token(-1)

// tokenizer.ggml.token_type values.
Token_Kind :: enum u8 {
    Undefined    = 0,
    Normal       = 1,
    Unknown      = 2,
    Control      = 3,
    User_Defined = 4,
    Unused       = 5,
    Byte         = 6,
}

Pre_Tokenizer :: enum {
    Qwen2, // (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
}

Chat_Template :: enum {
    None,
    ChatML, // <|im_start|>role\n...<|im_end|>\n
}

Tokenizer :: struct {
    tokens:      []string, // token text (GPT-2 mapped runes for normal tokens), points into the GGUF header
    kinds:       []Token_Kind,
    ids:         map[string]Token,
    merge_ranks: map[string]i32, // "left right" -> rank (lower merges first)
    specials:    []Token,        // control / user defined tokens, longest text first
    special_first: [256]bool,    // a special token starts with this byte
    pre:         Pre_Tokenizer,
    template:    Chat_Template,
    bos, eos:    Token,
    eot:         Token, // end of turn (<|im_end|>), stops generation like eos
    think_start: Token, // <think> if the model has it and its chat template thinks (else TOKEN_NONE)
    add_bos:     bool,
    byte_rune:   [256]rune,
    rune_byte:   map[rune]u8,
}

// GPT-2's reversible byte -> printable rune table.
@(private)
build_byte_map :: proc(t: ^Tokenizer) {
    printable :: proc(b: int) -> bool {
        return (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF)
    }
    n := 0
    for b in 0..<256 {
        r := rune(b) if printable(b) else rune(256 + n)
        if !printable(b) {
            n += 1
        }
        t.byte_rune[b] = r
        t.rune_byte[r] = u8(b)
    }
}

tokenizer_init :: proc(t: ^Tokenizer, g: ^Gguf) -> bool {
    model := gguf_get_string(g, "tokenizer.ggml.model")
    if model != "gpt2" {
        log.errorf("llm: tokenizer '%s' not supported (only gpt2 / byte-level BPE)", model)
        return false
    }
    tokens, has_tokens := g.metadata["tokenizer.ggml.tokens"].([]string)
    merges, has_merges := g.metadata["tokenizer.ggml.merges"].([]string)
    if !has_tokens || !has_merges {
        log.error("llm: the model has no tokenizer vocabulary / merges")
        return false
    }
    t.tokens = tokens
    t.kinds = make([]Token_Kind, len(tokens))
    types, _ := g.metadata["tokenizer.ggml.token_type"].([]i64)
    for i in 0..<len(tokens) {
        t.kinds[i] = Token_Kind(types[i]) if i < len(types) else .Normal
    }
    reserve(&t.ids, len(tokens))
    for text, i in tokens {
        t.ids[text] = Token(i)
    }
    reserve(&t.merge_ranks, len(merges))
    for m, i in merges {
        t.merge_ranks[m] = i32(i)
    }

    // Special tokens, longest first so "<|im_start|>" wins over a shorter prefix.
    Special :: struct { length: int, id: Token }
    found: [dynamic]Special
    defer delete(found)
    for kind, i in t.kinds {
        if (kind == .Control || kind == .User_Defined) && len(tokens[i]) > 0 {
            append(&found, Special{len(tokens[i]), Token(i)})
            t.special_first[tokens[i][0]] = true
        }
    }
    slice.stable_sort_by(found[:], proc(a, b: Special) -> bool { return a.length > b.length })
    t.specials = make([]Token, len(found))
    for sp, i in found {
        t.specials[i] = sp.id
    }

    pre := gguf_get_string(g, "tokenizer.ggml.pre")
    switch pre {
    case "qwen2":
        t.pre = .Qwen2
    case:
        log.warnf("llm: pre-tokenizer '%s' not implemented, using qwen2's (tokens may differ from llama.cpp)", pre)
        t.pre = .Qwen2
    }

    t.bos = Token(gguf_get_int(g, "tokenizer.ggml.bos_token_id", -1))
    t.eos = Token(gguf_get_int(g, "tokenizer.ggml.eos_token_id", -1))
    t.add_bos = gguf_get_bool(g, "tokenizer.ggml.add_bos_token", false)
    t.eot = t.ids["<|im_end|>"] or_else TOKEN_NONE
    t.think_start = t.ids["<think>"] or_else TOKEN_NONE
    template := gguf_get_string(g, "tokenizer.chat_template")
    if template == "" {
        // No template in the file (some re-uploads, e.g. an abliterated Qwen3):
        // the architecture's own. Qwen3 thinks unless told not to, so it needs the
        // empty think block, or it starts reasoning instead of answering.
        if gguf_get_string(g, "general.architecture") != "qwen3" {
            t.think_start = TOKEN_NONE
        }
        t.template = .ChatML if "<|im_start|>" in t.ids else .None
    } else {
        if !strings.contains(template, "<think>") {
            // The token alone isn't enough: some models carry it in the vocab but
            // their template never thinks (MNN-Pocket); an empty think block would
            // be a prompt they never saw.
            t.think_start = TOKEN_NONE
        }
        t.template = .ChatML if strings.contains(template, "<|im_start|>") else .None
    }
    build_byte_map(t)
    return true
}

tokenizer_destroy :: proc(t: ^Tokenizer) {
    delete(t.kinds)
    delete(t.ids)
    delete(t.merge_ranks)
    delete(t.specials)
    delete(t.rune_byte)
    t^ = {}
}

// Appends the tokens of `text` to `out`. Special tokens written in the text
// (<|im_start|> ...) become their ids when `parse_special` is set.
tokenize :: proc(t: ^Tokenizer, text: string, out: ^[dynamic]Token, parse_special := true, add_bos := false) {
    if add_bos && t.bos >= 0 {
        append(out, t.bos)
    }
    rest := text
    for len(rest) > 0 {
        // Next special token in the text.
        cut, cut_len := len(rest), 0
        special := TOKEN_NONE
        if parse_special {
            for i := 0; i < len(rest) && special == TOKEN_NONE; i += 1 {
                if !t.special_first[rest[i]] {
                    continue
                }
                for s in t.specials {
                    st := t.tokens[s]
                    if strings.has_prefix(rest[i:], st) {
                        cut, cut_len, special = i, len(st), s
                        break
                    }
                }
            }
        }
        if cut > 0 {
            tokenize_fragment(t, rest[:cut], out)
        }
        if special == TOKEN_NONE {
            break
        }
        append(out, special)
        rest = rest[cut + cut_len:]
    }
}

// Byte-level BPE on text without special tokens.
@(private)
tokenize_fragment :: proc(t: ^Tokenizer, text: string, out: ^[dynamic]Token) {
    runes := utf8.string_to_runes(text, context.temp_allocator)
    offsets := make([]int, len(runes) + 1, context.temp_allocator) // byte offset of each rune
    {
        i := 0
        for _, at in text {
            offsets[i] = at
            i += 1
        }
        offsets[len(runes)] = len(text)
    }
    for start := 0; start < len(runes); {
        n := pre_split_qwen2(runes[start:])
        if n <= 0 {
            n = 1
        }
        bpe_piece(t, text[offsets[start]:offsets[start + n]], out)
        start += n
    }
}

@(private)
is_letter :: #force_inline proc(r: rune) -> bool { return unicode.is_letter(r) }
@(private)
is_number :: #force_inline proc(r: rune) -> bool { return unicode.is_number(r) }
@(private)
is_space :: #force_inline proc(r: rune) -> bool { return unicode.is_space(r) }
@(private)
is_newline :: #force_inline proc(r: rune) -> bool { return r == '\r' || r == '\n' }

// Length (in runes) of the pre-tokenizer match at the start of `s`, trying the
// alternatives of the Qwen2 regex in order like a backtracking regex engine.
@(private)
pre_split_qwen2 :: proc(s: []rune) -> int {
    n := len(s)
    c0 := s[0]

    // '[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD]
    if c0 == '\'' && n >= 2 {
        c1 := unicode.to_lower(s[1])
        switch c1 {
        case 's', 't', 'm', 'd':
            return 2
        case 'r', 'v':
            if n >= 3 && unicode.to_lower(s[2]) == 'e' { return 3 }
        case 'l':
            if n >= 3 && unicode.to_lower(s[2]) == 'l' { return 3 }
        }
    }

    // [^\r\n\p{L}\p{N}]?\p{L}+
    {
        i := 0
        if !is_newline(c0) && !is_letter(c0) && !is_number(c0) && n >= 2 && is_letter(s[1]) {
            i = 1
        }
        if i < n && is_letter(s[i]) {
            for i < n && is_letter(s[i]) {
                i += 1
            }
            return i
        }
    }

    // \p{N}
    if is_number(c0) {
        return 1
    }

    // ' ?[^\s\p{L}\p{N}]+[\r\n]*'
    {
        other :: proc(r: rune) -> bool { return !is_space(r) && !is_letter(r) && !is_number(r) }
        i := 0
        if c0 == ' ' && n >= 2 && other(s[1]) {
            i = 1
        }
        if i < n && other(s[i]) {
            for i < n && other(s[i]) {
                i += 1
            }
            for i < n && is_newline(s[i]) {
                i += 1
            }
            return i
        }
    }

    // Whitespace run [0, j).
    j := 0
    for j < n && is_space(s[j]) {
        j += 1
    }
    if j > 0 {
        // \s*[\r\n]+ : up to and including the last newline of the run
        for k := j - 1; k >= 0; k -= 1 {
            if is_newline(s[k]) {
                return k + 1
            }
        }
        // \s+(?!\S) : the run, minus its last space when a non-space follows
        if j == n {
            return j
        }
        if j >= 2 {
            return j - 1
        }
        // \s+
        return j
    }
    return 1
}

// Merges one pre-tokenized piece and appends its tokens.
@(private)
bpe_piece :: proc(t: ^Tokenizer, piece: string, out: ^[dynamic]Token) {
    // Bytes -> mapped runes, one symbol per byte.
    symbols := make([dynamic]string, 0, len(piece), context.temp_allocator)
    for i in 0..<len(piece) {
        buf, w := utf8.encode_rune(t.byte_rune[piece[i]])
        append(&symbols, strings.clone(string(buf[:w]), context.temp_allocator))
    }
    key := make([dynamic]u8, 0, 64, context.temp_allocator)
    for len(symbols) > 1 {
        best, best_rank := -1, i32(max(i32))
        for i in 0..<len(symbols) - 1 {
            clear(&key)
            append(&key, symbols[i])
            append(&key, ' ')
            append(&key, symbols[i + 1])
            if rank, found := t.merge_ranks[string(key[:])]; found && rank < best_rank {
                best, best_rank = i, rank
            }
        }
        if best < 0 {
            break
        }
        symbols[best] = strings.concatenate({symbols[best], symbols[best + 1]}, context.temp_allocator)
        ordered_remove(&symbols, best + 1)
    }
    for s in symbols {
        if id, found := t.ids[s]; found {
            append(out, id)
            continue
        }
        // Not in the vocabulary (should not happen with byte-level BPE): bytes one by one.
        for r in s {
            buf, w := utf8.encode_rune(r)
            if id, found := t.ids[string(buf[:w])]; found {
                append(out, id)
            }
        }
    }
}

// Appends the text of a token. Control tokens only with `special`.
token_to_text :: proc(t: ^Tokenizer, token: Token, out: ^[dynamic]u8, special := false) {
    if token < 0 || int(token) >= len(t.tokens) {
        return
    }
    text := t.tokens[token]
    switch t.kinds[token] {
    case .Control:
        if special {
            append(out, text)
        }
    case .User_Defined:
        append(out, text)
    case .Normal, .Undefined, .Unknown, .Unused, .Byte:
        for r in text {
            if b, found := t.rune_byte[r]; found {
                append(out, b)
            } else {
                buf, w := utf8.encode_rune(r)
                append(out, string(buf[:w]))
            }
        }
    }
}

detokenize :: proc(t: ^Tokenizer, tokens: []Token, special := false, allocator := context.allocator) -> string {
    out := make([dynamic]u8, allocator)
    for tok in tokens {
        token_to_text(t, tok, &out, special)
    }
    return string(out[:])
}

// One turn of a conversation: the user's or the assistant's (a reply it gave).
Turn :: struct {
    assistant: bool,
    text:      string,
}

// The model's chat prompt for one system + user turn, ending where the
// assistant's reply starts. Thinking models get an empty think block (replies
// without the reasoning preamble).
chat_prompt :: proc(t: ^Tokenizer, system, user: string, allocator := context.allocator) -> string {
    turns := [1]Turn{{text = user}}
    return chat_prompt_turns(t, system, turns[:], allocator)
}

// The chat prompt for a conversation: the system message, then the turns in
// order (normally ending with a user turn), ending where the assistant's next
// reply starts. Earlier assistant turns carry no think block (as the models'
// own templates render history); only the reply to come gets the empty one.
chat_prompt_turns :: proc(t: ^Tokenizer, system: string, turns: []Turn, allocator := context.allocator) -> string {
    b := strings.builder_make(allocator)
    switch t.template {
    case .ChatML, .None:
        if system != "" {
            strings.write_string(&b, "<|im_start|>system\n")
            strings.write_string(&b, system)
            strings.write_string(&b, "<|im_end|>\n")
        }
        for turn in turns {
            strings.write_string(&b, "<|im_start|>assistant\n" if turn.assistant else "<|im_start|>user\n")
            strings.write_string(&b, turn.text)
            strings.write_string(&b, "<|im_end|>\n")
        }
        strings.write_string(&b, "<|im_start|>assistant\n")
        if t.think_start != TOKEN_NONE {
            strings.write_string(&b, "<think>\n\n</think>\n\n")
        }
    }
    return strings.to_string(b)
}
