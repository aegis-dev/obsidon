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

// GGUF reader (llama.cpp's model format, version 2 and 3).
//
// The header (metadata + tensor table) is read into memory and kept: metadata
// strings and arrays point into it. Tensor data stays in the file and is read
// tensor by tensor while uploading (gguf_read_tensor).

import "core:encoding/endian"
import "core:log"
import "core:os"
import "core:strings"

GGUF_MAGIC :: 0x46554747 // "GGUF"
GGUF_DEFAULT_ALIGNMENT :: 32

// ggml tensor types (ggml.h, values are stored in the file).
Ggml_Type :: enum u32 {
    F32     = 0,
    F16     = 1,
    Q4_0    = 2,
    Q4_1    = 3,
    Q5_0    = 6,
    Q5_1    = 7,
    Q8_0    = 8,
    Q8_1    = 9,
    Q2_K    = 10,
    Q3_K    = 11,
    Q4_K    = 12,
    Q5_K    = 13,
    Q6_K    = 14,
    Q8_K    = 15,
    IQ2_XXS = 16,
    IQ2_XS  = 17,
    IQ3_XXS = 18,
    IQ1_S   = 19,
    IQ4_NL  = 20,
    IQ3_S   = 21,
    IQ2_S   = 22,
    IQ4_XS  = 23,
    I8      = 24,
    I16     = 25,
    I32     = 26,
    I64     = 27,
    F64     = 28,
    IQ1_M   = 29,
    BF16    = 30,
}

// Elements per block and bytes per block of a type; {0, 0} when unknown.
ggml_type_block :: proc(t: Ggml_Type) -> (elements: int, bytes: int) {
    #partial switch t {
    case .F32:    return 1, 4
    case .F16:    return 1, 2
    case .BF16:   return 1, 2
    case .F64:    return 1, 8
    case .I8:     return 1, 1
    case .I16:    return 1, 2
    case .I32:    return 1, 4
    case .I64:    return 1, 8
    case .Q4_0:   return 32, 18
    case .Q4_1:   return 32, 20
    case .Q5_0:   return 32, 22
    case .Q5_1:   return 32, 24
    case .Q8_0:   return 32, 34
    case .Q8_1:   return 32, 36
    case .Q2_K:   return 256, 84
    case .Q3_K:   return 256, 110
    case .Q4_K:   return 256, 144
    case .Q5_K:   return 256, 176
    case .Q6_K:   return 256, 210
    case .Q8_K:   return 256, 292
    case .IQ4_NL: return 32, 18
    case .IQ4_XS: return 256, 136
    }
    return 0, 0
}

// A metadata value. Arrays are converted to typed slices (integers of any width
// to i64, floats to f64).
Gguf_Value :: union {
    u64,
    i64,
    f64,
    bool,
    string,
    []i64,
    []f64,
    []bool,
    []string,
}

Gguf_Tensor :: struct {
    name:   string,
    dims:   [4]int, // dims[0] is the innermost (row length)
    n_dims: int,
    type:   Ggml_Type,
    offset: i64,    // absolute position in the file
    size:   int,    // bytes
}

Gguf :: struct {
    path:      string,
    version:   u32,
    metadata:  map[string]Gguf_Value,
    tensors:   [dynamic]Gguf_Tensor,
    by_name:   map[string]int, // tensor index
    file_size: i64,
    header:    []u8, // metadata and tensor names point into it
}

@(private)
Gguf_Reader :: struct {
    data: []u8,
    pos:  int,
    ok:   bool,
}

@(private)
reader_take :: proc(r: ^Gguf_Reader, n: int) -> []u8 {
    if !r.ok || n < 0 || r.pos + n > len(r.data) {
        r.ok = false
        return nil
    }
    b := r.data[r.pos:r.pos + n]
    r.pos += n
    return b
}

@(private)
reader_u32 :: proc(r: ^Gguf_Reader) -> u32 {
    v, _ := endian.get_u32(reader_take(r, 4), .Little)
    return v
}

@(private)
reader_u64 :: proc(r: ^Gguf_Reader) -> u64 {
    v, _ := endian.get_u64(reader_take(r, 8), .Little)
    return v
}

@(private)
reader_string :: proc(r: ^Gguf_Reader) -> string {
    n := reader_u64(r)
    if n > u64(len(r.data)) {
        r.ok = false
        return ""
    }
    return string(reader_take(r, int(n)))
}

// One scalar of metadata type `t` (array elements included).
@(private)
reader_scalar :: proc(r: ^Gguf_Reader, t: u32) -> Gguf_Value {
    switch t {
    case 0:  b := reader_take(r, 1); return u64(b[0]) if r.ok else u64(0)
    case 1:  b := reader_take(r, 1); return i64(i8(b[0])) if r.ok else i64(0)
    case 2:  v, _ := endian.get_u16(reader_take(r, 2), .Little); return u64(v)
    case 3:  v, _ := endian.get_i16(reader_take(r, 2), .Little); return i64(v)
    case 4:  return u64(reader_u32(r))
    case 5:  return i64(i32(reader_u32(r)))
    case 6:  v, _ := endian.get_f32(reader_take(r, 4), .Little); return f64(v)
    case 7:  b := reader_take(r, 1); return r.ok && b[0] != 0
    case 8:  return reader_string(r)
    case 10: return reader_u64(r)
    case 11: return i64(reader_u64(r))
    case 12: v, _ := endian.get_f64(reader_take(r, 8), .Little); return v
    }
    r.ok = false
    return nil
}

@(private)
reader_value :: proc(r: ^Gguf_Reader, t: u32) -> Gguf_Value {
    if t != 9 {
        return reader_scalar(r, t)
    }
    elem := reader_u32(r)
    n := int(reader_u64(r))
    if !r.ok || n < 0 || n > len(r.data) {
        r.ok = false
        return nil
    }
    switch elem {
    case 6, 12:
        out := make([]f64, n)
        for i in 0..<n {
            out[i] = reader_scalar(r, elem).(f64) or_else 0
        }
        return out
    case 7:
        out := make([]bool, n)
        for i in 0..<n {
            out[i] = reader_scalar(r, elem).(bool) or_else false
        }
        return out
    case 8:
        out := make([]string, n)
        for i in 0..<n {
            out[i] = reader_string(r)
        }
        return out
    case 0, 1, 2, 3, 4, 5, 10, 11:
        out := make([]i64, n)
        for i in 0..<n {
            switch v in reader_scalar(r, elem) {
            case u64: out[i] = i64(v)
            case i64: out[i] = v
            case f64, bool, string, []i64, []f64, []bool, []string:
            }
        }
        return out
    }
    r.ok = false // nested arrays are not used by any model
    return nil
}

// Parses the header of a GGUF file. The returned Gguf owns its memory (gguf_destroy).
gguf_open :: proc(path: string) -> (g: Gguf, ok: bool) {
    f, err := os.open(path)
    if err != nil {
        log.errorf("llm: can't open %s (%v)", path, err)
        return {}, false
    }
    defer os.close(f)
    file_size, _ := os.file_size(f)

    // Read a prefix and parse; tokenizers make headers of several MB, so grow
    // the prefix until the whole header fits.
    size := min(i64(8 << 20), file_size)
    for {
        buf := make([]u8, int(size))
        n, rerr := os.read_at(f, buf, 0)
        if rerr != nil || i64(n) != size {
            delete(buf)
            log.errorf("llm: can't read %s (%v)", path, rerr)
            return {}, false
        }
        g, ok = gguf_parse(buf)
        if ok {
            g.path = strings.clone(path)
            g.file_size = file_size
            for &t in g.tensors {
                if t.offset + i64(t.size) > file_size {
                    log.errorf("llm: %s: tensor %s is past the end of the file", path, t.name)
                    gguf_destroy(&g)
                    return {}, false
                }
            }
            return g, true
        }
        delete(buf)
        if size >= file_size {
            log.errorf("llm: %s is not a valid GGUF file", path)
            return {}, false
        }
        size = min(size * 4, file_size)
    }
}

// Parses a header from `buf` (which the result keeps). False when `buf` ends
// before the header does, or the data is not GGUF.
@(private)
gguf_parse :: proc(buf: []u8) -> (g: Gguf, ok: bool) {
    r := Gguf_Reader{data = buf, ok = true}
    if reader_u32(&r) != GGUF_MAGIC {
        return {}, false
    }
    g.version = reader_u32(&r)
    tensor_count := int(reader_u64(&r))
    kv_count := int(reader_u64(&r))
    if !r.ok || g.version < 2 || tensor_count < 0 || kv_count < 0 || tensor_count > 1 << 20 || kv_count > 1 << 20 {
        return {}, false
    }

    g.header = buf
    for _ in 0..<kv_count {
        key := reader_string(&r)
        t := reader_u32(&r)
        v := reader_value(&r, t)
        if !r.ok {
            gguf_destroy_parsed(&g)
            return {}, false
        }
        g.metadata[key] = v
    }

    for _ in 0..<tensor_count {
        t: Gguf_Tensor
        t.name = reader_string(&r)
        t.n_dims = int(reader_u32(&r))
        if t.n_dims < 1 || t.n_dims > 4 {
            r.ok = false
        }
        elements := 1
        for d in 0..<4 {
            t.dims[d] = 1
            if d < t.n_dims {
                t.dims[d] = int(reader_u64(&r))
                elements *= t.dims[d]
            }
        }
        t.type = Ggml_Type(reader_u32(&r))
        t.offset = i64(reader_u64(&r))
        block_elements, block_bytes := ggml_type_block(t.type)
        if block_elements > 0 {
            t.size = elements / block_elements * block_bytes
        }
        if !r.ok {
            gguf_destroy_parsed(&g)
            return {}, false
        }
        g.by_name[t.name] = len(g.tensors)
        append(&g.tensors, t)
    }

    // Tensor data starts at the next multiple of the alignment.
    alignment := i64(gguf_get_int(&g, "general.alignment", GGUF_DEFAULT_ALIGNMENT))
    data_start := (i64(r.pos) + alignment - 1) / alignment * alignment
    for &t in g.tensors {
        t.offset += data_start
    }
    return g, true
}

@(private)
gguf_destroy_parsed :: proc(g: ^Gguf) {
    for _, v in g.metadata {
        #partial switch a in v {
        case []i64:    delete(a)
        case []f64:    delete(a)
        case []bool:   delete(a)
        case []string: delete(a)
        }
    }
    delete(g.metadata)
    delete(g.tensors)
    delete(g.by_name)
    g^ = {}
}

gguf_destroy :: proc(g: ^Gguf) {
    header := g.header
    path := g.path
    gguf_destroy_parsed(g)
    delete(header)
    delete(path)
}

gguf_find_tensor :: proc(g: ^Gguf, name: string) -> ^Gguf_Tensor {
    if i, found := g.by_name[name]; found {
        return &g.tensors[i]
    }
    return nil
}

gguf_get_int :: proc(g: ^Gguf, key: string, fallback := 0) -> int {
    #partial switch v in g.metadata[key] {
    case u64: return int(v)
    case i64: return int(v)
    case f64: return int(v)
    }
    return fallback
}

gguf_get_float :: proc(g: ^Gguf, key: string, fallback: f64 = 0) -> f64 {
    #partial switch v in g.metadata[key] {
    case u64: return f64(v)
    case i64: return f64(v)
    case f64: return v
    }
    return fallback
}

gguf_get_string :: proc(g: ^Gguf, key: string, fallback := "") -> string {
    if s, is_string := g.metadata[key].(string); is_string {
        return s
    }
    return fallback
}

gguf_get_bool :: proc(g: ^Gguf, key: string, fallback := false) -> bool {
    if b, is_bool := g.metadata[key].(bool); is_bool {
        return b
    }
    return fallback
}

// Reads a tensor's raw bytes from the file into `buf` (resized as needed).
gguf_read_tensor :: proc(g: ^Gguf, f: ^os.File, t: ^Gguf_Tensor, buf: ^[dynamic]u8) -> bool {
    resize(buf, t.size)
    n, err := os.read_at(f, buf[:], t.offset)
    return err == nil && n == t.size
}
