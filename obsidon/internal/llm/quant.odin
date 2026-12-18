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

// Weight formats: CPU dequantization of GGUF blocks (the reference path) and
// the repacked GPU layouts (4-byte aligned, read as array<u32> in WGSL).
//
// GPU layouts (`Tensor.aux` = word offset of the second section):
//   F32   f32 words
//   F16   f16 pairs (unpack2x16float); BF16 is widened to F32 on upload
//   Q8_0  [block scales as f16 pairs][quants: 8 words (32 x i8) per block]

import "core:encoding/endian"

f16_to_f32 :: #force_inline proc "contextless" (bits: u16) -> f32 {
    return f32(transmute(f16)bits)
}

bf16_to_f32 :: #force_inline proc "contextless" (bits: u16) -> f32 {
    return transmute(f32)(u32(bits) << 16)
}

@(private)
read_u16 :: #force_inline proc "contextless" (b: []u8, at: int) -> u16 {
    return u16(b[at]) | u16(b[at + 1]) << 8
}

// The type can be uploaded and used by the kernels.
type_supported :: proc(t: Ggml_Type) -> bool {
    #partial switch t {
    case .F32, .F16, .BF16, .Q8_0, .Q4_K, .Q6_K:
        return true
    }
    return false
}

// Dequantizes `out` = elements [first, first + len(out)) of a tensor in GGUF
// layout. `first` and len(out) must be multiples of the type's block size.
dequantize :: proc(t: Ggml_Type, raw: []u8, first: int, out: []f32) {
    #partial switch t {
    case .F32:
        for i in 0..<len(out) {
            out[i], _ = endian.get_f32(raw[(first + i) * 4:], .Little)
        }
    case .F16:
        for i in 0..<len(out) {
            out[i] = f16_to_f32(read_u16(raw, (first + i) * 2))
        }
    case .BF16:
        for i in 0..<len(out) {
            out[i] = bf16_to_f32(read_u16(raw, (first + i) * 2))
        }
    case .Q8_0:
        for b in 0..<len(out) / 32 {
            block := raw[(first / 32 + b) * 34:]
            d := f16_to_f32(read_u16(block, 0))
            for j in 0..<32 {
                out[b * 32 + j] = d * f32(i8(block[2 + j]))
            }
        }
    case .Q4_K:
        dequantize_blocks(raw, Q4_K_BLOCK, first, out, dequantize_q4_k_block)
    case .Q6_K:
        dequantize_blocks(raw, Q6_K_BLOCK, first, out, dequantize_q6_k_block)
    case:
        panic("llm: dequantize: unsupported type")
    }
}

// Bytes of the GPU layout of `elements` values of type `t` (multiple of 4).
gpu_layout_size :: proc(t: Ggml_Type, elements: int) -> (bytes: int, aux_words: int) {
    #partial switch t {
    case .F32, .BF16:
        return elements * 4, 0
    case .F16:
        return (elements * 2 + 3) / 4 * 4, 0
    case .Q8_0:
        blocks := elements / 32
        scale_words := (blocks + 1) / 2
        return (scale_words + blocks * 8) * 4, scale_words
    case .Q4_K:
        return elements / 256 * Q4_K_BLOCK, 0 // the file's blocks as they are (144 bytes)
    case .Q6_K:
        return elements / 256 * Q6_K_GPU_BLOCK, 0 // 210-byte blocks padded to 212 (whole words; not 16 bytes: the 1.7B's output matrix would pass the 256 MiB binding limit)
    }
    return 0, 0
}

// Converts GGUF blocks to the GPU layout. `out` has gpu_layout_size bytes (zeroed).
repack :: proc(t: Ggml_Type, raw: []u8, elements: int, out: []u8, aux_words: int) {
    #partial switch t {
    case .F32:
        copy(out, raw[:elements * 4])
    case .F16:
        copy(out, raw[:elements * 2])
    case .BF16:
        for i in 0..<elements {
            endian.put_f32(out[i * 4:], .Little, bf16_to_f32(read_u16(raw, i * 2)))
        }
    case .Q8_0:
        quants := out[aux_words * 4:]
        for b in 0..<elements / 32 {
            block := raw[b * 34:]
            out[b * 2 + 0] = block[0]
            out[b * 2 + 1] = block[1]
            copy(quants[b * 32:b * 32 + 32], block[2:34])
        }
    case .Q4_K:
        copy(out, raw[:elements / 256 * Q4_K_BLOCK])
    case .Q6_K:
        for b in 0..<elements / 256 {
            copy(out[b * Q6_K_GPU_BLOCK:][:Q6_K_BLOCK], raw[b * Q6_K_BLOCK:][:Q6_K_BLOCK])
        }
    case:
        panic("llm: repack: unsupported type")
    }
}

// Dequantizes from the GPU layout (to check uploads against `dequantize`).
dequantize_gpu_layout :: proc(t: Ggml_Type, gpu: []u8, aux_words: int, first: int, out: []f32) {
    #partial switch t {
    case .F32, .BF16:
        for i in 0..<len(out) {
            out[i], _ = endian.get_f32(gpu[(first + i) * 4:], .Little)
        }
    case .F16:
        for i in 0..<len(out) {
            out[i] = f16_to_f32(read_u16(gpu, (first + i) * 2))
        }
    case .Q8_0:
        quants := gpu[aux_words * 4:]
        for i in 0..<len(out) {
            e := first + i
            b := e / 32
            out[i] = f16_to_f32(read_u16(gpu, b * 2)) * f32(i8(quants[e]))
        }
    case .Q4_K:
        dequantize_blocks(gpu, Q4_K_BLOCK, first, out, dequantize_q4_k_block)
    case .Q6_K:
        dequantize_blocks(gpu, Q6_K_GPU_BLOCK, first, out, dequantize_q6_k_block)
    case:
        panic("llm: dequantize_gpu_layout: unsupported type")
    }
}

// ---------------------------------------------------------------------------
// K-quants (ggml's Q4_K and Q6_K: super-blocks of 256 weights). The CPU
// decoders follow ggml's dequantize_row_q4_K / _q6_K; the GPU reads the same
// blocks (weights.wgsl), Q6_K padded to a multiple of 4 bytes.
// ---------------------------------------------------------------------------

Q4_K_BLOCK     :: 144 // d, dmin (f16), 12 bytes of 6-bit scales / mins, 128 bytes of 4-bit quants
Q6_K_BLOCK     :: 210 // ql[128] (low 4 bits), qh[64] (high 2 bits), scales[16] (i8), d (f16)
Q6_K_GPU_BLOCK :: 212

// Decodes the blocks covering out = elements [first, first + len(out)).
@(private)
dequantize_blocks :: proc(data: []u8, stride: int, first: int, out: []f32, decode: proc(block: []u8, y: ^[256]f32)) {
    y: [256]f32
    done := 0
    for done < len(out) {
        e := first + done
        b := e / 256
        decode(data[b * stride:], &y)
        start := e % 256
        n := min(256 - start, len(out) - done)
        copy(out[done:done + n], y[start:start + n])
        done += n
    }
}

// Scale and min of sub-block j (0..7) from the 12 packed bytes.
@(private)
q4_k_scale_min :: proc(j: int, q: []u8) -> (sc: u8, m: u8) {
    if j < 4 {
        return q[j] & 63, q[j + 4] & 63
    }
    return (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4)
}

@(private)
dequantize_q4_k_block :: proc(block: []u8, y: ^[256]f32) {
    d := f16_to_f32(read_u16(block, 0))
    dmin := f16_to_f32(read_u16(block, 2))
    scales := block[4:16]
    q := block[16:]
    for g in 0..<4 {
        sc1, m1 := q4_k_scale_min(2 * g, scales)
        sc2, m2 := q4_k_scale_min(2 * g + 1, scales)
        d1, min1 := d * f32(sc1), dmin * f32(m1)
        d2, min2 := d * f32(sc2), dmin * f32(m2)
        for l in 0..<32 {
            y[g * 64 + l] = d1 * f32(q[g * 32 + l] & 0xF) - min1
            y[g * 64 + 32 + l] = d2 * f32(q[g * 32 + l] >> 4) - min2
        }
    }
}

@(private)
dequantize_q6_k_block :: proc(block: []u8, y: ^[256]f32) {
    d := f16_to_f32(read_u16(block, 208))
    for n in 0..<2 {
        ql := block[n * 64:]
        qh := block[128 + n * 32:]
        sc := block[192 + n * 8:]
        for l in 0..<32 {
            is := l / 16
            q1 := i32((ql[l] & 0xF) | ((qh[l] >> 0) & 3) << 4) - 32
            q2 := i32((ql[l + 32] & 0xF) | ((qh[l] >> 2) & 3) << 4) - 32
            q3 := i32((ql[l] >> 4) | ((qh[l] >> 4) & 3) << 4) - 32
            q4 := i32((ql[l + 32] >> 4) | ((qh[l] >> 6) & 3) << 4) - 32
            y[n * 128 + l] = d * f32(i8(sc[is])) * f32(q1)
            y[n * 128 + l + 32] = d * f32(i8(sc[is + 2])) * f32(q2)
            y[n * 128 + l + 64] = d * f32(i8(sc[is + 4])) * f32(q3)
            y[n * 128 + l + 96] = d * f32(i8(sc[is + 6])) * f32(q4)
        }
    }
}

