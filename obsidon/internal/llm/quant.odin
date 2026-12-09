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
    case .F32, .F16, .BF16, .Q8_0:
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
    case:
        panic("llm: dequantize_gpu_layout: unsupported type")
    }
}
