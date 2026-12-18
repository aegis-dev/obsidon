// Weight decoders, one per GPU layout (quant.odin). The kernel declares
// `W: array<u32>`; the loader appends the section of its format.
// w_quad(e): the 4 weights at element e (a multiple of 4), as f32.

//#F32
fn w_quad(e: u32) -> vec4<f32> {
    return vec4<f32>(bitcast<f32>(W[e]), bitcast<f32>(W[e + 1u]), bitcast<f32>(W[e + 2u]), bitcast<f32>(W[e + 3u]));
}

// 16 weights from element e (a multiple of 16) - the tiled kernels' staging.
struct Quad4 { a: vec4<f32>, b: vec4<f32>, c: vec4<f32>, d: vec4<f32> }
fn w_quad16(e: u32) -> Quad4 {
    return Quad4(w_quad(e), w_quad(e + 4u), w_quad(e + 8u), w_quad(e + 12u));
}

//#F16
fn w_quad(e: u32) -> vec4<f32> {
    let w = e >> 1u;
    return vec4<f32>(unpack2x16float(W[w]), unpack2x16float(W[w + 1u]));
}

// 16 weights from element e (a multiple of 16) - the tiled kernels' staging.
struct Quad4 { a: vec4<f32>, b: vec4<f32>, c: vec4<f32>, d: vec4<f32> }
fn w_quad16(e: u32) -> Quad4 {
    return Quad4(w_quad(e), w_quad(e + 4u), w_quad(e + 8u), w_quad(e + 12u));
}

//#Q8_0
// [block scales as f16 pairs][quants: 32 x i8 per block, 4 per word from word P.aux]
fn w_quad(e: u32) -> vec4<f32> {
    let b = e >> 5u;
    let scales = unpack2x16float(W[b >> 1u]);
    let d = select(scales.x, scales.y, (b & 1u) == 1u);
    let q = bitcast<i32>(W[P.aux + (e >> 2u)]);
    return vec4<f32>(f32(extractBits(q, 0u, 8u)), f32(extractBits(q, 8u, 8u)),
                     f32(extractBits(q, 16u, 8u)), f32(extractBits(q, 24u, 8u))) * d;
}

// 16 weights from element e (a multiple of 16) - the tiled kernels' staging.
struct Quad4 { a: vec4<f32>, b: vec4<f32>, c: vec4<f32>, d: vec4<f32> }
fn w_quad16(e: u32) -> Quad4 {
    return Quad4(w_quad(e), w_quad(e + 4u), w_quad(e + 8u), w_quad(e + 12u));
}

//#Q4_K
// ggml's blocks of 256 as in the file (36 words): d, dmin (f16 pair); 12
// bytes of 6-bit scales / mins for 8 sub-blocks of 32; 128 bytes of 4-bit
// quants (group g of 64: low nibbles = its first 32, high = its second 32).
fn q4k_byte(w0: u32, b: u32) -> u32 {
    return (W[w0 + b / 4u] >> ((b % 4u) * 8u)) & 0xffu;
}
fn w_quad(e: u32) -> vec4<f32> {
    let blk = (e >> 8u) * 36u;
    let j = e & 255u;
    let g = j >> 6u;
    let hi = (j >> 5u) & 1u;
    let l = j & 31u;
    let s = 2u * g + hi; // sub-block
    let sw = blk + 1u;   // scale bytes
    var sc: u32;
    var mn: u32;
    if (s < 4u) {
        sc = q4k_byte(sw, s) & 63u;
        mn = q4k_byte(sw, s + 4u) & 63u;
    } else {
        sc = (q4k_byte(sw, s + 4u) & 0xfu) | ((q4k_byte(sw, s - 4u) >> 6u) << 4u);
        mn = (q4k_byte(sw, s + 4u) >> 4u) | ((q4k_byte(sw, s) >> 6u) << 4u);
    }
    let dm = unpack2x16float(W[blk]);
    let q = W[blk + 4u + (g * 32u + l) / 4u] >> (hi * 4u);
    let v = vec4<f32>(f32(q & 0xfu), f32((q >> 8u) & 0xfu), f32((q >> 16u) & 0xfu), f32((q >> 24u) & 0xfu));
    return v * (dm.x * f32(sc)) - vec4<f32>(dm.y * f32(mn));
}

// 16 weights from element e (a multiple of 16): one sub-block's scale / min and
// 4 quant words decoded once (w_quad would decode the scales 4 times).
struct Quad4 { a: vec4<f32>, b: vec4<f32>, c: vec4<f32>, d: vec4<f32> }
fn w_quad16(e: u32) -> Quad4 {
    let blk = (e >> 8u) * 36u;
    let j = e & 255u;
    let g = j >> 6u;
    let hi = (j >> 5u) & 1u;
    let l = j & 31u;
    let s = 2u * g + hi;
    let sw = blk + 1u;
    var sc: u32;
    var mn: u32;
    if (s < 4u) {
        sc = q4k_byte(sw, s) & 63u;
        mn = q4k_byte(sw, s + 4u) & 63u;
    } else {
        sc = (q4k_byte(sw, s + 4u) & 0xfu) | ((q4k_byte(sw, s - 4u) >> 6u) << 4u);
        mn = (q4k_byte(sw, s + 4u) >> 4u) | ((q4k_byte(sw, s) >> 6u) << 4u);
    }
    let dm = unpack2x16float(W[blk]);
    let d = dm.x * f32(sc);
    let m = vec4<f32>(dm.y * f32(mn));
    let q = blk + 4u + (g * 32u + l) / 4u;
    let sh = vec4<u32>(0u, 8u, 16u, 24u) + vec4<u32>(hi * 4u);
    return Quad4(vec4<f32>((vec4<u32>(W[q]) >> sh) & vec4<u32>(15u)) * d - m,
                 vec4<f32>((vec4<u32>(W[q + 1u]) >> sh) & vec4<u32>(15u)) * d - m,
                 vec4<f32>((vec4<u32>(W[q + 2u]) >> sh) & vec4<u32>(15u)) * d - m,
                 vec4<f32>((vec4<u32>(W[q + 3u]) >> sh) & vec4<u32>(15u)) * d - m);
}

//#Q6_K
// ggml's blocks of 256 padded to 212 bytes (53 words): ql[128] (low 4 bits),
// qh[64] (high 2 bits), scales[16] (i8), d (f16). Per half n of 128 and
// quarter c of 32: ql byte n*64 + l (+32 for c = 1, 3; high nibble for c >= 2),
// qh byte n*32 + l (bits 2c), scale n*8 + l/16 + 2c.
fn w_quad(e: u32) -> vec4<f32> {
    let blk = (e >> 8u) * 53u;
    let j = e & 255u;
    let n = j >> 7u;
    let c = (j >> 5u) & 3u;
    let l = j & 31u;
    let ql = W[blk + (n * 64u + l + select(0u, 32u, (c & 1u) == 1u)) / 4u] >> select(0u, 4u, c >= 2u);
    let qh = W[blk + 32u + (n * 32u + l) / 4u] >> (2u * c);
    let sb = n * 8u + l / 16u + 2u * c;
    let sc = f32(extractBits(bitcast<i32>(W[blk + 48u + sb / 4u]), (sb % 4u) * 8u, 8u));
    let d = unpack2x16float(W[blk + 52u]).x * sc;
    let q = vec4<i32>(
        i32((ql & 0xfu) | ((qh & 3u) << 4u)),
        i32(((ql >> 8u) & 0xfu) | (((qh >> 8u) & 3u) << 4u)),
        i32(((ql >> 16u) & 0xfu) | (((qh >> 16u) & 3u) << 4u)),
        i32(((ql >> 24u) & 0xfu) | (((qh >> 24u) & 3u) << 4u))) - vec4<i32>(32);
    return vec4<f32>(q) * d;
}

// 16 weights from element e (a multiple of 16) - the tiled kernels' staging.
struct Quad4 { a: vec4<f32>, b: vec4<f32>, c: vec4<f32>, d: vec4<f32> }
fn w_quad16(e: u32) -> Quad4 {
    return Quad4(w_quad(e), w_quad(e + 4u), w_quad(e + 8u), w_quad(e + 12u));
}
