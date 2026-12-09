// Weight decoders, one per GPU layout (quant.odin). The kernel declares
// `W: array<u32>`; the loader appends the section of its format.
// w_quad(e): the 4 weights at element e (a multiple of 4), as f32.

//#F32
fn w_quad(e: u32) -> vec4<f32> {
    return vec4<f32>(bitcast<f32>(W[e]), bitcast<f32>(W[e + 1u]), bitcast<f32>(W[e + 2u]), bitcast<f32>(W[e + 3u]));
}

//#F16
fn w_quad(e: u32) -> vec4<f32> {
    let w = e >> 1u;
    return vec4<f32>(unpack2x16float(W[w]), unpack2x16float(W[w + 1u]));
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
