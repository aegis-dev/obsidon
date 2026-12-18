// Y[r, o] = sum_i W[o, i] * X[r, i] for Q4_K weights, decoding passes of 1, 2
// or 4 rows (ROWS from a section). The generic kernel (matmul.wgsl) handled 4
// weights per step and read a 4-byte activation for every weight - 7x the
// weight's own 0.56 bytes - once per output: it ran at the same weights per
// second as Q6_K, bound by those activation loads. Here a thread takes a unit of
// 32 weights (one 16-byte quant load + the block header) for OPT outputs at
// once, loading the unit's 32 activations once per row for all of them.
//
// Workgroup: KT threads along K x OG output groups; a thread computes OPT
// outputs, a workgroup OUTS = OG * OPT (gpu.odin MATMUL_Q4K_OUTS). Output ranges
// [P.extra, P.kv_heads). Dispatch: x = ceil(range / OUTS), y = ceil(rows / ROWS).
//
// ggml's Q4_K blocks of 256 as in the file (144 bytes = 9 x vec4<u32>): vec4 0
// = d, dmin (f16 pair) + 12 bytes of 6-bit scales / mins for 8 sub-blocks of
// 32; vec4 1..8 = 128 bytes of quants (group g of 64 weights = vec4 1+2g, 2+2g:
// low nibbles = sub-block 2g, high nibbles = sub-block 2g+1). Unit u (0..7) of a
// block is vec4 1+u: group u/2, half u%2 - its low nibbles are elements
// 16*half .. +15 of sub-block 2g, the high ones the same of sub-block 2g+1.
// sum_i (d*sc*q_i - dmin*mn) * x_i = d*sc * dot(q, x) - dmin*mn * sum(x).

@group(0) @binding(1) var<storage, read> Info: array<u32>;
@group(0) @binding(2) var<storage, read> W: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;

const WG: u32 = 256u;
const KT: u32 = 16u;
const OG: u32 = WG / KT;
const OPT: u32 = 4u;
const OUTS: u32 = OG * OPT;

var<workgroup> partial: array<vec4<f32>, WG>;

fn scale_byte(h: vec4<u32>, b: u32) -> u32 {
    let w = select(select(h.w, h.z, b < 8u), h.y, b < 4u); // the scale bytes start at h.y
    return (w >> ((b % 4u) * 8u)) & 0xffu;
}

// (scale, min) of sub-block s from the header
fn scale_min(h: vec4<u32>, s: u32) -> vec2<f32> {
    if (s < 4u) {
        return vec2<f32>(f32(scale_byte(h, s) & 63u), f32(scale_byte(h, s + 4u) & 63u));
    }
    let a = scale_byte(h, s + 4u);
    return vec2<f32>(f32((a & 0xfu) | ((scale_byte(h, s - 4u) >> 6u) << 4u)),
                     f32((a >> 4u) | ((scale_byte(h, s) >> 6u) << 4u)));
}

// d * scale and dmin * min of the unit's two sub-blocks: (d_lo, m_lo, d_hi, m_hi)
fn unit_scales(h: vec4<u32>, g: u32) -> vec4<f32> {
    let dm = unpack2x16float(h.x);
    let lo = scale_min(h, 2u * g);
    let hi = scale_min(h, 2u * g + 1u);
    return vec4<f32>(dm.x * lo.x, dm.y * lo.y, dm.x * hi.x, dm.y * hi.y);
}

fn nibbles(w: u32) -> vec4<f32> {
    return vec4<f32>((vec4<u32>(w) >> vec4<u32>(0u, 8u, 16u, 24u)) & vec4<u32>(15u));
}

// A unit's 32 activations of one row and their sums per sub-block.
struct Acts {
    l0: vec4<f32>, l1: vec4<f32>, l2: vec4<f32>, l3: vec4<f32>,
    h0: vec4<f32>, h1: vec4<f32>, h2: vec4<f32>, h3: vec4<f32>,
    sums: vec2<f32>,
}

fn load_acts(xb: u32) -> Acts {
    var a: Acts;
    a.l0 = X[xb]; a.l1 = X[xb + 1u]; a.l2 = X[xb + 2u]; a.l3 = X[xb + 3u];
    a.h0 = X[xb + 8u]; a.h1 = X[xb + 9u]; a.h2 = X[xb + 10u]; a.h3 = X[xb + 11u];
    let one = vec4<f32>(1.0);
    a.sums = vec2<f32>(dot(a.l0 + a.l1 + a.l2 + a.l3, one), dot(a.h0 + a.h1 + a.h2 + a.h3, one));
    return a;
}

fn unit_dot(s: vec4<f32>, q: vec4<u32>, a: Acts) -> f32 {
    let lo = dot(nibbles(q.x), a.l0) + dot(nibbles(q.y), a.l1) + dot(nibbles(q.z), a.l2) + dot(nibbles(q.w), a.l3);
    let hi = dot(nibbles(q.x >> 4u), a.h0) + dot(nibbles(q.y >> 4u), a.h1) + dot(nibbles(q.z >> 4u), a.h2) +
             dot(nibbles(q.w >> 4u), a.h3);
    return s.x * lo - s.y * a.sums.x + s.z * hi - s.w * a.sums.y;
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let t = li % KT;
    let og = li / KT;
    let o0 = P.extra + wg.x * OUTS + og * OPT;
    let o_end = P.kv_heads;
    let r0 = wg.y * ROWS;
    let rows = Info[P.rows_sel];
    let last_row = rows - 1u;
    let quads = P.k / 4u;
    let units = P.k / 32u;
    let row_blocks = P.k / 256u;
    // Rows of the outputs past the range read the last one (never written).
    let b0 = min(o0, o_end - 1u) * row_blocks;
    let b1 = min(o0 + 1u, o_end - 1u) * row_blocks;
    let b2 = min(o0 + 2u, o_end - 1u) * row_blocks;
    let b3 = min(o0 + 3u, o_end - 1u) * row_blocks;

    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);
    for (var u = t; u < units; u += KT) {
        let bk = u / 8u;
        let unit = u % 8u;
        let g = unit / 2u;
        let xq = bk * 64u + g * 16u + (unit % 2u) * 4u;
        let h0 = W[(b0 + bk) * 9u]; let q0 = W[(b0 + bk) * 9u + 1u + unit];
        let h1 = W[(b1 + bk) * 9u]; let q1 = W[(b1 + bk) * 9u + 1u + unit];
        let h2 = W[(b2 + bk) * 9u]; let q2 = W[(b2 + bk) * 9u + 1u + unit];
        let h3 = W[(b3 + bk) * 9u]; let q3 = W[(b3 + bk) * 9u + 1u + unit];
        let s0 = unit_scales(h0, g);
        let s1 = unit_scales(h1, g);
        let s2 = unit_scales(h2, g);
        let s3 = unit_scales(h3, g);
        let a0 = load_acts(min(r0, last_row) * quads + xq);
        acc0 += vec4<f32>(unit_dot(s0, q0, a0), unit_dot(s1, q1, a0), unit_dot(s2, q2, a0), unit_dot(s3, q3, a0));
        if (ROWS > 1u) {
            let a1 = load_acts(min(r0 + 1u, last_row) * quads + xq);
            acc1 += vec4<f32>(unit_dot(s0, q0, a1), unit_dot(s1, q1, a1), unit_dot(s2, q2, a1), unit_dot(s3, q3, a1));
        }
        if (ROWS > 2u) {
            let a2 = load_acts(min(r0 + 2u, last_row) * quads + xq);
            acc2 += vec4<f32>(unit_dot(s0, q0, a2), unit_dot(s1, q1, a2), unit_dot(s2, q2, a2), unit_dot(s3, q3, a2));
            let a3 = load_acts(min(r0 + 3u, last_row) * quads + xq);
            acc3 += vec4<f32>(unit_dot(s0, q0, a3), unit_dot(s1, q1, a3), unit_dot(s2, q2, a3), unit_dot(s3, q3, a3));
        }
    }
    // Sum the KT partial dots of every output, row by row.
    for (var r = 0u; r < ROWS; r++) {
        var mine = acc0;
        if (r == 1u) { mine = acc1; }
        if (r == 2u) { mine = acc2; }
        if (r == 3u) { mine = acc3; }
        partial[li] = mine;
        workgroupBarrier();
        for (var s = KT / 2u; s > 0u; s >>= 1u) {
            if (t < s) {
                partial[li] += partial[li + s];
            }
            workgroupBarrier();
        }
        if (t == 0u && r0 + r < rows) {
            let v = partial[li];
            let y = (r0 + r) * P.n;
            if (o0 < o_end) { Y[y + o0] = v.x; }
            if (o0 + 1u < o_end) { Y[y + o0 + 1u] = v.y; }
            if (o0 + 2u < o_end) { Y[y + o0 + 2u] = v.z; }
            if (o0 + 3u < o_end) { Y[y + o0 + 3u] = v.w; }
        }
        workgroupBarrier();
    }
}

//#R4
const ROWS: u32 = 4u;

//#R2
const ROWS: u32 = 2u;

//#R1
const ROWS: u32 = 1u;
