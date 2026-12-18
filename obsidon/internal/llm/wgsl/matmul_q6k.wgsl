// Y[r, o] = sum_i W[o, i] * X[r, i] for Q6_K weights, decoding passes of 1, 2
// or 4 rows (ROWS from a section) - matmul_q4k.wgsl's scheme: a thread takes a
// unit of weights for OPT outputs at once and loads the unit's activations once
// per row for all of them (the generic kernel re-read a 4-byte activation per
// weight per output).
//
// Workgroup: KT threads along K x OG output groups; a thread computes OPT
// outputs, a workgroup OUTS = OG * OPT (gpu.odin MATMUL_Q6K_OUTS). Output ranges
// [P.extra, P.kv_heads). Dispatch: x = ceil(range / OUTS), y = ceil(rows / ROWS).
//
// ggml's Q6_K blocks of 256 padded to 212 bytes (53 words, quant.odin; not 16:
// the 1.7B's output matrix would pass the 256 MiB binding limit): ql[128]
// (words 0..31, low 4 bits), qh[64] (words 32..47, high 2 bits), scales[16]
// (words 48..51, i8), d (word 52, f16). Element j: half n = j / 128, quarter c =
// (j / 32) % 4, l = j % 32; its low bits are ql byte n*64 + l (+32 for c = 1, 3;
// the high nibble for c >= 2), its high bits qh byte n*32 + l (bits 2c), its
// scale n*8 + l/16 + 2c; w = d * scale * (q - 32).
// Unit u (0..3) of a block: half n = u / 2, l0 = 16 * (u % 2) - the 64 weights
// l0 .. l0+15 of all four quarters: ql words 16n + 4lh .. +3 (quarters 0, 2) and
// 16n + 8 + 4lh .. +3 (quarters 1, 3), qh words 32 + 8n + 4lh .. +3 (lh = l0 / 16),
// scales n*8 + lh + 2c. Loaded as words (15 per unit), all within the block.

@group(0) @binding(1) var<storage, read> Info: array<u32>;
@group(0) @binding(2) var<storage, read> W: array<u32>;
@group(0) @binding(3) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;

const WG: u32 = 256u;
const KT: u32 = 16u;
const OG: u32 = WG / KT;
const OPT: u32 = 4u;
const OUTS: u32 = OG * OPT;
const BLOCK: u32 = 53u; // words per block

var<workgroup> partial: array<vec4<f32>, WG>;

// A unit's quants: low nibbles of two ql vec4 + their high bits; scales * d.
struct Unit {
    qa: vec4<u32>, // quarters 0 (low nibbles) and 2 (high)
    qb: vec4<u32>, // quarters 1 and 3
    qh: vec4<u32>,
    s: vec4<f32>,  // d * scale of quarters 0..3
}

fn load_unit(blk: u32, u: u32) -> Unit {
    let n = u / 2u;
    let lh = u % 2u;
    var w: Unit;
    let base = blk * BLOCK;
    let a = base + 16u * n + 4u * lh;
    w.qa = vec4<u32>(W[a], W[a + 1u], W[a + 2u], W[a + 3u]);
    w.qb = vec4<u32>(W[a + 8u], W[a + 9u], W[a + 10u], W[a + 11u]);
    let h = base + 32u + 8u * n + 4u * lh;
    w.qh = vec4<u32>(W[h], W[h + 1u], W[h + 2u], W[h + 3u]);
    let d = unpack2x16float(W[base + 52u]).x;
    // scale bytes n*8 + lh + 2c (c = 0..3): c = 0, 1 in word 2n, c = 2, 3 in word 2n + 1
    let w0 = W[base + 48u + 2u * n];
    let w1 = W[base + 49u + 2u * n];
    let sh = vec4<u32>(lh * 8u, (lh + 2u) * 8u, lh * 8u, (lh + 2u) * 8u);
    let bytes = (vec4<u32>(w0, w0, w1, w1) >> sh) << vec4<u32>(24u);
    w.s = vec4<f32>(bitcast<vec4<i32>>(bytes) >> vec4<u32>(24u)) * d; // sign-extended
    return w;
}

fn bytes4(x: u32) -> vec4<u32> {
    return (vec4<u32>(x) >> vec4<u32>(0u, 8u, 16u, 24u)) & vec4<u32>(0xffu);
}

// The 4 weights (q - 32) of one word: low bits from a ql word (nibble at
// `nib`), high bits from the qh word (at `hs`).
fn q4(low: u32, nib: u32, high: u32, hs: u32) -> vec4<f32> {
    let l = (bytes4(low) >> vec4<u32>(nib)) & vec4<u32>(15u);
    let h = (bytes4(high) >> vec4<u32>(hs)) & vec4<u32>(3u);
    return vec4<f32>(l | (h << vec4<u32>(4u))) - vec4<f32>(32.0);
}

// One quarter: 16 weights against the X quads xc .. xc+3.
fn quarter_dot(low: vec4<u32>, nib: u32, qh: vec4<u32>, hs: u32, xc: u32) -> f32 {
    return dot(q4(low.x, nib, qh.x, hs), X[xc]) + dot(q4(low.y, nib, qh.y, hs), X[xc + 1u]) +
           dot(q4(low.z, nib, qh.z, hs), X[xc + 2u]) + dot(q4(low.w, nib, qh.w, hs), X[xc + 3u]);
}

// The unit's 64 weights against one row: quarter c at X quad xb + c*8.
fn unit_dot(w: Unit, xb: u32) -> f32 {
    return w.s.x * quarter_dot(w.qa, 0u, w.qh, 0u, xb) + w.s.y * quarter_dot(w.qb, 0u, w.qh, 2u, xb + 8u) +
           w.s.z * quarter_dot(w.qa, 4u, w.qh, 4u, xb + 16u) + w.s.w * quarter_dot(w.qb, 4u, w.qh, 6u, xb + 24u);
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
    let units = P.k / 64u;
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
        let bk = u / 4u;
        let unit = u % 4u;
        // X quad of the unit's quarter 0, word 0: block, half, l0
        let xq = bk * 64u + (unit / 2u) * 32u + (unit % 2u) * 4u;
        let w0 = load_unit(b0 + bk, unit);
        let w1 = load_unit(b1 + bk, unit);
        let w2 = load_unit(b2 + bk, unit);
        let w3 = load_unit(b3 + bk, unit);
        // A loop, not the rows written out one after another as in matmul_q4k:
        // that form gave wrong rows 1-2 in 4-row passes on this machine's
        // driver (16 unit dots in a row, same math) - check batched texts
        // (bench --schedule-test vs --generic-decode) after changing this.
        for (var r = 0u; r < ROWS; r++) {
            let xr = min(r0 + r, last_row) * quads + xq;
            let v = vec4<f32>(unit_dot(w0, xr), unit_dot(w1, xr), unit_dot(w2, xr), unit_dot(w3, xr));
            if (r == 0u) { acc0 += v; }
            if (r == 1u) { acc1 += v; }
            if (r == 2u) { acc2 += v; }
            if (r == 3u) { acc3 += v; }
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
