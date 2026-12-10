// Y[r, o] = sum_i W[o, i] * X[r, i] for passes with many rows (prompts).
// A workgroup computes a tile of TO outputs x TR rows. Per step of TK inputs
// it stages the tile's weights (dequantized once) and inputs in workgroup
// memory; each thread then accumulates a 4 x 4 block (4 outputs x 4 rows) -
// 16 multiply-adds per two vec4 loads. The weights are read once per TR rows
// instead of once per 8 (matmul.wgsl, kept for decoding a few rows).
// Outputs are limited to [P.extra, P.kv_heads) like matmul.wgsl.
// Dispatch: x = ceil(range / TO), y = ceil(rows / TR).

@group(0) @binding(1) var<storage, read> Info: array<u32>;
@group(0) @binding(2) var<storage, read> W: array<u32>;
@group(0) @binding(3) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;

const TO: u32 = 64u;
const TR: u32 = 64u;
const TRQ: u32 = TR / 4u;
const TK: u32 = 32u;  // one Q8_0 block per output row and step
const KQ: u32 = 8u;   // TK / 4 quads per row and step

// [k][o / 4] and [k][r / 4]: vec4 reads. Accumulators are named variables
// (a private array indexed in a loop would live in scratch memory).
var<workgroup> Ws: array<vec4<f32>, 512>; // TK * TO / 4
var<workgroup> Xs: array<vec4<f32>, 512>; // TK * TR / 4

fn store(r: u32, rows: u32, o0: u32, o_end: u32, v: vec4<f32>) {
    if (r >= rows) {
        return;
    }
    for (var c = 0u; c < 4u; c++) {
        if (o0 + c < o_end) {
            Y[r * P.n + o0 + c] = v[c];
        }
    }
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let o0 = P.extra + wg.x * TO;
    let o_end = P.kv_heads;
    let r0 = wg.y * TR;
    let rows = Info[P.rows_sel];
    let quads = P.k / 4u;
    let to = li % 16u; // output quad of this thread
    let tr = li / 16u; // row quad of this thread

    var a0 = vec4<f32>(0.0);
    var a1 = vec4<f32>(0.0);
    var a2 = vec4<f32>(0.0);
    var a3 = vec4<f32>(0.0);
    for (var k0 = 0u; k0 < P.k; k0 += TK) {
        // Stage: 2 weight quads and 2 input quads per thread.
        for (var n = 0u; n < 2u; n++) {
            let q = li + n * 256u;
            let ol = q / KQ;
            let kq = q % KQ;
            var w = vec4<f32>(0.0);
            if (o0 + ol < o_end) {
                w = w_quad((o0 + ol) * P.k + k0 + kq * 4u);
            }
            let wi = kq * 4u * 16u + ol / 4u;
            Ws[wi][ol % 4u] = w.x;
            Ws[wi + 16u][ol % 4u] = w.y;
            Ws[wi + 32u][ol % 4u] = w.z;
            Ws[wi + 48u][ol % 4u] = w.w;
        }
        for (var q = li; q < TR * KQ; q += 256u) {
            let rl = q / KQ;
            let kq = q % KQ;
            var x = vec4<f32>(0.0);
            if (r0 + rl < rows) {
                x = X[(r0 + rl) * quads + k0 / 4u + kq];
            }
            let xi = kq * 4u * TRQ + rl / 4u;
            Xs[xi][rl % 4u] = x.x;
            Xs[xi + TRQ][rl % 4u] = x.y;
            Xs[xi + 2u * TRQ][rl % 4u] = x.z;
            Xs[xi + 3u * TRQ][rl % 4u] = x.w;
        }
        workgroupBarrier();
        for (var kk = 0u; kk < TK; kk++) {
            let a = Ws[kk * 16u + to];
            let b = Xs[kk * TRQ + tr];
            a0 += a * b.x;
            a1 += a * b.y;
            a2 += a * b.z;
            a3 += a * b.w;
        }
        workgroupBarrier();
    }
    let r = r0 + tr * 4u;
    let o = o0 + to * 4u;
    store(r, rows, o, o_end, a0);
    store(r + 1u, rows, o, o_end, a1);
    store(r + 2u, rows, o, o_end, a2);
    store(r + 3u, rows, o, o_end, a3);
}
