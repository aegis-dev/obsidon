// matmul_tiled.wgsl with f16 math (needs ShaderF16; the loader puts
// `enable f16;` first). The tiles are staged in workgroup memory as f16 (half
// the traffic), the 32 multiply-adds of a step run on packed f16 into f16
// partial sums, which are added to f32 accumulators after every step (the
// rounding error stays that of 32 terms). Weights and inputs are converted
// from f32 when staged.
// Weights are staged 16 at a time (w_quad16: Q4_K decodes a sub-block's scales once).
// Passes of WIDE_MIN_ROWS rows and more use matmul_tiled_wide_f16.wgsl (128-output
// tiles: more products per workgroup-memory load, but too few workgroups below that).
// Dispatch: x = ceil(range / TO), y = ceil(rows / TR).

@group(0) @binding(1) var<storage, read> Info: array<u32>;
@group(0) @binding(2) var<storage, read> W: array<u32>;
@group(0) @binding(3) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;

const TO: u32 = 64u;
const TR: u32 = 64u;
const TRQ: u32 = TR / 4u;
const TK: u32 = 32u;
const KQ: u32 = 8u;
const FLUSH: u32 = 32u; // f16 partial sums go into the f32 accumulators every FLUSH products (8: 0.025 nats from llama.cpp instead of 0.040, but only +8% speed instead of +19%)

var<workgroup> Ws: array<vec4<f16>, 512>; // [k][o / 4]
var<workgroup> Xs: array<vec4<f16>, 512>; // [k][r / 4]

// Weights quad kq (k = kq*4 .. +3) of output ol into the tile.
fn stage_w(kq: u32, ol: u32, w: vec4<f32>) {
    let wh = vec4<f16>(w);
    let wi = kq * 4u * 16u + ol / 4u;
    Ws[wi][ol % 4u] = wh.x;
    Ws[wi + 16u][ol % 4u] = wh.y;
    Ws[wi + 32u][ol % 4u] = wh.z;
    Ws[wi + 48u][ol % 4u] = wh.w;
}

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
    let to = li % 16u;
    let tr = li / 16u;

    var a0 = vec4<f32>(0.0);
    var a1 = vec4<f32>(0.0);
    var a2 = vec4<f32>(0.0);
    var a3 = vec4<f32>(0.0);
    for (var k0 = 0u; k0 < P.k; k0 += TK) {
        // weights: TO x TK = 64 x 32 = 128 runs of 16 (w_quad16), threads 0..127
        if (li < 128u) {
            let ol = li / 2u;
            let kq0 = (li % 2u) * 4u;
            var w = Quad4(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
            if (o0 + ol < o_end) {
                w = w_quad16((o0 + ol) * P.k + k0 + kq0 * 4u);
            }
            stage_w(kq0, ol, w.a);
            stage_w(kq0 + 1u, ol, w.b);
            stage_w(kq0 + 2u, ol, w.c);
            stage_w(kq0 + 3u, ol, w.d);
        }
        for (var n = 0u; n < 2u; n++) {
            let q = li + n * 256u;
            let kq = q % KQ;
            let rl = q / KQ;
            var x = vec4<f32>(0.0);
            if (r0 + rl < rows) {
                x = X[(r0 + rl) * quads + k0 / 4u + kq];
            }
            let xh = vec4<f16>(x);
            let xi = kq * 4u * TRQ + rl / 4u;
            Xs[xi][rl % 4u] = xh.x;
            Xs[xi + TRQ][rl % 4u] = xh.y;
            Xs[xi + 2u * TRQ][rl % 4u] = xh.z;
            Xs[xi + 3u * TRQ][rl % 4u] = xh.w;
        }
        workgroupBarrier();
        for (var k8 = 0u; k8 < TK; k8 += FLUSH) {
            var h0 = vec4<f16>(0.0);
            var h1 = vec4<f16>(0.0);
            var h2 = vec4<f16>(0.0);
            var h3 = vec4<f16>(0.0);
            for (var kk = k8; kk < k8 + FLUSH; kk++) {
                let a = Ws[kk * 16u + to];
                let b = Xs[kk * TRQ + tr];
                h0 += a * b.x;
                h1 += a * b.y;
                h2 += a * b.z;
                h3 += a * b.w;
            }
            a0 += vec4<f32>(h0);
            a1 += vec4<f32>(h1);
            a2 += vec4<f32>(h2);
            a3 += vec4<f32>(h3);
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
