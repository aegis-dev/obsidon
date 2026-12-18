// matmul_tiled.wgsl with f16 math (needs ShaderF16; the loader puts
// `enable f16;` first). The tiles are staged in workgroup memory as f16 (half
// the traffic), the 32 multiply-adds of a step run on packed f16 into f16
// partial sums, which are added to f32 accumulators after every step (the
// rounding error stays that of 32 terms). Weights and inputs are converted
// from f32 when staged.
// matmul_tiled_f16.wgsl for passes of WIDE_MIN_ROWS rows and more: tiles of TO = 128 outputs x TR = 64
// rows, 8 x 4 per thread (more products per workgroup-memory load than 4 x 4; on smaller passes the
// wider tiles leave too few workgroups).
// Dispatch: x = ceil(range / TO), y = ceil(rows / TR).

@group(0) @binding(1) var<storage, read> Info: array<u32>;
@group(0) @binding(2) var<storage, read> W: array<u32>;
@group(0) @binding(3) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;

const TO: u32 = 128u; // outputs per tile (gpu.odin MATMUL_TILE_F16_O): 8 per thread
const TR: u32 = 64u;  // rows per tile: 4 per thread
const TOQ: u32 = TO / 4u;
const TRQ: u32 = TR / 4u;
const TK: u32 = 32u;
const KQ: u32 = 8u;
const FLUSH: u32 = 32u; // f16 partial sums go into the f32 accumulators every FLUSH products (8: 0.025 nats from llama.cpp instead of 0.040, but only +8% speed instead of +19%)

var<workgroup> Ws: array<vec4<f16>, 1024>; // [k][o / 4]
var<workgroup> Xs: array<vec4<f16>, 512>;  // [k][r / 4]

// Weights quad kq (k = kq*4 .. +3) of output ol into the tile.
fn stage_w(kq: u32, ol: u32, w: vec4<f32>) {
    let wh = vec4<f16>(w);
    let wi = kq * 4u * TOQ + ol / 4u;
    Ws[wi][ol % 4u] = wh.x;
    Ws[wi + TOQ][ol % 4u] = wh.y;
    Ws[wi + 2u * TOQ][ol % 4u] = wh.z;
    Ws[wi + 3u * TOQ][ol % 4u] = wh.w;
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
    let to = li % 16u; // outputs to*8 .. to*8+7
    let tr = li / 16u; // rows tr*4 .. tr*4+3

    // accumulators: aRC = row R, outputs vec4 C (0: to*8 .. +3, 1: to*8+4 .. +7)
    var a00 = vec4<f32>(0.0); var a01 = vec4<f32>(0.0);
    var a10 = vec4<f32>(0.0); var a11 = vec4<f32>(0.0);
    var a20 = vec4<f32>(0.0); var a21 = vec4<f32>(0.0);
    var a30 = vec4<f32>(0.0); var a31 = vec4<f32>(0.0);
    for (var k0 = 0u; k0 < P.k; k0 += TK) {
        // weights: TO x TK = 128 x 32 = 256 runs of 16 (w_quad16), one per thread
        {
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
        // inputs: TR x TK = 512 quads, 2 per thread
        for (var n = 0u; n < 2u; n++) {
            let q = li + n * 256u;
            let rl = q / KQ;
            let kq = q % KQ;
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
            var h00 = vec4<f16>(0.0); var h01 = vec4<f16>(0.0);
            var h10 = vec4<f16>(0.0); var h11 = vec4<f16>(0.0);
            var h20 = vec4<f16>(0.0); var h21 = vec4<f16>(0.0);
            var h30 = vec4<f16>(0.0); var h31 = vec4<f16>(0.0);
            for (var kk = k8; kk < k8 + FLUSH; kk++) {
                let w0 = Ws[kk * TOQ + to * 2u];
                let w1 = Ws[kk * TOQ + to * 2u + 1u];
                let b = Xs[kk * TRQ + tr];
                h00 += w0 * b.x; h01 += w1 * b.x;
                h10 += w0 * b.y; h11 += w1 * b.y;
                h20 += w0 * b.z; h21 += w1 * b.z;
                h30 += w0 * b.w; h31 += w1 * b.w;
            }
            a00 += vec4<f32>(h00); a01 += vec4<f32>(h01);
            a10 += vec4<f32>(h10); a11 += vec4<f32>(h11);
            a20 += vec4<f32>(h20); a21 += vec4<f32>(h21);
            a30 += vec4<f32>(h30); a31 += vec4<f32>(h31);
        }
        workgroupBarrier();
    }
    let r = r0 + tr * 4u;
    let o = o0 + to * 8u;
    store(r, rows, o, o_end, a00); store(r, rows, o + 4u, o_end, a01);
    store(r + 1u, rows, o, o_end, a10); store(r + 1u, rows, o + 4u, o_end, a11);
    store(r + 2u, rows, o, o_end, a20); store(r + 2u, rows, o + 4u, o_end, a21);
    store(r + 3u, rows, o, o_end, a30); store(r + 3u, rows, o + 4u, o_end, a31);
}
