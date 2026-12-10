// Y[r, o] = sum_i W[o, i] * X[r, i]   (W: P.n rows of P.k weights)
// A workgroup computes OUTS outputs for ROWS input rows: TPO threads share one
// output's dot product (coalesced weight reads), the weights are read once for
// all ROWS rows. Big matrices are split into dispatches over output ranges
// [P.extra, P.kv_heads) so no single dispatch overruns a frame's GPU budget.
// Dispatch: x = ceil(range / OUTS), y = ceil(rows / ROWS).

@group(0) @binding(1) var<storage, read> Info: array<u32>;
@group(0) @binding(2) var<storage, read> W: array<u32>;
@group(0) @binding(3) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;

const WG: u32 = 256u;
const OUTS: u32 = 4u;
const TPO: u32 = WG / OUTS;
// ROWS comes from a section (R1, R2, R4, R8): the smallest that holds the
// pass's rows, so decoding one or a few sequences wastes no accumulators or
// reductions.

var<workgroup> partial: array<f32, 2048>; // ROWS * WG (at most)

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let o = P.extra + wg.x * OUTS + li / TPO;
    let o_end = P.kv_heads;
    let t = li % TPO;
    let r0 = wg.y * ROWS;
    let rows = Info[P.rows_sel];
    let quads = P.k / 4u;

    var acc: array<f32, 8>;
    if (o < o_end) {
        for (var i = t; i < quads; i += TPO) {
            let w = w_quad(o * P.k + i * 4u);
            for (var r = 0u; r < ROWS; r++) {
                if (r0 + r < rows) {
                    acc[r] += dot(w, X[(r0 + r) * quads + i]);
                }
            }
        }
    }
    for (var r = 0u; r < ROWS; r++) {
        partial[r * WG + li] = acc[r];
    }
    workgroupBarrier();
    for (var s = TPO / 2u; s > 0u; s >>= 1u) {
        if (t < s) {
            for (var r = 0u; r < ROWS; r++) {
                partial[r * WG + li] += partial[r * WG + li + s];
            }
        }
        workgroupBarrier();
    }
    if (t == 0u && o < o_end) {
        for (var r = 0u; r < ROWS; r++) {
            if (r0 + r < rows) {
                Y[(r0 + r) * P.n + o] = partial[r * WG + li];
            }
        }
    }
}

//#R8
const ROWS: u32 = 8u;

//#R4
const ROWS: u32 = 4u;

//#R2
const ROWS: u32 = 2u;

//#R1
const ROWS: u32 = 1u;
