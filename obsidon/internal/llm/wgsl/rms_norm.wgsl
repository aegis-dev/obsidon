// RMS norm of rows of P.n values times the weight: dst = src / rms(src) * Wn.
// One workgroup per row; dispatch x = rows * P.heads (P.heads rows per pass
// row: 1 for hidden states, the head count for per-head QK norms).
// The loader picks the variant: COPY reads X and writes Y, IN_PLACE rewrites Y.

@group(0) @binding(2) var<storage, read> Wn: array<f32>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;

var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let base = wg.x * P.n;
    var ss = 0.0;
    for (var i = li; i < P.n; i += 256u) {
        let v = src(base + i);
        ss += v * v;
    }
    red[li] = ss;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s >>= 1u) {
        if (li < s) {
            red[li] += red[li + s];
        }
        workgroupBarrier();
    }
    let scale = inverseSqrt(red[0] / f32(P.n) + P.eps);
    for (var i = li; i < P.n; i += 256u) {
        Y[base + i] = src(base + i) * scale * Wn[i];
    }
}

//#COPY
@group(0) @binding(3) var<storage, read> X: array<f32>;
fn src(i: u32) -> f32 { return X[i]; }

//#IN_PLACE
fn src(i: u32) -> f32 { return Y[i]; }
