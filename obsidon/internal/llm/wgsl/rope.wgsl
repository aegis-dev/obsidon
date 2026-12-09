// NEOX rotary embedding in place: pairs (j, j + half) of the first P.extra
// values of every head (P.heads heads of P.k values per row).
// Cycles[j] = inv_freq[j] / 2pi (from f64 on the CPU); the angle is reduced
// to one turn before sin / cos, which are only accurate near zero on GPUs.

@group(0) @binding(1) var<storage, read> Info: array<u32>;
@group(0) @binding(2) var<storage, read> Rows: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> Cycles: array<f32>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let half = P.extra / 2u;
    let per_row = P.heads * half;
    let i = id.x;
    if (i >= Info[P.rows_sel] * per_row) {
        return;
    }
    let r = i / per_row;
    let h = (i % per_row) / half;
    let j = i % half;
    let turns = fract(f32(Rows[r].y) * Cycles[j]) - 0.5; // angle = 2pi * turns + pi
    let a = 6.283185307 * turns;
    let c = -cos(a);
    let s = -sin(a);
    let base = (r * P.heads + h) * P.k;
    let x0 = Y[base + j];
    let x1 = Y[base + j + half];
    Y[base + j] = x0 * c - x1 * s;
    Y[base + j + half] = x0 * s + x1 * c;
}
