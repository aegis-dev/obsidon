// Small per-element kernels over rows of P.n values; one thread per value.
// The loader picks the entry's section.

@group(0) @binding(1) var<storage, read> Info: array<u32>;

//#ADD
// Y += X (residual connection)
@group(0) @binding(2) var<storage, read> X: array<f32>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < Info[P.rows_sel] * P.n) {
        Y[id.x] += X[id.x];
    }
}

//#SWIGLU
// G = silu(G) * U
@group(0) @binding(2) var<storage, read> U: array<f32>;
@group(0) @binding(3) var<storage, read_write> G: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < Info[P.rows_sel] * P.n) {
        let g = G[id.x];
        G[id.x] = g / (1.0 + exp(-g)) * U[id.x];
    }
}

//#GATHER
// Y[o] = X[Out[o]]: the rows that need logits, packed (Info[1] of them)
@group(0) @binding(2) var<storage, read> Out: array<u32>;
@group(0) @binding(3) var<storage, read> X: array<f32>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < Info[P.rows_sel] * P.n) {
        let o = id.x / P.n;
        Y[id.x] = X[Out[o] * P.n + id.x % P.n];
    }
}
