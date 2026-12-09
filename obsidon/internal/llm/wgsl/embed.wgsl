// Y[r] = embedding row of the row's token (P.n values per row). One thread per 4 values.

@group(0) @binding(1) var<storage, read> Info: array<u32>;
@group(0) @binding(2) var<storage, read> Rows: array<vec4<u32>>; // token, position, slot, flags
@group(0) @binding(3) var<storage, read> W: array<u32>;
@group(0) @binding(4) var<storage, read_write> Y: array<vec4<f32>>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let quads = P.n / 4u;
    let i = id.x;
    if (i >= Info[P.rows_sel] * quads) {
        return;
    }
    let r = i / quads;
    Y[i] = w_quad(Rows[r].x * P.n + (i % quads) * 4u);
}
