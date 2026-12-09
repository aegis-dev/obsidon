// Writes the rows' keys / values into the KV cache of their sequence slot at
// their position, as f16 pairs. Cache layout: [slot][position][kv heads * dim].
// P.n = key values per row, P.k = value values per row.

@group(0) @binding(1) var<storage, read> Info: array<u32>;
@group(0) @binding(2) var<storage, read> Rows: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> K: array<f32>;
@group(0) @binding(4) var<storage, read> V: array<f32>;
@group(0) @binding(5) var<storage, read_write> Kc: array<u32>;
@group(0) @binding(6) var<storage, read_write> Vc: array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let pairs = max(P.n, P.k) / 2u;
    let i = id.x;
    if (i >= Info[P.rows_sel] * pairs) {
        return;
    }
    let r = i / pairs;
    let e = (i % pairs) * 2u;
    let cell = Rows[r].z * P.ctx + Rows[r].y;
    if (e < P.n) {
        Kc[(cell * P.n + e) / 2u] = pack2x16float(vec2<f32>(K[r * P.n + e], K[r * P.n + e + 1u]));
    }
    if (e < P.k) {
        Vc[(cell * P.k + e) / 2u] = pack2x16float(vec2<f32>(V[r * P.k + e], V[r * P.k + e + 1u]));
    }
}
