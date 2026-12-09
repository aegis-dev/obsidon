// Causal attention of one query head of one row over its sequence's KV cache
// (positions 0 .. the row's position). One workgroup per (head, row):
// dispatch x = P.heads, y = rows. Grouped query attention: P.heads / P.kv_heads
// query heads share a KV head. P.k = key dim, P.n = value dim, P.scale = 1/sqrt(key dim).

@group(0) @binding(2) var<storage, read> Rows: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> Q: array<f32>;
@group(0) @binding(4) var<storage, read> Kc: array<u32>;
@group(0) @binding(5) var<storage, read> Vc: array<u32>;
@group(0) @binding(6) var<storage, read_write> O: array<f32>;

const MAX_CTX: u32 = {{MAX_CTX}}u;

var<workgroup> scores: array<f32, MAX_CTX>;
var<workgroup> red: array<f32, 256>;
var<workgroup> qv: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let h = wg.x;
    let r = wg.y;
    let pos = Rows[r].y;
    let slot = Rows[r].z;
    let kvh = h / (P.heads / P.kv_heads);
    let kdim = P.kv_heads * P.k;
    let vdim = P.kv_heads * P.n;

    if (li < P.k) {
        qv[li] = Q[(r * P.heads + h) * P.k + li] * P.scale;
    }
    workgroupBarrier();

    var best = -3.0e38;
    for (var p = li; p <= pos; p += 256u) {
        let base = ((slot * P.ctx + p) * kdim + kvh * P.k) / 2u;
        var d = 0.0;
        for (var j = 0u; j < P.k / 2u; j++) {
            let kk = unpack2x16float(Kc[base + j]);
            d += qv[2u * j] * kk.x + qv[2u * j + 1u] * kk.y;
        }
        scores[p] = d;
        best = max(best, d);
    }
    red[li] = best;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s >>= 1u) {
        if (li < s) {
            red[li] = max(red[li], red[li + s]);
        }
        workgroupBarrier();
    }
    best = red[0];
    workgroupBarrier();

    var sum = 0.0;
    for (var p = li; p <= pos; p += 256u) {
        let e = exp(scores[p] - best);
        scores[p] = e;
        sum += e;
    }
    red[li] = sum;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s >>= 1u) {
        if (li < s) {
            red[li] += red[li + s];
        }
        workgroupBarrier();
    }
    let inv_total = 1.0 / red[0];

    if (li < P.n / 2u) {
        var acc = vec2<f32>(0.0);
        for (var p = 0u; p <= pos; p++) {
            let v = unpack2x16float(Vc[((slot * P.ctx + p) * vdim + kvh * P.n) / 2u + li]);
            acc += scores[p] * v;
        }
        let o = (r * P.heads + h) * P.n + 2u * li;
        O[o] = acc.x * inv_total;
        O[o + 1u] = acc.y * inv_total;
    }
}
