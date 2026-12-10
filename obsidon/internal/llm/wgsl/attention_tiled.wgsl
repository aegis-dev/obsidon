// Causal attention for passes with many rows (prompts), flash style: a
// workgroup takes one KV head and a block of rows - Q_PER_WG queries (the
// block's rows x the query heads sharing the KV head) - and streams the KV
// cache through workgroup memory TP positions at a time with an online
// softmax, so keys and values are read once per block instead of once per
// row and query head (attention.wgsl, kept for decoding).
// Rows of a block may belong to different sequences: the block streams each
// distinct sequence slot once; a query only takes positions of its own slot up
// to its own position. Head dims must be D (both keys and values).
// Dispatch: x = P.kv_heads, y = ceil(rows / (Q_PER_WG / group size)).

@group(0) @binding(1) var<storage, read> Info: array<u32>;
@group(0) @binding(2) var<storage, read> Rows: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> Q: array<f32>;
@group(0) @binding(4) var<storage, read> Kc: array<vec4<u32>>; // 8 halves per element
@group(0) @binding(5) var<storage, read> Vc: array<vec4<u32>>;
@group(0) @binding(6) var<storage, read_write> O: array<f32>;

const Q_PER_WG: u32 = 16u;
const TPQ: u32 = 16u;  // threads per query (256 / Q_PER_WG)
const TP: u32 = 32u;   // key positions per tile
const D: u32 = 128u;   // head dim
const D8: u32 = 16u;   // D / 8: vec4<u32> of halves per key / value
const DT: u32 = 8u;    // output dims per thread (D / TPQ)
const MASKED: f32 = -3.0e38;

var<workgroup> qs: array<vec4<f32>, 512>; // Q_PER_WG x D / 4, scaled
var<workgroup> ks: array<vec4<u32>, 512>; // TP x D8
var<workgroup> vs: array<vec4<u32>, 512>; // TP x D8
var<workgroup> sc: array<f32, 512>;       // Q_PER_WG x TP

fn halves(w: vec4<u32>, part: u32) -> vec4<f32> {
    // 4 of the 8 halves of w: part 0 = w.xy, 1 = w.zw
    let a = select(w.xy, w.zw, part == 1u);
    return vec4<f32>(unpack2x16float(a.x), unpack2x16float(a.y));
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let g = wg.x;
    let group = P.heads / P.kv_heads;
    let rb = Q_PER_WG / group; // rows per block
    let r0 = wg.y * rb;
    let rows = Info[0];
    let kdim = P.kv_heads * D;

    // This thread's query: (row r, head h); t = its part of the query.
    let qi = li / TPQ;
    let t = li % TPQ;
    let r = r0 + qi / group;
    let h = g * group + qi % group;
    let valid = r < rows;
    var my_pos = 0u;
    var my_slot = 0xffffffffu;
    if (valid) {
        my_pos = Rows[r].y;
        my_slot = Rows[r].z;
    }

    for (var i = li; i < Q_PER_WG * D / 4u; i += 256u) {
        let qq = i / (D / 4u);
        let rr = r0 + qq / group;
        var v = vec4<f32>(0.0);
        if (rr < rows) {
            let b = (rr * P.heads + g * group + qq % group) * D + (i % (D / 4u)) * 4u;
            v = vec4<f32>(Q[b], Q[b + 1u], Q[b + 2u], Q[b + 3u]) * P.scale;
        }
        qs[i] = v;
    }

    var m = MASKED;
    var l = 0.0;
    var lo = vec4<f32>(0.0); // output dims t * 8 .. + 3
    var hi = vec4<f32>(0.0); // + 4 .. + 7

    for (var si = 0u; si < rb; si++) {
        let rs = r0 + si;
        if (rs >= rows) {
            break;
        }
        let slot = Rows[rs].z;
        // Each slot once: skip it if an earlier row of the block had it.
        var seen = false;
        var max_pos = 0u;
        for (var j = 0u; j < rb && r0 + j < rows; j++) {
            let rj = Rows[r0 + j];
            if (rj.z == slot) {
                seen = seen || j < si;
                max_pos = max(max_pos, rj.y);
            }
        }
        if (seen) {
            continue;
        }
        let mine = valid && my_slot == slot;
        for (var p0 = 0u; p0 <= max_pos; p0 += TP) {
            workgroupBarrier(); // the previous tile is used up (and qs written)
            for (var i = li; i < TP * D8; i += 256u) {
                let p = p0 + i / D8;
                var kw = vec4<u32>(0u);
                var vw = vec4<u32>(0u);
                if (p <= max_pos) {
                    let base = ((slot * P.ctx + p) * kdim + g * D) / 8u + i % D8;
                    kw = Kc[base];
                    vw = Vc[base];
                }
                ks[i] = kw;
                vs[i] = vw;
            }
            workgroupBarrier();
            // Scores: positions t and t + TPQ of this query (one query read serves both).
            let pa = t;
            let pb = t + TPQ;
            var sa = 0.0;
            var sb = 0.0;
            for (var j = 0u; j < D8; j++) {
                let q0 = qs[qi * (D / 4u) + 2u * j];
                let q1 = qs[qi * (D / 4u) + 2u * j + 1u];
                let ka = ks[pa * D8 + j];
                let kb = ks[pb * D8 + j];
                sa += dot(q0, halves(ka, 0u)) + dot(q1, halves(ka, 1u));
                sb += dot(q0, halves(kb, 0u)) + dot(q1, halves(kb, 1u));
            }
            sc[qi * TP + pa] = select(MASKED, sa, mine && p0 + pa <= my_pos);
            sc[qi * TP + pb] = select(MASKED, sb, mine && p0 + pb <= my_pos);
            workgroupBarrier();
            // Online softmax (every thread of the query keeps the same m, l).
            var tile_max = MASKED;
            for (var pp = 0u; pp < TP; pp++) {
                tile_max = max(tile_max, sc[qi * TP + pp]);
            }
            let m_new = max(m, tile_max);
            let alpha = exp(m - m_new);
            l *= alpha;
            lo *= alpha;
            hi *= alpha;
            for (var pp = 0u; pp < TP; pp++) {
                let s = sc[qi * TP + pp];
                if (s > -1.0e38) {
                    let w = exp(s - m_new);
                    l += w;
                    let vv = vs[pp * D8 + t]; // this thread's 8 dims
                    lo += w * halves(vv, 0u);
                    hi += w * halves(vv, 1u);
                }
            }
            m = m_new;
        }
    }
    if (valid) {
        let inv = 1.0 / max(l, 1e-30);
        let o = (r * P.heads + h) * D + t * DT;
        for (var d = 0u; d < 4u; d++) {
            O[o + d] = lo[d] * inv;
            O[o + 4u + d] = hi[d] * inv;
        }
    }
}
