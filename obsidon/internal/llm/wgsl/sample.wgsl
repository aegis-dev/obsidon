// Picks the next token of every output row on the GPU, so only token ids are
// read back. One workgroup per output row over its P.n logits.
// Temperature 0: argmax. Otherwise Gumbel-max sampling (argmax of logit / T +
// Gumbel noise = a sample of softmax(logit / T)) over the tokens that pass the
// min-p cut (probability >= min_p * the best token's).
// Samp[row] = temperature (f32 bits), min_p (f32 bits), seed, step.
// Decisions: Choices[row * 16] = count > 0 restricts the row to the tokens
// Choices[row * 16 + 1 ..]: argmax (or Gumbel-max at the temperature) among
// them, and Probs[row * 16 + j] = their softmax (temperature 1).
// Penalties first (Pen[row * 512] = count, repeat, 0, 0, then count pairs of
// token (bit 31: seen) and a value to subtract; gpu.odin Penalty_Row): a seen
// token's logit is divided by the repeat penalty (multiplied when negative),
// every listed one loses its value, in place, before the max and the sampling.

@group(0) @binding(2) var<storage, read_write> L: array<f32>;
@group(0) @binding(3) var<storage, read> Samp: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> Tokens: array<u32>;
@group(0) @binding(5) var<storage, read> Choices: array<u32>;
@group(0) @binding(6) var<storage, read_write> Probs: array<f32>;
@group(0) @binding(7) var<storage, read> Pen: array<u32>;

const PEN_STRIDE: u32 = 512u;
const PEN_HEADER: u32 = 4u;

var<workgroup> red_v: array<f32, 256>;
var<workgroup> red_i: array<u32, 256>;

fn hash(x: u32) -> u32 {
    var h = x * 747796405u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    return (h >> 22u) ^ h;
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let r = wg.x;
    let base = r * P.n;
    let s = Samp[r];
    let temperature = bitcast<f32>(s.x);
    let min_p = bitcast<f32>(s.y);
    let salt = hash(s.z ^ hash(s.w));

    let pb = r * PEN_STRIDE;
    let pn = min(Pen[pb], (PEN_STRIDE - PEN_HEADER) / 2u);
    let repeat = bitcast<f32>(Pen[pb + 1u]);
    for (var j = li; j < pn; j += 256u) {
        let e = Pen[pb + PEN_HEADER + 2u * j];
        let t = e & 0x7fffffffu;
        var l = L[base + t];
        if ((e & 0x80000000u) != 0u) {
            l = select(l * repeat, l / repeat, l > 0.0);
        }
        L[base + t] = l - bitcast<f32>(Pen[pb + PEN_HEADER + 2u * j + 1u]);
    }
    storageBarrier();

    var m = -3.0e38;
    for (var i = li; i < P.n; i += 256u) {
        m = max(m, L[base + i]);
    }
    red_v[li] = m;
    workgroupBarrier();
    for (var st = 128u; st > 0u; st >>= 1u) {
        if (li < st) {
            red_v[li] = max(red_v[li], red_v[li + st]);
        }
        workgroupBarrier();
    }
    let best_logit = red_v[0];
    workgroupBarrier();

    var cut = -3.0e38;
    if (temperature > 0.0 && min_p > 0.0) {
        cut = best_logit + temperature * log(min_p);
    }
    var best_v = -3.0e38;
    var best_i = 0xffffffffu;
    for (var i = li; i < P.n; i += 256u) {
        let l = L[base + i];
        var v = l;
        if (temperature > 0.0) {
            if (l < cut) {
                continue;
            }
            let u = (f32(hash(i ^ salt) >> 8u) + 0.5) / 16777216.0;
            v = l / temperature - log(-log(u));
        }
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    red_v[li] = best_v;
    red_i[li] = best_i;
    workgroupBarrier();
    for (var st = 128u; st > 0u; st >>= 1u) {
        if (li < st) {
            let ov = red_v[li + st];
            let oi = red_i[li + st];
            if (ov > red_v[li] || (ov == red_v[li] && oi < red_i[li])) {
                red_v[li] = ov;
                red_i[li] = oi;
            }
        }
        workgroupBarrier();
    }
    if (li == 0u) {
        let cb = r * 16u;
        let count = min(Choices[cb], 15u);
        if (count == 0u) {
            Tokens[r] = red_i[0];
            return;
        }
        var top = -3.0e38;
        for (var j = 0u; j < count; j++) {
            top = max(top, L[base + Choices[cb + 1u + j]]);
        }
        var sum = 0.0;
        var pick = 0u;
        var pick_v = -3.0e38;
        for (var j = 0u; j < count; j++) {
            let l = L[base + Choices[cb + 1u + j]];
            let e = exp(l - top);
            Probs[cb + j] = e;
            sum += e;
            var v = l;
            if (temperature > 0.0) {
                let u = (f32(hash(j ^ salt) >> 8u) + 0.5) / 16777216.0;
                v = l / temperature - log(-log(u));
            }
            if (v > pick_v) {
                pick_v = v;
                pick = j;
            }
        }
        for (var j = 0u; j < count; j++) {
            Probs[cb + j] /= sum;
        }
        Tokens[r] = Choices[cb + 1u + pick];
    }
}
