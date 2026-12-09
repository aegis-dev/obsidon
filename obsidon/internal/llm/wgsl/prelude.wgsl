// Shared by every LLM kernel. Matches `Kernel_Params` in gpu.odin byte for byte.
struct Params {
    n:        u32, // row length / output count
    k:        u32, // input length (matmul) / head dimension
    aux:      u32, // weight layout: word offset of the second section (quant.odin)
    rows_sel: u32, // Info slot with the row count: 0 = the pass's rows, 1 = output rows
    heads:    u32,
    kv_heads: u32,
    ctx:      u32, // KV cache positions per sequence slot
    extra:    u32, // kernel specific
    eps:      f32,
    scale:    f32,
    pad0:     f32,
    pad1:     f32,
}

@group(0) @binding(0) var<uniform> P: Params;
