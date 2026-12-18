# Obsidon

Small 3D game framework in Odin on WebGPU (`vendor:wgpu`, wgpu-native linked statically) + GLFW + miniaudio.
It grew out of a 2D engine: keep the same "small API, no ceremony" style when extending it.

## Layout

- `obsidon/` — package `obsidon`, the public API (what games import)
  - `context.odin` main loop (`run_game`), `settings.odin` (`Settings`, `Graphics_Settings`; window modes
    `.Windowed`, `.Fullscreen` (exclusive) and `.Borderless` (windowed fullscreen))
  - `mesh.odin` (primitives, OBJ, `draw_mesh`, instancing), `model.odin` (glTF via cgltf), `texture.odin`
    (2D, 3D volumes `texture_create_3d`, tileable fbm noise volume `texture_noise_3d`),
    `shader.odin` (built-in shaders, `shader_rebuild`), `material.odin` (+ post effects)
  - `hotreload.odin` (engine state handoff), `args_*.odin` (`command_line_args`, works inside DLLs)
  - `llm.odin` embedded language models (`llm_load` a GGUF file, `llm_info`, `llm_destroy`, `llm_tokenize`,
    `llm_detokenize`, `llm_chat_prompt`, `llm_chat_prompt_turns` (a conversation: `Llm_Turn` user / assistant turns); requests: `llm_generate` queues and returns at once (`Llm_Params`: temperature, min_p, seed; penalties on seen tokens - `repeat_penalty`, `presence_penalty`, `frequency_penalty` over the reply, `penalty_text` and the prompt's last `penalty_last_n` tokens - and DRY `dry_multiplier` / `dry_base` / `dry_allowed_length` against continuing copied runs; built per output row on the CPU, applied in `sample.wgsl`; `cache_priority`: which slot's KV cache a request without a real prefix match (`MIN_PREFIX_REUSE` tokens) may push out - lowest priority, then least recently used), `llm_status`, `llm_request_info` (prompt / reused / output tokens, seconds waiting for a slot, reading the prompt, generating),
    `llm_text` (streams), `llm_cancel`, `llm_release`, `llm_stats`, `llm_set_frame_budget`,
    `llm_set_adaptive_budget` (up to a ceiling while frames stay within a slowdown of the idle frame time); decisions:
    `llm_decide` (one pass over the prompt, the answer restricted to the first tokens of up to 15 answers such
    as "A" / "B"), `llm_decision`, `llm_decision_probs`)
  - `lighting.odin`, `camera.odin`, `transform.odin`, `math.odin`
  - 2D overlay: `sprite.odin`, `text.odin`, `font.odin`, `shapes.odin` (rects, lines, circles),
    `animation.odin`, `particle.odin`
- `obsidon/shader/` — package `shader`, the shader graph builder → WGSL codegen. No GPU code.
  - `builder.odin` (state, outputs, params), `nodes.odin` (primitives), `library.odin` (building blocks made
    only of primitives), `codegen.odin` (per-pass WGSL)
  - `wgsl/common.wgsl`, `surface.wgsl`, `post.wgsl` — engine shader library linked into every generated shader
- `obsidon/internal/renderer/` — WebGPU renderer. `renderer.odin` (device, layouts, helpers), `resources.odin`
  (mesh/texture/shader/material/pipelines), `targets.odin` (render targets, bind groups), `frame.odin`
  (submission, shadow views, all passes), `wgsl/` (SSAO, blur, bloom, lens streaks, tonemap, blit, overlay, debug view)
- `obsidon/internal/window/` (GLFW, input), `obsidon/internal/audio/` (miniaudio). Public: `audio.odin` -
  `sound_load` (WAV/MP3/FLAC bytes) / `sound_load_from_file` → `Sound` (a heap handle, nil without a device:
  playing nil does nothing), `sound_play(volume, pitch, pan, loop, muffled, channel)` → `Voice` (change or
  stop one play; stale handles do nothing), a few voices per sound (the oldest is cut). Mixer: fixed channels
  `Audio_Channel` (`.Effects` - the default and the zero value, so a sound table that leaves the channel out
  plays there -, `.Music`, `.Voice`, `.Master`; Master is set up first and torn down last), each a miniaudio sound group
  (Master into the endpoint, the others into Master) with its own volume (`audio_set_volume(channel, v)` /
  `audio_get_volume`) and its own low pass node feeding the group: a muffled voice (`voice_set_muffled`,
  cutoff `audio_set_muffle`) still follows its channel's volume. A voice is re-attached only when its target
  node changes (`Sound_Data.to`)
- `obsidon/internal/llm/` — LLM inference on the renderer's device (`renderer.get_device`): `gguf.odin` (GGUF
  reader), `quant.odin` (CPU dequantization, GPU weight layouts: Q8_0 repacked, Q4_K as in
  the file, Q6_K padded to 212-byte blocks; `weights.wgsl` sections decode them), `tokenizer.odin` (byte-level BPE, the Qwen2
  pre-tokenizer written out by hand, special tokens, ChatML), `reference.odin` (CPU f32 forward pass, the
  oracle for the GPU kernels), `gpu.odin` (the GPU forward pass: buffers, KV cache, the pass built once as a
  list of dispatches and replayed per batch of rows; big matmuls split into ~8 MB dispatches; each dispatch
  picks its kernel by the pass's rows: `matmul.wgsl` sections R1 / R2 / R4 / R8 for decoding ( the tiled
  `matmul_tiled.wgsl` `matmul_q4k.wgsl` for Q4_K passes of 1-4 rows: a thread takes units of 32 weights for 4 outputs, the activations loaded once for them - the generic kernel was bound by activation loads, not weight bytes; `matmul_q6k.wgsl` the same for Q6_K (64-weight units); `Llm_Settings.generic_decode` / bench `--generic-decode` for comparisons), the tiled `matmul_tiled.wgsl` (64 x 64 tiles in workgroup memory; `matmul_tiled_f16.wgsl` with f16 tiles and packed f16
  math when the device has ShaderF16 - 64 x 64 tiles below 128 rows, `matmul_tiled_wide_f16.wgsl` 128 x 64 tiles (8 x 4 per thread) from 128 rows; weights staged 16 at a time through `w_quad16` (`weights.wgsl`: Q4_K decodes a sub-block's scales once) - kernels named `*_f16` get `enable f16;` first; `Llm_Settings.no_f16`) and flash-style `attention_tiled.wgsl` for 9+ rows),
  `scheduler.odin` (requests, sequence slots with prefix reuse - each slot remembers the tokens in its KV cache,
  a request takes the free slot holding the longest start of its prompt and reads only the rest - continuous batching, a pass spread over frames by a GPU time
  budget calibrated with timestamp queries, GPU sampling - restricted to a decision's answer tokens when it has
  some, with their probabilities read back - token readback by map callbacks), `wgsl/` (compute kernels; `//#NAME` sections pick
  variants and weight formats - never write that marker in a comment), `model.odin` (hyperparameters, weights in
  one storage buffer per tensor), `llm.odin` (state, `read_buffer_blocking` for tests). Plan: the game's
  `docs/plans/Embedded LLM.md`
- `obsidon/extensions/` — optional 2D gameplay helpers (transform, transform animations, collision)
- `example/` — sample game
- `examples/llm/` — LLM test bench (`--model=PATH --check`: load, print, verify the uploaded weights;
  `--tokenize-test=examples/llm/tokenizer_qwen3.json`: tokens == llama.cpp's, recorded by `make_tokenizer_cases.py`;
  `--reference-test=examples/llm/reference_qwen3.json`: the CPU forward pass vs llama.cpp in f32, recorded by
  `make_reference_cases.py`; `--gpu-test=examples/llm/reference_qwen3.json`: the GPU pass, the same way, plus
  batching checks; `--schedule-test=examples/llm/reference_qwen3.json [--budget=MS]`: requests through the
  frame scheduler while frames run - exact texts (llama.cpp's, recorded on Q8_0: use that model), seeds, cancel, penalties (presence, penalty text, DRY on a looping prompt),
  frame times, GPU ms per frame, frames waiting for tokens;
  `--decide-test=FILE.json [--decide-out=FILE.json]`: one-pass decisions on lettered cases (system, user, answers,
  accept), accuracy per track, position bias, a cross-check against unrestricted greedy tokens (`--cross-checks=N`,
  0 for pure latency), speed; `--no-f16`: f32 prompt tiles (the strict tolerances: `--gpu-test` must stay within
  0.02 nats of llama.cpp in f32; with f16 tiles 0.06); `--gpu-vs-cpu=examples/llm/reference_qwen3.json`: the GPU pass against the CPU
  reference on the loaded model's own weights (any format: checks the GPU decoders); `--prefix-test=FILE.json`: 16 cases one after another without / with prefix reuse
  (same answers, fewer prompt tokens); `--chat-test=FILE.json`: written replies to conversations (system, turns, samples, max_tokens, prefill, penalties: repeat_penalty / presence_penalty / frequency_penalty / penalty_text / dry_multiplier / dry_base / dry_allowed_length) for prompt work; `--dot4-bench`: packed int8 dot vs f16 / f32 FMA rate of this GPU;
  `--shader-check=FILE.wgsl`: does a WGSL compute shader compile here; `--profile`: GPU time per kernel kind for passes of 1 .. 256 rows (timestamps per
  dispatch) - the first thing to run before touching a kernel)
- `hotreload/` — host program that runs a game DLL and swaps in rebuilt versions

## Build / verify

```bash
odin check obsidon -no-entry-point     # type-check the engine
odin build examples/basic -out:bin/example.exe -debug
odin build examples/ps1_flight -out:bin/ps1_flight.exe   # --view=1..6 --screenshot=out.png (see its game.odin)
odin build examples/llm -out:bin/llm_bench.exe -o:speed   # --model=PATH.gguf --check
OBSIDON_SCREENSHOT=shot.png OBSIDON_SCREENSHOT_FRAME=40 ./bin/example.exe   # render, save PNG, quit
# add OBSIDON_SCREENSHOT_WINDOW=1 to capture the final window image (scaling + borders)
```

Rendering changes must be verified visually: take a screenshot this way and look at it.
`Graphics_Settings.debug_view` (`.Ambient_Occlusion`, `.Normals`, `.Depth`) shows intermediate buffers.
Shader compile errors panic with the full generated WGSL (line-numbered) in the log.

## Frame pipeline (frame.odin `end_frame`)

1. Shadow passes — one per sun cascade (ortho, bounding sphere of a frustum slice, texel-snapped) and one
   per shadowed spot light (perspective), into depth texture arrays. Standard Z, `LessEqual`. Each shadow
   view has its own frame uniform buffer and culls casters with its own frustum
2. Depth/normal prepass (only when SSAO is on) → SSAO → 4x4 blur
3. Main pass → HDR `RGBA16Float` (reverse-Z depth, `GreaterEqual`, clear 0). Opaque sorted by shader/material, transparent back to front
4. Post effects `Before_Tonemap` (HDR ping-pong) → bloom (threshold, downsample pyramid, additive upsample)
   → anamorphic lens streaks (`Graphics_Settings.lens_streaks`, off by default: half-res bright pass that keeps
   only the centre row of large sources and drops very large ones, width-only downsample chain, additive upsample
   tinted per level so tails shift to the tint, added onto the HDR image)
   → tonemap (+ bloom, or debug view) → LDR `RGBA8Unorm`.
   Half resolution post effects (`post_effect_add(..., half_resolution = true)`, HDR only) render into a
   half size target and are composited as `scene * color.a + color.rgb` (volumetrics)
5. Post effects `After_Tonemap` (LDR ping-pong) → 2D overlay → blit to the swapchain into the rectangle from
   `get_viewport()` (`Scaling_Mode`: `.Integer` whole-number scale + centred borders, `.Fit`, `.Stretch`).
   The window package gets the same rectangle (`sync_window_layout`) to map the cursor.
   `upscale_filter = .FSR1`: AMD FSR 1 - EASU pass (`fsr_easu.wgsl`) from the LDR buffer to a target of the
   viewport's size, RCAS sharpening (+ noise detection) in the blit; only when the buffer is enlarged on both
   axes, else bilinear. `film_grain` is added in the blit at window resolution (under the overlay). Viewport
   targets live in `update_output_targets` (targets.odin), checked every frame (resize, scaling mode).
   `.Fit` fills the window when the buffer's aspect is within a pixel of it.
   `Graphics_Settings.native_overlay`: when the viewport rectangle differs from the render buffer size, the
   overlay renders into its own target of the viewport's size (cleared transparent, premultiplied, gamma
   space) and the blit composites it over the upscaled image - sharp UI over a scaled 3D render. Overlay
   coordinates stay render-buffer pixels (`world_to_screen`, mouse); `get_overlay_scale()` gives window pixels
   per overlay pixel (rasterize fonts at that size). Screenshots then save the window image (the buffer has no UI)

## Invariants — read before changing things

- **GPU structs must match WGSL byte for byte**: `Frame_Uniforms` ↔ `Frame` (common.wgsl), `Draw_Data`,
  `Light_Data`, `Overlay_Draw_Data`, `Vertex` ↔ `Vertex_In`. `types.odin` has `#assert` sizes — update both sides together.
- **Camera-relative rendering**: world space on the GPU has the camera at the origin. Public world math is
  `f64`; model matrices are made camera-relative in f64 at `end_frame`, then cast to f32. Lights too.
- **Reverse-Z** for the camera (near = 1, far/infinity = 0); `far = 0` means infinite. The shadow map uses standard Z.
- **Colours**: public `Color` is sRGB; the engine converts to linear (`srgb_to_linear`). Lighting is linear HDR.
  The LDR targets hold gamma-encoded values; the overlay blends in gamma space.
- **Immediate mode**: draws, point/spot lights and overlay sprites are resubmitted every frame and the renderer
  keeps raw pointers to meshes/materials/textures until `end_frame` — never pass pointers to temporaries.
- The device is created with the adapter's limits (`renderer.get_limits`), TimestampQuery and ShaderF16 when
  available (`renderer.has_timestamps` / `has_f16`):
  model tensors are bound whole as storage buffers (hundreds of MB). Inference must never wait on the GPU
  during a frame (`read_buffer_blocking`, `gpu_forward_blocking` are for tests / tools only): `llm.frame()`
  runs after `renderer.end_frame()`, polls finished maps, and submits at most `Llm_Settings.frame_budget_ms`
  of compute work (adaptive: `Llm_Settings.max_frame_budget_ms` / `max_frame_slowdown`, `adapt_budget` in
  `scheduler.odin`). A pass's row tables are uploaded once and must not change until its tokens are back.
- WGSL kernels: never index a private (function) array with a loop variable in a hot loop - drivers put it in
  scratch memory (the tiled matmul ran 2.6x slower that way); use named vec4 accumulators. Profile with the
  bench's `--profile` before and after a kernel change.
- Decode kernels (`matmul_q4k` / `matmul_q6k`): check batched texts after any change - bench `--schedule-test` with
  and without `--generic-decode` must print the same texts (4 requests decode together). `--gpu-vs-cpu` only covers
  one row: a Q6_K version with its rows written out one after another gave wrong rows 1-2 in 4-row passes on the
  AMD driver while one row was exact (fixed by a row loop).
- Pipelines are created lazily per (shader, pass kind), so graphics settings can change at runtime
  (`apply_config` recreates targets and bind groups, only when a setting they depend on changed).
- Bind groups: surface shaders use group 0 = frame layout (frame, draws, lights, sun shadow array,
  comparison sampler, AO, spot shadow array), group 1 = material (params uniform, sampler, textures from
  binding 2). Post / internal fullscreen passes share the fullscreen layout (frame, colour, depth, linear +
  nearest samplers, bloom). A texture can't be sampled in a pass that renders into it: shadow passes bind
  dummy depth arrays, bloom passes bind black for the bloom slot.
- Draw order: commands sort by `Render_Queue` (Background in submission order, Geometry by shader/material,
  Transparent back to front).
- Vertex format has tangents (`Vertex.tangent`, glTF/MikkTSpace sign convention, uv origin top-left);
  `mesh_create` computes them when all are zero.
- **Hot reload**: all engine state lives behind pointers (`core`, renderer `state`, window/audio
  `instance`) so a newly loaded DLL can adopt it (`hot_reload_set_state`). Keep new engine state inside
  those structs, never in other package globals. Old DLLs stay loaded, so registered callbacks stay valid.
  GLFW callbacks are re-installed (`window.install_callbacks`).
- **Audio**: a miniaudio `ma_sound` must never move once initialised (the node graph keeps its address
  and it points into itself) - keep them on the heap behind handles, never return or copy one by value.
  That was the old "sound doesn't play" bug.
- **Text input**: `get_typed_text()` returns this frame's typed code points (GLFW char callback; Backspace
  arrives as `''`, key repeat included). Keys are still polled; the buffer clears in `poll_events`.

## Shader builder rules (`obsidon/shader`)

- Shaders can be rebuilt in place (`shader_rebuild`); materials remap values/textures by name hash.
- Up to `MAX_PARAMS` (32) material parameters per shader (one `vec4` each in the material uniform).
- `fwidth` (screen-space derivative) is fragment only: use it to anti-alias procedural patterns.
- Textures: `texture` (2D, sampled with vec2) and `texture_3d` (volume, sampled with vec3; unset = white).
  `sample_level` picks an explicit mip - use it in raymarches, where implicit mips blur far samples.
  Post shaders get `screen_uv` from the fullscreen triangle (correct at any target size).
  Procedural `fbm` is expensive per pixel; prefer sampling a baked `texture_noise_3d` volume.
- Post shaders can reconstruct the per-pixel world view direction with `view_ray(uv)` (fog, sky effects)
  and the distance with `scene_depth(uv)` (1e30 for the sky).

- The builder is a global immediate-mode graph: `sh.begin()` … primitives … `sh.end()` → `Shader_Desc`
  with WGSL for the main, shadow and prepass variants (post shaders: one variant).
- Nodes are pure and deduplicated (CSE in `add_node`), so repeated `world_position()` calls share a varying.
- **Stage semantics**: every node runs per pixel by default. `Stage.Vertex_Only` sources (vertex attributes,
  per-draw data, `Final_World`) become varyings when the fragment stage needs them. Nodes feeding
  `set_world_position` / `set_clip_position` are emitted in the vertex shader. `Interpolate` nodes
  (`per_vertex`, `affine`, `flat`) are the only way to compute something per vertex and pass it on.
  `Fragment_Only` nodes (`frag_coord`, `dither`, `ambient_occlusion`) can't feed vertex outputs.
- Calls with separate vertex/fragment implementations use `Stage_Call` (`obs_lighting_vs` / `_fs`);
  `sample` becomes `textureSampleLevel` in the vertex stage.
- Primitives take `Arg` (`union{Value, f32}`), so numbers can be passed directly. Floats are splatted for
  component-wise WGSL calls (`splat` flag).
- New engine features usable from shaders: add a WGSL function to the library (`obs_` prefix) and a typed
  primitive in `nodes.odin`. Keep shadow/prepass correctness in mind (they reuse the vertex graph).

## Style

- Apache-2.0 header on engine files. 4-space indentation. `snake_case` procedures, `Ada_Case` types.
- Public procedures are `noun_verb` (`mesh_create`, `material_set_color`); every create/load has a destroy.
- Public angles are degrees; world math f64; GPU data f32.
- Don't add dependencies on `internal/*` from game code or from `obsidon/shader`.
