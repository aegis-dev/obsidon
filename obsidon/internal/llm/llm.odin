// Copyright 2025 Egidijus Vaišvila
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//

package llm

// Language model inference on the renderer's WebGPU device.
//
// Models are GGUF files (gguf.odin) uploaded to GPU buffers (model.odin).
// Inference runs as compute work queued with the frame and never waits on the
// GPU (design: docs/plans/Embedded LLM.md in Space Sim Neo).

import "base:runtime"

import "vendor:wgpu"

import "../renderer"

State :: struct {
    models: [dynamic]^Model,
}

@(private)
state_storage: State

// Package state lives behind a pointer so a hot reloaded build can adopt it.
@(private)
state: ^State = &state_storage

get_state_ptr :: proc() -> rawptr { return state }
set_state_ptr :: proc(p: rawptr) { state = (^State)(p) }
get_state_size :: proc() -> int { return size_of(State) }

// Runs the models' schedulers: called once per frame by the engine, after
// the frame was submitted.
frame :: proc() {
    for m in state.models {
        scheduler_frame(m)
    }
}

// Releases every model still loaded (engine shutdown).
cleanup :: proc() {
    for len(state.models) > 0 {
        destroy(state.models[len(state.models) - 1])
    }
    delete(state.models)
    state.models = nil
}

// Copies a GPU buffer back and WAITS for it. Tests and tools only: it stalls
// the frame. `out` must have `size` bytes (multiple of 4).
read_buffer_blocking :: proc(buffer: wgpu.Buffer, offset: u64, out: []u8) -> bool {
    device := renderer.get_device()
    size := u64(len(out))
    staging := wgpu.DeviceCreateBuffer(device, &wgpu.BufferDescriptor{size = size, usage = {.MapRead, .CopyDst}})
    defer wgpu.BufferRelease(staging)

    encoder := wgpu.DeviceCreateCommandEncoder(device, nil)
    wgpu.CommandEncoderCopyBufferToBuffer(encoder, buffer, offset, staging, 0, size)
    commands := wgpu.CommandEncoderFinish(encoder, nil)
    wgpu.QueueSubmit(renderer.get_queue(), {commands})
    wgpu.CommandBufferRelease(commands)
    wgpu.CommandEncoderRelease(encoder)

    Map_Result :: struct { done: bool, ok: bool }
    result: Map_Result
    on_map :: proc "c" (status: wgpu.MapAsyncStatus, message: string, userdata1: rawptr, userdata2: rawptr) {
        r := (^Map_Result)(userdata1)
        r.done = true
        r.ok = status == .Success
    }
    wgpu.BufferMapAsync(staging, {.Read}, 0, uint(size), {mode = .AllowProcessEvents, callback = on_map, userdata1 = &result})
    for !result.done {
        wgpu.DevicePoll(device, true)
        wgpu.InstanceProcessEvents(renderer.get_instance())
    }
    if !result.ok {
        return false
    }
    copy(out, wgpu.BufferGetConstMappedRange(staging, 0, uint(size)))
    wgpu.BufferUnmap(staging)
    return true
}

@(private)
_ :: runtime.Context
