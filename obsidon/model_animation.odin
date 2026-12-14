// Copyright 2026 Egidijus Vaišvila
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

package obsidon

import "core:math"
import "core:math/linalg"

import "internal/renderer"

// glTF animation: node (rigid part) animation and skinning.
//
// A Model keeps its node hierarchy, skins and animation clips. A
// Model_Instance is one posed copy of it (one enemy): pose it with
// model_instance_play / model_instance_blend every frame, then draw it with
// model_instance_draw. Skinning runs on the CPU (like the PS1's GTE did) and
// uploads the posed vertices into the instance's own meshes, so every instance
// can be at a different point of a different clip. Meant for low poly
// characters: a few hundred to a few thousand vertices each.
//
//     inst := obsidon.model_instance_create(&skeleton_model)
//     walk := obsidon.model_animation_find(&skeleton_model, "walk")
//     obsidon.model_instance_play(&inst, walk, time)
//     obsidon.model_instance_draw(&inst, {position = pos, rotation = rot})
//
// One pose per instance per frame: draws keep pointers to the instance's
// meshes until end_frame, so drawing one instance twice in a frame with two
// poses shows the last pose twice.

Model_Node :: struct {
    name:        string,
    parent:      int, // -1 for roots
    translation: [3]f32,
    rotation:    quaternion128,
    scale:       [3]f32,
    // Nodes given as a matrix in the file keep it (glTF forbids animating them).
    has_matrix:  bool,
    matrix_:     matrix[4, 4]f32,
}

Model_Skin :: struct {
    joints:       []int, // node indices
    inverse_bind: []matrix[4, 4]f32,
}

Animation_Path :: enum u8 {
    Translation,
    Rotation,
    Scale,
}

Animation_Channel :: struct {
    node:   int,
    path:   Animation_Path,
    step:   bool,  // STEP interpolation (else linear; cubic spline keys use their values linearly)
    times:  []f32,
    values: []f32, // 3 (translation / scale) or 4 (rotation xyzw) floats per key
}

Model_Animation :: struct {
    name:     string,
    duration: f32,
    channels: []Animation_Channel,
}

// CPU copy of a skinned mesh in its bind pose.
Mesh_Skin_Data :: struct {
    vertices: []Vertex,
    indices:  []u32,
    joints:   [][4]u16,
    weights:  [][4]f32,
}

// Local transform of one node in a pose.
Node_Pose :: struct {
    translation: [3]f32,
    rotation:    quaternion128,
    scale:       [3]f32,
}

Model_Instance :: struct {
    model:  ^Model,
    pose:   []Node_Pose,
    world:  []matrix[4, 4]f32, // model space matrix of every node (valid after a draw / model_instance_update)
    meshes: []Mesh,            // posed copy of every skinned part (zero for rigid parts)
    dirty:  bool,
}

// Index of the animation called `name`, -1 when there is none.
model_animation_find :: proc(model: ^Model, name: string) -> int {
    for a, i in model.animations {
        if a.name == name {
            return i
        }
    }
    return -1
}

// Length of an animation in seconds (0 for an invalid index).
model_animation_duration :: proc(model: ^Model, animation: int) -> f64 {
    if animation < 0 || animation >= len(model.animations) {
        return 0
    }
    return f64(model.animations[animation].duration)
}

// Index of the node called `name` (bones are nodes), -1 when there is none.
model_node_find :: proc(model: ^Model, name: string) -> int {
    for n, i in model.nodes {
        if n.name == name {
            return i
        }
    }
    return -1
}

model_instance_create :: proc(model: ^Model) -> Model_Instance {
    inst := Model_Instance{model = model, dirty = true}
    inst.pose = make([]Node_Pose, len(model.nodes))
    inst.world = make([]matrix[4, 4]f32, len(model.nodes))
    inst.meshes = make([]Mesh, len(model.parts))
    for part, i in model.parts {
        if part.skin < 0 {
            continue
        }
        data := model.mesh_skins[part.mesh]
        inst.meshes[i] = renderer.mesh_create(data.vertices, data.indices)
    }
    model_instance_reset(&inst)
    return inst
}

model_instance_destroy :: proc(inst: ^Model_Instance) {
    for &m in inst.meshes {
        if m.vertex_buffer != nil {
            renderer.mesh_destroy(&m)
        }
    }
    delete(inst.meshes)
    delete(inst.pose)
    delete(inst.world)
    inst^ = {}
}

// Back to the rest pose of the file.
model_instance_reset :: proc(inst: ^Model_Instance) {
    for n, i in inst.model.nodes {
        inst.pose[i] = {n.translation, n.rotation, n.scale}
    }
    inst.dirty = true
}

// Pose the instance with `animation` at `time` seconds (wrapped when `loop`,
// else clamped to the last frame). Nodes the clip doesn't animate keep their
// current pose, so call model_instance_reset first when switching between
// clips that animate different nodes.
model_instance_play :: proc(inst: ^Model_Instance, animation: int, time: f64, loop := true) {
    model_instance_blend(inst, animation, time, 1, loop)
}

// Blend `animation` at `time` over the current pose by `weight` (0..1):
// play the first clip, then blend the second in for cross-fades.
model_instance_blend :: proc(inst: ^Model_Instance, animation: int, time: f64, weight: f32, loop := true) {
    model := inst.model
    if animation < 0 || animation >= len(model.animations) || weight <= 0 {
        return
    }
    anim := &model.animations[animation]
    t := f32(time)
    if anim.duration > 0 {
        if loop {
            t = f32(math.mod(f64(t), f64(anim.duration)))
            if t < 0 {
                t += anim.duration
            }
        } else {
            t = clamp(t, 0, anim.duration)
        }
    }
    w := min(weight, 1)
    for &ch in anim.channels {
        p := &inst.pose[ch.node]
        switch ch.path {
        case .Translation:
            v := sample_vec3(&ch, t)
            p.translation = linalg.lerp(p.translation, v, w)
        case .Scale:
            v := sample_vec3(&ch, t)
            p.scale = linalg.lerp(p.scale, v, w)
        case .Rotation:
            q := sample_quat(&ch, t)
            p.rotation = q if w >= 1 else linalg.quaternion_slerp_f32(p.rotation, q, w)
        }
    }
    inst.dirty = true
}

// Recompute the node matrices and the skinned vertices of a changed pose
// (model_instance_draw does this; call it to read node matrices before drawing).
model_instance_update :: proc(inst: ^Model_Instance) {
    if !inst.dirty {
        return
    }
    inst.dirty = false
    model := inst.model
    for i in model.node_order {
        n := &model.nodes[i]
        local: matrix[4, 4]f32
        if n.has_matrix {
            local = n.matrix_
        } else {
            p := inst.pose[i]
            local = linalg.matrix4_from_trs_f32(p.translation, p.rotation, p.scale)
        }
        inst.world[i] = inst.world[n.parent] * local if n.parent >= 0 else local
    }

    for part, pi in model.parts {
        if part.skin < 0 {
            continue
        }
        skin := &model.skins[part.skin]
        data := &model.mesh_skins[part.mesh]
        joint_mats := make([]matrix[4, 4]f32, len(skin.joints), context.temp_allocator)
        for j, k in skin.joints {
            joint_mats[k] = inst.world[j] * skin.inverse_bind[k]
        }
        out := make([]Vertex, len(data.vertices), context.temp_allocator)
        for v, vi in data.vertices {
            js := data.joints[vi]
            ws := data.weights[vi]
            m: matrix[4, 4]f32
            total: f32 = 0
            for k in 0..<4 {
                if ws[k] <= 0 || int(js[k]) >= len(joint_mats) {
                    continue
                }
                jm := joint_mats[js[k]]
                for c in 0..<4 {
                    m[c] += jm[c] * ws[k]
                }
                total += ws[k]
            }
            if total <= 0 {
                m = 1
            } else if abs(total - 1) > 1e-3 {
                inv := 1 / total
                for c in 0..<4 {
                    m[c] *= inv
                }
            }
            o := v
            p4 := m * [4]f32{v.position.x, v.position.y, v.position.z, 1}
            o.position = p4.xyz
            n4 := m * [4]f32{v.normal.x, v.normal.y, v.normal.z, 0}
            o.normal = linalg.normalize0(n4.xyz)
            t4 := m * [4]f32{v.tangent.x, v.tangent.y, v.tangent.z, 0}
            t3 := linalg.normalize0(t4.xyz)
            o.tangent = {t3.x, t3.y, t3.z, v.tangent.w}
            out[vi] = o
        }
        renderer.mesh_update(&inst.meshes[pi], out)
    }
}

// Model space matrix of a node in the current pose (attach a weapon to a hand:
// world = transform_matrix(t) * model_instance_node_matrix(&inst, hand)).
model_instance_node_matrix :: proc(inst: ^Model_Instance, node: int) -> Mat4 {
    if node < 0 || node >= len(inst.world) {
        return 1
    }
    model_instance_update(inst)
    m := inst.world[node]
    out: Mat4
    for c in 0..<4 {
        for r in 0..<4 {
            out[r, c] = f64(m[r, c])
        }
    }
    return out
}

model_instance_draw :: proc(inst: ^Model_Instance, transform: Transform, tint := WHITE) {
    model_instance_draw_matrix(inst, transform_matrix(transform), tint)
}

model_instance_draw_matrix :: proc(inst: ^Model_Instance, world: Mat4, tint := WHITE) {
    model_instance_update(inst)
    model := inst.model
    linear_tint := renderer.srgb_to_linear(tint)
    for &part, i in model.parts {
        material := &model.materials[part.material]
        if part.skin >= 0 {
            // Skinned vertices are in model space (glTF ignores the mesh node's transform).
            renderer.draw_mesh(&inst.meshes[i], material, world, linear_tint)
        } else if part.node >= 0 {
            renderer.draw_mesh(&model.meshes[part.mesh], material, world * node_mat64(inst.world[part.node]), linear_tint)
        } else {
            renderer.draw_mesh(&model.meshes[part.mesh], material, world * part.local, linear_tint)
        }
    }
}

// Draw the posed instance with one material for every part (hit flash, ghost).
model_instance_draw_with_material :: proc(inst: ^Model_Instance, material: ^Material, transform: Transform, tint := WHITE) {
    model_instance_update(inst)
    model := inst.model
    world := transform_matrix(transform)
    linear_tint := renderer.srgb_to_linear(tint)
    for &part, i in model.parts {
        if part.skin >= 0 {
            renderer.draw_mesh(&inst.meshes[i], material, world, linear_tint)
        } else if part.node >= 0 {
            renderer.draw_mesh(&model.meshes[part.mesh], material, world * node_mat64(inst.world[part.node]), linear_tint)
        } else {
            renderer.draw_mesh(&model.meshes[part.mesh], material, world * part.local, linear_tint)
        }
    }
}

// ---------------------------------------------------------------------------
// Internals
// ---------------------------------------------------------------------------

@(private = "file")
node_mat64 :: proc(m: matrix[4, 4]f32) -> Mat4 {
    out: Mat4
    for c in 0..<4 {
        for r in 0..<4 {
            out[r, c] = f64(m[r, c])
        }
    }
    return out
}

// Key pair around t and the blend factor between them.
@(private = "file")
find_keys :: proc(times: []f32, t: f32, step: bool) -> (a: int, b: int, f: f32) {
    n := len(times)
    if n == 0 {
        return 0, 0, 0
    }
    if t <= times[0] {
        return 0, 0, 0
    }
    if t >= times[n - 1] {
        return n - 1, n - 1, 0
    }
    lo, hi := 0, n - 1
    for hi - lo > 1 {
        mid := (lo + hi) / 2
        if times[mid] <= t {
            lo = mid
        } else {
            hi = mid
        }
    }
    if step {
        return lo, lo, 0
    }
    span := times[hi] - times[lo]
    return lo, hi, (t - times[lo]) / span if span > 0 else 0
}

@(private = "file")
sample_vec3 :: proc(ch: ^Animation_Channel, t: f32) -> [3]f32 {
    a, b, f := find_keys(ch.times, t, ch.step)
    va := [3]f32{ch.values[a * 3], ch.values[a * 3 + 1], ch.values[a * 3 + 2]}
    vb := [3]f32{ch.values[b * 3], ch.values[b * 3 + 1], ch.values[b * 3 + 2]}
    return linalg.lerp(va, vb, f)
}

@(private = "file")
sample_quat :: proc(ch: ^Animation_Channel, t: f32) -> quaternion128 {
    a, b, f := find_keys(ch.times, t, ch.step)
    qa := quaternion(w = ch.values[a * 4 + 3], x = ch.values[a * 4], y = ch.values[a * 4 + 1], z = ch.values[a * 4 + 2])
    qb := quaternion(w = ch.values[b * 4 + 3], x = ch.values[b * 4], y = ch.values[b * 4 + 1], z = ch.values[b * 4 + 2])
    if f <= 0 {
        return qa
    }
    return linalg.quaternion_slerp_f32(qa, qb, f)
}
