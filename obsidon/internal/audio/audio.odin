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

package audio

import "core:log"

import "vendor:miniaudio"

// The mixer: every voice plays on a channel, each channel has its own volume
// (a game's sound settings sliders). Master is the top channel: the others
// feed it, and it feeds the output.
//
//     voice ──> Effects / Music / Voice ──> Master ──> output
//     muffled voice ──> that channel's low pass ──┘ (into the same channel)
//
// Each channel has its own low pass, so a muffled voice still follows its
// channel's volume.
//
// Effects comes first so it is the zero value: a game's sound table that
// leaves the channel out plays on Effects, the same as sound_play's default.
// (Master used to be first, and such a table silently played everything on
// Master, past the Effects slider.)
Channel :: enum u8 {
    Effects, // the default: what happens in the game, ambience, the interface
    Music,
    Voice,   // speech
    Master,  // everything (a voice played here skips the other channels)
}

Channel_Nodes :: struct {
    group:     miniaudio.sound_group, // never moves (the node graph keeps its address)
    muffle:    miniaudio.lpf_node,
    ok:        bool,
    muffle_ok: bool,
}

Audio_State :: struct {
    engine:   miniaudio.engine,
    ok:       bool,           // false: no audio device, every call does nothing
    sounds:   [dynamic]Sound, // loaded, destroyed at cleanup if the game didn't
    loaded:   int,            // sounds ever loaded (unique resource manager names)
    channels: [Channel]Channel_Nodes,
    muffle_cutoff: f32,
}

MUFFLE_CUTOFF :: 900.0 // Hz, until set_muffle changes it

@(private)
instance_storage: Audio_State

// Package state lives behind a pointer so a hot reloaded build can adopt it.
@(private)
instance: ^Audio_State = &instance_storage

get_state_ptr :: proc() -> rawptr { return instance }
set_state_ptr :: proc(p: rawptr) { instance = (^Audio_State)(p) }
get_state_size :: proc() -> int { return size_of(Audio_State) }

init :: proc() {
    result := miniaudio.engine_init(nil, &instance.engine)
    if result != .SUCCESS {
        // A game still runs without sound (no device, a remote session...).
        log.errorf("audio: no sound (engine_init: %v)", result)
        return
    }
    instance.ok = true
    instance.muffle_cutoff = MUFFLE_CUTOFF

    // Master first: it feeds the endpoint (no parent group), the others feed it.
    master := &instance.channels[.Master]
    channel_init(.Master, nil)
    for channel in Channel {
        if channel != .Master {
            channel_init(channel, &master.group if master.ok else nil)
        }
    }
}

@(private = "file")
channel_init :: proc(channel: Channel, parent: ^miniaudio.sound_group) {
    e := &instance.engine
    c := &instance.channels[channel]
    if r := miniaudio.sound_group_init(e, {.NO_SPATIALIZATION}, parent, &c.group); r != .SUCCESS {
        log.errorf("audio: no %v channel (sound_group_init: %v), its voices go straight out", channel, r)
        return
    }
    c.ok = true
    cfg := miniaudio.lpf_node_config_init(miniaudio.engine_get_channels(e), miniaudio.engine_get_sample_rate(e), MUFFLE_CUTOFF, 2)
    if r := miniaudio.lpf_node_init(miniaudio.engine_get_node_graph(e), &cfg, nil, &c.muffle); r != .SUCCESS {
        log.errorf("audio: no muffling on the %v channel (lpf_node_init: %v)", channel, r)
        return
    }
    if r := miniaudio.node_attach_output_bus(cast(^miniaudio.node)&c.muffle, 0, cast(^miniaudio.node)&c.group, 0); r != .SUCCESS {
        log.errorf("audio: no muffling on the %v channel (attach: %v)", channel, r)
        miniaudio.lpf_node_uninit(&c.muffle, nil)
        return
    }
    c.muffle_ok = true
}

@(private = "file")
channel_uninit :: proc(channel: Channel) {
    c := &instance.channels[channel]
    if c.muffle_ok {
        miniaudio.lpf_node_uninit(&c.muffle, nil)
    }
    if c.ok {
        miniaudio.sound_group_uninit(&c.group)
    }
    c^ = {}
}

cleanup :: proc() {
    if !instance.ok {
        return
    }
    for len(instance.sounds) > 0 {
        sound_destroy(instance.sounds[len(instance.sounds) - 1])
    }
    delete(instance.sounds)
    // Children before Master: a group can't go while others feed it.
    for channel in Channel {
        if channel != .Master {
            channel_uninit(channel)
        }
    }
    channel_uninit(.Master)
    miniaudio.engine_uninit(&instance.engine)
    instance.ok = false
}

// The node a voice on `channel` plays into (muffled: through the channel's
// low pass).
channel_node :: proc(channel: Channel, muffled: bool) -> ^miniaudio.node {
    c := &instance.channels[channel]
    switch {
    case c.ok && muffled && c.muffle_ok: return cast(^miniaudio.node)&c.muffle
    case c.ok: return cast(^miniaudio.node)&c.group
    }
    return miniaudio.engine_get_endpoint(&instance.engine)
}

// A channel's volume (0 silent .. 1 full; more is louder still). The others
// play under Master's.
set_channel_volume :: proc(channel: Channel, volume: f32) {
    if instance.ok && instance.channels[channel].ok {
        miniaudio.sound_group_set_volume(&instance.channels[channel].group, max(volume, 0))
    }
}

channel_volume :: proc(channel: Channel) -> f32 {
    if instance.ok && instance.channels[channel].ok {
        return miniaudio.sound_group_get_volume(&instance.channels[channel].group)
    }
    return 1
}

// How muffled a muffled voice sounds: the low pass cutoff in Hz (every
// channel).
set_muffle :: proc(cutoff: f32) {
    if !instance.ok {
        return
    }
    instance.muffle_cutoff = max(cutoff, 20)
    e := &instance.engine
    cfg := miniaudio.lpf_config_init(.f32, miniaudio.engine_get_channels(e), miniaudio.engine_get_sample_rate(e), f64(instance.muffle_cutoff), 2)
    for &c in instance.channels {
        if c.muffle_ok {
            miniaudio.lpf_node_reinit(&cfg, &c.muffle)
        }
    }
}
