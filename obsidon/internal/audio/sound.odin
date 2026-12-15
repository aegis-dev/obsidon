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

import "core:fmt"
import "core:log"
import "core:os"
import "core:slice"
import "core:strings"

import "vendor:miniaudio"

// A loaded sound and the voices that play it.
//
// A miniaudio sound must never move once it is initialised: the engine's node
// graph keeps its address, and it points into itself (its data source). The
// first version of this file returned the sound by value, so the engine kept
// mixing the dead stack copy and sound_play started a copy nobody mixed: no
// sound, no error (and sooner or later a crash in the audio thread). So a
// sound lives on the heap and Sound is a handle to it: copy it freely.
//
// The file is decoded once (the resource manager shares the decoded samples
// between voices); each voice plays one copy at a time, so a sound with four
// voices can overlap itself four times. When all are busy the oldest is cut.
Sound_Data :: struct {
    name:    cstring,           // its key in the resource manager
    data:    []u8,              // the encoded file (WAV, MP3, FLAC), registered while loaded
    voices:  []miniaudio.sound,
    serial:  []u32,             // bumped on every play: stale Voice handles do nothing
    started: []u64,             // when each voice last started (play order)
    channel: []Channel,         // the channel each voice last played on
    to:      []^miniaudio.node, // where each voice is attached (nil: the endpoint, as made)
    plays:   u64,
}

Sound :: ^Sound_Data

// One play of a sound, to change or stop it while it plays. Once its voice
// plays something else the handle does nothing.
Voice :: struct {
    sound:  Sound,
    index:  int,
    serial: u32,
}

// Load an encoded sound (WAV, MP3 or FLAC bytes, e.g. from #load). The bytes
// are copied.
sound_load :: proc(data: []u8, voices := 4) -> Sound {
    if !instance.ok || len(data) == 0 {
        return nil
    }
    s := new(Sound_Data)
    instance.loaded += 1
    s.name = strings.clone_to_cstring(fmt.tprintf("obsidon_sound_%d", instance.loaded))
    s.data = slice.clone(data)
    rm := miniaudio.engine_get_resource_manager(&instance.engine)
    if r := miniaudio.resource_manager_register_encoded_data(rm, s.name, raw_data(s.data), len(s.data)); r != .SUCCESS {
        log.errorf("audio: could not register a sound (%v)", r)
        sound_free(s, 0, false)
        return nil
    }
    s.voices = make([]miniaudio.sound, max(voices, 1))
    s.serial = make([]u32, len(s.voices))
    s.started = make([]u64, len(s.voices))
    s.channel = make([]Channel, len(s.voices))
    s.to = make([]^miniaudio.node, len(s.voices))
    for &v, i in s.voices {
        // Spatialization off: the game pans and fades by itself.
        r := miniaudio.sound_init_from_file(&instance.engine, s.name, {.DECODE, .NO_SPATIALIZATION}, nil, nil, &v)
        if r != .SUCCESS {
            log.errorf("audio: could not decode a sound (%v)", r)
            sound_free(s, i, true)
            return nil
        }
    }
    append(&instance.sounds, s)
    return s
}

sound_load_from_file :: proc(file_path: string, voices := 4) -> Sound {
    if !instance.ok {
        return nil
    }
    data, err := os.read_entire_file(file_path, context.temp_allocator)
    if err != nil {
        log.errorf("audio: could not read %s (%v)", file_path, err)
        return nil
    }
    return sound_load(data, voices)
}

// Play it once (or looping). volume 0..1 (more is louder still), pitch 1 =
// as recorded (2 = an octave up, and twice as fast), pan -1 left .. 1 right,
// muffled: through the low pass of its channel (see set_muffle), channel: the
// mixer channel it plays on.
sound_play :: proc(s: Sound, volume: f32 = 1, pitch: f32 = 1, pan: f32 = 0, loop := false, muffled := false, channel := Channel.Effects) -> Voice {
    if s == nil || !instance.ok {
        return {}
    }
    i := -1
    for k in 0..<len(s.voices) {
        if !miniaudio.sound_is_playing(&s.voices[k]) {
            i = k
            break
        }
    }
    if i < 0 {
        i = 0 // all busy: cut the one that has played longest
        for k in 1..<len(s.voices) {
            if s.started[k] < s.started[i] {
                i = k
            }
        }
    }
    v := &s.voices[i]
    miniaudio.sound_stop(v)
    miniaudio.sound_seek_to_pcm_frame(v, 0)
    miniaudio.sound_set_volume(v, volume)
    miniaudio.sound_set_pitch(v, max(pitch, 0.01))
    miniaudio.sound_set_pan(v, clamp(pan, -1, 1))
    miniaudio.sound_set_looping(v, b32(loop))
    s.channel[i] = channel
    route(s, i, muffled)
    miniaudio.sound_start(v)
    s.plays += 1
    s.started[i] = s.plays
    s.serial[i] += 1
    return {s, i, s.serial[i]}
}

// Stop every voice of it.
sound_stop :: proc(s: Sound) {
    if s == nil || !instance.ok {
        return
    }
    for &v in s.voices {
        miniaudio.sound_stop(&v)
    }
}

sound_destroy :: proc(s: Sound) {
    if s == nil || !instance.ok {
        return
    }
    for x, i in instance.sounds {
        if x == s {
            unordered_remove(&instance.sounds, i)
            break
        }
    }
    sound_free(s, len(s.voices), true)
}

@(private = "file")
sound_free :: proc(s: Sound, voices_made: int, registered: bool) {
    for i in 0..<voices_made {
        miniaudio.sound_uninit(&s.voices[i])
    }
    if registered {
        miniaudio.resource_manager_unregister_data(miniaudio.engine_get_resource_manager(&instance.engine), s.name)
    }
    delete(s.voices)
    delete(s.serial)
    delete(s.started)
    delete(s.channel)
    delete(s.to)
    delete(s.data)
    delete(s.name)
    free(s)
}

// Sends voice i of s into its channel, straight or through the channel's low
// pass.
// Only re-attached when that changes; re-attaching is safe while the audio
// thread mixes (miniaudio spinlocks it).
@(private = "file")
route :: proc(s: Sound, i: int, muffled: bool) {
    to := channel_node(s.channel[i], muffled)
    if s.to[i] == to {
        return
    }
    if r := miniaudio.node_attach_output_bus(cast(^miniaudio.node)&s.voices[i], 0, to, 0); r != .SUCCESS {
        log.errorf("audio: could not route a voice (%v)", r)
        return
    }
    s.to[i] = to
}

@(private = "file")
voice_sound :: proc(v: Voice) -> ^miniaudio.sound {
    if v.sound == nil || !instance.ok || v.index >= len(v.sound.voices) || v.sound.serial[v.index] != v.serial {
        return nil
    }
    return &v.sound.voices[v.index]
}

voice_is_playing :: proc(v: Voice) -> bool {
    s := voice_sound(v)
    return s != nil && bool(miniaudio.sound_is_playing(s))
}

voice_stop :: proc(v: Voice) {
    if s := voice_sound(v); s != nil {
        miniaudio.sound_stop(s)
    }
}

voice_set_volume :: proc(v: Voice, volume: f32) {
    if s := voice_sound(v); s != nil {
        miniaudio.sound_set_volume(s, volume)
    }
}

voice_set_pitch :: proc(v: Voice, pitch: f32) {
    if s := voice_sound(v); s != nil {
        miniaudio.sound_set_pitch(s, max(pitch, 0.01))
    }
}

voice_set_pan :: proc(v: Voice, pan: f32) {
    if s := voice_sound(v); s != nil {
        miniaudio.sound_set_pan(s, clamp(pan, -1, 1))
    }
}

// Through the low pass (muffled, as from behind something) or not.
voice_set_muffled :: proc(v: Voice, muffled: bool) {
    if voice_sound(v) != nil {
        route(v.sound, v.index, muffled)
    }
}

// Fire and forget, straight from a file (decoded on every call: prefer
// sound_load + sound_play).
sound_play_immediate :: proc(file_path: string, channel := Channel.Effects) {
    if !instance.ok {
        return
    }
    // Odin strings aren't null terminated (only literals happen to be).
    path := strings.clone_to_cstring(file_path, context.temp_allocator)
    group := &instance.channels[channel].group if instance.channels[channel].ok else nil
    miniaudio.engine_play_sound(&instance.engine, path, group)
}
