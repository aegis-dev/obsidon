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

package obsidon

import "internal/audio"

// A loaded sound: a handle, copy it freely. nil when it couldn't load (or
// there is no audio device); playing nil does nothing.
Sound :: audio.Sound

// One play of a sound, to change or stop it while it plays.
Voice :: audio.Voice

// The mixer's channels. Every play goes to one (sound_play's `channel`,
// .Effects unless told) and each has its own volume (audio_set_volume): one
// slider each in a game's sound settings.
//   .Effects  the default (also the zero value: a struct field left out
//             plays here): what happens in the game
//   .Music
//   .Voice    speech
//   .Master   everything: the other channels play under it
Audio_Channel :: audio.Channel

// Load an encoded sound (WAV, MP3 or FLAC bytes, e.g. from #load). `voices`:
// how many copies of it can play at once (the oldest is cut for a new one).
sound_load :: proc(data: []u8, voices := 4) -> Sound {
    return audio.sound_load(data, voices)
}

sound_load_from_file :: proc(file_path: string, voices := 4) -> Sound {
    return audio.sound_load_from_file(file_path, voices)
}

// volume 0..1, pitch 1 = as recorded (2 = an octave up), pan -1 left .. 1 right,
// muffled: through a low pass, as if from behind a wall (audio_set_muffle),
// channel: the mixer channel it plays on.
sound_play :: proc(sound: Sound, volume: f32 = 1, pitch: f32 = 1, pan: f32 = 0, loop := false, muffled := false, channel := Audio_Channel.Effects) -> Voice {
    return audio.sound_play(sound, volume, pitch, pan, loop, muffled, channel)
}

// Stops every voice of the sound.
sound_stop :: proc(sound: Sound) {
    audio.sound_stop(sound)
}

sound_destroy :: proc(sound: Sound) {
    audio.sound_destroy(sound)
}

voice_is_playing :: proc(voice: Voice) -> bool {
    return audio.voice_is_playing(voice)
}

voice_stop :: proc(voice: Voice) {
    audio.voice_stop(voice)
}

voice_set_volume :: proc(voice: Voice, volume: f32) {
    audio.voice_set_volume(voice, volume)
}

voice_set_pitch :: proc(voice: Voice, pitch: f32) {
    audio.voice_set_pitch(voice, pitch)
}

voice_set_pan :: proc(voice: Voice, pan: f32) {
    audio.voice_set_pan(voice, pan)
}

voice_set_muffled :: proc(voice: Voice, muffled: bool) {
    audio.voice_set_muffled(voice, muffled)
}

// A channel's volume (0 silent .. 1 full, 1 to start with). Playing voices
// follow at once; the other channels play under .Master's.
audio_set_volume :: proc(channel: Audio_Channel, volume: f32) {
    audio.set_channel_volume(channel, volume)
}

audio_get_volume :: proc(channel: Audio_Channel) -> f32 {
    return audio.channel_volume(channel)
}

// How muffled voices sound: the cutoff of the low pass they share, in Hz
// (900 to start with; lower is more muffled).
audio_set_muffle :: proc(cutoff: f32) {
    audio.set_muffle(cutoff)
}

// Fire and forget, straight from a file (decoded on every call: prefer
// sound_load + sound_play).
sound_play_immediate :: proc(file_path: string, channel := Audio_Channel.Effects) {
    audio.sound_play_immediate(file_path, channel)
}
