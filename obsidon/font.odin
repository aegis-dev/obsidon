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

import "core:log"

import "vendor:stb/truetype"

import "internal/renderer"

@(private)
Glyph :: struct {
    sprite:     Sprite,
    advance:    f32,
    offset_x:   f32,
    offset_y:   f32,
    width:      f32,
    height:     f32,
}

Font :: struct {
    glyphs: map[rune]Glyph,
    ascent: f32,
    descent: f32,
    line_gap: f32,
    // Extra space between letters, in font pixels (before text_draw's scale).
    letter_spacing: f32,
}

// pixel_font: for bitmap style fonts, glyph coverage is snapped to fully on or
// off (no antialiased edges), so the letters stay crisp at any whole-number
// size. letter_spacing defaults to 1 pixel.
font_load :: proc(ttf_data: []u8, font_size: f32, pixel_font := false, letter_spacing: f32 = 1) -> Font {
    font_info := truetype.fontinfo{}

       // Initialize font info
    if !truetype.InitFont(&font_info, raw_data(ttf_data), 0) {
        log.panic("Failed to initialize font")
    }

    scale := truetype.ScaleForPixelHeight(&font_info, font_size)

    ascent, descent, line_gap: i32
    truetype.GetFontVMetrics(&font_info, &ascent, &descent, &line_gap)

    font := Font{
        glyphs = make(map[rune]Glyph),
        ascent = f32(ascent) * scale,
        descent = f32(descent) * scale,
        line_gap = f32(line_gap) * scale,
        letter_spacing = letter_spacing,
    }

    for char in rune(32)..<rune(127) {
        font.glyphs[char] = render_glyph(&font_info, char, scale, pixel_font)
    }

    return font
}

font_destroy :: proc(font: ^Font) {
    for _, &glyph in font.glyphs {
        glyph_destroy(&glyph)
    }
    delete(font.glyphs)
}

@(private) 
glyph_destroy :: proc(glyph: ^Glyph) {
    sprite_destroy(&glyph.sprite)
}

@(private)
render_glyph :: proc(font: ^truetype.fontinfo, char: rune, scale: f32, pixel_font := false) -> Glyph {
    width, height, xoff, yoff: i32
    bitmap_ptr := truetype.GetCodepointBitmap(font, 0, scale, char, &width, &height, &xoff, &yoff)
   
    advance, left_side_bearing: i32
    truetype.GetCodepointHMetrics(font, char, &advance, &left_side_bearing)

    if width == 0 || height == 0 {
        return Glyph{
            advance = f32(advance) * scale,
            offset_x = f32(xoff),
            offset_y = f32(yoff),
            width = 0,
            height = 0,
        }
    }

    // Convert grayscale to RGBA for PNG
    rgba_data := make([]u8, width * height * 4)
    defer delete(rgba_data)

    if bitmap_ptr == nil {
        log.panicf("Failed to render glyph for char '%c'", char)
    }
    defer truetype.FreeBitmap(bitmap_ptr, nil)

    for i in 0..<(width * height) {
        gray_value := bitmap_ptr[i]
        if pixel_font {
            gray_value = 255 if gray_value >= 128 else 0
        }
        rgba_data[i * 4 + 0] = 255        // R
        rgba_data[i * 4 + 1] = 255        // G
        rgba_data[i * 4 + 2] = 255        // B
        rgba_data[i * 4 + 3] = gray_value // A
    }

    texture := renderer.texture_create(rgba_data, u32(width), u32(height), srgb = true, mipmaps = false)
    sprite := sprite_from_texture(texture)

    return Glyph{
        sprite = sprite,
        advance = f32(advance) * scale,
        offset_x = f32(xoff),
        offset_y = f32(yoff),
        width = f32(width),
        height = f32(height),
    }
}
