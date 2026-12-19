// Params.content_mode values, mirrored by ContentMode in presentation.rs.
const CONTENT_EMPTY_STATE: u32 = 0u;
const CONTENT_DIAGNOSTICS_PATTERN: u32 = 1u;
const CONTENT_DECODED_IMAGE: u32 = 2u;
// Params.background_mode values, mirrored by background_shader_mode in surface.rs.
const BACKGROUND_BLACK: u32 = 0u;
const BACKGROUND_CHECKERBOARD: u32 = 1u;
const BACKGROUND_WHITE: u32 = 2u;
const BACKGROUND_MIDDLE_GRAY: u32 = 3u;
// Linear grey behind the empty state, the same as the UI panels' PANEL in
// ui/theme.rs.
const EMPTY_STATE_GREY: f32 = 0.012;
// Mirrored by MAX_BLUR_PANELS in presentation.rs.
const MAX_BLUR_PANELS: u32 = 3u;
// The blurred image behind a panel approaches this fraction of HDR reference
// white, so that neither SDR white nor HDR highlights wash out panel text.
const FROSTED_BACKDROP_PEAK: f32 = 0.6;
// What the 0.18/0.32 checkerboard averages to under a blur.
const CHECKERBOARD_MEAN: f32 = 0.25;
// The luminance of working-space white, mirrored by HDR_REFERENCE_WHITE_NITS
// in color.rs.
const WORKING_REFERENCE_WHITE_NITS: f32 = 203.0;
// Mirrored by HLG_PATTERN_SOURCE_PEAK_NITS in surface.rs.
const HLG_PATTERN_SOURCE_PEAK_NITS: f32 = 1000.0;
// Set per pipeline by create_presentation_pipeline in presentation.rs. The
// code they switch off is left out of the compiled shader, which makes it
// faster to compile.
override PQ_OUTPUT: bool;
override DIAGNOSTICS_PATTERN: bool;

struct Params {
    content_mode: u32,
    background_mode: u32,
    // The luminance the output shows working-space white and UI white at.
    presentation_white_nits: f32,
    // The peak the tone mapper maps from, with exposure and presentation
    // white applied. shader_parameters() also derives its PQ value.
    effective_source_peak_nits: f32,
    output_peak_nits: f32,
    // The linear exposure multiplier, the same one the effective peak uses.
    exposure_scale: f32,
    effective_source_peak_pq: f32,
    output_peak_pq: f32,
    viewport_width: u32,
    viewport_height: u32,
    image_width: u32,
    image_height: u32,
    view_center_x: f32,
    view_center_y: f32,
    view_scale: f32,
    tiled_image: u32,
    tile_size: u32,
    tile_columns: u32,
    tile_gutter: u32,
    resampled_viewport: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var coarse_texture: texture_2d<f32>;
@group(0) @binding(2) var image_sampler: sampler;
// The UI as egui draws it: sRGB-encoded and premultiplied in that encoding.
// ui_input turns it into linear light.
@group(0) @binding(3) var ui_texture: texture_2d<f32>;
@group(0) @binding(4) var tile_texture: texture_2d_array<f32>;
@group(0) @binding(5) var<storage, read> tile_slots: array<u32>;
@group(0) @binding(6) var resampled_texture: texture_2d<f32>;

// UI panels, in physical pixels, that frost the image behind them.
struct BlurPanels {
    count: u32,
    radius: f32,
    reserved_0: u32,
    reserved_1: u32,
    // left, top, right, bottom
    bounds: array<vec4f, MAX_BLUR_PANELS>,
    // corner radius, opacity, unused, unused
    shape: array<vec4f, MAX_BLUR_PANELS>,
}

@group(0) @binding(7) var<uniform> blur_panels: BlurPanels;

struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
}

@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> VertexOutput {
    let x = f32(i32(vertex_index & 1u) * 4 - 1);
    let y = f32(i32(vertex_index >> 1u) * 4 - 1);
    return VertexOutput(vec4f(x, y, 0.0, 1.0), vec2f(x, -y) * 0.5 + 0.5);
}

fn background(position: vec2u) -> vec3f {
    if params.background_mode == BACKGROUND_BLACK { return vec3f(0.0); }
    if params.background_mode == BACKGROUND_WHITE { return vec3f(1.0); }
    if params.background_mode == BACKGROUND_MIDDLE_GRAY { return vec3f(0.18); }
    let alternate = ((position.x / 16u) + (position.y / 16u)) & 1u;
    // Neutral values are already linear and relative to HDR reference white.
    return select(vec3f(0.18), vec3f(0.32), alternate == 1u);
}

fn canonical_input(uv: vec2f, position: vec2u) -> vec4f {
    if params.content_mode == CONTENT_EMPTY_STATE {
        return vec4f(vec3f(EMPTY_STATE_GREY), 1.0);
    }
    if DIAGNOSTICS_PATTERN && params.content_mode == CONTENT_DIAGNOSTICS_PATTERN {
        // Decode the pattern like a 1,000-nit HLG file, into the fixed working
        // space. The effective peak uniform includes exposure and presentation
        // white and would change the HLG system gamma.
        return vec4f(hlg_input_to_canonical(
            bt2111_hlg_signal(uv),
            HLG_PATTERN_SOURCE_PEAK_NITS,
            WORKING_REFERENCE_WHITE_NITS,
        ), 1.0);
    }

    let viewport_center = vec2f(f32(params.viewport_width), f32(params.viewport_height)) * 0.5;
    let image_position = vec2f(params.view_center_x, params.view_center_y)
        + (vec2f(position) + vec2f(0.5) - viewport_center) / params.view_scale;
    // Derive LOD from continuous image coordinates. Tile-local UV wraps at
    // every boundary. Implicit derivatives there see an almost-one-texture
    // jump and incorrectly select the smallest mip for the boundary quad.
    // One window pixel covers 1 / view_scale image pixels, so dpdx is not
    // needed. Without it, fs_main can skip this function under a panel.
    let image_position_dx = vec2f(1.0 / params.view_scale, 0.0);
    let image_position_dy = vec2f(0.0, 1.0 / params.view_scale);
    let image_extent = vec2f(f32(params.image_width), f32(params.image_height));
    let image_uv = image_position / image_extent;

    var rgba = vec4f(0.0);
    if params.resampled_viewport == 1u {
        // The resampled texture has one texel per current physical viewport
        // pixel, so no second reconstruction filter is needed here.
        rgba = textureLoad(resampled_texture, vec2i(position), 0);
    } else {
        // Half-open bounds, tested on the position because division is
        // inexact on GPUs: a fragment exactly on the far edge is outside.
        // Inside, the integer texel is below the extent, so the tile lookup
        // below stays in range.
        if any(image_position < vec2f(0.0)) || any(image_position >= image_extent) {
            return vec4f(0.0);
        }
        rgba = textureSampleGrad(
            coarse_texture,
            image_sampler,
            image_uv,
            image_position_dx / image_extent,
            image_position_dy / image_extent,
        );
        if params.tiled_image == 1u {
            let tile_position = vec2u(image_position) / params.tile_size;
            let logical_tile = tile_position.y * params.tile_columns + tile_position.x;
            let slot = tile_slots[logical_tile];
            if slot != 0xffffffffu {
                let tile_origin = vec2f(tile_position * params.tile_size);
                let tile_extent = f32(params.tile_size + params.tile_gutter * 2u);
                let tile_uv =
                    (image_position - tile_origin + vec2f(f32(params.tile_gutter))) / tile_extent;
                rgba = textureSampleGrad(
                    tile_texture,
                    image_sampler,
                    tile_uv,
                    i32(slot),
                    image_position_dx / tile_extent,
                    image_position_dy / tile_extent,
                );
            }
        }
    }
    let alpha = clamp(sanitize(rgba.a), 0.0, 1.0);
    // The sampled texture is premultiplied for fringe-free linear filtering.
    // output_transform() composites it over the background.
    return vec4f(
        finite_or_zero(rgba.r), finite_or_zero(rgba.g), finite_or_zero(rgba.b),
        alpha,
    );
}

fn ui_input(position: vec2u) -> vec4f {
    // The UI texture follows the window size, but can lag one frame behind
    // a resize.
    if any(position >= textureDimensions(ui_texture)) { return vec4f(0.0); }
    let ui = textureLoad(ui_texture, vec2i(position), 0);
    if ui.a <= 0.0 { return vec4f(0.0); }
    // egui multiplies the sRGB-encoded color by alpha. Decoding that product
    // directly would make partly transparent pixels too dark. So divide by
    // alpha first, decode, and multiply again.
    return vec4f(srgb_eotf(min(ui.rgb / ui.a, vec3f(1.0))) * ui.a, ui.a);
}

// From sRGB-encoded values to linear light.
fn srgb_eotf(encoded: vec3f) -> vec3f {
    return select(
        pow((encoded + vec3f(0.055)) / 1.055, vec3f(2.4)),
        encoded / 12.92,
        encoded <= vec3f(0.04045),
    );
}

// How much of a pixel lies under one frosted panel, antialiased over one
// pixel along the rounded edges and faded with the panel.
fn panel_coverage(point: vec2f, bounds: vec4f, shape: vec4f) -> f32 {
    // Most pixels lie outside every panel. Two cheap comparisons skip the
    // distance math for them. The half pixel keeps the antialiased edge.
    if any(point < bounds.xy - vec2f(0.5)) || any(point > bounds.zw + vec2f(0.5)) {
        return 0.0;
    }
    let half_size = (bounds.zw - bounds.xy) * 0.5;
    let radius = min(shape.x, min(half_size.x, half_size.y));
    // Signed distance to the rounded rectangle, negative inside.
    let corner = abs(point - (bounds.xy + bounds.zw) * 0.5) - half_size + vec2f(radius);
    let distance = length(max(corner, vec2f(0.0))) + min(max(corner.x, corner.y), 0.0) - radius;
    return clamp(0.5 - distance, 0.0, 1.0) * shape.y;
}

// How much of a pixel lies under the frosted panels. Each panel is read with
// a fixed index instead of in a loop. A loop index made the GPU load the
// panels from memory for every pixel, which cost more than the blur itself.
fn frost_coverage(position: vec2u) -> f32 {
    let point = vec2f(position) + vec2f(0.5);
    let count = blur_panels.count;
    var coverage = 0.0;
    if count > 0u {
        coverage = panel_coverage(point, blur_panels.bounds[0], blur_panels.shape[0]);
    }
    if count > 1u {
        coverage = max(coverage, panel_coverage(point, blur_panels.bounds[1], blur_panels.shape[1]));
    }
    if count > 2u {
        coverage = max(coverage, panel_coverage(point, blur_panels.bounds[2], blur_panels.shape[2]));
    }
    return coverage;
}

// Reads one mip level of the coarse preview with a cubic B-spline filter.
// Plain bilinear reads of a small mip level show its big texels as blocks
// and hard steps. The B-spline is smooth, so they disappear. Four bilinear
// reads, each placed between two texels, add up to the 16 texel weights.
fn sample_coarse_bspline(uv: vec2f, level: u32) -> vec4f {
    let size = vec2f(textureDimensions(coarse_texture, level));
    let texel = uv * size - vec2f(0.5);
    let base = floor(texel);
    let f = texel - base;
    let f2 = f * f;
    let f3 = f2 * f;
    // Weights of the four texels from base - 1 to base + 2.
    let w0 = (1.0 - 3.0 * f + 3.0 * f2 - f3) / 6.0;
    let w1 = (4.0 - 6.0 * f2 + 3.0 * f3) / 6.0;
    let w2 = (1.0 + 3.0 * f + 3.0 * f2 - 3.0 * f3) / 6.0;
    let w3 = f3 / 6.0;
    // Each bilinear read covers a pair of texels. Its position between them
    // sets how much each one counts.
    let g0 = w0 + w1;
    let g1 = w2 + w3;
    let near = (base - vec2f(0.5) + w1 / g0) / size;
    let far = (base + vec2f(1.5) + w3 / g1) / size;
    let lod = f32(level);
    return g0.x * g0.y * textureSampleLevel(coarse_texture, image_sampler, near, lod)
        + g1.x * g0.y * textureSampleLevel(coarse_texture, image_sampler, vec2f(far.x, near.y), lod)
        + g0.x * g1.y * textureSampleLevel(coarse_texture, image_sampler, vec2f(near.x, far.y), lod)
        + g1.x * g1.y * textureSampleLevel(coarse_texture, image_sampler, far, lod);
}

// The image behind a frosted panel, blurred. Higher mip levels of the coarse
// preview are already blurred copies of the image, so this picks the level
// that matches the blur radius and reads it smoothly. This needs no extra
// render pass and no copy of the frame. Only pixels under a panel and near
// the image do the eight texture reads. It reads explicit mip levels, which
// is allowed in the branch that calls it. Past the image's edges it repeats
// the edge pixels, which frosted_backdrop fades out. `image_position` and
// `radius` are in image pixels.
fn frosted_input(image_position: vec2f, radius: f32) -> vec4f {
    let image_extent = vec2f(f32(params.image_width), f32(params.image_height));
    // The blur radius in texels of the coarse preview.
    let coarse_texels = radius * f32(textureDimensions(coarse_texture).x) / image_extent.x;
    // Texels as wide as the radius give about the right amount of blur. The
    // two levels around that are mixed, so the blur changes smoothly while
    // zooming.
    let top_level = f32(textureNumLevels(coarse_texture) - 1u);
    let level = clamp(log2(max(coarse_texels, 1.0)), 0.0, top_level);
    let lower = floor(level);
    let uv = image_position / image_extent;
    return mix(
        sample_coarse_bspline(uv, u32(lower)),
        sample_coarse_bspline(uv, u32(min(lower + 1.0, top_level))),
        level - lower,
    );
}

fn blurred_background() -> vec3f {
    if params.background_mode == BACKGROUND_CHECKERBOARD {
        return vec3f(CHECKERBOARD_MEAN);
    }
    return background(vec2u(0u));
}

// The exposed image composited over the background. Both operands are
// canonical linear BT.2020, relative to HDR reference white.
fn composite(canonical: vec4f, background_rgb: vec3f) -> vec3f {
    // Exposure applies to the image only.
    let image = vec3f(
        finite_or_zero(canonical.r), finite_or_zero(canonical.g), finite_or_zero(canonical.b),
    ) * params.exposure_scale;
    let image_alpha = clamp(sanitize(canonical.a), 0.0, 1.0);
    return image + background_rgb * (1.0 - image_alpha);
}

// The blurred backdrop of a frosted panel, with its highlights compressed.
fn frosted_backdrop(position: vec2u) -> vec3f {
    let viewport_center = vec2f(f32(params.viewport_width), f32(params.viewport_height)) * 0.5;
    let image_position = vec2f(params.view_center_x, params.view_center_y)
        + (vec2f(position) + vec2f(0.5) - viewport_center) / params.view_scale;
    let image_extent = vec2f(f32(params.image_width), f32(params.image_height));
    let radius = blur_panels.radius / params.view_scale;
    // How much of the image the blur spreads to this pixel, like a blurred
    // box the size of the image. It is 1 well inside the image and 0 more
    // than the radius outside it. An image thinner than twice the radius
    // spreads less, in proportion to its size.
    let inside = smoothstep(vec2f(-radius), vec2f(radius), image_position)
        - smoothstep(vec2f(-radius), vec2f(radius), image_position - image_extent);
    let coverage = inside.x * inside.y;
    let background_rgb = blurred_background();
    let backdrop = compress_highlights(background_rgb);
    // The blur does not reach this far from the image. This skips the
    // texture reads, such as beside a portrait photo.
    if coverage <= 0.0 { return backdrop; }
    // The image fades into the background after the compression. Before it,
    // the compression would lift the faint part of the fade. The blur would
    // then look almost as bright as the image far past its edges.
    let image = compress_highlights(composite(frosted_input(image_position, radius), background_rgb));
    return mix(backdrop, image, coverage);
}

// Compresses the brightest channel toward FROSTED_BACKDROP_PEAK. All three
// channels are scaled by the same factor, which keeps the hue.
fn compress_highlights(backdrop: vec3f) -> vec3f {
    let peak = max(max(backdrop.r, backdrop.g), backdrop.b);
    return backdrop * (FROSTED_BACKDROP_PEAK / (FROSTED_BACKDROP_PEAK + max(peak, 0.0)));
}

// Composite before tone mapping, gamut mapping, and transfer encoding.
fn output_transform(working: vec3f, ui: vec4f, position: vec2u) -> vec3f {
    let mapped_bt2020 = tone_map_bt2020_max_rgb(
        working * params.presentation_white_nits,
        params.effective_source_peak_nits,
        params.output_peak_nits,
        params.effective_source_peak_pq,
        params.output_peak_pq,
    );
    let ui_alpha = clamp(sanitize(ui.a), 0.0, 1.0);
    let ui_linear_bt709 = vec3f(sanitize(ui.r), sanitize(ui.g), sanitize(ui.b));
    // UI white is presentation white, limited to the output peak. A macOS PQ
    // target is 100 nits times the current EDR headroom and can lie below it.
    let ui_white_nits = min(params.presentation_white_nits, params.output_peak_nits);

    if PQ_OUTPUT {
        // PQ retains the BT.2020 destination gamut. Only apply its final
        // numerical safety projection.
        let image_nits = bound_rgb_preserving_luminance(
            mapped_bt2020,
            luma_bt2020(mapped_bt2020),
            params.output_peak_nits,
        );
        let ui_nits = BT709_TO_BT2020 * (ui_linear_bt709 * ui_white_nits);
        let display_nits = image_nits * (1.0 - ui_alpha) + ui_nits;
        return dither_encoded(pq_oetf(display_nits / PQ_PEAK_NITS), position, 10u);
    }

    // SDR changes destination gamut to BT.709 and needs perceptual mapping.
    // The result is linear and not dithered: the sRGB attachment encodes and
    // quantizes it after the shader, so dithering here would mean encoding,
    // dithering and decoding again. Hardware quantization is accepted instead.
    let image_nits = gamut_map_bt2020_to_bt709_ictcp_hard(
        mapped_bt2020,
        params.output_peak_nits,
    );
    return (image_nits * (1.0 - ui_alpha) + ui_linear_bt709 * ui_white_nits)
        / params.output_peak_nits;
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4f {
    let position = vec2u(input.position.xy);
    var frost = 0.0;
    if params.content_mode == CONTENT_DECODED_IMAGE {
        frost = frost_coverage(position);
    }
    // Fully under a panel, only the frosted image shows. Reading the sharp
    // one there would be wasted.
    var working = vec3f(0.0);
    if frost < 1.0 {
        working = composite(canonical_input(input.uv, position), background(position));
    }
    if frost > 0.0 {
        working = mix(working, frosted_backdrop(position), frost);
    }
    return vec4f(output_transform(working, ui_input(position), position), 1.0);
}
