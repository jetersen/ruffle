//! MSP internal host extensions for `ruffle_web`.
//!
//! Kept in a dedicated module so fork-specific `wasm_bindgen` APIs do not
//! interleave with upstream `web/src/lib.rs` during rebases.

use crate::{RuffleHandle, parse_movie_parameters};
use js_sys::Uint8Array;
use ruffle_core::ViewportDimensions;
use ruffle_core::tag_utils::SwfMovieData;
#[cfg(all(
    any(feature = "webgpu", feature = "wgpu-webgl"),
    target_family = "wasm"
))]
use std::any::Any;
use std::num::NonZeroI32;
use std::str::FromStr;
use url::Url;
use wasm_bindgen::prelude::*;
use web_sys::HtmlCanvasElement;

/// A pre-decompressed, header-parsed SWF movie shared in O(1) across player instances.
///
/// Use `CachedSwf.fromBytes(bytes, url)` once per app session (e.g. for `MSP1ContentViewer.swf`
/// or `AvatarViewer.swf`) and pass it to `RuffleHandle.load_cached_swf()` to avoid copying bytes
/// across JS/WASM and repeating LZMA (`ZWS`) decompression per Blazor card.
#[wasm_bindgen]
pub struct CachedSwf {
    movie: SwfMovieData,
}

#[wasm_bindgen]
impl CachedSwf {
    #[wasm_bindgen(js_name = "fromBytes")]
    pub fn from_bytes(swf_data: Uint8Array, movie_url: String) -> Result<CachedSwf, JsValue> {
        let url = resolve_movie_url(&movie_url)?;
        let movie = SwfMovieData::from_data(&swf_data.to_vec(), url.to_string(), None, None)
            .map_err(|e| JsValue::from_str(&format!("Error parsing SWF: {e}")))?;
        Ok(CachedSwf { movie })
    }

    #[wasm_bindgen(getter, js_name = "uncompressedLength")]
    pub fn uncompressed_length(&self) -> i32 {
        self.movie.header().uncompressed_len()
    }
}

pub(crate) fn resolve_movie_url(swf_name: &str) -> Result<Url, JsValue> {
    if let Ok(parsed) = Url::parse(swf_name) {
        return Ok(parsed);
    }
    let window = web_sys::window().ok_or("Expected window")?;
    let mut url = Url::from_str(&window.location().href()?)
        .map_err(|e| format!("Error creating url: {e}"))?;
    url.set_query(None);
    url.set_fragment(None);
    if let Ok(mut segments) = url.path_segments_mut() {
        segments.pop();
        segments.push(swf_name);
    }
    Ok(url)
}

#[wasm_bindgen]
impl RuffleHandle {
    /// Loads a pre-decompressed [`CachedSwf`] into this instance in O(1) without repeating
    /// JS->WASM copies or LZMA/zlib decompression.
    pub fn load_cached_swf(&self, cached: &CachedSwf, parameters: JsValue) -> Result<(), JsValue> {
        let mut movie = cached.movie.clone();
        movie.append_parameters(parse_movie_parameters(&parameters));

        self.on_metadata(movie.header());

        let _ = self.with_core_mut(move |core| {
            core.update(|uc| {
                uc.set_root_movie(movie);
            });
        });

        Ok(())
    }

    /// Enables or disables idle mode. When `idle` is `true`, the 60Hz `requestAnimationFrame`
    /// loop is cancelled until `set_idle_mode(false)` is called (ideal for settled `still=1`
    /// Blazor avatar/clothing/artbook preview cards).
    pub fn set_idle_mode(&self, idle: bool) {
        let _ = self.with_instance_mut(|instance| {
            if instance.idle_mode == idle {
                return;
            }
            instance.idle_mode = idle;
            if idle {
                if let Some(id) = instance.animation_handler_id.take() {
                    let _ = instance.window.cancel_animation_frame(id.into());
                }
            } else if !instance.background_tick_mode && instance.animation_handler_id.is_none() {
                instance.timestamp = None;
                if let Some(handler) = &instance.animation_handler {
                    let id = instance
                        .window
                        .request_animation_frame(handler.as_ref().unchecked_ref())
                        .unwrap_or_default();
                    instance.animation_handler_id = NonZeroI32::new(id);
                }
            }
        });
    }

    pub fn is_idle_mode(&self) -> bool {
        self.with_instance(|instance| instance.idle_mode)
            .unwrap_or_default()
    }

    /// Runs a full GC sweep on this player's arena immediately.
    pub fn collect_garbage(&self) {
        let _ = self.with_core_mut(|core| core.collect_garbage());
    }

    /// Evicts unloaded child SWF libraries (and their GPU shapes/textures), trims idle WGPU
    /// pools, and runs a full GC sweep. Returns the number of evicted movie libraries.
    pub fn prune_unused_movie_libraries(&self) -> usize {
        self.with_core_mut(|core| {
            let evicted = core.prune_unused_movie_libraries();
            #[cfg(all(
                any(feature = "webgpu", feature = "wgpu-webgl"),
                target_family = "wasm"
            ))]
            if let Some(wgpu_rend) = <dyn Any>::downcast_mut::<
                ruffle_render_wgpu::backend::WgpuRenderBackend<
                    ruffle_render_wgpu::target::SwapChainTarget,
                >,
            >(core.renderer_mut())
            {
                wgpu_rend.trim_pools();
            }
            evicted
        })
        .unwrap_or(0)
    }

    /// Walks live `OrphanManager` entries on demand and returns a grouped JS summary object.
    /// Opt-in dev feature (`--features diagnostics`), excluded from production WASM bundles.
    #[cfg(feature = "diagnostics")]
    pub fn debug_orphan_summary(&self) -> JsValue {
        self.with_core_mut(|core| {
            let summary = core.debug_orphan_summary();
            serde_wasm_bindgen::to_value(&summary).unwrap_or(JsValue::NULL)
        })
        .unwrap_or(JsValue::NULL)
    }

    /// Collects a full on-demand leak/GC diagnostic report as a JS object (for Blazor DevTools).
    /// Opt-in dev feature (`--features diagnostics`), excluded from production WASM bundles.
    #[cfg(feature = "diagnostics")]
    pub fn debug_leak_report(&self) -> JsValue {
        self.with_core_mut(|core| {
            let report = core.debug_leak_report();
            serde_wasm_bindgen::to_value(&report).unwrap_or(JsValue::NULL)
        })
        .unwrap_or(JsValue::NULL)
    }

    /// Returns the underlying `<canvas>` element owned by this player instance.
    pub fn canvas(&self) -> Option<HtmlCanvasElement> {
        self.with_instance(|instance| instance.canvas.clone()).ok()
    }

    /// Synchronously updates viewport dimensions if needed and renders the current frame
    /// into the drawing buffer. Call immediately before `canvas.toBlob()` / `drawImage()`
    /// in the same JS turn to capture frames directly from WebGPU or WebGL canvases.
    pub fn render_frame(&self) -> Result<(), JsValue> {
        let mut new_dimensions = None;
        self.with_instance_mut(|instance| {
            let canvas_width = instance.canvas.client_width();
            let canvas_height = instance.canvas.client_height();
            let device_pixel_ratio = instance.window.device_pixel_ratio();
            if instance.canvas_width != canvas_width
                || instance.canvas_height != canvas_height
                || (instance.device_pixel_ratio - device_pixel_ratio).abs() >= f64::EPSILON
            {
                instance.canvas_width = canvas_width;
                instance.canvas_height = canvas_height;
                instance.device_pixel_ratio = device_pixel_ratio;

                let viewport_width = (f64::from(canvas_width) * device_pixel_ratio) as u32;
                let viewport_height = (f64::from(canvas_height) * device_pixel_ratio) as u32;

                new_dimensions = Some((
                    instance.canvas.clone(),
                    viewport_width,
                    viewport_height,
                    device_pixel_ratio,
                ));
            }
        })
        .map_err(|e| JsValue::from_str(&e.to_string()))?;

        self.with_core_mut(|core| {
            if let Some((ref canvas, viewport_width, viewport_height, device_pixel_ratio)) =
                new_dimensions
            {
                canvas.set_width(viewport_width);
                canvas.set_height(viewport_height);

                core.set_viewport_dimensions(ViewportDimensions {
                    width: viewport_width,
                    height: viewport_height,
                    scale_factor: device_pixel_ratio,
                });
            }
            core.render();
        })
        .map_err(|e| JsValue::from_str(&e.to_string()))
    }
}
