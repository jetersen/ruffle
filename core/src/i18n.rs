#[cfg(feature = "fluent")]
use fluent_templates::fluent_bundle::FluentValue;
#[cfg(feature = "fluent")]
use fluent_templates::{Loader, static_loader};
#[cfg(feature = "fluent")]
use std::borrow::Cow;
#[cfg(feature = "fluent")]
use std::collections::HashMap;
use unic_langid::LanguageIdentifier;

#[cfg(feature = "fluent")]
static_loader! {
    static TEXTS = {
        locales: "./assets/texts",
        fallback_language: "en-US"
    };
}

#[cfg(feature = "fluent")]
pub fn core_text(language: &LanguageIdentifier, id: &str) -> String {
    TEXTS.try_lookup(language, id).unwrap_or_else(|| {
        tracing::error!("Unknown core text id '{id}'");
        id.to_string()
    })
}

#[cfg(not(feature = "fluent"))]
pub fn core_text(_language: &LanguageIdentifier, id: &str) -> String {
    match id {
        "context-menu-play" => "Play",
        "context-menu-rewind" => "Rewind",
        "context-menu-forward" => "Forward",
        "context-menu-back" => "Back",
        "context-menu-quality-low" => "Quality: Low",
        "context-menu-quality-medium" => "Quality: Medium",
        "context-menu-quality-high" => "Quality: High",
        "context-menu-cut" => "Cut",
        "context-menu-copy" => "Copy",
        "context-menu-paste" => "Paste",
        "context-menu-delete" => "Delete",
        "context-menu-select-all" => "Select All",
        _ => {
            tracing::error!("Unknown core text id '{id}'");
            id
        }
    }
    .to_string()
}

#[cfg(feature = "fluent")]
pub fn core_text_with_args(
    language: &LanguageIdentifier,
    id: &str,
    args: &HashMap<Cow<'static, str>, FluentValue>,
) -> String {
    TEXTS
        .try_lookup_with_args(language, id, args)
        .unwrap_or_else(|| {
            tracing::error!("Unknown core text id '{id}'");
            id.to_string()
        })
}
