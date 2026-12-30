//! Domain types shared by Echora's Rust services.
//!
//! The catalogue's own concepts live here once, so the PostgreSQL Service, the Temporal
//! workflows and the Update Service agree on their names, rules and wire forms:
//!
//! - [`Provider`]: an external site whose anime pages the catalogue stores.
//! - [`EntityType`]: the kind of catalogue entity, a work, character or episode, which is
//!   also what a provider page describes, and the names of its AI-only fields.
//! - [`CorrectableField`]: one field that an approved correction may override, with its
//!   [`CorrectionValueType`] and [`CorrectableFieldKind`]. [`EntityType`] lists and finds them.
//! - [`CatalogueChange`]: what happened to an entity, which its catalogue event reports.
//! - [`ApprovalKind`]: the category of an item queued in the approval workflow.
//! - [`AnimeType`], [`AnimeStatus`], [`AnimeRating`], [`AnimeSeason`], [`SourceMaterialType`],
//!   [`CharacterRole`], [`CompanyRole`], [`AnimeRelationType`], [`SourceMaterialRelationType`]
//!   and [`AnimeImageType`]: the values of a record's closed lists, each with its stored text.
//! - [`Address`] and [`PageKey`]: one provider page, whose address has passed its provider's
//!   rules for that entity type.
//! - [`KeyError`], [`ApprovalKindError`] and [`LookupValueError`]: why a provider name, entity
//!   type, page address, approval kind or closed list value was refused.
//! - [`MAX_PAGE_SIZE`], [`MAX_ON_DEMAND_REFRESH_AGE_YEARS`] and [`MAX_WINDOW_DAYS`]: the bounds
//!   of the scheduling lists, which the PostgreSQL Service enforces and the Update Service's
//!   settings respect.
//!
//! Providers, entity types and approval kinds are written everywhere by their lookup names
//! (`mal`, `anime_planet`, `episode`), the same names the PostgreSQL lookup tables and the
//! protos use. The closed lists are stored as the texts of their lookup tables (`TV SPECIAL`)
//! and sent as proto enums.
//!
//! # Features
//!
//! Each feature adds conversions for one consumer and changes nothing else:
//!
//! - `proto`: conversions to and from the `shared_proto.v1` `PageKey` message and the enums of
//!   the same names in `echora_protos`.
//! - `serde`: `Serialize` and `Deserialize`, used for Temporal payloads. A page key is an
//!   object with `provider`, `entity_type` and `address` fields, and reading one checks its
//!   address.
//! - `sqlx`: `sqlx` `Type` and `Decode` for reading PostgreSQL `text` lookup columns and
//!   arrays of them.
//!
//! # Examples
//!
//! ```
//! use echora_domain::{EntityType, PageKey, Provider};
//!
//! let page_key = PageKey::new(Provider::Mal, EntityType::Episode, "21:1")?;
//! assert_eq!(page_key.provider().as_str(), "mal");
//! assert!(PageKey::new(Provider::Mal, EntityType::Anime, "21:1").is_err());
//! # Ok::<(), echora_domain::KeyError>(())
//! ```

mod approval_kind;
mod catalogue_change;
mod correctable_field;
mod entity_type;
mod error;
mod list_limits;
mod lookup_enum;
mod page_key;
#[cfg(feature = "proto")]
mod proto;
mod provider;
#[cfg(feature = "sqlx")]
mod sql;

#[doc(inline)]
pub use approval_kind::{ApprovalKind, ApprovalKindError};
#[doc(inline)]
pub use catalogue_change::CatalogueChange;
#[doc(inline)]
pub use correctable_field::{CorrectableField, CorrectableFieldKind, CorrectionValueType};
#[doc(inline)]
pub use entity_type::EntityType;
#[doc(inline)]
pub use error::KeyError;
#[doc(inline)]
pub use list_limits::{MAX_ON_DEMAND_REFRESH_AGE_YEARS, MAX_PAGE_SIZE, MAX_WINDOW_DAYS};
#[doc(inline)]
pub use lookup_enum::{
    AnimeImageType, AnimeRating, AnimeRelationType, AnimeSeason, AnimeStatus, AnimeType,
    CharacterRole, CompanyRole, LookupValueError, SourceMaterialRelationType, SourceMaterialType,
};
#[doc(inline)]
pub use page_key::{Address, PageKey};
#[cfg(feature = "proto")]
#[doc(inline)]
pub use proto::build_proto_entity_type_choices;
#[doc(inline)]
pub use provider::Provider;
