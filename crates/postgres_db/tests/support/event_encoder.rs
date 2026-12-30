//! The event encoder the unit and integration tests of this crate share.

use chrono::{DateTime, Utc};
use echora_domain::{CatalogueChange, EntityType};
use echora_protos::events_proto::v1::{
    AnimeStatusChangedNotification, CatalogueEvent, EpisodeAiredNotification,
};
use echora_protos::shared_proto::v1::AnimeStatus as ProtoAnimeStatus;
use postgres_db::{EncodedEvent, EventEncoder, OutboxEvent};
use prost::Message as _;
use uuid::Uuid;

/// Encodes events as their protobuf messages, so tests can decode what a save passed on.
#[derive(Debug)]
pub struct TestEventEncoder;

impl EventEncoder for TestEventEncoder {
    fn encode_event(
        &self,
        event_id: Uuid,
        saved_at: DateTime<Utc>,
        event: &OutboxEvent<'_>,
    ) -> EncodedEvent {
        let event_id = event_id.to_string();
        let saved_at = Some(build_proto_timestamp(saved_at));
        match *event {
            OutboxEvent::EntityChanged {
                entity_type,
                catalogue_change,
                entity_id,
                version,
                anime_id,
            } => EncodedEvent {
                subject: match (entity_type, catalogue_change) {
                    (EntityType::Anime, CatalogueChange::Created) => "anime.created",
                    (EntityType::Anime, CatalogueChange::Updated) => "anime.updated",
                    (EntityType::Anime, CatalogueChange::Deleted) => "anime.deleted",
                    (EntityType::Character, CatalogueChange::Created) => "character.created",
                    (EntityType::Character, CatalogueChange::Updated) => "character.updated",
                    (EntityType::Character, CatalogueChange::Deleted) => "character.deleted",
                    (EntityType::Episode, CatalogueChange::Created) => "episode.created",
                    (EntityType::Episode, CatalogueChange::Updated) => "episode.updated",
                    (EntityType::Episode, CatalogueChange::Deleted) => "episode.deleted",
                },
                payload: CatalogueEvent {
                    event_id,
                    saved_at,
                    entity_id: entity_id.to_string(),
                    version,
                    anime_id: anime_id.map(|id| id.to_string()),
                }
                .encode_to_vec(),
            },
            OutboxEvent::AnimeStatusChanged {
                anime_id,
                version: _,
                anime_title,
                previous_status,
                current_status,
            } => EncodedEvent {
                subject: "notification.anime.status.changed",
                payload: AnimeStatusChangedNotification {
                    event_id,
                    saved_at,
                    anime_id: anime_id.to_string(),
                    anime_title: anime_title.to_owned(),
                    previous_status: ProtoAnimeStatus::from(previous_status).into(),
                    current_status: ProtoAnimeStatus::from(current_status).into(),
                }
                .encode_to_vec(),
            },
            OutboxEvent::EpisodeAired {
                episode_id,
                version: _,
                anime_id,
                anime_title,
                episode_number,
                aired_at,
            } => EncodedEvent {
                subject: "notification.episode.aired",
                payload: EpisodeAiredNotification {
                    event_id,
                    saved_at,
                    anime_id: anime_id.to_string(),
                    anime_title: anime_title.to_owned(),
                    episode_id: episode_id.to_string(),
                    episode_number,
                    aired_at: Some(build_proto_timestamp(aired_at)),
                }
                .encode_to_vec(),
            },
        }
    }
}

/// Fails the test when a call that changes nothing encodes an event.
#[derive(Debug)]
pub struct UncalledEventEncoder;

impl EventEncoder for UncalledEventEncoder {
    fn encode_event(
        &self,
        _event_id: Uuid,
        _saved_at: DateTime<Utc>,
        event: &OutboxEvent<'_>,
    ) -> EncodedEvent {
        panic!("nothing changed, but {event:?} was encoded");
    }
}

/// Builds the protobuf form of a time, as an event's `saved_at` holds it.
pub fn build_proto_timestamp(timestamp: DateTime<Utc>) -> prost_types::Timestamp {
    std::time::SystemTime::from(timestamp).into()
}
