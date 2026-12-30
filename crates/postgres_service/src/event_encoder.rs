//! The messages and subjects the catalogue's events are published with.
//!
//! `postgres_db` decides which events a write reports and stores them with the change. This
//! module gives each one its `events.v1` protobuf message and its NATS subject.

use chrono::{DateTime, Utc};
use echora_protos::events_proto::v1::{
    AnimeStatusChangedNotification, CatalogueEvent, EpisodeAiredNotification,
};
use echora_protos::shared_proto::v1::AnimeStatus as ProtoAnimeStatus;
use event_bus::{ANIME_STATUS_CHANGED_SUBJECT, EPISODE_AIRED_SUBJECT, catalogue_subject};
use postgres_db::{EncodedEvent, EventEncoder, OutboxEvent};
use prost::Message as _;
use uuid::Uuid;

use crate::anime_mapping::to_proto_timestamp;

/// Encodes events as the protobuf messages their consumers read.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ProtoEventEncoder;

impl EventEncoder for ProtoEventEncoder {
    fn encode_event(
        &self,
        event_id: Uuid,
        saved_at: DateTime<Utc>,
        event: &OutboxEvent<'_>,
    ) -> EncodedEvent {
        let event_id = event_id.to_string();
        let saved_at = Some(to_proto_timestamp(saved_at));
        match *event {
            OutboxEvent::EntityChanged {
                entity_type,
                catalogue_change,
                entity_id,
                version,
                anime_id,
            } => EncodedEvent {
                subject: catalogue_subject(entity_type, catalogue_change),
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
                subject: ANIME_STATUS_CHANGED_SUBJECT,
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
                subject: EPISODE_AIRED_SUBJECT,
                payload: EpisodeAiredNotification {
                    event_id,
                    saved_at,
                    anime_id: anime_id.to_string(),
                    anime_title: anime_title.to_owned(),
                    episode_id: episode_id.to_string(),
                    episode_number,
                    aired_at: Some(to_proto_timestamp(aired_at)),
                }
                .encode_to_vec(),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use echora_domain::{AnimeStatus, CatalogueChange, EntityType};

    use super::*;

    const EVENT_ID: Uuid = Uuid::from_u128(0x0190_a1b2_c3d4_7e5f_8a9b_0c1d_2e3f_4a5b);
    const ENTITY_ID: Uuid = Uuid::from_u128(0x0190_a1b2_c3d4_7e5f_8a9b_0c1d_2e3f_4a5c);
    const ANIME_ID: Uuid = Uuid::from_u128(0x0190_a1b2_c3d4_7e5f_8a9b_0c1d_2e3f_4a5d);
    const EPISODE_ID: Uuid = Uuid::from_u128(0x0190_a1b2_c3d4_7e5f_8a9b_0c1d_2e3f_4a5e);

    /// `CatalogueEvent` bytes an outbox row stored before the generated types existed.
    const STORED_CATALOGUE_EVENT: [u8; 129] = [
        10, 36, 48, 49, 57, 48, 97, 49, 98, 50, 45, 99, 51, 100, 52, 45, 55, 101, 53, 102, 45, 56,
        97, 57, 98, 45, 48, 99, 49, 100, 50, 101, 51, 102, 52, 97, 53, 98, 18, 11, 8, 128, 226,
        207, 170, 6, 16, 149, 154, 239, 58, 26, 36, 48, 49, 57, 48, 97, 49, 98, 50, 45, 99, 51,
        100, 52, 45, 55, 101, 53, 102, 45, 56, 97, 57, 98, 45, 48, 99, 49, 100, 50, 101, 51, 102,
        52, 97, 53, 99, 32, 7, 42, 36, 48, 49, 57, 48, 97, 49, 98, 50, 45, 99, 51, 100, 52, 45, 55,
        101, 53, 102, 45, 56, 97, 57, 98, 45, 48, 99, 49, 100, 50, 101, 51, 102, 52, 97, 53, 100,
    ];

    /// `AnimeStatusChangedNotification` bytes stored the same way, with `e` and `a` as its IDs.
    const STORED_STATUS_CHANGED_NOTIFICATION: [u8; 32] = [
        10, 1, 101, 18, 11, 8, 128, 226, 207, 170, 6, 16, 149, 154, 239, 58, 26, 1, 97, 34, 7, 77,
        111, 110, 115, 116, 101, 114, 40, 3, 48, 1,
    ];

    /// `EpisodeAiredNotification` bytes stored the same way.
    const STORED_EPISODE_AIRED_NOTIFICATION: [u8; 146] = [
        10, 36, 48, 49, 57, 48, 97, 49, 98, 50, 45, 99, 51, 100, 52, 45, 55, 101, 53, 102, 45, 56,
        97, 57, 98, 45, 48, 99, 49, 100, 50, 101, 51, 102, 52, 97, 53, 98, 18, 11, 8, 128, 226,
        207, 170, 6, 16, 149, 154, 239, 58, 26, 36, 48, 49, 57, 48, 97, 49, 98, 50, 45, 99, 51,
        100, 52, 45, 55, 101, 53, 102, 45, 56, 97, 57, 98, 45, 48, 99, 49, 100, 50, 101, 51, 102,
        52, 97, 53, 100, 34, 7, 77, 111, 110, 115, 116, 101, 114, 42, 36, 48, 49, 57, 48, 97, 49,
        98, 50, 45, 99, 51, 100, 52, 45, 55, 101, 53, 102, 45, 56, 97, 57, 98, 45, 48, 99, 49, 100,
        50, 101, 51, 102, 52, 97, 53, 101, 48, 74, 58, 6, 8, 240, 147, 207, 170, 6,
    ];

    fn build_saved_at() -> DateTime<Utc> {
        DateTime::from_timestamp(1_700_000_000, 123_456_789).unwrap()
    }

    #[test]
    fn encode_event_entity_changed_reads_and_writes_stored_outbox_bytes() {
        let encoded_event = ProtoEventEncoder.encode_event(
            EVENT_ID,
            build_saved_at(),
            &OutboxEvent::EntityChanged {
                entity_type: EntityType::Episode,
                catalogue_change: CatalogueChange::Updated,
                entity_id: ENTITY_ID,
                version: 7,
                anime_id: Some(ANIME_ID),
            },
        );

        assert_eq!(encoded_event.subject, "episode.updated");
        assert_eq!(encoded_event.payload, STORED_CATALOGUE_EVENT);
        assert_eq!(
            CatalogueEvent::decode(STORED_CATALOGUE_EVENT.as_slice()).unwrap(),
            CatalogueEvent {
                event_id: EVENT_ID.to_string(),
                saved_at: Some(to_proto_timestamp(build_saved_at())),
                entity_id: ENTITY_ID.to_string(),
                version: 7,
                anime_id: Some(ANIME_ID.to_string()),
            }
        );
    }

    #[test]
    fn encode_event_entity_changed_uses_subject_of_every_entity_type_and_change() {
        let mut subjects = Vec::new();
        for entity_type in EntityType::ALL {
            for catalogue_change in CatalogueChange::ALL {
                let encoded_event = ProtoEventEncoder.encode_event(
                    EVENT_ID,
                    build_saved_at(),
                    &OutboxEvent::EntityChanged {
                        entity_type,
                        catalogue_change,
                        entity_id: ENTITY_ID,
                        version: 1,
                        anime_id: None,
                    },
                );
                let catalogue_event =
                    CatalogueEvent::decode(encoded_event.payload.as_slice()).unwrap();
                assert_eq!(catalogue_event.anime_id, None);
                subjects.push(encoded_event.subject);
            }
        }

        assert_eq!(
            subjects,
            [
                "anime.created",
                "anime.updated",
                "anime.deleted",
                "character.created",
                "character.updated",
                "character.deleted",
                "episode.created",
                "episode.updated",
                "episode.deleted",
            ]
        );
    }

    #[test]
    fn encode_event_anime_status_changed_reads_and_writes_stored_outbox_bytes() {
        let encoded_event = ProtoEventEncoder.encode_event(
            EVENT_ID,
            build_saved_at(),
            &OutboxEvent::AnimeStatusChanged {
                anime_id: ANIME_ID,
                version: 7,
                anime_title: "Monster",
                previous_status: AnimeStatus::Ongoing,
                current_status: AnimeStatus::Finished,
            },
        );

        assert_eq!(encoded_event.subject, "notification.anime.status.changed");
        let mut notification =
            AnimeStatusChangedNotification::decode(encoded_event.payload.as_slice()).unwrap();
        assert_eq!(notification.event_id, EVENT_ID.to_string());
        assert_eq!(notification.anime_id, ANIME_ID.to_string());
        assert_eq!(notification.previous_status(), ProtoAnimeStatus::Ongoing);
        assert_eq!(notification.current_status(), ProtoAnimeStatus::Finished);

        "e".clone_into(&mut notification.event_id);
        "a".clone_into(&mut notification.anime_id);
        assert_eq!(
            notification.encode_to_vec(),
            STORED_STATUS_CHANGED_NOTIFICATION
        );
        assert_eq!(
            AnimeStatusChangedNotification::decode(STORED_STATUS_CHANGED_NOTIFICATION.as_slice())
                .unwrap(),
            notification
        );
    }

    #[test]
    fn encode_event_episode_aired_reads_and_writes_stored_outbox_bytes() {
        let aired_at = DateTime::from_timestamp(1_699_990_000, 0).unwrap();
        let encoded_event = ProtoEventEncoder.encode_event(
            EVENT_ID,
            build_saved_at(),
            &OutboxEvent::EpisodeAired {
                episode_id: EPISODE_ID,
                version: 7,
                anime_id: ANIME_ID,
                anime_title: "Monster",
                episode_number: 74,
                aired_at,
            },
        );

        assert_eq!(encoded_event.subject, "notification.episode.aired");
        assert_eq!(encoded_event.payload, STORED_EPISODE_AIRED_NOTIFICATION);
        assert_eq!(
            EpisodeAiredNotification::decode(STORED_EPISODE_AIRED_NOTIFICATION.as_slice()).unwrap(),
            EpisodeAiredNotification {
                event_id: EVENT_ID.to_string(),
                saved_at: Some(to_proto_timestamp(build_saved_at())),
                anime_id: ANIME_ID.to_string(),
                anime_title: "Monster".to_owned(),
                episode_id: EPISODE_ID.to_string(),
                episode_number: 74,
                aired_at: Some(to_proto_timestamp(aired_at)),
            }
        );
    }
}
