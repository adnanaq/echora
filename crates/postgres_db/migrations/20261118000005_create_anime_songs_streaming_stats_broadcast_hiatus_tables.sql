-- ECHO-101: Opening and ending themes, trailers, external sources, streaming, statistics, broadcast, and hiatus history.

-- Which list of a work a song belongs to: Anime.opening_themes or Anime.ending_themes.
CREATE TABLE theme_song_kind (value text PRIMARY KEY);
INSERT INTO theme_song_kind VALUES ('opening'), ('ending');

-- Anime.opening_themes and Anime.ending_themes, one row per song. A song is its title and
-- artist within its list, since the merge sorts each list by them and a list index would shift
-- every later song when one is added. Its episode ranges are one int4multirange value, which
-- keeps the ranges sorted and apart, and an open end is an unbounded range.
CREATE TABLE anime_theme_song (
  anime_id   uuid NOT NULL REFERENCES anime(id) ON DELETE CASCADE,
  song_kind  text NOT NULL REFERENCES theme_song_kind(value),
  title      text NOT NULL,
  artist     text,
  episodes   int4multirange NOT NULL DEFAULT '{}',
  CONSTRAINT anime_theme_song_key UNIQUE NULLS NOT DISTINCT (anime_id, song_kind, title, artist),
  CHECK (isempty(episodes) OR (NOT lower_inf(episodes) AND lower(episodes) >= 0))
);

-- One row per trailer video, shared by every work that lists it.
CREATE TABLE trailer (
  source            text PRIMARY KEY,
  title             text,
  thumbnail_source  text
);

CREATE TABLE anime_trailer (
  anime_id  uuid NOT NULL REFERENCES anime(id) ON DELETE CASCADE,
  source    text NOT NULL REFERENCES trailer(source),
  PRIMARY KEY (anime_id, source)
);

CREATE INDEX anime_trailer_source_idx ON anime_trailer(source, anime_id);

-- One row per external URL, links and streaming pages alike. Its platform and
-- language describe the URL, whichever work lists it.
CREATE TABLE external_source (
  source    text PRIMARY KEY,
  platform  text NOT NULL,
  language  language_code
);

-- Anime.external_sources; the label is the provider's own name for the link, per work.
CREATE TABLE anime_external_source (
  anime_id  uuid NOT NULL REFERENCES anime(id) ON DELETE CASCADE,
  source    text NOT NULL REFERENCES external_source(source),
  label     text,
  PRIMARY KEY (anime_id, source)
);

CREATE INDEX anime_external_source_source_idx ON anime_external_source(source, anime_id);

-- Anime.streaming_sources; the platform is read from external_source.
CREATE TABLE anime_streaming_source (
  id                   bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  anime_id             uuid NOT NULL REFERENCES anime(id) ON DELETE CASCADE,
  source               text NOT NULL REFERENCES external_source(source),
  region               text,
  is_free              boolean,
  is_premium_required  boolean,
  has_dub              boolean,
  CONSTRAINT anime_streaming_source_region_key UNIQUE NULLS NOT DISTINCT (anime_id, source, region)
);

CREATE INDEX anime_streaming_source_source_idx ON anime_streaming_source(source);

-- StreamingEntry.subtitle_languages. Constraints are named, since the generated
-- names pass PostgreSQL's 63-byte limit.
CREATE TABLE anime_streaming_source_subtitle_language (
  streaming_source_id  bigint CONSTRAINT anime_streaming_subtitle_source_not_null NOT NULL,
  language             language_code NOT NULL,
  CONSTRAINT anime_streaming_subtitle_pkey PRIMARY KEY (streaming_source_id, language),
  CONSTRAINT anime_streaming_subtitle_source_fkey FOREIGN KEY (streaming_source_id)
    REFERENCES anime_streaming_source(id) ON DELETE CASCADE
);

CREATE TABLE anime_statistics (
  anime_id    uuid NOT NULL REFERENCES anime(id) ON DELETE CASCADE,
  provider    text NOT NULL REFERENCES provider(value),
  score       numeric(4,2) CHECK (score BETWEEN 0 AND 10),
  scored_by   int CHECK (scored_by >= 0),
  members     int CHECK (members >= 0),
  favorites   int CHECK (favorites >= 0),
  rank        int CHECK (rank > 0),
  popularity  int CHECK (popularity > 0),
  PRIMARY KEY (anime_id, provider)
);

-- How each provider's numbers moved over time, one row per fetch that changed them. Keyed by the
-- provider's page, so the history stays with the page when it moves to another work.
CREATE TABLE provider_page_statistics_history (
  provider     text NOT NULL,
  entity_type  text NOT NULL,
  address      text NOT NULL,
  fetched_at   timestamptz NOT NULL,
  score        numeric(4,2),
  scored_by    int,
  members      int,
  favorites    int,
  rank         int,
  popularity   int,
  PRIMARY KEY (provider, entity_type, address, fetched_at)
);

-- Statistics.contextual_ranks. A provider can give one context for a year and again for a
-- season of it, such as AniList's "highest rated" for 2011 and for Fall 2011, so a ranking is
-- the context together with its format, year and season. Any of those three can be absent,
-- which a primary key cannot hold, so a unique constraint with NULLS NOT DISTINCT is the key.
CREATE TABLE anime_statistics_contextual_rank (
  anime_id     uuid NOT NULL,
  provider     text NOT NULL,
  context      text NOT NULL,
  rank         int NOT NULL CHECK (rank > 0),
  is_all_time  boolean,
  format       text,
  season       text REFERENCES anime_season(value),
  year         smallint CHECK (year >= 1900),
  CONSTRAINT anime_statistics_contextual_rank_ranking_key
    UNIQUE NULLS NOT DISTINCT (anime_id, provider, context, format, year, season),
  FOREIGN KEY (anime_id, provider)
    REFERENCES anime_statistics(anime_id, provider) ON DELETE CASCADE
);

CREATE TABLE anime_broadcast (
  anime_id             uuid PRIMARY KEY REFERENCES anime(id) ON DELETE CASCADE,
  weekday              smallint CHECK (weekday BETWEEN 1 AND 7),
  timezone             text,
  jp_time              time,
  sub_time             time,
  dub_time             time,
  sub_delay_days       int,
  dub_delay_days       int,
  premiere_jp          timestamptz,
  premiere_sub         timestamptz,
  premiere_dub         timestamptz,
  next_episode_at      timestamptz,
  next_episode_number  int CHECK (next_episode_number >= 0)
);

-- Episode tracking finds works whose next episode airs soon.
CREATE INDEX anime_broadcast_next_episode_idx
  ON anime_broadcast(next_episode_at)
  WHERE next_episode_at IS NOT NULL;

-- One row per hiatus of a work, told apart by its start date. hiatus_until is the end date the
-- provider gave. ended_at is when a save found the hiatus removed or replaced by another one, and
-- it is empty while this is the work's current hiatus.
CREATE TABLE anime_hiatus (
  id            bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  anime_id      uuid NOT NULL REFERENCES anime(id) ON DELETE CASCADE,
  reason        text,
  hiatus_from   date,
  hiatus_until  date,
  recorded_at   timestamptz NOT NULL DEFAULT now(),
  ended_at      timestamptz,
  CONSTRAINT anime_hiatus_start_key UNIQUE NULLS NOT DISTINCT (anime_id, hiatus_from)
);

-- A work has at most one current hiatus.
CREATE UNIQUE INDEX anime_hiatus_current_key ON anime_hiatus(anime_id) WHERE ended_at IS NULL;
