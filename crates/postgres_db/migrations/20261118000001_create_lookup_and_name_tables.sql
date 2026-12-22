-- Lookup tables seeded from canonical enums and storage design, plus shared name tables.

-- Enums of the canonical models
CREATE TABLE anime_type (value text PRIMARY KEY);
INSERT INTO anime_type VALUES
  ('CM'), ('MOVIE'), ('MUSIC'), ('ONA'), ('OTHER'), ('OVA'), ('PV'),
  ('SPECIAL'), ('TV'), ('TV SHORT'), ('TV SPECIAL'), ('UNKNOWN');

CREATE TABLE anime_status (value text PRIMARY KEY);
INSERT INTO anime_status VALUES
  ('CANCELLED'), ('FINISHED'), ('ONGOING'), ('UNKNOWN'), ('UPCOMING');

CREATE TABLE anime_rating (value text PRIMARY KEY);
INSERT INTO anime_rating VALUES
  ('G - All Ages'), ('PG - Children'), ('PG-13 - Teens 13 or older'),
  ('R - 17+ (violence & profanity)'), ('R+ - Mild Nudity'), ('Rx - Hentai'), ('UNKNOWN');

CREATE TABLE anime_season (value text PRIMARY KEY);
INSERT INTO anime_season VALUES ('SPRING'), ('SUMMER'), ('FALL'), ('WINTER');

-- Shared by anime.source_material and source_material.type
CREATE TABLE source_material_type (value text PRIMARY KEY);
INSERT INTO source_material_type VALUES
  ('BOOK'), ('CARD GAME'), ('DOUJINSHI'), ('4-KOMA'), ('GAME'), ('LIGHT NOVEL'),
  ('MANGA'), ('MANHUA'), ('MANHWA'), ('MIXED MEDIA'), ('MUSIC'), ('NOVEL'),
  ('ONE SHOT'), ('ORIGINAL'), ('OTHER'), ('PICTURE BOOK'), ('RADIO'), ('UNKNOWN'),
  ('VISUAL NOVEL'), ('WEB MANGA'), ('WEB NOVEL'), ('WEBTOON'), ('FAIRY TALE'),
  ('SHORT STORY'), ('COMIC'), ('LIVE ACTION'), ('ILLUSTRATION'), ('WESTERN MEDIA');

-- rank orders the roles from strongest to weakest, so a character listed twice for one work
-- or source material shows its strongest role.
CREATE TABLE character_role (
  value  text PRIMARY KEY,
  rank   smallint NOT NULL UNIQUE CHECK (rank > 0)
);
INSERT INTO character_role (value, rank) VALUES
  ('MAIN', 1), ('SUPPORTING', 2), ('BACKGROUND', 3), ('UNKNOWN', 4);

CREATE TABLE company_role (value text PRIMARY KEY);
INSERT INTO company_role VALUES ('STUDIO'), ('PRODUCER'), ('LICENSOR'), ('UNKNOWN');

-- Values use underscores, exactly as AnimeRelationType defines them
CREATE TABLE anime_relation_type (value text PRIMARY KEY);
INSERT INTO anime_relation_type VALUES
  ('ADAPTATION'), ('ALTERNATIVE_VERSION'), ('ALTERNATIVE_SETTING'), ('CHARACTER'),
  ('CROSSOVER'), ('FULL_STORY'), ('OTHER'), ('PARENT_STORY'), ('PREQUEL'),
  ('SAME_FRANCHISE'), ('SAME_SETTING'), ('SEQUEL'), ('SIDE_STORY'), ('SPIN_OFF'), ('SUMMARY');

CREATE TABLE source_material_relation_type (value text PRIMARY KEY);
INSERT INTO source_material_relation_type VALUES
  ('ADAPTATION'), ('SOURCE'), ('ALTERNATIVE'), ('SPIN_OFF'), ('CHARACTER'),
  ('SEQUEL'), ('PREQUEL'), ('PARENT_STORY'), ('SIDE_STORY'), ('OTHER');

CREATE TABLE entity_type (value text PRIMARY KEY);
INSERT INTO entity_type VALUES ('anime'), ('character'), ('episode');

-- Values of the storage design
CREATE TABLE provider (value text PRIMARY KEY);
INSERT INTO provider VALUES
  ('mal'), ('anilist'), ('kitsu'), ('anidb'), ('anime_planet'), ('anisearch'),
  ('animeschedule'), ('syoboi'),
  ('ann'), ('livechart'), ('simkl'),
  ('animecountdown');

CREATE TABLE anime_image_type (value text PRIMARY KEY);
INSERT INTO anime_image_type VALUES ('cover'), ('poster'), ('banner');

CREATE TABLE approval_kind (value text PRIMARY KEY);
INSERT INTO approval_kind VALUES
  ('review_case'), ('risky_change'), ('suggested_edit'), ('dead_page'),
  ('character_match'), ('link_check'),
  ('ai_draft'), ('proposed_atmosphere'), ('proposed_mood');

CREATE TABLE approval_status (value text PRIMARY KEY);
INSERT INTO approval_status VALUES ('open'), ('approved'), ('rejected');

CREATE TABLE graph_node_type (value text PRIMARY KEY);
INSERT INTO graph_node_type VALUES
  ('anime'), ('character'), ('source_material'), ('company'), ('person');

-- Every edge graph_edge may hold: an edge type with the node types it joins, one row per
-- direction. Work relations join two works and take their reverse type from the inversion map
-- in anime_relation_type.rs; a company's role is the edge type both ways.
CREATE TABLE graph_edge_shape (
  edge_type       text NOT NULL,
  from_node_type  text NOT NULL REFERENCES graph_node_type(value),
  to_node_type    text NOT NULL REFERENCES graph_node_type(value),
  PRIMARY KEY (edge_type, from_node_type, to_node_type)
);
INSERT INTO graph_edge_shape VALUES
  ('ADAPTATION', 'anime', 'anime'), ('ALTERNATIVE_SETTING', 'anime', 'anime'),
  ('ALTERNATIVE_VERSION', 'anime', 'anime'), ('CHARACTER', 'anime', 'anime'),
  ('CROSSOVER', 'anime', 'anime'), ('FULL_STORY', 'anime', 'anime'), ('OTHER', 'anime', 'anime'),
  ('PARENT_STORY', 'anime', 'anime'), ('PREQUEL', 'anime', 'anime'),
  ('SAME_FRANCHISE', 'anime', 'anime'), ('SAME_SETTING', 'anime', 'anime'),
  ('SEQUEL', 'anime', 'anime'), ('SIDE_STORY', 'anime', 'anime'), ('SPIN_OFF', 'anime', 'anime'),
  ('SUMMARY', 'anime', 'anime'),
  ('FEATURES', 'anime', 'character'), ('APPEARS_IN', 'character', 'anime'),
  ('STUDIO', 'anime', 'company'), ('STUDIO', 'company', 'anime'),
  ('PRODUCER', 'anime', 'company'), ('PRODUCER', 'company', 'anime'),
  ('LICENSOR', 'anime', 'company'), ('LICENSOR', 'company', 'anime'),
  ('UNKNOWN', 'anime', 'company'), ('UNKNOWN', 'company', 'anime'),
  ('ADAPTED_FROM', 'anime', 'source_material'), ('WAS_ADAPTED_TO', 'source_material', 'anime');

-- Genres, tags, demographics, content warnings and traits: one row per word. The
-- Enrichment Service gives every spelling of a word one key and ranks the spelling it kept
-- (the most trusted provider first, a lowercase spelling after every capitalized one). A
-- save adds a word the first time it appears and replaces its label only with a spelling
-- of a lower rank, so every entity shows one spelling. Entities link to the key.
CREATE TABLE genre (
  key            text PRIMARY KEY CHECK (key <> ''),
  name           text NOT NULL CHECK (name <> ''),
  provider_rank  smallint NOT NULL CHECK (provider_rank > 0)
);

CREATE TABLE tag (
  key            text PRIMARY KEY CHECK (key <> ''),
  name           text NOT NULL CHECK (name <> ''),
  provider_rank  smallint NOT NULL CHECK (provider_rank > 0)
);

CREATE TABLE demographic (
  key            text PRIMARY KEY CHECK (key <> ''),
  name           text NOT NULL CHECK (name <> ''),
  provider_rank  smallint NOT NULL CHECK (provider_rank > 0)
);

CREATE TABLE content_warning (
  key            text PRIMARY KEY CHECK (key <> ''),
  name           text NOT NULL CHECK (name <> ''),
  provider_rank  smallint NOT NULL CHECK (provider_rank > 0)
);

CREATE TABLE trait (
  key            text PRIMARY KEY CHECK (key <> ''),
  name           text NOT NULL CHECK (name <> ''),
  provider_rank  smallint NOT NULL CHECK (provider_rank > 0)
);

-- Feel term lists for atmosphere and mood. Unlike the names above, a row is never added by a save.
-- Terms come from an approved proposed_atmosphere or proposed_mood item, or from the exported list.
CREATE TABLE atmosphere (name text PRIMARY KEY);
CREATE TABLE mood (name text PRIMARY KEY);

-- Which feel a proposed term is for.
CREATE TABLE feel_type (value text PRIMARY KEY);
INSERT INTO feel_type VALUES ('atmosphere'), ('mood');

-- Language and country codes. The canonical model standardizes every code before it
-- is saved, so a column only checks the code's shape; a display name is read from the
-- code, never stored. NOT NULL belongs on each column, not on the domain.
--
-- A BCP 47 language tag in canonical form (RFC 5646 sections 2.1 and 4.5): a language,
-- then an optional script, region, variants, extensions and private use, in canonical
-- case and without extended language subtags, or a private-use tag alone.
-- Examples: ja, zh-Hant, pt-BR, es-419, ja-Latn, und, x-jat.
CREATE DOMAIN language_code AS text CHECK (
  VALUE ~ '^(?:[a-z]{2,3}(?:-[A-Z][a-z]{3})?(?:-(?:[A-Z]{2}|[0-9]{3}))?(?:-(?:[a-z0-9]{5,8}|[0-9][a-z0-9]{3}))*(?:-[0-9a-wy-z](?:-[a-z0-9]{2,8})+)*(?:-x(?:-[a-z0-9]{1,8})+)?|x(?:-[a-z0-9]{1,8})+)$'
);

-- An ISO 3166-1 alpha-2 country code in upper case, such as JP.
CREATE DOMAIN country_code AS text CHECK (VALUE ~ '^[A-Z]{2}$');
