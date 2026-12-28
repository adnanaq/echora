-- ECHO-100: Work names, classification, themes, and images tables.

CREATE TABLE anime_title (
  anime_id  uuid NOT NULL REFERENCES anime(id) ON DELETE CASCADE,
  language  language_code NOT NULL,
  title     text NOT NULL,
  PRIMARY KEY (anime_id, language)
);

CREATE TABLE anime_synonym (
  anime_id  uuid NOT NULL REFERENCES anime(id) ON DELETE CASCADE,
  synonym   text NOT NULL,
  PRIMARY KEY (anime_id, synonym)
);

CREATE TABLE anime_genre (
  anime_id   uuid NOT NULL REFERENCES anime(id) ON DELETE CASCADE,
  genre_key  text NOT NULL REFERENCES genre(key),
  PRIMARY KEY (anime_id, genre_key)
);

-- Works by genre
CREATE INDEX anime_genre_genre_key_idx ON anime_genre(genre_key, anime_id);

-- Anime.atmosphere and Anime.mood, feel terms.
CREATE TABLE anime_atmosphere (
  anime_id    uuid NOT NULL REFERENCES anime(id) ON DELETE CASCADE,
  atmosphere  text NOT NULL REFERENCES atmosphere(name),
  PRIMARY KEY (anime_id, atmosphere)
);

CREATE TABLE anime_mood (
  anime_id  uuid NOT NULL REFERENCES anime(id) ON DELETE CASCADE,
  mood      text NOT NULL REFERENCES mood(name),
  PRIMARY KEY (anime_id, mood)
);

-- Works by atmosphere or mood, for filters.
CREATE INDEX anime_atmosphere_atmosphere_idx ON anime_atmosphere(atmosphere, anime_id);
CREATE INDEX anime_mood_mood_idx ON anime_mood(mood, anime_id);

-- A term a run proposed for a work's atmosphere or mood, normalized, waiting for the feel pass.
-- Deleted once the pass matches it to a feel term or skips it as a rejected idea, or its group is approved or rejected.
CREATE TABLE anime_feel_proposal (
  anime_id       uuid NOT NULL REFERENCES anime(id) ON DELETE CASCADE,
  feel_type      text NOT NULL REFERENCES feel_type(value),
  proposed_term  text NOT NULL,
  proposed_at    timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (anime_id, feel_type, proposed_term)
);

-- The works that proposed a term, when its group joins the list.
CREATE INDEX anime_feel_proposal_proposed_term_idx
  ON anime_feel_proposal(feel_type, proposed_term);

-- Which approval item a proposed term went to review in, so the feel pass skips it while the item is
-- open and skips close matches to it once rejected.
CREATE TABLE feel_proposed_term_review (
  feel_type            text NOT NULL REFERENCES feel_type(value),
  proposed_term        text NOT NULL,
  approval_request_id  bigint NOT NULL REFERENCES approval_request(id) ON DELETE CASCADE,
  PRIMARY KEY (feel_type, proposed_term)
);

CREATE INDEX feel_proposed_term_review_approval_idx
  ON feel_proposed_term_review(approval_request_id);

CREATE TABLE anime_tag (
  anime_id  uuid NOT NULL REFERENCES anime(id) ON DELETE CASCADE,
  tag_key   text NOT NULL REFERENCES tag(key),
  PRIMARY KEY (anime_id, tag_key)
);

-- Works by tag
CREATE INDEX anime_tag_tag_key_idx ON anime_tag(tag_key, anime_id);

CREATE TABLE anime_demographic (
  anime_id         uuid NOT NULL REFERENCES anime(id) ON DELETE CASCADE,
  demographic_key  text NOT NULL REFERENCES demographic(key),
  PRIMARY KEY (anime_id, demographic_key)
);

-- Works by demographic
CREATE INDEX anime_demographic_demographic_key_idx
  ON anime_demographic(demographic_key, anime_id);

CREATE TABLE anime_content_warning (
  anime_id             uuid NOT NULL REFERENCES anime(id) ON DELETE CASCADE,
  content_warning_key  text NOT NULL REFERENCES content_warning(key),
  PRIMARY KEY (anime_id, content_warning_key)
);

-- Works by content warning
CREATE INDEX anime_content_warning_content_warning_key_idx
  ON anime_content_warning(content_warning_key, anime_id);

-- One row per theme, shared by every work that has it, like genre: the key every spelling
-- shares, and the name and rank of the best-ranked spelling. The description describes the
-- theme, not the work.
CREATE TABLE theme (
  key            text PRIMARY KEY CHECK (key <> ''),
  name           text NOT NULL CHECK (name <> ''),
  provider_rank  smallint NOT NULL CHECK (provider_rank > 0),
  description    text
);

CREATE TABLE anime_theme (
  anime_id   uuid NOT NULL REFERENCES anime(id) ON DELETE CASCADE,
  theme_key  text NOT NULL REFERENCES theme(key),
  PRIMARY KEY (anime_id, theme_key)
);

-- Works by theme
CREATE INDEX anime_theme_theme_key_idx ON anime_theme(theme_key, anime_id);

-- position orders the images of one type, the best provider's first, counted from 1.
CREATE TABLE anime_image (
  anime_id    uuid NOT NULL REFERENCES anime(id) ON DELETE CASCADE,
  image_type  text NOT NULL REFERENCES anime_image_type(value),
  source      text NOT NULL,
  position    smallint NOT NULL CHECK (position > 0),
  PRIMARY KEY (anime_id, image_type, source)
);
