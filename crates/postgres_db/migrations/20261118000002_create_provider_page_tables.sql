-- Provider page storage and approval queue tables.

-- One row per provider page, keyed by its page key.
CREATE TABLE provider_page (
  provider        text NOT NULL REFERENCES provider(value),
  entity_type       text NOT NULL REFERENCES entity_type(value),
  address         text NOT NULL,
  fetched_at      timestamptz,
  is_dead         boolean NOT NULL DEFAULT false,
  missing_since   timestamptz,
  missing_last_at timestamptz,
  missing_answers int NOT NULL DEFAULT 0 CHECK (missing_answers >= 0),
  responses_hash  text,
  fetch_failed_at timestamptz,
  fetch_failures  int NOT NULL DEFAULT 0 CHECK (fetch_failures >= 0),
  -- The page's URL and the title its provider gives it. The entity holding the page writes
  -- both from its merge; a save that only names the page fills each while it is empty.
  source          text,
  title           text,
  PRIMARY KEY (provider, entity_type, address),
  CHECK ((fetched_at IS NULL) = (responses_hash IS NULL))
);

-- Every response that makes up a page, stored compressed at rest.
CREATE TABLE provider_page_response (
  provider     text NOT NULL,
  entity_type    text NOT NULL,
  address      text NOT NULL,
  request_name text NOT NULL,
  content_type text NOT NULL,
  body         bytea NOT NULL,
  PRIMARY KEY (provider, entity_type, address, request_name),
  FOREIGN KEY (provider, entity_type, address)
    REFERENCES provider_page(provider, entity_type, address) ON DELETE CASCADE
);

-- Store pre-compressed bodies out of line without TOAST re-compressing them.
ALTER TABLE provider_page_response ALTER COLUMN body SET STORAGE EXTERNAL;

-- Shared approval queue for dead-page reviews and future approval workflows.
CREATE TABLE approval_request (
  id               bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  kind             text NOT NULL REFERENCES approval_kind(value),
  -- Empty for a dead_page request, whose page is in dead_page_review.
  proposal_message text,
  proposal         bytea,
  status           text NOT NULL DEFAULT 'open' REFERENCES approval_status(value),
  created_by       text NOT NULL,
  created_at       timestamptz NOT NULL DEFAULT now(),
  decided_by       text,
  decided_at       timestamptz,
  decision_message text,
  decision         bytea,
  UNIQUE (id, kind),
  -- The target of dead_page_review, which copies the status.
  CONSTRAINT approval_request_id_kind_status_key UNIQUE (id, kind, status),
  CONSTRAINT approval_request_proposal_check CHECK (
    (kind = 'dead_page') = (proposal IS NULL)
    AND (proposal IS NULL) = (proposal_message IS NULL)
  )
);

CREATE INDEX approval_request_open_idx
  ON approval_request(created_at)
  WHERE status = 'open';

-- Which page a dead_page request is about. approval_status is a copy of the request's status,
-- which the foreign key keeps equal, so the unique index can allow one open review per page.
CREATE TABLE dead_page_review (
  approval_request_id bigint PRIMARY KEY,
  approval_kind       text NOT NULL DEFAULT 'dead_page' CHECK (approval_kind = 'dead_page'),
  approval_status     text NOT NULL,
  provider            text NOT NULL,
  entity_type         text NOT NULL,
  address             text NOT NULL,
  CONSTRAINT dead_page_review_approval_fkey
    FOREIGN KEY (approval_request_id, approval_kind, approval_status)
    REFERENCES approval_request(id, kind, status) ON UPDATE CASCADE ON DELETE CASCADE,
  CONSTRAINT dead_page_review_page_fkey
    FOREIGN KEY (provider, entity_type, address)
    REFERENCES provider_page(provider, entity_type, address) ON DELETE RESTRICT
);

CREATE UNIQUE INDEX dead_page_review_open_page_key
  ON dead_page_review(provider, entity_type, address)
  WHERE approval_status = 'open';

-- Every review of a page, open or decided.
CREATE INDEX dead_page_review_page_idx
  ON dead_page_review(provider, entity_type, address);

-- Refuses to delete a page while an approval request, open or decided, is about it, and names the
-- requests to delete first. The foreign key refuses it too, but its message does not say what to do.
CREATE FUNCTION refuse_reviewed_page_delete() RETURNS trigger
LANGUAGE plpgsql AS $$
DECLARE
  request_ids text;
BEGIN
  SELECT string_agg(approval_request_id::text, ', ' ORDER BY approval_request_id)
  INTO request_ids
  FROM dead_page_review
  WHERE provider = OLD.provider AND entity_type = OLD.entity_type AND address = OLD.address;

  IF request_ids IS NOT NULL THEN
    RAISE EXCEPTION USING
      ERRCODE = 'restrict_violation',
      MESSAGE = format(
        'cannot delete provider page %s:%s:%s while approval requests are about it: %s',
        OLD.provider, OLD.entity_type, OLD.address, request_ids
      ),
      HINT = 'Delete these rows of approval_request first, then the page.',
      TABLE = 'dead_page_review',
      CONSTRAINT = 'dead_page_review_page_fkey';
  END IF;
  RETURN OLD;
END;
$$;

CREATE TRIGGER provider_page_refuse_reviewed_delete
  BEFORE DELETE ON provider_page
  FOR EACH ROW EXECUTE FUNCTION refuse_reviewed_page_delete();
