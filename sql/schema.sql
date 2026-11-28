-- Serving database for amazon-recsys (PostgreSQL 16).
-- Recommendations are precomputed offline (scripts/export_serving.py) and the API
-- only reads them, so a request is a single indexed lookup.

CREATE EXTENSION IF NOT EXISTS vector;            -- pgvector (image pgvector/pgvector:pg16)

CREATE TABLE IF NOT EXISTS model_versions (
    version      TEXT PRIMARY KEY,                 -- e.g. v3
    model        TEXT NOT NULL,                    -- als, recent_popular, ranker, ...
    params       JSONB NOT NULL DEFAULT '{}',
    metrics      JSONB NOT NULL DEFAULT '{}',      -- test metrics copied from results/eval_*.json
    trained_on   TEXT NOT NULL,                    -- e.g. "timestamp split, train+valid"
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    is_active    BOOLEAN NOT NULL DEFAULT FALSE
);
-- at most one active version
CREATE UNIQUE INDEX IF NOT EXISTS one_active_version ON model_versions (is_active) WHERE is_active;

CREATE TABLE IF NOT EXISTS items (
    item_id        TEXT PRIMARY KEY,               -- Amazon parent_asin
    title          TEXT NOT NULL DEFAULT '',
    main_category  TEXT,
    platform       TEXT,                           -- second-level category, e.g. "PlayStation 4"
    price          NUMERIC(10, 2),
    image_url      TEXT,                           -- main product image on Amazon's CDN
    kind           TEXT,                           -- game, console, accessory, other (recsys.data_amazon.item_kind)
    rating         REAL,                           -- Amazon star rating, 2023 snapshot: display only, never a model feature
    rating_count   INTEGER,
    system         TEXT,                           -- platform filter, e.g. "Nintendo Switch", "Xbox 360"
    system_older   BOOLEAN NOT NULL DEFAULT FALSE,
    search         TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', coalesce(title, ''))) STORED
);
ALTER TABLE items ADD COLUMN IF NOT EXISTS image_url TEXT;   -- databases created before the column existed
ALTER TABLE items ADD COLUMN IF NOT EXISTS kind TEXT;
ALTER TABLE items ADD COLUMN IF NOT EXISTS rating REAL;
ALTER TABLE items ADD COLUMN IF NOT EXISTS rating_count INTEGER;
ALTER TABLE items ADD COLUMN IF NOT EXISTS system TEXT;
ALTER TABLE items ADD COLUMN IF NOT EXISTS system_older BOOLEAN NOT NULL DEFAULT FALSE;
CREATE INDEX IF NOT EXISTS items_search_idx ON items USING GIN (search);

CREATE TABLE IF NOT EXISTS recommendations (
    model_version  TEXT NOT NULL REFERENCES model_versions (version) ON DELETE CASCADE,
    user_id        TEXT NOT NULL,
    rank           SMALLINT NOT NULL CHECK (rank >= 1),
    item_id        TEXT NOT NULL REFERENCES items (item_id),
    score          REAL,
    PRIMARY KEY (model_version, user_id, rank)      -- the lookup the API does
);

CREATE TABLE IF NOT EXISTS item_neighbors (
    model_version  TEXT NOT NULL REFERENCES model_versions (version) ON DELETE CASCADE,
    item_id        TEXT NOT NULL REFERENCES items (item_id),
    rank           SMALLINT NOT NULL CHECK (rank >= 1),
    neighbor_id    TEXT NOT NULL REFERENCES items (item_id),
    score          REAL,
    PRIMARY KEY (model_version, item_id, rank)
);

-- fallback list for users the model has never seen (cold start)
CREATE TABLE IF NOT EXISTS fallback (
    model_version  TEXT NOT NULL REFERENCES model_versions (version) ON DELETE CASCADE,
    rank           SMALLINT NOT NULL CHECK (rank >= 1),
    item_id        TEXT NOT NULL REFERENCES items (item_id),
    PRIMARY KEY (model_version, rank)
);

-- accounts and wishlists (written by the API; not touched by model reloads)
CREATE TABLE IF NOT EXISTS users (
    id             BIGSERIAL PRIMARY KEY,
    email          TEXT NOT NULL UNIQUE,            -- stored lower-case
    password_hash  TEXT NOT NULL,                   -- scrypt, see serving/auth.py
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS wishlist (
    user_id   BIGINT NOT NULL REFERENCES users (id) ON DELETE CASCADE,
    item_id   TEXT NOT NULL REFERENCES items (item_id),
    added_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (user_id, item_id)
);

-- title embeddings for semantic search (scripts/embed_items.py); independent of model versions
CREATE TABLE IF NOT EXISTS item_embeddings (
    item_id    TEXT PRIMARY KEY REFERENCES items (item_id),
    model      TEXT NOT NULL,                       -- e.g. BAAI/bge-small-en-v1.5
    embedding  VECTOR(384) NOT NULL
);
-- approximate nearest neighbours on cosine distance
CREATE INDEX IF NOT EXISTS item_embeddings_hnsw ON item_embeddings USING hnsw (embedding vector_cosine_ops);

-- what the site shows as "trending", per product group (game / hardware). The same recency
-- popularity as the fallback list, filtered by kind; the fallback list itself (evaluated) is unchanged.
CREATE TABLE IF NOT EXISTS trending (
    model_version  TEXT NOT NULL REFERENCES model_versions (version) ON DELETE CASCADE,
    kind           TEXT NOT NULL,                   -- game | hardware (console + accessory)
    rank           SMALLINT NOT NULL CHECK (rank >= 1),
    item_id        TEXT NOT NULL REFERENCES items (item_id),
    PRIMARY KEY (model_version, kind, rank)
);

-- product page: metadata details and review statistics of the served data (scripts/update_items.py)
CREATE TABLE IF NOT EXISTS item_details (
    item_id       TEXT PRIMARY KEY REFERENCES items (item_id),
    description   TEXT,
    features      JSONB NOT NULL DEFAULT '[]',
    release_date  DATE,
    date_source   TEXT,                             -- release | first_available (first listed on Amazon)
    rated         TEXT,                             -- ESRB, e.g. Teen
    publisher     TEXT,
    manufacturer  TEXT
);
CREATE TABLE IF NOT EXISTS item_stats (
    item_id       TEXT PRIMARY KEY REFERENCES items (item_id),
    reviews       INTEGER NOT NULL,
    mean_rating   REAL,
    first_review  DATE,
    last_review   DATE,
    recent_reviews INTEGER NOT NULL DEFAULT 0       -- reviews in the last 180 days of the data (browse order)
);
ALTER TABLE item_stats ADD COLUMN IF NOT EXISTS recent_reviews INTEGER NOT NULL DEFAULT 0;
