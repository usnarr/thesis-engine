-- The schema of a store of version 1, as the first code with step 1 made it. Never edit it.
CREATE TABLE schema_version (version INTEGER NOT NULL CHECK (version >= 0));
INSERT INTO schema_version VALUES (1);
CREATE TABLE runs (
    run_id VARCHAR PRIMARY KEY,
    kind VARCHAR NOT NULL,
    thesis_id VARCHAR,
    status VARCHAR NOT NULL,
    started_at TIMESTAMP NOT NULL,
    finished_at TIMESTAMP,
    trace_id VARCHAR,
    error VARCHAR
);
CREATE TABLE llm_calls (
    call_id VARCHAR PRIMARY KEY,
    run_id VARCHAR,
    role VARCHAR NOT NULL,
    model VARCHAR NOT NULL,
    prompt_version VARCHAR NOT NULL,
    tokens_in INTEGER NOT NULL,
    tokens_out INTEGER NOT NULL,
    tokens_cached INTEGER NOT NULL,
    cost_usd DOUBLE NOT NULL,
    cache_hit BOOLEAN NOT NULL,
    duration_ms INTEGER NOT NULL,
    trace_id VARCHAR NOT NULL,
    span_id VARCHAR NOT NULL,
    created_at TIMESTAMP NOT NULL
);
CREATE TABLE eval_results (
    eval VARCHAR NOT NULL,
    role VARCHAR NOT NULL,
    model VARCHAR NOT NULL,
    prompt_version VARCHAR NOT NULL,
    dataset_version VARCHAR NOT NULL,
    git_commit VARCHAR NOT NULL,
    score DOUBLE NOT NULL,
    n INTEGER NOT NULL,
    metrics JSON NOT NULL,
    created_at TIMESTAMP NOT NULL
);
CREATE TABLE companies (
    ticker VARCHAR PRIMARY KEY,
    cik VARCHAR NOT NULL,
    name VARCHAR NOT NULL,
    aliases JSON NOT NULL,
    sic VARCHAR,
    sector VARCHAR,
    fiscal_year_end VARCHAR,
    in_universe BOOLEAN NOT NULL
);
CREATE TABLE loads (
    source VARCHAR NOT NULL,
    "key" VARCHAR NOT NULL,
    loaded_at TIMESTAMP NOT NULL,
    rows_total INTEGER NOT NULL,
    dropped JSON NOT NULL,
    PRIMARY KEY (source, "key")
);
CREATE TABLE sectors (
    sector VARCHAR PRIMARY KEY,
    etf VARCHAR NOT NULL
);
CREATE TABLE facts (
    fact_id VARCHAR PRIMARY KEY,
    cik VARCHAR NOT NULL,
    metric VARCHAR NOT NULL,
    tag VARCHAR NOT NULL,
    entry_rank INTEGER NOT NULL,
    "value" DOUBLE NOT NULL,
    unit VARCHAR NOT NULL,
    period_start DATE,
    period_end DATE NOT NULL,
    fiscal_year INTEGER,
    fiscal_period VARCHAR,
    form VARCHAR NOT NULL,
    known_at DATE NOT NULL,
    accession VARCHAR NOT NULL
);
CREATE TABLE outbound (
    called_at TIMESTAMP NOT NULL,
    source VARCHAR NOT NULL,
    host VARCHAR NOT NULL,
    path VARCHAR NOT NULL,
    status INTEGER NOT NULL,
    size BIGINT NOT NULL,
    cache_hit BOOLEAN NOT NULL
);
CREATE TABLE macro (
    name VARCHAR NOT NULL,
    series_id VARCHAR NOT NULL,
    "date" DATE NOT NULL,
    "value" DOUBLE NOT NULL,
    known_at DATE NOT NULL,
    PRIMARY KEY (name, "date")
);
CREATE TABLE prices (
    ticker VARCHAR NOT NULL,
    "date" DATE NOT NULL,
    open DOUBLE NOT NULL,
    high DOUBLE NOT NULL,
    low DOUBLE NOT NULL,
    close DOUBLE NOT NULL,
    adj_close DOUBLE NOT NULL,
    volume BIGINT NOT NULL,
    PRIMARY KEY (ticker, "date")
);
CREATE TABLE splits (
    ticker VARCHAR NOT NULL,
    "date" DATE NOT NULL,
    ratio DOUBLE NOT NULL,
    PRIMARY KEY (ticker, "date")
);
CREATE TABLE documents (
    doc_id VARCHAR PRIMARY KEY,
    ticker VARCHAR NOT NULL,
    doc_type VARCHAR NOT NULL,
    title VARCHAR NOT NULL,
    url VARCHAR,
    period_end DATE,
    known_at DATE NOT NULL,
    private BOOLEAN NOT NULL,
    sha256 VARCHAR NOT NULL,
    chars INTEGER NOT NULL,
    fetched_at TIMESTAMP NOT NULL
);
CREATE INDEX documents_ticker_known_at ON documents (ticker, known_at);
CREATE TABLE passages (
    passage_id VARCHAR PRIMARY KEY,
    ticker VARCHAR NOT NULL,
    doc_id VARCHAR NOT NULL,
    doc_type VARCHAR NOT NULL,
    section VARCHAR NOT NULL,
    seq INTEGER NOT NULL,
    text VARCHAR NOT NULL,
    "offset" INTEGER NOT NULL,
    is_table BOOLEAN NOT NULL,
    known_at DATE NOT NULL,
    private BOOLEAN NOT NULL
);
CREATE INDEX passages_doc_id_seq ON passages (doc_id, seq);
CREATE INDEX passages_ticker_known_at ON passages (ticker, known_at);
CREATE TABLE passage_vectors (
    passage_id VARCHAR NOT NULL,
    model VARCHAR NOT NULL,
    vector FLOAT[] NOT NULL,
    created_at TIMESTAMP NOT NULL,
    PRIMARY KEY (passage_id, model)
);
CREATE TABLE notes (
    note_id VARCHAR PRIMARY KEY,
    ticker VARCHAR NOT NULL,
    kind VARCHAR NOT NULL,
    metric VARCHAR,
    direction VARCHAR,
    "value" DOUBLE,
    value_high DOUBLE,
    value_text VARCHAR,
    scale VARCHAR NOT NULL,
    unit VARCHAR NOT NULL,
    fiscal_year INTEGER,
    fiscal_period VARCHAR,
    year_in_quote BOOLEAN NOT NULL,
    label VARCHAR,
    quote VARCHAR NOT NULL,
    quote_start INTEGER NOT NULL,
    quote_end INTEGER NOT NULL,
    passage_id VARCHAR NOT NULL,
    doc_id VARCHAR NOT NULL,
    known_at DATE NOT NULL,
    private BOOLEAN NOT NULL,
    verified BOOLEAN NOT NULL CHECK (verified),
    fact_id VARCHAR,
    fact_value DOUBLE,
    mismatch BOOLEAN NOT NULL,
    superseded BOOLEAN NOT NULL,
    model VARCHAR NOT NULL,
    prompt_version VARCHAR NOT NULL,
    created_at TIMESTAMP NOT NULL
);
CREATE INDEX notes_ticker_kind_known_at ON notes (ticker, kind, known_at);
CREATE INDEX notes_passage_id ON notes (passage_id);
CREATE TABLE note_drops (
    drop_id VARCHAR PRIMARY KEY,
    passage_id VARCHAR NOT NULL,
    doc_id VARCHAR NOT NULL,
    ticker VARCHAR NOT NULL,
    reason VARCHAR NOT NULL,
    draft JSON,
    model VARCHAR NOT NULL,
    prompt_version VARCHAR NOT NULL,
    run_id VARCHAR,
    created_at TIMESTAMP NOT NULL
);
CREATE INDEX note_drops_ticker_reason ON note_drops (ticker, reason);
CREATE TABLE extract_log (
    passage_id VARCHAR NOT NULL,
    prompt VARCHAR NOT NULL,
    model VARCHAR NOT NULL,
    prompt_version VARCHAR NOT NULL,
    drafts INTEGER NOT NULL,
    kept INTEGER NOT NULL,
    dropped INTEGER NOT NULL,
    run_id VARCHAR,
    created_at TIMESTAMP NOT NULL,
    PRIMARY KEY (passage_id, prompt, model, prompt_version)
);
CREATE TABLE digest_results (
    run_id VARCHAR PRIMARY KEY,
    ticker VARCHAR NOT NULL,
    skipped JSON NOT NULL,
    mismatches INTEGER NOT NULL,
    documents INTEGER NOT NULL
);
