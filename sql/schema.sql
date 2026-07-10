-- =============================================================================
-- Vendor/Product Extraction Pipeline -- SQL Server schema
-- =============================================================================
-- This file defines the tables OWNED by the extraction pipeline. It does NOT
-- create the existing master vendor/product table -- that table already
-- exists in your environment. Its name and column names are mapped in ONE
-- place in code: MASTER_TABLE / MASTER_COLS in pipeline/db.py (🔴 PLUGIN).
--
-- Wherever this file needs to reference "the master table" it uses the
-- placeholder name [dbo].[vendor_master] with placeholder column names
-- matching the default MASTER_COLS mapping in pipeline/db.py. If you rename
-- columns here, update MASTER_COLS to match (or vice versa).
--
-- Run this script once, as a one-time setup, in the target SQL Server
-- database/schema (see PIPELINE_SCHEMA in config.py -- 🔴 PLUGIN (1)).
-- =============================================================================

IF NOT EXISTS (SELECT 1 FROM sys.schemas WHERE name = 'vendor_extraction')
    EXEC('CREATE SCHEMA vendor_extraction');
GO

-- -----------------------------------------------------------------------------
-- pipeline_run: one row per nightly (or ad hoc) pipeline execution.
-- Every write from every other table carries this run's id, so a run can be
-- audited or (in principle) rolled back as a unit, and re-runs are idempotent
-- keyed on (pipeline_run_id, call_id).
-- -----------------------------------------------------------------------------
CREATE TABLE vendor_extraction.pipeline_run (
    pipeline_run_id     UNIQUEIDENTIFIER NOT NULL DEFAULT NEWID() PRIMARY KEY,
    started_at          DATETIME2        NOT NULL DEFAULT SYSUTCDATETIME(),
    completed_at        DATETIME2        NULL,
    status              VARCHAR(20)      NOT NULL DEFAULT 'running'
                             CHECK (status IN ('running','completed','failed','partial')),
    calls_loaded        INT              NOT NULL DEFAULT 0,
    calls_extracted     INT              NOT NULL DEFAULT 0,
    calls_flagged_oversize INT           NOT NULL DEFAULT 0,
    entities_extracted  INT              NOT NULL DEFAULT 0,
    entities_resolved_t1 INT             NOT NULL DEFAULT 0,
    entities_resolved_t2 INT             NOT NULL DEFAULT 0,
    entities_resolved_t3 INT             NOT NULL DEFAULT 0,
    entities_resolved_tavily INT         NOT NULL DEFAULT 0,
    entities_queued_review INT           NOT NULL DEFAULT 0,
    batch_job_id        VARCHAR(200)     NULL,
    notes               NVARCHAR(MAX)    NULL
);
GO

-- -----------------------------------------------------------------------------
-- master_entity_alias: alternate names that resolve to a master table row.
-- Seeded once from existing master data (see README plugin table item 8),
-- then grown continuously: every Tier-1/2/3/Tavily acceptance that matched
-- via a name other than the master row's canonical name registers that name
-- here so the next occurrence hits Tier 1.
-- -----------------------------------------------------------------------------
CREATE TABLE vendor_extraction.master_entity_alias (
    alias_id            BIGINT IDENTITY(1,1) PRIMARY KEY,
    master_entity_id    BIGINT           NOT NULL,  -- FK to master table PK; see MASTER_COLS['id']
    alias               NVARCHAR(400)    NOT NULL,
    alias_normalized    NVARCHAR(400)    NOT NULL,  -- lowercased, legal-suffix-stripped, punctuation-stripped
    source              VARCHAR(30)      NOT NULL   -- 'seed' | 'tier1' | 'tier2' | 'tier3' | 'tavily' | 'reviewer'
                             CHECK (source IN ('seed','tier1','tier2','tier3','tavily','reviewer')),
    created_at          DATETIME2        NOT NULL DEFAULT SYSUTCDATETIME(),
    CONSTRAINT UQ_master_entity_alias UNIQUE (master_entity_id, alias_normalized)
);
CREATE INDEX IX_master_entity_alias_normalized
    ON vendor_extraction.master_entity_alias (alias_normalized);
GO

-- -----------------------------------------------------------------------------
-- rejection_list: known ASR garbage / previously-rejected candidate names.
-- Checked before spending a Tavily call on a name the pipeline (or a human
-- reviewer, via the Streamlit "Reject" action) has already ruled out.
-- -----------------------------------------------------------------------------
CREATE TABLE vendor_extraction.rejection_list (
    rejection_id        BIGINT IDENTITY(1,1) PRIMARY KEY,
    name_normalized      NVARCHAR(400)   NOT NULL UNIQUE,
    original_name        NVARCHAR(400)   NOT NULL,
    reason               NVARCHAR(1000)  NULL,
    rejected_by          NVARCHAR(200)   NULL,       -- reviewer identity, or 'pipeline'
    rejected_at          DATETIME2       NOT NULL DEFAULT SYSUTCDATETIME()
);
GO

-- -----------------------------------------------------------------------------
-- correction_log: every ASR-correction decision the extraction model made,
-- one row per (call, entity) -- including decisions NOT to correct, so the
-- log can be audited for both false positives and false negatives.
-- -----------------------------------------------------------------------------
CREATE TABLE vendor_extraction.correction_log (
    correction_log_id    BIGINT IDENTITY(1,1) PRIMARY KEY,
    pipeline_run_id      UNIQUEIDENTIFIER NOT NULL REFERENCES vendor_extraction.pipeline_run(pipeline_run_id),
    call_id              NVARCHAR(100)    NOT NULL,
    surface_form         NVARCHAR(400)    NOT NULL,
    corrected_name        NVARCHAR(400)    NOT NULL,
    correction_confidence VARCHAR(10)     NOT NULL CHECK (correction_confidence IN ('none','low','medium','high')),
    correction_rationale  NVARCHAR(1000)  NOT NULL,
    created_at            DATETIME2       NOT NULL DEFAULT SYSUTCDATETIME()
);
CREATE INDEX IX_correction_log_call ON vendor_extraction.correction_log (call_id);
GO

-- -----------------------------------------------------------------------------
-- call_entity: one row per entity extracted from one call. Holds every
-- extraction-schema field plus resolution bookkeeping. entity_id is nullable
-- until/unless the entity resolves (or is provisioned) to a master row.
-- -----------------------------------------------------------------------------
CREATE TABLE vendor_extraction.call_entity (
    call_entity_id        BIGINT IDENTITY(1,1) PRIMARY KEY,
    pipeline_run_id        UNIQUEIDENTIFIER NOT NULL REFERENCES vendor_extraction.pipeline_run(pipeline_run_id),
    call_id                NVARCHAR(100)    NOT NULL,

    surface_form           NVARCHAR(400)    NOT NULL,
    corrected_name          NVARCHAR(400)    NOT NULL,
    correction_confidence   VARCHAR(10)      NOT NULL CHECK (correction_confidence IN ('none','low','medium','high')),
    correction_rationale    NVARCHAR(1000)   NOT NULL,

    entity_type             VARCHAR(10)      NOT NULL CHECK (entity_type IN ('vendor','product')),
    parent_vendor           NVARCHAR(400)    NULL,

    relevance                VARCHAR(12)     NOT NULL CHECK (relevance IN ('core','supporting','incidental')),
    relevance_rationale       NVARCHAR(1000)  NOT NULL,

    sentiment_overall          VARCHAR(10)   NOT NULL CHECK (sentiment_overall IN ('positive','negative','mixed','neutral')),
    context_summary             NVARCHAR(1000) NOT NULL,

    -- Resolution bookkeeping
    entity_id                BIGINT          NULL,      -- FK to master table PK once resolved; see MASTER_COLS['id']
    resolution_tier            VARCHAR(12)   NOT NULL DEFAULT 'unresolved'
                                    CHECK (resolution_tier IN ('t1','t2','t3','tavily_auto','review','unresolved')),
    resolution_confidence       VARCHAR(10)  NULL,       -- e.g. 'high'/'medium'/'low' or fuzzy/cosine score bucket
    resolution_key_used         NVARCHAR(400) NULL,      -- which of surface_form/corrected_name was used to resolve
    resolution_notes             NVARCHAR(1000) NULL,

    evidence_verified            BIT          NOT NULL DEFAULT 0,  -- true iff >=1 mention quote verified verbatim

    created_at                    DATETIME2   NOT NULL DEFAULT SYSUTCDATETIME()
);
CREATE INDEX IX_call_entity_call ON vendor_extraction.call_entity (call_id);
CREATE INDEX IX_call_entity_run ON vendor_extraction.call_entity (pipeline_run_id);
CREATE INDEX IX_call_entity_entity_id ON vendor_extraction.call_entity (entity_id);
CREATE INDEX IX_call_entity_resolution_tier ON vendor_extraction.call_entity (resolution_tier);
GO

-- -----------------------------------------------------------------------------
-- call_entity_mention: the 1-3 verbatim evidence quotes per call_entity.
-- -----------------------------------------------------------------------------
CREATE TABLE vendor_extraction.call_entity_mention (
    call_entity_mention_id BIGINT IDENTITY(1,1) PRIMARY KEY,
    call_entity_id          BIGINT          NOT NULL REFERENCES vendor_extraction.call_entity(call_entity_id),
    quote                     NVARCHAR(1000) NOT NULL,
    speaker                   NVARCHAR(50)   NOT NULL,
    quote_verified              BIT          NOT NULL DEFAULT 0,
    created_at                   DATETIME2   NOT NULL DEFAULT SYSUTCDATETIME()
);
CREATE INDEX IX_call_entity_mention_entity ON vendor_extraction.call_entity_mention (call_entity_id);
GO

-- -----------------------------------------------------------------------------
-- call_entity_aspect: aspect-level sentiment rows per call_entity.
-- -----------------------------------------------------------------------------
CREATE TABLE vendor_extraction.call_entity_aspect (
    call_entity_aspect_id  BIGINT IDENTITY(1,1) PRIMARY KEY,
    call_entity_id           BIGINT          NOT NULL REFERENCES vendor_extraction.call_entity(call_entity_id),
    aspect                     VARCHAR(30)   NOT NULL CHECK (aspect IN (
                                    'Evaluation & Contracting','Integration & Deployment',
                                    'Service & Support','Product Capabilities','Pricing',
                                    'Roadmap','Others')),
    polarity                   VARCHAR(10)   NOT NULL CHECK (polarity IN ('positive','negative','mixed')),
    quote                        NVARCHAR(1000) NOT NULL,
    quote_verified                 BIT       NOT NULL DEFAULT 0,
    created_at                     DATETIME2 NOT NULL DEFAULT SYSUTCDATETIME()
);
CREATE INDEX IX_call_entity_aspect_entity ON vendor_extraction.call_entity_aspect (call_entity_id);
GO

-- -----------------------------------------------------------------------------
-- review_queue: every item requiring human attention, across all four
-- reasons the Streamlit app's sidebar queues correspond to 1:1.
-- -----------------------------------------------------------------------------
CREATE TABLE vendor_extraction.review_queue (
    review_queue_id        BIGINT IDENTITY(1,1) PRIMARY KEY,
    pipeline_run_id          UNIQUEIDENTIFIER NOT NULL REFERENCES vendor_extraction.pipeline_run(pipeline_run_id),
    call_entity_id            BIGINT         NULL REFERENCES vendor_extraction.call_entity(call_entity_id),
    reason                       VARCHAR(20) NOT NULL CHECK (reason IN (
                                    'new_entity','provisional_confirm','resolution_conflict','evidence_failed')),
    evidence                       NVARCHAR(MAX) NULL,  -- JSON: candidates, quotes, Tavily results, conflict details
    status                          VARCHAR(12)  NOT NULL DEFAULT 'open'
                                        CHECK (status IN ('open','resolved','dismissed')),
    reviewer                         NVARCHAR(200) NULL,  -- 🔴 PLUGIN: populated from SSO identity header, see review_app/app.py
    action                              VARCHAR(20) NULL CHECK (action IN (
                                        'approve_new','promote_provisional','merge','reject','defer')),
    action_notes                        NVARCHAR(1000) NULL,
    created_at                            DATETIME2 NOT NULL DEFAULT SYSUTCDATETIME(),
    resolved_at                            DATETIME2 NULL
);
CREATE INDEX IX_review_queue_reason_status ON vendor_extraction.review_queue (reason, status);
GO

-- =============================================================================
-- 🔴 PLUGIN (3): existing master table -- columns this pipeline expects.
-- =============================================================================
-- The pipeline assumes your existing master vendor/product table (~10,000
-- rows) has, at minimum, an id, a canonical name, and a type column. It also
-- needs the columns below for provisional entity creation, alias/embedding
-- resolution, and audit. If your table is missing any of them, ALTER it
-- in place (adjust names/types to match your real schema, then update
-- MASTER_COLS in pipeline/db.py to match):
--
-- ALTER TABLE dbo.vendor_master ADD status NVARCHAR(20) NOT NULL
--     CONSTRAINT DF_vendor_master_status DEFAULT 'approved'
--     CONSTRAINT CK_vendor_master_status CHECK (status IN ('approved','provisional','deprecated','merged'));
--
-- ALTER TABLE dbo.vendor_master ADD embedding NVARCHAR(MAX) NULL;
--     -- JSON-encoded float array from text-embedding-3-small (1536 dims).
--     -- NULL until pipeline/embeddings.py's nightly delta job embeds it.
--
-- ALTER TABLE dbo.vendor_master ADD website NVARCHAR(500) NULL;
-- ALTER TABLE dbo.vendor_master ADD description NVARCHAR(1000) NULL;
-- ALTER TABLE dbo.vendor_master ADD created_by NVARCHAR(200) NULL;
--     -- 'pipeline:tavily_auto' | 'reviewer:<identity>' | NULL for pre-existing rows
--
-- ALTER TABLE dbo.vendor_master ADD merged_into_id BIGINT NULL;
--     -- set when status = 'merged'; points at the surviving row's id.
-- =============================================================================
