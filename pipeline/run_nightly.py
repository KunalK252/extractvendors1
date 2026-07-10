"""
Nightly batch orchestrator.

    load transcripts -> preprocess -> Batch API extraction -> validate +
    evidence verification -> three-tier resolution -> Tavily unknown-entity
    flow -> write everything to SQL Server, keyed by pipeline_run_id.

Run as: `python -m pipeline.run_nightly`
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path

import config
from pipeline import batch_extract, db, embeddings, preprocess, resolve, validate
from pipeline.verify_unknown import UnknownEntity, process_unknown_entities

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def run() -> str:
    run_dir = config.RUNS_DIR / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir.mkdir(parents=True, exist_ok=True)

    counters = {
        "calls_loaded": 0, "calls_extracted": 0, "calls_flagged_oversize": 0,
        "entities_extracted": 0, "entities_resolved_t1": 0, "entities_resolved_t2": 0,
        "entities_resolved_t3": 0, "entities_resolved_tavily": 0, "entities_queued_review": 0,
    }

    with db.get_connection() as conn:
        pipeline_run_id = db.start_pipeline_run(conn)
        logger.info("Starting pipeline run %s", pipeline_run_id)

        try:
            # 1. Nightly embedding delta (only rows with NULL embedding).
            embeddings.embed_master_delta(conn)

            # 2. Load + preprocess transcripts.
            ready_calls, oversize_calls = preprocess.prepare_all()
            counters["calls_loaded"] = len(ready_calls) + len(oversize_calls)
            counters["calls_flagged_oversize"] = len(oversize_calls)
            for call in oversize_calls:
                logger.warning(
                    "Call %s flagged oversize (%d tokens); excluded from this run, needs manual handling.",
                    call.call_id, call.token_count,
                )
            if not ready_calls:
                logger.info("No calls ready for extraction.")
                db.finish_pipeline_run(conn, pipeline_run_id, "completed", counters)
                return pipeline_run_id

            # 3. Batch extraction (gpt-4.1, Batch API, strict JSON schema).
            extraction_results = batch_extract.run_extraction_batch(ready_calls, run_dir)
            calls_by_id = {c.call_id: c for c in ready_calls}

            # 4. Build resolution context once per run (master rows, alias
            #    index, embedding matrix) -- reused across every entity.
            resolution_ctx = resolve.build_resolution_context(conn)

            unknown_entities: list[UnknownEntity] = []
            unknown_call_entity_ids: list[int] = []

            for result in extraction_results:
                call = calls_by_id.get(result.call_id)
                if call is None:
                    logger.error("Batch result for unknown call_id %s; skipping.", result.call_id)
                    continue
                if result.error is not None:
                    logger.error("Extraction failed for call %s: %s", result.call_id, result.error)
                    continue

                counters["calls_extracted"] += 1
                processed_entities, shape_errors = validate.validate_and_verify(
                    result.entities or [], call.transcript_text
                )

                for i, entity in enumerate(processed_entities):
                    if i in shape_errors:
                        logger.error(
                            "Call %s entity %d failed shape validation: %s -- skipping.",
                            call.call_id, i, shape_errors[i],
                        )
                        continue

                    counters["entities_extracted"] += 1

                    if entity["correction_confidence"] != "none":
                        db.insert_correction_log(
                            conn, pipeline_run_id, call.call_id,
                            entity["surface_form"], entity["corrected_name"],
                            entity["correction_confidence"], entity["correction_rationale"],
                        )

                    entity_resolution = resolve.resolve_entity(entity, resolution_ctx)
                    primary = entity_resolution.primary_result

                    if entity_resolution.conflict:
                        entity_fields = {
                            **entity, "entity_id": None, "resolution_tier": "review",
                            "resolution_confidence": None,
                            "resolution_key_used": entity_resolution.primary_key,
                            "resolution_notes": "resolution_conflict: surface_form and corrected_name resolved to different master entities",
                        }
                        call_entity_id = db.insert_call_entity(conn, pipeline_run_id, call.call_id, entity_fields)
                        db.insert_call_entity_mentions(conn, call_entity_id, entity["mentions"])
                        db.insert_call_entity_aspects(conn, call_entity_id, entity["sentiment_aspects"])
                        db.insert_review_queue_item(conn, pipeline_run_id, call_entity_id, "resolution_conflict", {
                            "primary_key": entity_resolution.primary_key,
                            "primary_entity_id": primary.entity_id,
                            "secondary_key": entity_resolution.secondary_key,
                            "secondary_entity_id": entity_resolution.secondary_result.entity_id
                                if entity_resolution.secondary_result else None,
                        })
                        counters["entities_queued_review"] += 1
                        _queue_evidence_failed_if_needed(conn, pipeline_run_id, call_entity_id, entity, counters)
                        continue

                    if primary.tier == "unresolved":
                        entity_fields = {
                            **entity, "entity_id": None, "resolution_tier": "review",
                            "resolution_confidence": None,
                            "resolution_key_used": entity_resolution.primary_key,
                            "resolution_notes": "pending tavily verification",
                        }
                        call_entity_id = db.insert_call_entity(conn, pipeline_run_id, call.call_id, entity_fields)
                        db.insert_call_entity_mentions(conn, call_entity_id, entity["mentions"])
                        db.insert_call_entity_aspects(conn, call_entity_id, entity["sentiment_aspects"])
                        unknown_entities.append(UnknownEntity(
                            key=entity_resolution.primary_key,
                            surface_form=entity["surface_form"],
                            corrected_name=entity["corrected_name"],
                            entity_type=entity["entity_type"],
                            parent_vendor=entity.get("parent_vendor"),
                            relevance=entity["relevance"],
                            context_summary=entity["context_summary"],
                            best_quote=entity["mentions"][0]["quote"] if entity["mentions"] else "",
                            coverage_area=call.coverage_area,
                        ))
                        unknown_call_entity_ids.append(call_entity_id)
                        _queue_evidence_failed_if_needed(conn, pipeline_run_id, call_entity_id, entity, counters)
                        continue

                    # Resolved at t1/t2/t3, no conflict.
                    entity_fields = {
                        **entity, "entity_id": primary.entity_id, "resolution_tier": primary.tier,
                        "resolution_confidence": primary.confidence,
                        "resolution_key_used": entity_resolution.primary_key,
                        "resolution_notes": primary.notes,
                    }
                    call_entity_id = db.insert_call_entity(conn, pipeline_run_id, call.call_id, entity_fields)
                    db.insert_call_entity_mentions(conn, call_entity_id, entity["mentions"])
                    db.insert_call_entity_aspects(conn, call_entity_id, entity["sentiment_aspects"])
                    counters[f"entities_resolved_{primary.tier}"] = counters.get(f"entities_resolved_{primary.tier}", 0) + 1
                    _queue_evidence_failed_if_needed(conn, pipeline_run_id, call_entity_id, entity, counters)

            # 5. Tavily flow for everything unresolved after Tiers 1-3.
            if unknown_entities:
                outcomes = process_unknown_entities(unknown_entities, conn)
                for call_entity_id, unknown, outcome in zip(unknown_call_entity_ids, unknown_entities, outcomes):
                    if outcome.action == "provisioned":
                        db.update_call_entity_resolution(
                            conn, call_entity_id, outcome.entity_id, "tavily_auto",
                            outcome.resolution_confidence, unknown.key, outcome.notes,
                        )
                        db.insert_review_queue_item(conn, pipeline_run_id, call_entity_id,
                                                     "provisional_confirm", outcome.evidence)
                        counters["entities_resolved_tavily"] += 1
                        counters["entities_queued_review"] += 1
                    elif outcome.action == "dropped" or outcome.action == "rejected_skip":
                        db.update_call_entity_resolution(
                            conn, call_entity_id, None, "unresolved", None, unknown.key, outcome.notes,
                        )
                    else:  # queued_new_entity
                        db.update_call_entity_resolution(
                            conn, call_entity_id, None, "review", None, unknown.key, outcome.notes,
                        )
                        db.insert_review_queue_item(conn, pipeline_run_id, call_entity_id,
                                                     "new_entity", outcome.evidence)
                        counters["entities_queued_review"] += 1

            db.finish_pipeline_run(conn, pipeline_run_id, "completed", counters)
            logger.info("Pipeline run %s completed: %s", pipeline_run_id, counters)

        except Exception:
            logger.exception("Pipeline run %s failed", pipeline_run_id)
            db.finish_pipeline_run(conn, pipeline_run_id, "failed", counters, notes="see logs")
            raise

    return pipeline_run_id


def _queue_evidence_failed_if_needed(conn, pipeline_run_id: str, call_entity_id: int, entity: dict, counters: dict) -> None:
    if entity.get("evidence_verified"):
        return
    db.insert_review_queue_item(conn, pipeline_run_id, call_entity_id, "evidence_failed", {
        "surface_form": entity["surface_form"],
        "corrected_name": entity["corrected_name"],
        "mentions": entity["mentions"],
    })
    counters["entities_queued_review"] += 1


if __name__ == "__main__":
    run()
