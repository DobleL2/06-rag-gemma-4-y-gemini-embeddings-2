"""Tests deterministas de la ingesta (sin red)."""

from __future__ import annotations

from rag_multimodal import ingest


def test_step_text_prioritizes_text_raw(sample_guide):
    s1 = sample_guide["Steps"][0]
    assert ingest.step_text(s1).startswith("Grab the white plastic tab")


def test_step_text_falls_back_to_lines(sample_guide):
    s2 = sample_guide["Steps"][1]  # Text_raw vacío
    assert ingest.step_text(s2) == "Remove the two Phillips screws near the hinge."


def test_step_parts_annotation(sample_guide):
    assert ingest.step_parts(sample_guide["Steps"][0]) == ["battery"]
    assert ingest.step_parts(sample_guide["Steps"][1]) == []


def test_iter_guides_filters_by_ancestors(sample_jsonl):
    mac = list(ingest.iter_guides(sample_jsonl, category="Mac"))
    assert len(mac) == 1 and mac[0]["Guidid"] == 816
    phone = list(ingest.iter_guides(sample_jsonl, category="Phone"))
    assert len(phone) == 1 and phone[0]["Guidid"] == 999


def test_iter_guides_limit(sample_jsonl):
    # categoría amplia presente en ambas para forzar 2 candidatas -> limit recorta
    out = list(ingest.iter_guides(sample_jsonl, category="Root", limit=1))
    assert len(out) == 1


def test_build_records_one_per_step_no_download(sample_guide):
    recs = ingest.build_records([sample_guide], download_images=False)
    assert len(recs) == 2  # un registro por paso
    assert recs[0]["id"] == "816-1"
    assert recs[0]["text"].startswith("Grab the white plastic tab")
    assert recs[0]["tools"] == ["spudger", "phillips 00 screwdriver"]
    # Paso 2 no tiene imagen -> image None
    assert recs[1]["image"] is None
    # Sin descarga, el paso 1 (con URL) tampoco deja archivo -> image None pero url sí
    assert recs[0]["image_url"] == "http://img/one.standard"


def test_write_and_load_roundtrip(tmp_path, sample_guide):
    recs = ingest.build_records([sample_guide], download_images=False)
    path = tmp_path / "records.jsonl"
    ingest.write_records(recs, path)
    loaded = ingest.load_records(path)
    assert loaded == recs
