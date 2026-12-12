"""An image-to-scene case must not tell the agent what to repair.

The agent sees the case id (start level path, case.json, harness folders) and every
actor's object name, label and tags. So the ids are opaque, and an injected actor looks
like the pack's own actors.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import pytest
import yaml

from dataset_builder import catalog
from dataset_builder import fingerprint as fp
from dataset_builder import recipe as rc

REPO = Path(__file__).resolve().parents[1]
I2S = [case for case in catalog.load_cases() if case.setting.startswith("image-to-scene/")]
OPAQUE = re.compile(r"i2s_\d{3}")
ORIGIN_TAG = "simcodearena.actor_origin=source"
GIVE_AWAY = re.compile(r"corrupt|extra|inject|mirror|duplicate|^sb_|atomic|i2s_", re.I)


def test_there_are_image_to_scene_cases():
    assert len(I2S) == 75


@pytest.mark.parametrize("case", I2S, ids=lambda c: c.case_id)
def test_every_place_names_the_same_opaque_id(case):
    assert OPAQUE.fullmatch(case.case_id)
    assert case.directory.name == case.case_id
    task = yaml.safe_load(case.task_text)
    assert task["id"] == case.case_id
    assert case.recipe["case_id"] == case.case_id
    assert case.cameras["case_id"] == case.case_id
    label = json.loads((case.directory / "task.label.json").read_text(encoding="utf-8"))
    assert label["gt_id"] == case.case_id
    start = f"/Game/Code4SceneInputs/{case.case_id}/Input"
    assert task["inputs"]["init_map"] == case.recipe["input_map"] == start


def test_the_id_map_covers_every_case_once():
    with open(REPO / "benchmark" / "i2s-id-map.csv", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert sorted(row["id"] for row in rows) == sorted(case.case_id for case in I2S)
    assert len({row["previous_id"] for row in rows}) == len(rows)
    settings = {case.case_id: case.setting for case in I2S}
    assert all(settings[row["id"]] == row["setting"] for row in rows)
    for row in rows:   # an old id must not survive anywhere in a case's files
        directory = next(case.directory for case in I2S if case.case_id == row["id"])
        for path in directory.iterdir():
            if path.is_file():
                assert row["previous_id"] not in path.read_text(encoding="utf-8"), path


SPAWNS = [(case, op) for case in I2S for op in case.recipe["operations"] if op["op"] == "spawn_actor"]


def test_there_are_injected_actors():
    assert len(SPAWNS) == 23


@pytest.mark.parametrize("case,op", SPAWNS, ids=lambda x: getattr(x, "case_id", ""))
def test_an_injected_actor_looks_like_the_packs_own_actors(case, op):
    assert op["identity_tag"] is True
    assert op["stable_id"].startswith("sca_source_")
    assert ORIGIN_TAG in op["tags"]
    assert not any(t.lower().startswith(rc.STABLE_ID_TAG_PREFIX) for t in op["tags"])
    for text in (op["label"], op["object_name"]):
        assert not GIVE_AWAY.search(text), text


@pytest.mark.parametrize("case", I2S, ids=lambda c: c.case_id)
def test_the_expected_input_is_consistent_with_its_gt(case):
    gt = fp.load_expected(catalog.load_expected_gt(case.recipe["scene_id"]))
    delta = catalog.load_input_delta(case)
    full = fp.expand_delta(gt, delta)   # raises when the declared root does not follow
    for op in case.recipe["operations"]:
        if op["op"] == "spawn_actor":
            assert op["stable_id"] in delta["changed_or_added"]
            assert op["stable_id"] not in gt["actors"]
            assert op["stable_id"] in full["actors"]


def test_apply_offline_uses_explicit_tags_and_reads_the_benchmark_ones():
    template = {"stable_actor_id": "sca_source_a", "name": "SM_Chair_3", "label": "SM_Chair3",
                "class": "/Script/Engine.StaticMeshActor", "actor_path": "/Game/G.G:PersistentLevel.SM_Chair_3",
                "component_asset_paths": ["/Game/P/SM_Chair.SM_Chair"], "component_material_slots": [],
                "actor_tags": ["Seat", "simcodearena.stable_actor_id=sca_source_a", ORIGIN_TAG],
                "actor_origin": "source", "properties": {},
                "transform": {"location_cm": [0.0, 0.0, 0.0], "rotation_deg": [0.0, 0.0, 0.0],
                              "scale": [1.0, 1.0, 1.0]}}
    gt = {"map_path": "/Game/G", "actors": [template]}
    op = {"op": "spawn_actor", "stable_id": "sca_source_b", "identity_tag": True, "object_name": "SM_Chair_7",
          "label": "SM_Chair7", "from": {"static_mesh": "/Game/P/SM_Chair.SM_Chair"},
          "location_cm": [100.0, 0.0, 0.0], "rotation_deg": [0.0, 0.0, 0.0], "scale": [1.0, 1.0, 1.0],
          "expect": {"like": "sca_source_a"}}
    recipe = {"schema_version": rc.RECIPE_SCHEMA, "case_id": "i2s_000", "scene_id": "s",
              "ground_truth_map": "/Game/G", "input_map": "/Game/I", "operations": [op]}

    def spawned(spawn_op):
        recipe["operations"] = [spawn_op]
        actors = rc.apply_offline(gt, recipe)["actors"]
        return next(a for a in actors if a["stable_actor_id"] == "sca_source_b")

    # default: the template's tags without its benchmark tags, so no origin
    plain = spawned(op)
    assert plain["actor_tags"] == ["Seat", "simcodearena.stable_actor_id=sca_source_b"]
    assert plain["actor_origin"] is None
    # explicit tags replace them, and the origin tag sets actor_origin as the exporter does
    tagged = spawned({**op, "tags": ["Seat", ORIGIN_TAG]})
    assert tagged["actor_tags"] == ["Seat", ORIGIN_TAG, "simcodearena.stable_actor_id=sca_source_b"]
    assert tagged["actor_origin"] == "source"
    assert tagged["actor_role"] is None and tagged["logical_object_id"] is None
