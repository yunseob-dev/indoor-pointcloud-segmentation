from dataclasses import FrozenInstanceError

import pytest

from pcseg.contracts.classes import (
    S3DIS_SCHEMA,
    SCHEMA_REGISTRY,
    ClassSchema,
    get_schema,
)

_UNKNOWN_COLOR = "#000000"


def test_s3dis_schema_has_13_classes():
    assert len(S3DIS_SCHEMA) == 13
    assert S3DIS_SCHEMA.name(0) == "ceiling"
    assert S3DIS_SCHEMA.name(12) == "clutter"


def test_out_of_range_label_does_not_raise():
    # 시각화가 이상 데이터에서 죽는 것보다, 그 라벨이 화면에 보이는 편이 낫다.
    assert S3DIS_SCHEMA.name(99) == "UNKNOWN(99)"
    assert S3DIS_SCHEMA.color(99) == "#000000"


def test_every_class_has_a_distinct_color():
    for schema in (S3DIS_SCHEMA,):
        assert len(schema.colors) == len(schema.names)
        assert len(set(schema.colors)) == len(schema.colors)
        # 범위 밖 라벨이 검정으로 나오는 것이 진단 신호가 되려면, 정상 클래스 중
        # 누구도 검정을 쓰면 안 된다.
        assert _UNKNOWN_COLOR not in schema.colors


def test_registry_keys():
    assert SCHEMA_REGISTRY["s3dis"] is S3DIS_SCHEMA


def test_get_schema_returns_registered_schema():
    assert get_schema("s3dis") is S3DIS_SCHEMA


def test_get_schema_unknown_key_lists_valid_keys():
    # 오타에서 맨 KeyError만 나오면 config 어디가 틀렸는지 알 수 없다.
    with pytest.raises(ValueError) as exc:
        get_schema("S3DIS")
    assert "s3dis" in str(exc.value)


def test_schema_is_frozen():
    with pytest.raises(FrozenInstanceError):
        ClassSchema("x", ("a",), ("#000000",)).key = "y"


def test_length_mismatch_raises():
    # names/colors 길이가 어긋난 스키마는 시각화에서 조용히 색을 잃는다 — 생성 시 막는다.
    with pytest.raises(ValueError):
        ClassSchema("x", ("a", "b"), ("#000000",))
