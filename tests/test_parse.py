"""VLM 応答パーサ: 実際に起こる崩れた出力から検出を取り出せるか。"""

import pytest

from vharness.vlm.parse import parse_detections


def test_code_fence_with_box_2d():
    # gemma4:e4b の実応答
    text = '```json\n[\n  {"box_2d": [127, 48, 437, 414], "label": "horse"},\n  {"box_2d": [187, 667, 637, 1000], "label": "Horse"}\n]\n```'
    d = parse_detections(text)
    assert [x["bbox"] for x in d] == [[127, 48, 437, 414], [187, 667, 637, 1000]]
    assert [x["label"] for x in d] == ["horse", "horse"]


def test_prose_around_json_and_trailing_comma():
    text = 'Sure! Here are the detections:\n[{"label": "dog", "bbox_2d": [1,2,3,4], "occluded": "yes"},]\nHope this helps.'
    d = parse_detections(text)
    assert d == [{"label": "dog", "bbox": [1, 2, 3, 4], "point": None, "occluded": True, "note": None}]


def test_truncated_array_keeps_complete_objects():
    """max_tokens で途中終了した応答。"""
    text = '```json\n[{"label":"horse","bbox_2d":[1,2,3,4]},{"label":"horse","bbox_2d":[5,6,7,8]},{"label":"hor'
    d = parse_detections(text)
    assert [x["bbox"] for x in d] == [[1, 2, 3, 4], [5, 6, 7, 8]]


def test_json_mode_wrapper_and_point():
    text = '{"objects": [{"label": "horse", "bbox": [1,2,3,4], "point_2d": [2, 3], "note": "foal"}]}'
    d = parse_detections(text)
    assert d[0]["point"] == [2, 3] and d[0]["note"] == "foal"


def test_class_keyed_dict():
    d = parse_detections('{"horse": [[1,2,3,4],[5,6,7,8]]}')
    assert len(d) == 2 and d[1]["label"] == "horse"


def test_malformed_items_skipped():
    text = '[{"label":"horse","bbox_2d":[1,2,3]}, "junk", {"label":"horse","bbox_2d":[[1,2,3,4]]}]'
    assert [x["bbox"] for x in parse_detections(text)] == [[1, 2, 3, 4]]


def test_braces_inside_strings_do_not_confuse_repair():
    text = '[{"label":"horse","note":"a } b ]","bbox_2d":[1,2,3,4]},{"label":"x'
    assert len(parse_detections(text)) == 1


def test_empty_list_and_garbage():
    assert parse_detections("```json\n[]\n```") == []
    with pytest.raises(ValueError):
        parse_detections("I cannot see any horses.")
