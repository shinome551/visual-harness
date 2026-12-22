"""Model Profile の座標変換: モデルごとの座標系を元画像ピクセルへ正しく戻せるか。"""

import pytest

from vharness.vlm.profiles import BUILTIN, from_pixel_bbox, ModelProfile, ResizeRule, load_profiles, qwen_smart_resize, target_size, to_pixel_bbox, to_pixel_point

ORIG = (5184, 3888)


def test_qwen_resize_is_multiple_of_28_within_budget():
    p = BUILTIN["qwen2.5-vl"]
    w, h = target_size(p, *ORIG)
    assert w % 28 == 0 and h % 28 == 0
    assert w * h <= p.resize.max_pixels
    assert abs(w / h - ORIG[0] / ORIG[1]) < 0.05  # アスペクト比を保つ


def test_qwen_resize_upscales_tiny_image():
    w, h = qwen_smart_resize(20, 20, 28, 56 * 56, 1280 * 28 * 28)
    assert w * h >= 56 * 56 and w % 28 == 0


def test_abs_resized_inverts_exactly():
    """Qwen2.5-VL: リサイズ後画像のピクセル座標 → 元画像座標（縦横で倍率が異なる）。"""
    p = BUILTIN["qwen2.5-vl"]
    sent = target_size(p, *ORIG)
    sx, sy = ORIG[0] / sent[0], ORIG[1] / sent[1]
    true = [1000.0, 500.0, 3000.0, 2500.0]
    raw = [true[0] / sx, true[1] / sy, true[2] / sx, true[3] / sy]
    assert to_pixel_bbox(p, raw, sent, ORIG) == pytest.approx(true)


def test_gemma_yxyx_norm1000():
    p = BUILTIN["gemma4"]
    # 実機の応答: box_2d=[197, 97, 997, 834] は x=97..834, y=197..997
    assert to_pixel_bbox(p, [197, 97, 997, 834], (1280, 960), ORIG) == pytest.approx(
        [97 * 5.184, 197 * 3.888, 834 * 5.184, 997 * 3.888]
    )
    assert to_pixel_point(p, [500, 250], (1280, 960), ORIG) == pytest.approx([250 * 5.184, 500 * 3.888])


def test_qwen3_xyxy_norm1000_independent_of_sent_size():
    p = BUILTIN["qwen3-vl"]
    a = to_pixel_bbox(p, [100, 200, 300, 400], (1000, 750), ORIG)
    b = to_pixel_bbox(p, [100, 200, 300, 400], (640, 480), ORIG)
    assert a == b == pytest.approx([518.4, 777.6, 1555.2, 1555.2])


def test_norm1_and_swapped_corners_and_clamp():
    p = ModelProfile(name="n1", coord_format="norm1")
    # 角が逆順でも正規化し、範囲外は画像内に収める
    assert to_pixel_bbox(p, [0.5, 0.5, -0.1, 0.2], (10, 10), (100, 200)) == pytest.approx([0, 40, 50, 100])


@pytest.mark.parametrize("raw", [[1, 2, 3], ["a", 0, 1, 1], [10, 10, 10, 10], None])
def test_invalid_bbox_rejected(raw):
    assert to_pixel_bbox(BUILTIN["qwen3-vl"], raw, (1000, 1000), ORIG) is None


def test_point_outside_image_rejected():
    assert to_pixel_point(BUILTIN["qwen3-vl"], [1200, 10], (1000, 1000), ORIG) is None


def test_profile_yaml_extends_builtin(tmp_path):
    f = tmp_path / "p.yaml"
    f.write_text("profiles:\n  - name: my-gemma\n    extends: gemma4\n    json_mode: true\n    resize: {mode: max_side, max_side: 896}\n")
    p = load_profiles(f)["my-gemma"]
    assert (p.coord_format, p.bbox_order, p.json_mode, p.resize.max_side) == ("norm1000", "yxyx", True, 896)
    assert target_size(p, *ORIG) == (896, 672)
    assert isinstance(p.resize, ResizeRule)


@pytest.mark.parametrize("name", sorted(BUILTIN))
def test_few_shot_answer_roundtrip(name):
    """L3 の例示: 元画像 bbox → モデル座標 → 元画像 bbox が丸め誤差内で戻る。"""
    p = BUILTIN[name]
    sent = target_size(p, *ORIG)
    box = [123.0, 456.0, 3210.0, 3001.0]
    tol = max(ORIG[0] / sent[0], 5.184)  # モデル座標 1 単位ぶん
    assert to_pixel_bbox(p, from_pixel_bbox(p, box, sent, ORIG), sent, ORIG) == pytest.approx(box, abs=tol)
