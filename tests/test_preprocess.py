import numpy as np
import pytest

from ssl3dct import preprocess as pp


def test_resample_gives_isotropic_1mm_shape():
    # 100 x 100 x 40 voxels of 0.7 x 0.7 x 2.5 mm -> 70 x 70 x 100 mm
    vol = np.zeros((100, 100, 40), dtype=np.int16)
    out = pp.resample(vol, (0.7, 0.7, 2.5))
    assert out.shape == (70, 70, 100)


def test_map_coords_follows_a_bright_spot_through_resampling():
    vol = np.zeros((60, 60, 20), dtype=np.float32)
    spot = np.array([30, 15, 8])
    vol[tuple(spot)] = 1000.0
    out = pp.resample(vol, (0.5, 0.5, 2.0))
    mapped = pp.map_coords(spot, vol.shape, out.shape)
    brightest = np.array(np.unravel_index(out.argmax(), out.shape))
    assert np.all(np.abs(brightest - mapped) <= 1)


def test_hu_window_clips_and_scales():
    out = pp.hu_to_uint8([-3000, -1000, -300, 400, 3000])
    assert out.dtype == np.uint8
    assert out[0] == out[1] == 0      # below the window -> black
    assert out[3] == out[4] == 255    # above the window -> white
    assert 0 < out[2] < 255


def test_patch_has_fixed_size_and_is_centred():
    vol = np.zeros((100, 100, 100), dtype=np.uint8)
    vol[50, 40, 30] = 200
    patch = pp.extract_patch(vol, (50, 40, 30), size=64)
    assert patch.shape == (64, 64, 64)
    assert patch[32, 32, 32] == 200


def test_patch_at_the_border_is_padded_with_air():
    vol = np.full((80, 80, 80), 100, dtype=np.uint8)
    patch = pp.extract_patch(vol, (0, 0, 0), size=64)
    assert patch.shape == (64, 64, 64)
    assert patch[0, 0, 0] == 0          # outside the volume
    assert patch[40, 40, 40] == 100     # inside the volume


def test_random_crops_skip_empty_air():
    rng = np.random.default_rng(0)
    vol = np.zeros((128, 128, 128), dtype=np.uint8)   # all air
    assert len(pp.random_crops(vol, 5, rng)) == 0
    vol[:, :, :] = 120                                 # all tissue
    crops = pp.random_crops(vol, 5, rng)
    assert crops.shape == (5, 64, 64, 64)


@pytest.mark.parametrize("ratings, label", [
    ([1, 2, 2], 0),
    ([4, 5, 4, 3], 1),
    ([3, 3, 2, 4], None),   # median 3: radiologists unsure -> excluded
    ([], None),
])
def test_malignancy_label(ratings, label):
    assert pp.malignancy_label(ratings) == label


def test_split_is_by_patient_complete_and_reproducible():
    ids = [f"LIDC-IDRI-{i:04d}" for i in range(100)]
    split = pp.split_patients(ids + ids[:10], seed=1)   # duplicates must not matter
    assert set(split) == set(ids)
    counts = {s: list(split.values()).count(s) for s in ("train", "val", "test")}
    assert counts == {"train": 70, "val": 15, "test": 15}
    assert split == pp.split_patients(ids, seed=1)
