import numpy as np
import pytest

from jungfrau_utils import JFDataHandler, reverse_pixel_mask

DETECTOR_NAME = "JF18T01V03"
DATA_SHAPE = (512, 1024)
OUT_SHAPE = (2016, 124)  # (1000 + 16 gap + 1000) rows, (60 + 4 gap + 60) columns


def _index_image():
    # value = flat index in the raw module + 1; 0 marks pixels without a source
    return np.arange(1, np.prod(DATA_SHAPE) + 1, dtype=np.int64).reshape(DATA_SHAPE)


def _raw(x_quad, y_quad):
    # flat raw module index + 1 of a pixel given in quad coordinates (the quad starts at column 256)
    return y_quad * DATA_SHAPE[1] + (x_quad + 256) + 1


@pytest.fixture(name="handler", scope="function")
def _handler():
    yield JFDataHandler(DETECTOR_NAME)


def test_shape_out(handler):
    assert handler.detector_geometry.is_stripsel
    assert handler.get_shape_out(geometry=True) == OUT_SHAPE
    assert handler.get_shape_out(geometry=True, gap_pixels=False) == OUT_SHAPE
    assert handler.get_shape_out(geometry=False) == DATA_SHAPE


def test_old_version_is_unchanged():
    old = JFDataHandler("JF18T01V01")
    assert old.get_shape_out() == (1488, 165)


@pytest.mark.parametrize("parallel", [False, True])
def test_process_index_image(handler, parallel):
    res = handler.process(
        _index_image(), conversion=False, mask=False, gap_pixels=False, parallel=parallel
    )
    assert res.shape == OUT_SHAPE

    # 2 sensors x 2 halves x (240 x 250) active pixels, each raw pixel is used at most once
    used = res[res > 0]
    assert used.size == 4 * 240 * 250
    assert np.unique(used).size == used.size

    # 16 gap rows between the halves, 4 gap columns between the sensors
    assert not res[1000:1016, :].any()
    assert not res[:, 60:64].any()

    # left sensor, bottom half: four consecutive pixel columns are four strixel rows
    assert res[0, 0] == _raw(8, 5)
    assert res[1, 0] == _raw(9, 5)
    assert res[2, 0] == _raw(10, 5)
    assert res[3, 0] == _raw(11, 5)
    assert res[4, 0] == _raw(8, 6)
    assert res[0, 1] == _raw(12, 5)
    assert res[999, 59] == _raw(247, 254)
    # left sensor, top half
    assert res[1016, 0] == _raw(8, 257)
    assert res[2015, 59] == _raw(247, 506)
    # right sensor
    assert res[0, 64] == _raw(264, 5)
    assert res[1016, 64] == _raw(264, 257)
    assert res[2015, 123] == _raw(503, 506)


def test_process_stack_and_mask(handler):
    pixel_mask = np.zeros(DATA_SHAPE, dtype=np.int64)
    pixel_mask[100, 300] = 1  # a bad pixel in the left sensor, bottom half (quad x=44, y=100)
    handler.pixel_mask = pixel_mask

    stack = np.stack([_index_image(), 2 * _index_image()])
    res = handler.process(stack, conversion=False, mask=True, gap_pixels=False)
    assert res.shape == (2, *OUT_SHAPE)

    # the masked pixel (x=44 -> strixel column 9, row (100 - 5) * 4 + 36 % 4) is set to 0
    assert res[0, 380, 9] == 0 and res[1, 380, 9] == 0
    assert res[0, 380, 8] != 0 and res[0, 381, 9] != 0
    assert np.array_equal(
        res[1], 2 * handler.process(_index_image(), conversion=False, mask=True, gap_pixels=False)
    )


@pytest.mark.parametrize("geometry", [True, False])
def test_reverse_pixel_mask(handler, geometry):
    handler.pixel_mask = np.zeros(DATA_SHAPE, dtype=np.int64)
    processed = handler.get_pixel_mask(gap_pixels=False, geometry=geometry)
    processed[100:200, 20:40] = False  # mask a block of the processed image

    reversed_mask = reverse_pixel_mask(
        DETECTOR_NAME, processed, gap_pixels=False, geometry=geometry
    )

    handler.pixel_mask = reversed_mask
    assert np.array_equal(processed, handler.get_pixel_mask(gap_pixels=False, geometry=geometry))
