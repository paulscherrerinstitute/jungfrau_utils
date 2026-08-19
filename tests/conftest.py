import numpy as np
import pytest

from jungfrau_utils import JFDataHandler


# The following handler fixtures rely on module-level DETECTOR_NAME, DATA_SHAPE_RAW,
# pixel_mask, and pedestal variables defined in each test_handler_*.py module.
@pytest.fixture(name="empty_handler", scope="function")
def _empty_handler(request):
    return JFDataHandler(request.module.DETECTOR_NAME)


@pytest.fixture(name="gain_array", scope="module")
def _gain_array(request):
    return 10 * np.ones((4, *request.module.DATA_SHAPE_RAW)).astype(np.float32)


@pytest.fixture(name="pedestal_array", scope="module")
def _pedestal_array(request):
    return np.ones((4, *request.module.DATA_SHAPE_RAW)).astype(np.float32)


@pytest.fixture(name="handler", scope="function")
def _handler(empty_handler, gain_array, pedestal_array, request):
    empty_handler.gain = gain_array
    empty_handler.pedestal = pedestal_array
    empty_handler.pixel_mask = request.module.pixel_mask

    return empty_handler


@pytest.fixture(name="mm_image_single_raw", scope="module")
def _mm_image_single_raw(request):
    return request.module.image_single_raw[-2 * 512 :, :]


@pytest.fixture(name="mm_image_single_mask", scope="module")
def _mm_image_single_mask(request):
    return request.module.image_single_mask[-2 * 512 :, :]


@pytest.fixture(name="mm_pixel_mask", scope="module")
def _mm_pixel_mask(request):
    return request.module.pixel_mask_bool[-2 * 512 :, :]
