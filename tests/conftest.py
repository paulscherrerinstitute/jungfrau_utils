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


@pytest.fixture(name="image_stack_raw", scope="module")
def _image_stack_raw(request):
    stack = np.arange(np.prod(request.module.STACK_SHAPE_RAW), dtype=np.uint16).reshape(
        request.module.STACK_SHAPE_RAW[::-1]
    )
    return np.ascontiguousarray(stack.transpose(2, 1, 0))


@pytest.fixture(name="image_stack_raw_mask", scope="module")
def _image_stack_raw_mask(image_stack_raw, request):
    masked = image_stack_raw.copy()
    masked[:, request.module.pixel_mask_bool] = 0
    return masked


@pytest.fixture(name="image_stack", scope="module")
def _image_stack(image_stack_raw):
    return ((image_stack_raw & 0b11111111111111).astype(np.float32) - 1) / 10


@pytest.fixture(name="image_stack_mask", scope="module")
def _image_stack_mask(image_stack, request):
    masked = image_stack.copy()
    masked[:, request.module.pixel_mask_bool] = 0
    return masked


@pytest.fixture(name="image_single_raw", scope="module")
def _image_single_raw(image_stack_raw):
    return image_stack_raw[0]


@pytest.fixture(name="image_single_raw_mask", scope="module")
def _image_single_raw_mask(image_stack_raw_mask):
    return image_stack_raw_mask[0]


@pytest.fixture(name="image_single", scope="module")
def _image_single(image_stack):
    return image_stack[0]


@pytest.fixture(name="image_single_mask", scope="module")
def _image_single_mask(image_stack_mask):
    return image_stack_mask[0]


@pytest.fixture(name="mm_image_single_raw", scope="module")
def _mm_image_single_raw(image_single_raw):
    return image_single_raw[-2 * 512 :, :]


@pytest.fixture(name="mm_image_single_mask", scope="module")
def _mm_image_single_mask(image_single_mask):
    return image_single_mask[-2 * 512 :, :]


@pytest.fixture(name="mm_pixel_mask", scope="module")
def _mm_pixel_mask(request):
    return request.module.pixel_mask_bool[-2 * 512 :, :]


# Specific to JF02T09V02
@pytest.fixture(name="image_stack_geom", scope="module")
def _image_stack_geom(image_stack_mask):
    shape = image_stack_mask.shape
    geom = np.empty((shape[0], 512, 9 * 1024), dtype=image_stack_mask.dtype)
    for i in range(9):
        module = image_stack_mask[:, i * 512 : (i + 1) * 512, :]
        module = np.rot90(module, 2, axes=(1, 2))
        geom[:, :, i * 1024 : (i + 1) * 1024] = module
    return geom


# Specific to JF02T09V02
@pytest.fixture(name="pixel_mask_geom", scope="module")
def _pixel_mask_geom(request):
    pixel_mask_bool = request.module.pixel_mask_bool
    geom = np.empty((512, 9 * 1024), dtype=bool)
    for i in range(9):
        module = pixel_mask_bool[i * 512 : (i + 1) * 512, :]
        module = np.rot90(module, 2)
        geom[:, i * 1024 : (i + 1) * 1024] = module
    return geom


@pytest.fixture(name="image_single_geom", scope="module")
def _image_single_geom(image_stack_geom):
    return image_stack_geom[0]
