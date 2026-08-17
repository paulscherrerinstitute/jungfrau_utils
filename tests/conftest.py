import pytest

from jungfrau_utils import JFDataHandler


# The following handler fixtures rely on module-level DETECTOR_NAME, gain, pedestal
# and pixel_mask_orig variables defined in each test_handler_*.py module.
@pytest.fixture(name="empty_handler", scope="function")
def _empty_handler(request):
    return JFDataHandler(request.module.DETECTOR_NAME)


@pytest.fixture(name="handler", scope="function")
def _handler(empty_handler, request):
    empty_handler.gain = request.module.gain
    empty_handler.pedestal = request.module.pedestal
    empty_handler.pixel_mask = request.module.pixel_mask_orig

    return empty_handler
