<CAMERA_IP = "192.168.1.10"      # change to your OCAM IP
EXPECTED_WIDTH = 240            # expected detector width
EXPECTED_HEIGHT = 240           # expected detector height
N_FRAMES_TEST = 50

import pytest
import time
import numpy as np

from eBUS import (
    PvSystem,
    PvDevice,
    PvStream,
    PvBuffer,
    PvGenParameterArray,
)

# ==============================
# USER CONFIGURATION
# ==============================

CAMERA_IP = "192.168.1.10"  # <-- change
EXPECTED_WIDTH = 240
EXPECTED_HEIGHT = 240
N_FRAMES_TEST = 50


# ==============================
# FIXTURES
# ==============================

@pytest.fixture(scope="module")
def pleora_device():
    """Discover and connect to Pleora device."""
    system = PvSystem()
    system.Find()

    device_info = None
    for i in range(system.GetInterfaceCount()):
        interface = system.GetInterface(i)
        for j in range(interface.GetDeviceCount()):
            dev = interface.GetDeviceInfo(j)
            if dev.GetIPAddress() == CAMERA_IP:
                device_info = dev
                break

    assert device_info is not None, "Camera not found"

    device = PvDevice.CreateAndConnect(device_info)
    assert device is not None, "Could not connect to device"

    yield device

    device.Disconnect()


@pytest.fixture(scope="module")
def pleora_stream(pleora_device):
    """Open stream and allocate buffers."""
    stream = PvStream.CreateAndOpen(pleora_device.GetConnectionID())
    assert stream is not None, "Could not open stream"

    payload_size = pleora_device.GetPayloadSize()

    buffers = []
    for _ in range(16):
        buf = PvBuffer()
        buf.Alloc(payload_size)
        stream.QueueBuffer(buf)
        buffers.append(buf)

    yield stream

    stream.Close()


# ==============================
# TESTS
# ==============================

def test_genicam_access(pleora_device):
    """Verify GenICam parameters are accessible."""
    params = pleora_device.GetParameters()
    assert isinstance(params, PvGenParameterArray)

    width = params.GetInteger("Width").GetValue()
    height = params.GetInteger("Height").GetValue()

    assert width > 0
    assert height > 0


def test_configuration_change(pleora_device):
    """Test changing exposure time."""
    params = pleora_device.GetParameters()

    exposure = params.GetFloat("ExposureTime")
    original = exposure.GetValue()

    new_value = original * 1.1
    exposure.SetValue(new_value)

    assert abs(exposure.GetValue() - new_value) < 1e-3

    # Restore
    exposure.SetValue(original)


def test_serial_ocam_protocol(pleora_device):
    """
    Test OCAM serial protocol via Pleora PvDeviceSerialPort.
    Mirrors ngws_pwfs_ocam_ctrl eBUS path behaviour.
    """

    import eBUS as eb
    import time

    SERIAL_CHANNEL = 0
    SERIAL_TIMEOUT_MS = 1000
    READ_CHUNK = 256

    # -------------------------------------------------
    # Verify serial support
    # -------------------------------------------------
    assert eb.PvDeviceSerialPort.IsSupported(pleora_device), \
        "PvDeviceSerialPort not supported by this device"

    # -------------------------------------------------
    # Configure baud rate (same feature as production)
    # -------------------------------------------------
    device_params = pleora_device.GetParameters()

    baud_feature = device_params.Get("DeviceSerialPortBaudRate")
    if baud_feature is not None:
        baud_feature.SetValue(115200)

    # -------------------------------------------------
    # Open serial port
    # -------------------------------------------------
    serial = eb.PvDeviceSerialPort(pleora_device)
    result = serial.Open(SERIAL_CHANNEL)
    assert result.IsOK(), \
        f"Serial open failed: {result.GetCodeString()}"

    def flush():
        serial.Write(b"\r")
        time.sleep(0.01)
        serial.Read(READ_CHUNK, SERIAL_TIMEOUT_MS)

    def send_and_receive(cmd):
        flush()

        result = serial.Write(cmd.encode("ascii") + b"\r")
        assert result.IsOK(), f"Write failed: {result.GetCodeString()}"

        time.sleep(0.01)

        result, data = serial.Read(READ_CHUNK, SERIAL_TIMEOUT_MS)
        assert result.IsOK(), f"Read failed: {result.GetCodeString()}"

        response = bytes(data) if data else b""
        assert len(response) > 0, "No response from OCAM"

        return response.decode("ascii", errors="ignore")

    # -------------------------------------------------
    # === TEST SEQUENCE (same as production logic) ===
    # -------------------------------------------------

    # 1️⃣ Reset temperature controller
    resp = send_and_receive("temp reset")
    print("temp reset →", resp)

    # 2️⃣ Enable temperature control
    resp = send_and_receive("temp on")
    print("temp on →", resp)

    # 3️⃣ Set temperature
    resp = send_and_receive("temp 5")
    print("temp 5 →", resp)

    # 4️⃣ Read temperature telemetry
    resp = send_and_receive("temp")
    print("temp →", resp)

    # Parse same way as production code
    stripped = ""
    for cc in resp:
        if cc in ".-0123456789]":
            stripped += cc

    temps = list(map(float, stripped[:-2].split("]")))

    assert len(temps) >= 5, "Unexpected temperature response format"

    # 5️⃣ Gain test
    resp = send_and_receive("gain 10")
    print("gain 10 →", resp)

    # 6️⃣ Sync toggle
    resp = send_and_receive("synchro off")
    print("synchro off →", resp)

    resp = send_and_receive("synchro on")
    print("synchro on →", resp)

    # 7️⃣ Frame rate change
    resp = send_and_receive("fps 1000")
    print("fps 1000 →", resp)

    # -------------------------------------------------
    # Cleanup
    # -------------------------------------------------
    serial.Close()


def test_acquisition_start_stop(pleora_device, pleora_stream):
    """Test acquisition start and stop."""

    params = pleora_device.GetParameters()

    params.GetCommand("AcquisitionStart").Execute()

    time.sleep(0.2)

    params.GetCommand("AcquisitionStop").Execute()


def test_frame_acquisition(pleora_device, pleora_stream):
    """Acquire frames and verify content."""

    params = pleora_device.GetParameters()
    params.GetCommand("AcquisitionStart").Execute()

    frames_received = 0

    start_time = time.time()

    while frames_received < N_FRAMES_TEST:
        result, op_result, buffer = pleora_stream.RetrieveBuffer(1000)

        assert result.IsOK(), "Stream retrieve failed"
        assert op_result.IsOK(), "Operational result failed"

        image = buffer.GetImage()
        width = image.GetWidth()
        height = image.GetHeight()

        assert width == EXPECTED_WIDTH
        assert height == EXPECTED_HEIGHT

        data = image.GetDataPointer()
        array = np.frombuffer(data, dtype=np.uint16)
        array = array.reshape(height, width)

        assert np.mean(array) >= 0

        pleora_stream.QueueBuffer(buffer)
        frames_received += 1

    params.GetCommand("AcquisitionStop").Execute()

    elapsed = time.time() - start_time
    fps = frames_received / elapsed

    print(f"\nAcquired {frames_received} frames at {fps:.2f} FPS")

    assert fps > 10  # sanity threshold