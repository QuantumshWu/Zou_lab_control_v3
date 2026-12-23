"""Pylon lifetime regressions with exclusive SDK handles, no camera required."""
import pathlib
import sys
import threading
import types
import unittest
from unittest.mock import patch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / 'science' / 'src'))
from zlc_atom.devices.camera.pylon import PylonCameraAdapter, PylonCameraConfig


class Node:
    def SetValue(self, value): self.value = value
    def GetValue(self, verify=False, ignore_cache=False): return self.value


class Camera:
    def __init__(self, *, fail_close=False, fail_destroy=False, fail_open=False):
        self.calls = []; self.attached = True; self.grabbing = False; self.opened = not fail_open
        self.fail_close = fail_close; self.fail_destroy = fail_destroy; self.fail_open = fail_open
        for name in ['TriggerSelector', 'TriggerMode', 'TriggerSource', 'TriggerActivation', 'ExposureTime']:
            setattr(self, name, Node())
        self.ExposureTime.value = 1000.0; self.removed = False
    def IsOpen(self): return self.opened
    def IsCameraDeviceRemoved(self): return self.removed
    def IsGrabbing(self): return self.grabbing
    def StopGrabbing(self): self.calls.append('stop'); self.grabbing = False
    def Open(self):
        self.calls.append('open')
        if self.fail_open: raise RuntimeError('SDK open failed')
    def Close(self):
        self.calls.append('close'); self.opened = False
        if self.fail_close: raise RuntimeError('SDK close failed')
    def DestroyDevice(self):
        self.calls.append('destroy')
        if self.fail_destroy: raise RuntimeError('SDK destroy failed')
        self.attached = False


class PylonLifecycle(unittest.TestCase):
    def adapter(self, camera): return PylonCameraAdapter(PylonCameraConfig('123'), camera=camera)

    def test_monitor_reads_actual_free_run_mode_before_grabbing_and_reuses_it_after_arm(self):
        camera = Camera()
        adapter = self.adapter(camera)
        camera.MaxNumBuffer = Node()
        camera.MaxNumBuffer.GetMax = lambda: 28
        camera.GetDeviceInfo = lambda: types.SimpleNamespace(GetDeviceClass=lambda: 'BaslerUsb')
        camera.StartGrabbing = lambda strategy: setattr(camera, 'grabbing', True)
        adapter._require_open = lambda: None
        adapter._receive = lambda: None
        point = object()
        def read(*, free_running):
            self.assertTrue(free_running)
            self.assertEqual(camera.TriggerMode.GetValue(), 'Off')
            self.assertFalse(camera.IsGrabbing())
            return point
        adapter._read_working_point = read
        with patch.dict(sys.modules, {'pypylon': types.SimpleNamespace(pylon=types.SimpleNamespace(GrabStrategy_OneByOne=1))}):
            adapter.arm(None, source_group_sizes=None, buffer_frame_count=28, timeout=1)
            adapter._worker.join(1)
            self.assertTrue(camera.IsGrabbing())
            self.assertIs(adapter.working_point(), point)

    def test_a_camera_that_was_unplugged_says_so_and_ends_its_capture(self):
        from zlc_plugin import link
        camera = Camera(); adapter = self.adapter(camera)
        self.assertIs(link.answers(adapter), True)
        asked = []
        camera.ExposureTime.GetValue = lambda verify=False, ignore_cache=False: asked.append(ignore_cache) or 1000.0
        self.assertIs(link.answers(adapter), True)
        self.assertEqual(asked, [True], 'an exposure the SDK remembers would answer for a camera that is gone')
        def gone(*_): raise RuntimeError('the device has been removed')
        camera.ExposureTime.GetValue = gone
        self.assertIs(link.answers(adapter), False)
        # A camera waiting for its trigger is quiet; one that is gone fails its capture at once.
        camera.RetrieveResult = lambda timeout, handling: None
        adapter._require_open = lambda: None
        with patch('zlc_atom.devices.camera.pylon.adapter._timeout_handling', lambda: None):
            adapter._receive_one(10)
            camera.removed = True
            with self.assertRaisesRegex(RuntimeError, "'123' was disconnected"):
                adapter._receive_one(10)
        self.assertIs(link.answers(adapter), False)

    def test_what_opening_wrote_is_put_back_as_it_stood(self):
        from zlc_plugin import link
        adapter = self.adapter(Camera())
        adapter._roi_xywh = (0, 0, 1920, 1200)
        before = {**adapter.known_settings(), 'exposure_seconds': 0.02, 'roi_xywh': (8, 16, 64, 32)}
        put = []
        with patch.object(adapter, 'set_exposure_seconds', lambda value: put.append(('exposure', value))), \
                patch.object(adapter, 'set_roi', lambda value: put.append(('roi', value))), \
                patch.object(adapter, 'tune', lambda name, value: put.append((name, value))):
            link.put_back(adapter, {**before, 'gain': 6.0})
        self.assertEqual(put[:3], [('exposure', 0.02), ('roi', (8, 16, 64, 32)), ('gain', 6.0)])

    def test_receiver_admits_queued_sdk_readback_before_polling_again(self):
        adapter = self.adapter(Camera())
        first_poll, queued, release = threading.Event(), threading.Event(), threading.Event()
        order = []
        lock = threading.RLock()
        class ObservedLock:
            def __enter__(self):
                if threading.current_thread() is client:
                    queued.set()
                lock.acquire()
            def __exit__(self, *_):
                lock.release()
        adapter._command_lock = ObservedLock()
        adapter._require_open = lambda: None
        adapter._record_readback = lambda: order.append('readback')
        adapter._records.arm(None, buffer_record_count=28)
        def poll(timeout_ms):
            order.append('poll')
            if first_poll.is_set():
                adapter._worker_stop.set()
            else:
                first_poll.set()
                release.wait(2)
        adapter._receive_one = poll
        worker = threading.Thread(target=adapter._receive)
        client = threading.Thread(target=adapter.working_point)
        worker.start()
        try:
            self.assertTrue(first_poll.wait(1))
            client.start()
            self.assertTrue(queued.wait(1))
        finally:
            release.set()
            worker.join(2)
            if client.ident is not None:
                client.join(2)
        self.assertEqual(order, ['poll', 'readback', 'poll'])

    def test_external_arms_still_start_immediately_with_ordered_strategy(self):
        for frames, groups in [(2, (2,)), (None, (2,))]:
            with self.subTest(frames=frames):
                camera = Camera()
                adapter = self.adapter(camera)
                camera.MaxNumBuffer = Node()
                camera.MaxNumBuffer.GetMax = lambda: 28
                camera.GetDeviceInfo = lambda: types.SimpleNamespace(GetDeviceClass=lambda: 'BaslerUsb')
                camera.StartGrabbing = lambda strategy: camera.calls.append(('continuous', strategy))
                camera.StartGrabbingMax = lambda count, strategy: camera.calls.append(('finite', count, strategy))
                adapter._receive = lambda: None
                adapter._require_open = lambda: None
                adapter._read_working_point = lambda **kw: self.fail('unexpected free-run readback')
                sdk = types.SimpleNamespace(GrabStrategy_OneByOne='ordered')
                with patch.dict(sys.modules, {'pypylon': types.SimpleNamespace(pylon=sdk)}):
                    adapter.arm(frames, source_group_sizes=groups, buffer_frame_count=28, timeout=1)
                    adapter._worker.join(1)
                self.assertEqual(camera.TriggerMode.GetValue(), 'On')
                self.assertEqual(camera.TriggerSource.GetValue(), adapter.config.trigger_source)
                self.assertEqual(camera.calls, [('continuous', 'ordered') if frames is None else ('finite', 2, 'ordered')])

    def test_close_destroys_handle_even_while_wrapper_is_retained_and_is_idempotent(self):
        camera = Camera(); camera.grabbing = True; adapter = self.adapter(camera)
        adapter.close(); adapter.close()
        self.assertEqual(camera.calls, ['stop', 'close', 'destroy'])
        self.assertFalse(camera.attached)
        self.assertIsNone(adapter._camera)

    def test_close_failure_still_destroys_and_reports_the_original_failure(self):
        camera = Camera(fail_close=True); adapter = self.adapter(camera)
        with self.assertRaisesRegex(RuntimeError, 'SDK close failed'): adapter.close()
        self.assertFalse(camera.attached)
        self.assertIsNone(adapter._camera)
        adapter.close()
        self.assertEqual(camera.calls, ['close', 'destroy'])

    def test_a_camera_gone_off_the_bus_still_closes_and_gives_its_handle_back(self):
        camera = Camera(); camera.grabbing = True; adapter = self.adapter(camera)
        class Gone:
            def SetValue(self, value): raise RuntimeError('device removed')
            def GetValue(self): raise RuntimeError('device removed')
        camera.TriggerSelector = camera.TriggerMode = camera.TriggerSource = Gone()
        adapter.close()
        self.assertEqual(camera.calls, ['stop', 'close', 'destroy'])
        self.assertIsNone(adapter._camera)

    def test_failed_destroy_retains_ownership_for_retry(self):
        camera = Camera(fail_destroy=True); adapter = self.adapter(camera)
        with self.assertRaisesRegex(RuntimeError, 'SDK destroy failed'): adapter.close()
        self.assertIs(adapter._camera, camera)
        camera.fail_destroy = False; adapter.close()
        self.assertFalse(camera.attached)

    def test_sdk_open_failure_destroys_the_candidate_before_returning(self):
        camera = Camera(fail_open=True)
        factory = types.SimpleNamespace(EnumerateDevices=lambda: [types.SimpleNamespace(GetSerialNumber=lambda: '123')],
                                        CreateDevice=lambda info: object())
        pylon = types.SimpleNamespace(TlFactory=types.SimpleNamespace(GetInstance=lambda: factory),
                                     InstantCamera=lambda device: camera)
        adapter = PylonCameraAdapter(PylonCameraConfig('123'))
        with patch.dict(sys.modules, {'pypylon': types.SimpleNamespace(pylon=pylon)}):
            with self.assertRaisesRegex(RuntimeError, 'SDK open failed'): adapter.open()
        self.assertEqual(camera.calls, ['open', 'close', 'destroy'])
        self.assertFalse(camera.attached)
        self.assertIsNone(adapter._camera)

    def test_an_open_pylon_says_is_held_elsewhere_is_device_held_and_still_gives_its_handle_back(self):
        from zlc_plugin import DeviceHeld
        camera = Camera(fail_open=True)
        info = types.SimpleNamespace(GetSerialNumber=lambda: '123')
        factory = types.SimpleNamespace(EnumerateDevices=lambda: [info], CreateDevice=lambda info: object(),
                                        IsDeviceAccessible=lambda asked: asked is not info)
        pylon = types.SimpleNamespace(TlFactory=types.SimpleNamespace(GetInstance=lambda: factory), InstantCamera=lambda device: camera)
        adapter = PylonCameraAdapter(PylonCameraConfig('123'))
        with patch.dict(sys.modules, {'pypylon': types.SimpleNamespace(pylon=pylon)}):
            with self.assertRaisesRegex(DeviceHeld, "'123' is open in another client: SDK open failed"): adapter.open()
        self.assertEqual(camera.calls, ['open', 'close', 'destroy'])
        self.assertIsNone(adapter._camera)

    def test_receiver_is_joined_before_sdk_destruction(self):
        camera = Camera(); adapter = self.adapter(camera)
        def receive():
            adapter._worker_stop.wait(2)
            camera.calls.append('receiver finished')
        adapter._worker = threading.Thread(target=receive); adapter._worker.start()
        adapter.close()
        self.assertEqual(camera.calls, ['receiver finished', 'close', 'destroy'])

    def test_a_stuck_receiver_retains_the_sdk_handle_until_a_retry(self):
        camera = Camera(); adapter = self.adapter(camera)
        adapter._worker = types.SimpleNamespace(join=lambda **kwargs: None, is_alive=lambda: True)
        with self.assertRaisesRegex(RuntimeError, 'camera retained'): adapter.close()
        self.assertIs(adapter._camera, camera)
        self.assertEqual(camera.calls, [])
        adapter._worker.is_alive = lambda: False
        adapter.close()
        self.assertFalse(camera.attached)

    def test_failed_wrapper_construction_releases_the_factory_handle(self):
        device = object(); destroyed = []
        factory = types.SimpleNamespace(EnumerateDevices=lambda: [types.SimpleNamespace(GetSerialNumber=lambda: '123')],
                                        CreateDevice=lambda info: device, DestroyDevice=destroyed.append)
        def attach(device): raise RuntimeError('SDK attach failed')
        pylon = types.SimpleNamespace(TlFactory=types.SimpleNamespace(GetInstance=lambda: factory), InstantCamera=attach)
        adapter = PylonCameraAdapter(PylonCameraConfig('123'))
        with patch.dict(sys.modules, {'pypylon': types.SimpleNamespace(pylon=pylon)}):
            with self.assertRaisesRegex(RuntimeError, 'SDK attach failed'): adapter.open()
        self.assertEqual(destroyed, [device])
        self.assertIsNone(adapter._camera)


if __name__ == '__main__': unittest.main()
