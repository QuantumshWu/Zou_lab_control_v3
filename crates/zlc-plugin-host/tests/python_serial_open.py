"""Every serial open of the devices says its failure one way: the port, the words the open failed with as
they came, and the serial ports this PC does have. A stand-in `serial` module: no port is opened."""
import pathlib
import sys
import threading
import time
import types
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / 'science' / 'src'))

#: What each port does when opened: pyserial's own words for a failed Windows open, or None (opens).
BEHAVIOUR = {}
LISTED = []


def absent(port):
    return f"could not open port {port!r}: FileNotFoundError(2, 'The system cannot find the file specified.', None, 2)"


def held(port):
    return f"could not open port {port!r}: PermissionError(13, 'Access is denied.', None, 5)"


def stuck(port):
    return f"could not open port {port!r}: OSError(22, '函数不正确。', None, 1)"


class SerialException(OSError):
    pass


class Serial:
    def __init__(self, port, baud, **settings):
        said = BEHAVIOUR.get(port, absent(port))
        if said is not None:
            raise SerialException(said)
        self.port, self.baudrate, self.settings = port, baud, settings
        self.in_waiting = 0

    def read(self, size=1):
        return b''

    def write(self, data):
        return len(data)

    def close(self):
        pass


fake = types.ModuleType('serial')
fake.Serial, fake.SerialException = Serial, SerialException
fake.EIGHTBITS, fake.PARITY_NONE, fake.STOPBITS_ONE = 8, 'N', 1
tools = types.ModuleType('serial.tools')
list_ports = types.ModuleType('serial.tools.list_ports')
list_ports.comports = lambda: list(LISTED)
fake.tools, tools.list_ports = tools, list_ports
sys.modules.update({'serial': fake, 'serial.tools': tools, 'serial.tools.list_ports': list_ports})

from zlc_atom.devices import SerialPortError, open_serial_port, search_serial_ports, serial_ports_here  # noqa: E402
from zlc_atom.devices.motion.newport_smc100 import Smc100Axis, Smc100Config  # noqa: E402
from zlc_atom.devices.motion.newport_smc100.device_types import DEVICE_TYPES as SMC100_TYPES  # noqa: E402
from zlc_atom.devices.waveform.wheeltec_n100.device_types import DEVICE_TYPES as N100_TYPES  # noqa: E402
from zlc_atom.devices.waveform.wheeltec_n100.source import WheeltecN100Config, WheeltecN100WaveformSource, discover_n100  # noqa: E402
from zlc_atom.devices.waveform.witmotion_hwt3100.device_types import DEVICE_TYPES as HWT_TYPES  # noqa: E402
from zlc_atom.devices.waveform.witmotion_hwt3100.source import Hwt3100Config, Hwt3100WaveformSource  # noqa: E402
from zlc_plugin.faults import watching_serial_faults  # noqa: E402
from zlc_plugin.wire import error_payload, raise_remote  # noqa: E402

PORTS = 'serial ports on this PC: COM5 (USB-SERIAL CH340), COM7'


class SerialOpenWording(unittest.TestCase):
    def setUp(self):
        BEHAVIOUR.clear()
        LISTED[:] = [types.SimpleNamespace(device='COM7', description='n/a'),
                     types.SimpleNamespace(device='COM5', description='USB-SERIAL CH340 (COM5)')]

    def test_a_failed_open_is_said_in_its_own_words_with_the_ports_here(self):
        words = {'COM3': absent('COM3'), 'COM10': stuck('COM10'), 'COM7': held('COM7'),
                 'COM9': "Cannot configure port, something went wrong. Original message: OSError(22, 'The parameter is incorrect.', None, 87)"}
        BEHAVIOUR.update(words)
        for port, said in words.items():
            with self.assertRaises(SerialPortError) as raised:
                open_serial_port(port, 115200, timeout=0.05)
            self.assertEqual((str(raised.exception), raised.exception.error), (f'{port} could not be opened: {said} -- {PORTS}', said))
        LISTED.clear()
        self.assertEqual(serial_ports_here(), 'this PC has no serial port')

    def test_it_crosses_to_another_plugin_and_back(self):
        with self.assertRaises(SerialPortError) as raised:
            open_serial_port('COM3', 9600)
        with self.assertRaises(SerialPortError) as again:
            raise_remote(error_payload(raised.exception))
        # The words the open failed with stand in it once, there and here.
        self.assertEqual([error_payload(raised.exception)['message'], str(again.exception)], [str(raised.exception)] * 2)

    def test_every_device_open_says_it_so(self):
        opens = {
            'WHEELTEC N100': lambda: WheeltecN100WaveformSource(WheeltecN100Config(port='COM3')),
            'HWT3100': lambda: Hwt3100WaveformSource(Hwt3100Config(port='COM3')),
            'SMC100': lambda: Smc100Axis(Smc100Config(port='COM3')),
        }
        for name, opened in opens.items():
            with self.subTest(name), self.assertRaises(SerialPortError) as raised:
                opened()
            self.assertEqual(str(raised.exception), f"COM3 could not be opened: {absent('COM3')} -- {PORTS}")

    def test_a_resolve_says_what_each_port_said(self):
        BEHAVIOUR.update({'COM7': held('COM7'), 'COM5': stuck('COM5')})
        said = f"COM5: {stuck('COM5')}; COM7: {held('COM7')}"
        for types_, values, asked in ((N100_TYPES, {'port': '', 'baud': 921600, 'timeout_seconds': 2.0}, 'listened to'),
                                      (HWT_TYPES, {'port': '', 'address': 0}, 'asked'),
                                      (SMC100_TYPES, {'port': '', 'address': 1, 'unit': 'mm'}, 'asked')):
            kind = types_[0]
            with self.subTest(kind.type_id), self.assertRaises(RuntimeError) as raised:
                kind.resolve(kind.parameters.project_values(values), frozenset())
            self.assertIn(f'({asked} COM5, COM7; {said})', str(raised.exception))

    def test_a_resolve_answers_what_it_found(self):
        devices = 'zlc_atom.devices'
        cases = ((N100_TYPES, f'{devices}.waveform.wheeltec_n100.device_types.discover_n100', ('COM5',),
                  {'port': '', 'baud': 921600, 'timeout_seconds': 2.0}),
                 (HWT_TYPES, f'{devices}.waveform.witmotion_hwt3100.device_types.discover_hwt3100', (('COM5', 0, 115200),),
                  {'port': '', 'address': 0}),
                 (SMC100_TYPES, f'{devices}.motion.newport_smc100.device_types.discover_smc100', (('COM5', 1, 'SMC_CC v3', ''),),
                  {'port': '', 'address': 1, 'unit': 'mm'}))
        for types_, finder, found, values in cases:
            kind = types_[0]
            with self.subTest(kind.type_id), mock.patch(finder, return_value=found):
                answer = kind.resolve(kind.parameters.project_values(values), frozenset())
            self.assertEqual(answer['found'], {'port': 'COM5'})

    def test_a_watch_hears_every_port_that_would_not_open_and_the_error_carries_them(self):
        # What an open's or a resolve's answer carries to the core (`serial_faults`): every failed
        # open while it ran, on any thread (a search's probes are), as {port, error}; none after it.
        BEHAVIOUR.update({'COM7': held('COM7'), 'COM5': stuck('COM5')})
        kind = N100_TYPES[0]
        with watching_serial_faults() as met:
            with self.assertRaises(RuntimeError):
                kind.resolve(kind.parameters.project_values({'port': '', 'baud': 921600, 'timeout_seconds': 2.0}), frozenset())
            probe = threading.Thread(target=lambda: self.assertRaises(SerialPortError, open_serial_port, r'\\.\com12', 9600))
            probe.start()
            probe.join()
        with self.assertRaises(SerialPortError):
            open_serial_port('COM3', 9600)
        # The search probes its ports at once: in whichever order they failed.
        self.assertEqual(sorted(met, key=lambda fact: fact['port']),
                         [{'port': 'COM12', 'error': absent(r'\\.\com12')}, {'port': 'COM5', 'error': stuck('COM5')}, {'port': 'COM7', 'error': held('COM7')}])
        failure = RuntimeError('no WHEELTEC N100 streams on the free serial ports')
        failure.serial_faults = [{'port': 'COM5', 'error': stuck('COM5')}]
        self.assertEqual(error_payload(failure)['serial_faults'], [{'port': 'COM5', 'error': stuck('COM5')}])
        self.assertNotIn('serial_faults', error_payload(RuntimeError('nothing met')))

    def test_a_device_open_carries_the_ports_that_would_not_open_in_its_error(self):
        # The plugin host's open of a row: its error names the port that would not open (`serial_faults`).
        from zlc_plugin import host as plugin_host
        BEHAVIOUR['COM5'] = stuck('COM5')
        kind = N100_TYPES[0]
        instance = plugin_host.Instance(types.SimpleNamespace(instances={}, device_log=types.SimpleNamespace(listen=lambda channels: None)), 'n100')
        self.addCleanup(instance.shutdown)
        with mock.patch.object(plugin_host, 'find', lambda type_id, module: kind), self.assertRaises(SerialPortError) as raised:
            plugin_host._open(instance, {'type_id': kind.type_id, 'module': 'n100', 'parameters': {'port': 'COM5'}})
        self.assertEqual(error_payload(raised.exception)['serial_faults'], [{'port': 'COM5', 'error': stuck('COM5')}])


class OneSearch(unittest.TestCase):
    """One search probes its free ports at once: about one port's probe, not the sum."""

    def setUp(self):
        BEHAVIOUR.clear()
        LISTED[:] = []

    def test_ports_are_probed_at_once_and_said_in_the_listing_order(self):
        listed = ('COM13', 'COM7', 'COM8', 'COM10', 'COM11', 'COM12')
        timeout, asked, lock = 0.4, [], threading.Lock()

        def probe(port):
            with lock:
                asked.append(port)
            if port == 'COM7':
                time.sleep(timeout)  # a slow failure is still said in its place
                raise SerialPortError('COM7 could not be opened: as it said', error='as it said')
            if port == 'COM11':
                raise SerialException('ReadFile failed')  # it opened, and failed while it was asked
            if port == 'COM12':
                return 'sooner'  # a later-listed one answering first does not win
            time.sleep(timeout / 2 if port == 'COM10' else timeout)
            return 'board' if port == 'COM10' else None

        began = time.monotonic()
        failures = []
        found = search_serial_ports(listed, probe, failures=failures)
        took = time.monotonic() - began
        self.assertTrue(timeout <= took < 2 * timeout, f'about one probe, not the sum: {took:.2f} s')
        self.assertEqual(found, (('COM10', 'board'), ('COM12', 'sooner')))
        self.assertEqual(failures, ['COM7: as it said', 'COM11: SerialException: ReadFile failed'])
        self.assertEqual(sorted(asked), sorted(listed), 'each port probed once')
        self.assertEqual(search_serial_ports(listed, probe, first=True), (('COM10', 'board'),), 'the first listed that answers')

    def test_an_n100_search_listens_on_every_port_at_once(self):
        # Five ports that open and stay silent: one listening moment, not five.
        LISTED[:] = [types.SimpleNamespace(device=f'COM{n}', description='n/a') for n in (3, 4, 5, 6, 7)]
        BEHAVIOUR.update({f'COM{n}': None for n in (3, 4, 5, 6)})
        opened = []
        real = Serial.__init__

        def counted(self, port, baud, **settings):
            opened.append(port)
            real(self, port, baud, **settings)
        listen = 0.3
        began = time.monotonic()
        failures = []
        with mock.patch.object(Serial, '__init__', counted):
            found = discover_n100(listen_seconds=listen, failures=failures)
        took = time.monotonic() - began
        self.assertEqual((found, failures), ((), [f"COM7: {absent('COM7')}"]))
        self.assertTrue(listen <= took < 2.5 * listen, f'one listening moment: {took:.2f} s')
        self.assertEqual(sorted(opened), ['COM3', 'COM4', 'COM5', 'COM6', 'COM7'], 'each opened once')


if __name__ == '__main__':
    unittest.main()
