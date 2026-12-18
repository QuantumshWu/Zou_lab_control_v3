"""The SUIN TFG2934A driver against a fake that understands only the guide's spellings (no VISA, no instrument)."""
import pathlib
import re
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / 'science' / 'src'))
from zlc_atom.devices.rf.suin_tfg2934a import SuinTfg2934aConfig, SuinTfg2934aRfSource, is_tfg2934a

RESOURCE = 'TCPIP0::192.168.1.9::inst0::INSTR'
#: Sine into 50 ohm (user's guide 5.1.10): up to this frequency, this many Vpp.
AMPLITUDE_LIMITS = ((40e6, 10.0), (100e6, 5.0), (200e6, 2.0), (300e6, 1.5))


class Generator:
    """Four channels holding their settings; a command outside the guide's syntax fails the test."""

    def __init__(self, identity=None, load='5.000000E+01'):
        self.identity, self.load, self.closed, self.writes = identity, load, False, []
        self.channels = {n: {'FREQuency': 1e3, 'VOLTage': 1.0, 'unit': 'VPP', 'FSKey:FREQuency': 200.0, 'on': False}
                         for n in '1234'}

    def ceiling(self, held):
        return next(limit for edge, limit in AMPLITUDE_LIMITS if max(held['FREQuency'], held['FSKey:FREQuency']) <= edge)

    def query(self, command):
        if command == '*IDN?':
            if self.identity is None:
                raise TimeoutError('VI_ERROR_TMO')
            return self.identity
        if match := re.fullmatch(r':OUTPut([1-4])(:LOAD)?\?', command):
            return self.load if match[2] else str(int(self.channels[match[1]]['on']))
        match = re.fullmatch(r':SOURce([1-4]):(FSKey:FREQuency|FREQuency|VOLTage:UNIT|VOLTage|FUNCtion)\?( MINimum| MAXimum)?', command)
        assert match, command
        held, node, edge = self.channels[match[1]], match[2], (match[3] or '').strip()
        if node == 'FUNCtion':
            return held.get('shape', 'SIN')
        if node == 'VOLTage:UNIT':
            return held['unit']
        if not edge:
            return f'{held[node]:.12E}'
        if node == 'VOLTage':
            return f"{1e-3 if edge == 'MINimum' else self.ceiling(held):.6E}"
        return '1.000000E-06' if edge == 'MINimum' else '3.000000E+08'

    def write(self, command):
        self.writes.append(command)
        if match := re.fullmatch(r':OUTPut([1-4]) (ON|OFF)', command):
            self.channels[match[1]]['on'] = match[2] == 'ON'
            return
        if match := re.fullmatch(r':SOURce([1-4]):VOLTage:UNIT (VPP|VRMS|DBM)', command):
            self.channels[match[1]]['unit'] = match[2]
            return
        match = re.fullmatch(r':SOURce([1-4]):(FSKey:FREQuency|FREQuency|VOLTage) ([-+.e0-9]+)(VPP|VRMS|DBM)?', command)
        assert match, command
        held = self.channels[match[1]]
        held[match[2]] = float(match[3])
        held['VOLTage'] = min(held['VOLTage'], self.ceiling(held))

    def close(self):
        self.closed = True


def opened(generator=None, **config):
    generator = generator or Generator()
    return SuinTfg2934aRfSource(SuinTfg2934aConfig(RESOURCE, **config), link=generator), generator


class SuinTfg2934a(unittest.TestCase):
    def test_opening_writes_nothing_and_offers_every_channel(self):
        source, generator = opened()
        self.assertEqual(generator.writes, [])
        fields = {field.metadata.name: field for field in source.tunable_fields()}
        for channel in ('ch1', 'ch2', 'ch3', 'ch4'):
            self.assertEqual(fields[f'{channel}_frequency'].device_limits, (1e-6, 300e6))
            self.assertEqual(fields[f'{channel}_fsk_hop_frequency'].current, 200.0)
            self.assertAlmostEqual(fields[f'{channel}_power'].current, 3.9794, places=4)  # 1 Vpp into 50 ohm
            self.assertIs(fields[f'{channel}_output_enabled'].current, False)

    def test_each_knob_reaches_its_own_channel_and_returns_the_readback(self):
        source, generator = opened()
        self.assertEqual(source.tune('ch3_frequency', 80e6), 80e6)
        self.assertEqual(source.tune_in_unit('ch4_frequency', 110, 'MHz'), 110)
        self.assertEqual(source.tune('ch2_fsk_hop_frequency', 81e6), 81e6)
        self.assertEqual(source.tune_in_unit('ch3_power', 500, 'mVpp'), 500)
        self.assertAlmostEqual(source.tune('ch1_power', 10.0), 10.0)  # the guide's table: 10 dBm is 2 Vpp
        self.assertAlmostEqual(generator.channels['1']['VOLTage'], 2.0)
        self.assertIs(source.tune('ch4_output_enabled', True), True)
        self.assertEqual([generator.channels[n]['FREQuency'] for n in '1234'], [1e3, 1e3, 80e6, 110e6])
        self.assertFalse([command for command in generator.writes if 'Hz' in command])  # its MHz is millihertz

    def test_the_amplitude_range_follows_the_frequency(self):
        source, _ = opened()
        source.tune('ch1_frequency', 250e6)
        # Its range is unread since the frequency moved: the instrument limits, and the readback says so.
        self.assertEqual(source.tune_in_unit('ch1_power', 2.0, 'Vpp'), 1.5)
        source.refresh_tunable_fields()
        with self.assertRaises(ValueError):
            source.tune_in_unit('ch1_power', 2.0, 'Vpp')

    def test_the_bench_window_and_stop_all_hold_on_every_channel(self):
        source, generator = opened(frequency_low_hz=100.0, frequency_high_hz=120e6)
        for name in ('ch4_frequency', 'ch4_fsk_hop_frequency'):
            with self.assertRaises(ValueError):
                source.tune(name, 130e6)
        for held in generator.channels.values():
            held['on'] = True
        source.make_safe('rf')
        self.assertFalse(any(held['on'] for held in generator.channels.values()))

    def test_an_unanswered_idn_is_not_a_failed_open_and_an_answered_one_names_it(self):
        self.assertEqual(opened()[0].device_info(), {'resource': RESOURCE})
        source, _ = opened(Generator(identity='SUIN,TFG2934A,29340001,1.0'))
        self.assertEqual(source.device_info()['serial'], '29340001')
        self.assertTrue(is_tfg2934a(source.identity))
        self.assertFalse(is_tfg2934a('Rigol Technologies,DG4162,DG4E0,00.01'))

    def test_a_high_z_load_opens_and_is_set_in_volts_or_dbm(self):
        source, generator = opened(Generator(load='INFINITY'))  # as it powers on
        power = lambda: source.read_tunable_in_unit('ch1_power', 'Vpp').current
        self.assertEqual(power(), 1.0)  # the instrument's own number
        self.assertAlmostEqual(source.tunable_values()['ch1_power'], -2.0412, places=4)  # 0.5 Vpp on 50 ohm
        self.assertEqual(source.tune_in_unit('ch1_power', 4.0, 'Vpp'), 4.0)
        self.assertAlmostEqual(source.tunable_values()['ch1_power'], 10.0, places=9)
        self.assertAlmostEqual(source.tune_in_unit('ch1_power', 10.0, 'dBm'), 10.0)
        self.assertAlmostEqual(generator.channels['1']['VOLTage'], 4.0)
        self.assertFalse([c for c in generator.writes if 'DBM' in c])  # the instrument refuses dBm at high-Z

    def test_a_channel_playing_another_waveform_leaves_the_rest_working(self):
        generator = Generator()
        generator.channels['2']['shape'] = 'SQU'
        source, _ = opened(generator)
        self.assertIsNone(source.tunable_values()['ch2_power'])
        self.assertEqual(source.tune('ch1_frequency', 80e6), 80e6)
        self.assertEqual(source.tune('ch2_frequency', 1e6), 1e6)
        self.assertEqual(source.tune_in_unit('ch2_power', 2.0, 'Vpp'), 2.0)
        with self.assertRaisesRegex(RuntimeError, 'waveform'):
            source.tune('ch2_power', 0.0)
        source.tune('power_high', 20.0)


if __name__ == '__main__':
    unittest.main()
