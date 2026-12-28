"""The SUIN TFG2934A driver, over the shipped VISA link, against a fake that understands only the guide's spellings
(no VISA, no instrument)."""
import math
import pathlib
import re
import sys
import threading
import time
import types
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / 'science' / 'src'))
from zlc_atom.devices import visa
from zlc_atom.devices.rf import scpi_generator
from zlc_atom.devices.rf.suin_tfg2934a import SuinTfg2934aConfig, SuinTfg2934aRfSource, is_tfg2934a
from zlc_plugin import link

RESOURCE = 'TCPIP0::192.168.1.9::inst0::INSTR'
IDN = 'SUIN,TFG2934A,29340001,1.0'
#: Sine into 50 ohm (user's guide 5.1.10): up to this frequency, this many Vpp.
AMPLITUDE_LIMITS = ((40e6, 10.0), (100e6, 5.0), (200e6, 2.0), (300e6, 1.5))


class Generator:
    """The instrument at the other end of a PyVISA session: four channels holding their settings (an amplitude in
    Vpp, whatever ``unit`` it is said in); a command outside the guide's syntax fails the test.

    ``joined``: what it does with a setting and more behind it in one message: ``all`` of it, as measured; all, but
    answers with what stood ``before``; its ``first`` part and no more; or only the ``question`` in it.
    """

    def __init__(self, identity=None, load='5.000000E+01', joined='all'):
        self.identity, self.load, self.closed, self.writes = identity, load, False, []
        self.joined, self.messages, self.answers = joined, [], []
        #: What every message meets first: a dead link raises, a slow instrument waits.
        self.meets = lambda message: None
        self.channels = {n: {'FREQuency': 1e3, 'VOLTage': 1.0, 'unit': 'VPP', 'FSKey:FREQuency': 200.0, 'on': False}
                         for n in '1234'}

    # The session.
    def write(self, message):
        self.messages.append(message)
        assert len(message) <= 255, message
        self.meets(message)
        *settings, last = message.split(';')
        assert not any('?' in part for part in settings), message
        if '?' not in last:
            settings, last = [*settings, last], None
        if settings and self.joined == 'first':
            settings, last = settings[:1], None
        if last and self.joined in ('before', 'question'):
            self.answers.append(self.answer(last))
        if not (last and self.joined == 'question'):
            for part in settings:
                self.set(part)
        if last and self.joined not in ('before', 'question'):
            self.answers.append(self.answer(last))

    def read(self):
        if not self.answers or self.answers[0] is None:
            self.answers = self.answers[1:]
            raise TimeoutError('VI_ERROR_TMO')
        return self.answers.pop(0) + '\n'

    def query(self, message):
        self.write(message)
        return self.read()

    def clear(self):
        self.answers.clear()

    def ceiling(self, held):
        return next(limit for edge, limit in AMPLITUDE_LIMITS if max(held['FREQuency'], held['FSKey:FREQuency']) <= edge)

    def ohms(self):
        """The R of a displayed voltage's power: at high-Z it is twice what a matched load gets."""
        return 200.0 if self.load == 'INFINITY' else float(self.load)

    def displayed(self, held, vpp):
        rms = vpp / math.sqrt(8)
        return {'VPP': vpp, 'VRMS': rms, 'DBM': 10 * math.log10(rms ** 2 / self.ohms() * 1e3)}[held['unit']]

    def vpp(self, value, unit):
        return {'VPP': value, 'VRMS': value * math.sqrt(8),
                'DBM': math.sqrt(8 * self.ohms() * 1e-3 * 10 ** (value / 10))}[unit]

    def answer(self, command):
        if command == '*IDN?':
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
        if node == 'VOLTage':
            return f"{self.displayed(held, {'': held[node], 'MINimum': 1e-3, 'MAXimum': self.ceiling(held)}[edge]):.6E}"
        return f"{ {'': held[node], 'MINimum': 1e-6, 'MAXimum': 300e6}[edge]:.6E}"

    def set(self, command):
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
        held[match[2]] = self.vpp(float(match[3]), match[4]) if match[4] else float(match[3])
        held['VOLTage'] = min(held['VOLTage'], self.ceiling(held))

    def close(self):
        self.closed = True


class Prompt(SuinTfg2934aRfSource):
    """The driver as a series has it that answers at once and states no amplitude steps (a Rigol DG4000)."""

    SLOW, AMPLITUDE_STEPS = False, None


def opened(generator=None, driver=SuinTfg2934aRfSource, **config):
    """A source on ``generator``."""

    generator = generator or Generator()
    bus = types.SimpleNamespace(resource_info=lambda name: types.SimpleNamespace(resource_name=name),
                                open_resource=lambda name: generator)
    with mock.patch.object(visa, 'visa_resources', lambda: bus):
        return driver(SuinTfg2934aConfig(RESOURCE, **config)), generator


def at_the_panel(generator, **settings):
    generator.load = settings.pop('load', generator.load)
    generator.channels['1'].update(settings)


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
        generator.channels['3']['shape'] = 'SINC'  # one of the built-in ones, and no sine
        source, _ = opened(generator)
        self.assertEqual([source.tunable_values()[f'ch{n}_power'] for n in '23'], [None, None])
        self.assertEqual(source.tune('ch1_frequency', 80e6), 80e6)
        self.assertEqual(source.tune('ch2_frequency', 1e6), 1e6)
        self.assertEqual(source.tune_in_unit('ch2_power', 2.0, 'Vpp'), 2.0)
        with self.assertRaisesRegex(RuntimeError, 'waveform'):
            source.tune('ch2_power', 0.0)
        source.tune('power_high', 20.0)

    def test_what_was_changed_at_the_panel_is_never_read_or_set_by_what_stood_before(self):
        for settings, dbm in (({'unit': 'DBM', 'VOLTage': 0.2}, -10.0),
                              ({'load': 'INFINITY', 'VOLTage': 2.0}, 3.9794),  # 1 Vpp on 50 ohm
                              ({'shape': 'SQU'}, None)):
            with self.subTest(**settings):
                source, generator = opened(driver=Prompt)
                source.refresh_tunable_fields()
                at_the_panel(generator, **settings)
                source.tune('ch1_frequency', 5e6)  # its amplitude is read again
                power = {field.metadata.name: field for field in source.tunable_fields()}['ch1_power']
                (self.assertIsNone if dbm is None else lambda value: self.assertAlmostEqual(value, dbm, places=4))(power.current)
                if dbm is not None:
                    self.assertLess(power.device_limits[0], power.device_limits[1])
        # A power is set through the load that is there, and so is the window it is held to.
        source, generator = opened(driver=Prompt, power_high_dbm=5.0)
        source.refresh_tunable_fields()
        at_the_panel(generator, load='INFINITY', VOLTage=2.0)
        self.assertAlmostEqual(source.tune('ch1_power', 0.0), 0.0, places=5)
        self.assertAlmostEqual(generator.channels['1']['VOLTage'], 2 * 0.632456, places=5)  # 0.632 Vpp on 50 ohm
        at_the_panel(generator, load='5.000000E+01', VOLTage=0.632456)
        with self.assertRaisesRegex(ValueError, 'ch1_power'):
            source.tune_in_unit('ch1_power', 1.2, 'Vpp')  # 5.6 dBm into 50 ohm, and -0.5 dBm at the load before
        # A voltage goes out as given, nothing else asked; the power it is there is read when it is wanted.
        source, generator = opened(driver=Prompt)
        at_the_panel(generator, load='INFINITY')
        generator.messages.clear()
        self.assertEqual(source.tune_in_unit('ch1_power', 2.0, 'Vpp'), 2.0)
        self.assertEqual((len(generator.messages), source.known_settings()['ch1_power']), (2, None))
        self.assertAlmostEqual(source.snapshot(0.5)['values']['ch1_power'], 3.9794, places=4)

    def test_a_run_records_the_instruments_settings_and_none_of_this_programs_limits(self):
        source, _ = opened(power_high_dbm=5.0)
        for within in (None, 0.0):  # read now, and as last read
            record = source.snapshot(within)
            self.assertEqual(set(record['values']), {f'ch{n}_{kind}' for n in '1234' for kind in
                                                     ('frequency', 'fsk_hop_frequency', 'power', 'output_enabled')})
            self.assertLessEqual(set(record['units']), set(record['values']))
        self.assertEqual(source.tunable_values()['power_high'], 5.0)  # Device Control has it as before

    def shown(self, source):
        return [(field.metadata.name, field.metadata.minimum, field.metadata.maximum, field.current)
                for field in source.tunable_fields()]

    def test_a_message_is_never_asked_twice_for_what_one_says(self):
        """What it takes to open, show and set: a TFG2934A's messages are 0.30 s each."""

        source, generator = opened(Generator(IDN))
        # Its name; a channel's two frequencies, output and amplitude with its unit, load and waveform.
        self.assertEqual(len(generator.messages), 1 + 4 * 7)
        for do, messages in (
                (lambda: self.shown(source), 3 + 4 * 2),  # a sine's frequencies, as a sine's, and each amplitude's edges
                (lambda: source.tune('ch2_frequency', 232e6), [':SOURce2:FREQuency 232000000;:SOURce2:FREQuency?']),
                (lambda: self.shown(source), [':SOURce2:VOLTage?', ':SOURce2:VOLTage? MAXimum']),  # past 40 to 200 MHz
                (lambda: source.tune('ch2_frequency', 231e6), [':SOURce2:FREQuency 231000000;:SOURce2:FREQuency?']),
                (lambda: source.tune('ch2_fsk_hop_frequency', 5e6),
                 [':SOURce2:FSKey:FREQuency 5000000;:SOURce2:FSKey:FREQuency?']),
                (lambda: source.tune_in_unit('ch3_power', 125, 'mVpp'), [':SOURce3:VOLTage 0.125VPP;:SOURce3:VOLTage?']),
                (lambda: source.tune_in_unit('ch3_power', -10, 'dBm'),
                 [':SOURce3:VOLTage:UNIT DBM', ':SOURce3:VOLTage -10DBM;:SOURce3:VOLTage?']),
                (lambda: source.tune_in_unit('ch3_power', -10.05, 'dBm'), [':SOURce3:VOLTage -10.050000000000001DBM;:SOURce3:VOLTage?']),
                (lambda: source.tune('ch3_output_enabled', True), [':OUTPut3 ON;:OUTPut3?']),
                (lambda: self.shown(source), []),
                (lambda: source.snapshot(0.0), []),
                (source.refresh_tunable_fields, 4 * 9)):
            generator.messages.clear()
            do()
            self.assertEqual(generator.messages if isinstance(messages, list) else len(generator.messages), messages)
        self.assertEqual(self.shown(source), self.shown(opened(generator, Prompt)[0]))

    def test_the_core_is_asked_about_knobs_together(self):
        """The core is another process: showing the knobs asks it nothing, and a scan's editor, which says each
        power's edges and reading in every unit, once a channel for the watts and once a prefix for them all."""

        from zlc_atom.nodes.scan.editor import scan_editor_facts
        from zlc_atom.nodes.scan.plan import scan_ports_for_devices
        from zlc_plugin import services
        source, _ = opened()
        said = lambda: scan_editor_facts({}, None, scan_ports_for_devices({'rf': source}), {'rf': source})
        first = said()  # each unit's family and prefix are asked once in the process's life
        asked, call = [], services.call
        with mock.patch.object(services, 'call', side_effect=lambda operation, *a, **k: asked.append(operation) or call(operation, *a, **k)):
            self.shown(source)
            self.assertEqual(asked, [])
            self.assertEqual(said(), first)
            (power,) = [port for port in first['ports'] if port['leaf'] == 'ch1_power']
            prefixes = [symbol for symbol, family in power['families'].items() if symbol != family]
            self.assertEqual(sorted(power['limits']), sorted(power['currents']))
            self.assertEqual(asked.count('units.convert'), 4 + len(prefixes))
            self.assertEqual(asked.count('units.decimal'), 0)
            # Kept in another prefix of the instrument's own unit, a channel is asked about its reading, its edges, and
            # the three of them once a unit its law reaches (dBm, W, Vrms).
            source.units = {f'{channel}_power': 'mVpp' for channel in source.CHANNELS}
            said()
            asked.clear()
            said()
            self.assertEqual(asked.count('units.decimal'), 4 * (1 + 1 + 3))

    def test_an_amplitude_the_instrument_limits_is_what_it_says(self):
        for driver, messages in ((SuinTfg2934aRfSource, 1 + 2 + 1), (Prompt, 2)):  # told again apart; and its unit
            with self.subTest(driver=driver.__name__):
                source, generator = opened(Generator(IDN), driver)
                source.tune('ch1_frequency', 250e6)
                generator.messages.clear()
                self.assertEqual(source.tune_in_unit('ch1_power', 2.0, 'Vpp'), 1.5)
                self.assertEqual(len(generator.messages), messages)
                self.assertEqual(source.tune_in_unit('ch1_power', 1.2, 'Vpp'), 1.2)
                self.assertEqual(generator.channels['1']['VOLTage'], 1.2)

    def test_every_setting_is_read_again_only_when_asked_for_or_quickly_done(self):
        for driver, seconds, within, there in (
                (SuinTfg2934aRfSource, 7.0, 1.0, 1e3), (SuinTfg2934aRfSource, 7.0, None, 5e6), (SuinTfg2934aRfSource, 0.5, 1.0, 5e6),
                (Prompt, 7.0, 1.0, 5e6)):  # a quick one's first reading was held up
            with self.subTest(driver=driver.__name__, seconds=seconds, within=within):
                source, generator = opened(Generator(IDN), driver)
                at_the_panel(generator, FREQuency=5e6)
                source._reading_seconds = seconds
                self.assertEqual({field.metadata.name: field.current for field in source.refresh_tunable_fields(within)}['ch1_frequency'], there)

    def test_a_number_of_a_slow_instrument_is_never_taken_in_a_unit_it_is_not_in(self):
        source, generator = opened(Generator(IDN))
        source.refresh_tunable_fields()
        at_the_panel(generator, unit='DBM')
        self.assertAlmostEqual(source.tune_in_unit('ch1_power', 0.5, 'Vpp'), 0.5, places=6)
        self.assertAlmostEqual(source.known_settings()['ch1_power'], -2.0412, places=4)
        for was, now in (('VPP', 'DBM'), ('DBM', 'VPP'), ('VPP', 'VRMS'), ('VRMS', 'VPP')):
            with self.subTest(was=was, now=now):
                source, generator = opened(Generator(IDN))
                at_the_panel(generator, unit=was)
                source.refresh_tunable_fields()
                at_the_panel(generator, unit=now)
                source.tune('ch1_frequency', 50e6)
                power = {field.metadata.name: field for field in source.tunable_fields()}['ch1_power']
                self.assertAlmostEqual(power.current, 3.9794, places=4)  # 1 Vpp
                for limit, dbm in zip(power.device_limits, (-56.0206, 17.9588), strict=True):  # 1 mVpp, and 5 Vpp
                    self.assertAlmostEqual(limit, dbm, places=4)
                self.assertAlmostEqual(source.tune('ch1_power', -10.0), -10.0, places=5)
        # A power is set by the load the channel was read to have moments ago, or has now.
        generator.messages.clear()
        source.tune('ch1_power', 0.0)
        self.assertEqual(len(generator.messages), 1)
        at_the_panel(generator, load='INFINITY')
        with mock.patch.object(scpi_generator, '_LOAD_STANDS_SECONDS', 0.0):
            self.assertAlmostEqual(source.tune('ch1_power', 0.0), 0.0, places=5)
        self.assertEqual(len(generator.messages), 1 + 3)
        self.assertAlmostEqual(generator.channels['1']['VOLTage'], 2 * 0.632456, places=5)

    def test_an_instrument_that_does_less_with_a_message_is_set_and_asked_apart(self):
        for joined in ('before', 'first', 'question'):
            with self.subTest(joined=joined):
                source, generator = opened(Generator(IDN, joined=joined))
                source.tune('ch1_frequency', 1e3)  # what they are says nothing of whether it was set
                source.tune_in_unit('ch1_power', 1.0, 'Vpp')
                source.tune('ch1_output_enabled', False)
                for again in (False, True):
                    generator.messages.clear()
                    self.assertEqual(source.tune('ch2_frequency', 80e6 + 1e3 * again), 80e6 + 1e3 * again)
                    self.assertEqual(source.tune_in_unit('ch3_power', 1.005 + again, 'Vpp'), 1.005 + again)  # close to the 1 Vpp it was
                    self.assertIs(source.tune('ch4_output_enabled', not again), not again)
                    self.assertEqual([generator.channels['2']['FREQuency'], generator.channels['3']['VOLTage'], generator.channels['4']['on']],
                                     [80e6 + 1e3 * again, 1.005 + again, not again])
                    self.assertEqual(sum(';' in message for message in generator.messages), 0 if again or joined == 'first' else 3)
                for held in generator.channels.values():
                    held['on'] = True
                source.make_safe('rf')
                self.assertFalse(any(held['on'] for held in generator.channels.values()))
        # Once it has worked, one that fails is a hiccup.
        source, generator = opened(Generator(IDN))
        self.shown(source)
        for joined, messages in (('all', 1), ('first', 1 + 1 + 2), ('all', 1)):
            generator.joined = joined
            generator.messages.clear()
            self.assertEqual(source.tune('ch2_frequency', 5e6), 5e6)
            self.assertEqual(len(generator.messages), messages)

    def test_stop_all_switches_every_output_off_with_its_first_message(self):
        source, generator = opened(Generator(IDN))
        for held in generator.channels.values():
            held['on'] = True
        generator.messages.clear()
        source.make_safe('rf')
        self.assertEqual(generator.messages, [';'.join(f':OUTPut{n} OFF' for n in '1234'), *(f':OUTPut{n}?' for n in '1234')])
        self.assertFalse(any(held['on'] for held in generator.channels.values()))

    def test_stop_all_does_not_wait_for_a_reading_and_is_the_last_word(self):
        source, generator = opened(Generator(IDN))
        for held in generator.channels.values():
            held['on'] = True
        reached, go = threading.Event(), threading.Event()

        def slow(message):
            if message == ':SOURce3:VOLTage?' and not reached.is_set():
                reached.set()  # channels 1 and 2 have been read, on
                go.wait(5)
        generator.meets = slow
        reading = threading.Thread(target=source.tunable_values)
        reading.start()
        self.assertTrue(reached.wait(5))
        stopping = threading.Thread(target=source.make_safe, args=('rf',))
        stopping.start()
        go.set()
        stopping.join(5)
        self.assertFalse(any(held['on'] for held in generator.channels.values()))
        reading.join(5)
        self.assertEqual({source.known_settings()[f'ch{n}_output_enabled'] for n in '1234'}, {False})

    def test_an_output_still_waiting_to_be_switched_on_stays_off_after_stop_all(self):
        source, generator = opened(Generator(IDN))
        source._switching.acquire()  # an exchange of another output is under way
        stopped, answered = threading.Event(), []

        def on():
            try:
                with link.answering('tune ch2_output_enabled', stopped.is_set):  # as the host answers it
                    answered.append(source.tune('ch2_output_enabled', True))
            except Exception as error:
                answered.append(str(error))
        asked = threading.Thread(target=on)
        asked.start()
        while source._condition.acquire(blocking=False):
            source._condition.release()  # until the tune holds it, and so waits for the switching
            time.sleep(0.001)
        time.sleep(0.01)
        stopped.set()
        source._switching.release()
        asked.join(5)
        self.assertEqual(answered, ['tune ch2_output_enabled still waited when Stop was asked, and was not done'])
        self.assertFalse(generator.channels['2']['on'])

    def test_a_dead_link_is_told_from_an_answer_that_came_late(self):
        for identity in (None, IDN):  # one that does not say its name is asked a number
            source, generator = opened(Generator(identity))
            self.assertTrue(source.connected())
            for clears in (True, False):  # whether or not the instrument takes a device clear
                with self.subTest(identity=identity, clears=clears), \
                        mock.patch.object(generator, 'clear', generator.clear if clears else mock.Mock(side_effect=OSError)):
                    generator.answers += ['1.0', '2.0']  # the answers to questions given up on
                    self.assertTrue(source.connected())
                    self.assertEqual(source.tune('ch1_frequency', 5e6), 5e6, 'the next answer is the next question\'s')
                    if identity or clears:
                        generator.answers += [None, '1.0']  # and one that comes only later
                        self.assertTrue(source.connected())
                        self.assertEqual(source.tune('ch1_frequency', 6e6), 6e6)

        def gone(message):
            raise OSError('VI_ERROR_CONN_LOST')
        generator.meets = gone
        self.assertFalse(source.connected())
        generator.messages.clear()
        self.assertFalse(source.connected())
        self.assertEqual(generator.messages, [], 'found silent, it is not asked again at once')
        with self.assertRaises(RuntimeError) as failed:
            source.make_safe('rf')
        self.assertIn('ch4_output_enabled: OSError: VI_ERROR_CONN_LOST', str(failed.exception))
        self.assertTrue(all(source.known_settings().get(f'ch{n}_output_enabled') is None for n in '1234'))


if __name__ == '__main__':
    unittest.main()
