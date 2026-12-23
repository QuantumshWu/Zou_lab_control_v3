"""The SUIN TFG2934A driver, over the shipped VISA link, against a fake that understands only the guide's spellings
(no VISA, no instrument)."""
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
    """The instrument at the other end of a PyVISA session: four channels holding their settings; a command
    outside the guide's syntax fails the test.

    ``together`` is how several questions in one message are answered: in one line (``;`` between them), in a
    ``line`` each, only the ``first``, or None: not at all.
    """

    def __init__(self, identity=None, load='5.000000E+01', together=None):
        self.identity, self.load, self.closed, self.writes = identity, load, False, []
        self.together, self.messages, self.answers = together, [], []
        #: What every message meets first: a dead link raises, a slow instrument waits.
        self.meets = lambda message: None
        self.channels = {n: {'FREQuency': 1e3, 'VOLTage': 1.0, 'unit': 'VPP', 'FSKey:FREQuency': 200.0, 'on': False}
                         for n in '1234'}

    # The session.
    def write(self, message):
        self.messages.append(message)
        assert len(message) <= 255, message
        self.meets(message)
        parts = message.split(';')
        asked = [self.answer(part) if '?' in part else self.set(part) for part in parts]
        asked = [answer for part, answer in zip(parts, asked) if '?' in part]
        if len(parts) > 1 and asked:
            asked = {'one': [';'.join(map(str, asked))], 'line': asked, 'first': asked[:1], None: []}[self.together]
        self.answers += asked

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
        if not edge:
            return f'{held[node]:.12E}'
        if node == 'VOLTage':
            return f"{1e-3 if edge == 'MINimum' else self.ceiling(held):.6E}"
        return '1.000000E-06' if edge == 'MINimum' else '3.000000E+08'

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
        held[match[2]] = float(match[3])
        held['VOLTage'] = min(held['VOLTage'], self.ceiling(held))

    def close(self):
        self.closed = True


def opened(generator=None, *, slow=False, **config):
    """A source on ``generator``; ``slow``: an instrument whose questions take long enough to be joined."""

    generator = generator or Generator()
    bus = types.SimpleNamespace(resource_info=lambda name: types.SimpleNamespace(resource_name=name),
                                open_resource=lambda name: generator)
    with mock.patch.object(visa, 'visa_resources', lambda: bus), \
            mock.patch.object(scpi_generator, '_SLOW_QUESTION_SECONDS', -1.0 if slow else 60.0):
        return SuinTfg2934aRfSource(SuinTfg2934aConfig(RESOURCE, **config)), generator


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

    def test_what_was_changed_at_the_panel_is_never_read_or_set_by_what_stood_before(self):
        def at_the_panel(generator, **settings):
            generator.load = settings.pop('load', generator.load)
            generator.channels['1'].update(settings)
        for settings, dbm in (({'unit': 'DBM', 'VOLTage': -10.0}, -10.0),
                              ({'load': 'INFINITY', 'VOLTage': 2.0}, 3.9794),  # 1 Vpp on 50 ohm
                              ({'shape': 'SQU'}, None)):
            with self.subTest(**settings):
                source, generator = opened()
                source.refresh_tunable_fields()
                at_the_panel(generator, **settings)
                source.tune('ch1_frequency', 5e6)  # its amplitude is read again
                power = {field.metadata.name: field for field in source.tunable_fields()}['ch1_power']
                (self.assertIsNone if dbm is None else lambda value: self.assertAlmostEqual(value, dbm, places=4))(power.current)
                if dbm is not None:
                    self.assertLess(power.device_limits[0], power.device_limits[1])
        # A power is set through the load that is there, and so is the window it is held to.
        source, generator = opened(power_high_dbm=5.0)
        source.refresh_tunable_fields()
        at_the_panel(generator, load='INFINITY', VOLTage=2.0)
        self.assertAlmostEqual(source.tune('ch1_power', 0.0), 0.0)
        self.assertAlmostEqual(generator.channels['1']['VOLTage'], 2 * 0.632456, places=5)  # 0.632 Vpp on 50 ohm
        at_the_panel(generator, load='5.000000E+01', VOLTage=0.632456)
        with self.assertRaisesRegex(ValueError, 'ch1_power'):
            source.tune_in_unit('ch1_power', 1.2, 'Vpp')  # 5.6 dBm into 50 ohm, and -0.5 dBm at the load before
        # A voltage goes out as given, nothing else asked; the power it is there is read when it is wanted.
        source, generator = opened()
        at_the_panel(generator, load='INFINITY')
        generator.messages.clear()
        self.assertEqual(source.tune_in_unit('ch1_power', 2.0, 'Vpp'), 2.0)
        self.assertEqual((len(generator.messages), source.known_settings()['ch1_power']), (2, None))
        self.assertAlmostEqual(source.snapshot(0.5)['values']['ch1_power'], 3.9794, places=4)

    def shown(self, source):
        return [(field.metadata.name, field.metadata.minimum, field.metadata.maximum, field.current)
                for field in source.tunable_fields()]

    def test_a_slow_instrument_is_asked_several_things_in_one_message(self):
        """Open, show, set and Stop all, in as few messages as they fit -- however its answers are laid out."""

        plain, _ = opened(Generator(IDN))
        for together in ('one', 'line'):
            with self.subTest(answers=together):
                source, generator = opened(Generator(IDN, together=together), slow=True)
                self.assertEqual(len(generator.messages), 5)  # its name, the try, and 28 settings in three
                self.assertEqual(self.shown(source), self.shown(plain))
                self.assertEqual(len(generator.messages), 7)  # what bounds them
                generator.messages.clear()
                self.assertEqual(source.tune('ch2_frequency', 80e6), 80e6)
                self.assertEqual(source.tune_in_unit('ch3_power', 125, 'mVpp'), 125)
                self.assertEqual(generator.messages, [':SOURce2:FREQuency 80000000;:SOURce2:FREQuency?',
                                                      ':SOURce3:VOLTage 0.125VPP;:SOURce3:VOLTage?'])
                self.shown(source)  # only what the frequency moved and the power the voltage is, with what they are stated in
                self.assertEqual(generator.messages[2:], [
                    ':SOURce2:VOLTage:UNIT?;:OUTPut2:LOAD?;:SOURce2:FUNCtion?;'
                    ':SOURce2:VOLTage?;:SOURce2:VOLTage? MINimum;:SOURce2:VOLTage? MAXimum;'
                    ':SOURce3:VOLTage:UNIT?;:OUTPut3:LOAD?;:SOURce3:FUNCtion?;:SOURce3:VOLTage?'])
                for held in generator.channels.values():
                    held['on'] = True
                source.make_safe('rf')
                self.assertEqual(len(generator.messages), 4)
                self.assertFalse(any(held['on'] for held in generator.channels.values()))

    def test_an_instrument_that_answers_one_question_at_a_time_is_asked_so(self):
        plain, _ = opened(Generator(IDN))
        for together in ('first', None):
            with self.subTest(answers=together):
                source, generator = opened(Generator(IDN, together=together), slow=True)
                self.assertEqual(self.shown(source), self.shown(plain))
                self.assertEqual(source.tune('ch2_frequency', 80e6), 80e6)
                self.assertEqual([message for message in generator.messages if ';' in message],
                                 [':SOURce1:VOLTage:UNIT?;:SOURce1:FREQuency?'])  # tried once, at the open

    def test_a_message_of_several_that_fails_is_asked_one_by_one(self):
        source, generator = opened(Generator(IDN, together='one'), slow=True)
        self.shown(source)
        for megahertz, joined_after in ((1, True), (2, False)):  # once may be chance
            generator.together = None
            self.assertEqual(source.tune('ch2_frequency', megahertz * 1e6), megahertz * 1e6)
            generator.together = 'one'
            generator.messages.clear()
            source.tune('ch2_frequency', 5e6)
            self.assertEqual(len(generator.messages) == 1, joined_after)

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
