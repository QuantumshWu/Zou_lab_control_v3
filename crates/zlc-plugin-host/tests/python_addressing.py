"""The addressing card (Biaozhang PXIED01GXZ) over the in-memory card: no DLL is loaded, no card is touched."""
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / 'science' / 'src'))
from zlc_atom.devices.addressing import AddressingCard, AddressingCardError
from zlc_atom.devices.addressing.config import AwgConfig, CardConfig, Tone, awg_issues
from zlc_atom.devices.addressing.editor import EDITOR_COMMANDS, NOTICE
from zlc_atom.devices.addressing.vendor_csv import format_csv, parse_csv
from zlc_atom.devices.simulation.addressing import InMemoryPxie
from zlc_atom.devices.simulation.addressing.device_types import DEVICE_TYPES as VIRTUAL_TYPES

TABLE = pathlib.Path(__file__).resolve().parent / 'addressing_hardware_config_10.csv'
COMMANDS = {command.name: command.handler for command in EDITOR_COMMANDS}


def card(backend=None, **options):
    backend = backend or InMemoryPxie()
    opened = AddressingCard(backend, card_id=0x170000, wait=lambda seconds: None, **options)
    opened.open()
    return opened, backend


def command(name, adapter, **params):
    return COMMANDS['editor_' + name](adapter, **params)


class VendorTable(unittest.TestCase):
    def test_the_lab_table_reads_and_writes_back_byte_for_byte(self):
        data = TABLE.read_bytes()
        rows, layout, notes = parse_csv(data)
        self.assertEqual(notes, {})
        self.assertEqual(len(rows), 49)
        self.assertEqual([row.index for row in rows], list(range(49)))
        tone = rows[5]
        self.assertEqual((tone.frequency_hz, tone.amplitude, tone.phase, tone.segments, tone.active), (100563990, 865, 5396, 501, True))
        self.assertFalse(rows[0].active)
        self.assertEqual(tone.sequence_amplitude[:3], (830, 1220, 1525))
        self.assertEqual(tone.sequence_ids[:3], (0, 1, 2))
        self.assertEqual(rows[0].segments, 0)
        self.assertTrue(layout.bom)
        self.assertIsNone(layout.pad_to)
        self.assertEqual(format_csv(rows, layout), data)

    def test_a_spreadsheet_padded_table_keeps_its_padding(self):
        lines = TABLE.read_bytes().decode('utf-8-sig').split('\r\n')[:-1]
        width = max(len(line.split(',')) for line in lines)
        padded = '﻿' + '\r\n'.join(line + ',' * (width - len(line.split(','))) for line in lines) + '\r\n'
        rows, layout, _notes = parse_csv(padded.encode('utf-8'))
        self.assertEqual(layout.pad_to, width)
        self.assertEqual(rows, parse_csv(TABLE.read_bytes())[0])
        self.assertEqual(format_csv(rows, layout), padded.encode('utf-8'))

    def test_sequence_enable_is_whether_a_tone_has_a_sequence_and_a_row_that_says_otherwise_is_told(self):
        rows, layout, notes = parse_csv('h\r\n0,1,100,5,0,2,0,9,0,1,8,0\r\n1,2,200,6,0,\r\n1,3,300,7,0,1,0,4,0\r\n'.encode())
        self.assertEqual([row.segments for row in rows], [0, 0, 1])
        self.assertIn('重排使能 is 0, so its 2 segments were not loaded', notes[1])
        self.assertIn('written back as 0', notes[2])
        self.assertNotIn(3, notes)
        self.assertEqual(format_csv(rows, layout), 'h\r\n0,1,100,5,0,\r\n0,2,200,6,0,\r\n1,3,300,7,0,1,0,4,0\r\n'.encode())
        opened, _backend = card()
        opened.editor.open(None)
        with tempfile.TemporaryDirectory() as folder:
            source = pathlib.Path(folder) / 'table.csv'
            source.write_bytes('h\r\n0,1,100,5,0,2,0,9,0,1,8,0\r\n'.encode())
            state = command('import_csv', opened, awg=0, path=str(source))
        self.assertIn('not loaded', state['awgs'][0]['rows'][0]['note'])
        self.assertEqual(state['status_word'], 'warning')

    def test_a_table_the_vendor_program_would_misread_is_refused(self):
        with self.assertRaisesRegex(ValueError, 'header'):
            parse_csv(b'0,1,100,0,0,\r\n')
        with self.assertRaisesRegex(ValueError, 'appears twice'):
            parse_csv('h\r\n0,1,100,0,0,\r\n0,1,200,0,0,\r\n'.encode())
        with self.assertRaisesRegex(ValueError, 'must be empty'):
            parse_csv('h\r\n1,1,100,0,0,1,0,5,0,7\r\n'.encode())
        with self.assertRaisesRegex(ValueError, 'whole number'):
            parse_csv('h\r\n1,1,100,0,0,2,0,5,0\r\n'.encode())


class Card(unittest.TestCase):
    def test_open_follows_the_vendor_program_and_leaves_the_outputs_off(self):
        opened, backend = card(clock_mode='external', clock_mhz=10)
        names = backend.names()
        self.assertEqual(names[:7], ['Card_Find', 'Card_Close', 'Card_Open', 'ClockCard_REFCLK_Freq',
                                     'ClockCard_REFCLK_Mode', 'Clock_Sync_End', 'setParams'])
        self.assertEqual(backend.calls[3], ('ClockCard_REFCLK_Freq', 0x170000, 10))
        self.assertEqual(backend.calls[4], ('ClockCard_REFCLK_Mode', 0x170000, 1))
        self.assertEqual(backend.calls[6], ('setParams', 0x170000, 0, 0, 0))
        self.assertTrue(opened.safe)
        self.assertEqual(set(backend.amplitudes(0x170000, 0).values()), {0})
        self.assertEqual(len(backend.amplitudes(0x170000, 1)), 64)

    def test_a_card_not_found_is_named_with_the_cards_that_were_and_none_is_opened(self):
        backend = InMemoryPxie(cards=(0x070000, 0x0A0000))
        with self.assertRaises(AddressingCardError) as raised:
            card(backend)
        self.assertIn('0x070000 (bus 7), 0x0A0000 (bus 10)', str(raised.exception))
        self.assertNotIn('Card_Open', backend.names())

    def test_a_failed_call_says_its_code_in_the_vendors_words_and_closes_the_card(self):
        backend = InMemoryPxie()
        backend.fail['Clock_Sync_End'] = -2
        with self.assertRaisesRegex(AddressingCardError, r'Clock_Sync_End returned -2: the card could not be initialised \(初始化板卡失败\)'):
            card(backend)
        self.assertEqual(backend.names()[-1], 'Card_Close')
        self.assertFalse(backend.open)

    def test_write_programs_every_tone_then_the_sequence_and_waits_for_the_trigger(self):
        opened, backend = card()
        rows = (Tone(3, 80_000_000, 1000, 7, (0, 1, 2), (100, 200, 300), (0, 4, 8)),
                Tone(1, 90_000_000, 500, 0))
        config = CardConfig((AwgConfig(0, rows, segment_ticks=250, segment_count=3), AwgConfig(1)))
        del backend.calls[:]
        opened.write(config)
        awg0 = [call for call in backend.calls if len(call) > 2 and call[2] == 0]
        names = [call[0] for call in awg0]
        self.assertEqual(names[:2], ['ra_stop', 'awg_rst'])
        self.assertEqual(names[2:66], ['ssb_param_set'] * 64)
        self.assertEqual(names[66:68], ['ssb_param_init', 'ssb_run'])
        self.assertEqual(names[68:132], ['ra_param_set'] * 64)
        self.assertEqual(awg0[-2:], [('awg_sequency_num_set', 0x170000, 0, 2), ('awg_sequency_time_set', 0x170000, 0, 250)])
        self.assertIn(('ssb_param_set', 0x170000, 0, 3, 80_000_000, 1000, 7), awg0)
        self.assertIn(('ssb_param_set', 0x170000, 0, 0, 0, 0, 0), awg0)
        self.assertIn(('ra_param_set', 0x170000, 0, 3, 1, 3, (0, 1, 2), (100, 200, 300), (0, 4, 8)), awg0)
        self.assertIn(('ra_param_set', 0x170000, 0, 1, 0, 0, (), (), ()), awg0, 'a tone without a sequence has ra_en 0')
        self.assertIn(('ra_param_set', 0x170000, 0, 2, 0, 0, (), (), ()), awg0)
        self.assertNotIn('awg_sequency_num_set', [call[0] for call in backend.calls if len(call) > 2 and call[2] == 1])
        self.assertEqual(opened.armed, [True, False])
        self.assertFalse(opened.safe)
        self.assertTrue(opened.holds_saved())
        opened.all_off()
        self.assertFalse(opened.holds_saved())
        self.assertEqual(set(backend.amplitudes(0x170000, 0).values()), {0})
        self.assertEqual({key: value[0] for key, value in backend.sequences.items()}, dict.fromkeys(backend.sequences, 0))


class Validation(unittest.TestCase):
    def test_every_segment_sum_is_checked_not_only_the_initial_one(self):
        # Initial amplitudes 10000 + 10000: fine before the trigger; in segment 1 they reach 20000 + 15000.
        rows = (Tone(0, 1, 10000, 0, (0, 1, 2), (10000, 20000, 0), (0, 0, 0)),
                Tone(1, 2, 10000, 0, (0, 1, 2), (10000, 15000, 0), (0, 0, 0)))
        config = AwgConfig(0, rows, segment_count=3)
        self.assertEqual(config.amplitude_sum, 20000)
        self.assertEqual(config.amplitude_peak(), (35000, 1))
        self.assertTrue(any('35000 in segment 1' in issue for issue in awg_issues(config, 64)))
        opened, backend = card()
        writes = len(backend.calls)
        with self.assertRaisesRegex(ValueError, 'in segment 1, more than 32767'):
            opened.write(CardConfig((config, AwgConfig(1))))
        self.assertEqual(len(backend.calls), writes, 'nothing reaches the card')
        # Only the played segments count, and a tone without a sequence keeps its initial amplitude.
        self.assertEqual(AwgConfig(0, rows, segment_count=1).amplitude_peak(), (20000, None))
        steady = Tone(2, 3, 15000)
        self.assertEqual(AwgConfig(0, rows + (steady,), segment_count=3).amplitude_peak(), (50000, 1))

    def test_tone_numbers_segments_and_lengths_are_refused_not_cut(self):
        def issues(*rows, count=0):
            return ' | '.join(awg_issues(AwgConfig(0, rows, segment_count=count), 64))
        self.assertIn('must be 0..63', issues(Tone(64)))
        self.assertIn('differ in length', issues(Tone(0, 1, 0, 0, (0, 1), (0,), (0, 0)), count=1))
        self.assertIn('at most 4096', issues(Tone(0, 1, 0, 0, tuple(range(4097)), (0,) * 4097, (0,) * 4097), count=1))
        self.assertIn('segments played must be 1..2', issues(Tone(0, 1, 0, 0, (0, 1), (0, 0), (0, 0)), count=3))
        self.assertIn('no tone has a sequence', issues(Tone(0), count=2))
        self.assertEqual(issues(Tone(0, 1, 0, 0, (0, 1), (0, 0), (0, 0)), count=2), '')
        self.assertEqual(awg_issues(AwgConfig(0, (Tone(100),)), 128), [])


class Editor(unittest.TestCase):
    def setUp(self):
        self.card, self.backend = card()
        self.notices = []
        self.card.editor.open(lambda name, value: self.notices.append((name, value)) or True)

    def test_the_state_carries_the_contract(self):
        state = command('state', self.card)
        for key in ('open', 'device', 'status', 'status_word', 'error', 'dirty', 'safe', 'write_enabled', 'saved_digest',
                    'draft_digest', 'board', 'awgs', 'limits', 'hardware_checks', 'catalog'):
            self.assertIn(key, state)
        self.assertEqual(set(state['board']) >= {'card_id', 'bus', 'opened', 'clock_mode', 'clock_mhz', 'tone_mode', 'temperature_c'}, True)
        self.assertEqual(state['board']['card_id'], '0x170000')
        self.assertEqual(state['board']['bus'], 23)
        self.assertEqual(state['limits'], {'channels': 64, 'segments': 4096, 'amplitude_limit': 32767})
        awg = state['awgs'][1]
        for key in ('awg', 'label', 'trigger_input', 'rows', 'segment_ticks', 'segment_count', 'amplitude_sum',
                    'amplitude_peak_sum', 'amplitude_peak_segment', 'amplitude_limit', 'armed', 'safe', 'issues'):
            self.assertIn(key, awg)
        self.assertEqual((awg['label'], awg['trigger_input']), ('AWG1 (DAC2)', 'DIO8'))
        self.assertEqual(self.notices[0][0], NOTICE)
        self.assertIn('catalog', self.notices[0][1])

    def test_import_edit_write_and_export(self):
        with tempfile.TemporaryDirectory() as folder:
            source = pathlib.Path(folder) / 'hardware_config_10.csv'
            source.write_bytes(TABLE.read_bytes())
            state = command('import_csv', self.card, awg=0, path=str(source))
            awg = state['awgs'][0]
            self.assertEqual((len(awg['rows']), awg['source'], awg['segment_count']), (49, 'hardware_config_10.csv', 501))
            self.assertEqual(awg['rows'][5], {'index': 5, 'frequency_hz': 100563990, 'amplitude': 865, 'phase': 5396,
                                              'segments': 501, 'active': True, 'site': None, 'note': None})
            self.assertTrue(state['dirty'])
            sequence = command('sequence', self.card, awg=0, index=5)['sequence']
            self.assertEqual((len(sequence['amplitude']), sequence['amplitude'][:2]), (501, [830, 1220]))
            self.assertEqual(self.notices[-1][1], {'sequence': sequence})
            state = command('set_rows', self.card, awg=0, rows=[{'index': 0, 'frequency_hz': 1000}, {'index': 60, 'amplitude': 7},
                                                                 {'index': 1, 'site': [2, 3]}])
            rows = {row['index']: row for row in state['awgs'][0]['rows']}
            self.assertEqual((rows[0]['frequency_hz'], rows[60]['amplitude'], rows[1]['site']), (1000, 7, [2, 3]))
            command('set_rows', self.card, awg=0, rows=[{'index': 60, 'remove': True}, {'index': 0, 'frequency_hz': 105149765}])
            command('set_timing', self.card, awg=0, segment_ticks=125)
            state = command('write', self.card)
            self.assertFalse(state['dirty'])
            self.assertEqual(state['awgs'][0]['armed'], True)
            self.assertEqual(self.backend.timing[(0x170000, 0)], {'num': 500, 'time': 125})
            self.assertEqual(self.card.saved.awg(0).row(1).site, (2, 3))
            target = pathlib.Path(folder) / 'out.csv'
            command('export_csv', self.card, awg=0, path=str(target))
            self.assertEqual(target.read_bytes(), TABLE.read_bytes(), 'the vendor table survives import, edits undone and export')
            state = command('safe', self.card)
            self.assertTrue(state['safe'] and state['dirty'] and not state['awgs'][0]['armed'])
            command('set_rows', self.card, awg=1, rows=[{'index': 0, 'amplitude': 9}])
            state = command('revert', self.card)
            self.assertEqual(state['awgs'][1]['rows'], [])

    def test_frequencies_sites_and_refusals(self):
        state = command('fill_frequencies', self.card, awg=1, start_hz=70_000_000, spacing_hz=500_000, first=0, count=6)
        self.assertEqual([row['frequency_hz'] for row in state['awgs'][1]['rows']], [70_000_000 + k * 500_000 for k in range(6)])
        state = command('map_sites', self.card, awg=1, rows=2, cols=3, order='serpentine')
        self.assertEqual([row['site'] for row in state['awgs'][1]['rows']], [[0, 0], [0, 1], [0, 2], [1, 2], [1, 1], [1, 0]])
        with self.assertRaisesRegex(ValueError, 'must be 0..63'):
            command('set_rows', self.card, awg=1, rows=[{'index': 64}])
        self.assertEqual(command('state', self.card)['status_word'], 'error')
        command('set_rows', self.card, awg=1, rows=[{'index': 0, 'amplitude': 20000}, {'index': 1, 'amplitude': 20000}])
        state = command('state', self.card)
        self.assertFalse(state['write_enabled'])
        self.assertEqual(state['awgs'][1]['amplitude_peak_sum'], 40000)
        with self.assertRaisesRegex(ValueError, 'before the trigger'):
            command('write', self.card)
        with self.assertRaisesRegex(RuntimeError, 'no sequence waiting'):
            command('trigger_once', self.card, awg=0)

    def test_trigger_once_and_stop_leave_the_output_unarmed(self):
        command('set_rows', self.card, awg=0, rows=[{'index': 0, 'amplitude': 100}])
        self.card.editor.draft = self.card.editor.draft.with_awg(AwgConfig(0, (Tone(0, 5, 100, 0, (0,), (50,), (0,)),), segment_count=1))
        command('write', self.card)
        state = command('trigger_once', self.card, awg=0)
        self.assertEqual(self.backend.calls[-1], ('ra_run', 0x170000, 0))
        self.assertFalse(state['awgs'][0]['armed'])
        state = command('stop', self.card, awg=0)
        self.assertEqual(self.backend.names()[-2:], ['ra_stop', 'awg_rst'])

    def test_the_virtual_type_opens_the_same_card(self):
        declared, = VIRTUAL_TYPES
        self.assertEqual(declared.control_window, 'addressing-editor')
        opened = declared.factory('addressing_1', {'card_id': '0x070000', 'clock_mode': 'internal', 'clock_mhz': 125, 'tone_mode': '1x128'})
        try:
            self.assertEqual((opened.card_id, opened.channels, opened.identity), (0x070000, 128, 'virtual-addressing:addressing_1'))
        finally:
            opened.close()


if __name__ == '__main__':
    unittest.main()
