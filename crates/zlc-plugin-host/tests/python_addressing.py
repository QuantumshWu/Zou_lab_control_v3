"""The addressing card (Biaozhang PXIED01GXZ) over the in-memory card: no DLL is loaded, no card is touched."""
import ctypes
import json
from dataclasses import replace
import types
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / 'science' / 'src'))
from zlc_atom.devices.addressing import AddressingCard, AddressingCardError
from zlc_atom.devices.addressing.compile import card_phase_changes, compile_awg, phases_from_card
from zlc_atom.devices.addressing.config import AwgConfig, CardConfig, Gate, Repeat, Shape, Tone, config_from_json, config_json
from zlc_atom.devices.addressing.editor import EDITOR_COMMANDS, NOTICE, parse_shape_text
from zlc_atom.devices.addressing.vendor_csv import export_table, import_table, parse_csv
from zlc_atom.devices.simulation.addressing import VIRTUAL_PCI, InMemoryPxie
from zlc_atom.devices.simulation.addressing.device_types import DEVICE_TYPES as VIRTUAL_TYPES

TABLE = pathlib.Path(__file__).resolve().parent / 'addressing_hardware_config_10.csv'
COMMANDS = {command.name: command.handler for command in EDITOR_COMMANDS}
#: The pretend chassis most tests open: card 0x170000 (bus 23) and 0x070000 (bus 7).
TEST_CARDS = (0x170000, 0x070000)
FLAT = Shape('flat', (1.0,), 8)
RAMP = Shape('ramp', (0.5, 1.0, 0.25), 8, (0, 100, 200))


def card(backend=None, **options):
    backend = backend or InMemoryPxie(TEST_CARDS)
    opened = AddressingCard(backend, card_id=0x170000, wait=lambda seconds: None, **options)
    opened.open()
    return opened, backend


def command(verb, adapter, **params):
    return COMMANDS['editor_' + verb](adapter, **params)


def compiled_peak(data, tone):
    row, = [row for row in parse_csv(data)[0] if row.index == tone]
    return row.amplitudes


def roundtrip(data, name='table.csv', segment_ns=4):
    config, shapes, notes, _idle_dropped = import_table(data, 0, name, segment_ns)
    compiled = compile_awg(config, shapes, 64)
    return export_table(compiled, config.layout), config, shapes, notes, compiled


def as_exported(data):
    """What a vendor table exports after its import, derived from the table by the rules alone:
    every tone's 幅度 (column 4, the level before the trigger) is 0, since it is never taken as idle; every sequence
    ends with one all-zero segment (the card holds its last one), so its 组数 is one more and it gains the cells
    ``序列号, 0, phase`` where the phase change returns the tone to 0 (minus the sum of the row's changes); a padded
    table is padded to its new longest line.  Every other byte as it was.  (For tables whose rows all import: a row
    with segments under 重排使能 0 is not loaded.)"""
    text = data.decode('utf-8')
    bom = text.startswith('\ufeff')
    text = text[1:] if bom else text
    newline = '\r\n' if '\r\n' in text else '\n'
    final = text.endswith(newline)
    lines = [line.split(',') for line in (text[:-len(newline)] if final else text).split(newline)]
    widths = {len(cells) for cells in lines}
    padded = len(widths) == 1
    out = []
    for number, cells in enumerate(lines):
        if number == 0:
            out.append(cells[:max(k for k, cell in enumerate(cells) if cell or k == 0) + 1] if padded else cells)
            continue
        count = int(cells[5]) if len(cells) > 5 and cells[5] else 0
        cells = cells[:6 + 3 * count] if count else cells[:6]
        cells[3] = '0'
        if count:
            changes = [int(cell) for cell in cells[8::3]]
            cells[5] = str(count + 1)
            cells += [str(count), '0', str(-sum(changes))]
        out.append(cells)
    if padded:
        width = max(max(widths), *(len(cells) for cells in out))
        out = [cells + [''] * (width - len(cells)) for cells in out]
    body = newline.join(','.join(cells) for cells in out) + (newline if final else '')
    return (('\ufeff' if bom else '') + body).encode('utf-8')


class VendorTable(unittest.TestCase):
    def test_the_lab_table_imports_as_tones_shapes_and_gates_and_exports_byte_for_byte(self):
        data = TABLE.read_bytes()
        exported, config, shapes, notes, compiled = roundtrip(data, 'hardware_config_10.csv', 1000)
        self.assertEqual(notes, {})
        self.assertEqual(len(config.tones), 49)
        self.assertEqual(compile_awg(config, shapes, 64).grid_ns, 1000)
        self.assertEqual([shape.name for shape in shapes][:2], ['hardware_config_10.csv#5', 'hardware_config_10.csv#6'])
        self.assertEqual(len(shapes), 6)
        self.assertEqual((shapes[0].sample_ns, len(shapes[0].samples_amplitude), max(shapes[0].samples_amplitude)), (1000, 501, 1.0))
        self.assertEqual(config.program[:2], (Gate((5,), 'hardware_config_10.csv#5', max(compiled_peak(data, 5)), 0, 0, False),
                                              Gate((6,), 'hardware_config_10.csv#6', max(compiled_peak(data, 6)), 0, 0, True)))
        self.assertTrue(compiled.ok, compiled.issues)
        # The table's longest sequence and the all-zero segment that ends every program.
        self.assertEqual(compiled.segment_count, max(len(row.ids) for row in parse_csv(data)[0]) + 1)
        self.assertEqual(compiled.sequences[5][0][:3], (830, 1220, 1525))
        # The 幅度 column is never idle: every tone dark before the trigger, and only that column changes on export.
        self.assertTrue(import_table(data, 0, 'hardware_config_10.csv', 1000)[3], 'the table had a lit tone')
        self.assertEqual({tone.idle for tone in config.tones}, {0})
        self.assertNotEqual(exported, data)
        self.assertEqual(exported, as_exported(data))

    def test_a_spreadsheet_padded_table_with_phases_keeps_its_bytes(self):
        lines = TABLE.read_bytes().decode('utf-8-sig').split('\r\n')[:-1]
        # The lab's other table: every segment carries a phase value, every line padded to the longest.
        lines = [line if not line.startswith('1,') else ','.join(cell if k < 6 or (k - 6) % 3 != 2 else '5396'
                                                                for k, cell in enumerate(line.split(','))) for line in lines]
        width = max(len(line.split(',')) for line in lines)
        padded = ('﻿' + '\r\n'.join(line + ',' * (width - len(line.split(','))) for line in lines) + '\r\n').encode()
        exported, config, shapes, _notes, compiled = roundtrip(padded)
        self.assertEqual(config.layout.pad_to, width)
        self.assertEqual(shapes[0].samples_phase[:3], (5396, 10792, 16188), 'phase values read as per-segment changes')
        self.assertEqual(compiled.sequences[5][1][:3], (5396, 5396, 5396))
        self.assertEqual(exported, as_exported(padded))

    def test_sequence_enable_is_whether_a_tone_has_a_sequence_and_a_row_that_says_otherwise_is_told(self):
        data = 'h\r\n0,1,100,5,0,2,0,9,0,1,8,0\r\n1,2,200,6,0,\r\n1,3,300,7,0,2,0,4,0,1,0,0\r\n'.encode()
        exported, config, shapes, notes, _compiled = roundtrip(data)
        self.assertIn('重排使能 is 0, so its 2 segments were not loaded', notes[1])
        self.assertIn('written back as 0', notes[2])
        self.assertNotIn(3, notes)
        self.assertEqual([shape.name for shape in shapes], ['table.csv#3'])
        self.assertEqual(exported, 'h\r\n0,1,100,0,0,\r\n0,2,200,0,0,\r\n1,3,300,0,0,3,0,4,0,1,0,0,2,0,0\r\n'.encode())

    def test_a_table_the_vendor_program_would_misread_is_refused(self):
        with self.assertRaisesRegex(ValueError, 'header'):
            parse_csv(b'0,1,100,0,0,\r\n')
        with self.assertRaisesRegex(ValueError, 'appears twice'):
            parse_csv('h\r\n0,1,100,0,0,\r\n0,1,200,0,0,\r\n'.encode())
        with self.assertRaisesRegex(ValueError, 'must be empty'):
            parse_csv('h\r\n1,1,100,0,0,1,0,5,0,7\r\n'.encode())
        with self.assertRaisesRegex(ValueError, 'whole number'):
            parse_csv('h\r\n1,1,100,0,0,2,0,5,0\r\n'.encode())
        with self.assertRaisesRegex(ValueError, 'multiple of 4 ns'):
            import_table(TABLE.read_bytes(), 0, 't.csv', 6)


class Compile(unittest.TestCase):
    def awg(self, program, tones=(Tone(0, 1, 0), Tone(1, 2, 0), Tone(2, 3, 0)), shapes=(FLAT, RAMP)):
        return compile_awg(AwgConfig(0, tones, tuple(program)), shapes, 64)

    def test_gates_land_on_the_grid_after_their_gaps_with_the_row_before_and_repeated(self):
        compiled = self.awg([Gate((0,), 'ramp', 1000, 7, 16),
                             Gate((1, 2), 'flat', 2000, with_previous=True),
                             Repeat(2, (Gate((2,), 'flat', 300, gap_ns=8),))])
        self.assertTrue(compiled.ok, compiled.issues)
        # 8 ns segments; ramp: 3 samples of 8 ns from 16 ns; flat with it; then twice 8 ns gap + 8 ns pulse.
        # The block follows the row before and those started with it: after the ramp's end at 40 ns.
        # The block's last pulse ends on 300, held by the card after the sequence: one all-zero segment ends it.
        self.assertEqual(compiled.segment_count, 10)
        self.assertEqual(compiled.sequences[0][0], (0, 0, 500, 1000, 250, 0, 0, 0, 0, 0))
        self.assertEqual(phases_from_card(compiled.sequences[0][1]), (0, 0, 7, 107, 207, 0, 0, 0, 0, 0))
        self.assertEqual(compiled.sequences[1][0], (0, 0, 2000, 0, 0, 0, 0, 0, 0, 0))
        self.assertEqual(compiled.sequences[2][0], (0, 0, 2000, 0, 0, 0, 300, 0, 300, 0))
        lanes = {lane['tone']: lane['spans'] for lane in compiled.lanes()}
        self.assertEqual([(span['start_ns'], span['end_ns']) for span in lanes[2]], [(16, 24), (48, 56), (64, 72)])
        self.assertEqual([span.iteration for span in compiled.spans if span.tone == 2], [None, 0, 1])
        self.assertEqual(lanes[2][1], {'start_ns': 48, 'end_ns': 56, 'shape': 'flat', 'scale': 300, 'phase': 0, 'item_path': [2, 0]})
        self.assertEqual(compiled.summary()['duration_ns'], 80)
        self.assertEqual((compiled.peak_sum, compiled.peak_segment), (4500, 2))

    def test_every_program_ends_with_one_all_zero_segment(self):
        down = Shape('down', (1.0, 0.0), 8)
        ends_high = self.awg([Gate((0,), 'flat', 500)])
        self.assertEqual((ends_high.segment_count, ends_high.sequences[0][0]), (2, (500, 0)))
        ends_low = self.awg([Gate((0,), 'ramp', 400), Gate((1,), 'down', 300, with_previous=True)], shapes=(FLAT, RAMP, down))
        self.assertEqual((ends_low.segment_count, ends_low.sequences[0][0], ends_low.sequences[1][0]),
                         (4, (200, 400, 100, 0), (300, 0, 0, 0)))
        ends_at_zero = self.awg([Gate((0,), 'down', 300)], shapes=(down,))
        self.assertEqual((ends_at_zero.segment_count, ends_at_zero.sequences[0][0]), (3, (300, 0, 0)), 'whatever the gate ends on')
        self.assertEqual(self.awg([Gate((0,), 'flat', 7, phase=9)]).sequences[0][1], (9, -9), 'the phase returns to 0 too')
        fits = compile_awg(AwgConfig(0, (Tone(0),), (Gate((0,), 'long', 1),)), (Shape('long', (1.0,) * 4095, 8),), 64)
        self.assertEqual((fits.ok, fits.segment_count), (True, 4096))
        full = compile_awg(AwgConfig(0, (Tone(0),), (Gate((0,), 'long', 1),)), (Shape('long', (1.0,) * 4096, 8),), 64)
        self.assertIn("grid 8 ns is set by AWG0 (DAC1)'s shape 'long' (8 ns samples); 4097 segments (32768 ns and the all-zero one that ends "
                      "the program) > 4096", ' | '.join(full.issues))
        self.assertEqual(self.awg([]).segment_count, 0, 'no program, no sequence')

    def test_the_grid_is_the_greatest_common_divisor_of_what_the_program_plays(self):
        from zlc_atom.devices.addressing.compile import program_grid

        self.assertEqual(program_grid([]), (0, ''))
        self.assertEqual(program_grid([(1000, "shape 'a' (1000 ns samples)")]), (1000, "set by shape 'a' (1000 ns samples)"))
        self.assertEqual(program_grid([(12, 'a'), (8, 'b'), (8, 'c')])[0], 4)
        self.assertEqual(program_grid([(12, 'a'), (8, 'b')])[1], 'set by the common divisor of a, b')
        pi, wait = Shape('pi', (1.0,) * 3, 20), Shape('wait', (0.5,), 100)
        cases = [([Gate((0,), 'pi', 100)], 20),                                     # one shape: its spacing
                 ([Gate((0,), 'pi', 100), Gate((1,), 'wait', 100, gap_ns=40)], 20),   # gcd(20, 100, 40)
                 ([Gate((0,), 'wait', 100), Gate((1,), 'wait', 100, gap_ns=60)], 20),  # gcd(100, 60)
                 ([Gate((0,), 'wait', 100), Gate((1,), 'wait', 100, gap_ns=0)], 100),  # a zero gap sets nothing
                 ([Gate((0,), 'wait', 100), Gate((1,), 'pi', 100, gap_ns=8, with_previous=True)], 20),  # an unused gap neither
                 ([], 0)]
        for program, grid in cases:
            compiled = self.awg(program, shapes=(pi, wait))
            self.assertTrue(compiled.ok, compiled.issues)
            self.assertEqual(compiled.grid_ns, grid, program)
        empty = self.awg([], shapes=(pi, wait))
        self.assertEqual((empty.segment_count, empty.sequences, empty.grid_set_by), (0, {}, ''))
        # The same waveform on the derived grid as on any finer one: a 100 ns sample is 5 segments of 20 ns.
        mixed = self.awg([Gate((0,), 'wait', 100), Gate((1,), 'pi', 100, gap_ns=40)], shapes=(pi, wait))
        self.assertEqual(mixed.sequences[0][0][:5], (50,) * 5)
        self.assertEqual(mixed.segment_count, 5 + 2 + 3 + 1)

    def test_a_grid_too_fine_for_4096_segments_says_what_set_it(self):
        wait = Shape('wait', (1.0,) * 250, 1000)
        compiled = self.awg([Gate((0,), 'wait', 100), Gate((1,), 'wait', 100, gap_ns=1004)], shapes=(wait,))
        issue = ' | '.join(compiled.issues)
        self.assertIn('grid 4 ns is set by the common divisor of', issue)
        self.assertIn('gap 1004 ns in AWG0 (DAC1) row 2', issue)
        self.assertIn('125252 segments (501004 ns and the all-zero one that ends the program)', issue)
        self.assertIn('> 4096', issue)

    def test_a_spacing_that_is_not_whole_card_ticks_is_refused(self):
        from zlc_atom.devices.addressing.config import shape_from_samples

        with self.assertRaisesRegex(ValueError, "a sample every 6 ns; the card's segments are whole numbers of 4 ns"):
            shape_from_samples('odd', (1.0,), 6)
        self.assertEqual(shape_from_samples('even', (1.0,), 8).sample_ns, 8)

    def test_the_grid_is_at_most_the_cards_longest_segment_of_1023_ticks(self):
        from zlc_atom.devices.addressing.compile import longest_segment_ticks

        self.assertEqual([longest_segment_ticks(ticks) for ticks in (250, 1023, 1024, 625_000, 1031, 2 * 1031)], [250, 1023, 512, 1000, 1, 2])
        # A gcd within 1023 ticks is the grid as it is.
        within = self.awg([Gate((0,), 'wait', 100)], shapes=(Shape('wait', (1.0,), 4092),))
        self.assertEqual((within.grid_ns, within.grid_set_by), (4092, "set by AWG0 (DAC1)'s shape 'wait' (4092 ns samples)"))
        # A longer gcd is divided down to its largest divisor within 1023 ticks: a sample spans several segments, exactly.
        long = self.awg([Gate((0,), 'wait', 100)], shapes=(Shape('wait', (0.5, 1.0), 2_500_000),))
        self.assertTrue(long.ok, long.issues)
        self.assertEqual(long.grid_ns, 4000)
        self.assertIn('the gcd 2500000 ns divided down to 4000 ns', long.grid_set_by)
        self.assertEqual(long.segment_count, 2 * 625 + 1)
        self.assertEqual(long.sequences[0][0][:625], (50,) * 625)
        self.assertEqual(long.sequences[0][0][625:1250], (100,) * 625)
        self.assertEqual(long.segment_ticks, 1000, "what awg_sequency_time_set is given")
        self.assertEqual(long.duration_ns, 1251 * 4000)

    def test_a_gcd_that_is_a_large_prime_of_ticks_falls_to_a_small_divisor_and_says_the_longest_sequence(self):
        # 1031 ticks is prime: the only divisor within 1023 is 1 tick, so 1000 samples need 1031000 segments.
        prime = self.awg([Gate((0,), 'odd', 100)], shapes=(Shape('odd', (1.0,) * 1000, 4 * 1031),))
        issue = ' | '.join(prime.issues)
        self.assertEqual(prime.grid_ns, 4)
        self.assertIn('the gcd 4124 ns divided down to 4 ns', issue)
        self.assertIn('1031001 segments', issue)
        self.assertIn('at most 4096 segments of at most 4092 ns, 16.76 ms', issue)
        # The lab's case: a program of about 10 s is longer than any sequence the card plays.
        ten_seconds = self.awg([Gate((0,), 'slow', 100)], shapes=(Shape('slow', (1.0,) * 4, 2_500_000_000),))
        self.assertIn('16.76 ms', ' | '.join(ten_seconds.issues))
        self.assertFalse(ten_seconds.ok)

    def test_both_outputs_play_on_the_cards_one_grid(self):
        from zlc_atom.devices.addressing.compile import compile_card

        twelve, eight = Shape('twelve', (1.0,), 12), Shape('eight', (0.5, 1.0), 8)
        config = CardConfig((AwgConfig(0, (Tone(0),), (Gate((0,), 'twelve', 300),)),
                             AwgConfig(1, (Tone(0),), (Gate((0,), 'eight', 200, gap_ns=16),))), (twelve, eight))
        alone = [compile_awg(awg, config.shapes, 64).grid_ns for awg in config.awgs]
        self.assertEqual(alone, [12, 8], 'each alone would have its own')
        first, second = compile_card(config, 64)
        self.assertEqual((first.grid_ns, second.grid_ns), (4, 4), 'gcd(12, 8, 16)')
        self.assertEqual(first.grid_set_by, second.grid_set_by)
        self.assertIn("AWG0 (DAC1)'s shape 'twelve' (12 ns samples)", first.grid_set_by)
        self.assertIn("AWG1 (DAC2)'s shape 'eight' (8 ns samples)", first.grid_set_by)
        self.assertEqual(first.sequences[0][0], (300, 300, 300, 0))
        self.assertEqual(second.sequences[0][0], (0, 0, 0, 0, 100, 100, 200, 200, 0))
        idle_only = compile_card(CardConfig((AwgConfig(0, (Tone(0),), (Gate((0,), 'twelve', 300),)), AwgConfig(1, (Tone(1, 5, 7),))),
                                            (twelve,)), 64)[1]
        self.assertEqual((idle_only.segment_count, idle_only.sequences), (0, {}), 'an output with no program has no sequence')

    def test_a_tone_no_gate_plays_keeps_its_initial_amplitude_and_has_no_sequence(self):
        compiled = self.awg([Gate((0,), 'flat', 100)], tones=(Tone(0, 1, 50), Tone(1, 2, 40)))
        self.assertEqual(set(compiled.sequences), {0})
        self.assertEqual((compiled.peak_sum, compiled.peak_segment), (140, 0))

    def test_no_interpolation_no_overlap_and_every_reason_is_given(self):
        compiled = self.awg([Gate((0,), 'flat', 100), Gate((0,), 'ramp', 100, with_previous=True),
                             Gate((1,), 'flat', 100, gap_ns=6), Gate((5,), 'nothing', 100)])
        issues = ' | '.join(compiled.issues)
        self.assertIn('row 3: its gap of 6 ns is not a whole number of 4 ns', issues)
        self.assertIn("row 4: no shape named 'nothing'", issues)
        self.assertIn('tone 5 is not in the table', issues)
        self.assertIn('AWG0 (DAC1) tone 0: row 2 starts at 0 ns, before row 1 ends', issues)
        self.assertEqual(compiled.sequences, {})

    def test_every_segment_sum_is_checked_not_only_the_initial_one(self):
        tones = (Tone(0, 1, 10000), Tone(1, 2, 10000))
        compiled = self.awg([Gate((0,), 'ramp', 20000), Gate((1,), 'ramp', 15000, with_previous=True)], tones=tones)
        self.assertEqual((compiled.peak_sum, compiled.peak_segment), (35000, 1))
        self.assertIn('add up to 35000 in segment 1, more than 32767', ' | '.join(compiled.issues))
        opened, backend = card()
        before = len(backend.calls)
        config = CardConfig((AwgConfig(0, tones, (Gate((0,), 'ramp', 20000), Gate((1,), 'ramp', 15000, with_previous=True))), AwgConfig(1)),
                            (RAMP,))
        with self.assertRaisesRegex(ValueError, 'in segment 1, more than 32767'):
            opened.write(config)
        self.assertEqual(len(backend.calls), before, 'nothing reaches the card')
        initial = self.awg([], tones=(Tone(0, 1, 20000), Tone(1, 2, 20000)))
        self.assertIn('40000 before the trigger', ' | '.join(initial.issues))

    def test_the_card_holds_at_most_4096_segments(self):
        long = Shape('long', (1.0,) * 4097, 8)
        compiled = compile_awg(AwgConfig(0, (Tone(0),), (Gate((0,), 'long', 1),)), (long,), 64)
        self.assertIn('4098 segments', ' | '.join(compiled.issues))

    def test_phase_changes_are_said_in_one_place_and_invert(self):
        self.assertEqual(card_phase_changes((10, 10, 30, 0)), (10, 0, 20, -30))
        self.assertEqual(phases_from_card(card_phase_changes((10, 10, 30, 0))), (10, 10, 30, 0))

    def test_the_saved_form_reads_back_the_same(self):
        config = CardConfig((AwgConfig(0, (Tone(0, 5, 6, 7, 'atom A'),), (Repeat(3, (Gate((0,), 'ramp', 9, 1, 8),)),), 's.csv'), AwgConfig(1)),
                            (RAMP, FLAT))
        document = json.loads(json.dumps(config_json(config)))
        self.assertEqual(config_from_json(document), config)
        self.assertNotIn('label', document['awgs'][1])


class Card(unittest.TestCase):
    def test_open_finds_opens_clocks_and_leaves_the_outputs_off(self):
        opened, backend = card(clock_mode='external', clock_mhz=10)
        # The vendor program's open and clock buttons, call for call: no PC_Reset, no setParams.
        self.assertEqual(backend.calls[:7], [('Card_Find',), ('Card_Close', 0x170000), ('Card_Open', 0x170000),
                                             ('ClockCard_REFCLK_Freq', 0x170000, 10), ('ClockCard_REFCLK_Mode', 0x170000, 1),
                                             ('Clock_Sync_End', 0x170000), ('Card_ReadTemp', 0x170000)])
        self.assertFalse({'PC_Reset', 'setParams', 'awg_sequency_time_set'} & set(backend.names()))
        self.assertFalse(any('PC_Reset' in check or '128' in check for check in opened.editor.state()['hardware_checks']))
        self.assertTrue(opened.safe)
        self.assertEqual(set(backend.amplitudes(0x170000, 0).values()), {0})
        self.assertEqual(len(backend.amplitudes(0x170000, 1)), 64)

    def test_a_temperature_at_absolute_zero_is_no_reading(self):
        opened, backend = card()
        self.assertEqual(opened.board()['temperature_c'], 41.5)
        backend.temperature_c = -273.15
        self.assertIsNone(opened.read_temperature())
        self.assertIsNone(opened.board()['temperature_c'])
        opened.editor.open(None)
        self.assertEqual(command('refresh', opened)['status'], 'Card read: no temperature reading')

    def test_a_card_not_found_is_named_with_the_cards_that_were_and_none_is_opened(self):
        backend = InMemoryPxie(cards=(0x070000, 0x0A0000))
        with self.assertRaises(AddressingCardError) as raised:
            card(backend)
        self.assertIn('0x070000 (bus 7), 0x0A0000 (bus 10)', str(raised.exception))
        self.assertNotIn('Card_Open', backend.names())

    def test_a_failed_call_says_its_code_in_the_vendors_words_and_closes_the_card(self):
        backend = InMemoryPxie(TEST_CARDS)
        backend.fail['Clock_Sync_End'] = -2
        with self.assertRaisesRegex(AddressingCardError, r'Clock_Sync_End returned -2: the card could not be initialised \(初始化板卡失败\)'):
            card(backend)
        self.assertEqual(backend.names()[-1], 'Card_Close')
        self.assertFalse(backend.open)

    def test_the_timing_exports_answer_their_value_and_only_a_negative_answer_fails(self):
        # The lab's card answered awg_sequency_num_set(500) with 500; the vendor program discards both answers.
        opened, backend = card()
        config = CardConfig((AwgConfig(0, (Tone(3, 80_000_000, 0),), (Gate((3,), 'ramp', 400),)), AwgConfig(1)),
                            (Shape('ramp', (0.5, 1.0, 0.25), 1000),))
        opened.write(config)
        self.assertEqual((backend.timing[(0x170000, 0)], backend.segment_ticks[0x170000]), ({'num': 3}, 250))
        self.assertEqual(opened.armed, [True, False])
        backend.fail['awg_sequency_num_set'] = -3
        with self.assertRaisesRegex(AddressingCardError, r'awg_sequency_num_set returned -3'):
            opened.write(config)

    def test_write_programs_every_tone_then_the_compiled_sequences_and_waits_for_the_trigger(self):
        opened, backend = card()
        config = CardConfig((AwgConfig(0, (Tone(3, 80_000_000, 1000, 7), Tone(1, 90_000_000, 500)), (Gate((3,), 'ramp', 400),)),
                             AwgConfig(1)), (Shape('ramp', (0.5, 1.0, 0.25), 1000),))
        del backend.calls[:]
        opened.write(config)
        # The vendor program's buttons, in its order, nothing stopped or reset first: per output every tone's
        # ssb_param_set, ssb_param_init, ssb_run, every tone's ra_param_set, awg_sequency_num_set (when a sequence is
        # loaded); then the card's one segment length, once.
        names = backend.names()
        tones = ['ssb_param_set'] * 64 + ['ssb_param_init', 'ssb_run'] + ['ra_param_set'] * 64
        self.assertEqual(names, tones + ['awg_sequency_num_set'] + tones + ['awg_sequency_time_set'])
        self.assertEqual([call[2] for call in backend.calls[:-1]], [0] * 131 + [1] * 130, 'AWG0 first, then AWG1')
        self.assertEqual(backend.calls[-1], ('awg_sequency_time_set', 0x170000, 0, 250))
        self.assertFalse({'PC_Reset', 'setParams', 'ra_stop', 'awg_rst', 'ra_param_init'} & set(names))
        awg0 = [call for call in backend.calls if call[2] == 0 and call[0] != 'awg_sequency_time_set']
        names = [call[0] for call in awg0]
        self.assertEqual(names[0:64], ['ssb_param_set'] * 64)
        self.assertEqual(names[64:66], ['ssb_param_init', 'ssb_run'])
        self.assertEqual(names[66:130], ['ra_param_set'] * 64)
        self.assertEqual(awg0[-1], ('awg_sequency_num_set', 0x170000, 0, 3))
        self.assertIn(('ssb_param_set', 0x170000, 0, 3, 80_000_000, 1000, 7), awg0)
        self.assertIn(('ssb_param_set', 0x170000, 0, 0, 0, 0, 0), awg0)
        self.assertIn(('ra_param_set', 0x170000, 0, 3, 1, 4, (0, 1, 2, 3), (200, 400, 100, 0), (0, 0, 0, 0)), awg0)
        self.assertIn(('ra_param_set', 0x170000, 0, 1, 0, 0, (), (), ()), awg0, 'a tone no gate plays has ra_en 0')
        self.assertNotIn('awg_sequency_num_set', [call[0] for call in backend.calls if len(call) > 2 and call[2] == 1])
        self.assertEqual(opened.armed, [True, False])
        self.assertTrue(opened.holds_saved())
        opened.all_off()
        self.assertFalse(opened.holds_saved())
        self.assertEqual(set(backend.amplitudes(0x170000, 0).values()), {0})
        self.assertEqual({key: value[0] for key, value in backend.sequences.items()}, dict.fromkeys(backend.sequences, 0))


class Editor(unittest.TestCase):
    def setUp(self):
        self.card, self.backend = card()
        self.notices = []
        self.card.editor.open(lambda name, value: self.notices.append((name, value)) or True)
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)

    def file(self, name, data):
        path = pathlib.Path(self.folder.name) / name
        path.write_bytes(data)
        return str(path)

    def test_the_state_carries_the_contract(self):
        state = command('state', self.card)
        for key in ('open', 'device', 'status', 'status_word', 'error', 'dirty', 'safe', 'write_enabled', 'saved_digest',
                    'board', 'awgs', 'shapes', 'limits', 'hardware_checks', 'catalog'):
            self.assertIn(key, state)
        self.assertEqual((state['board']['card_id'], state['board']['bus']), ('0x170000', 23))
        self.assertEqual(state['limits'], {'channels': 64, 'segments': 4096, 'amplitude_limit': 32767})
        awg = state['awgs'][1]
        self.assertEqual(set(state['board']), {'location', 'card_id', 'bus', 'opened', 'clock_mode', 'clock_mhz', 'temperature_c'})
        self.assertEqual(state['catalog'], {'editor_kind': 'addressing', 'tick_ns': 4, 'files': state['catalog']['files']})
        for key in ('awg', 'label', 'trigger_input', 'tones', 'program', 'repeat', 'compiled',
                    'lanes', 'amplitude_limit', 'armed', 'safe'):
            self.assertIn(key, awg)
        self.assertEqual(set(awg['compiled']), {'ok', 'issues', 'duration_ns', 'segments_used', 'segments_limit', 'peak_sum',
                                                'peak_segment'})
        self.assertIn('grid_ns', state)
        self.assertIn('grid_set_by', state)
        self.assertEqual((awg['label'], awg['trigger_input']), ('AWG1 (DAC2)', 'DIO8 (or DIO6: both outputs)'))
        self.assertEqual(self.notices[0][0], NOTICE)
        self.assertIn('catalog', self.notices[0][1])

    def test_every_notice_carries_the_catalog(self):
        command('set_tones', self.card, awg=0, tones=[{'index': 0, 'frequency_hz': 1, 'idle': 0, 'phase': 0, 'label': ''}])
        command('fill_frequencies', self.card, awg=1, start_hz=70_000_000, spacing_hz=1, first=0, count=2)
        self.card.make_safe('addressing')
        self.assertEqual(len(self.notices), 3, "open and two edits; All off of a card already off changes nothing")
        for name, value in self.notices:
            self.assertEqual((name, set(value)), (NOTICE, {'state', 'catalog'}))
            self.assertEqual(value['catalog'], self.notices[0][1]['catalog'])

    def test_import_write_and_export_the_lab_table(self):
        source = self.file('hardware_config_10.csv', TABLE.read_bytes())
        state = command('import_csv', self.card, awg=0, path=source, segment_ns=1000)
        awg = state['awgs'][0]
        self.assertEqual((len(awg['tones']), awg['compiled']['segments_used'], state['grid_ns']), (49, 501 + 1, 1000), "the table's 501 segments and the all-zero one")
        self.assertEqual(awg['tones'][5], {'index': 5, 'frequency_hz': 100563990, 'idle': 0, 'phase': 5396, 'label': '', 'note': None})
        self.assertIn("the file's 幅度 column (pre-trigger level) was not loaded: idle is 0 for every tone", state['status'])
        self.assertEqual(state['status_word'], 'warning')
        self.assertEqual(awg['lanes'][5]['spans'][0]['end_ns'], 501_000)
        self.assertEqual([shape['name'] for shape in state['shapes']][:2], ['hardware_config_10.csv#5', 'hardware_config_10.csv#6'])
        self.assertEqual(state['shapes'][0]['used_by'], ['AWG0 (DAC1) row 1'])
        self.assertTrue(state['dirty'])
        state = command('set_tones', self.card, awg=0, tones=[{'index': 0, 'frequency_hz': 1000, 'idle': 0, 'phase': 3865, 'label': 'atom A'},
                                                             {'index': 60, 'frequency_hz': 0, 'idle': 7, 'phase': 0, 'label': ''}])
        tones = {tone['index']: tone for tone in state['awgs'][0]['tones']}
        self.assertEqual((tones[0]['frequency_hz'], tones[0]['label'], tones[60]['idle']), (1000, 'atom A', 7))
        command('set_tones', self.card, awg=0, tones=[{'index': 60, 'remove': True},
                                                      {'index': 0, 'frequency_hz': 105149765, 'idle': 0, 'phase': 3865, 'label': ''}])
        state = command('write', self.card)
        self.assertFalse(state['dirty'])
        self.assertTrue(state['awgs'][0]['armed'])
        self.assertEqual((self.backend.timing[(0x170000, 0)], self.backend.segment_ticks[0x170000]), ({'num': 501}, 250))
        target = pathlib.Path(self.folder.name) / 'out.csv'
        command('export_csv', self.card, awg=0, path=str(target))
        self.assertEqual(target.read_bytes(), as_exported(TABLE.read_bytes()), 'import, edits undone (a label is not in the table) and export')
        state = command('safe', self.card)
        self.assertTrue(state['safe'] and state['dirty'] and not state['awgs'][0]['armed'])
        command('set_tones', self.card, awg=1, tones=[{'index': 0, 'frequency_hz': 1, 'idle': 9, 'phase': 0, 'label': ''}])
        self.assertEqual(command('revert', self.card)['awgs'][1]['tones'], [])

    def test_shapes_program_and_refusals(self):
        command('fill_frequencies', self.card, awg=1, start_hz=70_000_000, spacing_hz=500_000, first=0, count=3)
        state = command('import_shape', self.card, path=self.file('gauss.txt', b'amplitude,phase\n0.5,0\n1,10\n0.5,20\n'), sample_ns=8)
        shape, = state['shapes']
        self.assertEqual((shape['name'], shape['samples_amplitude'], shape['samples_phase'], shape['duration_ns']),
                         ('gauss', [0.5, 1.0, 0.5], [0, 10, 20], 24))
        program = [{'tones': [0, 1], 'shape': 'gauss', 'scale': 1000}, {'repeat': 2, 'items': [{'tones': [2], 'shape': 'gauss', 'scale': 500, 'gap_ns': 8}]}]
        state = command('set_program', self.card, awg=1, items=json.dumps(program))
        compiled = state['awgs'][1]['compiled']
        self.assertTrue(compiled['ok'], compiled['issues'])
        self.assertEqual((compiled['duration_ns'], state['grid_ns'], compiled['peak_sum']), (96, 8, 2000))
        self.assertEqual(state['grid_set_by'], "set by AWG1 (DAC2)'s shape 'gauss' (8 ns samples), gap 8 ns in AWG1 (DAC2) row 2, gate 1")
        self.assertEqual(state['awgs'][1]['program'][1]['repeat'], 2)
        with self.assertRaisesRegex(ValueError, 'played by AWG1 \\(DAC2\\) row 1, AWG1 \\(DAC2\\) row 2'):
            command('remove_shape', self.card, name='gauss')
        state = command('rename_shape', self.card, name='gauss', new_name='pi')
        self.assertEqual(state['awgs'][1]['program'][0]['shape'], 'pi')
        program[1]['items'][0]['gap_ns'] = 10
        state = command('set_program', self.card, awg=1, items=json.dumps([dict(program[0], shape='pi'), {'repeat': 2, 'items': [dict(program[1]['items'][0], shape='pi')]}]))
        self.assertIn('its gap of 10 ns is not a whole number of 4 ns', ' | '.join(state['awgs'][1]['compiled']['issues']))
        self.assertFalse(state['write_enabled'])
        with self.assertRaisesRegex(ValueError, 'not a whole number'):
            command('write', self.card)
        self.assertEqual(command('state', self.card)['status_word'], 'error')
        with self.assertRaisesRegex(ValueError, 'JSON text'):
            command('set_program', self.card, awg=1, items=[])
        with self.assertRaisesRegex(ValueError, 'blocks are not nested'):
            command('set_program', self.card, awg=1, items=json.dumps([{'repeat': 2, 'items': [{'repeat': 2, 'items': []}]}]))
        with self.assertRaisesRegex(ValueError, 'must be 0..63'):
            command('set_tones', self.card, awg=1, tones=[{'index': 64, 'frequency_hz': 1, 'idle': 0, 'phase': 0, 'label': ''}])
        with self.assertRaisesRegex(ValueError, 'a tone row is whole'):
            command('set_tones', self.card, awg=1, tones=[{'index': 1, 'frequency_hz': 1}])
        with self.assertRaisesRegex(RuntimeError, 'no sequence loaded'):
            command('trigger_once', self.card, awg=0)

    def test_a_shape_of_a_name_already_here_is_reused_when_the_same_and_named_apart_when_not(self):
        source = self.file('hardware_config_10.csv', TABLE.read_bytes())
        command('import_csv', self.card, awg=0, path=source, segment_ns=1000)
        before = command('state', self.card)
        self.assertTrue(before['awgs'][0]['compiled']['ok'])
        # The same table into the other output at the same segment: the same shapes, reused.
        state = command('import_csv', self.card, awg=1, path=source, segment_ns=1000)
        self.assertEqual(len(state['shapes']), 6)
        self.assertIn('6 shapes were already here', state['status'])
        # At another segment duration: other shapes, which never change the ones AWG0 plays.
        state = command('import_csv', self.card, awg=1, path=source, segment_ns=500)
        self.assertEqual(len(state['shapes']), 12)
        self.assertEqual(state['awgs'][1]['program'][0]['shape'], 'hardware_config_10.csv#5 (2)')
        kept = {shape['name']: shape for shape in state['shapes']}['hardware_config_10.csv#5']
        self.assertEqual(kept, {**before['shapes'][0], 'used_by': ['AWG0 (DAC1) row 1']}, 'the shape AWG0 plays is unchanged')
        self.assertTrue(state['awgs'][0]['compiled']['ok'], 'AWG0 still compiles as before')
        # One grid for the card: AWG1's 500 ns shapes make it 500 ns for AWG0 too, which plays the same waveform on it.
        self.assertEqual((before['grid_ns'], state['grid_ns']), (1000, 500))
        self.assertEqual(state['awgs'][0]['compiled']['segments_used'], 2 * 501 + 1)
        self.assertEqual(state['status_word'], 'warning')
        state = command('import_shape', self.card, path=self.file('pulse.txt', b'0.5\n1\n'), sample_ns=8, name='hardware_config_10.csv#5')
        self.assertEqual(state['shapes'][-1]['name'], 'hardware_config_10.csv#5 (3)')

    def test_a_shape_is_the_same_by_its_content_whatever_it_is_called(self):
        source = self.file('hardware_config_10.csv', TABLE.read_bytes())
        command('import_csv', self.card, awg=0, path=source, segment_ns=1000)
        command('import_csv', self.card, awg=1, path=source, segment_ns=500)
        # Imported again at either duration: every shape is one already here (under its "(2)" name too).
        for awg, segment_ns in ((1, 500), (0, 1000), (1, 500)):
            state = command('import_csv', self.card, awg=awg, path=source, segment_ns=segment_ns)
            self.assertEqual(len(state['shapes']), 12)
        self.assertEqual(state['awgs'][1]['program'][0]['shape'], 'hardware_config_10.csv#5 (2)')
        self.assertTrue(all(awg['compiled']['ok'] for awg in state['awgs']))
        pulse = self.file('pulse.txt', b'0.5\n1\n')
        state = command('import_shape', self.card, path=pulse, sample_ns=8, name='pi')
        state = command('import_shape', self.card, path=self.file('again.txt', b'0.5\n1\n'), sample_ns=8, name='other')
        self.assertEqual([shape['name'] for shape in state['shapes']].count('pi'), 1)
        self.assertNotIn('other', [shape['name'] for shape in state['shapes']])
        self.assertIn("already here: that one is used", state['status'])
        state = command('import_shape', self.card, path=pulse, sample_ns=4, name='pi')
        self.assertIn('pi (2)', [shape['name'] for shape in state['shapes']], 'other spacing: other content')

    def test_shape_files(self):
        self.assertEqual(parse_shape_text(b'0\n2\n4\n'), ((0.0, 0.5, 1.0), None, 4.0))
        with self.assertRaisesRegex(ValueError, 'negative'):
            parse_shape_text(b'0.5\n-1\n')
        with self.assertRaisesRegex(ValueError, 'on every line'):
            parse_shape_text(b'0.5,1\n0.5\n')

    def test_trigger_once_starts_a_sequence_that_repeats_until_all_off_and_there_is_no_stop(self):
        command('import_shape', self.card, path=self.file('f.txt', b'1\n'), sample_ns=4)
        command('set_tones', self.card, awg=0, tones=[{'index': 0, 'frequency_hz': 5, 'idle': 0, 'phase': 0, 'label': ''}])
        command('set_program', self.card, awg=0, items=json.dumps([{'tones': [0], 'shape': 'f', 'scale': 50}]))
        command('write', self.card)
        self.assertIn('waits for DIO7 (or DIO6: both outputs)', command('state', self.card)['status'])
        self.assertFalse(command('state', self.card)['awgs'][0]['playing'])
        state = command('trigger_once', self.card, awg=0)
        self.assertEqual(self.backend.calls[-1], ('ra_run', 0x170000, 0))
        # One start, and the card repeats the sequence until All off (the lab's card after the vendor's one ra_run).
        self.assertEqual((state['awgs'][0]['armed'], state['awgs'][0]['playing'], state['awgs'][1]['playing']), (True, True, False))
        self.assertIn('AWG0 (DAC1) started: it repeats its sequence until All off', state['status'])
        self.assertEqual(self.card.snapshot()['state'], 'playing (repeats until All off)')
        state = command('safe', self.card)
        self.assertEqual((state['awgs'][0]['armed'], state['awgs'][0]['playing']), (False, False))
        # Switching off is All off alone: a sequencer reset left the tones' idle level playing on the card.
        self.assertNotIn('editor_stop', COMMANDS)

    def test_trigger_both_starts_both_outputs_at_once_with_ra_run_double(self):
        command('import_shape', self.card, path=self.file('f.txt', b'1\n'), sample_ns=4)
        with self.assertRaisesRegex(RuntimeError, 'no output has a sequence loaded'):
            command('trigger_both', self.card)
        for awg in (0, 1):
            command('set_tones', self.card, awg=awg, tones=[{'index': 0, 'frequency_hz': 5, 'idle': 0, 'phase': 0, 'label': ''}])
        command('set_program', self.card, awg=0, items=json.dumps([{'tones': [0], 'shape': 'f', 'scale': 50}]))
        command('write', self.card)
        state = command('trigger_both', self.card)
        # The vendor program's 两维同时重排: one call for both outputs, what the DIO6 input does.
        self.assertEqual(self.backend.calls[-1], ('ra_runDouble', 0x170000))
        self.assertNotIn('ra_run', self.backend.names())
        self.assertEqual([(awg['armed'], awg['playing']) for awg in state['awgs']], [(True, True), (False, False)])
        self.assertIn('Both outputs started: each repeats its sequence until All off', state['status'])
        self.assertEqual(self.card.snapshot()['state'], 'playing (repeats until All off)')
        self.assertIn('editor_trigger_both', COMMANDS)

    def test_the_virtual_type_opens_the_same_card(self):
        declared, = VIRTUAL_TYPES
        self.assertEqual(declared.control_window, 'addressing-editor')
        opened = declared.factory('addressing_1', {'location': VIRTUAL_PCI[1].location, 'clock_mode': 'internal', 'clock_mhz': 125})
        try:
            self.assertEqual((opened.card_id, opened.channels, opened.identity), (0x1A0000, 64, 'virtual-addressing:addressing_1'))
        finally:
            opened.close()


class RealCard(unittest.TestCase):
    """The ctypes driver over a stand-in for the DLL's functions (the vendor DLL is never loaded here)."""

    def library(self):
        import ctypes
        from zlc_atom.devices.addressing.biaozhang_pxied01.driver import PxieLibrary

        calls = []

        class Function:
            def __init__(self, name, answer=0):
                self.name, self.answer = name, answer

            def __call__(self, *args):
                calls.append((self.name, args))
                return self.answer(*args) if callable(self.answer) else self.answer

        def find(ids):
            ids[0], ids[1] = 0x170000, 0x070000
            return 2

        def temperature(card, value):
            ctypes.cast(value, ctypes.POINTER(ctypes.c_float)).contents.value = 40.25
            return 0

        class Dll:
            def __getattr__(self, name):
                answer = {'Card_Find': find, 'Card_ReadTemp': temperature, 'Card_Close': None}.get(name, 0)
                function = Function(name, answer)
                setattr(self, name, function)
                return function

        library = PxieLibrary.__new__(PxieLibrary)
        library._dll, library.description = Dll(), 'stand-in'
        return library, calls

    def test_the_driver_passes_the_dlls_arguments_as_the_vendor_declares_them(self):
        library, calls = self.library()
        self.assertEqual(library.Card_Find(), (2, (0x170000, 0x070000)))
        self.assertEqual(library.Card_ReadTemp(0x170000), (0, 40.25))
        library.ra_param_set(0x170000, 1, 5, 1, 3, (0, 1, 2), (7, 8, 9), (0, -1, 2))
        name, args = calls[-1]
        self.assertEqual(args[:5], (0x170000, 1, 5, 1, 3))
        self.assertEqual([len(array) for array in args[5:]], [4096] * 3)
        self.assertEqual((list(args[6][:4]), list(args[7][:3])), ([7, 8, 9, 0], [0, -1, 2]))
        with self.assertRaisesRegex(ValueError, '3 entries'):
            library.ra_param_set(0x170000, 1, 5, 1, 3, (0, 1), (7, 8), (0, 1))

    def test_two_cards_never_enter_the_dll_at_once(self):
        # Two cards opened together in one process: the second Card_Find answered -2 (2026-11-30).
        import threading
        import time
        from zlc_atom.devices.addressing.biaozhang_pxied01.driver import OneAtATime

        inside, overlaps = [0], []

        class Dll:
            def Card_Open(self, card):
                inside[0] += 1
                overlaps.append(inside[0])
                time.sleep(0.01)
                inside[0] -= 1
                return 0

        dll = OneAtATime(Dll())
        threads = [threading.Thread(target=dll.Card_Open, args=(card,)) for card in (0x130000, 0x1A0000, 0x170000)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(overlaps, [1, 1, 1])

    def test_the_driver_refuses_a_segment_longer_than_1023_ticks_or_more_than_4096_segments(self):
        from zlc_atom.devices.addressing.biaozhang_pxied01.driver import _SIGNATURES

        library, calls = self.library()
        self.assertEqual(library.awg_sequency_time_set(0x170000, 0, 1023), 0)
        self.assertEqual(library.awg_sequency_num_set(0x170000, 0, 4095), 0)
        for ticks in (0, 1024):
            with self.assertRaisesRegex(ValueError, r'takes 1\.\.1023 ticks'):
                library.awg_sequency_time_set(0x170000, 0, ticks)
        with self.assertRaisesRegex(ValueError, r'takes 0\.\.4095'):
            library.awg_sequency_num_set(0x170000, 0, 4096)
        self.assertEqual([name for name, _args in calls], ['awg_sequency_time_set', 'awg_sequency_num_set'], 'nothing refused reached the DLL')
        # Exports the vendor program never calls are not declared either.
        self.assertFalse({'PC_Reset', 'setParams'} & set(_SIGNATURES))
        self.assertEqual(_SIGNATURES['ra_runDouble'][1], (ctypes.c_int,))

    def test_the_signatures_are_the_vendor_programs_declarations(self):
        from zlc_atom.devices.addressing.biaozhang_pxied01.driver import _SIGNATURES

        self.assertEqual(len(_SIGNATURES['ssb_param_set'][1]), 6)
        self.assertEqual(len(_SIGNATURES['ra_param_set'][1]), 8)
        self.assertIsNone(_SIGNATURES['Card_Close'][0])

    def test_a_dll_that_is_not_there_or_not_the_addressing_build_is_said_so(self):
        from zlc_atom.devices.addressing.biaozhang_pxied01.driver import DriverMissing, PxieLibrary

        with self.assertRaisesRegex(DriverMissing, 'absolute path'):
            PxieLibrary('pxie.dll')
        with self.assertRaisesRegex(DriverMissing, 'is not at'):
            PxieLibrary(str(pathlib.Path(tempfile.gettempdir()) / 'no-such-folder' / 'pxie.dll'))

    def chassis(self, cards):
        """Two Biaozhang cards whose buses Windows numbers as ``cards`` says: {location: bus}."""
        from zlc_atom.devices.addressing.location import PciCard

        return tuple(PciCard(location, bus, 0, 0, 'OK') for location, bus in cards.items())

    def test_windows_answer_gives_each_card_its_location_and_card_id(self):
        from zlc_atom.devices.addressing.biaozhang_pxied01.pnp import parse_cards
        from zlc_atom.devices.addressing.location import row_name

        cards, unlocated = parse_cards([
            {'id': 'PCI\\VEN_10EE&DEV_8025\\4&1', 'status': 'OK', 'bus': 19, 'address': 0x00020001,
             'paths': ['PCIROOT(0)#PCI(1C04)#PCI(0000)#PCI(0800)#PCI(0000)', 'ACPI(_SB_)#ACPI(PC00)#ACPI(RP05)#PCI(0000)']},
            {'id': 'PCI\\VEN_10EE&DEV_8025\\4&2', 'status': 'OK', 'bus': 26, 'address': None, 'paths': None}])
        self.assertEqual((cards[0].location, cards[0].card_id), ('PCIROOT(0)#PCI(1C04)#PCI(0000)#PCI(0800)#PCI(0000)', 0x130201))
        self.assertEqual(len(unlocated), 1)
        # The row's name, and its saved file's: a short digest of the location alone, whatever its bus.
        self.assertEqual(row_name(cards[0].location), 'addressing_44f8a8')
        self.assertEqual(row_name(cards[0].location.lower()), 'addressing_44f8a8')
        self.assertNotEqual(row_name(VIRTUAL_PCI[1].location), row_name(VIRTUAL_PCI[0].location))

    def test_a_row_opens_the_card_at_its_location_whatever_its_bus_is_today(self):
        from unittest import mock
        from zlc_atom.devices.addressing.biaozhang_pxied01 import device_types

        here, there = VIRTUAL_PCI[0].location, VIRTUAL_PCI[1].location
        values = {'dll_path': 'x', 'location': here, 'clock_mode': 'internal', 'clock_mhz': 125}
        for buses in ({here: 0x13, there: 0x1A}, {here: 0x1A, there: 0x13}):
            backend = InMemoryPxie(cards=(0x130000, 0x1A0000))
            with mock.patch.object(device_types, '_library', return_value=backend), \
                    mock.patch.object(device_types, '_pci_cards', return_value=self.chassis(buses)):
                opened = device_types._factory('addressing_1', values)
            self.assertEqual([call for call in backend.calls if call[0] == 'Card_Open'], [('Card_Open', buses[here] << 16)])
            self.assertEqual((opened.board()['location'], opened.board()['bus']), (here, buses[here]))
            self.assertEqual(opened.device_info()['card'], f"0x{buses[here]:02X}0000 (bus {buses[here]}, this open)")
            opened.close()

    def test_a_location_windows_does_not_report_opens_nothing_and_names_every_card(self):
        from unittest import mock
        from zlc_atom.devices.addressing.biaozhang_pxied01 import device_types, diagnose

        backend = InMemoryPxie(cards=(0x130000, 0x1A0000))
        moved = 'PCIROOT(0)#PCI(1C04)#PCI(0000)#PCI(1800)#PCI(0000)'
        values = {'dll_path': 'x', 'location': moved, 'clock_mode': 'internal', 'clock_mhz': 125}
        with mock.patch.object(device_types, '_library', return_value=backend), \
                mock.patch.object(device_types, '_pci_cards', return_value=self.chassis({VIRTUAL_PCI[0].location: 0x13, VIRTUAL_PCI[1].location: 0x1A})), \
                mock.patch.object(diagnose, 'query_devices', return_value={'devices': [], 'service': ''}):
            with self.assertRaises(device_types.CardOpenFailed) as raised:
                device_types._factory('addressing_1', values)
        said = str(raised.exception)
        self.assertIn(f'no card is at {moved} now', said)
        self.assertIn(f'bus 19 at {VIRTUAL_PCI[0].location}; bus 26 at {VIRTUAL_PCI[1].location}', said)
        self.assertIn('1. 确认设备管理器的系统设备中是否有 ADLINK SMBus Controller', said)
        self.assertNotIn('Card_Open', backend.names())
        with self.assertRaisesRegex(ValueError, 'PCI location path'):
            device_types.validate_card_values({'location': '0x130000'})

    def test_the_scan_offers_each_card_by_its_location_and_only_cards_windows_places(self):
        from unittest import mock
        from zlc_atom.devices.addressing.biaozhang_pxied01 import device_types, pnp
        from zlc_atom.devices.addressing.location import LocationUnavailable

        library, _calls = self.library()   # Card_Find: 0x170000 and 0x070000
        placed = (self.chassis({VIRTUAL_PCI[0].location: 0x17})[0],)
        project = lambda values: dict(values)  # noqa: E731 -- the schema's projection needs the native helper
        with mock.patch('zlc_atom.devices.vendor.resolve_vendor_file', return_value='C:/vendor/pxie.dll'), \
                mock.patch.object(device_types, '_library', return_value=library), \
                mock.patch.object(device_types, 'BIAOZHANG_PXIED01_SCHEMA', types.SimpleNamespace(project_values=project)):
            with mock.patch.object(pnp, 'query_cards', return_value=(placed, ())):
                found, notes = device_types._discover()
                self.assertEqual([(item['instance_id'], item['parameters']['location']) for item in found],
                                 [('addressing_44f8a8', VIRTUAL_PCI[0].location)])
                # The scan's line on the card: its bus today and its location (the Device Manager shows it with the find).
                self.assertEqual(found[0]['note'], f'PCI bus 23 (0x170000) · {VIRTUAL_PCI[0].location}')
                self.assertIn('card 0x070000 (bus 7) is not offered', notes[0])
                self.assertEqual(device_types._resolve({'dll_path': 'x', 'location': ''}, frozenset())['found'],
                                 {'location': VIRTUAL_PCI[0].location})
            with mock.patch.object(pnp, 'query_cards', side_effect=LocationUnavailable('Windows did not say where the cards are within 20 s')):
                found, notes = device_types._discover()
                self.assertEqual(found, ())
                self.assertIn('within 20 s; no card is offered', notes[0])

    def test_the_query_times_out_instead_of_hanging(self):
        import subprocess
        from zlc_atom.devices.addressing.biaozhang_pxied01.pnp import query_cards
        from zlc_atom.devices.addressing.location import LocationUnavailable

        def slow(*args, **kwargs):
            raise subprocess.TimeoutExpired(args[0], kwargs['timeout'])

        with self.assertRaisesRegex(LocationUnavailable, 'within 20 s'):
            query_cards(run=slow)

    def test_the_driver_check_reads_windows_device_list(self):
        from zlc_atom.devices.addressing.biaozhang_pxied01.diagnose import conclude

        facts = {'service': 'Running', 'devices': [
            {'name': 'ADLINK SMBus Controller', 'class': 'System', 'status': 'OK', 'id': r'PCI\VEN_144A&DEV_1', 'location': ''},
            {'name': 'PXIe Card', 'class': 'Jungo', 'status': 'OK', 'id': r'PCI\VEN_10EE&DEV_8025&SUBSYS_000710EE\4&1', 'location': 'PCI bus 23, device 0, function 0'},
            {'name': 'PXIe Card', 'class': 'Jungo', 'status': 'Error', 'problem': 'CM_PROB_FAILED_START', 'id': r'PCI\VEN_10EE&DEV_8025&SUBSYS_000710EE\4&2', 'location': 'PCI bus 7, device 0, function 0'}]}
        lines = conclude(facts, True)
        self.assertEqual(lines[0], 'ADLINK SMBus Controller: present (OK)')
        self.assertEqual(lines[1], 'PXIe Card at bus 23: OK, class Jungo')
        self.assertIn('PXIe Card at bus 7: Error, class Jungo -- Windows reports a problem (CM_PROB_FAILED_START)', lines[2])
        self.assertIn('PXIe Cards under Jungo: 2 of 2', lines[3])
        self.assertEqual(lines[-2:], ['WinDriver6 service: Running', 'WDAPI1020.dll in System32: present'])


class Saved(unittest.TestCase):
    """The saved configuration between opens (its file in a temporary folder; the native helper writes it)."""

    def setUp(self):
        import os
        engine = pathlib.Path(__file__).resolve().parents[3] / 'bin' / 'engine' / 'zlc-desktop.exe'
        if 'ZLC_NATIVE_EXECUTABLE' not in os.environ and not engine.is_file():
            self.skipTest('the native helper (zlc-desktop) writes files: set ZLC_NATIVE_EXECUTABLE')
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)

    def test_a_written_configuration_is_written_back_at_the_next_open(self):
        from zlc_atom.devices.addressing.store import ConfigStore

        store = ConfigStore(pathlib.Path(self.folder.name) / 'addressing_1.json')
        backend = InMemoryPxie(TEST_CARDS)
        first, _ = card(backend, store=store)
        first.editor.open(None)
        command('import_shape', first, path=self.write('pi.txt', b'1\n'), sample_ns=8)
        command('set_tones', first, awg=1, tones=[{'index': 2, 'frequency_hz': 80_000_000, 'idle': 0, 'phase': 0, 'label': 'atom B'}])
        command('set_program', first, awg=1, items=json.dumps([{'tones': [2], 'shape': 'pi', 'scale': 1200, 'gap_ns': 16}]))
        written = command('write', first)
        first.close()
        self.assertTrue(store.path.is_file())
        again, _ = card(backend, store=store)
        self.assertEqual(again.saved.digest(), written['saved_digest'])
        self.assertTrue(again.holds_saved() and not again.safe and again.armed == [False, True])
        self.assertEqual(backend.sequences[(0x170000, 1, 2)][2], (0, 0, 1200, 0))
        again.editor.open(None)
        state = command('state', again)
        self.assertFalse(state['dirty'])
        self.assertEqual(state['awgs'][1]['tones'][0]['label'], 'atom B')
        again.close()
        # A saved configuration the card cannot hold (a tone past 63): kept, not written, the card off.
        narrow = AddressingCard(backend, card_id=0x170000, wait=lambda seconds: None, store=store)
        store.save(store.load().with_awg(AwgConfig(1, (Tone(100),), ())))
        narrow.open()
        self.assertTrue(narrow.safe)
        self.assertIn('was not written back', narrow.restore_note)

    def test_a_configuration_written_but_not_saved_is_not_marked_saved(self):
        class Refusing:
            path = pathlib.Path('Z:/nowhere/addressing_1.json')

            def load(self):
                return None

            def save(self, config):
                raise OSError('the disk is full')

        opened, backend = card(store=Refusing())
        opened.editor.open(None)
        command('set_tones', opened, awg=0, tones=[{'index': 0, 'frequency_hz': 5, 'idle': 10, 'phase': 0, 'label': ''}])
        with self.assertRaisesRegex(RuntimeError, 'written to the card, but not saved .*the disk is full'):
            command('write', opened)
        state = command('state', opened)
        self.assertTrue(state['dirty'])
        self.assertIsNone(state['saved_digest'])
        self.assertEqual(state['status_word'], 'error')
        self.assertIn('written to the card, but not saved', state['status'])
        self.assertEqual(backend.amplitudes(0x170000, 0)[0], 10, 'the card holds it')

    def test_an_unreadable_file_leaves_the_card_off_and_says_why(self):
        from zlc_atom.devices.addressing.store import ConfigStore

        store = ConfigStore(self.write('addressing_1.json', b'{"format": "something else"}'))
        opened, _ = card(store=store)
        self.assertTrue(opened.safe)
        self.assertIn('cannot be read', opened.restore_note)
        opened.editor.open(None)
        self.assertEqual(command('state', opened)['status_word'], 'warning')

    def write(self, name, data):
        path = pathlib.Path(self.folder.name) / name
        path.write_bytes(data)
        return str(path)


class Run(unittest.TestCase):
    def armed_card(self):
        opened, backend = card()
        config = CardConfig((AwgConfig(0, (Tone(0, 5, 0), Tone(1, 6, 100)), (Gate((0,), 'flat', 900),), 'table.csv'), AwgConfig(1)), (FLAT,))
        opened.write(config)
        return opened, backend, config

    def test_stop_all_switches_both_outputs_off_and_tells_the_window(self):
        opened, backend, _config = self.armed_card()
        notices = []
        opened.editor.open(lambda name, value: notices.append(value) or True)
        opened.make_safe('addressing')
        self.assertTrue(opened.safe)
        self.assertEqual(set(backend.amplitudes(0x170000, 0).values()), {0})
        self.assertTrue(notices[-1]['state']['safe'])
        declared, = VIRTUAL_TYPES
        self.assertEqual([output.name for output in declared.physical_outputs], ['addressing'])
        self.assertIn('make_safe', declared.concurrent)

    def test_all_off_tries_every_step_of_both_outputs_and_is_safe_only_when_all_succeed(self):
        opened, backend, _config = self.armed_card()
        opened.write(CardConfig((AwgConfig(0), AwgConfig(1, (Tone(0, 5, 3000),))), ()))
        backend.fail['ssb_run'] = -3
        with self.assertRaisesRegex(RuntimeError, r'2 steps failed .*ssb_run returned -3.*ssb_run returned -3'):
            opened.make_safe('addressing')
        self.assertEqual(backend.amplitudes(0x170000, 1)[0], 0, 'the second output was switched off after the first failed')
        self.assertEqual([call[2] for call in backend.calls if call[0] == 'ssb_run'][-2:], [0, 1])
        self.assertFalse(opened.safe)
        self.assertEqual(opened.snapshot()['state'], 'not the saved configuration')
        del backend.fail['ssb_run']
        opened.all_off()
        self.assertTrue(opened.safe)

    def test_the_run_record_names_the_configuration_once_and_holds_no_tables(self):
        opened, _backend, config = self.armed_card()
        record = opened.snapshot()
        self.assertEqual(record, {'card': '0x170000', 'state': 'armed', 'configuration': {
            'digest': config.digest(), 'shapes': ['flat'],
            'outputs': [{'awg': 0, 'tones': 2, 'program_rows': 1, 'segments': 2, 'grid_ns': 8, 'peak_sum': 1000, 'repeat': 'forever',
                         'source': 'table.csv'}]}})
        opened.trigger_once(0)
        self.assertEqual(opened.snapshot()['state'], 'playing (repeats until All off)')
        opened.all_off()
        self.assertEqual(opened.snapshot()['state'], 'off')
        self.assertEqual(card()[0].snapshot(), {'card': '0x170000', 'state': 'off'})


class Playback(unittest.TestCase):
    """How an output plays once started: repeat forever (the vendor program's flow) or once (ONCE_STEPS first)."""

    CONFIG = CardConfig((AwgConfig(0, (Tone(0, 5, 0),), (Gate((0,), 'flat', 900),)), AwgConfig(1, (Tone(0, 6, 0),), (Gate((0,), 'flat', 800),))),
                        (FLAT,))

    def written(self, repeats):
        opened, backend = card()
        config = self.CONFIG
        for number, repeat in enumerate(repeats):
            config = config.with_awg(replace(config.awgs[number], repeat=repeat))
        del backend.calls[:]
        opened.write(config)
        return opened, backend, config

    def test_once_stops_and_resets_its_output_before_writing_it_and_forever_does_not(self):
        from zlc_atom.devices.addressing.card import ONCE_STEPS

        _opened, forever, _config = self.written(('forever', 'forever'))
        self.assertFalse({'ra_stop', 'awg_rst'} & set(forever.names()))
        opened, once, _config = self.written(('once', 'forever'))
        self.assertEqual(ONCE_STEPS, ('ra_stop', 'awg_rst'))
        self.assertEqual(once.calls[:3], [('ra_stop', 0x170000, 0), ('awg_rst', 0x170000, 0), ('ssb_param_set', 0x170000, 0, 0, 5, 0, 0)])
        self.assertEqual([call for call in once.calls if call[0] in ONCE_STEPS], [('ra_stop', 0x170000, 0), ('awg_rst', 0x170000, 0)],
                         'only the output that plays once')
        self.assertEqual(once.calls[2:], forever.calls, 'otherwise the same write')
        opened.trigger_once(0)
        self.assertEqual(opened.snapshot()['state'], 'started (plays its sequence once)')
        self.assertEqual([item['repeat'] for item in opened.snapshot()['configuration']['outputs']], ['once', 'forever'])
        opened.trigger_both()
        self.assertEqual(opened.snapshot()['state'], 'AWG0 (DAC1) plays once; AWG1 (DAC2) repeats until All off')

    def test_repeat_is_saved_only_when_once_and_read_back(self):
        config = self.CONFIG.with_awg(replace(self.CONFIG.awgs[1], repeat='once'))
        document = config_json(config)
        self.assertNotIn('repeat', document['awgs'][0])
        self.assertEqual(document['awgs'][1]['repeat'], 'once')
        self.assertEqual(config_from_json(document), config)
        self.assertNotEqual(config.digest(), self.CONFIG.digest())
        document['awgs'][1]['repeat'] = 'twice'
        with self.assertRaisesRegex(ValueError, 'repeat must be one of forever, once'):
            config_from_json(document)

    def test_the_editor_sets_repeat_in_the_draft_and_an_import_keeps_it(self):
        opened, _backend = card()
        opened.editor.open(None)
        state = command('set_repeat', opened, awg=1, repeat='once')
        self.assertEqual([awg['repeat'] for awg in state['awgs']], ['forever', 'once'])
        self.assertTrue(state['dirty'])
        self.assertIn('AWG1 (DAC2): plays its sequence once per start; Write to card applies it', state['status'])
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / 'table.csv'
            path.write_bytes((pathlib.Path(__file__).parent / 'addressing_hardware_config_10.csv').read_bytes())
            state = command('import_csv', opened, awg=1, path=str(path), segment_ns=1000)
        self.assertEqual(state['awgs'][1]['repeat'], 'once', 'the table does not say how the output plays')
        with self.assertRaisesRegex(ValueError, 'repeat must be one of'):
            command('set_repeat', opened, awg=0, repeat='sometimes')


class PlaybackProbe(unittest.TestCase):
    """tools/addressing_playback_probe.py over the virtual card, answered by script."""

    @staticmethod
    def probe():
        import importlib.util

        path = pathlib.Path(__file__).resolve().parents[3] / 'tools' / 'addressing_playback_probe.py'
        spec = importlib.util.spec_from_file_location('addressing_playback_probe', path)
        probe = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(probe)
        return probe

    def ran(self, probe, backend, *arguments):
        import contextlib
        import io

        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()) as said:
            out = pathlib.Path(folder) / 'probe.json'
            document = probe.main(['--card', '0x170000', *arguments, '--out', str(out)], backend=backend)
            self.assertEqual(json.loads(out.read_text(encoding='utf-8')), document)
        return document, said.getvalue()

    def test_round_two_changes_one_thing_in_what_is_written_and_names_what_made_it_loop(self):
        probe = self.probe()
        backend = probe.ProbePxie(TEST_CARDS)
        document, said = self.ran(probe, backend, '--answers', '1,1,1,2,1,1,2')
        self.assertEqual(document['round'], 2)
        self.assertEqual([(item['variant'], item['answer']) for item in document['results']],
                         [('D0', 'once'), ('D1', 'once'), ('D2', 'once'), ('D3', 'forever'), ('D4', 'once'), ('D7', 'once'),
                          ('D5', 'forever')])
        self.assertEqual(document['conclusion'], '单独改动这一处就从一次变成循环：D3（不补末尾全零段（序列停在斜坡顶点））。')
        self.assertIn('D3    循环', said)
        calls = backend.calls
        opens = [k for k, call in enumerate(calls) if call[0] == 'Card_Open'] + [len(calls)]
        runs = [calls[start:end] for start, end in zip(opens, opens[1:])]
        self.assertEqual(len(runs), 7)
        written = [run[5:next(k for k, call in enumerate(run) if call[0] == 'ra_run')] for run in runs]
        # D0 is what the app writes (forever), call for call: the plan is AddressingCard.write's.
        app = InMemoryPxie(TEST_CARDS)
        opened = AddressingCard(app, card_id=0x170000, wait=lambda seconds: None)
        opened.open()
        del app.calls[:]
        opened.write(probe.ramp_config(80_000_000, 10000, 1))
        self.assertEqual(written[0], app.calls)
        self.assertEqual(runs[0][:5], [('Card_Open', 0x170000), ('ClockCard_REFCLK_Freq', 0x170000, 125),
                                       ('ClockCard_REFCLK_Mode', 0x170000, 0), ('Clock_Sync_End', 0x170000),
                                       ('Card_ReadTemp', 0x170000)], 'the vendor program\'s open, nothing switched off')
        differs = lambda run: [call for call in run if call not in written[0]]
        tone = ('ssb_param_set', 0x170000, 1, 0, 80_000_000)
        self.assertEqual(differs(written[1]), [(*tone, 10000, 0)], 'D1: the idle is the top amplitude')
        self.assertEqual(differs(written[2]), [])
        self.assertEqual([call[3] for call in written[2] if call[0] in ('ssb_param_set', 'ra_param_set') and call[2] == 1], [0, 0],
                         'D2: only the probed tone of AWG1')
        d3 = differs(written[3])
        self.assertEqual([call[0] for call in d3], ['ra_param_set', 'awg_sequency_num_set'])
        self.assertEqual((d3[0][5], d3[0][7][-1], d3[1][3]), (100, 10000, 99), 'D3: 100 segments ending at the top, N-1 = 99')
        self.assertEqual(differs(written[4]), [('awg_sequency_num_set', 0x170000, 0, 100)], 'D4: AWG0 told the same count')
        self.assertEqual([call[3] for call in written[5] if call[0] == 'awg_sequency_num_set'], [500], 'D7: 501 segments')
        d5 = written[5 + 1]
        self.assertFalse([call for call in d5 if len(call) > 2 and call[2] == 0], 'D5 writes nothing to the other output')
        rows = [call for call in d5 if call[0] == 'ra_param_set']
        self.assertEqual((len(rows), sum(call[4] for call in rows)), (49, 6))
        self.assertIn(('ssb_param_set', 0x170000, 1, 5, 100563990, 865, 5396), d5)
        self.assertEqual(d5[-2:], [('awg_sequency_num_set', 0x170000, 1, 500), ('awg_sequency_time_set', 0x170000, 1, 250)])
        self.assertEqual({call[0] for run in runs for call in run if call[0].startswith('ra_run')}, {'ra_run'})
        self.assertTrue(all(run[-1][0] == 'Card_Close' for run in runs), 'every variant switched off and closed')

    def test_round_two_says_when_only_the_vendor_table_loops_or_nothing_does(self):
        probe = self.probe()
        results = lambda answers: [{'variant': name, 'answer': answer} for (name, _d, _h), answer in zip(probe.DATA_VARIANTS, answers)]
        self.assertIn('厂家表原样上卡循环', probe.data_conclusion(results(['once'] * 6 + ['forever'])))
        self.assertIn('差别不在写进卡的数据', probe.data_conclusion(results(['once'] * 7)))
        self.assertIn('与第一轮的“一次”不同', probe.data_conclusion(results(['forever'] * 7)))

    def test_round_one_runs_its_steps_and_the_answers_name_the_step(self):
        probe = self.probe()
        backend = probe.ProbePxie(TEST_CARDS)
        document, said = self.ran(probe, backend, '--round', '1', '--answers', '2,2,1,2,2,2')
        self.assertEqual([(item['variant'], item['answer']) for item in document['results']],
                         [('V0', 'forever'), ('V5', 'forever'), ('V1', 'once'), ('V2', 'forever'), ('V3', 'forever'), ('V4', 'forever')])
        self.assertIn('只播一次的变体：V1', document['conclusion'])
        self.assertIn('V1    一次', said)
        names = backend.names()
        opens = [k for k, name in enumerate(names) if name == 'Card_Open'] + [len(names)]
        runs = [names[start:end] for start, end in zip(opens, opens[1:])]
        self.assertEqual(len(runs), 6)
        # The open is the vendor program's: nothing switched off before V0's write (the app's open would All off).
        self.assertEqual(runs[0][:runs[0].index('ssb_param_set')], ['Card_Open', 'ClockCard_REFCLK_Freq', 'ClockCard_REFCLK_Mode',
                                                                     'Clock_Sync_End', 'Card_ReadTemp'])
        self.assertEqual(runs[1][5:7], ['ra_stop', 'awg_rst'], 'V5: All off first')
        # The probed output is the waveguide's, AWG1 by default: V1 stops and resets it just before its own tones are written.
        calls = backend.calls
        starts = [k for k, call in enumerate(calls) if call[0] == 'Card_Open'] + [len(calls)]
        v1 = calls[starts[2]:starts[3]]
        first_awg1_tone = next(k for k, call in enumerate(v1) if call[0] == 'ssb_param_set' and call[2] == 1)
        self.assertEqual([call[:3] for call in v1[first_awg1_tone - 2:first_awg1_tone]],
                         [('ra_stop', 0x170000, 1), ('awg_rst', 0x170000, 1)], 'V1: AWG1 stopped and reset before its write')
        self.assertNotIn(('ra_stop', 0x170000, 0), [call[:3] for call in v1[:first_awg1_tone]], 'V1 leaves AWG0 alone')
        self.assertEqual({call[2] for call in calls if call[0] == 'ra_run'}, {1}, 'Trigger once starts AWG1')
        self.assertEqual(document['ramp']['awg'], 1)
        self.assertEqual(runs[3][5], 'PC_Reset')
        self.assertEqual(runs[4][5], 'setParams')
        self.assertEqual(['ra_run' in run for run in runs], [True, True, True, True, True, False])
        self.assertIn('ra_runDouble', runs[5])
        self.assertTrue(all(run[-1] == 'Card_Close' for run in runs), 'every variant switched off and closed')
        self.assertEqual(document['ramp']['segments'], 100)


class ThroughTheCore(unittest.TestCase):
    """Each command's parameters as the core hands them on: its own projection of the command's declared fields
    (the native fields.project, complete, as apparatus.rs run_device_command does), then the handler."""

    def setUp(self):
        import os
        engine = pathlib.Path(__file__).resolve().parents[3] / 'bin' / 'engine' / 'zlc-desktop.exe'
        if 'ZLC_NATIVE_EXECUTABLE' not in os.environ and not engine.is_file():
            self.skipTest('the core\'s projection is native: set ZLC_NATIVE_EXECUTABLE')
        self.card, self.backend = card()
        self.card.editor.open(None)

    def send(self, verb, **params):
        from zlc_plugin.services import call

        declared = next(item for item in EDITOR_COMMANDS if item.name == 'editor_' + verb)
        answer = call('fields.project', fields=declared.descriptor()['params'], values=params, complete=True)
        if 'error' in answer:
            raise ValueError(answer['error']['message'])
        return declared.handler(self.card, **answer['values'])

    def test_a_tone_row_sent_whole_keeps_its_label(self):
        tone = {'index': 3, 'frequency_hz': 80_000_000, 'idle': 100, 'phase': 7, 'label': 'atom C'}
        self.send('set_tones', awg=0, tones=[tone])
        state = self.send('set_tones', awg=0, tones=[{**tone, 'frequency_hz': 81_000_000}])
        self.assertEqual(state['awgs'][0]['tones'], [{**tone, 'frequency_hz': 81_000_000, 'note': None}])
        with self.assertRaisesRegex(ValueError, 'a tone row is whole'):
            self.send('set_tones', awg=0, tones=[{'index': 3, 'frequency_hz': 82_000_000}])
        state = self.send('set_tones', awg=0, tones=[{'index': 3, 'remove': True}])
        self.assertEqual(state['awgs'][0]['tones'], [])

    def test_a_gate_not_yet_filled_in_is_a_draft_the_compiler_lists(self):
        state = self.send('set_program', awg=1, items=json.dumps([{'tones': [], 'shape': '', 'scale': 0, 'phase': 0,
                                                                   'gap_ns': 0, 'with_previous': False}]))
        compiled = state['awgs'][1]['compiled']
        self.assertFalse(compiled['ok'])
        self.assertEqual(compiled['issues'], ['AWG1 (DAC2) row 1 has no tones', 'AWG1 (DAC2) row 1 has no shape'])
        self.assertFalse(state['write_enabled'])
        self.assertEqual(state['awgs'][1]['program'][0]['tones'], [])


if __name__ == '__main__':
    unittest.main()
