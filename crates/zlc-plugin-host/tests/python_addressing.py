"""The addressing card (Biaozhang PXIED01GXZ) over the in-memory card: no DLL is loaded, no card is touched."""
import ctypes
import json
from dataclasses import replace
import types
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / 'science' / 'src'))
from zlc_atom.devices.addressing import AddressingCard, AddressingCardError
from zlc_atom.devices.addressing.compile import card_phase_changes, compile_awg, phases_from_card
from zlc_atom.devices.addressing.config import (AwgConfig, CardConfig, Gate, Period, Repeat, Shape, Tone, config_from_json,
                                                config_json)
from zlc_atom.devices.addressing.editor import EDITOR_COMMANDS, NOTICE, parse_shape_text
from zlc_atom.devices.addressing.vendor_csv import export_table, import_table, parse_csv
from zlc_atom.devices.simulation.addressing import VIRTUAL_PCI, InMemoryPxie
from zlc_atom.devices.simulation.addressing.device_types import DEVICE_TYPES as VIRTUAL_TYPES
from zlc_plugin import link

TABLE = pathlib.Path(__file__).resolve().parent / 'addressing_hardware_config_10.csv'
COMMANDS = {command.name: command.handler for command in EDITOR_COMMANDS}
#: The pretend chassis most tests open: card 0x170000 (bus 23) and 0x070000 (bus 7).
TEST_CARDS = (0x170000, 0x070000)
FLAT = Shape('flat', (1.0,), 8)
RAMP = Shape('ramp', (0.5, 1.0, 0.25), 8, (0, 100, 200))


def P(*gates):
    """A period: these gates, all from its start."""

    return Period(tuple(gates))


def W(ns):
    """A wait: a period of no gates, ``ns`` long."""

    return Period((), ns)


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
    ends with one segment at the tone's idle, here 0 (the card holds its last one), so its 组数 is one more and it gains the cells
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
        # One period: every sequenced tone's gate from the trigger, each its own shape.
        period, = config.program
        self.assertEqual(len(period.gates), 6)
        self.assertEqual(period.gates[:2], (Gate((5,), 'hardware_config_10.csv#5', max(compiled_peak(data, 5))),
                                            Gate((6,), 'hardware_config_10.csv#6', max(compiled_peak(data, 6)))))
        self.assertTrue(compiled.ok, compiled.issues)
        # The table's longest sequence and the idle segment that ends every program.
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

    def test_periods_play_end_to_end_their_gates_together_and_blocks_repeat_them(self):
        compiled = self.awg([W(16), P(Gate((0,), 'ramp', 1000, 7), Gate((1, 2), 'flat', 2000)),
                             Repeat(2, (W(8), P(Gate((2,), 'flat', 300))))])
        self.assertTrue(compiled.ok, compiled.issues)
        # 8 ns segments; a 16 ns wait; then the ramp (3 samples) and the flat start together, the period lasting as
        # the ramp; the block: twice an 8 ns wait and the 8 ns flat; then the idle segment that ends every sequence.
        self.assertEqual(compiled.segment_count, 10)
        self.assertEqual(compiled.sequences[0][0], (0, 0, 500, 1000, 250, 0, 0, 0, 0, 0))
        self.assertEqual(phases_from_card(compiled.sequences[0][1]), (0, 0, 7, 107, 207, 0, 0, 0, 0, 0))
        self.assertEqual(compiled.sequences[1][0], (0, 0, 2000, 0, 0, 0, 0, 0, 0, 0), 'idle after its shorter shape')
        self.assertEqual(compiled.sequences[2][0], (0, 0, 2000, 0, 0, 0, 300, 0, 300, 0))
        lanes = {lane['tone']: lane['spans'] for lane in compiled.lanes()}
        self.assertEqual([(span['start_ns'], span['end_ns']) for span in lanes[2]], [(16, 24), (48, 56), (64, 72)])
        self.assertEqual([span.iteration for span in compiled.spans if span.tone == 2], [None, 0, 1])
        self.assertEqual(lanes[2][1], {'start_ns': 48, 'end_ns': 56, 'shape': 'flat', 'scale': 300, 'phase': 0,
                                       'period_path': [2, 1], 'gate': 0})
        self.assertEqual((lanes[1][0]['period_path'], lanes[1][0]['gate']), ([1], 1))
        self.assertEqual(compiled.summary()['duration_ns'], 80)
        self.assertEqual((compiled.peak_sum, compiled.peak_segment), (4500, 2))
        # The lengths the window shows, parallel to the program: periods (waits included), gates, a block expanded.
        self.assertEqual(compiled.durations, ({'duration_ns': 16, 'gates': []}, {'duration_ns': 24, 'gates': [24, 8]},
                                              {'duration_ns': 32, 'items': [{'duration_ns': 8, 'gates': []},
                                                                            {'duration_ns': 8, 'gates': [8]}]}))

    def test_outside_its_gates_a_tone_holds_its_idle_between_gates_and_in_the_last_segment(self):
        # The card plays a sequence once and holds its last segment (measured): the last one is every tone's idle.
        tones = (Tone(0, 1, 700), Tone(1, 2, 0), Tone(2, 3, 50))
        compiled = self.awg([P(Gate((0, 1), 'flat', 500)), W(16), P(Gate((0,), 'flat', 400))], tones=tones)
        self.assertEqual(compiled.segment_count, 5)
        self.assertEqual(compiled.sequences[0][0], (500, 700, 700, 400, 700), 'idle through the wait and after')
        self.assertEqual(compiled.sequences[1][0], (500, 0, 0, 0, 0), 'idle 0: dark outside its gate')
        self.assertNotIn(2, compiled.sequences, 'a tone no gate plays has no sequence and holds its idle')
        # The sums count each tone's idle wherever it holds it: 500 + 500 + 50 (tone 2's idle) in segment 0.
        self.assertEqual((compiled.peak_sum, compiled.peak_segment), (1050, 0))
        # A shorter shape in a period: its tone back at idle until the period ends.
        short = self.awg([P(Gate((0,), 'flat', 500), Gate((1,), 'ramp', 100))], tones=tones)
        self.assertEqual((short.sequences[0][0], short.sequences[1][0]), ((500, 700, 700, 700), (50, 100, 25, 0)))
        over = self.awg([P(Gate((1,), 'flat', 32000))], tones=(Tone(0, 1, 800), Tone(1, 2, 0)))
        self.assertIn('the tones\' amplitudes add up to 32800 in segment 0', ' | '.join(over.issues),
                      'a gated tone at 32000 and an idle one at 800')
        between = self.awg([P(Gate((0,), 'flat', 1000)), W(8), P(Gate((1,), 'flat', 32000))], tones=(Tone(0, 1, 900), Tone(1, 2, 0)))
        self.assertIn('32900 in segment 2', ' | '.join(between.issues), 'tone 0 back at its idle while tone 1 plays')

    def test_every_program_ends_with_one_idle_segment(self):
        down = Shape('down', (1.0, 0.0), 8)
        ends_high = self.awg([P(Gate((0,), 'flat', 500))])
        self.assertEqual((ends_high.segment_count, ends_high.sequences[0][0]), (2, (500, 0)))
        ends_low = self.awg([P(Gate((0,), 'ramp', 400), Gate((1,), 'down', 300))], shapes=(FLAT, RAMP, down))
        self.assertEqual((ends_low.segment_count, ends_low.sequences[0][0], ends_low.sequences[1][0]),
                         (4, (200, 400, 100, 0), (300, 0, 0, 0)))
        ends_at_zero = self.awg([P(Gate((0,), 'down', 300))], shapes=(down,))
        self.assertEqual((ends_at_zero.segment_count, ends_at_zero.sequences[0][0]), (3, (300, 0, 0)), 'whatever the gate ends on')
        self.assertEqual(self.awg([P(Gate((0,), 'flat', 7, phase=9))]).sequences[0][1], (9, -9), 'the phase returns to 0 too')
        waits_last = self.awg([P(Gate((0,), 'flat', 500)), W(16)])
        self.assertEqual(waits_last.sequences[0][0], (500, 0, 0, 0), 'a last wait lengthens the sequence')
        fits = compile_awg(AwgConfig(0, (Tone(0),), (P(Gate((0,), 'long', 1)),)), (Shape('long', (1.0,) * 4095, 8),), 64)
        self.assertEqual((fits.ok, fits.segment_count), (True, 4096))
        full = compile_awg(AwgConfig(0, (Tone(0),), (P(Gate((0,), 'long', 1)),)), (Shape('long', (1.0,) * 4096, 8),), 64)
        self.assertIn("grid 8 ns is set by AWG0 (DAC1)'s shape 'long' (8 ns per point); 4097 segments (32768 ns and the idle one that ends "
                      "the program) > 4096", ' | '.join(full.issues))
        self.assertEqual(self.awg([]).segment_count, 0, 'no program, no sequence')

    def test_the_grid_is_the_greatest_common_divisor_of_what_the_program_plays(self):
        from zlc_atom.devices.addressing.compile import program_grid

        self.assertEqual(program_grid([]), (0, ''))
        self.assertEqual(program_grid([(1000, "shape 'a' (1000 ns per point)")]), (1000, "set by shape 'a' (1000 ns per point)"))
        self.assertEqual(program_grid([(12, 'a'), (8, 'b'), (8, 'c')])[0], 4)
        self.assertEqual(program_grid([(12, 'a'), (8, 'b')])[1], 'set by the common divisor of a, b')
        pi, wait = Shape('pi', (1.0,) * 3, 20), Shape('wait', (0.5,), 100)
        cases = [([P(Gate((0,), 'pi', 100))], 20),                                          # one shape: its spacing
                 ([P(Gate((0,), 'pi', 100)), W(40), P(Gate((1,), 'wait', 100))], 20),       # gcd(20, 40, 100)
                 ([P(Gate((0,), 'wait', 100)), W(60), P(Gate((1,), 'wait', 100))], 20),     # gcd(100, 60)
                 ([P(Gate((0,), 'wait', 100)), P(Gate((1,), 'wait', 100))], 100),          # periods end to end add nothing
                 ([P(Gate((0,), 'wait', 100), Gate((1,), 'pi', 100))], 20),                # two shapes in one period
                 ([], 0)]
        for program, grid in cases:
            compiled = self.awg(program, shapes=(pi, wait))
            self.assertTrue(compiled.ok, compiled.issues)
            self.assertEqual(compiled.grid_ns, grid, program)
        empty = self.awg([], shapes=(pi, wait))
        self.assertEqual((empty.segment_count, empty.sequences, empty.grid_set_by), (0, {}, ''))
        # The same waveform on the derived grid as on any finer one: a 100 ns sample is 5 segments of 20 ns.
        mixed = self.awg([P(Gate((0,), 'wait', 100)), W(40), P(Gate((1,), 'pi', 100))], shapes=(pi, wait))
        self.assertEqual(mixed.sequences[0][0][:5], (50,) * 5)
        self.assertEqual(mixed.segment_count, 5 + 2 + 3 + 1)

    def test_a_grid_too_fine_for_4096_segments_says_what_set_it(self):
        wait = Shape('wait', (1.0,) * 250, 1000)
        compiled = self.awg([P(Gate((0,), 'wait', 100)), W(1004), P(Gate((1,), 'wait', 100))], shapes=(wait,))
        issue = ' | '.join(compiled.issues)
        self.assertIn('grid 4 ns is set by the common divisor of', issue)
        self.assertIn('wait 1004 ns in AWG0 (DAC1) row 2', issue)
        self.assertIn('125252 segments (501004 ns and the idle one that ends the program)', issue)
        self.assertIn('> 4096', issue)

    def test_a_spacing_that_is_not_whole_card_ticks_is_refused(self):
        from zlc_atom.devices.addressing.config import shape_from_samples

        with self.assertRaisesRegex(ValueError, "6 ns per point; the card's segments are whole numbers of 4 ns"):
            shape_from_samples('odd', (1.0,), 6)
        self.assertEqual(shape_from_samples('even', (1.0,), 8).sample_ns, 8)

    def test_the_grid_is_at_most_the_cards_longest_segment_of_1023_ticks(self):
        from zlc_atom.devices.addressing.compile import longest_segment_ticks

        self.assertEqual([longest_segment_ticks(ticks) for ticks in (250, 1023, 1024, 625_000, 1031, 2 * 1031)], [250, 1023, 512, 1000, 1, 2])
        # A gcd within 1023 ticks is the grid as it is.
        within = self.awg([P(Gate((0,), 'wait', 100))], shapes=(Shape('wait', (1.0,), 4092),))
        self.assertEqual((within.grid_ns, within.grid_set_by), (4092, "set by AWG0 (DAC1)'s shape 'wait' (4092 ns per point)"))
        # A longer gcd is divided down to its largest divisor within 1023 ticks: a sample spans several segments, exactly.
        long = self.awg([P(Gate((0,), 'wait', 100))], shapes=(Shape('wait', (0.5, 1.0), 2_500_000),))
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
        prime = self.awg([P(Gate((0,), 'odd', 100))], shapes=(Shape('odd', (1.0,) * 1000, 4 * 1031),))
        issue = ' | '.join(prime.issues)
        self.assertEqual(prime.grid_ns, 4)
        self.assertIn('the gcd 4124 ns divided down to 4 ns', issue)
        self.assertIn('1031001 segments', issue)
        self.assertIn('at most 4096 segments of at most 4092 ns, 16.76 ms', issue)
        # The lab's case: a program of about 10 s is longer than any sequence the card plays.
        ten_seconds = self.awg([P(Gate((0,), 'slow', 100))], shapes=(Shape('slow', (1.0,) * 4, 2_500_000_000),))
        self.assertIn('16.76 ms', ' | '.join(ten_seconds.issues))
        self.assertFalse(ten_seconds.ok)

    def test_both_outputs_play_on_the_cards_one_grid(self):
        from zlc_atom.devices.addressing.compile import compile_card

        twelve, eight = Shape('twelve', (1.0,), 12), Shape('eight', (0.5, 1.0), 8)
        config = CardConfig((AwgConfig(0, (Tone(0),), (P(Gate((0,), 'twelve', 300)),)),
                             AwgConfig(1, (Tone(0),), (W(16), P(Gate((0,), 'eight', 200))))), (twelve, eight))
        alone = [compile_awg(awg, config.shapes, 64).grid_ns for awg in config.awgs]
        self.assertEqual(alone, [12, 8], 'each alone would have its own')
        first, second = compile_card(config, 64)
        self.assertEqual((first.grid_ns, second.grid_ns), (4, 4), 'gcd(12, 8, 16)')
        self.assertEqual(first.grid_set_by, second.grid_set_by)
        self.assertIn("AWG0 (DAC1)'s shape 'twelve' (12 ns per point)", first.grid_set_by)
        self.assertIn("AWG1 (DAC2)'s shape 'eight' (8 ns per point)", first.grid_set_by)
        self.assertEqual(first.sequences[0][0], (300, 300, 300, 0))
        self.assertEqual(second.sequences[0][0], (0, 0, 0, 0, 100, 100, 200, 200, 0))
        idle_only = compile_card(CardConfig((AwgConfig(0, (Tone(0),), (P(Gate((0,), 'twelve', 300)),)), AwgConfig(1, (Tone(1, 5, 7),))),
                                            (twelve,)), 64)[1]
        self.assertEqual((idle_only.segment_count, idle_only.sequences), (0, {}), 'an output with no program has no sequence')

    def test_a_tone_no_gate_plays_keeps_its_initial_amplitude_and_has_no_sequence(self):
        compiled = self.awg([P(Gate((0,), 'flat', 100))], tones=(Tone(0, 1, 50), Tone(1, 2, 40)))
        self.assertEqual(set(compiled.sequences), {0})
        self.assertEqual((compiled.peak_sum, compiled.peak_segment), (140, 0))

    def test_every_reason_is_given_and_a_draft_is_listed_not_refused(self):
        compiled = self.awg([P(Gate((0,), 'flat', 100), Gate((0, 1), 'ramp', 100)), W(6), P(Gate((5,), 'nothing', 100)),
                             W(0), P(Gate((), '', 0)), Period((Gate((1,), 'flat', 100),), 16), Repeat(2, ())])
        self.assertEqual(list(compiled.issues), [
            'AWG0 (DAC1) row 1: tone 0 is in gates 1 and 2; a tone plays one gate per period',
            "AWG0 (DAC1) row 2: a period with no gates waits its duration, which must be a positive multiple of 4 ns (the "
            "card's tick), not 6 ns",
            "AWG0 (DAC1) row 3, gate 1: no shape named 'nothing'",
            'AWG0 (DAC1) row 3, gate 1: tone 5 is not in the table',
            "AWG0 (DAC1) row 4: a period with no gates waits its duration, which must be a positive multiple of 4 ns (the "
            "card's tick), not 0 ns",
            'AWG0 (DAC1) row 5, gate 1 has no tones',
            'AWG0 (DAC1) row 5, gate 1 has no shape',
            'AWG0 (DAC1) row 6: a period with gates lasts as long as its longest shape; its duration of 16 ns is not used '
            '(clear it)',
            'AWG0 (DAC1) row 7: a block has no periods'])
        self.assertEqual(compiled.sequences, {})
        # A length the draft does not settle is null: an unknown shape (and its period), a wait off the tick, a block
        # with no periods; a period with a stray duration still lasts its longest shape.
        self.assertEqual([row['duration_ns'] for row in compiled.durations], [24, None, None, None, None, 8, None])
        self.assertEqual(compiled.durations[2]['gates'], [None])
        self.assertEqual(compiled.durations[4]['gates'], [None])
        unknown_inside = self.awg([Repeat(3, (W(8), P(Gate((0,), 'nothing', 1))))])
        self.assertEqual(unknown_inside.durations[0]['duration_ns'], None)
        self.assertEqual(unknown_inside.durations[0]['items'][0]['duration_ns'], 8)

    def test_every_segment_sum_is_checked_not_only_the_initial_one(self):
        tones = (Tone(0, 1, 10000), Tone(1, 2, 10000))
        compiled = self.awg([P(Gate((0,), 'ramp', 20000), Gate((1,), 'ramp', 15000))], tones=tones)
        self.assertEqual((compiled.peak_sum, compiled.peak_segment), (35000, 1))
        self.assertIn('add up to 35000 in segment 1, more than 32767', ' | '.join(compiled.issues))
        opened, backend = card()
        before = len(backend.calls)
        config = CardConfig((AwgConfig(0, tones, (P(Gate((0,), 'ramp', 20000), Gate((1,), 'ramp', 15000)),)), AwgConfig(1)),
                            (RAMP,))
        with self.assertRaisesRegex(ValueError, 'in segment 1, more than 32767'):
            opened.write(config)
        self.assertEqual(len(backend.calls), before, 'nothing reaches the card')
        initial = self.awg([], tones=(Tone(0, 1, 20000), Tone(1, 2, 20000)))
        self.assertIn('40000 before the trigger', ' | '.join(initial.issues))

    def test_the_card_holds_at_most_4096_segments(self):
        long = Shape('long', (1.0,) * 4097, 8)
        compiled = compile_awg(AwgConfig(0, (Tone(0),), (P(Gate((0,), 'long', 1)),)), (long,), 64)
        self.assertIn('4098 segments', ' | '.join(compiled.issues))

    def test_phase_changes_are_said_in_one_place_and_invert(self):
        self.assertEqual(card_phase_changes((10, 10, 30, 0)), (10, 0, 20, -30))
        self.assertEqual(phases_from_card(card_phase_changes((10, 10, 30, 0))), (10, 10, 30, 0))

    def test_the_saved_form_reads_back_the_same(self):
        config = CardConfig((AwgConfig(0, (Tone(0, 5, 6, 7, 'atom A'),), (Repeat(3, (P(Gate((0,), 'ramp', 9, 1)), W(8))),), 's.csv'),
                             AwgConfig(1)),
                            (RAMP, FLAT))
        document = json.loads(json.dumps(config_json(config)))
        self.assertEqual(config_from_json(document), config)
        self.assertNotIn('label', document['awgs'][1])
        self.assertEqual(document['awgs'][0]['program'], [{'repeat': 3, 'items': [
            {'gates': [{'tones': [0], 'shape': 'ramp', 'scale': 9, 'phase': 1}]}, {'gates': [], 'duration_ns': 8}]}])
        # Version 5: the program is periods (no gap, no "with previous"); older files are not read.
        self.assertEqual(document['version'], 5)
        with self.assertRaisesRegex(ValueError, 'not a zlc.addressing.configuration version 5 document'):
            config_from_json(dict(document, version=4))
        gap = {'gates': [{'tones': [0], 'shape': 'ramp', 'scale': 9, 'gap_ns': 8}]}
        with self.assertRaisesRegex(ValueError, r"unknown fields \['gap_ns'\]"):
            config_from_json(dict(document, awgs=[dict(document['awgs'][0], program=[gap]), document['awgs'][1]]))
        with self.assertRaisesRegex(ValueError, 'repeat'):
            config_from_json(dict(document, awgs=[dict(document['awgs'][0], repeat='once'), document['awgs'][1]]))


class Card(unittest.TestCase):
    def test_tone_scan_restores_selected_output_without_touching_other_output_or_shared_grid(self):
        opened, backend = card()
        saved = CardConfig((AwgConfig(0, (Tone(1, 100, 17),), (P(Gate((1,), 'flat', 200)),)),
                            AwgConfig(1, (Tone(1, 200, 31),), (P(Gate((1,), 'flat', 400)),))), (FLAT,))
        opened.write(saved)
        opened.trigger_once(1)
        original_ssb, original_sequences = dict(backend.ssb), dict(backend.sequences)
        backend.calls.clear()
        session = opened.begin_tone_scan(0, 5, 77)
        self.assertEqual(opened.editor.state()["scan_awg"], 0)
        opened.set_scan_frequency(session, 81_000_000)
        self.assertEqual(backend.ssb[opened.card_id, 0, 5], (81_000_000, 77, 0))
        self.assertEqual(backend.ssb[opened.card_id, 0, 1][1], 0)
        # A step may change the amplitude too; later steps keep it.
        opened.set_scan_frequency(session, 82_000_000, amplitude=310)
        opened.set_scan_frequency(session, 83_000_000)
        self.assertEqual(backend.ssb[opened.card_id, 0, 5], (83_000_000, 310, 0))
        self.assertFalse(opened.holds_saved())
        self.assertIs(opened.saved, saved)
        with self.assertRaisesRegex(RuntimeError, 'active tone scan'):
            opened.write(saved)
        opened.end_tone_scan(session)
        self.assertIsNone(opened.editor.state()["scan_awg"])
        self.assertTrue(opened.holds_saved())
        self.assertEqual(opened.armed, [True, True])
        self.assertEqual(opened.started, [False, True])
        self.assertEqual(backend.ssb, original_ssb)
        self.assertEqual(backend.sequences, original_sequences)
        self.assertTrue(all(call[2] == 0 and call[0] != 'awg_sequency_time_set' for call in backend.calls))
        with self.assertRaisesRegex(RuntimeError, 'was started'):
            opened.begin_tone_scan(1, 2, 22)

    def test_tone_scan_restores_all_off_and_stale_cleanup_never_restores_after_stop_all(self):
        opened, backend = card()
        first = opened.begin_tone_scan(1, 3, 60)
        opened.set_scan_frequency(first, 200)
        opened.end_tone_scan(first)
        self.assertTrue(opened.safe)
        self.assertTrue(all(value[1] == 0 for value in backend.ssb.values()))
        opened.write(CardConfig((AwgConfig(0), AwgConfig(1, (Tone(3, 100, 500),)))))
        second = opened.begin_tone_scan(1, 3, 60)
        opened.set_scan_frequency(second, 300)
        opened.make_safe("addressing")
        backend.calls.clear()
        with self.assertRaisesRegex(RuntimeError, 'was stopped'):
            opened.set_scan_frequency(second, 400)
        opened.end_tone_scan(second)
        self.assertEqual(backend.calls, [])
        self.assertTrue(opened.safe)
        self.assertFalse(opened.holds_saved())

    def test_failed_scan_restore_clears_tone_and_keeps_latest_draft_and_saved_config(self):
        opened, backend = card()
        baseline = CardConfig((AwgConfig(0, (Tone(1, 100, 17),), (P(Gate((1,), 'flat', 200)),)),
                               AwgConfig(1, (Tone(0, 200, 44),))), (FLAT,))
        opened.write(baseline)
        opened.editor.open(None)
        session = opened.begin_tone_scan(0, 2, 70)
        opened.set_scan_frequency(session, 300)
        draft = command('set_tones', opened, awg=0, tones=[dict(index=2, frequency_hz=555, idle=25, phase=0)])
        self.assertFalse(draft['write_enabled'])
        backend.fail['awg_sequency_num_set'] = -3
        with self.assertRaisesRegex(Exception, 'awg_sequency_num_set'):
            opened.end_tone_scan(session)
        self.assertEqual(backend.ssb[opened.card_id, 0, 2][1], 0)
        self.assertEqual(backend.ssb[opened.card_id, 0, 1][1], 0)
        self.assertEqual(backend.ssb[opened.card_id, 1, 0][1], 44)
        self.assertIsNone(opened.scan_awg)
        self.assertFalse(opened.armed[0] or opened.holds_saved() or opened.safe)
        self.assertEqual(opened.editor.draft.awg(0).tone(2).frequency_hz, 555)
        self.assertIs(opened.saved, baseline)
        with self.assertRaisesRegex(RuntimeError, 'unknown'):
            opened.begin_tone_scan(0, 2, 70)
        del backend.fail['awg_sequency_num_set']
        self.assertFalse(command('write', opened)['dirty'])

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
        config = CardConfig((AwgConfig(0, (Tone(3, 80_000_000, 0),), (P(Gate((3,), 'ramp', 400)),)), AwgConfig(1)),
                            (Shape('ramp', (0.5, 1.0, 0.25), 1000),))
        opened.write(config)
        self.assertEqual((backend.timing[(0x170000, 0)], backend.segment_ticks[0x170000]), ({'num': 3}, 250))
        self.assertEqual(opened.armed, [True, False])
        backend.fail['awg_sequency_num_set'] = -3
        with self.assertRaisesRegex(AddressingCardError, r'awg_sequency_num_set returned -3'):
            opened.write(config)

    def test_write_programs_every_tone_then_the_compiled_sequences_and_waits_for_the_trigger(self):
        opened, backend = card()
        config = CardConfig((AwgConfig(0, (Tone(3, 80_000_000, 1000, 7), Tone(1, 90_000_000, 500)), (P(Gate((3,), 'ramp', 400)),)),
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
        self.assertIn(('ra_param_set', 0x170000, 0, 3, 1, 4, (0, 1, 2, 3), (200, 400, 100, 1000), (0, 0, 0, 0)), awg0)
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
        for key in ('awg', 'label', 'trigger_input', 'tones', 'program', 'durations', 'compiled',
                    'lanes', 'amplitude_limit', 'armed', 'started', 'safe'):
            self.assertIn(key, awg)
        for key in ('repeat', 'playing'):
            self.assertNotIn(key, awg)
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
        self.assertEqual((len(awg['tones']), awg['compiled']['segments_used'], state['grid_ns']), (49, 501 + 1, 1000), "the table's 501 segments and the idle one")
        self.assertEqual(awg['tones'][5], {'index': 5, 'frequency_hz': 100563990, 'idle': 0, 'idle_mode': 'off',
                                           'idle_custom': 0, 'phase': 5396, 'label': '', 'note': None})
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

    def test_batch_idle_modes_follow_output_level_preserve_custom_and_roundtrip(self):
        def row(index, **idle):
            return dict(index=index, frequency_hz=70_000_000 + index, phase=0, **idle)

        tones = [row(0, idle_mode='on', idle_custom=49), row(1, idle_mode='custom', idle_custom=0),
                 row(2, idle=18), row(3, idle=0)]
        state = command('set_tones', self.card, awg=0, tones=tones)
        self.assertEqual([t['idle'] for t in state['awgs'][0]['tones']], [30, 0, 18, 0])
        state = command('set_tones', self.card, awg=0, idle_on=80)
        self.assertEqual([t['idle'] for t in state['awgs'][0]['tones']], [80, 0, 18, 0])
        self.assertEqual(state['awgs'][1]['idle_on'], 30)
        config = self.card.editor.draft
        self.assertEqual(config_from_json(config_json(config)), config)
        # Legacy numerics keep both their serialized form and their explicit editor meaning.
        old_rows = config_json(config)['awgs'][0]['tones'][2:]
        self.assertEqual(old_rows, [row(2, idle=18), row(3, idle=0)])
        self.assertEqual([t['idle_mode'] for t in state['awgs'][0]['tones']], ['on', 'custom', 'custom', 'off'])
        digest = self.card.compile(config)[0].card_digest()
        state = command('set_tones', self.card, awg=0, tones=[row(0, idle_mode='on', idle_custom=19)])
        self.assertEqual(self.card.compile(self.card.editor.draft)[0].card_digest(), digest)
        self.assertNotEqual(self.card.editor.draft.digest(), config.digest())
        state = command('set_tones', self.card, awg=0, tones=[row(0, idle_mode='custom')])
        self.assertEqual(state['awgs'][0]['tones'][0]['idle'], 19)
        before_error = self.card.editor.draft
        with self.assertRaisesRegex(ValueError, 'idle_custom'):
            command('set_tones', self.card, awg=0, idle_on=2,
                    tones=[row(0, idle_mode='off'), row(1, idle_mode='custom', idle_custom=-1)])
        self.assertIs(before_error, self.card.editor.draft)

    def test_shapes_program_and_refusals(self):
        command('fill_frequencies', self.card, awg=1, start_hz=70_000_000, spacing_hz=500_000, first=0, count=3)
        state = command('import_shape', self.card, path=self.file('gauss.txt', b'amplitude,phase\n0.5,0\n1,10\n0.5,20\n'), sample_ns=8)
        shape, = state['shapes']
        self.assertEqual((shape['name'], shape['samples_amplitude'], shape['samples_phase'], shape['duration_ns']),
                         ('gauss', [0.5, 1.0, 0.5], [0, 10, 20], 24))
        program = [{'gates': [{'tones': [0, 1], 'shape': 'gauss', 'scale': 1000}]},
                   {'repeat': 2, 'items': [{'gates': [], 'duration_ns': 8}, {'gates': [{'tones': [2], 'shape': 'gauss', 'scale': 500}]}]}]
        state = command('set_program', self.card, awg=1, items=json.dumps(program))
        compiled = state['awgs'][1]['compiled']
        self.assertTrue(compiled['ok'], compiled['issues'])
        self.assertEqual((compiled['duration_ns'], state['grid_ns'], compiled['peak_sum']), (96, 8, 2000))
        self.assertEqual(state['grid_set_by'], "set by AWG1 (DAC2)'s shape 'gauss' (8 ns per point), wait 8 ns in AWG1 (DAC2) row 2, period 1")
        self.assertEqual(state['awgs'][1]['program'][1]['repeat'], 2)
        state = command('set_shape', self.card, name='gauss', new_name='pi', sample_ns=None)
        program = state['awgs'][1]['program']
        self.assertEqual((program[0]['gates'][0]['shape'], program[1]['items'][1]['gates'][0]['shape']), ('pi', 'pi'))
        program[1]['items'][0]['duration_ns'] = 10
        state = command('set_program', self.card, awg=1, items=json.dumps(program))
        self.assertIn('waits its duration, which must be a positive multiple of 4 ns', ' | '.join(state['awgs'][1]['compiled']['issues']))
        self.assertFalse(state['write_enabled'])
        with self.assertRaisesRegex(ValueError, 'positive multiple of 4 ns'):
            command('write', self.card)
        self.assertEqual(command('state', self.card)['status_word'], 'error')
        with self.assertRaisesRegex(ValueError, 'JSON text'):
            command('set_program', self.card, awg=1, items=[])
        with self.assertRaisesRegex(ValueError, 'blocks are not nested'):
            command('set_program', self.card, awg=1, items=json.dumps([{'repeat': 2, 'items': [{'repeat': 2, 'items': []}]}]))
        with self.assertRaisesRegex(ValueError, r"unknown fields \['shape', 'tones'\]"):
            command('set_program', self.card, awg=1, items=json.dumps([{'tones': [0], 'shape': 'pi'}]))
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
        self.assertEqual(state['awgs'][1]['program'][0]['gates'][0]['shape'], 'hardware_config_10.csv#5 (2)')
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
        self.assertEqual(state['awgs'][1]['program'][0]['gates'][0]['shape'], 'hardware_config_10.csv#5 (2)')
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

    def shaped(self):
        command('import_shape', self.card, path=self.file('g.txt', b'0.5\n1\n0.5\n'), sample_ns=8, name='gauss')
        command('set_tones', self.card, awg=1, tones=[{'index': k, 'frequency_hz': 5, 'idle': 0, 'phase': 0, 'label': ''} for k in (0, 1)])
        return command('set_program', self.card, awg=1, items=json.dumps(
            [{'gates': [{'tones': [0], 'shape': 'gauss', 'scale': 1000}]},
             {'repeat': 2, 'items': [{'gates': [{'tones': [1], 'shape': 'gauss', 'scale': 500}]}]}]))

    def test_a_shape_a_gate_plays_can_be_removed_and_the_gate_stays_a_draft(self):
        self.assertTrue(self.shaped()['awgs'][1]['compiled']['ok'])
        state = command('remove_shape', self.card, name='gauss')
        self.assertEqual(state['shapes'], [])
        program = state['awgs'][1]['program']
        self.assertEqual((program[0]['gates'][0]['shape'], program[1]['items'][0]['gates'][0]['shape']), ('gauss', 'gauss'))
        self.assertEqual(state['awgs'][1]['compiled']['issues'],
                         ["AWG1 (DAC2) row 1, gate 1: no shape named 'gauss'",
                          "AWG1 (DAC2) row 2, period 1 (repeat 1), gate 1: no shape named 'gauss'",
                          "AWG1 (DAC2) row 2, period 1 (repeat 2), gate 1: no shape named 'gauss'"])
        self.assertFalse(state['write_enabled'])
        self.assertIn("Shape 'gauss' removed; AWG1 (DAC2) row 1, AWG1 (DAC2) row 2 name no shape now", state['status'])
        with self.assertRaisesRegex(ValueError, "no shape named 'gauss'"):
            command('remove_shape', self.card, name='gauss')
        # A block with no periods yet, or a period with no gates and no duration yet, is a draft too.
        state = command('set_program', self.card, awg=1, items=json.dumps([{'repeat': 2, 'items': []}, {'gates': []}]))
        self.assertEqual(state['awgs'][1]['compiled']['issues'][0], 'AWG1 (DAC2) row 1: a block has no periods')
        self.assertIn('AWG1 (DAC2) row 2: a period with no gates waits its duration', state['awgs'][1]['compiled']['issues'][1])

    def test_a_shapes_length_per_point_and_name_change_in_one_command(self):
        self.shaped()
        state = command('set_shape', self.card, name='gauss', new_name='', sample_ns=1000)
        shape, = state['shapes']
        self.assertEqual((shape['name'], shape['sample_ns'], shape['duration_ns'], shape['samples_amplitude']),
                         ('gauss', 1000, 3000, [0.5, 1.0, 0.5]))
        self.assertEqual((state['grid_ns'], state['awgs'][1]['compiled']['duration_ns']), (1000, 9000 + 1000), 'the program follows')
        self.assertIn("Shape 'gauss': 1000 ns per point, 3000 ns long", state['status'])
        state = command('set_shape', self.card, name='gauss', new_name='pi', sample_ns=None)
        self.assertEqual(([shape['name'] for shape in state['shapes']], state['shapes'][0]['sample_ns']), (['pi'], 1000))
        program = state['awgs'][1]['program']
        self.assertEqual({gate['shape'] for period in [program[0], *program[1]['items']] for gate in period['gates']}, {'pi'})
        # Only the hardware's tick limits the length per point; a name only another shape's name.
        for wrong in (0, -4, 1002):
            with self.assertRaisesRegex(ValueError, 'positive multiple of 4 ns'):
                command('set_shape', self.card, name='pi', sample_ns=wrong)
        command('import_shape', self.card, path=self.file('h.txt', b'0.5\n1\n0.5\n'), sample_ns=8, name='other')
        with self.assertRaisesRegex(ValueError, "a shape named 'other' exists"):
            command('set_shape', self.card, name='pi', new_name='other')
        # Edited into another shape's content: both stay, each its own name.
        state = command('set_shape', self.card, name='other', sample_ns=1000)
        self.assertEqual([shape['name'] for shape in state['shapes']], ['pi', 'other'])
        self.assertIn("now the same as 'pi' (both kept)", state['status'])
        self.assertNotIn('editor_rename_shape', COMMANDS)

    def test_trigger_once_starts_a_sequence_that_plays_once_and_there_is_no_stop(self):
        command('import_shape', self.card, path=self.file('f.txt', b'1\n'), sample_ns=4)
        command('set_tones', self.card, awg=0, tones=[{'index': 0, 'frequency_hz': 5, 'idle': 0, 'phase': 0, 'label': ''}])
        command('set_program', self.card, awg=0, items=json.dumps([{'gates': [{'tones': [0], 'shape': 'f', 'scale': 50}]}]))
        command('write', self.card)
        self.assertIn('waits for DIO7 (or DIO6: both outputs): it plays its gates once per start; outside the gates each '
                      'tone holds its idle level', command('state', self.card)['status'])
        self.assertFalse(command('state', self.card)['awgs'][0]['started'])
        state = command('trigger_once', self.card, awg=0)
        self.assertEqual(self.backend.calls[-1], ('ra_run', 0x170000, 0))
        # One start plays the sequence once (the card has no looping; measured 2026-12-03).
        self.assertEqual((state['awgs'][0]['armed'], state['awgs'][0]['started'], state['awgs'][1]['started']), (True, True, False))
        self.assertIn('AWG0 (DAC1) started (plays once); outside the gates each tone holds its idle level', state['status'])
        self.assertEqual(self.card.snapshot()['state'], 'started (plays once)')
        self.assertFalse(any('repeat' in name for name in COMMANDS))
        state = command('safe', self.card)
        self.assertEqual((state['awgs'][0]['armed'], state['awgs'][0]['started']), (False, False))
        # Switching off is All off alone: a sequencer reset left the tones' idle level playing on the card.
        self.assertNotIn('editor_stop', COMMANDS)

    def test_trigger_both_starts_both_outputs_at_once_with_ra_run_double(self):
        command('import_shape', self.card, path=self.file('f.txt', b'1\n'), sample_ns=4)
        with self.assertRaisesRegex(RuntimeError, 'no output has a sequence loaded'):
            command('trigger_both', self.card)
        for awg in (0, 1):
            command('set_tones', self.card, awg=awg, tones=[{'index': 0, 'frequency_hz': 5, 'idle': 0, 'phase': 0, 'label': ''}])
        command('set_program', self.card, awg=0, items=json.dumps([{'gates': [{'tones': [0], 'shape': 'f', 'scale': 50}]}]))
        command('write', self.card)
        state = command('trigger_both', self.card)
        # The vendor program's 两维同时重排: one call for both outputs, what the DIO6 input does.
        self.assertEqual(self.backend.calls[-1], ('ra_runDouble', 0x170000))
        self.assertNotIn('ra_run', self.backend.names())
        self.assertEqual([(awg['armed'], awg['started']) for awg in state['awgs']], [(True, True), (False, False)])
        self.assertIn('Both outputs started (each plays once)', state['status'])
        self.assertEqual(self.card.snapshot()['state'], 'started (plays once)')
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

    def test_the_driver_check_gives_windows_device_list_as_it_is(self):
        from zlc_atom.devices.addressing.biaozhang_pxied01.diagnose import driver_diagnosis

        def asked():
            return {'service': 'Running', 'devices': [
                {'name': 'ADLINK SMBus Controller', 'class': 'System', 'status': 'OK', 'id': r'PCI\VEN_144A&DEV_1', 'location': ''},
                {'name': 'PXIe Card', 'class': 'Jungo', 'status': 'Error', 'problem': 'CM_PROB_FAILED_START', 'id': r'PCI\VEN_10EE&DEV_8025\4&2', 'location': 'PCI bus 7, device 0, function 0'}]}

        def refused():
            raise RuntimeError('Get-PnpDevice : Access is denied.')
        said = driver_diagnosis(asked).splitlines()
        self.assertEqual(said[1:4], [r'  name ADLINK SMBus Controller · class System · status OK · id PCI\VEN_144A&DEV_1',
                                     r'  name PXIe Card · class Jungo · status Error · problem CM_PROB_FAILED_START · location PCI bus 7, device 0, function 0 · id PCI\VEN_10EE&DEV_8025\4&2',
                                     'Service WinDriver6: Running'])
        self.assertIn('  none', driver_diagnosis(lambda: {'devices': [], 'service': ''}).splitlines())
        self.assertIn('RuntimeError: Get-PnpDevice : Access is denied.', driver_diagnosis(refused))


class ConfigFile(unittest.TestCase):
    """Save configuration / Open configuration: the draft as a file the operator names, through the same reader and
    writer as a card's saved configuration (ConfigStore).  The file is written here by Python, not the native helper."""

    def setUp(self):
        from unittest import mock
        from zlc_durable.readable import readable_json_bytes

        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        writer = mock.patch('zlc_atom.devices.addressing.store.write_readable_json',
                            lambda path, tree: pathlib.Path(path).write_bytes(readable_json_bytes(tree)))
        writer.start()
        self.addCleanup(writer.stop)
        self.card, self.backend = card()
        self.card.editor.open(None)
        command('import_shape', self.card, path=self.path('g.txt', b'0.5\n1\n0.5\n'), sample_ns=8, name='gauss')
        command('set_tones', self.card, awg=1, tones=[{'index': 2, 'frequency_hz': 80_000_000, 'idle': 40, 'phase': 3, 'label': 'atom B'}])
        command('set_program', self.card, awg=1, items=json.dumps(
            [{'gates': [], 'duration_ns': 16}, {'repeat': 2, 'items': [{'gates': [{'tones': [2], 'shape': 'gauss', 'scale': 900}]}]}]))
        self.config = self.card.editor.draft

    def path(self, name, data=None):
        path = pathlib.Path(self.folder.name) / name
        if data is not None:
            path.write_bytes(data)
        return str(path)

    def test_save_then_open_gives_the_same_draft_and_writes_nothing_to_the_card(self):
        target = self.path('lab.json')
        state = command('save_config', self.card, path=target)
        self.assertIn('Configuration saved to lab.json', state['status'])
        document = json.loads(pathlib.Path(target).read_text(encoding='utf-8'))
        self.assertEqual((document['format'], document['version']), ('zlc.addressing.configuration', 5))
        command('set_program', self.card, awg=1, items='[]')
        command('remove_shape', self.card, name='gauss')
        before = len(self.backend.calls)
        state = command('open_config', self.card, path=target)
        self.assertEqual(self.card.editor.draft, self.config)
        self.assertEqual(len(self.backend.calls), before, 'opening a file writes nothing to the card')
        self.assertTrue(state['dirty'])
        self.assertIn('Draft is the configuration in lab.json; card unchanged: Write to card writes it', state['status'])
        self.assertEqual(state['awgs'][1]['durations'][1]['duration_ns'], 48)
        files = self.card.editor.catalog()['files']
        self.assertEqual((files['save_config']['save'], files['save_config']['filter'], files['open_config']['save']),
                         (True, 'Addressing configuration (*.json)', False))

    def test_a_file_that_cannot_be_read_is_refused_and_the_draft_stays(self):
        good = json.loads(json.dumps(config_json(self.config)))
        for name, data, said in (('old.json', json.dumps(dict(good, version=4)).encode(), 'version 5'),
                                 ('broken.json', b'{"format": ', 'cannot be read'),
                                 ('gap.json', json.dumps(dict(good, awgs=[good['awgs'][0], dict(good['awgs'][1], program=[
                                     {'gates': [{'tones': [2], 'shape': 'gauss', 'scale': 1, 'gap_ns': 8}]}])])).encode(), 'gap_ns')):
            with self.assertRaisesRegex(ValueError, said):
                command('open_config', self.card, path=self.path(name, data))
            self.assertEqual(self.card.editor.draft, self.config, name)
        with self.assertRaisesRegex(ValueError, 'no configuration file at'):
            command('open_config', self.card, path=self.path('missing.json'))
        self.assertEqual(self.card.editor.draft, self.config)

    def test_a_saved_file_is_what_a_card_restores_one_reader_one_writer(self):
        from unittest import mock
        from zlc_atom.devices.addressing.store import ConfigStore

        target = self.path('lab.json')
        reads = []
        original = ConfigStore.load
        with mock.patch.object(ConfigStore, 'load', lambda store: reads.append(store.path.name) or original(store)):
            command('save_config', self.card, path=target)
            command('open_config', self.card, path=target)
            restored, backend = card(InMemoryPxie(TEST_CARDS), store=ConfigStore(target))
        self.assertEqual(reads, ['lab.json', 'lab.json'], 'the editor and the open read through ConfigStore.load')
        self.assertEqual(restored.saved, self.config)
        self.assertIn(('awg_sequency_num_set', 0x170000, 1, 8), backend.calls, 'the file written back to the card at its open')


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
        command('set_program', first, awg=1, items=json.dumps([{'gates': [], 'duration_ns': 16},
                                                                 {'gates': [{'tones': [2], 'shape': 'pi', 'scale': 1200}]}]))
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
        config = CardConfig((AwgConfig(0, (Tone(0, 5, 0), Tone(1, 6, 100)), (P(Gate((0,), 'flat', 900)),), 'table.csv'), AwgConfig(1)), (FLAT,))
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

    def test_what_stop_all_overtook_does_not_play(self):
        opened, backend, config = self.armed_card()
        stopped, compiling = [], opened.compile

        def compiled(asked):
            answer = compiling(asked)
            stopped.append(True)
            opened.make_safe('addressing')  # beside the write, which holds nothing while it compiles
            return answer
        with link.answering('editor_write', lambda: bool(stopped)):
            with mock.patch.object(opened, 'compile', compiled), self.assertRaisesRegex(RuntimeError, 'still waited when Stop was asked'):
                opened.write(config)
            for play in (lambda: opened.trigger_once(0), opened.trigger_both, lambda: opened.begin_tone_scan(0, 0, 100)):
                with self.assertRaisesRegex(RuntimeError, 'still waited when Stop was asked'):
                    play()
        self.assertTrue(opened.safe)
        self.assertEqual(set(backend.amplitudes(0x170000, 0).values()), {0})
        opened.write(config)  # asked after it
        self.assertFalse(opened.safe)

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
            'outputs': [{'awg': 0, 'tones': 2, 'program_rows': 1, 'segments': 2, 'grid_ns': 8, 'peak_sum': 1000,
                         'source': 'table.csv'}]}})
        opened.trigger_once(0)
        self.assertEqual(opened.snapshot()['state'], 'started (plays once)')
        opened.all_off()
        self.assertEqual(opened.snapshot()['state'], 'off')
        self.assertEqual(card()[0].snapshot(), {'card': '0x170000', 'state': 'off'})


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
        self.assertEqual(state['awgs'][0]['tones'], [{**tone, 'frequency_hz': 81_000_000, 'idle_mode': 'custom',
                                                     'idle_custom': 100, 'note': None}])
        with self.assertRaisesRegex(ValueError, 'a tone row is whole'):
            self.send('set_tones', awg=0, tones=[{'index': 3, 'frequency_hz': 82_000_000}])
        state = self.send('set_tones', awg=0, tones=[{'index': 3, 'remove': True}])
        self.assertEqual(state['awgs'][0]['tones'], [])

    def test_idle_mode_rows_and_output_level_alone_go_through_native_projection(self):
        tones = [dict(index=3, frequency_hz=80, idle_mode='on', idle_custom=20, phase=0),
                 dict(index=5, frequency_hz=90, idle_mode='off', idle_custom=90, phase=0)]
        state = self.send('set_tones', awg=0, idle_on=45, tones=tones)
        self.assertEqual([t['idle'] for t in state['awgs'][0]['tones']], [45, 0])
        state = self.send('set_tones', awg=0, idle_on=70)
        self.assertEqual([t['idle'] for t in state['awgs'][0]['tones']], [70, 0])
        state = self.send('set_tones', awg=0, tones=[dict(t, idle_mode='custom') for t in tones])
        self.assertEqual([t['idle'] for t in state['awgs'][0]['tones']], [20, 90])

    def test_a_gate_not_yet_filled_in_is_a_draft_the_compiler_lists(self):
        state = self.send('set_program', awg=1, items=json.dumps([{'gates': [{'tones': [], 'shape': '', 'scale': 0, 'phase': 0}]}]))
        compiled = state['awgs'][1]['compiled']
        self.assertFalse(compiled['ok'])
        self.assertEqual(compiled['issues'], ['AWG1 (DAC2) row 1, gate 1 has no tones', 'AWG1 (DAC2) row 1, gate 1 has no shape'])
        self.assertFalse(state['write_enabled'])
        self.assertEqual(state['awgs'][1]['program'][0]['gates'][0]['tones'], [])


if __name__ == '__main__':
    unittest.main()
