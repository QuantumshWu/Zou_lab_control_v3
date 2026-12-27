"""The SLM Editor's own words beside its device's: a virtual SLM over a stand-in world."""
import pathlib
import sys
import time
import types
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / 'science' / 'src'))
from zlc_atom.devices.simulation.slm.device import VirtualSLM
from zlc_atom.devices.slm import editor as slm_editor
from zlc_atom.devices.slm.editor import SlmEditor

SHAPE = (120, 160)


class World(types.SimpleNamespace):
    slm_shape_yx = SHAPE
    commanded_phase = np.zeros(SHAPE)

    def apply_slm_phase(self, radians):
        self.commanded_phase = np.array(radians, copy=True)
        return self.commanded_phase


class Errors(unittest.TestCase):
    def until(self, editor, holds):
        for _ in range(500):
            state = editor.state()
            if holds(state):
                return state
            time.sleep(0.02)
        self.fail(f"it never came: {state['status']!r}, {state['error']!r}")

    def test_the_devices_error_goes_with_its_next_answer_and_a_commands_own_stays(self):
        solve = mock.patch.object(slm_editor, 'solve_phase', lambda target, **_settings: (np.zeros(target.shape), {'method': 'nothing'}))
        solve.start()
        self.addCleanup(solve.stop)
        editor = SlmEditor(VirtualSLM(World(), identity='slm'), lambda _kind, _value: True, 'slm')
        self.addCleanup(editor.close)
        self.until(editor, lambda state: state['solved'])
        with mock.patch.object(editor, '_read_device_state', side_effect=RuntimeError('link down')):
            state = self.until(editor, lambda state: state['error'])
            self.assertEqual((state['error'], state['device_status']), ('Device state unavailable: link down',) * 2)
        self.until(editor, lambda state: state['error'] is None)

        def refused():
            raise ValueError('Device state unavailable: said by a file')
        with self.assertRaises(ValueError):
            editor.work('Target loaded', refused)
        time.sleep(0.3)
        self.assertEqual(editor.state()['error'], 'Device state unavailable: said by a file', 'the device was read since')
        editor.send()
        state = editor.state()
        self.assertEqual((state['error'], state['command_revision'], state['device_diverged'], state['send_enabled']), (None, 1, False, True))
        self.assertEqual(editor._context_command_receipt['command_revision'], 1)


if __name__ == '__main__':
    unittest.main()
