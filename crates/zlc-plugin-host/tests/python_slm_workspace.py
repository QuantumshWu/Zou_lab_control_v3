"""The resident rearrangement workspace across runs, with stand-ins for its GPU: no CUDA is loaded."""
import pathlib
import sys
import types
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / 'science' / 'src'))
from zlc_atom.devices.slm import solver


class Resident(unittest.TestCase):
    def test_a_workspace_is_kept_whatever_a_run_ended_on_and_made_anew_when_its_gpu_failed(self):
        made, closed = [], []

        def prepare(source_yx, target_yx, *, minimum_separation, stop_requested=None):
            cp = types.SimpleNamespace(cuda=types.SimpleNamespace(Device=lambda: types.SimpleNamespace(id=0)))
            workspace = {'gpu': {'cp': cp, 'keeper': {'error': None, 'device': 0}}, 'minimum_separation': minimum_separation}
            workspace['close'] = lambda: closed.append(workspace)
            made.append(workspace)
            return workspace

        def borrow(failure=None):
            with solver.acquire_rearrangement(np.zeros((1, 2)), np.ones((1, 2)), minimum_separation=2.0) as (workspace, reused):
                if failure is not None:
                    raise failure
                return workspace, reused

        with mock.patch.object(solver, 'prepare_rearrangement', prepare), mock.patch.object(solver, '_REARRANGEMENT_RESIDENT', None):
            first, reused = borrow()
            self.assertFalse(reused)
            # What a run failed on is its own: the words and the class of its error say nothing of the workspace.
            for failure in (ValueError('SLM cuBLAS analysis failed (4)'), InterruptedError('stopped')):
                with self.assertRaises(type(failure)):
                    borrow(failure)
            self.assertEqual((borrow(), closed), ((first, True), []))
            # Its heater met the GPU's failure between the runs.
            first['gpu']['keeper']['error'] = RuntimeError('unspecified launch failure')
            second, reused = borrow()
            self.assertEqual((reused, closed, len(made)), (False, [first], 2))
            self.assertIsNot(second, first)


if __name__ == '__main__':
    unittest.main()
