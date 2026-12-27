"""A node for the host's own tests: it never looks at Stop (PLUGIN_PROTOCOL §7, a Stop the host enforces).

``mode`` says what it does until it is stopped:

- ``python``: counts in pure Python;
- ``numpy``: one large SVD after another, each one C call (``SIZE`` square: about a second here);
- ``swallowing``: counts, and takes the first interrupt for a failure of its own and goes on;
- ``calling``: asks the core again and again (``ctx.core("slow")``), each answer long in coming;
- ``sealing``: counts, seals its run accepting a Stop, counts three seconds more and returns;
- ``failing``: heeds the Stop, and what it does as it leaves goes wrong.

Each leaves through its ``finally``, which asks the core once more (``ctx.core("cleanup")``):
a device call its cleanup must not skip.
"""

import time

import numpy as np
from zlc_atom.authoring import AuthoringField, AuthoringSchema
from zlc_atom.nodes._framework.pulse import check_cancelled
from zlc_plugin import NodeKind, NodeType

#: The matrix the ``numpy`` mode decomposes.
SIZE = 500
SCHEMA = AuthoringSchema((AuthoringField("mode", "str", "Mode", "python"),))


def _step(count):
    return count + 1


class Unheeding:
    def __init__(self, mode):
        self.mode = mode

    def execute(self, context):
        try:
            if self.mode == "numpy":
                matrix = np.random.default_rng(0).standard_normal((SIZE, SIZE))
                while True:
                    np.linalg.svd(matrix)
            if self.mode == "calling":
                while True:
                    context.core("slow")
            if self.mode == "sealing":
                # Counts half a second, then seals what it has (a Stop that came first is
                # accepted) and counts three seconds more: its terminal work is not cancellable.
                began, count = time.monotonic(), 0
                while time.monotonic() - began < 0.5:
                    count = _step(count)
                context.seal_terminal(accept_stop=True)
                while time.monotonic() - began < 3.5:
                    count = _step(count)
                return {"counted": count > 0}
            if self.mode == "failing":
                try:
                    while True:
                        check_cancelled(context)
                        time.sleep(0.01)
                finally:
                    raise RuntimeError("the shutter did not close")
            swallowed = self.mode != "swallowing"
            count = 0
            while True:
                try:
                    # The whole loop inside: wherever the interrupt lands, this is what takes it.
                    while True:
                        count = _step(count)
                except BaseException:
                    if swallowed:
                        raise
                    swallowed = True
        finally:
            context.core("cleanup")


LOGIC_NODE = NodeType("unheeding", NodeKind.TASK, SCHEMA, description="Never looks at Stop.",
                      build=lambda mode: Unheeding(mode))
