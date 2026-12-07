"""A node for the application's tests: fits Gaussian spots on synthetic patches inside its run,
by ``zlc_plugin.fit.fit_gaussian_spots`` (``run.fit`` with ``images``) and as groups by
``zlc_plugin.fit.fit_spot_groups`` (``run.fit`` with ``centers``).

``cells`` 9 x 9 patches of one spot each, the third cut by a frame's edge after six columns
(NaN beyond); answers the patches, their origins and what the fit gave, and the same patches fitted
as groups started on each spot's whole pixel with a padding row, centres within a pixel. ``answer`` false
answers nothing of them (a batch too large to send back, there to be stopped)."""

import numpy as np
from zlc_atom.authoring import AuthoringField, AuthoringSchema
from zlc_plugin import NodeKind, NodeType
from zlc_plugin.fit import fit_gaussian_spots, fit_spot_groups

SCHEMA = AuthoringSchema((AuthoringField("cells", "int", "Patches", 4, minimum=1),
                          AuthoringField("answer", "bool", "Answer the fits", True)))


def patches(cells):
    """Each patch's spot, centre and sigma drawn from a fixed generator, with a little noise."""

    generator = np.random.default_rng(7)
    origin = np.column_stack((generator.integers(0, 500, cells), generator.integers(0, 500, cells))).astype(float)
    centre = origin + 4.0 + generator.uniform(-1.0, 1.0, (cells, 2))
    sigma = generator.uniform(0.8, 1.6, (cells, 2))
    yy, xx = np.mgrid[0:9, 0:9]
    x = origin[:, 0, None, None] + xx
    y = origin[:, 1, None, None] + yy
    images = 2.0 + 50.0 * np.exp(-0.5 * (((x - centre[:, 0, None, None]) / sigma[:, 0, None, None]) ** 2
                                         + ((y - centre[:, 1, None, None]) / sigma[:, 1, None, None]) ** 2))
    images += generator.normal(0.0, 0.5, images.shape)
    if cells > 2:
        images[2, :, 6:] = np.nan
    return images, origin


def listed(values):
    return [[None if not np.isfinite(value) else float(value) for value in row] for row in values]


class SpotFitter:
    def __init__(self, cells, answer):
        self.cells, self.answer = int(cells), bool(answer)

    def execute(self, context):
        images, origin = patches(self.cells)
        spots = fit_gaussian_spots(images, origin)
        if not self.answer:
            return {"fitted": int(spots.fitted.sum())}
        starts = np.full((self.cells, 2, 2), np.nan)
        starts[:, 0] = np.rint(origin + 4.0)
        groups = fit_spot_groups(images, origin, starts, sigma=1.2, center_reach=1.0)
        return {"patches": [listed(patch) for patch in images], "origin": origin.tolist(), "centers": listed(spots.centers_xy),
                "sigmas": listed(spots.sigmas_xy), "fitted": spots.fitted.tolist(), "starts": [listed(cell) for cell in starts],
                "group_centers": listed(groups.centers_xy[:, 0]), "group_sigmas": listed(groups.sigmas_xy), "group_fitted": groups.fitted.tolist()}


LOGIC_NODE = NodeType("spot_fitter", NodeKind.MEASUREMENT, SCHEMA, description="Fits Gaussian spots inside its run.",
                      build=lambda cells, answer: SpotFitter(cells, answer))
