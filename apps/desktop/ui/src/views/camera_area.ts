import type { Panel } from "../protocol.js";
import type { LogicRow } from "../workbench.js";

export type CameraGeometry = { sensor_shape_yx: [number, number]; binning_yx: [number, number] };
/** An area drawn over a camera's frames: the panel, the facet it was drawn in (a facet grid's; null on a single
 * picture), the words a menu names it by, and the ROI it is in sensor pixels. */
export type CameraArea = { panel: string; facet: number | null; label: string; values: { roi_x: number; roi_y: number; roi_width: number; roi_height: number } };
type Rectangle = { kind: string; value: { x: [number, number]; y: [number, number] }; facet_index?: number | null };

/** Areas drawn over a camera's frames, whatever panel shows them -- an image, or a facet grid of its frames
 * (Camera Measurement's own preview): what makes an area a sensor rectangle is what the panel shows, not its kind.
 * The panel's source is a frames output of this camera (camera.frames, waveguide.modulation-image: their spatial
 * axes are in sensor pixels, the camera's ROI offset included), and its semantic fates put both spatial axes on
 * the plotted directions (an image cell: one on x, the other on y; a curve or a reduction plots no rectangle of
 * them).  The area is then in sensor pixels; each coordinate names the first sensor pixel of its (binned) sample,
 * so the rectangle ends one sample past the last -- the device's rule (camera/authoring.py
 * _selected_sensor_interval, which an area drawn on the producer's own panel goes through). */
export function cameraAreas(panels: readonly Panel[], rows: readonly LogicRow[], camera: string, geometry: CameraGeometry): CameraArea[] {
  const areas: CameraArea[] = [];
  for (const panel of panels) {
    if (!panel.frame || panel.authoring_pending || panel.error) continue;
    const source = panel.source_signal;
    const producer = rows.find(row => row.device_keys.camera === camera && row.outputs.some(output =>
      output.signal === source && ["camera.frames", "waveguide.modulation-image"].includes(output.contract)));
    if (!producer) continue;
    const selectors = (panel as Panel & { target?: { selectors?: Rectangle[] } }).target?.selectors;
    const selector = selectors?.find(item => item.kind === "area"), area = selector?.value;
    if (!area || ![...area.x, ...area.y].every(Number.isFinite)) continue;
    const direction = (role: string) => panel.controls?.find(control => control.section === "semantic"
      && control.name.startsWith("fate:cell_data:") && control.name.endsWith("." + role))?.value;
    const horizontal = direction("spatial-x"), vertical = direction("spatial-y");
    if ((horizontal !== "x" && horizontal !== "y") || (vertical !== "x" && vertical !== "y") || horizontal === vertical) continue;
    const interval = (bounds: number[], axis: 0 | 1): [number, number] => [
      Math.max(0, Math.ceil(Math.min(...bounds))),
      Math.min(geometry.sensor_shape_yx[axis], Math.floor(Math.max(...bounds)) + geometry.binning_yx[axis]),
    ];
    const [left, right] = interval(area[horizontal], 1), [top, bottom] = interval(area[vertical], 0);
    // A panel holds one area; drawn in a facet of a grid, the menu says which.
    const facet = typeof selector?.facet_index === "number" ? selector.facet_index : null;
    const name = panel.caption_id || panel.title || panel.id;
    if (right > left && bottom > top) areas.push({ panel: panel.id, facet, label: facet === null ? name : `${name} · facet ${facet + 1}`,
      values: { roi_x: left, roi_y: top, roi_width: right-left, roi_height: bottom-top } });
  }
  return areas;
}
