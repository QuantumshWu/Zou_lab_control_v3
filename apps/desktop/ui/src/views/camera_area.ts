import type { Panel } from "../protocol.js";
import type { LogicRow } from "../workbench.js";

export type CameraGeometry = { sensor_shape_yx: [number, number]; binning_yx: [number, number] };
export type CameraArea = { panel: string; values: { roi_x: number; roi_y: number; roi_width: number; roi_height: number } };
type Rectangle = { kind: string; value: { x: [number, number]; y: [number, number] } };

/** Areas drawn on camera frame outputs. These two contracts publish the spatial axes in
 * sensor pixels. The semantic fate controls tell which plotted direction carries each axis. */
export function cameraAreas(panels: readonly Panel[], rows: readonly LogicRow[], camera: string, geometry: CameraGeometry): CameraArea[] {
  const areas: CameraArea[] = [];
  for (const panel of panels) {
    if (panel.kind !== "image" || !panel.frame || panel.authoring_pending || panel.error) continue;
    const source = panel.source_signal;
    const producer = rows.find(row => row.device_keys.camera === camera && row.outputs.some(output =>
      output.signal === source && ["camera.frames", "waveguide.modulation-image"].includes(output.contract)));
    if (!producer) continue;
    const selectors = (panel as Panel & { target?: { selectors?: Rectangle[] } }).target?.selectors;
    const area = selectors?.find(selector => selector.kind === "area")?.value;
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
    if (right > left && bottom > top) areas.push({ panel: panel.id,
      values: { roi_x: left, roi_y: top, roi_width: right-left, roi_height: bottom-top } });
  }
  return areas;
}
