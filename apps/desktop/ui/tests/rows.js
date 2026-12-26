// A row of the state as the workbench writes it (docs/WORKBENCH_COMMANDS.md §3): what it says of its thing at its own
// level, and under `form` what only its window needs, to draw it. A test gives a row's keys in one list; they are put here.
const NODE_FORM = ['description', 'source_label', 'source_gate', 'source_choices', 'source_tree', 'device_choices', 'device_labels', 'device_gates',
  'artifact_specs', 'selector_fields', 'preview_offered', 'editor_facts', 'editor_facts_error', 'editor_facts_pending', 'controls'];
const FIELD_SAYS = ['name', 'label', 'current', 'unit', 'editable', 'reason'];
const rowOf = (keys, drawn) => {
  const row = {}, form = {};
  for (const [key, value] of Object.entries(keys)) (drawn(key) ? form : row)[key] = value;
  return { ...row, form };
};
/** A Logic node's row. */
export const nodeOf = keys => rowOf(keys, key => NODE_FORM.includes(key));
/** A field of a device's row. */
export const fieldOf = keys => rowOf(keys, key => !FIELD_SAYS.includes(key));
