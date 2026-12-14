//! Fork presence pin (denkhaus/work#2136): the plain `shell` tool STATES its
//! timeout contract instead of clamping silently.
//!
//! Upstream's description said only "Provide timeout_ms for long-running
//! commands" while the executor quietly took `.min(max_command_timeout_ms)`
//! — a run that asked for 900000 ms died at the 600000 ms default cap with
//! zero output and no warning that the cap existed. The fork formats the
//! default, the cap, and the clamp into the description from the options
//! the tool was built with, and logs a clamp when it happens (the unit
//! tests in `src/tools/fork_timeout_cap.rs`).
//!
//! These tests live in the fork tree; the Fabro-side seam pin
//! (`lib/components/fabro-petri/tests/fork_shell_timeout_cap.rs`) fails
//! when a vendor import from a fork state without this feature rewrites
//! the tree cleanly.

use lithos_llm::types::ToolDefinitionKind;
use pebble_coding_agent::tools::{NativeToolOptions, make_shell_tool_with_options};

fn description_of(options: &NativeToolOptions) -> String {
    make_shell_tool_with_options(options)
        .definition()
        .description
        .clone()
}

/// The red-first pin from the finding: with the default options (600000 ms
/// cap, 10000 ms default) the description must state both numbers and the
/// clamp, so no run passes 900000 blind again.
#[test]
fn the_default_description_states_the_cap_and_the_clamp() {
    let description = description_of(&NativeToolOptions::default());

    assert!(description.contains("600000"), "got: {description}");
    assert!(description.contains("10000"), "got: {description}");
    assert!(
        description.contains("clamped down to the cap"),
        "got: {description}"
    );
    assert!(
        description.contains("stopped and reported as timed_out"),
        "got: {description}"
    );
}

/// The numbers are formatted from the options that built the tool, never
/// typed into the prose: a different cap must be the one named.
#[test]
fn the_description_names_the_options_that_built_it() {
    let options = NativeToolOptions {
        default_command_timeout_ms: 25_000,
        max_command_timeout_ms:     45_000,
    };
    let description = description_of(&options);

    assert!(description.contains("25000"), "got: {description}");
    assert!(description.contains("45000"), "got: {description}");
    assert!(!description.contains("600000"), "got: {description}");
    assert!(!description.contains("10000"), "got: {description}");
}

/// The fix is the description and the clamp's visibility, not a new
/// argument: the wire schema still takes command, timeout_ms, and
/// description, with command alone required.
#[test]
fn the_wire_schema_is_unchanged() {
    let tool = make_shell_tool_with_options(&NativeToolOptions::default());
    let schema = match &tool.definition().kind {
        ToolDefinitionKind::Function { input_schema } => input_schema,
        other => panic!("the shell tool must stay a function tool, got {other:?}"),
    };

    assert_eq!(
        schema.get("required"),
        Some(&serde_json::json!(["command"])),
        "got: {schema}"
    );
    for property in ["command", "timeout_ms", "description"] {
        assert!(
            schema.pointer(&format!("/properties/{property}")).is_some(),
            "the schema must still carry the {property} property"
        );
    }
}
