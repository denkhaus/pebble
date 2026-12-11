//! Fork (denkhaus/pebble `fabro`, denkhaus/work#2136): the plain shell
//! tool's timeout cap, stated where the model can read it.
//!
//! Upstream clamps a requested `timeout_ms` silently at
//! [`max_command_timeout_ms`](crate::config::NativeToolOptions::max_command_timeout_ms):
//! a run that asked for 900000 ms died at the 600000 ms default cap with
//! zero output, and the tool description said nothing about any cap. The
//! honest-cap arm of the fix: the description states the default, the cap,
//! and what the executor does with a larger request — every number
//! formatted from the options the tool was built with, never typed into
//! the prose a second time — and a clamp is logged, so the silent kill is
//! at least observable to the operator.
//!
//! This module is fork-owned on purpose (absorbed-regression class): a
//! vendor import from a fork state without it must fail the fork-only
//! presence tests, never quietly restore the silent clamp.

use tracing::warn;

/// The plain shell tool's description, stating its timeout contract.
///
/// Both numbers are formatted from the options the tool was built with, so
/// the prose cannot drift from the clamp the executor actually applies.
#[must_use]
pub(crate) fn shell_tool_description(default_timeout_ms: u64, max_timeout_ms: u64) -> String {
    format!(
        "Execute Bash commands for terminal operations, package managers, tests and builds. \
         Use dedicated tools for file reads, file edits, filename searches, and content \
         searches. `timeout_ms` defaults to {default_timeout_ms} ms and is capped at \
         {max_timeout_ms} ms: a request above the cap is clamped down to the cap before \
         the command runs, and a command still running at the effective timeout is stopped \
         and reported as timed_out. A command that needs longer than the cap must be run in \
         the background and polled, not given a timeout the tool cannot honor."
    )
}

/// The timeout a shell call runs with, and the clamp made observable.
///
/// A missing request uses the default. A request above the cap is clamped
/// down to the cap — the one behavior the old silent `.min` hid from
/// everyone but the wall clock — and the clamp is logged with both the
/// requested and the effective timeout.
pub(crate) fn effective_timeout_ms(
    requested: Option<u64>,
    default_timeout_ms: u64,
    max_timeout_ms: u64,
) -> u64 {
    let requested = requested.unwrap_or(default_timeout_ms);
    if requested > max_timeout_ms {
        warn!(
            requested_ms = requested,
            effective_ms = max_timeout_ms,
            "timeout_ms above the shell tool cap is clamped to the cap"
        );
        max_timeout_ms
    } else {
        requested
    }
}

#[cfg(test)]
mod tests {
    use super::effective_timeout_ms;

    #[test]
    fn a_missing_request_uses_the_default() {
        assert_eq!(effective_timeout_ms(None, 10_000, 600_000), 10_000);
    }

    #[test]
    fn a_request_within_the_cap_passes_through() {
        assert_eq!(effective_timeout_ms(Some(5_000), 10_000, 600_000), 5_000);
    }

    #[test]
    fn a_request_at_the_cap_is_not_clamped() {
        assert_eq!(
            effective_timeout_ms(Some(600_000), 10_000, 600_000),
            600_000
        );
    }

    #[test]
    fn a_request_above_the_cap_is_clamped_to_the_cap() {
        // The red-first shape from the finding: 900000 requested, 600000
        // honored — but now the description said so before the call.
        assert_eq!(
            effective_timeout_ms(Some(900_000), 10_000, 600_000),
            600_000
        );
    }
}
