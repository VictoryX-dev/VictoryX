//! Ordering when a guest executes the same closed recording again.

use super::{Host, HostList, WHY_FENCE, landed_through, relay, relay_wait};
use crate::list::{self, Detached};
use std::sync::atomic::Ordering;

#[cfg(test)]
pub(crate) static WAITING_FOR_REPLAY: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

pub(super) fn execute_repeated(
    host: &Host,
    lists: &[Detached],
    order: &[usize],
    parts: &[usize],
) -> bool {
    let repeats = list::execution_ends(lists, order);
    if repeats.is_empty() {
        return false;
    }
    let mut from = 0;
    for to in repeats.into_iter().chain([order.len()]) {
        let runs: Vec<_> = order[from..to].iter().map(|&i| lists[i].clone()).collect();
        let run_order = (0..runs.len()).collect();
        let next_parts: Vec<_> = parts
            .iter()
            .filter(|&&p| from < p && p < to)
            .map(|&p| p - from)
            .collect();
        host.execute_parts(runs, run_order, &next_parts);
        from = to;
    }
    true
}

/// A recording reuses its command list, prelude, scratch and readbacks.
/// Wait only for reuse of that recording, before any submission-time
/// writes. No mapping lease has been acquired yet.
pub(super) fn prepare(host: &Host, submitted: &mut u64, runs: &[&HostList]) {
    let landed = landed_through();
    let mut previous = 0u64;
    for list in runs {
        let last = list.last_late.load(Ordering::Relaxed);
        if list.is_concurrent_replay_safe() {
            if last > landed {
                crate::prebuild_v2::note_concurrent_replay();
            }
            continue;
        }
        previous = previous.max(last);
    }
    if previous > landed {
        #[cfg(test)]
        WAITING_FOR_REPLAY.fetch_add(1, Ordering::Release);
        if relay() {
            relay_wait(WHY_FENCE, |_| landed_through() >= previous);
        } else {
            // This landing path merges its whole pending batch.
            host.settle(submitted, WHY_FENCE);
        }
    }
    if previous != 0 && super::card_steps::stage() != 0 {
        for list in runs {
            if list.last_late.load(Ordering::Relaxed) != 0 {
                super::card_steps::restore_recorded_slots(list);
            }
        }
    }
}

pub(super) fn submitted(runs: &[&HostList], number: u64) {
    for list in runs {
        list.last_late.store(number, Ordering::Relaxed);
    }
}
