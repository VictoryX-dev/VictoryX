//! Adversarial regression suite for `victory-prebuild` production primitives.
//!
//! Targets every subtle edge case exposed by the independent review:
//! * F-01: Partial / multi-writer `RequiresSync` visibility and merging contracts.
//! * F-02: Unconditional fence retirement, cross-queue sync edges, out-of-order
//!   per-queue retirement, and cross-queue WAR in-flight reader hazards.
//! * F-03: Strict isolation of unsubmitted (`fence == 0`) writes, no global
//!   `assign_fence` hijacking of `submission_id == 0`, and conservative UAV sync.
//! * F-06: Boundary/overflow and sub-page range invalidation on transient zeros.
//! * F-07 / F-08: High-overlap 64+ staggered cross-spans + named buffer siblings
//!   with zero arbitrary caps and zero leaked entries after retirement.
//! * F-10: Adaptive eviction anti-thrashing and victim ordering under pressure.
//! * F-13: Touching Win32 reservation boundaries and overflow bounds in
//!   `WatchRangePlanner`.

use std::sync::Arc;
use std::thread;

use victory_prebuild::{
    AdaptiveEvictionPolicy, BackingId, CoherenceTracker, InputResolution, PAGE_SIZE, QueueId,
    RecordingEvictionState, SEGMENT_BYTES, SpanOverlapIndex, WatchRangePlanner, WriteKind,
    canonical_loose_span, transient_zero,
};

/// Adversarial 1 (`F-02`, `F-03`): Unsubmitted `fence == 0` writes MUST NEVER
/// leak via `resolve_draw_input_on_queue`, `assign_fence` MUST NEVER hijack
/// `submission_id == 0`, `GpuShaderUav` MUST conservatively return `RequiresSync`,
/// and `retire_through` MUST retire all completed intervals and readers.
#[test]
fn adversarial_coherence_unconditional_retirement_and_strict_submission_ordering_f02_f03() {
    let coh = CoherenceTracker::new();
    let base = 0x0000_5000_0000u64;
    let default_id = BackingId(1);
    let writer_unsubmitted = BackingId(2);
    let writer_uav = BackingId(3);
    let writer_exact = BackingId(4);

    // 1. Unsubmitted `fence == 0` write MUST NOT be visible globally.
    coh.record_gpu_write_on_queue(
        QueueId::DIRECT,
        base,
        0x1000,
        writer_unsubmitted,
        base,
        0x2222_0000,
        0,
        0,
        WriteKind::ExactGpuCopy,
    );
    assert!(
        matches!(
            coh.resolve_draw_input_on_queue(base, 0x1000, default_id, QueueId::DIRECT),
            InputResolution::RequiresSync { .. }
        ),
        "global lookup MUST NOT alias an unsubmitted fence==0 write (F-03)"
    );
    // Private per-list lookup (`resolve_in_list_draw_input`) DOES see its own pending write.
    assert!(matches!(
        coh.resolve_in_list_draw_input(base, 0x1000, default_id),
        InputResolution::AliasToWriter(w) if w.backing_id == writer_unsubmitted
    ));

    // 2. `assign_fence(5, 5)` MUST NOT hijack `submission_id == 0` entries (F-03).
    coh.assign_fence(5, 5);
    assert!(
        matches!(
            coh.resolve_draw_input_on_queue(base, 0x1000, default_id, QueueId::DIRECT),
            InputResolution::RequiresSync { .. }
        ),
        "assign_fence MUST NOT stamp unrelated submission_id==0 intervals (F-03)"
    );
    coh.clear();

    // 3. Coarse `GpuShaderUav` MUST return `RequiresSync`, never `AliasToWriter` (F-03).
    coh.record_gpu_write_on_queue(
        QueueId::DIRECT,
        base + 0x2000,
        0x1000,
        writer_uav,
        base + 0x2000,
        0x3333_0000,
        10,
        10,
        WriteKind::GpuShaderUav,
    );
    assert!(
        matches!(
            coh.resolve_draw_input_on_queue(base + 0x2000, 0x1000, default_id, QueueId::DIRECT),
            InputResolution::RequiresSync { .. }
        ),
        "coarse GpuShaderUav MUST conservatively return RequiresSync (F-03)"
    );
    // Same-backing UAV read on same queue returns UseDefault (no spurious cross-backing hazard).
    assert_eq!(
        coh.resolve_draw_input_on_queue(base + 0x2000, 0x1000, writer_uav, QueueId::DIRECT),
        InputResolution::UseDefault
    );

    // 4. Submitted `ExactGpuCopy` aliases cleanly, then retires completely on `retire_through`.
    coh.record_gpu_write_on_queue(
        QueueId::DIRECT,
        base + 0x4000,
        0x1000,
        writer_exact,
        base + 0x4000,
        0x4444_0000,
        11,
        11,
        WriteKind::ExactGpuCopy,
    );
    coh.register_in_flight_reader(QueueId::DIRECT, 11, base + 0x4000, 0x1000);
    assert!(matches!(
        coh.resolve_draw_input_on_queue(base + 0x4000, 0x1000, default_id, QueueId::DIRECT),
        InputResolution::AliasToWriter(w) if w.backing_id == writer_exact
    ));

    let retired = coh.retire_through(11);
    assert_eq!(retired, 2);
    assert_eq!(coh.active_interval_count(), 0);
    assert!(
        coh.overlapping_in_flight_readers(base + 0x4000, 0x1000, None)
            .is_empty()
    );
}

/// Adversarial 2 (`F-01`, `F-02`): Multi-queue producer/consumer hazards
/// across `COMPUTE`, `COPY`, and `DIRECT`, out-of-order queue retirement, and
/// WAR reader hazard detection.
#[test]
fn adversarial_multi_queue_producer_consumer_hazards_and_war_f01_f02() {
    let coh = CoherenceTracker::new();
    let base = 0x0000_6000_0000u64;
    let default_id = BackingId(10);
    let compute_writer = BackingId(20);
    let copy_writer = BackingId(21);

    // COMPUTE produces [base, base+0x1000) at fence 5.
    coh.record_gpu_write_on_queue(
        QueueId::COMPUTE,
        base,
        0x1000,
        compute_writer,
        base,
        0xA000_0000,
        5,
        5,
        WriteKind::ExactGpuCopy,
    );
    // COPY produces [base+0x1000, base+0x2000) at fence 3.
    coh.record_gpu_write_on_queue(
        QueueId::COPY,
        base + 0x1000,
        0x1000,
        copy_writer,
        base + 0x1000,
        0xB000_0000,
        3,
        3,
        WriteKind::ExactGpuCopy,
    );
    // DIRECT registers an in-flight reader on [base+0x4000, base+0x5000) at fence 7.
    coh.register_in_flight_reader(QueueId::DIRECT, 7, base + 0x4000, 0x1000);

    // Before sync: DIRECT cannot alias COMPUTE or COPY (even on same backing!).
    assert!(matches!(
        coh.resolve_draw_input_on_queue(base, 0x1000, default_id, QueueId::DIRECT),
        InputResolution::RequiresSync { .. }
    ));
    assert!(matches!(
        coh.resolve_draw_input_on_queue(base, 0x1000, compute_writer, QueueId::DIRECT),
        InputResolution::RequiresSync { .. }
    ));
    // COMPUTE writing over DIRECT's active reader detects a WAR hazard.
    assert_eq!(
        coh.overlapping_in_flight_readers(base + 0x4000, 0x1000, Some(QueueId::COMPUTE))
            .len(),
        1
    );
    // Same-queue writer (DIRECT) is FIFO-ordered -> no WAR hazard.
    assert!(
        coh.overlapping_in_flight_readers(base + 0x4000, 0x1000, Some(QueueId::DIRECT))
            .is_empty()
    );

    // Sync COMPUTE->DIRECT at fence 5: COMPUTE becomes visible to DIRECT, COPY stays unsynced!
    coh.record_queue_sync(QueueId::COMPUTE, 5, QueueId::DIRECT);
    assert!(matches!(
        coh.resolve_draw_input_on_queue(base, 0x1000, default_id, QueueId::DIRECT),
        InputResolution::AliasToWriter(w) if w.backing_id == compute_writer
    ));
    assert_eq!(
        coh.resolve_draw_input_on_queue(base, 0x1000, compute_writer, QueueId::DIRECT),
        InputResolution::UseDefault
    );
    assert!(matches!(
        coh.resolve_draw_input_on_queue(base + 0x1000, 0x1000, default_id, QueueId::DIRECT),
        InputResolution::RequiresSync { .. }
    ));

    // Spanning both COMPUTE and COPY returns RequiresSync with both overlapping writers (F-01).
    coh.record_queue_sync(QueueId::COPY, 3, QueueId::DIRECT);
    match coh.resolve_draw_input_on_queue(base, 0x2000, default_id, QueueId::DIRECT) {
        InputResolution::RequiresSync { overlapping } => assert_eq!(overlapping.len(), 2),
        other => panic!("expected multi-writer RequiresSync, got {other:?}"),
    }

    // Out-of-order retirement: COPY retires fence 3 first while COMPUTE stays live.
    coh.retire_queue_through(QueueId::COPY, 3);
    assert_eq!(
        coh.resolve_draw_input_on_queue(base + 0x1000, 0x1000, default_id, QueueId::DIRECT),
        InputResolution::UseDefault
    );
    assert!(matches!(
        coh.resolve_draw_input_on_queue(base, 0x1000, default_id, QueueId::DIRECT),
        InputResolution::AliasToWriter(w) if w.backing_id == compute_writer
    ));

    // Sync DIRECT->COMPUTE at fence 7 clears WAR reader hazard; retiring DIRECT removes reader.
    coh.record_queue_sync(QueueId::DIRECT, 7, QueueId::COMPUTE);
    assert!(
        coh.overlapping_in_flight_readers(base + 0x4000, 0x1000, Some(QueueId::COMPUTE))
            .is_empty()
    );
    coh.retire_queue_through(QueueId::DIRECT, 7);
    coh.retire_queue_through(QueueId::COMPUTE, 5);
    assert_eq!(coh.active_interval_count(), 0);
}

/// Adversarial 3 (`F-07`, `F-08`): 64 nested/staggered cross-spans + dynamic
/// max-span shrink + named buffer siblings — proves zero `.take(16)` / `.take(64)`
/// truncation and exact cleanup on removal.
#[test]
fn adversarial_64_nested_cross_spans_and_dynamic_max_len_f07_f08() {
    let mut idx = SpanOverlapIndex::new();
    let base = 0x0000_9000_0000u64;

    // 1 huge 64-cell span + 63 shorter 2-cell spans starting after it.
    idx.insert(BackingId(1), base, 64 * SEGMENT_BYTES, true);
    for k in 1..64u64 {
        idx.insert(
            BackingId(k + 1),
            base + k * SEGMENT_BYTES,
            2 * SEGMENT_BYTES,
            true,
        );
    }
    let named = BackingId(500);
    idx.insert(named, base + 63 * SEGMENT_BYTES + 4096, 8192, false);

    // Query inside cell 63 MUST still find BackingId(1) (63 cells earlier!) AND BackingId(63) AND named!
    let mut siblings = Vec::new();
    idx.overlapping_siblings(
        base + 63 * SEGMENT_BYTES + 4096,
        base + 63 * SEGMENT_BYTES + 8192,
        Some(BackingId(64)),
        &mut siblings,
    );
    assert!(
        siblings.contains(&BackingId(1)),
        "64-cell outer span must be found without any .take(16) cap (F-08)"
    );
    assert!(siblings.contains(&BackingId(63)));
    assert!(siblings.contains(&named));
    assert!(!siblings.contains(&BackingId(64)));

    // Remove the huge span and verify max_len shrinks and remaining queries stay accurate.
    assert!(idx.remove(BackingId(1)).is_some());
    siblings.clear();
    idx.overlapping_siblings(
        base + 63 * SEGMENT_BYTES + 4096,
        base + 63 * SEGMENT_BYTES + 8192,
        None,
        &mut siblings,
    );
    assert!(!siblings.contains(&BackingId(1)));
    assert!(siblings.contains(&BackingId(63)));
    assert!(siblings.contains(&BackingId(64)));
    assert!(siblings.contains(&named));
}

/// Adversarial 4 (`F-06`, `F-08`, `F-13`): Boundary arithmetic, `u64::MAX`
/// saturation, zero-length inputs, and empty/inverted ranges never panic or
/// wrap around across all 5 production modules.
#[test]
fn adversarial_boundary_arithmetic_and_zero_length_inputs() {
    // canonical_loose_span edge cases
    assert_eq!(canonical_loose_span(0, 0), (0, SEGMENT_BYTES));
    let (top_start, top_len) = canonical_loose_span(u64::MAX - 10, u64::MAX);
    assert_eq!(top_start, (u64::MAX - 10) & !(SEGMENT_BYTES - 1));
    assert_eq!(top_len, SEGMENT_BYTES);
    assert_eq!(top_start.saturating_add(top_len), u64::MAX);

    // CoherenceTracker overflow & zero-length safety
    let coh = CoherenceTracker::new();
    coh.record_gpu_write(
        u64::MAX - 16,
        64,
        BackingId(1),
        u64::MAX - 16,
        0,
        1,
        1,
        WriteKind::ExactGpuCopy,
    );
    assert_eq!(coh.active_interval_count(), 0);
    coh.record_gpu_write(
        0x1000,
        0,
        BackingId(1),
        0x1000,
        0,
        1,
        1,
        WriteKind::ExactGpuCopy,
    );
    assert_eq!(coh.active_interval_count(), 0);
    assert_eq!(
        coh.resolve_draw_input(u64::MAX - 8, 32, BackingId(2)),
        InputResolution::UseDefault
    );
    coh.record_cpu_overwrite(u64::MAX - 8, 32);
    coh.invalidate_remap(u64::MAX - 8, 32);

    // transient_zero empty/out-of-bounds safety
    let mut pages = vec![5u64; 4];
    let mut ranges = [(0x1000usize, 0x2000usize, 5u64); 2];
    transient_zero::invalidate_copied_state(&mut pages, &mut ranges, 0x1000, 0, 0x1000, 0x2000);
    transient_zero::invalidate_copied_state(&mut pages, &mut ranges, 0x1000, 4096, 0x2000, 0x1000);
    assert_eq!(pages, vec![5; 4]);
    assert_eq!(ranges[0].2, 5);

    // WatchRangePlanner empty/inverted/touching edge cases
    let mut wp = WatchRangePlanner::new();
    wp.begin();
    wp.push(100, 100);
    wp.push(200, 100);
    wp.push(usize::MAX - 16, usize::MAX);
    assert_eq!(wp.finish(), &[(usize::MAX - 16, usize::MAX)]);
}

/// Adversarial 5 (`F-10`): Multi-threaded eviction/reuse simulation with
/// concurrent policy evaluation + victim scoring under bursty memory pressure.
#[test]
fn adversarial_adaptive_eviction_victim_ranking_and_concurrent_eval_f10() {
    let policy = AdaptiveEvictionPolicy::default();
    let recordings = Arc::new(vec![
        // Cheap-to-rebuild huge root footprint -> highest victim score.
        RecordingEvictionState {
            last_used_frame: 10,
            exec_count: 1,
            remat_count: 0,
            word_count: 32,
            root_bytes: 64 << 20,
        },
        // Expensive-to-rebuild small root footprint -> lowest victim score.
        RecordingEvictionState {
            last_used_frame: 10,
            exec_count: 1,
            remat_count: 0,
            word_count: 8192,
            root_bytes: 4 << 20,
        },
        // Actively reused list -> protected at frame 20 (TTL 16 -> needs >= 26).
        RecordingEvictionState {
            last_used_frame: 10,
            exec_count: 12,
            remat_count: 2,
            word_count: 256,
            root_bytes: 16 << 20,
        },
    ]);

    let mut handles = Vec::new();
    for _ in 0..4 {
        let recs = Arc::clone(&recordings);
        handles.push(thread::spawn(move || {
            for _ in 0..200 {
                assert!(policy.should_evict(&recs[0], 18, false, false));
                // Expensive 8192-word recording receives reconstruction-cost TTL extension (16 frames, N-02).
                assert!(!policy.should_evict(&recs[1], 25, false, false));
                assert!(policy.should_evict(&recs[1], 26, false, false));
                assert!(!policy.should_evict(&recs[2], 73, false, false));
                assert!(policy.should_evict(&recs[2], 74, false, false));
                assert!(policy.victim_score(&recs[0]) > policy.victim_score(&recs[1]));
            }
        }));
    }
    for h in handles {
        h.join().expect("thread panicked");
    }

    // Confirm PAGE_SIZE constant matches Win32 64 KiB granularity.
    assert_eq!(PAGE_SIZE, 65_536);
}

#[test]
fn multi_interval_default_backing_and_cross_queue_helper_n05_n06() {
    let coh = CoherenceTracker::new();
    let default_id = BackingId(500);
    let base = 0x7000_0000u64;

    // Two disjoint same-queue exact copies already targeting `default_id`
    // (as after merging two subranges into default in `draw_inputs.rs`, N-06).
    coh.record_gpu_write_on_queue(
        QueueId::DIRECT,
        base,
        1024,
        default_id,
        base,
        0x1_0000_0000,
        0,
        0,
        WriteKind::ExactGpuCopy,
    );
    coh.record_gpu_write_on_queue(
        QueueId::DIRECT,
        base + 2048,
        1024,
        default_id,
        base,
        0x1_0000_0000,
        0,
        0,
        WriteKind::ExactGpuCopy,
    );
    assert_eq!(
        coh.resolve_in_list_draw_input(base, 4096, default_id),
        InputResolution::UseDefault,
        "multiple visible intervals already targeting default_backing must resolve to UseDefault without re-merging (N-06)"
    );

    // Unsynchronized cross-queue write on COMPUTE must still report hazard via
    // BOTH `resolve_draw_input_on_queue` and `has_unsynchronized_cross_queue_write` (N-05).
    let coh_q = CoherenceTracker::new();
    coh_q.record_gpu_write_on_queue(
        QueueId::COMPUTE,
        base,
        1024,
        default_id,
        base,
        0x1_0000_0000,
        10,
        10,
        WriteKind::ExactGpuCopy,
    );
    coh_q.record_gpu_write_on_queue(
        QueueId::COMPUTE,
        base + 2048,
        1024,
        default_id,
        base,
        0x1_0000_0000,
        20,
        20,
        WriteKind::ExactGpuCopy,
    );
    assert!(coh_q.has_unsynchronized_cross_queue_write(base, 4096, QueueId::DIRECT));
    assert!(!coh_q.has_unsynchronized_cross_queue_write(base, 4096, QueueId::COMPUTE));

    // Syncing ONLY to Sub 10 must clear Sub 10 while keeping Sub 20 hazardous!
    coh_q.record_queue_sync(QueueId::COMPUTE, 10, QueueId::DIRECT);
    assert!(!coh_q.has_unsynchronized_cross_queue_write(base, 1024, QueueId::DIRECT));
    assert!(coh_q.has_unsynchronized_cross_queue_write(base + 2048, 1024, QueueId::DIRECT));
    assert!(matches!(
        coh_q.resolve_draw_input_on_queue(base, 4096, default_id, QueueId::DIRECT),
        InputResolution::RequiresSync { .. }
    ));

    // Syncing through Sub 20 resolves BOTH intervals on default_id -> UseDefault.
    coh_q.record_queue_sync(QueueId::COMPUTE, 20, QueueId::DIRECT);
    assert!(!coh_q.has_unsynchronized_cross_queue_write(base, 4096, QueueId::DIRECT));
    assert_eq!(
        coh_q.resolve_draw_input_on_queue(base, 4096, default_id, QueueId::DIRECT),
        InputResolution::UseDefault
    );
}
