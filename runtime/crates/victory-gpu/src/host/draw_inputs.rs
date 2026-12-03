//! A full GPU copy in this recording overrides older writes to its title
//! bytes, including those from other lists submitted before this one.
//! A shader binding only describes where it can write.

use super::*;
use crate::shadow::Shadow;
use std::sync::Arc;

/// `VICTORY_DRAW_INPUT_ALIAS=1` (off). Read for each copy as it is recorded:
/// off, no exact write is noted and every binding keeps the default lookup,
/// so `VICTORY_AB` may alternate it (named in `ab.rs`).
pub(crate) fn on() -> bool {
    crate::asked!("VICTORY_DRAW_INPUT_ALIAS")
}

#[derive(Clone, Copy)]
pub(crate) enum Kind {
    Argument,
    Count,
    Index,
    Vertex,
}

#[derive(Clone)]
pub(crate) struct ExactWrite {
    shadow: Arc<Shadow>,
    from: u64,
    to: u64,
}

/// Per-draw/dispatch aliasing decision computed once after checking
/// `can_alias_inputs(p)` so `VICTORY_PREBUILD_V2=1` never bypasses pipeline
/// aliasing guards (F-03).
pub(crate) struct DrawInputScope {
    legacy: Option<ExactWrite>,
    allow_v2: bool,
}

impl DrawInputScope {
    #[inline]
    fn disabled() -> Self {
        Self {
            legacy: None,
            allow_v2: false,
        }
    }

    #[inline]
    fn enabled(&self) -> bool {
        self.legacy.is_some() || self.allow_v2
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn is_none(&self) -> bool {
        !self.enabled()
    }
}

fn covers(from: u64, to: u64, address: u64, len: u64) -> bool {
    len != 0 && address >= from && address <= to && len <= to - address
}

#[derive(Default)]
pub(super) struct Inputs {
    latest: Option<ExactWrite>,
    /// Under `VICTORY_PREBUILD_V2=1`, strictly per-list interval tracker
    /// recording same-list `place_copy` exact writes and same-list `Step::Copy`
    /// overwrites without mutating global state during concurrent recording.
    v2_tracker: Option<victory_prebuild::CoherenceTracker>,
    v2_writers: std::collections::HashMap<victory_prebuild::BackingId, Arc<Shadow>>,
    #[cfg(feature = "diagnostics")]
    trace: trace::Recording,
}

impl Inputs {
    pub(super) fn invalidate_legacy(&mut self) {
        self.latest = None;
    }

    pub(super) fn invalidate(&mut self) {
        self.latest = None;
        if let Some(tracker) = &self.v2_tracker {
            tracker.clear();
        }
        self.v2_writers.clear();
    }
}

impl HostList {
    pub(crate) fn has_draw_input_history(&self) -> bool {
        self.has_draw_input_writer.load(Ordering::Relaxed)
    }

    pub(super) fn exact_draw_input(
        &self,
        deferred: &mut Deferred,
        shadow: &Arc<Shadow>,
        from: u64,
        len: u64,
    ) {
        let inputs = deferred.draw_inputs.get_or_insert_with(Default::default);
        if on() {
            inputs.latest = Some(ExactWrite {
                shadow: shadow.clone(),
                from,
                to: from + len,
            });
        }
        if crate::prebuild_v2::on() && len > 0 {
            let id = victory_prebuild::BackingId(shadow.id());
            let (base, _) = shadow.span();
            let base_gpu = shadow.gpu(base);
            let tracker = inputs
                .v2_tracker
                .get_or_insert_with(victory_prebuild::CoherenceTracker::new);
            tracker.record_gpu_write(
                from,
                len,
                id,
                base,
                base_gpu,
                0,
                0,
                victory_prebuild::WriteKind::ExactGpuCopy,
            );
            inputs.v2_writers.insert(id, shadow.clone());
        }
        self.has_draw_input_writer.store(true, Ordering::Relaxed);
    }

    /// Splits/supersedes any earlier same-list exact GPU copy intervals covered
    /// by a subsequent same-list CPU copy (`Step::Copy`) under V2 (F-03).
    pub(super) fn cpu_copy_draw_input(&self, deferred: &mut Deferred, dst: u64, len: u64) {
        if !crate::prebuild_v2::on() || len == 0 || !self.has_draw_input_history() {
            return;
        }
        if let Some(inputs) = deferred.draw_inputs.as_mut()
            && let Some(tracker) = &inputs.v2_tracker
        {
            tracker.record_cpu_overwrite(dst, len);
        }
    }

    pub(crate) fn invalidate_draw_inputs(&self) {
        if self.has_draw_input_history()
            && let Some(inputs) = self.deferred().draw_inputs.as_mut()
        {
            inputs.invalidate();
        }
    }

    /// Fetch once per draw/dispatch after verifying `allowed()` (`can_alias_inputs`).
    ///
    /// Zero locks / zero work when this list has no exact-copy history or when
    /// neither `VICTORY_DRAW_INPUT_ALIAS` nor `VICTORY_PREBUILD_V2` is active.
    pub(crate) fn draw_input_writer(&self, allowed: impl FnOnce() -> bool) -> DrawInputScope {
        if !self.has_draw_input_history() {
            return DrawInputScope::disabled();
        }
        let v2 = crate::prebuild_v2::on();
        let legacy_on = on();
        if !v2 && !legacy_on {
            return DrawInputScope::disabled();
        }
        if !allowed() {
            return DrawInputScope::disabled();
        }
        let deferred = self.deferred();
        let Some(inputs) = deferred.draw_inputs.as_ref() else {
            return DrawInputScope::disabled();
        };
        let legacy = if legacy_on {
            inputs
                .latest
                .clone()
                .filter(|w| w.shadow.current_draw_input())
        } else {
            None
        };
        let allow_v2 = v2
            && inputs
                .v2_tracker
                .as_ref()
                .is_some_and(|t| t.active_interval_count() > 0);
        DrawInputScope { legacy, allow_v2 }
    }

    pub(crate) fn draw_input(
        &self,
        scope: &DrawInputScope,
        address: u64,
        len: u64,
        kind: Kind,
    ) -> Option<(Arc<Shadow>, bool)> {
        let default = crate::shadow::find_any(address, len)?;
        if !scope.enabled() || len == 0 || default.in_place() {
            let _ = kind;
            return Some((default, false));
        }

        // Legacy single-slot exact-write aliasing (`VICTORY_DRAW_INPUT_ALIAS=1`
        // without `VICTORY_PREBUILD_V2=1`).
        if !scope.allow_v2 {
            if let Some(writer) = scope.legacy.as_ref().filter(|w| covers(w.from, w.to, address, len)) {
                if Arc::ptr_eq(&writer.shadow, &default) {
                    return Some((default, false));
                }
                default.refresh(self, address, len);
                #[cfg(feature = "diagnostics")]
                if trace::on() {
                    self.trace_draw_input(kind, &default, &writer.shadow, address, len);
                }
                let _ = kind;
                return Some((writer.shadow.clone(), true));
            }
            let _ = kind;
            return Some((default, false));
        }

        // Prebuilding v2:
        // Resolve strictly against this recording's private per-list interval
        // tracker (supporting multiple disjoint `place_copy` writers, same-list
        // `Step::Copy` splits, and explicit `RequiresSync` GPU subrange merges)
        // without querying or mutating global coherence state at recording time
        // (F-01, F-03). Cross-list and cross-queue hazards are enforced in
        // submission order inside `Host::submit`.
        if !self.has_draw_input_history() {
            let _ = kind;
            return Some((default, false));
        }
        enum LocalResolution {
            UseDefault,
            Alias(Arc<Shadow>),
            MergeSubranges(Vec<(Arc<Shadow>, u64, u64)>),
            SyncHazard,
        }
        let default_id = victory_prebuild::BackingId(default.id());
        let resolved = {
            let deferred = self.deferred();
            match deferred
                .draw_inputs
                .as_ref()
                .and_then(|inputs| inputs.v2_tracker.as_ref().map(|t| (inputs, t)))
            {
                None => LocalResolution::UseDefault,
                Some((inputs, tracker)) => {
                    match tracker.resolve_in_list_draw_input(address, len, default_id) {
                        victory_prebuild::InputResolution::UseDefault => {
                            LocalResolution::UseDefault
                        }
                        victory_prebuild::InputResolution::AliasToWriter(w) => inputs
                            .v2_writers
                            .get(&w.backing_id)
                            .cloned()
                            .map_or(LocalResolution::UseDefault, LocalResolution::Alias),
                        victory_prebuild::InputResolution::RequiresSync { overlapping } => {
                            let end = address.saturating_add(len);
                            let mut merges = Vec::new();
                            let mut hazard = false;
                            for w in overlapping {
                                if w.kind != victory_prebuild::WriteKind::ExactGpuCopy {
                                    hazard = true;
                                    continue;
                                }
                                if w.backing_id == default_id {
                                    continue;
                                }
                                let lo = address.max(w.guest_start);
                                let hi = end.min(w.guest_end);
                                if lo < hi {
                                    if let Some(src) = inputs.v2_writers.get(&w.backing_id).cloned()
                                    {
                                        merges.push((src, lo, hi));
                                    } else {
                                        hazard = true;
                                    }
                                }
                            }
                            if !merges.is_empty() && !hazard {
                                LocalResolution::MergeSubranges(merges)
                            } else if hazard {
                                LocalResolution::SyncHazard
                            } else {
                                LocalResolution::UseDefault
                            }
                        }
                    }
                }
            }
        };

        match resolved {
            LocalResolution::UseDefault => {
                let _ = kind;
                Some((default, false))
            }
            LocalResolution::Alias(aliased) => {
                if Arc::ptr_eq(&aliased, &default) || !aliased.current_draw_input() {
                    let _ = kind;
                    return Some((default, false));
                }
                default.refresh(self, address, len);
                self.has_draw_input_writer.store(true, Ordering::Relaxed);
                #[cfg(feature = "diagnostics")]
                if trace::on() {
                    self.trace_draw_input(kind, &default, &aliased, address, len);
                }
                crate::prebuild_v2::note_draw_input_alias();
                let _ = kind;
                Some((aliased, true))
            }
            LocalResolution::MergeSubranges(merges) => {
                // Explicit F-01 / N-06 `RequiresSync` handling: refresh default
                // for non-overwritten bytes, then GPU-merge every overlapping
                // exact-copy subrange from its writer into `default` right on
                // this list. Update per-list `v2_tracker` to point merged
                // subranges at `default` so subsequent draws see `UseDefault`
                // with zero redundant copies and zero duplicate `Step::GpuWrite`
                // write-back (overlapping `src`'s `Step::Placed` landing).
                default.refresh(self, address, len);
                let mut merged_spans: Vec<(u64, u64)> = Vec::new();
                let mut fallback_needed = false;
                for (src, lo, hi) in merges {
                    if !src.current_draw_input() || Arc::ptr_eq(&src, &default) || lo >= hi {
                        continue;
                    }
                    if self.merge_draw_input_subrange(&default, &src, lo, hi - lo) {
                        crate::prebuild_v2::note_sync_merge();
                        merged_spans.push((lo, hi));
                    } else {
                        fallback_needed = true;
                    }
                }
                let merged_any = !merged_spans.is_empty();
                if merged_any {
                    self.note_gpu_uav_write();
                    self.has_draw_input_writer.store(true, Ordering::Relaxed);
                    let mut deferred = self.deferred();
                    let default_id = victory_prebuild::BackingId(default.id());
                    let (base, _) = default.span();
                    let base_gpu = default.gpu(base);
                    if let Some(inputs) = deferred.draw_inputs.as_mut() {
                        if let Some(tracker) = &inputs.v2_tracker {
                            for &(lo, hi) in &merged_spans {
                                tracker.record_gpu_write(
                                    lo,
                                    hi - lo,
                                    default_id,
                                    base,
                                    base_gpu,
                                    0,
                                    0,
                                    victory_prebuild::WriteKind::ExactGpuCopy,
                                );
                            }
                        }
                        inputs.v2_writers.insert(default_id, default.clone());
                    }
                }
                if fallback_needed {
                    self.emit_coherence_barrier();
                }
                let _ = kind;
                Some((default, merged_any))
            }
            LocalResolution::SyncHazard => {
                // Non-exact shader UAV write or unknown coverage: emit a
                // conservative barrier and keep default (never silently alias).
                self.emit_coherence_barrier();
                let _ = kind;
                Some((default, false))
            }
        }
    }
}

#[cfg(feature = "diagnostics")]
mod trace;

#[cfg(feature = "diagnostics")]
pub(super) use trace::{landed, line};

#[cfg(all(test, feature = "diagnostics"))]
pub(crate) use trace::test_difference;

#[cfg(test)]
mod tests {
    use super::covers;

    #[test]
    fn a_binding_must_fit_one_exact_write() {
        assert!(covers(32, 80, 32, 48));
        assert!(covers(32, 80, 76, 4));
        assert!(!covers(32, 80, 31, 49));
        assert!(!covers(32, 80, 76, 5));
        assert!(!covers(32, 80, 80, 0));
        assert!(!covers(32, 80, u64::MAX, 4));
    }

    #[test]
    fn prebuild_v2_draw_inputs_per_list_isolation_guard_and_partial_merge_f01_f03() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        let Some(host) = super::host() else {
            return;
        };
        let _v2 = crate::prebuild_v2::ScopedPrebuildV2::enable();

        const LEN: usize = 4096;
        // SAFETY: private 4 KiB page for guest buffer registration.
        let base = unsafe {
            VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as u64
        };
        assert_ne!(base, 0);

        // Register two distinct named buffers over the same guest VA range:
        // `obj_writer` (lower object address) and `obj_default` (higher object
        // address so `shadow::find_any` selects `default_shadow`, while BOTH
        // remain live in `BUFFERS` with `current_draw_input() == true`).
        let obj_writer = (base as usize) | 0x1;
        let obj_default = (base as usize) | 0x3;
        crate::shadow::register(obj_writer, base, LEN as u64);
        let writer_shadow = crate::shadow::find_any(base, LEN as u64)
            .expect("writer shadow must allocate on WARP/GPU");
        crate::shadow::register(obj_default, base, LEN as u64);
        let default_shadow = crate::shadow::find_any(base, LEN as u64)
            .expect("default shadow must allocate on WARP/GPU");
        assert!(
            !std::sync::Arc::ptr_eq(&writer_shadow, &default_shadow),
            "test requires distinct writer and default shadows"
        );
        assert!(writer_shadow.current_draw_input());
        assert!(default_shadow.current_draw_input());

        let list_a = host.new_list().expect("list_a");
        let list_b = host.new_list().expect("list_b");

        // 1. F-03: Recording an exact copy on List B (unsubmitted/abandoned)
        // MUST NOT pollute global coherence or leak into List A.
        {
            let mut deferred_b = list_b.deferred();
            list_b.exact_draw_input(&mut deferred_b, &writer_shadow, base, 2048);
        }
        let scope_a = list_a.draw_input_writer(|| true);
        let (got_a, aliased_a) = list_a
            .draw_input(&scope_a, base, 2048, super::Kind::Vertex)
            .expect("list_a draw_input");
        assert!(
            !aliased_a && std::sync::Arc::ptr_eq(&got_a, &default_shadow),
            "unsubmitted List B exact write MUST NOT leak into List A (F-03)"
        );
        list_b.close();
        drop(list_b);

        // 2. F-03: `can_alias_inputs == false` (`allowed = || false`) MUST
        // block V2 aliasing and merging even on the same list.
        {
            let mut deferred_a = list_a.deferred();
            list_a.exact_draw_input(&mut deferred_a, &writer_shadow, base, 2048);
        }
        let blocked = list_a.draw_input_writer(|| false);
        let (got_blocked, aliased_blocked) = list_a
            .draw_input(&blocked, base, 2048, super::Kind::Vertex)
            .expect("blocked draw_input");
        assert!(
            !aliased_blocked && std::sync::Arc::ptr_eq(&got_blocked, &default_shadow),
            "can_alias_inputs == false MUST prevent V2 aliasing (F-03)"
        );

        // 3. F-03: Same-list full exact cover aliases cleanly; same-list CPU
        // `defer_copy` splits the interval without affecting neighboring bytes.
        let allowed = list_a.draw_input_writer(|| true);
        let (got_alias, aliased_full) = list_a
            .draw_input(&allowed, base, 2048, super::Kind::Vertex)
            .expect("full exact alias");
        assert!(
            aliased_full && std::sync::Arc::ptr_eq(&got_alias, &writer_shadow),
            "same-list exact copy must alias to writer_shadow"
        );
        list_a.defer_copy((base + 1024) as *mut u8, (base + 1024) as *const u8, 512);
        let (got_mid, aliased_mid) = list_a
            .draw_input(&allowed, base + 1024, 512, super::Kind::Vertex)
            .expect("cpu overwritten middle");
        assert!(
            !aliased_mid && std::sync::Arc::ptr_eq(&got_mid, &default_shadow),
            "same-list CPU defer_copy must supersede middle subrange (F-03)"
        );

        // 4. F-01 / N-06: Partial overlap (`[base, base+4096)` vs writer subranges
        // `[base, base+1024)` and `[base+1536, base+2048)`) triggers explicit
        // `RequiresSync` GPU subrange merges into `default_shadow` (when Enhanced
        // Barriers are supported) and updates `v2_tracker` so a 2nd bind of the
        // same range resolves to `UseDefault` with 0 additional merges.
        let enhanced = list_a.supports_targeted(host);
        let merges_before = crate::prebuild_v2::counts_snapshot()[13];
        let (got_merged, merged) = list_a
            .draw_input(&allowed, base, LEN as u64, super::Kind::Vertex)
            .expect("partial overlap merge");
        let merges_after = crate::prebuild_v2::counts_snapshot()[13];
        assert!(std::sync::Arc::ptr_eq(&got_merged, &default_shadow));
        if enhanced {
            assert!(
                merged,
                "partial overlap RequiresSync must explicitly GPU-merge into default_shadow (F-01)"
            );
            assert!(
                merges_after >= merges_before + 2,
                "expected >= 2 GPU subrange merges (before={merges_before}, after={merges_after})"
            );
            // Second bind of the exact same `[base, base+4096)` range MUST see
            // `UseDefault` with ZERO redundant CopyBufferRegion merges (N-06).
            {
                let deferred = list_a.deferred();
                let tracker = deferred
                    .draw_inputs
                    .as_ref()
                    .and_then(|i| i.v2_tracker.as_ref())
                    .expect("v2_tracker must exist");
                assert_eq!(
                    tracker.resolve_in_list_draw_input(
                        base,
                        LEN as u64,
                        victory_prebuild::BackingId(default_shadow.id()),
                    ),
                    victory_prebuild::InputResolution::UseDefault,
                    "v2_tracker must resolve post-merge span directly to UseDefault (N-06)"
                );
            }
            let (got_second, merged_second) = list_a
                .draw_input(&allowed, base, LEN as u64, super::Kind::Vertex)
                .expect("second bind after merge");
            assert!(
                !merged_second && std::sync::Arc::ptr_eq(&got_second, &default_shadow),
                "post-merge bind must resolve to UseDefault via updated v2_tracker with 0 redundant merges (N-06)"
            );
        } else {
            assert!(
                !merged,
                "without Enhanced Barriers merge_draw_input_subrange must return false to avoid legacy COPY_DEST leak (N-06)"
            );
        }

        // 5. F-03: `invalidate_draw_inputs()` clears V2 per-list exact tracking.
        list_a.invalidate_draw_inputs();
        assert!(
            list_a.draw_input_writer(|| true).is_none(),
            "invalidate_draw_inputs must leave DrawInputScope disabled"
        );
        let (got_inv, aliased_inv) = list_a
            .draw_input(&allowed, base, 1024, super::Kind::Vertex)
            .expect("post-invalidation draw_input");
        assert!(
            !aliased_inv && std::sync::Arc::ptr_eq(&got_inv, &default_shadow),
            "invalidate_draw_inputs must clear V2 per-list exact tracker (F-03)"
        );

        list_a.close();
        crate::shadow::unregister(obj_default, base);
        crate::shadow::unregister(obj_writer, base);
        // SAFETY: release our private test allocation.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn prebuild_v2_two_place_copies_merge_and_warp_readback_n03_n06() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x0020_0000;
        const LEN: usize = 4096;
        const SUB: usize = 1024;
        let Some(host) = super::host() else {
            return;
        };
        let _v2 = crate::prebuild_v2::ScopedPrebuildV2::enable();

        // Allocate write-watched guest pages:
        // - `base` (4 KiB, filled with 0x55) holds 3 overlapping named shadows:
        //   `default_shadow` [0..4096), `sub1_shadow` [0..1024), `sub2_shadow` [2048..3072).
        // - `src1` (CPU 0x11, GPU uploaded 0xAA) and `src2` (CPU 0x22, GPU uploaded 0xBB).
        // Because CPU `src1`/`src2` differ from GPU `0xAA`/`0xBB`, WARP readback of
        // `default_shadow` strictly proves GPU-side `place_copy` + `merge_draw_input_subrange`!
        let alloc_page = |fill: u8| -> u64 {
            // SAFETY: private 4 KiB write-watched test page.
            let p = unsafe {
                VirtualAlloc(
                    std::ptr::null(),
                    LEN,
                    MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                    PAGE_READWRITE,
                ) as *mut u8
            };
            assert!(!p.is_null());
            // SAFETY: `LEN` committed bytes.
            unsafe { std::ptr::write_bytes(p, fill, LEN) };
            p as u64
        };
        let base = alloc_page(0x55);
        let src1 = alloc_page(0x11);
        let src2 = alloc_page(0x22);

        // Object keys chosen so `peek(base, 1024)` selects `sub1_shadow` (`obj_sub1 > obj_default`),
        // `peek(base + 2048, 1024)` selects `sub2_shadow`, and `find_any(base, 4096)` skips
        // `sub1_shadow` (too short) and selects `default_shadow`.
        let obj_default = (base as usize) | 0x1;
        let obj_sub1 = (base as usize) | 0x3;
        let obj_sub2 = ((base + 2048) as usize) | 0x5;
        let obj_src1 = src1 as usize;
        let obj_src2 = src2 as usize;

        crate::shadow::register(obj_default, base, LEN as u64);
        let default_shadow =
            crate::shadow::find_any(base, LEN as u64).expect("default_shadow on WARP");
        crate::shadow::register(obj_sub1, base, SUB as u64);
        let sub1_shadow = crate::shadow::find_any(base, SUB as u64).expect("sub1_shadow on WARP");
        crate::shadow::register(obj_sub2, base + 2048, SUB as u64);
        let sub2_shadow =
            crate::shadow::find_any(base + 2048, SUB as u64).expect("sub2_shadow on WARP");
        crate::shadow::register(obj_src1, src1, SUB as u64);
        let src1_shadow = crate::shadow::find_any(src1, SUB as u64).expect("src1_shadow on WARP");
        crate::shadow::register(obj_src2, src2, SUB as u64);
        let src2_shadow = crate::shadow::find_any(src2, SUB as u64).expect("src2_shadow on WARP");

        assert!(!std::sync::Arc::ptr_eq(&default_shadow, &sub1_shadow));
        assert!(!std::sync::Arc::ptr_eq(&default_shadow, &sub2_shadow));
        assert!(std::sync::Arc::ptr_eq(
            &crate::shadow::peek(base, SUB as u64).expect("peek sub1"),
            &sub1_shadow
        ));
        assert!(std::sync::Arc::ptr_eq(
            &crate::shadow::peek(base + 2048, SUB as u64).expect("peek sub2"),
            &sub2_shadow
        ));
        assert!(std::sync::Arc::ptr_eq(
            &crate::shadow::find_any(base, LEN as u64).expect("find_any default"),
            &default_shadow
        ));

        let (up1, up1_ptr) = host.upload_buffer(SUB as u64).expect("upload buffer 1");
        let (up2, up2_ptr) = host.upload_buffer(SUB as u64).expect("upload buffer 2");
        let readback = host.read_back_buffer(LEN as u64).expect("readback buffer");
        // SAFETY: `SUB` mapped upload bytes each.
        unsafe {
            std::ptr::write_bytes(up1_ptr, 0xAA, SUB);
            std::ptr::write_bytes(up2_ptr, 0xBB, SUB);
        }

        let list = host.new_list().expect("warp list");
        let enhanced = list.supports_targeted(host);

        // N-06 bounds check: `sub1_shadow` is only 1024 bytes, so merging 4096 bytes
        // into `sub1_shadow` MUST safely return `false` without issuing CopyBufferRegion.
        assert!(
            !list.merge_draw_input_subrange(&sub1_shadow, &default_shadow, base, LEN as u64),
            "out-of-bounds dst span in merge_draw_input_subrange must return false (N-06)"
        );
        assert!(
            !list.merge_draw_input_subrange(&default_shadow, &sub1_shadow, base, LEN as u64),
            "out-of-bounds src span in merge_draw_input_subrange must return false (N-06)"
        );

        // Upload GPU-distinct patterns (0xAA, 0xBB) into src1_shadow / src2_shadow
        // and mark both GPU-written so `place_copy` copies from GPU shadow directly.
        list.test_upload_to_shadow(host, &src1_shadow, src1, &up1, SUB as u64);
        src1_shadow.gpu_writes(&list, src1, SUB as u64);
        list.test_upload_to_shadow(host, &src2_shadow, src2, &up2, SUB as u64);
        src2_shadow.gpu_writes(&list, src2, SUB as u64);

        // Record TWO actual `place_copy` calls to disjoint subranges [0..1024) and
        // [2048..3072). Under N-03, `title_written_caches()` MUST preserve the first
        // copy in `Inputs::v2_tracker` when the second `place_copy` runs!
        assert!(
            list.place_copy(base as usize, src1 as usize, SUB),
            "first place_copy must succeed"
        );
        assert!(
            list.place_copy((base + 2048) as usize, src2 as usize, SUB),
            "second place_copy must succeed"
        );

        let scope = list.draw_input_writer(|| true);
        let merges_before = crate::prebuild_v2::counts_snapshot()[13];
        let (got, merged) = list
            .draw_input(&scope, base, LEN as u64, super::Kind::Vertex)
            .expect("draw_input over both place_copy subranges");
        let merges_after = crate::prebuild_v2::counts_snapshot()[13];
        assert!(std::sync::Arc::ptr_eq(&got, &default_shadow));

        if enhanced {
            assert!(
                merged,
                "two place_copy subranges must trigger GPU merge into default_shadow (N-03/N-06)"
            );
            assert!(
                merges_after >= merges_before + 2,
                "expected >= 2 subrange GPU merges (before={merges_before}, after={merges_after})"
            );
            // Per-list `v2_tracker` MUST now resolve [base, base+4096) directly to
            // `UseDefault` with 0 redundant GPU merges on a second bind (N-06).
            {
                let deferred = list.deferred();
                let tracker = deferred
                    .draw_inputs
                    .as_ref()
                    .and_then(|i| i.v2_tracker.as_ref())
                    .expect("v2_tracker must exist");
                assert_eq!(
                    tracker.resolve_in_list_draw_input(
                        base,
                        LEN as u64,
                        victory_prebuild::BackingId(default_shadow.id()),
                    ),
                    victory_prebuild::InputResolution::UseDefault,
                    "post-merge v2_tracker must resolve to UseDefault (N-06)"
                );
            }
            let (got2, merged2) = list
                .draw_input(&scope, base, LEN as u64, super::Kind::Vertex)
                .expect("second draw_input bind");
            assert!(
                !merged2 && std::sync::Arc::ptr_eq(&got2, &default_shadow),
                "second bind must resolve to UseDefault without re-copying (N-06)"
            );

            // Copy `default_shadow` into `readback`, execute on WARP, and verify GPU bytes!
            list.test_copy_to_readback(host, &default_shadow, base, &readback, LEN as u64);
            list.close();
            host.execute(&[&list]);

            let mut ptr = std::ptr::null_mut();
            // SAFETY: `host.execute` waited for the fence; readback holds `LEN` bytes.
            unsafe {
                readback.Map(0, None, Some(&mut ptr)).expect("map WARP readback");
                let bytes = std::slice::from_raw_parts(ptr.cast::<u8>(), LEN);
                assert!(
                    bytes[0..SUB].iter().all(|&b| b == 0xAA),
                    "WARP readback [0..1024) must contain GPU-merged 0xAA from place_copy #1, got {:#x}",
                    bytes[0]
                );
                assert!(
                    bytes[SUB..2048].iter().all(|&b| b == 0x55),
                    "WARP readback [1024..2048) must preserve guest CPU 0x55, got {:#x}",
                    bytes[SUB]
                );
                assert!(
                    bytes[2048..2048 + SUB].iter().all(|&b| b == 0xBB),
                    "WARP readback [2048..3072) must contain GPU-merged 0xBB from place_copy #2, got {:#x}",
                    bytes[2048]
                );
                assert!(
                    bytes[2048 + SUB..LEN].iter().all(|&b| b == 0x55),
                    "WARP readback [3072..4096) must preserve guest CPU 0x55, got {:#x}",
                    bytes[2048 + SUB]
                );
                readback.Unmap(0, None);
            }
        } else {
            assert!(!merged);
            list.close();
            host.execute(&[&list]);
        }

        crate::shadow::unregister(obj_src2, src2);
        crate::shadow::unregister(obj_src1, src1);
        crate::shadow::unregister(obj_sub2, base + 2048);
        crate::shadow::unregister(obj_sub1, base);
        crate::shadow::unregister(obj_default, base);
        // SAFETY: release private test allocations after WARP execution finished.
        unsafe {
            VirtualFree(src2 as *mut _, 0, MEM_RELEASE);
            VirtualFree(src1 as *mut _, 0, MEM_RELEASE);
            VirtualFree(base as *mut _, 0, MEM_RELEASE);
        }
    }
}
