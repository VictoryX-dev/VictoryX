//! The title's buffer copies, done on the card at their place in the list
//! (`VICTORY_COPIES_IN_PLACE`, on by default; `0`: all at submission, on the
//! CPU, as before).
//!
//! A buffer copy was done in title memory when its list was submitted, before
//! any draw of the submission ran, and the host copies refreshed after it.
//! That is another order than the list's: draws ahead of the copy read what
//! it put; of two copies to the same bytes with a draw behind each, both
//! draws read the second; a source that a dispatch of the same submission
//! writes first was read as it was before it; and a destination the
//! submissions in the air still read changed under them (where its host copy
//! has one side only, `crate::shadow::card_all`).
//!
//! Now the list copies, in the destination's host copy: out of the source's
//! host copy where shaders write that one, else out of upload memory of the
//! list that takes the source's bytes when the list is submitted (a source
//! shaders never wrote is the title's CPU's, or a copy's put there earlier in
//! the submission). What is written there is a shader's write from then on:
//! the bytes are declared, and what the card made of them is put into title
//! memory before the title is told of the submission.
//!
//! Title memory takes the copy at submission as well, as it did: fills of
//! upload memory, textures and host copies that lie over the same bytes read
//! it there. The reference of the destination's host copy takes the same
//! bytes ([`Shadow::placed_copy`]), so what the landing finds is what the card
//! made of them afterwards (a counter copied to zero and counted up; a source
//! that a shader wrote in between), and nothing is sent up over it. Where
//! flights in the air may write the source or the destination this is left to
//! the landing: what they wrote is not in title memory yet, and what they
//! will put there must not stand over this copy's bytes. If a step of the
//! submission reads the destination on the CPU, it waits for them instead
//! ([`Placed::waits`]).
//!
//! Copies to memory that has no host copy yet are done as before: nothing on
//! the card has read or written it. So are those of more than 8 MiB out of
//! memory shaders do not write (streaming).

use super::*;
use crate::shadow::Shadow;

pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_COPIES_IN_PLACE").is_none_or(|v| v != "0"))
}

/// The most bytes copied out of memory shaders do not write.
const MOST: usize = 8 << 20;

/// Since the last frame-rate line: copies at their place, their bytes, those
/// out of a host copy, and texture copies out of one.
pub(super) static STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// What the CPU does at submission for a copy at its place in a list.
pub(super) struct Placed {
    pub(super) dst: usize,
    pub(super) src: usize,
    pub(super) len: usize,
    /// The destination's host copy.
    pub(super) shadow: std::sync::Arc<Shadow>,
    /// Upload memory the list copies from, to be given the source's bytes.
    from: Option<usize>,
}

impl Placed {
    /// Whether flights that write `written` are waited for.
    pub(super) fn waits(&self, written: &[(usize, usize)]) -> Waits {
        let source = touches(written, self.src, self.src + self.len);
        if source && self.from.is_some() {
            return Waits::Yes;
        }
        match source || touches(written, self.dst, self.dst + self.len) {
            true => Waits::ForReaders,
            false => Waits::No,
        }
    }

    /// At submission, in the order of the steps: the list's upload memory
    /// takes the source's bytes and, if `free` (no flight in the air may write
    /// source or destination), title memory at the destination does. Gives
    /// the bytes if it took them.
    pub(super) fn prepare(&self, free: bool) -> Option<Vec<u8>> {
        if !free && self.from.is_none() {
            return None;
        }
        let mut bytes = vec![0u8; self.len];
        // (What is not there reads as zeros, as any copy's source.)
        copy_mapped(bytes.as_mut_ptr(), self.src as *const u8, self.len, false);
        if let Some(to) = self.from {
            // SAFETY: the list's own upload memory of that many bytes.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), to as *mut u8, self.len) };
        }
        if !free {
            return None;
        }
        super::copy_into_title(crate::writes::Writer::CpuCopy, self.dst as *mut u8, bytes.as_ptr(), self.len);
        crate::watch::wrote(self.dst, self.len);
        // Title memory that is not all there was left alone.
        let mut there = vec![0u8; self.len];
        (read_into(self.dst as *const u8, &mut there) && there == bytes).then_some(bytes)
    }
}

/// Whether a copy waits for flights before its submission is prepared: not;
/// yes, as it takes a source on the CPU that they may write; or only if
/// another step of the submission reads its destination on the CPU.
pub(super) enum Waits {
    No,
    ForReaders,
    Yes,
}

/// Whether a step of `runs` reads on the CPU what one of their copies at its
/// place, ahead of it, waits for its readers ([`Waits::ForReaders`]) with. (A
/// reader ahead of the copy wants what was there before it, and the steps are
/// done in this order: `VICTORY_PLACED_READERS=0` counts those as well, as
/// before.)
pub(super) fn read_by(runs: &[&HostList], written: &[(usize, usize)]) -> bool {
    static ALL: OnceLock<bool> = OnceLock::new();
    let all = *ALL.get_or_init(|| std::env::var_os("VICTORY_PLACED_READERS").is_some_and(|v| v == "0"));
    let mut ranges: Vec<(usize, usize)> = Vec::new();
    let waits = |p: &Placed| matches!(p.waits(written), Waits::ForReaders);
    if all {
        for list in runs {
            let steps = &list.deferred().copies;
            let placed = steps.iter().filter_map(|s| if let Step::Placed(p) = s { Some(p) } else { None });
            let placed: Vec<_> = placed.filter(|p| waits(p)).map(|p| (p.dst, p.dst + p.len)).collect();
            join_ranges(&mut ranges, placed);
        }
    }
    runs.iter().any(|list| {
        list.deferred().copies.iter().any(|step| {
            // What reads, by kind ([`READERS`]).
            let (read, kind) = match step {
                Step::Placed(p) => {
                    let read = p.from.is_some() && touches(&ranges, p.src, p.src + p.len);
                    if !all && waits(p) {
                        join_ranges(&mut ranges, [(p.dst, p.dst + p.len)]);
                    }
                    (read, 0)
                }
                _ if ranges.is_empty() => (false, 0),
                &Step::Copy(_, src, len) => (touches(&ranges, src, src + len), 1),
                &Step::Fill(_, src, len, _) => (touches(&ranges, src, src + len), 2),
                Step::Texture(staging) => {
                    let (at, len) = staging.memory();
                    (touches(&ranges, at, at + len), 3)
                }
                Step::Host(_, (from, to)) => (touches(&ranges, *from, *to), 4),
                _ => (false, 0),
            };
            #[cfg(feature = "diagnostics")]
            if read {
                READERS[kind].fetch_add(1, Ordering::Relaxed);
            }
            let _ = kind;
            read
        })
    })
}

/// Diagnostics: the steps found reading what a copy at its place writes
/// ([`read_by`]) since the last frame line: another such copy, a buffer copy,
/// a fill, a texture, a step of ours.
#[cfg(feature = "diagnostics")]
pub(super) static READERS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// Everything recorded so far is done, and seen, before what follows.
///
/// # Safety
/// An open list.
unsafe fn wait_for_all(host: &Host, list: &ID3D12GraphicsCommandList) {
    let enhanced = enhanced(host);
    // SAFETY: the caller's.
    unsafe {
        if enhanced && let Ok(list) = list.cast::<ID3D12GraphicsCommandList7>() {
            let all = [D3D12_GLOBAL_BARRIER {
                SyncBefore: D3D12_BARRIER_SYNC_ALL,
                SyncAfter: D3D12_BARRIER_SYNC_ALL,
                AccessBefore: D3D12_BARRIER_ACCESS_COMMON,
                AccessAfter: D3D12_BARRIER_ACCESS_COMMON,
            }];
            list.Barrier(&[D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_GLOBAL,
                NumBarriers: 1,
                Anonymous: D3D12_BARRIER_GROUP_0 {
                    pGlobalBarriers: all.as_ptr(),
                },
            }]);
            return;
        }
        let alias = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Aliasing: std::mem::ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                    pResourceBefore: std::mem::ManuallyDrop::new(None),
                    pResourceAfter: std::mem::ManuallyDrop::new(None),
                }),
            },
        };
        let uav = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                    pResource: std::mem::ManuallyDrop::new(None),
                }),
            },
        };
        list.ResourceBarrier(&[alias, uav]);
    }
}

/// Whether the card takes enhanced barriers (`D3D12_OPTIONS12`).
fn enhanced(host: &Host) -> bool {
    static ENHANCED: OnceLock<bool> = OnceLock::new();
    *ENHANCED.get_or_init(|| {
        let mut o = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
        // SAFETY: a feature structure of its size.
        let known = unsafe {
            host.device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS12,
                (&raw mut o).cast(),
                size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS12>() as u32,
            )
        };
        known.is_ok() && o.EnhancedBarriersSupported.as_bool()
    })
}

/// Whether copies at their place keep D3D12's resource states
/// (`VICTORY_PLACE_COPY_STATES`, on unless `0`).
///
/// A host copy is in the common state between the runtime's uses of it, and
/// every use (a draw's root view, table or vertex buffer, a copy, the card's
/// compare) promotes it implicitly. A copy at its place promoted its
/// destination to `COPY_DEST` and left it there, so a later read in the same
/// list or submission found it in a write state (the debug layer: "invalid
/// for use as a root shader resource", "as a vertex buffer", "as a source
/// buffer"); and a destination a draw had read earlier in the list was
/// promoted to a read state, out of which a copy may not write. Only the
/// global barriers around each copy made the bytes right.
///
/// With it the copy's buffers get enhanced buffer barriers instead: before
/// the copy from any earlier access to the copy's own (`ACCESS_COMMON` with
/// `SYNC_ALL`, which also covers an earlier read's promotion), after it back
/// to `ACCESS_COMMON` for any later use. They take the place of the global
/// barriers, which waited for and flushed everything. Cards without enhanced
/// barriers keep the copy as it was: a legacy transition must name the state
/// before it exactly, and a draw's earlier promotion of the destination is
/// not tracked. `0`: as before on every card.
///
/// May change while the title runs (`VICTORY_AB`): each copy asks once and
/// records all of its barriers one way, and either way leaves its buffers as
/// the other expects them at the next submission (buffers decay to the
/// common state). In the one list recorded across a change, a copy with
/// buffer barriers may follow one that left its destination promoted.
pub(super) fn states() -> bool {
    crate::toggled!("VICTORY_PLACE_COPY_STATES")
}

/// The list for [`states`]' buffer barriers, if they are on and the card has
/// them.
fn targeted(host: &Host, list: &ID3D12GraphicsCommandList) -> Option<ID3D12GraphicsCommandList7> {
    (states() && enhanced(host)).then(|| list.cast().ok()).flatten()
}

/// Read both backings at the consuming command, using the same targeted
/// COPY_SOURCE and COMMON transitions as an ordered buffer copy.
#[cfg(feature = "diagnostics")]
pub(super) fn sample_draw_input(
    list: &ID3D12GraphicsCommandList,
    back: &ID3D12Resource,
    [default, writer]: [&Shadow; 2],
    address: u64,
    bytes: u64,
) -> bool {
    let Ok(enhanced) = list.cast::<ID3D12GraphicsCommandList7>() else {
        return false;
    };
    // SAFETY: the list retains both copies and the readback. The sampled
    // prefix fits both, and the readback is twice as large as the prefix.
    unsafe {
        barriers(&enhanced, &[to_copy_source(&default.buffer), to_copy_source(&writer.buffer)]);
        list.CopyBufferRegion(back, 0, &default.buffer, default.offset(address), bytes);
        list.CopyBufferRegion(back, bytes, &writer.buffer, writer.offset(address), bytes);
        barriers(&enhanced, &[from_copy_source(&default.buffer), from_copy_source(&writer.buffer)]);
    }
    true
}

/// A barrier on all of `buffer`: syncs and accesses before and after.
fn buffer_barrier(
    buffer: &ID3D12Resource,
    (sync_before, sync_after): (D3D12_BARRIER_SYNC, D3D12_BARRIER_SYNC),
    (access_before, access_after): (D3D12_BARRIER_ACCESS, D3D12_BARRIER_ACCESS),
) -> D3D12_BUFFER_BARRIER {
    D3D12_BUFFER_BARRIER {
        SyncBefore: sync_before,
        SyncAfter: sync_after,
        AccessBefore: access_before,
        AccessAfter: access_after,
        // SAFETY: a borrowed pointer; the barrier never releases it.
        pResource: unsafe { std::mem::transmute_copy(buffer) },
        Offset: 0,
        Size: u64::MAX,
    }
}

/// `buffer` from any earlier use to the copy's write of it.
fn to_copy_dest(buffer: &ID3D12Resource) -> D3D12_BUFFER_BARRIER {
    buffer_barrier(buffer, (D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_SYNC_COPY), (D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_ACCESS_COPY_DEST))
}

/// `buffer` from the copy's write of it to any later use.
fn from_copy_dest(buffer: &ID3D12Resource) -> D3D12_BUFFER_BARRIER {
    buffer_barrier(buffer, (D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_SYNC_ALL), (D3D12_BARRIER_ACCESS_COPY_DEST, D3D12_BARRIER_ACCESS_COMMON))
}

/// `buffer` from any earlier use to the copy's read of it.
fn to_copy_source(buffer: &ID3D12Resource) -> D3D12_BUFFER_BARRIER {
    buffer_barrier(buffer, (D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_SYNC_COPY), (D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_ACCESS_COPY_SOURCE))
}

/// `buffer` from the copy's read of it to any later use.
fn from_copy_source(buffer: &ID3D12Resource) -> D3D12_BUFFER_BARRIER {
    buffer_barrier(buffer, (D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_SYNC_ALL), (D3D12_BARRIER_ACCESS_COPY_SOURCE, D3D12_BARRIER_ACCESS_COMMON))
}

/// `buffer` from the copy's read of it to the next copy's write of it.
fn source_to_dest(buffer: &ID3D12Resource) -> D3D12_BUFFER_BARRIER {
    buffer_barrier(buffer, (D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_SYNC_COPY), (D3D12_BARRIER_ACCESS_COPY_SOURCE, D3D12_BARRIER_ACCESS_COPY_DEST))
}

/// Records `barriers`.
///
/// # Safety
/// An open list; the buffers live until it has run.
unsafe fn barriers(list: &ID3D12GraphicsCommandList7, barriers: &[D3D12_BUFFER_BARRIER]) {
    // SAFETY: the caller's.
    unsafe {
        list.Barrier(&[D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_BUFFER,
            NumBarriers: barriers.len() as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 {
                pBufferBarriers: barriers.as_ptr(),
            },
        }])
    };
}

/// The host copy of `[src, src + len)` if shaders write it: what it holds at
/// a place in a list is not what title memory holds at submission.
fn shaders_own(src: usize, len: usize) -> Option<std::sync::Arc<Shadow>> {
    crate::shadow::peek(src as u64, len as u64).filter(|s| s.written() && !s.in_place())
}

impl HostList {
    /// Copies `len` bytes of title memory at `src` to `dst`, at this place of
    /// the list (see the file). `false` if it is to be done at submission.
    pub(crate) fn place_copy(&self, dst: usize, src: usize, len: usize) -> bool {
        if !on() {
            return false;
        }
        let Some(host) = host() else {
            return false;
        };
        let Some(to) = crate::shadow::peek(dst as u64, len as u64).filter(|s| !s.in_place()) else {
            return false;
        };
        let own = shaders_own(src, len);
        let scratch = match &own {
            Some(_) => None,
            None if len <= MOST => match self.scratch_at(len as u64) {
                Some(scratch) => Some(scratch),
                None => return false,
            },
            None => return false,
        };
        let at = to.offset(dst as u64);
        // What the title's CPU wrote around and under it so far goes first.
        to.refresh(self, dst as u64, len as u64);
        let exact = if let Some(list) = targeted(host, &self.list) {
            if !self.copy_in_states(host, &list, &to, at, (own.as_ref(), scratch.as_ref()), src, len) {
                return false;
            }
            true
        } else {
            if !self.copy_as_before(host, &to, at, (own.as_ref(), scratch.as_ref()), src, len) {
                return false;
            }
            false
        };
        STATS[0].fetch_add(1, Ordering::Relaxed);
        STATS[1].fetch_add(len as u64, Ordering::Relaxed);
        if exact && crate::prebuild_v2::on() {
            to.gpu_writes_exact_copy(self, dst as u64, len as u64);
        } else {
            to.gpu_writes(self, dst as u64, len as u64);
        }
        let mut deferred = self.deferred();
        if exact {
            deferred.title_written_caches();
        } else {
            deferred.title_written();
        }
        if exact && (draw_inputs::on() || crate::prebuild_v2::on()) {
            self.exact_draw_input(&mut deferred, &to, dst as u64, len as u64);
        }
        deferred.copies.push(Step::Placed(Placed {
            dst,
            src,
            len,
            shadow: to,
            from: scratch.map(|s| s.2 as usize),
        }));
        self.changed_something();
        true
    }

    /// Merges an overlapping GPU-copied subrange `[guest_addr, guest_addr + len)`
    /// from `src` into `dst` directly on this open command list using targeted
    /// Enhanced Barriers (`to_copy_source`/`to_copy_dest` -> `CopyBufferRegion`
    /// -> `from_copy_source`/`from_copy_dest`), resolving
    /// `InputResolution::RequiresSync` explicitly (F-01, N-06).
    ///
    /// Returns `false` if `[guest_addr, guest_addr + len)` falls outside either
    /// `dst.span()` or `src.span()`, or if Enhanced Barriers (`targeted()`) are
    /// unavailable (preventing legacy `D3D12_RESOURCE_STATE_COPY_DEST` leaks).
    pub(super) fn merge_draw_input_subrange(
        &self,
        dst: &Shadow,
        src: &Shadow,
        guest_addr: u64,
        len: u64,
    ) -> bool {
        if len == 0 || dst.buffer.as_raw() == src.buffer.as_raw() {
            return false;
        }
        let Some(end) = guest_addr.checked_add(len) else {
            return false;
        };
        let (dst_start, dst_len) = dst.span();
        let (src_start, src_len) = src.span();
        let (Some(dst_end), Some(src_end)) =
            (dst_start.checked_add(dst_len), src_start.checked_add(src_len))
        else {
            return false;
        };
        if guest_addr < dst_start || end > dst_end || guest_addr < src_start || end > src_end {
            return false;
        }
        let Some(host) = host() else {
            return false;
        };
        let Some(list) = targeted(host, &self.list) else {
            return false;
        };
        self.keep(&dst.buffer);
        self.keep(&src.buffer);
        let (dst_off, src_off) = (dst.offset(guest_addr), src.offset(guest_addr));
        // SAFETY: open host list, live shadow buffers retained via `self.keep`,
        // `[guest_addr, end)` verified strictly inside both `dst.span()` and
        // `src.span()`, and Enhanced Barriers cleanly restore both buffers from
        // `COPY_SOURCE`/`COPY_DEST` back to common.
        unsafe {
            barriers(&list, &[to_copy_source(&src.buffer), to_copy_dest(&dst.buffer)]);
            self.list.CopyBufferRegion(&dst.buffer, dst_off, &src.buffer, src_off, len);
            barriers(&list, &[from_copy_source(&src.buffer), from_copy_dest(&dst.buffer)]);
        }
        true
    }

    #[cfg(test)]
    pub(super) fn supports_targeted(&self, host: &Host) -> bool {
        targeted(host, &self.list).is_some()
    }

    #[cfg(test)]
    pub(super) fn test_upload_to_shadow(
        &self,
        host: &Host,
        dst: &Shadow,
        guest_addr: u64,
        upload: &ID3D12Resource,
        len: u64,
    ) {
        self.keep(&dst.buffer);
        self.keep(upload);
        let dst_off = dst.offset(guest_addr);
        if let Some(list) = targeted(host, &self.list) {
            // SAFETY: open test command list, live upload and shadow buffers.
            unsafe {
                barriers(&list, &[to_copy_dest(&dst.buffer)]);
                self.list.CopyBufferRegion(&dst.buffer, dst_off, upload, 0, len);
                barriers(&list, &[from_copy_dest(&dst.buffer)]);
            }
        } else {
            // SAFETY: open test command list, live upload and shadow buffers.
            unsafe {
                wait_for_all(host, &self.list);
                self.list.CopyBufferRegion(&dst.buffer, dst_off, upload, 0, len);
                wait_for_all(host, &self.list);
            }
        }
    }

    #[cfg(test)]
    pub(super) fn test_copy_to_readback(
        &self,
        host: &Host,
        src: &Shadow,
        guest_addr: u64,
        readback: &ID3D12Resource,
        len: u64,
    ) {
        self.keep(&src.buffer);
        self.keep(readback);
        let src_off = src.offset(guest_addr);
        if let Some(list) = targeted(host, &self.list) {
            // SAFETY: open test command list, live shadow and readback buffers.
            unsafe {
                barriers(&list, &[to_copy_source(&src.buffer)]);
                self.list.CopyBufferRegion(readback, 0, &src.buffer, src_off, len);
                barriers(&list, &[from_copy_source(&src.buffer)]);
            }
        } else {
            // SAFETY: open test command list, live shadow and readback buffers.
            unsafe {
                wait_for_all(host, &self.list);
                self.list.CopyBufferRegion(readback, 0, &src.buffer, src_off, len);
                wait_for_all(host, &self.list);
            }
        }
    }

    /// Emits a conservative command-list barrier when a draw input overlaps a
    /// non-exact GPU producer (`WriteKind::GpuShaderUav`) or unsynchronized
    /// hazard (F-01, F-03).
    pub(super) fn emit_coherence_barrier(&self) {
        if let Some(host) = host() {
            // SAFETY: open host list.
            unsafe { wait_for_all(host, &self.list) };
        }
    }

    /// [`HostList::place_copy`]'s copy with buffer barriers ([`states`]).
    /// `false`: not recorded, to be done at submission.
    #[allow(clippy::too_many_arguments)]
    fn copy_in_states(
        &self,
        host: &Host,
        list: &ID3D12GraphicsCommandList7,
        to: &Shadow,
        at: u64,
        (own, scratch): (Option<&std::sync::Arc<Shadow>>, Option<&(ID3D12Resource, u64, *mut u8)>),
        src: usize,
        len: usize,
    ) -> bool {
        match (own, scratch) {
            (Some(from), _) => {
                from.refresh(self, src as u64, len as u64);
                let offset = from.offset(src as u64);
                if from.buffer.as_raw() == to.buffer.as_raw() {
                    let Some(between) = self.between(host, len as u64) else {
                        return false;
                    };
                    // SAFETY: an open list; live buffers (the list holds the
                    // copies and the go-between), ranges inside them.
                    unsafe {
                        barriers(list, &[to_copy_source(&from.buffer)]);
                        self.list.CopyBufferRegion(&between, 0, &from.buffer, offset, len as u64);
                        self.list.ResourceBarrier(&[transition(&between, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                        // (One buffer: from the copy's read of it straight to its write.)
                        barriers(list, &[source_to_dest(&from.buffer)]);
                        self.list.CopyBufferRegion(&to.buffer, at, &between, 0, len as u64);
                        barriers(list, &[from_copy_dest(&to.buffer)]);
                    }
                } else {
                    // SAFETY: as above.
                    unsafe {
                        barriers(list, &[to_copy_source(&from.buffer), to_copy_dest(&to.buffer)]);
                        self.list.CopyBufferRegion(&to.buffer, at, &from.buffer, offset, len as u64);
                        barriers(list, &[from_copy_source(&from.buffer), from_copy_dest(&to.buffer)]);
                    }
                }
                STATS[2].fetch_add(1, Ordering::Relaxed);
            }
            // SAFETY: as above; the scratch memory is the list's.
            (None, Some((from, offset, _))) => unsafe {
                barriers(list, &[to_copy_dest(&to.buffer)]);
                self.list.CopyBufferRegion(&to.buffer, at, from, *offset, len as u64);
                barriers(list, &[from_copy_dest(&to.buffer)]);
            },
            (None, None) => return false,
        }
        true
    }

    /// [`HostList::place_copy`]'s copy as before [`states`]: a global
    /// barrier before and after. `false`: to be done at submission.
    fn copy_as_before(
        &self,
        host: &Host,
        to: &Shadow,
        at: u64,
        (own, scratch): (Option<&std::sync::Arc<Shadow>>, Option<&(ID3D12Resource, u64, *mut u8)>),
        src: usize,
        len: usize,
    ) -> bool {
        // SAFETY (both): an open list; live buffers (the list holds the
        // copies and its scratch memory), ranges inside them.
        unsafe { wait_for_all(host, &self.list) };
        match (own, scratch) {
            (Some(from), _) => {
                from.refresh(self, src as u64, len as u64);
                let offset = from.offset(src as u64);
                if from.buffer.as_raw() == to.buffer.as_raw() {
                    let Some(between) = self.between(host, len as u64) else {
                        return false;
                    };
                    unsafe {
                        self.list.CopyBufferRegion(&between, 0, &from.buffer, offset, len as u64);
                        self.list.ResourceBarrier(&[transition(&between, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                        wait_for_all(host, &self.list);
                        self.list.CopyBufferRegion(&to.buffer, at, &between, 0, len as u64);
                    }
                } else {
                    unsafe { self.list.CopyBufferRegion(&to.buffer, at, &from.buffer, offset, len as u64) };
                }
                STATS[2].fetch_add(1, Ordering::Relaxed);
            }
            (None, Some((from, offset, _))) => unsafe {
                self.list.CopyBufferRegion(&to.buffer, at, from, *offset, len as u64);
            },
            (None, None) => return false,
        }
        unsafe { wait_for_all(host, &self.list) };
        true
    }

    /// For a copy of `[src, src + len)` into a texture: a buffer (readable by
    /// copies) that holds what shaders wrote there, at this place of the list.
    /// `None` where shaders do not write it.
    pub(crate) fn place_source(&self, src: usize, len: usize) -> Option<ID3D12Resource> {
        if !on() {
            return None;
        }
        let host = host()?;
        let from = shaders_own(src, len)?;
        let between = self.between(host, len as u64)?;
        from.refresh(self, src as u64, len as u64);
        STATS[3].fetch_add(1, Ordering::Relaxed);
        if let Some(list) = targeted(host, &self.list) {
            // SAFETY: an open list; live buffers, ranges inside them.
            unsafe {
                barriers(&list, &[to_copy_source(&from.buffer)]);
                self.list.CopyBufferRegion(&between, 0, &from.buffer, from.offset(src as u64), len as u64);
                self.list.ResourceBarrier(&[transition(&between, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                barriers(&list, &[from_copy_source(&from.buffer)]);
            }
            return Some(between);
        }
        // SAFETY: an open list; live buffers, ranges inside them.
        unsafe {
            wait_for_all(host, &self.list);
            self.list.CopyBufferRegion(&between, 0, &from.buffer, from.offset(src as u64), len as u64);
            self.list.ResourceBarrier(&[transition(&between, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            wait_for_all(host, &self.list);
        }
        Some(between)
    }

    /// A buffer on the card for this recording alone (a copy's go-between,
    /// named by no slot: not waited for with `VICTORY_RESIDENT_BATCH=1`).
    fn between(&self, host: &Host, len: u64) -> Option<ID3D12Resource> {
        let buffer = host.uav_buffer_later(len.next_multiple_of(1 << 16))?;
        name(&buffer, || "bytes between copies".into());
        self.keep(&buffer);
        Some(buffer)
    }
}

#[cfg(test)]
#[path = "place_state_tests.rs"]
mod state_tests;

#[cfg(all(test, feature = "diagnostics"))]
pub(crate) use state_tests::record_indexed_input_probe;

#[cfg(test)]
mod tests {
    /// What copies with two sides cost to make (ignored: a measurement for
    /// `VICTORY_CARD_ALL`): buffers of 64 KiB on the card and in the PC's
    /// memory.
    #[test]
    #[ignore]
    fn small_buffers_cost() {
        let Some(host) = super::host() else {
            return;
        };
        const N: usize = 1000;
        let used = || host.video_memory().map_or(0, |m| m[1] >> 20);
        let before = used();
        let t = std::time::Instant::now();
        let card: Vec<_> = (0..N).map(|_| host.uav_buffer(1 << 16)).collect();
        let card_us = t.elapsed().as_micros() as f64 / N as f64;
        let after = used();
        let t = std::time::Instant::now();
        let pc: Vec<_> = (0..N).map(|_| host.shared_buffer(1 << 16)).collect();
        let pc_us = t.elapsed().as_micros() as f64 / N as f64;
        println!(
            "{N} buffers of 64 KiB: on the card {card_us:.0} us each, {} MB of its memory; in the PC's memory {pc_us:.0} us each",
            after.saturating_sub(before)
        );
        drop((card, pc));
    }
}
