//! What goes up to copies in the card's memory goes up as it was when its
//! submission was prepared (`VICTORY_SEND_OWN`, on by default; `0`: as
//! before).
//!
//! The sends were copies out of the copies' CPU sides, which the card makes
//! when it comes to the submission. By then later submissions are prepared
//! (two frames of them with `VICTORY_RELAY`), and their refreshes have
//! written the same CPU sides: the earlier submission's shaders then read a
//! later one's bytes. For what the title's CPU writes that is as on the
//! console (it does not write what the card still reads). But the title's
//! own buffer copies are commands in its lists, and those are done by us
//! when a submission is prepared: "a value to a buffer, a draw that reads
//! it" in one submission and the same with another value in the next is
//! ordinary, and both draws read the second value.
//!
//! So each submission's bytes are taken out of the CPU sides into memory of
//! the submission's own when they are taken from the dirty lists, and the
//! card copies them from there. Runs of a few words, which a refresh that
//! sends only what changed makes many of, go as pairs of offset and value,
//! stored by one dispatch per copy; the others as a copy each.

use super::*;
use crate::shadow::Shadow;

pub(super) fn own() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SEND_OWN").is_none_or(|v| v != "0"))
}

/// Runs up to this many bytes go as pairs.
const SHORT: usize = 256;

/// Whether a run of `len` bytes at offset `at` of a copy goes as pairs.
fn short(at: usize, len: usize) -> bool {
    len <= SHORT && at.is_multiple_of(4) && len.is_multiple_of(4)
}

/// Whether a run of `len` bytes at offset `at` of a copy in the card's memory
/// is no copy command of its own, but pairs of one dispatch.
pub(crate) fn goes_as_words(at: usize, len: usize) -> bool {
    own() && short(at, len)
}

/// Whether the title's bytes that go in under flights' writes
/// (`Shadow::merge_under_writes`) go in by whole words
/// (`VICTORY_UNDER_WORDS=0`: by the bytes that changed, as before).
///
/// By bytes nearly every run (a float's three low bytes) was a copy command
/// of its own, and a submission with more than 4,096 of them stood until the
/// flights had landed: 4 to 14 ms of a steady frame (session play-1125-0203:
/// "more changed runs than a submission sends up"), for some 20 KB. Whole
/// words are pairs of one dispatch, and are not counted.
///
/// A word is taken to be the title's or the shaders', not shared: where the
/// title changed a byte of a word of which a flight's shader writes another
/// byte, that byte is as it was before the flight. The landing rests on the
/// same ([`crate::shadow::exact_back`]).
pub(crate) fn words_under() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| own() && std::env::var_os("VICTORY_UNDER_WORDS").is_none_or(|v| v != "0"))
}

const SCATTER: &str = r#"
#define RS "RootConstants(num32BitConstants=2, b0), SRV(t0), UAV(u0)"
cbuffer Part : register(b0) { uint at; uint count; };
ByteAddressBuffer pairs : register(t0);
RWByteAddressBuffer card : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= count) return;
    uint2 p = pairs.Load2(at + id.x * 8u);
    card.Store(p.x, p.y);
}
"#;

struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

/// The pass of ours this module compiles (`crate::own`).
pub(crate) fn own_passes() -> Vec<crate::own::Pass> {
    vec![(SCATTER.to_owned(), "main", "cs_5_1")]
}

fn pass(host: &Host) -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let code = compile(SCATTER, windows::core::s!("main"), windows::core::s!("cs_5_1")).ok()?;
        // SAFETY: the code lives through the calls; the root signature is
        // inside it.
        unsafe {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &code).ok()?;
            let pso: ID3D12PipelineState = host
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })
                .ok()?;
            name(&pso, || "victory: changed words sent to the card".into());
            Some(Pass { root, pso })
        }
    })
    .as_ref()
}

/// Memory a submission's sends come from, mapped.
pub(super) struct Memory {
    buffer: ID3D12Resource,
    data: usize,
    size: u64,
    /// The actual backing, including host fallback in card mode.
    system_memory: bool,
    /// Counted in [`IN_FLIGHT`] (with `VICTORY_WINDOWS_ORDERED` only).
    lent: bool,
}

// SAFETY: a D3D12 object (free-threaded) and its mapping, with one owner.
unsafe impl Send for Memory {}

/// With `VICTORY_WINDOWS_ORDERED` (for the line of the title's buffer
/// copies): memory taken for submissions' sends and not given back yet,
/// its bytes, and the most bytes there have been. One per submission
/// prepared and not run, each what it sends rounded up to a power of two,
/// 8 MiB at least; nothing here caps it beyond the submissions in flight.
pub(crate) static IN_FLIGHT: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

impl Memory {
    /// Taken for a submission.
    fn lend(mut self) -> Self {
        if crate::shadow::windows_ordered() {
            self.lent = true;
            IN_FLIGHT[0].fetch_add(1, Ordering::Relaxed);
            let bytes = IN_FLIGHT[1].fetch_add(self.size, Ordering::Relaxed) + self.size;
            IN_FLIGHT[2].fetch_max(bytes, Ordering::Relaxed);
        }
        self
    }

    /// Given back, or gone.
    fn returned(&mut self) {
        if std::mem::take(&mut self.lent) {
            IN_FLIGHT[0].fetch_sub(1, Ordering::Relaxed);
            IN_FLIGHT[1].fetch_sub(self.size, Ordering::Relaxed);
        }
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        self.returned();
    }
}

/// What submissions that have run gave back, each with when
/// (`crate::host::coarse_ms`).
static SPARE: Mutex<Vec<(Memory, u64)>> = Mutex::new(Vec::new());

/// At most this much is kept (of the card's memory, with [`on_card`]);
/// with `VICTORY_SPARES_BY_COMMIT=1`, less as commit runs short
/// (`crate::commit::spares_for`). The limited-RAM residency policy also
/// caps completed system-memory sends during host memory pressure.
fn kept() -> u64 {
    let on_card = on_card();
    let kept = crate::commit::spares_now(if on_card { 256 << 20 } else { 768 << 20 }, crate::commit::FLOOR_SEND);
    let limited_pressure = crate::residency::pressured() && crate::residency::limited_host_ram();
    pressure_cap(kept, on_card, limited_pressure)
}

fn pressure_cap(kept: u64, on_card: bool, limited_pressure: bool) -> u64 {
    if !on_card && limited_pressure { kept.min(256 << 20) } else { kept }
}

/// With `VICTORY_SPARES_BY_COMMIT=1`: spares unused this long go.
const IDLE_MS: u64 = 10_000;

/// The spares of `spare` (bytes, given back at) to let go at `now`: past
/// `kept` bytes the oldest first, and with `idle` those unused for
/// [`IDLE_MS`]. Indexes, in no order.
fn spares_to_drop(spare: &[(u64, u64)], kept: u64, now: u64, idle: bool) -> Vec<usize> {
    let mut order: Vec<usize> = (0..spare.len()).collect();
    // The newest first: those are kept.
    order.sort_by_key(|&i| std::cmp::Reverse(spare[i].1));
    let mut held = 0u64;
    let mut out = Vec::new();
    for i in order {
        let (size, at) = spare[i];
        if held + size > kept || (idle && at + IDLE_MS <= now) {
            out.push(i);
        } else {
            held += size;
        }
    }
    out
}

/// Lets go of what [`spares_to_drop`] says, now (once a second, and when
/// short of commit with `kept` 0); the bytes let go.
fn trim_spares(kept: u64) -> u64 {
    let gone: Vec<(Memory, u64)> = {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        let sizes: Vec<(u64, u64)> = spare.iter().map(|(m, at)| (m.size, *at)).collect();
        let mut drop = spares_to_drop(&sizes, kept, crate::host::coarse_ms(), crate::commit::spares_by_commit());
        drop.sort_unstable_by(|a, b| b.cmp(a));
        drop.into_iter().map(|i| spare.swap_remove(i)).collect()
    };
    gone.iter().map(|(m, _)| m.size).sum()
}

/// Once a second: spares past what is kept, or idle, go.
pub(super) fn sweep() -> u64 {
    trim_spares(kept())
}

/// Short of commit: the spares past a floor go; the bytes.
pub(super) fn shed() -> u64 {
    trim_spares(crate::commit::FLOOR_SEND)
}

/// On a system allocation failure, release completed host-memory
/// buffers outside the mutex. No allocation is needed to empty the pool.
pub(super) fn reclaim_completed_host_buffers() -> u64 {
    if !on_card() {
        let gone = std::mem::take(&mut *SPARE.lock().unwrap_or_else(|e| e.into_inner()));
        return gone.iter().map(|(memory, _)| memory.size).sum();
    }
    // Card mode can hold both kinds. Remove one host buffer at a time so
    // its destruction needs neither another Vec nor the pool lock. Limit
    // the loop even if another thread gives back more buffers meanwhile.
    let limit = SPARE.lock().unwrap_or_else(|e| e.into_inner()).len();
    let mut reclaimed = 0;
    for _ in 0..limit {
        let memory = {
            let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
            let Some(index) = spare.iter().position(|(memory, _)| memory.system_memory) else { break };
            spare.swap_remove(index).0
        };
        reclaimed += memory.size;
        drop(memory);
    }
    reclaimed
}

/// Whether the memory lies in the card's memory, written by the CPU through
/// the bus (`VICTORY_SEND_BAR=1`): the copies on the card's drawing queue, which
/// nothing overlaps, then cross no bus. In a captured frame they took 5.4 ms of
/// the card's 30 (342 copies), and take 0.4 this way; but filling it takes the
/// submitting thread 8-9 ms a frame instead of 3 (73-93 MB, run card-3 against
/// card-1), so it is a loss while the card waits for that thread: off by
/// default.
fn on_card() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SEND_BAR").is_some_and(|v| v == "1"))
}

fn memory(host: &Host, size: u64) -> Option<Memory> {
    {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        let fit = spare.iter().enumerate().filter(|(_, (m, _))| m.size >= size).min_by_key(|(_, (m, _))| m.size).map(|(i, _)| i);
        if let Some(i) = fit {
            return Some(spare.swap_remove(i).0.lend());
        }
    }
    // By doubles, so that the next of about this size finds it: what
    // submissions send differs from frame to frame.
    let size = size.max(8 << 20).next_power_of_two();
    let mapped = if on_card() { host.mapped_card_buffer(size, false) } else { None };
    let ((buffer, data), system_memory) = match mapped {
        Some(made) => (made, false),
        None => (host.upload_buffer(size)?, true),
    };
    name(&buffer, || "bytes a submission sends up".into());
    Some(
        Memory {
            buffer,
            data: data as usize,
            size,
            system_memory,
            lent: false,
        }
        .lend(),
    )
}

/// Bytes of the spares now (for the memory line).
pub(super) fn spare_bytes() -> u64 {
    SPARE.lock().unwrap_or_else(|e| e.into_inner()).iter().map(|(m, _)| m.size).sum()
}

/// The submission has run.
pub(super) fn give_back(mut memory: Memory) {
    memory.returned();
    let kept = kept();
    let gone: Vec<_> = {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        spare.push((memory, crate::host::coarse_ms()));
        let mut bytes = spare.iter().map(|(m, _)| m.size).sum::<u64>();
        if bytes <= kept {
            return;
        }
        spare.sort_by_key(|(m, _)| std::cmp::Reverse(m.size));
        let mut remove = 0;
        for (memory, _) in spare.iter() {
            bytes -= memory.size;
            remove += 1;
            if bytes <= kept {
                break;
            }
        }
        spare.drain(..remove).collect()
    };
    drop(gone);
}


/// Since the last frame-rate line: bytes copied, runs copied, words stored,
/// microseconds of taking them out of the CPU sides.
pub(super) static STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// One copy's sends: ranges copied (offset in the copy, in the memory,
/// bytes), and its pairs (where in the memory, how many).
struct Copy {
    runs: Vec<(usize, u64, usize)>,
    pairs: (u64, u32),
}

/// `ranges` (offsets, in order) with those at most `gap` bytes apart
/// joined.
fn join_near(ranges: &[(usize, usize)], gap: usize) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for &(a, b) in ranges.iter().filter(|r| r.0 < r.1) {
        match out.last_mut() {
            Some(last) if a >= last.0 && a <= last.1 + gap => last.1 = last.1.max(b),
            _ => out.push((a, b)),
        }
    }
    out
}

/// Where a submission's bytes are taken to.
pub(super) struct Own {
    memory: Memory,
    copies: Vec<Copy>,
    /// Bytes of memory used.
    used: u64,
}

/// Runs whose pairs are one piece of work.
const RUNS_AT_A_TIME: usize = 4096;

/// Takes what `dirty` sends up out of the CPU sides.
pub(super) fn take(host: &Host, dirty: &[(std::sync::Arc<Shadow>, Vec<(usize, usize)>)]) -> Option<Own> {
    let began = std::time::Instant::now();
    pass(host)?;
    // Runs of whole words of the copy: only those are pairs. (A byte beside
    // them in a word may be the card's.)
    let short = |&(a, b): &(usize, usize)| short(a, b - a);
    // Where each copy's bytes are read (a copy without a CPU side,
    // `VICTORY_CARD_READONLY_DIRECT`, from title memory: all its runs as
    // copies, read through the kernel), taken once.
    let sources: Vec<(usize, bool)> = dirty.iter().map(|(shadow, _)| {
        let (from, direct) = shadow.card_source();
        (from as usize, direct)
    }).collect();
    let mut at = 0u64;
    let mut copies = Vec::with_capacity(dirty.len());
    for ((shadow, ranges), &(_, direct)) in dirty.iter().zip(&sources) {
        let mut runs = Vec::new();
        if direct {
            // Nothing on the card's side is the card's own: runs a page
            // apart or less go as one copy (the bytes between are title
            // memory's too). Not so for an ordered window
            // (`crate::shadow::windows_ordered`): the bytes between may be
            // a shader's, so only runs that touch are joined.
            let gap = if shadow.ordered() { 0 } else { 4096 };
            for (a, b) in join_near(ranges, gap) {
                runs.push((a, at, b - a));
                at += ((b - a) as u64).next_multiple_of(16);
            }
        }
        for &(a, b) in ranges.iter().filter(|r| !direct && !short(r)) {
            runs.push((a, at, b - a));
            at += ((b - a) as u64).next_multiple_of(16);
        }
        let words: usize = if direct { 0 } else { ranges.iter().filter(|r| short(r)).map(|r| (r.1 - r.0) / 4).sum() };
        copies.push(Copy { runs, pairs: (at, words as u32) });
        at += (words as u64 * 8).next_multiple_of(16);
    }
    if at == 0 {
        return None;
    }
    let memory = memory(host, at)?;
    let mut moves: Vec<(usize, usize, usize)> = Vec::new();
    let mut from_title: Vec<(usize, usize, usize, usize, usize)> = Vec::new();
    let mut work: Vec<(usize, &[(usize, usize)], usize)> = Vec::new();
    for (shadow_idx, (((_, ranges), copy), &(from, direct))) in
        dirty.iter().zip(&copies).zip(&sources).enumerate()
    {
        if direct {
            from_title.extend(
                copy.runs
                    .iter()
                    .map(|&(a, to, n)| (shadow_idx, a, from + a, memory.data + to as usize, n)),
            );
            continue;
        }
        let runs = copy.runs.iter().map(|&(a, to, n)| (from + a, memory.data + to as usize, n));
        moves.extend(runs);
        // (80,000 runs of some words a frame: in pieces of work.)
        let mut to = memory.data + copy.pairs.0 as usize;
        for ranges in ranges.chunks(RUNS_AT_A_TIME) {
            let words: usize = ranges.iter().filter(|r| short(r)).map(|r| (r.1 - r.0) / 4).sum();
            if words > 0 {
                work.push((from, ranges, to));
                to += words * 8;
            }
        }
    }
    let one = |i: usize| {
        let (from, ranges, to) = work[i];
        let mut to = to as *mut [u32; 2];
        for &(a, b) in ranges.iter().filter(|r| short(r)) {
            for offset in (a..b).step_by(4) {
                // SAFETY: inside the copy's mapping (its CPU side, which
                // the thread that asked, and waits, alone writes in these
                // ranges) and inside the memory, which has room for every
                // pair, a piece of work's behind the last one's.
                unsafe {
                    let word = ((from + offset) as *const u32).read_unaligned();
                    to.write([offset as u32, word]);
                    to = to.add(1);
                }
            }
        }
    };
    crate::land::each_under(work.len(), &one);
    STATS[0].fetch_add(moves.iter().map(|m| m.2 as u64).sum(), Ordering::Relaxed);
    STATS[1].fetch_add(moves.len() as u64, Ordering::Relaxed);
    STATS[2].fetch_add(copies.iter().map(|c| u64::from(c.pairs.1)).sum(), Ordering::Relaxed);
    crate::shadow::copy_all(moves);
    // `VICTORY_LATE_REFRESH_TRACE`: this is where copies without a CPU side
    // read title memory (their refreshes only noted the ranges), bracketed
    // as a refresh's read is and counted apart, with this submission's
    // provenance. With the trace off nothing is gathered.
    #[cfg(feature = "diagnostics")]
    let traced = (!from_title.is_empty() && crate::late_refresh::on())
        .then(|| from_title.iter().map(|&(_, _, from, _, n)| (from, from + n)).collect::<Vec<_>>())
        .and_then(|runs| Some((crate::late_refresh::before(true)?, runs)));
    // (Title memory may have pages unmapped since: they read as zeros, as
    // in a refresh. Under `VICTORY_NO_CACHE_ZEROS=1`, ordered windows preserve
    // their previous host bytes in unmapped holes and both `ordered()` and
    // `card_direct()` copies invalidate their cached page & range freshness.)
    let no_cache_zeros = crate::prebuild_v2::no_cache_zeros();
    let mut trimmed_runs: Vec<(usize, usize, Vec<(usize, u64, usize)>)> = Vec::new();
    for (shadow_idx, offset_a, from, to, n) in from_title {
        if no_cache_zeros {
            let shadow = &dirty[shadow_idx].0;
            let had_hole = if let Some(fallback) = shadow.ordered_fallback_ptr(offset_a, n) {
                crate::host::copy_mapped_preserving_from(to as *mut u8, from as *const u8, fallback, n)
            } else if let Some(valid_runs) =
                crate::host::copy_mapped_valid_runs(to as *mut u8, from as *const u8, None, n)
            {
                let base_to_off = (to - memory.data) as u64;
                let replacement: Vec<(usize, u64, usize)> = valid_runs
                    .into_iter()
                    .filter(|&(ra, rb)| ra < rb)
                    .map(|(ra, rb)| (offset_a + ra, base_to_off + ra as u64, rb - ra))
                    .collect();
                trimmed_runs.push((shadow_idx, offset_a, replacement));
                true
            } else {
                false
            };
            if had_hole {
                crate::prebuild_v2::note_transient_zero();
                shadow.mark_pages_stale(from, from + n);
            }
        } else {
            crate::host::copy_mapped(to as *mut u8, from as *const u8, n, false);
        }
    }
    if !trimmed_runs.is_empty() {
        for (shadow_idx, orig_offset_a, replacement) in trimmed_runs {
            let runs = &mut copies[shadow_idx].runs;
            if let Some(pos) = runs.iter().position(|&(a, _, _)| a == orig_offset_a) {
                runs.splice(pos..=pos, replacement);
            }
        }
    }
    #[cfg(feature = "diagnostics")]
    if let Some((before, runs)) = traced {
        crate::late_refresh::after_send(before, &runs);
    }
    STATS[3].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
    Some(Own { memory, copies, used: at })
}

impl Own {
    /// Records the sends into `list`; the copies that `looked` says are in
    /// `COPY_DEST`, the others in the common state. Those with a "before" are
    /// left readable by compute shaders.
    ///
    /// # Safety
    /// An open list of ours, whose compute state is set anew behind this.
    pub(super) unsafe fn record(
        &self,
        host: &Host,
        list: &ID3D12GraphicsCommandList,
        dirty: &[(std::sync::Arc<Shadow>, Vec<(usize, usize)>)],
        looked: impl Fn(&Shadow) -> bool,
        from: Option<&ID3D12Resource>,
    ) {
        // (With `crate::host::upq`: a copy of the memory in the card's.)
        let source = from.unwrap_or(&self.memory.buffer);
        let read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        let write = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let dest = D3D12_RESOURCE_STATE_COPY_DEST;
        let (mut first, mut last) = (Vec::new(), Vec::new());
        for ((shadow, _), copy) in dirty.iter().zip(&self.copies) {
            for &(a, from, n) in &copy.runs {
                // SAFETY: the caller's; live buffers, ranges inside them.
                unsafe { list.CopyBufferRegion(&shadow.buffer, a as u64, source, from, n as u64) };
            }
            let mut state = (looked(shadow) || !copy.runs.is_empty()).then_some(dest);
            if copy.pairs.1 > 0 {
                if let Some(was) = state {
                    first.push(transition(&shadow.buffer, was, write));
                }
                state = Some(write);
            }
            let hashed = shadow.card_sides().is_some_and(|(_, before, _)| before.is_some());
            if let Some(was) = state
                && hashed
                && (!copy.runs.is_empty() || copy.pairs.1 > 0)
            {
                last.push(transition(&shadow.buffer, was, read));
            }
        }
        // SAFETY: the caller's; live objects.
        unsafe {
            if !first.is_empty() {
                list.ResourceBarrier(&first);
            }
            if let Some(pass) = pass(host)
                && self.copies.iter().any(|c| c.pairs.1 > 0)
            {
                list.SetComputeRootSignature(&pass.root);
                list.SetPipelineState(&pass.pso);
                list.SetComputeRootShaderResourceView(1, source.GetGPUVirtualAddress());
                for ((shadow, _), copy) in dirty.iter().zip(&self.copies).filter(|(_, c)| c.pairs.1 > 0) {
                    list.SetComputeRootUnorderedAccessView(2, shadow.buffer.GetGPUVirtualAddress());
                    const MOST: u32 = 64 * D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;
                    let (at, words) = copy.pairs;
                    let mut done = 0;
                    while done < words {
                        let n = (words - done).min(MOST);
                        let constants = [at as u32 + done * 8, n];
                        list.SetComputeRoot32BitConstants(0, 2, constants.as_ptr().cast(), 0);
                        list.Dispatch(n.div_ceil(64), 1, 1);
                        done += n;
                    }
                }
            }
            if !last.is_empty() {
                list.ResourceBarrier(&last);
            }
        }
    }

    /// The memory and the bytes of it used.
    pub(super) fn source(&self) -> (&ID3D12Resource, u64) {
        (&self.memory.buffer, self.used)
    }

    /// The memory, to be kept until the submission has run.
    pub(super) fn memory(self) -> Memory {
        self.memory
    }
}

#[cfg(test)]
mod direct_tests {
    /// 1B (`VICTORY_CARD_READONLY_DIRECT`): the runs of a copy without a
    /// CPU side go up as few copies, a page apart or less joined.
    #[test]
    fn near_runs_are_joined() {
        let r = [(0, 4), (8, 16), (5000, 6000), (6000, 6004), (20_000, 20_004), (30_000, 30_000)];
        assert_eq!(super::join_near(&r, 4096), vec![(0, 16), (5000, 6004), (20_000, 20_004)]);
        assert_eq!(super::join_near(&r, 0), vec![(0, 4), (8, 16), (5000, 6004), (20_000, 20_004)]);
        assert!(super::join_near(&[], 4096).is_empty());
    }
}

#[cfg(test)]
mod spare_tests {
    use super::{pressure_cap, spares_to_drop};

    #[test]
    fn limited_host_pressure_caps_only_system_spares() {
        const M: u64 = 1 << 20;
        assert_eq!(pressure_cap(768 * M, false, false), 768 * M);
        assert_eq!(pressure_cap(768 * M, false, true), 256 * M);
        assert_eq!(pressure_cap(192 * M, false, true), 192 * M);
        assert_eq!(pressure_cap(256 * M, true, true), 256 * M);
    }

    #[test]
    fn spares_past_what_is_kept_or_idle_go() {
        const M: u64 = 1 << 20;
        // (bytes, given back at)
        let spare = [(64 * M, 1_000), (32 * M, 9_000), (16 * M, 20_000)];
        // All kept while they fit and the rule is off.
        assert!(spares_to_drop(&spare, 768 * M, 21_000, false).is_empty());
        // Past 48 MB: the oldest go first.
        let mut d = spares_to_drop(&spare, 48 * M, 21_000, false);
        d.sort_unstable();
        assert_eq!(d, vec![0]);
        // Idle 10 s: 0 and 1 (given back at 1 s and 9 s, now 21 s).
        let mut d = spares_to_drop(&spare, 768 * M, 21_000, true);
        d.sort_unstable();
        assert_eq!(d, vec![0, 1]);
        // Nothing kept: all go.
        assert_eq!(spares_to_drop(&spare, 0, 21_000, false).len(), 3);
    }
}
