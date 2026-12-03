//! Draws on the host GPU (decision 0007, step 3). A list keeps the state
//! the title sets for its draws (pipeline, descriptor heaps, root
//! arguments, vertex and index buffers, targets); each draw then brings the
//! host list up to date: the host pipeline and our root signature, the
//! user data the translated shaders read, the host copies of the buffers
//! and descriptors they read, and the states of the textures involved.
//! State the host keeps across draws (viewports, scissors, blend factor,
//! stencil reference, topology, targets) is set on the host list as the
//! title sets it.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use victory_shader::resource::RootIndexedView;
use victory_shader::{ResourceType, RootType, UsedResource};

use crate::descriptor::{View, host::HostHeap};
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::Interface;

use crate::host::HostList;
use crate::object::This;
use crate::pipeline::host::HostPipeline;

/// Shader interface metadata shared by every pipeline variant and draw.
pub(crate) struct TablePlan {
    groups: Vec<TableGroup>,
    // Direct entries can interleave slots. Preserve their declaration order
    // when recording resource reads, writes, and transitions.
    direct: Vec<(usize, usize)>,
}

struct TableGroup {
    slot: u8,
    has_cbv: bool,
    has_uav: bool,
    max_dword: u32,
    entries: Vec<UsedResource>,
    indexed: Vec<RootIndexedView>,
    // Descriptor number -> first declaration, matching the bind-time search.
    by_descriptor: Vec<(u32, usize)>,
}

impl TablePlan {
    pub(crate) fn new(used: &[UsedResource], indexed: &[RootIndexedView]) -> Self {
        let mut slots: Vec<_> = used
            .iter()
            .filter(|u| u.root == RootType::Table)
            .map(|u| u.slot)
            .collect();
        slots.sort_unstable();
        slots.dedup();
        let mut groups: Vec<_> = slots
            .iter()
            .map(|&slot| TableGroup {
                slot,
                has_cbv: false,
                has_uav: false,
                max_dword: 0,
                entries: Vec::new(),
                by_descriptor: Vec::new(),
                indexed: indexed.iter().filter(|v| v.table_slot == slot).copied().collect(),
            })
            .collect();
        let mut direct = Vec::new();
        for &u in used.iter().filter(|u| u.root == RootType::Table) {
            let i = slots
                .binary_search(&u.slot)
                .expect("table slot collected from these declarations");
            let group = &mut groups[i];
            group.has_cbv |= u.kind == ResourceType::Cbv;
            group.has_uav |= u.kind == ResourceType::Uav;
            group.max_dword = group.max_dword.max(u.table_offset_dwords);
            direct.push((i, group.entries.len()));
            group
                .by_descriptor
                .push((u.table_offset_dwords / 8, group.entries.len()));
            group.entries.push(u);
        }
        for group in &mut groups {
            group.by_descriptor.sort_unstable();
            group.by_descriptor.dedup_by_key(|item| item.0);
        }
        Self { groups, direct }
    }
}

impl TableGroup {
    fn entry(&self, descriptor: u32) -> Option<&UsedResource> {
        let i = self
            .by_descriptor
            .binary_search_by_key(&descriptor, |item| item.0)
            .ok()?;
        Some(&self.entries[self.by_descriptor[i].1])
    }

    fn needs_snapshot(&self, heap: &crate::descriptor::Heap, host_count: u32, table: u64) -> bool {
        let index_at = |dword: u32| {
            table
                .checked_add(u64::from(dword) * 4)
                .and_then(|end| heap.index(end))
        };
        match index_at(self.max_dword) {
            Some(i) => i >= host_count,
            None => self
                .entries
                .iter()
                .any(|u| index_at(u.table_offset_dwords).is_some_and(|i| i >= host_count)),
        }
    }
}

/// A root argument as the title set it.
#[derive(Debug, Clone, Default)]
enum Root {
    #[default]
    None,
    /// A descriptor table's first descriptor (an address in a heap).
    Table(u64),
    Constants(Vec<u32>),
    /// A root view's GPU address.
    View(u64),
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct VertexView {
    address: u64,
    size: u32,
    stride: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct IndexView {
    address: u64,
    size: u32,
    format: u32,
}

/// Host states of a depth target, and of a texture shaders read.
const DEPTH_WRITE: u32 = 0x10;
const DEPTH_READ: u32 = 0x20;
const SHADER_RESOURCE: u32 = 0x40 | 0x80;

thread_local! {
    /// While a draw is prepared (`State::bind`, then its targets' states):
    /// `(bound_depth, ro_plane_mask, read_by_srv_mask)`:
    /// - `bound_depth`: bound depth target resource (`0` for compute or none);
    /// - `ro_plane_mask`: bit 0 = plane 0 is read-only, bit 1 = plane 1 is
    ///   read-only (`0b11` only when whole-resource `depth_state == DEPTH_READ`
    ///   under `VICTORY_DEPTH_PLANES=0`);
    /// - `read_by_srv_mask`: bit `p` set when a shader view in this draw reads
    ///   plane `p` of `bound_depth`.
    static TESTED_DEPTH: std::cell::Cell<(usize, u8, u8)> =
        const { std::cell::Cell::new((0, 0, 0)) };
    /// While a stage's tables are walked (`State::tables`): whether that
    /// stage's shader can store to buffers (`Translated::stores`).
    static STORES: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    /// While `State::early_textures` runs the texture pass: the
    /// milliseconds and the bytes that run may take, in place of the
    /// pass's own per frame.
    static PASS_BUDGET: std::cell::Cell<Option<(u64, u64, bool)>> = const { std::cell::Cell::new(None) };
}

/// The milliseconds of every frame the pass that uploads textures picked
/// by index takes before a shader that picks by index has asked for it
/// (`VICTORY_EARLY_TEXTURES_MS`, 12; 0: never, as before), and the
/// milliseconds it may take just before a draw of the title's decoration
/// bake (`VICTORY_BAKE_TEXTURES_MS`, 1500; 0: nothing special).
///
/// The pass ran only from the first world frame on, where it met some
/// 24,000 slots at once and needed 60-80 frames for them. The title bakes
/// its characters' skin and decorations into textures of its own while it
/// loads, 159-1,165 frames before that (runs 156-174), with a pixel shader
/// that picks its sources by index: whatever was not on the card then was
/// baked as nothing, once, for the run. On the console a texture is there
/// when its bytes are.
fn early_budgets() -> (u64, u64) {
    static MS: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        let ms = |name: &str, default: u64| {
            std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(default)
        };
        (ms("VICTORY_EARLY_TEXTURES_MS", 12), ms("VICTORY_BAKE_TEXTURES_MS", 1500))
    })
}

/// Whether a draw of the title's bake finds the textures it picks by index
/// as title memory has them at that moment (`VICTORY_BAKE_EXACT=0`: as the
/// pass leaves them, as before). The pass looks at a slot whose memory was
/// written or mapped a frame or two later, by when the rest of it has
/// landed, and at one uploaded whole a few frames later again, for a title
/// that fills memory unnoticed: a bake in between took the bytes from before
/// (another texture's), and what it bakes stays: coloured specks all over
/// the waitress's face for the whole diner scene (run n01), none in other
/// runs. So the pass ahead of a bake takes those slots too, and its uploads
/// wait for title memory that is being remapped (`crate::texture` `BAKING`).
fn bake_exact() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BAKE_EXACT").is_none_or(|v| v != "0"))
}

/// Whether a texture found changed with nothing to tell of it is looked at
/// again in the next frame (`VICTORY_RECHECK_SOON=0`: after four, as
/// before).
fn recheck_soon() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RECHECK_SOON").is_none_or(|v| v != "0"))
}

/// Frames ahead the pass before a bake takes slots from that are due only
/// then ([`bake_exact`]): those of notices (1 and 2), and the first looks
/// again ([`RECHECK_FRAMES`]), these at the frame's first bake alone (a
/// look reads 48 KiB, and a frame bakes up to sixteen times).
const BAKE_AHEAD: [u64; 2] = [12, 2];

/// What [`crate::descriptor::host::HostHeap::texture_news`] said when the
/// pass before a bake last served all there was, plus one (0: it did not):
/// until something is new, the next bakes of the frame need no pass.
static BAKE_SERVED: AtomicU64 = AtomicU64::new(0);

/// The pixel shaders of the title's decoration bake (the title:
/// `PS_BakeDecorations_*`), by the first 16 hex digits of their hash as the
/// frame listings print it. They draw into a 256x256 corner of 2048x2048
/// targets and name no texture in a table.
const BAKE_PIXEL_SHADERS: [&str; 4] =
    ["c0a7fe77b1862e10", "0d1575a396dfe513", "b7cfd8dda91ebb6b", "280967ad158cee0b"];

/// Since the start: early runs of the texture pass, and those of them
/// made for a bake draw.
pub(crate) static EARLY_TEXTURE_PASSES: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// Whether a buffer range a shader names through an unordered access view
/// is given to shaders as written (snapshot before the submission, compare
/// and write back after) only if that shader's code can store to buffers.
/// The title binds buffers its shaders only read through such views, and
/// every range declared costs a snapshot and a compare of its bytes: 3.97
/// GB a frame in 31 submissions, 0.49 s of snapshots and 0.28 s of
/// comparing (run 28). On by default; `VICTORY_WRITE_SKIP=0` declares
/// every such range, as before.
fn write_skip() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WRITE_SKIP").is_none_or(|v| v != "0"))
}

/// A run of indirect records clamped in one pass ([`windows`]): the host
/// copy they came from (its number), their kind and stride, the offset of
/// the first in that copy, how many, and the list's scratch buffer that
/// holds them clamped, record `i` at `i * step`.
#[derive(Clone)]
struct Window {
    copy: u64,
    kind: u32,
    stride: u32,
    /// How far apart the records are in the copy, and in the scratch
    /// buffer: what the title walks them by ([`windows`]).
    step: u32,
    base: u64,
    records: u32,
    scratch: ID3D12Resource,
}

/// The most records clamped in one pass ([`windows`]).
const WINDOW_MOST: u64 = 64;

/// Whether indirect draws that read record after record of one argument
/// buffer are clamped a window at a time (`VICTORY_INDIRECT_WINDOW=1`; off
/// by default).
///
/// The title issues its mesh draws one record per call, each from the next
/// slot of the same argument buffer: 3,460 a frame in gameplay, and before
/// each our clamp ran as a compute dispatch of its own between two waits,
/// so the card went from drawing to compute and back for every record. In
/// the timing run of the lit scene (run 79) a shadow draw of next to
/// nothing cost 14-16 microseconds, 4,126 records a frame.
///
/// With the switch, when a draw asks for a record a short step after the
/// one drawn before, the clamp takes that record and the ones that step
/// apart after it (16, then twice as many each time, [`WINDOW_MOST`] at
/// most, never past the buffer) into
/// the list's scratch buffer in one pass, and the draws that follow read
/// their record there with no pass of ours and no barrier (the scratch
/// buffer stays readable as arguments until the next clamp), until one of
/// these: a compute
/// dispatch, a direct draw, an indirect call with a count buffer or more
/// than one record, a draw whose shaders can store to buffers, a record
/// outside the window, another host list.
///
/// The step is the one the title is seen to take, not the stride its
/// command signature names: it draws one record a call, for which the
/// stride means nothing, and the title names 12 bytes (the three
/// words of a mesh dispatch) for records it keeps 32 bytes apart (2,173 of
/// a frame's 3,349 mesh records in run 87's listed frame; 283 are 16
/// apart, which ends a window). Walked by the named stride the window
/// never opened: run 87, with the switch, still clamped 5,068 records a
/// frame one at a time.
///
/// What it costs the guard against garbage records: nothing against a
/// hang (every record is bounded as before and charged to the list's
/// budget as before), but the budget is charged when a window is clamped,
/// so also for records of the window's tail that are never drawn. Those
/// hold garbage in this title (slots of all ones: run 93 spent lists'
/// budgets on them and emptied the draws after), so in a window a record
/// that asks for more than can run is left empty and charges nothing
/// (`crate::indirect::bound_ahead`); a tail record that looks real is
/// charged what it asks, a few thousand of 2^27. And arguments the title's CPU side changes are seen as
/// before, at the next submission.
///
/// `VICTORY_AB` (diagnostics builds) can turn it off and on while the title
/// runs: a window is dropped by the first execution that finds the switch
/// off (`State::execute_indirect`), and the next one clamped begins afresh.
fn windows() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        static BIT: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
        if let Some(bit) = *BIT.get_or_init(|| crate::ab::bit("VICTORY_INDIRECT_WINDOW")) {
            return crate::ab::on(bit);
        }
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_INDIRECT_WINDOW").is_some_and(|v| v == "1"))
}

/// `VICTORY_INDIRECT_BATCH_SAFE=1` (off by default): a batch kept open
/// over dispatches (`VICTORY_INDIRECT_BATCH=2`) is read on only by
/// executions whose arguments no shader was recorded to write since its
/// pass, proven or possible ([`stale`]); for any other it ends, as every dispatch ends
/// one with `VICTORY_INDIRECT_BATCH=1`, and the record is clamped after
/// that write. `VICTORY_AB` (diagnostics builds) can alternate it while the
/// title runs: it is asked at each such execution, and ending a batch is
/// what any mode does.
pub(crate) fn batch_safe() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        static BIT: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
        if let Some(bit) = *BIT.get_or_init(|| crate::ab::bit("VICTORY_INDIRECT_BATCH_SAFE")) {
            return crate::ab::on(bit);
        }
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_INDIRECT_BATCH_SAFE").is_some_and(|v| v == "1"))
}

/// Whether indirect executions of one record are clamped in batches
/// (`crate::indirect::batch`; `VICTORY_INDIRECT_BATCH=0`: each on its own,
/// or in windows ([`windows`])).
///
/// A frame of gameplay has 4,809 indirect executions (a capture: 3,523 mesh
/// draws, 948 dispatches, 338 draws), and with the windows still 2,355
/// clamps: each a dispatch between two full waits, with the scratch buffer
/// moved twice. The replayed frame's 84.6 ms are 75.3 ms with the clamps in
/// 133 passes, and 77.7 ms in the 980 of this.
///
/// A batch is opened by the first execution after a point where arguments
/// may have changed, and all executions up to the next such point read
/// theirs from it, each exactly the record it asks for (windows guess which
/// are next, and clamp what they do not know). Arguments in buffers change
/// by dispatches and by draws whose shaders store to buffers; those end the
/// batch, so the record an execution reads is clamped after all that was
/// recorded before it, and the pass waits for all of it, exactly as the
/// clamp of its own did. Between two executions of a batch is no wait of
/// ours: there is nothing between them to wait for but draws that store to
/// no buffer.
///
/// `VICTORY_INDIRECT_BATCH=2`: a dispatch does not end the batch before the
/// title waits for it (a barrier, or a pipeline sync) or draws: what a
/// dispatch writes is not there for a later command without a wait, and
/// dispatches the title runs side by side (its tile classes, up to 92 at a
/// time) are not held up by waits of ours. Off: whether the title has ways
/// to wait that do not pass through its lists' methods is not known.
///
/// `VICTORY_AB` (diagnostics builds) can alternate it while the title runs,
/// under two names, each on its own: `VICTORY_INDIRECT_BATCH` between 0 and
/// what the variable says (1 if it says 0 or nothing), and
/// `VICTORY_INDIRECT_BATCH_LATE`, a name for `VICTORY_AB` alone, between 1
/// and 2 while batches are on ([`alternated`]). A batch open when the mode
/// changes is not read on: `State::execute_indirect` drops it when batches
/// are off, and `State::batched` one kept open over dispatches when they end
/// batches again.
fn batches() -> u8 {
    fn asked() -> u8 {
        static ASKED: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        *ASKED.get_or_init(|| batch_mode(std::env::var("VICTORY_INDIRECT_BATCH").ok().as_deref()))
    }
    #[cfg(feature = "diagnostics")]
    {
        static BITS: std::sync::OnceLock<[Option<u32>; 2]> = std::sync::OnceLock::new();
        let [whole, late] =
            *BITS.get_or_init(|| ["VICTORY_INDIRECT_BATCH", "VICTORY_INDIRECT_BATCH_LATE"].map(crate::ab::bit));
        alternated(asked(), whole.map(crate::ab::on), late.map(crate::ab::on))
    }
    #[cfg(not(feature = "diagnostics"))]
    asked()
}

/// What `VICTORY_INDIRECT_BATCH` says ([`batches`]).
fn batch_mode(value: Option<&str>) -> u8 {
    match value {
        Some("0") => 0,
        Some("2") => 2,
        _ => 1,
    }
}

/// [`batches`] under `VICTORY_AB`: `asked` is what the variable says,
/// `whole` whether batches are on now and `late` whether dispatches leave
/// them open, each if `VICTORY_AB` alternates it.
#[cfg(any(feature = "diagnostics", test))]
fn alternated(asked: u8, whole: Option<bool>, late: Option<bool>) -> u8 {
    let mode = match whole {
        Some(false) => 0,
        Some(true) => asked.max(1),
        None => asked,
    };
    match late {
        Some(late) if mode > 0 => 1 + u8::from(late),
        _ => mode,
    }
}

/// Diagnostics, for the frame line: where indirect executions of one record
/// read their clamped arguments ([`reads`]), since it was last said.
#[cfg(feature = "diagnostics")]
static INDIRECT_READS: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// [`INDIRECT_READS`]: executions that read a batch, batches opened,
/// executions that read a batch a dispatch was recorded after
/// (`VICTORY_INDIRECT_BATCH=2`), executions that read a window clamped
/// before, windows clamped ahead, executions clamped alone.
#[cfg(feature = "diagnostics")]
pub(crate) mod reads {
    pub(crate) const BATCH: usize = 0;
    pub(crate) const BATCHES: usize = 1;
    pub(crate) const LATE: usize = 2;
    pub(crate) const WINDOW: usize = 3;
    pub(crate) const WINDOWS: usize = 4;
    pub(crate) const ALONE: usize = 5;
}

/// [`INDIRECT_READS`] since the last call, and what [`batches`] and
/// [`windows`] say now.
#[cfg(feature = "diagnostics")]
pub(crate) fn take_indirect_reads() -> ([u64; 6], u8, bool) {
    (std::array::from_fn(|i| INDIRECT_READS[i].swap(0, Ordering::Relaxed)), batches(), windows())
}

/// The records clamped by the pass opened last ([`batches`]).
struct Batch {
    table: crate::indirect::batch::Table,
    scratch: ID3D12Resource,
    /// Dispatches since, which may have written arguments
    /// (`VICTORY_INDIRECT_BATCH=2`).
    wrote: bool,
    /// Of them, one whose shaders store to buffers and can pick views from
    /// the view heap by index: what it wrote, nobody declared.
    unseen: bool,
    /// Of them, one whose shaders can store through raw addresses
    /// (`crate::memory`): such a write is declared once a list and buffer
    /// (`Memory::small` behind `HostList::first_use`), so a second one in
    /// the list is told to nobody, whatever copy it is in.
    by_address: bool,
    /// The copies the pass reads (0: none), each with how often shaders had
    /// been recorded to write it when the pass was (`Shadow::write_asks`).
    marks: [(u64, u64); crate::indirect::batch::SOURCES],
    /// What the dispatches since were declared to write in this list
    /// ([`Writes`]).
    writes: Writes,
}

/// Ranges of copies that shaders were declared to write (the copy's number,
/// and from where to where in it), as far as they fit: one that does not
/// leaves the copy's count changed, which is all that is read of it.
/// `loose`: the ranges (by bit) that are not a view's own extent but run
/// from an address to the copy's end, as a root view is declared.
#[derive(Clone, Copy, Default)]
struct Writes {
    ranges: [(u64, u64, u64); 8],
    n: usize,
    loose: u8,
}

impl Writes {
    fn add(&mut self, range: (u64, u64, u64), loose: bool) {
        if let Some(i) = self.ranges[..self.n].iter().position(|r| *r == range) {
            // The same bytes as a view's extent too.
            if !loose {
                self.loose &= !(1 << i);
            }
            return;
        }
        if let Some(slot) = self.ranges.get_mut(self.n) {
            *slot = range;
            self.loose = self.loose & !(1 << self.n) | u8::from(loose) << self.n;
            self.n += 1;
        }
    }

    /// Whether one of them is of the copy `id` and holds bytes of
    /// `[from, to)` of it: `Some(true)` if a view's own extent does,
    /// `Some(false)` if only ranges to the copy's end do.
    fn overlap(&self, id: u64, from: u64, to: u64) -> Option<bool> {
        let mut found = None;
        for (i, w) in self.ranges[..self.n].iter().enumerate() {
            if w.0 == id && w.1 < to && from < w.2 {
                if self.loose & 1 << i == 0 {
                    return Some(true);
                }
                found = Some(false);
            }
        }
        found
    }
}

thread_local! {
    /// Whether the shader writes declared on this thread are gathered, and
    /// what was gathered: from the `bind` of a dispatch recorded while a
    /// batch is kept open over dispatches (`VICTORY_INDIRECT_BATCH=2`) to
    /// its [`State::buffers_written`].
    static GATHERING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static GATHERED: std::cell::RefCell<Writes> = const { std::cell::RefCell::new(Writes { ranges: [(0, 0, 0); 8], n: 0, loose: 0 }) };
    /// The write being declared is a root view's: to the copy's end.
    static LOOSE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `declare` declares a root view's write, which runs from its address to
/// the end of its copy whatever the shader stores: gathered as such.
#[inline]
fn to_the_copys_end(declare: impl FnOnce()) {
    if GATHERING.get() {
        LOOSE.set(true);
        declare();
        LOOSE.set(false);
    } else {
        declare();
    }
}

/// Whether dispatches leave batches open now (`VICTORY_INDIRECT_BATCH=2`):
/// only then do copies count the shader writes recorded of them
/// (`Shadow::gpu_writes`), which nothing else asks for.
#[inline]
pub(crate) fn batches_kept_open() -> bool {
    batches() == 2
}

/// Whether [`gather_write`] wants the shader writes declared on this thread
/// (`Shadow::gpu_writes` asks first: one thread-local flag).
#[inline]
pub(crate) fn gathering_writes() -> bool {
    GATHERING.get()
}

/// Shaders being bound on this thread were declared to write `[from, to)`
/// of the copy `id`.
pub(crate) fn gather_write(id: u64, from: u64, to: u64) {
    GATHERED.with_borrow_mut(|writes| writes.add((id, from, to), LOOSE.get()));
}

/// What an execution that reads its record from a batch kept open over
/// dispatches may run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stale {
    /// The record as its arguments hold it, as far as anything is told.
    No,
    /// A dispatch recorded in this list since the batch's pass was declared
    /// to write bytes of the record through a view of that extent: without
    /// a wait of the title's the execution runs the record as it was before
    /// that write. (Declared: whether the shader stored there, and another
    /// value, is not known. A view of a whole buffer is declared whole.)
    Proven,
    /// It may: see [`stale`].
    Possible,
}

/// Whether the record of a copy, read from a batch kept open over
/// dispatches (`VICTORY_INDIRECT_BATCH=2`), may be older than what a shader
/// recorded since the batch's pass wrote.
///
/// `declared`: a dispatch of this list since the pass was declared to write
/// bytes of the record ([`Writes::overlap`]): proven if through a view of
/// that extent, possible if only through a root view, which is declared
/// from its address to the copy's end whatever lies there. Otherwise
/// possible, if `asks`, how often shaders were recorded to write the copy by now, is
/// not `mark`, what it was at the pass (a write elsewhere in the copy, or
/// one another thread's list recorded meanwhile, which cannot land between
/// the pass and the execution: neither is told apart from one that
/// matters); if `unseen`, a dispatch since stores to buffers and can pick
/// views by an index it computes, which nobody declares, whatever copy
/// they are of; or if `by_address`, one since can store through raw
/// addresses, which is declared once a list and buffer (the structure
/// builder's stages too, whatever their code).
fn stale(declared: Option<bool>, mark: u64, asks: u64, unseen: bool, by_address: bool) -> Stale {
    if declared == Some(true) {
        Stale::Proven
    } else if declared.is_some() || mark != asks || unseen || by_address {
        Stale::Possible
    } else {
        Stale::No
    }
}

/// The bytes of one record of `kind` (PC numbering).
fn record_bytes(kind: u32) -> u64 {
    match kind {
        0 => 16,
        1 => 20,
        _ => 12,
    }
}

/// Executions that read their record from a batch kept open over
/// dispatches (`VICTORY_INDIRECT_BATCH=2`) although a shader write to their
/// arguments was recorded since the batch's pass ([`stale`]): the card runs
/// them with the record as it was before that write, unless the title
/// waited in a way [`State::synced`] does not see. Proven ones, dispatches
/// and every other kind (which wait first: never, as it stands); possible
/// ones, likewise; and the batches ended for a proven and for a possible
/// one instead ([`batch_safe`]).
static STALE_READS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// [`STALE_READS`] since it was last asked, for the frame line.
pub(crate) fn take_stale_reads() -> [u64; 6] {
    std::array::from_fn(|i| STALE_READS[i].swap(0, Ordering::Relaxed))
}

/// Counts one of [`STALE_READS`], and says the first proven and the first
/// possible one of the run.
fn note_stale_read(args: &crate::shadow::Shadow, offset: u64, kind: u32, proven: bool, (unseen, by_address): (bool, bool)) {
    const DISPATCH: u32 = 2;
    STALE_READS[if proven { 0 } else { 2 } + usize::from(kind != DISPATCH)].fetch_add(1, Ordering::Relaxed);
    static SAID: [std::sync::atomic::AtomicBool; 2] = [const { std::sync::atomic::AtomicBool::new(false) }; 2];
    if SAID[usize::from(proven)].swap(true, Ordering::Relaxed) {
        return;
    }
    let (start, len) = args.span();
    if proven {
        tracing::warn!(
            copy = args.id(),
            title_address = format_args!("{start:#x}"),
            bytes = len,
            in_place = args.in_place(),
            offset,
            kind,
            "an indirect execution read its record from a batch opened before a dispatch of the same list that was declared to \
             write the record's bytes (VICTORY_INDIRECT_BATCH=2): it runs the record as it was before that write unless the title \
             waited another way; the first proven one of this run, the frame line counts them"
        );
    } else {
        tracing::warn!(
            copy = args.id(),
            title_address = format_args!("{start:#x}"),
            bytes = len,
            in_place = args.in_place(),
            offset,
            kind,
            a_dispatch_that_picks_views = unseen,
            a_dispatch_that_stores_by_address = by_address,
            "an indirect execution read its record from a batch opened before a write that may have been to its arguments \
             (VICTORY_INDIRECT_BATCH=2): possible, not proven: a write elsewhere in the copy or by another thread's list, or a \
             dispatch whose stores nobody declares; the first possible one of this run, the frame line counts them"
        );
    }
}

/// The host copies arguments were read from last: what a batch opens with,
/// as the executions after the first may read theirs from another one.
static ARGUMENT_COPIES: std::sync::Mutex<Vec<std::sync::Weak<crate::shadow::Shadow>>> = std::sync::Mutex::new(Vec::new());

/// [`ARGUMENT_COPIES`] that live, and `first` put in front of them.
fn argument_copies(first: &std::sync::Arc<crate::shadow::Shadow>) -> Vec<std::sync::Arc<crate::shadow::Shadow>> {
    let mut copies = ARGUMENT_COPIES.lock().unwrap_or_else(|e| e.into_inner());
    let live: Vec<_> = copies.iter().filter_map(std::sync::Weak::upgrade).filter(|s| s.id() != first.id()).collect();
    *copies = std::iter::once(first)
        .chain(&live)
        .take(crate::indirect::batch::SOURCES)
        .map(std::sync::Arc::downgrade)
        .collect();
    live
}

/// What one title list has set, and what its host list was last given.
#[derive(Default)]
pub(crate) struct State {
    pipeline: usize,
    /// View heap, sampler heap.
    heaps: [usize; 2],
    graphics: Vec<Root>,
    compute: Vec<Root>,
    vertex: [VertexView; 32],
    index: IndexView,
    /// Bound render target and depth resources, for their host states.
    targets: Vec<usize>,
    depth: usize,
    /// The host state the bound depth view needs ([`depth_state`]).
    depth_state: u32,
    /// Per-plane host states `[depth, stencil]` the bound depth view needs
    /// ([`depth_plane_states`]): each is `DEPTH_READ` or `DEPTH_WRITE` (never
    /// unconditionally `SHADER_RESOURCE`).
    depth_planes: [u32; 2],
    /// Last depth-target state check completed in `prepare_draw` under
    /// `VICTORY_DEPTH_PLANES=1`: `(list_epoch, depth, wanted, keep_superset)`.
    /// When `list.epoch()` is unchanged (no texture state, twin, or barrier
    /// moved on the list) and the bound depth and wanted states match,
    /// `ensure_depth_draw_states` is a no-op and skipped without locking.
    depth_draw_ready: (u64, usize, [u32; 2], [bool; 2]),
    /// `VICTORY_DEPTH_READ_SAMPLED`: the `depth_draw_ready` epoch at which
    /// the bound depth's sampled plane was last seen moved into the
    /// shader-read state by that rule (or still held there since): draws on
    /// it are counted on the 10 s line. `0`: none.
    depth_sampled_moved: u64,
    /// The title's primitive topology (the host's may differ).
    topology: u32,
    /// What the title set that goes straight onto the host list, kept for
    /// the host list that continues this one after a cut ([`State::replay`]):
    /// whether a topology was set, the render target and depth handles, the
    /// viewports, the scissors, the blend factor and the stencil reference.
    topology_set: bool,
    target_handles: Vec<u64>,
    depth_handle: u64,
    targets_set: bool,
    /// The render target views and the depth view the host list has, once
    /// it has any ([`State::set_targets`]): per view the host texture (0:
    /// a null view) and what its descriptor says.
    host_targets: Option<(Vec<TargetKey>, Option<TargetKey>)>,
    viewports: Vec<D3D12_VIEWPORT>,
    scissors: Vec<RECT>,
    blend: Option<[f32; 4]>,
    stencil: Option<u32>,
    depth_bounds: Option<[f32; 2]>,
    /// The indirect records clamped last, if later draws may still read
    /// them ([`windows`]).
    window: Option<Window>,
    /// The records clamped in a batch, if later executions may still read
    /// them ([`batches`]).
    batch: Option<Batch>,
    /// The pipeline bound last reads the table of the view heap's buffers:
    /// its shaders can pick views by an index they compute.
    picks_bound: bool,
    /// The user data bound last, of the last stage that has some (for the
    /// report of a removed device, `crate::host::indirects`).
    #[cfg(feature = "diagnostics")]
    user: Vec<u32>,
    /// The tables the last bind made afresh for a program the stand-in for
    /// the indirect light follows (`crate::ambient`): root parameter, bytes
    /// into the view heap.
    ambient_tables: Vec<(u8, u32)>,
    /// What the host list has: pipeline, root signature, heaps.
    host_pipeline: usize,
    /// Graphics, compute.
    host_roots: [usize; 2],
    host_heaps: [usize; 2],
    host_heaps_set: bool,
    /// Tables made afresh in this list: (table, slot count, contents) → first
    /// dynamic slot.
    fresh_tables: std::collections::HashMap<(u64, u32, u64), FreshTable, std::hash::BuildHasherDefault<crate::host::AddressHash>>,
    /// Heap wrappers and dynamic tables used by this recording.
    descriptors: RecordingDescriptors,
    /// Root SRVs bound as one-view tables in this list: (title heap, title
    /// address; 0 for none) → dynamic slot, and the host copy the slot
    /// shows: later draws of the list bring that one up to date, whatever
    /// copy the address would find by then (`shadow.rs` `tails`).
    root_srv_slots: RootSlots,
    /// Root UAVs bound as one-view tables in this list, likewise.
    root_uav_slots: RootSlots,
    /// This recording, for [`crate::descriptor::host::HostHeap::make_listed`]
    /// (0: it has none yet).
    recording: u64,
}

#[derive(Default)]
pub(crate) struct RecordingDescriptors {
    heaps: Vec<Arc<HostHeap>>,
    // Index in heaps, first slot, count.
    slots: Vec<(usize, u32, u32)>,
}

impl Drop for RecordingDescriptors {
    fn drop(&mut self) {
        for &(heap, first, count) in &self.slots {
            self.heaps[heap].release(first, count);
        }
    }
}

impl RecordingDescriptors {
    fn keep(&mut self, heap: &Arc<HostHeap>) -> usize {
        if let Some(index) = self.heaps.iter().position(|held| Arc::ptr_eq(held, heap)) {
            index
        } else {
            let index = self.heaps.len();
            self.heaps.push(heap.clone());
            index
        }
    }
}

impl State {
    pub(crate) fn reserve_descriptors(&mut self, heap: &Arc<HostHeap>, count: u32) -> Option<u32> {
        let first = heap.dynamic(count)?;
        let owner = self.descriptors.keep(heap);
        self.descriptors.slots.push((owner, first, count));
        Some(first)
    }
}

/// An experiment on the title's scissor rectangles (`VICTORY_SCISSOR_TEST=full`):
/// they are all widened to the whole target. The title's room at
/// the start of the prologue lost its walls in five runs of seven, and in
/// those runs the player's body and the world outside were cut by one
/// rectangle around the window (run 85, frame 2046): one run with this on
/// says whether the walls are drawn and cut away by such a rectangle, or
/// not drawn at all. Off by default: a rectangle the title sets is part of
/// its picture.
fn scissor_test() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_SCISSOR_TEST").as_deref() == Ok("full"))
}

/// An experiment on mesh draws (`VICTORY_MESH_TEST`): 1 for `skip` (none
/// is issued), 2 for `scissor` (each runs its shaders but rasterises one
/// pixel), 0 otherwise. It tells a card hung by a mesh shader from one hung
/// by what the shader's triangles cover.
fn mesh_test() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_MESH_TEST").as_deref() {
        Ok("skip") => 1,
        Ok("scissor") => 2,
        _ => 0,
    })
}

/// `VICTORY_MESH_TEST=keep:<hex digits>[:<hex digits>]`: only the mesh
/// draws whose mesh shader's hash ends in one of the first digits (and
/// whose digit before it is one of the second, if given) are issued: a
/// search for the shaders that stop the card.
fn mesh_kept(pipeline: usize) -> bool {
    static KEEP: std::sync::OnceLock<Option<(String, String)>> = std::sync::OnceLock::new();
    let Some((last, before)) = KEEP.get_or_init(|| {
        let value = std::env::var("VICTORY_MESH_TEST").ok()?;
        let mut parts = value.strip_prefix("keep:")?.split(':');
        Some((parts.next()?.to_owned(), parts.next().unwrap_or("").to_owned()))
    }) else {
        return true;
    };
    let Some(p) = crate::pipeline::host_pipeline(pipeline as This) else {
        return true;
    };
    let Some(at) = p.name.find("mesh ") else {
        return true;
    };
    let hash = p.name[at + 5..].as_bytes();
    if hash.len() < 16 {
        return true;
    }
    last.as_bytes().contains(&hash[15]) && (before.is_empty() || before.as_bytes().contains(&hash[14]))
}

/// Draws recorded on the host GPU since the last frame line.
static DRAWN: AtomicU64 = AtomicU64::new(0);

/// Draws run on the host so far.
pub(crate) fn drawn() -> u64 {
    DRAWN.load(Ordering::Relaxed)
}

/// The draws traced since the last present (diagnostics builds, with
/// debug logging for this module): logged when the frame comes out black.
#[cfg(feature = "diagnostics")]
static FRAME: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

/// The draws traced since the last call.
#[cfg(feature = "diagnostics")]
pub(crate) fn take_frame() -> Vec<String> {
    std::mem::take(&mut *FRAME.lock().unwrap_or_else(|e| e.into_inner()))
}

/// The draws dropped since [`take_dropped`].
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn dropped_now() -> u64 {
    DROPPED.load(Ordering::Relaxed)
}

/// Draws, mesh dispatches and dispatches recorded but not run on the host
/// (no host pipeline) since the last call.
pub(crate) fn take_dropped() -> u64 {
    DROPPED.swap(0, Ordering::Relaxed)
}
/// A root SRV's dynamic slot in a list, and the host copy it shows.
type RootSlot = (u32, Option<std::sync::Arc<crate::shadow::Shadow>>);

/// A list's root views bound as one-view tables ([`State`]): the map, and
/// with `VICTORY_WINDOW_HOLDS=1` the count of its holds on each copy
/// (`crate::shadow::Shadow::root_held`), by the list's state. A list keeps
/// these holds until it is reset: a list sent and not used again holds the
/// window of every root view it bound.
#[derive(Default)]
pub(crate) struct RootSlots {
    map: std::collections::HashMap<(usize, u64), RootSlot>,
    /// 0 open, 1 closed and not sent, 2 sent and not reset.
    phase: u8,
}

impl RootSlots {
    fn get(&self, key: &(usize, u64)) -> Option<&RootSlot> {
        self.map.get(key)
    }

    fn insert(&mut self, key: (usize, u64), slot: RootSlot) {
        if crate::window_holds::on() {
            if let Some(shadow) = &slot.1 {
                shadow.root_held(self.phase, true);
            }
            if let Some((_, Some(before))) = self.map.get(&key) {
                before.root_held(self.phase, false);
            }
        }
        self.map.insert(key, slot);
    }

    /// The list is in state `phase` now: its holds are counted there.
    pub(crate) fn phase(&mut self, phase: u8) {
        if phase == self.phase {
            return;
        }
        if crate::window_holds::on() {
            for shadow in self.map.values().filter_map(|(_, shadow)| shadow.as_ref()) {
                shadow.root_held(self.phase, false);
                shadow.root_held(phase, true);
            }
        }
        self.phase = phase;
    }
}

impl Drop for RootSlots {
    fn drop(&mut self) {
        if !self.map.is_empty() && crate::window_holds::on() {
            for shadow in self.map.values().filter_map(|(_, shadow)| shadow.as_ref()) {
                shadow.root_held(self.phase, false);
            }
        }
    }
}

/// Buffer views of the heap whose slot showed another host buffer than
/// the copy the pass brought up to date for them, since the start
/// (diagnostics; for the memory line). It stays 0 while the pass and the
/// slots agree; with `VICTORY_VIEW_EXTENT=0` it counts the views that were
/// read stale.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_VIEWS_ELSEWHERE: AtomicU64 = AtomicU64::new(0);
/// Passes over the view heap's buffer views for shaders that pick them by
/// index ([`State::heap_buffers`]), and the microseconds they took.
pub(crate) static HEAP_BUFFER_PASSES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_BUFFER_MICROS: AtomicU64 = AtomicU64::new(0);
/// Of the passes, nanoseconds since the last frame line: looking at slots,
/// the spans and refreshes of their copies, the texture side.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_SPLIT: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Passes after which every buffer slot of the heap was looked at again.
const HEAP_ROUND: u64 = 16;

/// Whether the slots looked at again for no write are a part of them at
/// every pass, each slot at every sixteenth (`VICTORY_HEAP_SPREAD=0`: all of
/// them at every sixteenth pass, as before).
///
/// All at once was some 115 ms on a thread that records the frame, every
/// sixteenth frame (72,000 slots; run record-1: 11 ms a pass in the lines
/// without such a pass, 22 in those of ten frames with one). A slot is
/// looked at as often as before.
fn heap_spread() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_SPREAD").is_none_or(|v| v != "0"))
}

/// The host copy and range the buffer view of each of a heap's slots reads
/// ([`State::heap_buffers`]), by slot.
#[derive(Default)]
struct HeapRanges<T>(Vec<Option<(T, u64, u64)>>);

/// Whether the heap buffer pass runs once a frame for each view heap a list
/// binds, not once for all of them, and a list holds each heap's table of
/// strides by its own key (`VICTORY_SWEEP_PER_HEAP=1`, from codec-d/cool_fox
/// c64fc9b4; off by default).
fn sweep_per_heap() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SWEEP_PER_HEAP").is_some_and(|v| v == "1"))
}

/// What the heap buffer pass keeps of a view heap, on the heap
/// ([`crate::descriptor::host::HostHeap`]), so that a heap made where one was
/// let go starts afresh (codec-d/cool_fox c64fc9b4).
pub(crate) struct BufferSweep {
    passes: u64,
    ranges: HeapRanges<std::sync::Arc<crate::shadow::Shadow>>,
    // Last refresh frame and covered interval for throttled, unwatched copies.
    unwatched: std::collections::HashMap<u64, (u64, u64, u64)>,
    /// With `VICTORY_PASS_SHOWN_ONLY`: the slots no copy is kept for, each
    /// with the buffer it showed then and the record it was made from
    /// ([`pass_keeps`], [`still_elsewhere`]).
    elsewhere: std::collections::HashMap<u32, (usize, u64)>,
}

/// Whether the pass over a heap's buffer views keeps no copy for a slot that
/// shows another buffer than that copy's (`VICTORY_PASS_SHOWN_ONLY=1`; off
/// by default, and one of those `VICTORY_AB` alternates).
///
/// The pass keeps, for each slot, the copy its view's range finds, and
/// brings it up to date every frame. Where the slot shows another buffer
/// (the two lookups differ: [`crate::descriptor::host::buffer_copy`]), no
/// shader reads that copy through the slot, and when it is a window nothing
/// else holds, the pass alone keeps it: its hold, and its lookup every
/// sixteenth pass, which is an asking and makes the window again. With the
/// switch the pass keeps no copy for such a slot and does not look it up
/// again while the slot shows what it showed and the title has not written
/// it; a window nothing else holds is then the sweep's, by its own rule.
pub(crate) fn pass_shown_only() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_PASS_SHOWN_ONLY") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PASS_SHOWN_ONLY").is_some_and(|v| v == "1"))
}

/// Whether the pass keeps the copy it found for a slot
/// ([`pass_shown_only`]): not a window with one buffer, only ever asked for
/// with a length (`plain`), that the slot does not show, `shown` being
/// another buffer than `own`. A slot that shows nothing yet is made later,
/// of this copy; an unordered view's copy is where writes through the slot
/// are looked for.
///
/// Asked for without a length, a lookup names the longest tail alive that
/// holds the address (`crate::shadow`), which is another one when that one
/// goes: the choice made here stays until the slot shows another buffer or
/// is written, so it is made only where the lookup names the same window
/// each time (by the grid, for an ask with a length; with
/// `VICTORY_VIEW_EXTENT=0` too, the lookup then being by the view's range).
fn pass_keeps(shown: Option<usize>, own: usize, plain: bool, unordered: bool) -> bool {
    !plain || unordered || shown.is_none_or(|shown| shown == own)
}

/// Whether a slot no copy is kept for is still as it was when that was
/// chosen: it shows the buffer it showed and is made from the record it was
/// made from (`remembered`; `now`: what it shows and is made from). If not
/// (a record stored raw is found by the mirror in the pass itself, which
/// makes the slot anew, of another buffer or of the same one), it is looked
/// at as any slot, in the same pass.
fn still_elsewhere(remembered: (usize, u64), now: (Option<usize>, u64)) -> bool {
    now == (Some(remembered.0), remembered.1)
}

/// The phase of `VICTORY_PASS_SHOWN_ONLY` under way: one more each time a
/// heap's pass finds the switch off with slots it kept no copy for
/// (`VICTORY_AB`). A window is marked with it (`Shadow::pass_unkept`).
static PASS_PHASE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(1);

pub(crate) fn pass_phase() -> u32 {
    PASS_PHASE.load(Ordering::Relaxed)
}

/// Since the start, with `VICTORY_PASS_SHOWN_ONLY`: slots a copy was not
/// kept for, the windows first not kept so and their bytes, lookups not
/// done for such slots, and such slots that showed another buffer again
/// (looked at anew). For the memory accounts line.
pub(crate) static PASS_SHOWN_ONLY: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

impl BufferSweep {
    /// Passes over the heap since it was made.
    pub(crate) fn passes(&self) -> u64 {
        self.passes
    }

    /// The copy the pass keeps for title slot `slot`, as an address (for
    /// `crate::window_holds`: compared, never read).
    pub(crate) fn kept_copy(&self, slot: u32) -> Option<usize> {
        self.ranges.0.get(slot as usize)?.as_ref().map(|(shadow, _, _)| std::sync::Arc::as_ptr(shadow) as usize)
    }
}

impl Default for BufferSweep {
    fn default() -> Self {
        Self { passes: 0, ranges: HeapRanges(Vec::new()), unwatched: Default::default(), elsewhere: Default::default() }
    }
}

impl<T> HeapRanges<T> {
    fn set(&mut self, slot: u32, range: Option<(T, u64, u64)>) {
        let slot = slot as usize;
        if range.is_none() && slot >= self.0.len() {
            return;
        }
        if slot >= self.0.len() {
            self.0.resize_with(slot + 1, || None);
        }
        self.0[slot] = range;
    }

    /// Forgets the slots of one of `parts` parts
    /// (`HostHeap::buffer_slots_of`).
    fn forget_part(&mut self, part: u32, parts: u32) {
        self.0.iter_mut().skip(part as usize).step_by(parts as usize).for_each(|r| *r = None);
    }

    fn ranges(&self) -> impl Iterator<Item = &(T, u64, u64)> {
        self.0.iter().flatten()
    }
}

#[cfg(test)]
mod heap_range_tests {
    use super::{HEAP_ROUND, HeapRanges};

    /// `VICTORY_PASS_SHOWN_ONLY`: only a window with one buffer, read
    /// through a slot that shows another buffer, is not kept.
    #[test]
    fn the_pass_keeps_what_its_slot_shows_or_may_come_to_show() {
        use super::pass_keeps;
        let (own, other) = (0x1000, 0x2000);
        assert!(pass_keeps(Some(own), own, true, false), "the slot shows it");
        assert!(pass_keeps(None, own, true, false), "the slot is made later, of this copy");
        assert!(!pass_keeps(Some(other), own, true, false), "the slot shows another buffer");
        assert!(pass_keeps(Some(other), own, true, true), "writes through an unordered view are looked for in it");
        assert!(pass_keeps(Some(other), own, false, false), "a buffer's copy, one with a side on the card or in place, or a tail");
    }

    /// A slot no copy is kept for is looked at as any other, in the same
    /// pass, once it shows another buffer than it did or none.
    #[test]
    fn a_slot_no_copy_is_kept_for_is_looked_at_anew_when_it_shows_another_buffer() {
        use super::still_elsewhere;
        assert!(still_elsewhere((0x2000, 7), (Some(0x2000), 7)));
        assert!(!still_elsewhere((0x2000, 7), (Some(0x3000), 7)), "made anew by the mirror, of another buffer");
        assert!(!still_elsewhere((0x2000, 7), (Some(0x2000), 8)), "made anew from another record that shows the same buffer");
        assert!(!still_elsewhere((0x2000, 7), (None, 0)), "made null");
    }

    /// Round by round every slot is looked at again once, whatever was
    /// written between, and what a slot holds is what was found last.
    #[test]
    fn every_slot_is_looked_at_again_in_a_round() {
        const SLOTS: u32 = 1000;
        let mut ranges = HeapRanges(Vec::new());
        ranges.set(7, None);
        assert_eq!(ranges.ranges().count(), 0);
        for slot in (0..SLOTS).step_by(3) {
            ranges.set(slot, Some(((), 0, 1)));
        }
        let parts = HEAP_ROUND as u32;
        for pass in 1..=HEAP_ROUND {
            let part = (pass % HEAP_ROUND) as u32;
            ranges.forget_part(part, parts);
            for slot in (0..SLOTS).step_by(3).filter(|slot| slot % parts == part) {
                assert!(ranges.0[slot as usize].is_none(), "slot {slot} not forgotten");
                ranges.set(slot, Some(((), pass, pass)));
            }
            assert_eq!(ranges.ranges().count(), SLOTS.div_ceil(3) as usize);
        }
        assert!(ranges.ranges().all(|r| r.1 != 0), "a slot not looked at in a round");
        ranges.set(3, None);
        assert_eq!(ranges.ranges().count(), SLOTS.div_ceil(3) as usize - 1);
    }

    /// The spans of 4,400 copies from the ranges of 72,000 slots, as a pass
    /// makes them, by slot and from the table they were in. Run with
    /// `--ignored --nocapture`.
    #[test]
    #[ignore]
    fn spans_of_a_pass() {
        use std::collections::HashMap;
        use std::sync::Arc;
        let copies: Vec<Arc<u64>> = (0..4400).map(Arc::new).collect();
        let (mut table, mut slots) = (HashMap::new(), HeapRanges(Vec::new()));
        for slot in 0..72_000u32 {
            let copy = &copies[slot as usize * 7919 % 4400];
            table.insert(slot, (copy.clone(), u64::from(slot), u64::from(slot) + 64));
            slots.set(slot, Some((copy.clone(), u64::from(slot), u64::from(slot) + 64)));
        }
        fn join<S: std::hash::BuildHasher + Default>(ranges: &mut dyn Iterator<Item = &(Arc<u64>, u64, u64)>) -> usize {
            let mut spans: HashMap<usize, (Arc<u64>, u64, u64), S> = HashMap::default();
            for (copy, from, to) in ranges {
                let span = spans.entry(Arc::as_ptr(copy) as usize).or_insert_with(|| (copy.clone(), *from, *to));
                span.1 = span.1.min(*from);
                span.2 = span.2.max(*to);
            }
            spans.len()
        }
        let best = |f: &mut dyn FnMut() -> usize| {
            (0..30)
                .map(|_| {
                    let t = std::time::Instant::now();
                    assert_eq!(f(), 4400);
                    t.elapsed().as_secs_f64() * 1e3
                })
                .fold(f64::MAX, f64::min)
        };
        println!(
            "{:.2} ms from the table, {:.2} ms by slot",
            best(&mut || join::<std::hash::RandomState>(&mut table.values())),
            best(&mut || join::<std::hash::BuildHasherDefault<crate::host::AddressHash>>(&mut slots.ranges())),
        );
    }
}

/// Textures brought up to date for shaders that pick them by index
/// ([`State::heap_textures`]), the bytes of their memory, and the slots
/// still waiting.
pub(crate) static HEAP_TEXTURES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_TEXTURE_BYTES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_TEXTURES_WAITING: AtomicU64 = AtomicU64::new(0);
/// Passes that made no texture because the card had no room
/// (`crate::resource::room`), for the memory line.
pub(crate) static HEAP_TEXTURES_FULL: AtomicU64 = AtomicU64::new(0);

/// The passes that make textures picked by index ready
/// ([`State::heap_textures`]), bakes apart, since the line before: those run
/// early in a frame and their microseconds, those of the pass over the
/// heap's views and theirs, the longest of either; then, with
/// `VICTORY_TEXTURE_PASS_MS`: passes that put something off, and passes
/// left without a limit as the list of due slots was full.
pub(crate) static PASS_TIMES: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// The same passes since the start: their number, their microseconds, the
/// most the passes of one frame took together; then, with
/// `VICTORY_TEXTURE_PASS_MS`: times a slot was put off a frame, slots
/// taken by the bound and not inside the frame's time, the most slots put
/// off at once, and the longest a slot was put off, in frames and in
/// milliseconds.
pub(crate) static PASS_EVER: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// What the frame's time has put off as the last pass ended: slots, and
/// the oldest of them in frames and in milliseconds.
pub(crate) static PUT_OFF_NOW: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The due slots a pass takes at most, and at which no frame's time ends
/// it ([`pass_span`]).
const DUE_AT_MOST: usize = 4096;

/// The milliseconds of a frame under `VICTORY_AB` naming
/// `VICTORY_TEXTURE_PASS_MS` with no value set.
#[cfg(feature = "diagnostics")]
const PASS_MS: u64 = 10;

/// The bound of what the frame's time puts off: a slot put off this many
/// frames, or this many milliseconds, whichever comes first, is taken by
/// the next pass whatever the time. Four frames: the slow frames of the
/// travel are single ones among frames with time to spare (112 of 1,200 in
/// session 5 of 2026-12-02, the pass at 19.9 ms in them and 5.8 in the
/// others), so three frames more take a burst; and it is the wait a look
/// at an uploaded texture has anyway before its first ([`RECHECK_FRAMES`]).
/// 100 ms: so that the frames do not count for more at a low frame rate.
const PUT_OFF_FRAMES: u64 = 4;
const PUT_OFF_MS: u64 = 100;

/// The milliseconds of a frame the passes that make textures picked by
/// index ready may take together (`VICTORY_TEXTURE_PASS_MS=<ms>`; 0, the
/// default: 250 ms a pass, 750 with 1,024 slots due, as before).
///
/// The passes run on a thread that records a list of the frame, the first
/// that draws (12 ms at most) and the first whose shader picks by index.
/// While the owner travelled, the second took 15 to 25 ms a frame for
/// seconds on end where it takes 4 to 6 at a stand (sitting of 2026-12-02,
/// session 3, 17:57:05 to 17:57:21), and the frames over 1.8 times the
/// median had 19.9 ms of the pass over the heap's views against 5.8 in the
/// others (session 5, presents 4802 to 6001).
///
/// What the time puts off ([`PutOff`]): textures no slot shows yet, and
/// looks at textures uploaded whole; each for [`PUT_OFF_FRAMES`] frames or
/// [`PUT_OFF_MS`] ms at most. Never put off: a texture a slot shows with
/// less than it should have ([`Turn::Shown`]). Within the time those come
/// first, then the textures not shown yet, then the looks.
///
/// Not ended by it: a pass before a bake, and one that finds its list of
/// due slots full ([`DUE_AT_MOST`]: a scene's first frames, where surfaces
/// without textures matter more than the frame's time).
///
/// May change while the title runs (`VICTORY_AB`, diagnostics builds: the
/// value set, or 10 ms, against none).
pub(crate) fn pass_ms() -> u64 {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let ms = *MS.get_or_init(|| {
        std::env::var("VICTORY_TEXTURE_PASS_MS").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0)
    });
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_TEXTURE_PASS_MS") {
        return match (on, ms) {
            (false, _) => 0,
            (true, 0) => PASS_MS,
            (true, ms) => ms,
        };
    }
    ms
}

/// What a pass may take of a frame that allows `ms` milliseconds (0: no
/// limit) to its passes, of which `took` are spent, with `due` slots to
/// take; counted from where the pass was entered. `None`: no limit (none
/// asked, a bake, or a full list of due slots).
fn pass_span(ms: u64, took: std::time::Duration, due: usize, bake: bool) -> Option<std::time::Duration> {
    if ms == 0 || bake || due >= DUE_AT_MOST {
        return None;
    }
    Some(std::time::Duration::from_millis(ms).saturating_sub(took))
}

/// The turn of a due slot in a pass with a frame's time
/// (`VICTORY_TEXTURE_PASS_MS`), first to last.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Turn {
    /// A slot shows the texture with less than it should have: uploaded in
    /// part with more of its memory there now, or shown by an earlier view
    /// of fewer levels. Never put off.
    Shown,
    /// No slot shows it yet.
    Fresh,
    /// Uploaded whole: a look whether its memory changed since.
    Look,
}

/// The turn of a due slot: `mapped`, uploaded in part; `checked`, uploaded
/// whole and due for a look; `shows_this`, its host slot is made from the
/// record the slot holds now; `shows_other`, from an earlier view of the
/// same texture. A slot that shows the texture already is [`Turn::Shown`]
/// also when more of its memory came or room returned since
/// (`TextureQueue::changed` forgets that it was uploaded in part).
fn turn_of(mapped: bool, checked: bool, shows_this: bool, shows_other: bool) -> Turn {
    if mapped {
        Turn::Shown
    } else if checked {
        Turn::Look
    } else if shows_this || shows_other {
        Turn::Shown
    } else {
        Turn::Fresh
    }
}

/// A slot of a heap: the heap's id (`HostHeap::id`) and the slot.
type HeapSlot = (u64, u32);

/// The slots the frame's time put off (`VICTORY_TEXTURE_PASS_MS`), of
/// every heap, each with the write it was last due for, and the frame and
/// the millisecond it was first put off at: kept over writes and notices
/// of changed memory until a pass takes it.
#[derive(Default)]
struct PutOff {
    since: std::collections::HashMap<HeapSlot, (u64, u64, u64)>,
    /// Since the start: times a slot was put off, slots taken by the
    /// bound, the most put off at once, the longest a slot was put off in
    /// frames and in milliseconds.
    ever: [u64; 5],
}

/// [`PutOff`] of all heaps.
static PUT_OFF: std::sync::LazyLock<std::sync::Mutex<PutOff>> = std::sync::LazyLock::new(Default::default);

/// Whether anything may be put off now ([`PUT_OFF_NOW`] as the last pass
/// left it): without, a pass with no limit does not look at [`PUT_OFF`].
fn put_off_pending() -> bool {
    PUT_OFF_NOW[0].load(Ordering::Relaxed) != 0
}

/// A host heap goes: what it had put off goes with it, and the backlog is
/// said anew at once.
pub(crate) fn put_off_heap_gone(heap: u64) {
    if put_off_pending() {
        let mut waiting = PUT_OFF.lock().unwrap_or_else(|e| e.into_inner());
        waiting.since.retain(|&(h, _), _| h != heap);
        say_put_off(&waiting, crate::frame::current(), crate::host::now_ms());
    }
}

/// [`PUT_OFF_NOW`] and the figures of [`PASS_EVER`] kept by [`PutOff`], as
/// `waiting` has them now.
fn say_put_off(waiting: &PutOff, frame: u64, now: u64) {
    for (stored, value) in PUT_OFF_NOW.iter().zip(waiting.waiting(frame, now)) {
        stored.store(value, Ordering::Relaxed);
    }
    for (stored, ever) in PASS_EVER[3..].iter().zip(waiting.ever) {
        stored.store(ever, Ordering::Relaxed);
    }
}

impl PutOff {
    /// Forgets the slots of `heap` that are not due any more (taken out,
    /// or not due again yet). A slot due for another write, or noticed
    /// changed, keeps the time it was first put off at. `complete`: `due`
    /// is every slot of the heap due now; a list cut at its most (a full
    /// queue) forgets nothing, as a slot outside it may still be due.
    fn keep(&mut self, heap: u64, due: &[(u32, u64)], complete: bool) {
        if self.since.is_empty() || !complete {
            return;
        }
        let due: std::collections::HashSet<u32> = due.iter().map(|d| d.0).collect();
        self.since.retain(|&(h, index), _| h != heap || due.contains(&index));
    }

    /// Whether the slot was put off as long as the bound allows.
    fn must(&self, slot: HeapSlot, frame: u64, now: u64) -> bool {
        self.since.get(&slot).is_some_and(|&(_, f, ms)| past(f, ms, frame, now))
    }

    /// The pass's order of `heap`'s due slots in their turns: those put
    /// off past the bound first, the oldest first, ahead of every turn;
    /// then the turns. Inside each, the order as given.
    fn order(&self, heap: u64, slots: Vec<(Turn, (u32, u64))>, frame: u64, now: u64) -> Vec<(Turn, (u32, u64))> {
        let mut keyed: Vec<((bool, u64, u64, Turn), (Turn, (u32, u64)))> = slots
            .into_iter()
            .map(|slot| {
                let over = self.since.get(&(heap, slot.1.0)).filter(|&&(_, f, ms)| past(f, ms, frame, now));
                let key = match over {
                    Some(&(_, f, ms)) => (false, f, ms, slot.0),
                    None => (true, 0, 0, slot.0),
                };
                (key, slot)
            })
            .collect();
        keyed.sort_by_key(|&(key, _)| key);
        keyed.into_iter().map(|(_, slot)| slot).collect()
    }

    /// Whether the pass takes `heap`'s slot now. `limit`: its turn and
    /// whether the pass is over its frame's time; `None`, a pass with no
    /// limit, which takes it. One it does not take is put off, and noted.
    /// One it takes stays noted, with the time it was first put off at,
    /// until [`PutOff::taken`]: a pass that then finds no room for it
    /// (the card or its staging refused) leaves it due and first in order.
    fn takes(&mut self, heap: u64, (index, write): (u32, u64), limit: Option<(Turn, bool)>, frame: u64, now: u64) -> bool {
        let slot = (heap, index);
        if let Some((turn, true)) = limit
            && turn != Turn::Shown
        {
            if !self.must(slot, frame, now) {
                self.since.entry(slot).or_insert((write, frame, now)).0 = write;
                self.ever[0] += 1;
                self.ever[2] = self.ever[2].max(self.since.len() as u64);
                return false;
            }
            self.ever[1] += 1;
        }
        true
    }

    /// The pass is done with `heap`'s slot (uploaded, or found with nothing
    /// to upload and made due later): no longer put off.
    fn taken(&mut self, heap: u64, index: u32, frame: u64, now: u64) {
        if let Some((_, f, ms)) = self.since.remove(&(heap, index)) {
            self.ever[3] = self.ever[3].max(frame.saturating_sub(f));
            self.ever[4] = self.ever[4].max(now.saturating_sub(ms));
        }
    }

    /// The slots put off now, and the oldest of them in frames and in
    /// milliseconds.
    fn waiting(&self, frame: u64, now: u64) -> [u64; 3] {
        let frames = self.since.values().map(|s| frame.saturating_sub(s.1)).max().unwrap_or(0);
        let ms = self.since.values().map(|s| now.saturating_sub(s.2)).max().unwrap_or(0);
        [self.since.len() as u64, frames, ms]
    }
}

/// Whether a slot first put off at frame `f`, millisecond `ms`, is past the
/// bound at `frame`, `now`.
fn past(f: u64, ms: u64, frame: u64, now: u64) -> bool {
    frame.saturating_sub(f) >= PUT_OFF_FRAMES || now.saturating_sub(ms) >= PUT_OFF_MS
}
/// Frames after a whole upload of a texture picked by index at which its
/// memory is looked at again, each counted from the look before.
const RECHECK_FRAMES: [u64; 5] = [4, 12, 40, 120, 400];

/// Looks at uploaded textures picked by index that found the memory as it
/// was, and that found it changed (uploaded again), since the start.
pub(crate) static HEAP_TEXTURES_RECHECKED: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

#[derive(Clone, Copy, Default)]
struct RecheckMetrics {
    fingerprints: u64,
    requested_sample_bytes: u64,
    fingerprint_wall_ns: u64,
    changed_already_current: u64,
    changed_staged: u64,
    changed_staged_bytes: u64,
    changed_ahead: u64,
    changed_tabled: u64,
}

impl RecheckMetrics {
    fn fingerprint(&mut self, len: u64, wall: std::time::Duration) {
        self.fingerprints += 1;
        // `texture::fingerprint` requests all bytes up to 48 KiB, or three
        // 16 KiB samples. Unmapped bytes within those ranges count as zeros.
        self.requested_sample_bytes += len.min(48 << 10);
        self.fingerprint_wall_ns += wall.as_nanos() as u64;
    }

    fn record(self) {
        if self.fingerprints == 0 {
            return;
        }
        let mut total = RECHECK_METRICS.lock().unwrap_or_else(|e| e.into_inner());
        let total = total.get_or_insert_with(Self::default);
        total.fingerprints += self.fingerprints;
        total.requested_sample_bytes += self.requested_sample_bytes;
        total.fingerprint_wall_ns += self.fingerprint_wall_ns;
        total.changed_already_current += self.changed_already_current;
        total.changed_staged += self.changed_staged;
        total.changed_staged_bytes += self.changed_staged_bytes;
        total.changed_ahead += self.changed_ahead;
        total.changed_tabled += self.changed_tabled;
    }
}

static RECHECK_METRICS: std::sync::Mutex<Option<RecheckMetrics>> = std::sync::Mutex::new(None);

fn recheck_metrics_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_RECHECK_METRICS").is_some_and(|v| v == "1"))
}

/// Looks of textures picked by index kept on after [`RECHECK_FRAMES`] ran
/// out because the title shows their pages at other addresses too
/// ([`recheck_aliased`]), since the start.
pub(crate) static HEAP_TEXTURES_ALIASED_KEPT: AtomicU64 = AtomicU64::new(0);

/// Frames between looks at a texture picked by index whose pages the title
/// shows at other addresses too, once [`RECHECK_FRAMES`] has run out
/// (`VICTORY_RECHECK_ALIASED=<frames>`; `0`, the default: done, as before).
/// Off by default: nearly every texture picked by index is shown elsewhere,
/// and at 120 the run of 2026-11-28 22:30 made 656,073 looks in 2.5 minutes
/// (42 found a change) and fell to 13 frames a second.
/// A write through another address is told there alone unless the writer
/// tells them all (`watch::tell_elsewhere`); title CPU stores never are. In
/// the run of 2026-11-28 21:54 such textures were found changed up to 131
/// frames after their upload, and a done slot kept stale blocks for good.
fn recheck_aliased() -> u64 {
    static FRAMES: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let frames = *FRAMES.get_or_init(|| {
        std::env::var("VICTORY_RECHECK_ALIASED").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0)
    });
    // Named in `VICTORY_AB` (diagnostics builds): off in the phases it is off
    // (the run of 2026-11-30 18:41: 155 textures found changed after their
    // upload, 116 of them shown elsewhere, the rest never looked at again).
    #[cfg(feature = "diagnostics")]
    if crate::ab::pick("VICTORY_RECHECK_ALIASED") == Some(false) {
        return 0;
    }
    frames
}

/// Writes a snapshot of the placed texture slots without scheduling uploads.
#[cfg(feature = "diagnostics")]
fn texture_inventory(
    host: &crate::descriptor::host::HostHeap,
    heap: &crate::descriptor::Heap,
    dir: &std::path::Path,
    frame: u64,
) {
    let began = std::time::Instant::now();
    let slots = host.placed_slots();
    let mut lines = Vec::with_capacity(slots.len() + 1);
    lines.push("heap,slot,start,end,bytes,mapped,full_print,sampled_print,queued,view".to_string());
    for &(slot, start, end, queued) in &slots {
        let len = end.saturating_sub(start);
        let mapped = crate::texture::mapped_bytes(start as *const u8, len as usize);
        let (full, sampled) = if mapped > 0 {
            (crate::texture::full_print(start, len), crate::texture::fingerprint(start, len))
        } else {
            (0, 0)
        };
        let view = heap.handle(slot)
            .and_then(crate::descriptor::view)
            .map(|v| match v {
                View::Placed(_, _, desc) => desc.iter().map(|w| format!("{w:08x}")).collect::<Vec<_>>().join(" "),
                _ => String::from("not placed"),
            })
            .unwrap_or_default();
        lines.push(format!("{},{slot},{start:#x},{end:#x},{len},{mapped},{full:016x},{sampled:016x},{queued},{view}", host.id));
    }
    let file = dir.join(format!("textures-{}-{frame}.csv", host.id));
    let written = std::fs::write(&file, lines.join("\n")).is_ok();
    tracing::warn!(
        frame, heap = host.id, slots = slots.len(), written, file = %file.display(),
        ms = began.elapsed().as_millis() as u64,
        "texture capture: placed SRV inventory, no refresh requested"
    );
}

/// Since the start: textures picked by index found changed after their
/// upload, by the look that found it (0-4: after 4, 12, 40, 120 and 400
/// frames), and of them those whose pages are shown at other addresses (5).
pub(crate) static HEAP_TEXTURES_CHANGED_AT: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Every 10 s, a line of the looks at textures picked by index and of the
/// writes told to other addresses of their pages.
fn say_rechecks(
    #[cfg_attr(not(feature = "diagnostics"), allow(unused_variables))] host: &crate::descriptor::host::HostHeap,
    #[cfg_attr(not(feature = "diagnostics"), allow(unused_variables))] heap: &crate::descriptor::Heap,
) {
    // (A step of the census of slots made from another record each pass,
    // at most 50 us: a heap of a million slots in some seconds.)
    #[cfg(feature = "diagnostics")]
    host.stale_census_step(|index| heap.handle(index));
    static LAST: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    let last = LAST.load(Ordering::Relaxed);
    if now.saturating_sub(last) < 10_000 || LAST.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    tracing::info!(
        unchanged = HEAP_TEXTURES_RECHECKED[0].load(Ordering::Relaxed),
        changed = HEAP_TEXTURES_RECHECKED[1].load(Ordering::Relaxed),
        aliased_kept = HEAP_TEXTURES_ALIASED_KEPT.load(Ordering::Relaxed),
        alias_told = crate::watch::ALIAS_TOLD.load(Ordering::Relaxed),
        changed_at_looks = ?HEAP_TEXTURES_CHANGED_AT[..5].iter().map(|n| n.load(Ordering::Relaxed)).collect::<Vec<_>>(),
        changed_shown_elsewhere = HEAP_TEXTURES_CHANGED_AT[5].load(Ordering::Relaxed),
        placed_over_written = ?crate::texture::PLACED_OVER_WRITTEN.iter().map(|n| n.load(Ordering::Relaxed)).collect::<Vec<_>>(),
        same_views_published = SAME_VIEWS_PUBLISHED.load(Ordering::Relaxed),
        "textures picked by index since the start: looks that found them as uploaded and changed, looks kept on for pages shown elsewhere (VICTORY_RECHECK_ALIASED), writes told to the other addresses of their pages, slots made at once from another view of the texture they showed (VICTORY_SAME_VIEW_PUBLISH); the changed ones by the look that found them (after 4, 12, 40, 120 and 400 frames) and those whose pages are shown elsewhere; placed textures made over memory the host writes (at a host-written texture's start but unlike it, inside one, block-compressed over one, over a buffer the view heap shows unordered views of or shaders wrote)"
    );
    tracing::info!(
        looks = LOOK_ENDS[0].load(Ordering::Relaxed),
        host_written_object = LOOK_ENDS[1].load(Ordering::Relaxed),
        copy_not_title_filled = LOOK_ENDS[2].load(Ordering::Relaxed),
        no_texture = LOOK_ENDS[3].load(Ordering::Relaxed),
        writes_not_queued = crate::descriptor::host::HOST_WRITTEN_UNQUEUED.load(Ordering::Relaxed),
        unqueued = u8::from(crate::descriptor::host::host_written_unqueued()),
        "textures picked by index since the start: the pass's looks, those that ended done with nothing to bring up to date (a view of a texture object the host writes, a texture whose host copy the title does not fill, no texture resolved), and slot writes of host-written texture objects not queued (VICTORY_TEXTURE_HOST_WRITTEN_UNQUEUED)"
    );
    // Slots read by index alone are made only by this pass: one whose record
    // changed and that the pass left made from another stays so.
    #[cfg(feature = "diagnostics")]
    {
        let [differ, stale, same_texture, unqueued, longest_ms, round_us, sweep_us] = host.stale_census();
        tracing::info!(
            differ,
            stale,
            same_texture,
            unqueued,
            longest_ms,
            round_us,
            sweep_us,
            "texture slots made from another record than they hold, at the last whole round of the census: now, for 10 s or more, of those a view of the texture they show (another level), and neither queued nor a table's lately; the longest; the round's time in all and its longest step (one a pass)"
        );
    }
    if recheck_metrics_on() {
        let metrics = *RECHECK_METRICS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(metrics) = metrics {
            tracing::info!(
                fingerprints = metrics.fingerprints,
                requested_sample_bytes = metrics.requested_sample_bytes,
                fingerprint_wall_ns = metrics.fingerprint_wall_ns,
                unchanged = HEAP_TEXTURES_RECHECKED[0].load(Ordering::Relaxed),
                changed = HEAP_TEXTURES_RECHECKED[1].load(Ordering::Relaxed),
                changed_already_current = metrics.changed_already_current,
                changed_staged = metrics.changed_staged,
                changed_staged_bytes = metrics.changed_staged_bytes,
                changed_ahead = metrics.changed_ahead,
                changed_tabled = metrics.changed_tabled,
                "texture recheck verification since start (VICTORY_TEXTURE_RECHECK_METRICS)"
            );
        }
    }
}

/// Whether the host copy of the placed texture the record at `handle` views
/// holds every level that view shows (`resource::covers_level`). Looked up
/// without a side effect (`resource::placed_seen`): resolving the view as a
/// use does (`descriptor::host::placed_texture` asks `resource::want_level`,
/// which takes a copy that lacks the view's first level, so that the next
/// use makes the larger one: on a full card, what this check holds back).
/// None found: not covered, held back.
fn same_view_covered(handle: u64) -> bool {
    let Some(View::Placed(false, resource, desc)) = crate::descriptor::view(handle) else {
        return false;
    };
    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
    crate::resource::placed_seen(address, &resource)
        .is_some_and(|this| crate::resource::covers_level(this, crate::resource::first_mip(&desc)))
}

/// Slots the texture pass made at once from another view of the texture
/// they showed, where nothing was to be uploaded (`same_view_publish`),
/// since the start.
pub(crate) static SAME_VIEWS_PUBLISHED: AtomicU64 = AtomicU64::new(0);

/// Uploads of textures already on the card made while it had no room for
/// new ones, since the start.
pub(crate) static HEAP_TEXTURES_REUPLOADED_FULL: AtomicU64 = AtomicU64::new(0);

/// Whether a pass over the textures picked by index on a full card holds
/// back the slots that need a new host copy (`VICTORY_FULL_CARD_PASS=0`:
/// no, as before: they stay due, each pass looks at the same ones again
/// and stops at the 257th). Held back, such a slot is looked at again
/// after about four seconds or as soon as the card has room, and the pass
/// goes on to the slots behind it: the ones whose host copy exists and
/// only wants bringing up to date, and the ones whose memory went (letting
/// their host copies go is what makes room). What is uploaded while the
/// card has room is the same either way.
fn full_card_pass() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_FULL_CARD_PASS").is_none_or(|v| v != "0"))
}

/// Whether the texture pass publishes a slot rewritten with another view of
/// the texture it shows (another first level or level count, read by index
/// alone) where it used to leave it on the old view: at once for a texture
/// the host renders to or writes, or that cannot be resolved (it marked the
/// slot done and nothing made it again until the title wrote the record
/// once more), and by the upload into its host copy while the card has no
/// room (held back until the card had room). Neither makes a host texture.
/// `VICTORY_SAME_VIEW_PUBLISH=0`: as before.
///
/// May change while the title runs (`VICTORY_AB`): each slot is decided on
/// its own at its pass. A slot left on its old view in a phase without it
/// stays so until the title writes its record again, as before, so what is
/// seen in a phase with it may still be the phase before's.
fn same_view_publish() -> bool {
    crate::toggled!("VICTORY_SAME_VIEW_PUBLISH")
}

/// Whether a texture that has its host copy is still brought up to date
/// while the card has no room for new ones (`VICTORY_REUPLOAD_WHEN_FULL=0`:
/// no).
fn reupload_when_full() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REUPLOAD_WHEN_FULL").is_none_or(|v| v != "0"))
}

/// Whether textures picked by index are looked at again after their upload
/// (`VICTORY_HEAP_RECHECK=0`: no).
fn heap_recheck() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_RECHECK").is_none_or(|v| v != "0"))
}
/// Times a placed texture's slot was passed over because its memory is not
/// mapped.
pub(crate) static HEAP_TEXTURES_SAME: AtomicU64 = AtomicU64::new(0);
/// Looks of the texture pass since the start, and those that ended marked
/// done with nothing uploaded and nothing else counted: a view of a texture
/// object the host writes, a resolved texture whose host copy the title
/// does not fill, no texture resolved (`say_rechecks` logs them).
pub(crate) static LOOK_ENDS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
pub(crate) static HEAP_TEXTURES_AWAY: AtomicU64 = AtomicU64::new(0);
/// Slots the pass found up to date already: their texture is uploaded by
/// the draws that read it through a table (it has a staging buffer).
pub(crate) static HEAP_TEXTURES_TABLED: AtomicU64 = AtomicU64::new(0);
/// The queue of textures picked by index at the last pass
/// (`TextureQueue::census`): slots in it, due, waiting for their memory,
/// uploaded in part, and the frames the oldest due one has waited.
pub(crate) static HEAP_TEXTURES_QUEUE: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// Since the start: looks at a slot uploaded in part that found no more of
/// its memory mapped; uploads of textures not all mapped; and of those,
/// the ones whose first page was not there (asked by the first page alone,
/// as before, they counted as not there at all).
pub(crate) static HEAP_TEXTURES_PARTLY: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static DROPPED: AtomicU64 = AtomicU64::new(0);

/// A draw, mesh dispatch or dispatch not run on the host, for `why`
/// (`crate::drops`: every one the frame line counts has its reason).
fn drop_for(why: crate::drops::Dropped) {
    DROPPED.fetch_add(1, Ordering::Relaxed);
    crate::drops::count(why);
}

/// Why the title's pipeline `pipeline` gave no host pipeline: none bound,
/// a stub of a creation method that is not written (the draw is counted
/// for its description, `VICTORY_PIPELINE_METHODS=stub`), or one without a
/// host pipeline. Asked once for each such draw or dispatch; `bound` says
/// what it draws into, for the line of a stub's first draw, and `kind`
/// what the call is (`crate::pipeline::unwritten_kind`), for a stub's
/// counts by kind.
fn missing_pipeline(pipeline: usize, kind: usize, bound: impl FnOnce() -> String) -> crate::drops::Dropped {
    if pipeline == 0 {
        crate::drops::Dropped::NoPipeline
    } else if crate::pipeline::unwritten_drew_as(pipeline as This, kind, bound) {
        crate::drops::Dropped::Unwritten
    } else {
        crate::drops::Dropped::NoHostPipeline
    }
}

/// Marks the last traced draw as not run on the host.
#[cfg(feature = "diagnostics")]
fn dropped(pipeline: usize) {
    crate::pipeline::note_drop(pipeline as This);
    if let Some(last) = FRAME.lock().unwrap_or_else(|e| e.into_inner()).last_mut() {
        last.push_str(" DROPPED");
    }
}

/// Dispatches run on the host so far.
static DISPATCHED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn dispatched() -> u64 {
    DISPATCHED.load(Ordering::Relaxed)
}

/// What a render target or depth view of the host is made from: the host
/// texture, and [`crate::descriptor::RtvRecord::key`].
type TargetKey = (usize, (usize, [u32; 7]));

/// The host address of a root view: its buffer's host copy, or for a
/// constant buffer not 256-byte aligned there (the console needs 16) a
/// copy in upload memory.
/// shortcut: a root view has no size; constant buffers are taken as 64 KiB
/// (cut at their buffer's end), other views as all that is left of their
/// buffer. (They were taken as 1 MiB: 1,452 of the 2,021 mesh vertex
/// streams of a cutscene frame reach further, and what lay past the first
/// megabyte was never brought up to date - meshes without bodies, exploded
/// triangles. `VICTORY_ROOT_VIEW_MB` sets a limit again.)
fn root_view(list: &HostList, address: u64, srv: bool) -> Option<u64> {
    static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let limit = *LIMIT.get_or_init(|| {
        std::env::var("VICTORY_ROOT_VIEW_MB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .map_or(u64::MAX, |mb| mb << 20)
    });
    let shadow = crate::shadow::find(address, 1)?;
    let len = shadow
        .left(address)
        .min(if srv { limit } else { 1 << 16 });
    let gpu = shadow.gpu(address);
    if srv || gpu % 256 == 0 {
        shadow.refresh(list, address, len);
        #[cfg(feature = "diagnostics")]
        crate::book::root(gpu, len);
        #[cfg(feature = "diagnostics")]
        if srv {
            crate::host::staledraws::read(&shadow, address, len, crate::host::staledraws::Kind::Root);
        }
        return Some(gpu);
    }
    list.fill_scratch(address as *const u8, len)
}

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

fn set(roots: &mut Vec<Root>, slot: u32, root: Root) {
    let slot = slot as usize;
    if roots.len() <= slot {
        roots.resize(slot + 1, Root::None);
    }
    roots[slot] = root;
}

/// Both slot snapshots are ascending. Preserve the periodic pass first and
/// append only dirty slots it did not already schedule.
fn append_changed_buffer_slots(periodic: &mut Vec<u32>, mut changed: Vec<u32>) {
    let mut scheduled = periodic.iter().copied().peekable();
    changed.retain(|&slot| {
        while scheduled.peek().is_some_and(|&earlier| earlier < slot) {
            scheduled.next();
        }
        scheduled.peek().is_none_or(|&earlier| earlier != slot)
    });
    periodic.append(&mut changed);
}

/// Whether the pass over the heap's buffer views looks at which views are
/// unordered ([`crate::shadow::Shadow::shown_unordered`]): always, but for a
/// test that measures what the look costs.
fn uav_looked() -> bool {
    #[cfg(test)]
    return !TEST_UAV_LOOK_OFF.load(Ordering::Relaxed);
    #[cfg(not(test))]
    true
}

/// Tests: the pass over the heap's buffer views does not look at which
/// views are unordered ([`uav_looked`]).
#[cfg(test)]
pub(crate) static TEST_UAV_LOOK_OFF: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The pass over the buffer views of `heap` that shaders pick by index
/// ([`State::heap_buffers`]): their host slots are made, and the host copies
/// they show are to be refreshed.
fn heap_buffer_pass(heap: &crate::descriptor::Heap, host: &crate::descriptor::host::HostHeap, frame: u64) -> Vec<crate::host::aside::Refresh> {
    let started = std::time::Instant::now();
    // Per host heap: the host copy and range each slot's buffer view
    // reads, kept from pass to pass. Only the slots written since the
    // last pass are looked at again (83,000 slots a pass otherwise, 0.1 s
    // at best); all of them every 16 passes, because a view of a
    // released resource goes stale without a write, and a slot written
    // before its memory had a host copy is only made then.
    let mut kept = host.buffer_sweep.lock().unwrap_or_else(|e| e.into_inner());
    let BufferSweep { passes, ranges, unwatched, elsewhere } = &mut *kept;
    let changed = host.buffer_changes();
    // (`VICTORY_PASS_SHOWN_ONLY`: a slot the title wrote is looked at as any.)
    let shown_only = pass_shown_only();
    // Switched off (`VICTORY_AB`): the slots no copy was kept for are looked
    // at in this pass, not when their turn comes.
    let mut again: Vec<u32> = Vec::new();
    if !shown_only {
        if !elsewhere.is_empty() {
            // (What was marked in the phase that ended counts no more.)
            PASS_PHASE.fetch_add(1, Ordering::Relaxed);
        }
        again.extend(elsewhere.drain().map(|(slot, _)| slot));
    } else if !elsewhere.is_empty() {
        for slot in &changed {
            elsewhere.remove(slot);
        }
    }
    let all = *passes == 0 || (*passes % HEAP_ROUND == 0 && !heap_spread());
    let slots = if all {
        ranges.0.clear();
        host.buffer_slots()
    } else if heap_spread() {
        // The written ones, and this pass's part of the others.
        let (part, parts) = ((*passes % HEAP_ROUND) as u32, HEAP_ROUND as u32);
        ranges.forget_part(part, parts);
        let mut slots = host.buffer_slots_of::<{ HEAP_ROUND as u32 }>(part);
        append_changed_buffer_slots(&mut slots, changed);
        slots
    } else {
        changed
    };
    *passes += 1;
    let mut slots = slots;
    if shown_only && !elsewhere.is_empty() {
        // Those that show another buffer than they did: looked at now, as a
        // slot written (a host slot is made without a write of the title's).
        again.extend(elsewhere.iter().filter(|&(&slot, &was)| !still_elsewhere(was, (host.shown_raw(slot), host.made_from(slot)))).map(|(&slot, _)| slot));
        for slot in &again {
            elsewhere.remove(slot);
        }
        PASS_SHOWN_ONLY[4].fetch_add(again.len() as u64, Ordering::Relaxed);
    }
    // A copy kept in a pass that has such slots, or had, is no longer one
    // the pass keeps no hold of (`Shadow::pass_kept`).
    let rekeeps = shown_only || !again.is_empty();
    if !again.is_empty() {
        again.sort_unstable();
        let scheduled: std::collections::HashSet<u32> = slots.iter().copied().collect();
        slots.extend(again.into_iter().filter(|slot| !scheduled.contains(slot)));
    }
    let known = &*elsewhere;
    // Whether the device was there before the pass: a view that removes
    // it is named below.
    static GONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let alive = !GONE.load(Ordering::Relaxed) && crate::descriptor::host::device_removed().is_none();
    let mut unordered = Vec::new();
    /// The title's heap, for the threads that look.
    struct Shared<'a>(&'a crate::descriptor::Heap);
    // SAFETY: a heap is free-threaded (its methods are called by any thread of
    // the title's), and it lives until all of them have looked.
    unsafe impl Sync for Shared<'_> {}
    impl Shared<'_> {
        fn handle(&self, index: u32) -> Option<u64> {
            self.0.handle(index)
        }
    }
    let heap = Shared(heap);
    // What a slot of the title's shows: its copy and range, and whether it is
    // an unordered view.
    let look = |index: u32| {
        // A draw's table's: the draw brings what it reads up to date.
        if host.copied_tabled(index, frame) {
            return Ok(None);
        }
        let Some(view) = heap.handle(index).and_then(|handle| host.mirror(index, handle, true)) else { return Ok(None) };
        // (`VICTORY_PASS_SHOWN_ONLY`: not looked up again; `known` is empty
        // without it.)
        if let Some(&was) = known.get(&index) {
            // (After the mirror: it may have made the slot anew just now.)
            if still_elsewhere(was, (host.shown_raw(index), host.made_from(index))) {
                PASS_SHOWN_ONLY[3].fetch_add(1, Ordering::Relaxed);
                return Err(was);
            }
            PASS_SHOWN_ONLY[4].fetch_add(1, Ordering::Relaxed);
        }
        // The copy the slot shows (`buffer_copy`), not the one the
        // view's range alone would find.
        let Some((shadow, address, len)) = crate::descriptor::host::buffer_copy(&view) else { return Ok(None) };
        #[cfg(feature = "diagnostics")]
        if host.shows(index, &shadow.buffer) == Some(false) {
            HEAP_VIEWS_ELSEWHERE.fetch_add(1, Ordering::Relaxed);
        }
        // An unordered view a shader may pick: what writes through it is
        // declared by nobody (`crate::shadow::uav_keep`, and counted).
        let looked = uav_looked();
        let unordered = (looked || crate::picked::on()) && view_kind(&view) == Some(ResourceType::Uav);
        if unordered && looked {
            shadow.shown_unordered();
        }
        let written = crate::picked::on() && unordered;
        if shown_only
            && let Some(shown) = host.shown_raw(index)
            && !pass_keeps(Some(shown), shadow.buffer.as_raw() as usize, shadow.plain_sized_window(), view_kind(&view) == Some(ResourceType::Uav))
        {
            PASS_SHOWN_ONLY[0].fetch_add(1, Ordering::Relaxed);
            if let Some(bytes) = shadow.pass_unkept(pass_phase()) {
                PASS_SHOWN_ONLY[1].fetch_add(1, Ordering::Relaxed);
                PASS_SHOWN_ONLY[2].fetch_add(bytes, Ordering::Relaxed);
            }
            return Err((shown, host.made_from(index)));
        }
        Ok(Some(((shadow, address, address + len), written)))
    };
    // Some slots at a time, on several threads.
    const AT_A_TIME: usize = 256;
    let parts: Vec<&[u32]> = slots.chunks(AT_A_TIME).collect();
    let found: Vec<std::sync::OnceLock<Vec<_>>> = parts.iter().map(|_| Default::default()).collect();
    crate::land::each_view(false, parts.len(), &|n| {
        // (Its lookups are not askings beside the pass: `crate::window_holds`.)
        let looked: Vec<_> = crate::shadow::beside_pass(|| parts[n].iter().map(|&index| (index, look(index))).collect());
        // (After each piece while the device lives: a cheap query.)
        if alive
            && let Some(why) = crate::descriptor::host::device_removed()
            && !GONE.swap(true, Ordering::Relaxed)
        {
            let last: Vec<String> = parts[n]
                .iter()
                .filter_map(|&i| crate::descriptor::view(heap.handle(i)?).map(|v| format!("{i}: {v:?}")))
                .map(|s| s.chars().take(200).collect())
                .collect();
            tracing::error!(why, "the host device went while buffer views of the heap were made; perhaps one of: {last:#?}");
            crate::host::log_removal_context();
        }
        let _ = found[n].set(looked);
    });
    let mut not_kept = Vec::new();
    for (index, shows) in found.into_iter().filter_map(std::sync::OnceLock::into_inner).flatten() {
        let shows = match shows {
            Ok(shows) => {
                // (Looked at as any slot: no longer one no copy is kept for.)
                if rekeeps {
                    elsewhere.remove(&index);
                    if let Some(((shadow, _, _), _)) = &shows {
                        shadow.pass_kept();
                    }
                }
                shows
            }
            Err(shown) => {
                not_kept.push((index, shown));
                None
            }
        };
        let range = shows.map(|(range, written)| {
            if written {
                unordered.push(range.clone());
            }
            range
        });
        ranges.set(index, range);
    }
    elsewhere.extend(not_kept);
    if crate::picked::on() {
        crate::picked::shown(unordered, all);
    }
    #[cfg(feature = "diagnostics")]
    let looked = std::time::Instant::now();
    // Per host copy, the span its picked views cover.
    let mut spans: crate::host::ByCopy<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)> = Default::default();
    let mut views = 0u32;
    for (shadow, from, to) in ranges.ranges() {
        views += 1;
        let key = std::sync::Arc::as_ptr(shadow) as usize;
        let span = spans.entry(key).or_insert_with(|| (shadow.clone(), *from, *to));
        span.1 = span.1.min(*from);
        span.2 = span.2.max(*to);
    }
    let bytes: u64 = spans.values().map(|s| s.2 - s.1).sum();
    // Memory that is not write-watched is copied whole by every refresh.
    // It was once refreshed only every 120 frames (unmapped pages read
    // one by one cost 14 GB a frame in run 11, before they were
    // remembered): streamed geometry then drew from stale buffers, and
    // the garbage ended runs (the card stopped answering 14-90 frames
    // into the opening cutscene; with every frame it ran on). The pass
    // costs some 30 ms a frame this way.
    static EVERY: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let every = *EVERY.get_or_init(|| {
        std::env::var("VICTORY_UNWATCHED_FRAMES").ok().and_then(|v| v.parse().ok()).unwrap_or(1)
    });
    let mut found = Vec::with_capacity(spans.len());
    let mut next_unwatched = std::collections::HashMap::new();
    for (shadow, from, to) in spans.values() {
        if every > 1 && shadow.unwatched() {
            let id = shadow.id();
            if let Some(&(last, low, high)) = unwatched.get(&id)
                && frame >= last && frame - last < every && low <= *from && *to <= high
            {
                next_unwatched.insert(id, (last, low, high));
                continue;
            }
            next_unwatched.insert(id, (frame, *from, *to));
        }
        found.push((shadow.clone(), *from, (*to).min(*from + shadow.left(*from))));
    }
    *unwatched = next_unwatched;
    drop(kept);
    #[cfg(feature = "diagnostics")]
    let refreshed = std::time::Instant::now();
    crate::watch::look_at_holes();
    #[cfg(feature = "diagnostics")]
    for (sum, time) in HEAP_SPLIT.iter().zip([looked - started, refreshed - looked]) {
        sum.fetch_add(time.as_nanos() as u64, Ordering::Relaxed);
    }
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    // The first pass and every growth of the set by half.
    let seen = LOGGED.load(Ordering::Relaxed);
    if u64::from(views) > seen + seen / 2 {
        LOGGED.store(u64::from(views), Ordering::Relaxed);
        tracing::info!(
            slots = slots.len(),
            views,
            copies = spans.len(),
            mb = bytes >> 20,
            ms = started.elapsed().as_millis(),
            "buffer views of the heap made ready for shaders that pick them by index"
        );
    }
    found
}

impl State {
    /// For tests: a root view of the list holds `copy`, as one bound does.
    #[cfg(test)]
    pub(crate) fn test_root_view(&mut self, address: u64, copy: std::sync::Arc<crate::shadow::Shadow>) {
        self.root_srv_slots.insert((1, address), (0, Some(copy)));
    }

    /// The windows this list's root views hold, each copy once: how many,
    /// and their bytes (for the count of what a sent list keeps).
    pub(crate) fn root_windows(&self) -> (u64, u64) {
        let mut seen = std::collections::HashSet::new();
        let held = self.root_srv_slots.map.values().chain(self.root_uav_slots.map.values()).filter_map(|(_, shadow)| shadow.as_ref());
        held.filter(|shadow| seen.insert(std::sync::Arc::as_ptr(shadow) as usize))
            .filter_map(|shadow| shadow.window_bytes())
            .fold((0, 0), |(windows, bytes), len| (windows + 1, bytes + len))
    }

    /// The list closed (1) or was sent (2): where its root views' holds are
    /// counted (`VICTORY_WINDOW_HOLDS=1`; nothing else changes).
    pub(crate) fn root_phase(&mut self, phase: u8) {
        self.root_srv_slots.phase(phase);
        self.root_uav_slots.phase(phase);
    }

    pub(crate) fn reset(&mut self, pipeline: This) {
        *self = State::default();
        self.pipeline = pipeline as usize;
    }

    /// The title's topology; console-only ones become host lists (see
    /// [`crate::primitive`]).
    pub(crate) fn set_topology(&mut self, list: &HostList, topology: u32) {
        self.topology = topology;
        self.topology_set = true;
        let host = match topology {
            RECTANGLES => 4,
            TRIANGLE_FAN | LINE_LOOP | QUADS | QUAD_STRIP => {
                once!(topology, "console topology drawn as a triangle list");
                4
            }
            t => t,
        };
        // SAFETY: an open list.
        unsafe {
            list.list
                .IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(host as i32))
        };
    }

    pub(crate) fn set_pipeline(&mut self, pipeline: This) {
        self.pipeline = pipeline as usize;
    }

    /// A host compute library bound its own pipeline, root signature and heaps.
    pub(crate) fn external_compute(&mut self) {
        self.host_pipeline = 0;
        self.host_roots = [0; 2];
        self.host_heaps = [usize::MAX; 2];
        self.host_heaps_set = false;
    }

    pub(crate) fn set_heaps(&mut self, heaps: &[This]) {
        self.heaps = [0; 2];
        for &h in heaps {
            if !h.is_null() {
                let heap = crate::descriptor::heap(h);
                let samplers = heap.samplers();
                self.heaps[usize::from(samplers)] = h as usize;
                // (For the memory line: a load, per heap bound.)
                if !samplers {
                    heap.bound();
                }
            }
        }
    }

    fn roots(&mut self, compute: bool) -> &mut Vec<Root> {
        if compute {
            &mut self.compute
        } else {
            &mut self.graphics
        }
    }

    pub(crate) fn set_table(&mut self, compute: bool, slot: u32, handle: u64) {
        set(self.roots(compute), slot, Root::Table(handle));
    }

    pub(crate) fn set_view(&mut self, compute: bool, slot: u32, address: u64) {
        set(self.roots(compute), slot, Root::View(address));
    }

    pub(crate) fn set_constants(&mut self, compute: bool, slot: u32, values: &[u32], offset: u32) {
        let roots = self.roots(compute);
        let s = slot as usize;
        if !matches!(roots.get(s), Some(Root::Constants(_))) {
            set(roots, slot, Root::Constants(Vec::new()));
        }
        if let Root::Constants(c) = &mut roots[s] {
            let end = offset as usize + values.len();
            if c.len() < end {
                c.resize(end, 0);
            }
            c[offset as usize..end].copy_from_slice(values);
        }
    }

    pub(crate) fn set_vertex_buffers(&mut self, start: u32, views: &[VertexView]) {
        for (i, v) in views.iter().enumerate() {
            if let Some(slot) = self.vertex.get_mut(start as usize + i) {
                *slot = *v;
            }
        }
    }

    pub(crate) fn clear_vertex_buffers(&mut self, start: u32, count: u32) {
        for slot in self.vertex.iter_mut().skip(start as usize).take(count as usize) {
            *slot = VertexView::default();
        }
    }

    pub(crate) fn set_index_buffer(&mut self, view: Option<&IndexView>) {
        self.index = view.copied().unwrap_or_default();
    }

    /// Render targets and depth, set on the host list at once, unless it has
    /// the same ones already: the title sets the same targets again and
    /// again, each time a host view per target and a call of the driver
    /// (25,662 times in a frame of another fork). `VICTORY_BIND_CACHE=0`
    /// sets them every time.
    pub(crate) fn set_targets(&mut self, list: &HostList, handles: &[u64], depth: u64) {
        let Some(host) = crate::host::host() else {
            return;
        };
        self.target_handles.clear();
        self.target_handles.extend_from_slice(handles);
        self.depth_handle = depth;
        self.targets_set = true;
        self.targets.clear();
        let mut views = Vec::with_capacity(handles.len());
        let mut keys = Vec::with_capacity(handles.len());
        // The host copies the views name by raw pointer, for the list to hold
        // once they are set on it (retirement by ownership, review finding F2): a
        // list may set targets and draw nothing with them.
        let mut copies: Vec<std::sync::Arc<crate::resource::HostTexture>> =
            Vec::with_capacity(handles.len() + 1);
        for &h in handles {
            let Some(record) = crate::descriptor::rtv_record(h) else {
                once!(
                    handle = format_args!("{h:#x}"),
                    "render target without a recorded view"
                );
                continue;
            };
            let Some(copy) = crate::resource::host_copy(record.resource) else {
                // A typed null view (or a target without a host copy) still
                // takes its slot: left out, the next live target would move
                // into it and the pixel shader's outputs reach the wrong
                // targets.
                // shortcut: a view without a description or a format has no
                // null view to stand for it and is left out, as before.
                let null = record
                    .desc()
                    .filter(|d| d.Format.0 != 0 && d.ViewDimension.0 != 0);
                if let Some(desc) = null {
                    views.push((None, Some(desc)));
                    keys.push((0, record.key()));
                }
                continue;
            };
            // SAFETY: `copies` holds the copy to the end of this call, and the
            // list holds it from then on.
            let texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource =
                unsafe { &*std::ptr::from_ref(&copy.texture) };
            copies.push(copy);
            self.targets.push(record.resource as usize);
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            views.push((Some(texture), record.desc()));
            keys.push((texture.as_raw() as usize, record.key()));
        }
        self.depth = 0;
        self.depth_state = DEPTH_WRITE;
        self.depth_planes = [DEPTH_WRITE, DEPTH_WRITE];
        let dsv = crate::descriptor::dsv_record(depth).and_then(|record| {
            let copy = crate::resource::host_copy(record.resource)?;
            // SAFETY: as for the render targets.
            let texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource =
                unsafe { &*std::ptr::from_ref(&copy.texture) };
            copies.push(copy);
            self.depth = record.resource as usize;
            let (planes, one_readonly) = depth_plane_states(texture, record.depth_desc().as_ref());
            self.depth_planes = planes;
            self.depth_state = if planes[0] == DEPTH_READ && planes[1] == DEPTH_READ {
                DEPTH_READ
            } else {
                DEPTH_WRITE
            };
            #[cfg(feature = "diagnostics")]
            if one_readonly {
                crate::host::DEPTH_READ_MODES[0].fetch_add(1, Ordering::Relaxed);
            }
            #[cfg(not(feature = "diagnostics"))]
            let _ = one_readonly;
            if crate::resource::depth_and_unordered(record.resource) {
                crate::resource::DEPTH_UNORDERED[1].fetch_add(1, Ordering::Relaxed);
            }
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            Some((texture, record))
        });
        let now = (keys, dsv.as_ref().map(|(texture, record)| (texture.as_raw() as usize, record.key())));
        static CACHE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *CACHE.get_or_init(|| std::env::var("VICTORY_BIND_CACHE").map_or(true, |v| v != "0"))
            && self.host_targets.as_ref() == Some(&now)
        {
            return;
        }
        self.host_targets = Some(now);
        // (The same targets set again keep the views of the first time, which
        // the list holds already: the cache starts empty at each reset.)
        for copy in copies {
            crate::host::audit::named(list, &copy.texture);
            list.hold(copy);
        }
        let rtvs: Vec<_> = views.iter().map(|(texture, desc)| host.rtv(*texture, desc.as_ref())).collect();
        let dsv = dsv.map(|(texture, record)| host.dsv(texture, record.depth_desc().as_ref()));
        // SAFETY: an open list; the views were just made.
        unsafe {
            list.list.OMSetRenderTargets(
                rtvs.len() as u32,
                (!rtvs.is_empty()).then_some(rtvs.as_ptr()),
                false,
                dsv.as_ref().map(std::ptr::from_ref),
            )
        };
    }

    /// Viewports, scissors, the blend factor and the stencil reference: set
    /// on the host list at once, and kept for [`State::replay`].
    pub(crate) fn set_viewports(&mut self, list: &HostList, viewports: &[D3D12_VIEWPORT]) {
        #[cfg(feature = "diagnostics")]
        if let Some(v) = viewports.first() {
            crate::host::spans::viewport(v.Width as u32, v.Height as u32);
        }
        self.viewports.clear();
        self.viewports.extend_from_slice(viewports);
        crate::draw::viewports(list, viewports);
    }

    pub(crate) fn set_scissors(&mut self, list: &HostList, rects: &[RECT]) {
        self.scissors.clear();
        self.scissors.extend_from_slice(rects);
        if scissor_test() {
            // The experiment: every rectangle the title sets is widened to
            // the largest target there is, so nothing is cut by one. What
            // the listing shows (`op_text`) stays the title's own.
            let full = RECT {
                left: 0,
                top: 0,
                right: 16384,
                bottom: 16384,
            };
            crate::draw::scissors(list, &vec![full; rects.len()]);
            return;
        }
        crate::draw::scissors(list, rects);
    }

    pub(crate) fn set_blend_factor(&mut self, list: &HostList, factor: Option<&[f32; 4]>) {
        self.blend = factor.copied();
        crate::draw::blend_factor(list, factor);
    }

    pub(crate) fn set_stencil_ref(&mut self, list: &HostList, reference: u32) {
        self.stencil = Some(reference);
        crate::draw::stencil_ref(list, reference);
    }

    pub(crate) fn set_depth_bounds(&mut self, list: &HostList, min: f32, max: f32) {
        self.depth_bounds = Some([min, max]);
        crate::draw::depth_bounds(list, min, max);
    }

    /// `list` is a new host list that continues the title's list (it was
    /// cut at a wait for a memory value, `crate::list::cut`): a new host
    /// list has nothing set, so what the title set so far is set again.
    /// The pipeline, the root signatures and the heaps are set by the next
    /// draw or dispatch (`bind`, which is told here that the host list has
    /// none); root arguments, vertex and index buffers are set by every
    /// draw anyway. The dynamic descriptor slots and the tables made in
    /// them stay: the parts before the cut have not run yet, and they are
    /// given back when the title's list is reset.
    /// shortcut: the render target views are made again from the handles'
    /// descriptors as they are now, not as they were when the title set
    /// the targets (a descriptor rewritten in between names another view).
    pub(crate) fn replay(&mut self, list: &HostList) {
        self.host_pipeline = 0;
        self.host_roots = [0; 2];
        self.host_heaps = [0; 2];
        self.host_heaps_set = false;
        if self.topology_set {
            self.set_topology(list, self.topology);
        }
        self.host_targets = None;
        if self.targets_set {
            let handles = std::mem::take(&mut self.target_handles);
            self.set_targets(list, &handles, self.depth_handle);
        }
        if !self.viewports.is_empty() {
            crate::draw::viewports(list, &self.viewports);
        }
        if !self.scissors.is_empty() {
            let rects = std::mem::take(&mut self.scissors);
            self.set_scissors(list, &rects);
        }
        if let Some(factor) = self.blend {
            crate::draw::blend_factor(list, Some(&factor));
        }
        if let Some(reference) = self.stencil {
            crate::draw::stencil_ref(list, reference);
        }
        if let Some([min, max]) = self.depth_bounds {
            crate::draw::depth_bounds(list, min, max);
        }
    }

    /// The user-data value of a root argument, as translated shaders read
    /// it: a table's byte offset in its heap, a constant's value.
    fn user_value(&self, compute: bool, slot: u8, root: RootType, dword: u32) -> u32 {
        match (self.roots_ref(compute).get(usize::from(slot)), root) {
            (Some(Root::Table(handle)), RootType::Table) => match self.heap_of(*handle) {
                Some(heap) => (handle - heap.start) as u32,
                None => {
                    once!(
                        handle = format_args!("{handle:#x}"),
                        "descriptor table outside the bound heaps"
                    );
                    0
                }
            },
            (Some(Root::Constants(c)), RootType::Constants) => {
                c.get(dword as usize).copied().unwrap_or(0)
            }
            // The host's own ([`Self::host_word`]): no root argument.
            (_, RootType::Other(_)) => 0,
            _ => {
                once!(
                    slot,
                    ?root,
                    "a shader reads a root argument the title did not set"
                );
                0
            }
        }
    }

    /// A user-data dword the host computes for a translated shader
    /// (`victory_shader::emit::USER_MEMORY_BASE`, `USER_VIEW_ADDRESS`).
    fn host_word(
        &self,
        compute: bool,
        kind: u32,
        slot: u8,
        dword: u32,
        memory: Option<&crate::memory::Ready>,
    ) -> u32 {
        use victory_shader::emit::{USER_MEMORY_BASE, USER_ROOT_ADDRESS, USER_VIEW_ADDRESS, USER_VIEW_BIAS};
        if kind == USER_MEMORY_BASE {
            return memory.map_or(0, |m| m.base);
        }
        // All of every group, unless the dispatch says otherwise.
        if kind == victory_shader::emit::USER_DISPATCH_THREADS_X {
            return 0;
        }
        if kind == USER_ROOT_ADDRESS || kind == USER_ROOT_ADDRESS + 1 {
            return match self.roots_ref(compute).get(usize::from(slot)) {
                Some(&Root::View(address)) if kind == USER_ROOT_ADDRESS => address as u32,
                Some(&Root::View(address)) => (address >> 32) as u32,
                _ => 0,
            };
        }
        if kind == USER_VIEW_BIAS {
            // The view begins on 16 bytes of the copy the address finds
            // (`root_uav`, `root_srv_table`).
            // shortcut: found again here, not taken from the list's slot.
            return match self.roots_ref(compute).get(usize::from(slot)) {
                Some(&Root::View(address)) => crate::shadow::find(address, 1).map_or(0, |s| {
                    // SAFETY: a live buffer.
                    let base = unsafe { s.buffer.GetGPUVirtualAddress() };
                    ((s.gpu(address) - base) & 15) as u32
                }),
                _ => 0,
            };
        }
        if kind != USER_VIEW_ADDRESS && kind != USER_VIEW_ADDRESS + 1 {
            once!(kind, "a shader reads a host value this build does not know");
            return 0;
        }
        let address = self.view_address(compute, slot, dword);
        if address == 0 {
            // The first few say what lies there instead.
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
                let view = match self.roots_ref(compute).get(usize::from(slot)) {
                    Some(&Root::Table(table)) => crate::descriptor::view(table + u64::from(dword) * 4),
                    _ => None,
                };
                tracing::warn!(slot, dword, ?view, "a shader takes the address of a buffer view that is not there: it reads 0");
            }
        }
        if kind == USER_VIEW_ADDRESS {
            address as u32
        } else {
            (address >> 32) as u32
        }
    }

    /// The title address the view at dword `dword` of the table in root
    /// slot `slot` starts at, 0 without one.
    fn view_address(&self, compute: bool, slot: u8, dword: u32) -> u64 {
        match self.roots_ref(compute).get(usize::from(slot)) {
            Some(&Root::Table(table)) => crate::descriptor::view(table + u64::from(dword) * 4)
                .and_then(|view| crate::descriptor::host::view_address(&view))
                .unwrap_or(0),
            _ => 0,
        }
    }

    /// For a shader that reads title memory by address
    /// ([`crate::memory`]): its directory, fault notes and view slots,
    /// with the pages made ready of the root views the list has set and of
    /// the views whose addresses it takes (`t`: the ray-tracing structures
    /// it walks).
    fn memory_ready(
        &self,
        list: &HostList,
        t: &crate::pipeline::Translated,
        compute: bool,
        use_: crate::memory::Use,
    ) -> Option<crate::memory::Ready> {
        let heap = match self.heaps[0] {
            0 => None,
            h => crate::descriptor::heap(h as This).host(),
        }?;
        let (mut addresses, mut constants) = (Vec::new(), Vec::new());
        // (What it may write: its root views of unordered access.)
        let written: Vec<u64> = t
            .used
            .iter()
            .filter(|u| u.kind == ResourceType::Uav && u.root == RootType::Descriptor)
            .filter_map(|u| match self.roots_ref(compute).get(usize::from(u.slot)) {
                Some(&Root::View(address)) => Some(address),
                _ => None,
            })
            .collect();
        for root in self.roots_ref(compute) {
            match root {
                // (Of a program that only walks structures, the structures'
                // views below: its root views are constants and tables.)
                Root::View(address) if use_ != crate::memory::Use::Reads => addresses.push(*address),
                Root::Constants(values) => constants.extend_from_slice(values),
                _ => {}
            }
        }
        for u in &t.host.user_data {
            if u.root == RootType::Other(victory_shader::emit::USER_VIEW_ADDRESS) {
                addresses.push(self.view_address(compute, u.slot, u.dword));
            }
        }
        crate::memory::ready(list, heap, &addresses, &written, &constants, use_, t.threads)
    }

    /// The bound heap holding `handle`.
    fn heap_of(&self, handle: u64) -> Option<&'static crate::descriptor::Heap> {
        self.heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| h.index(handle).is_some())
    }

    /// Brings the host list up to date for a draw; false if the draw cannot
    /// run on the host.
    fn prepare(&mut self, list: &HostList, indexed: bool) -> bool {
        self.prepare_for(list, indexed, false)
    }

    /// As [`State::prepare`], for draws (`mesh` false) or mesh dispatches.
    fn prepare_for(&mut self, list: &HostList, indexed: bool, mesh: bool) -> bool {
        // `VICTORY_STALE_DRAWS`: a sampled draw's reads are gathered.
        #[cfg(feature = "diagnostics")]
        let sampled = crate::host::staledraws::begin();
        let ready = self.prepare_draw(list, indexed, mesh);
        #[cfg(feature = "diagnostics")]
        if sampled {
            crate::host::staledraws::end(list, ready, self.pipeline);
        }
        ready
    }

    /// [`State::prepare_for`]'s work.
    fn prepare_draw(&mut self, list: &HostList, indexed: bool, mesh: bool) -> bool {
        use crate::drops::{Dropped, fail};
        crate::drops::clear();
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            return fail(Dropped::Skipped);
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            use crate::pipeline::unwritten_kind::{DRAW, INDEXED, MESH};
            let kind = if mesh {
                MESH
            } else if indexed {
                INDEXED
            } else {
                DRAW
            };
            return fail(missing_pipeline(self.pipeline, kind, || self.bound_targets()));
        };
        if p.compute || p.mesh != mesh {
            once!(mesh, "a draw or mesh dispatch with another kind of pipeline");
            return fail(Dropped::OtherKind);
        }
        if p.rects && self.topology != RECTANGLES {
            // Its geometry stage would turn each triangle into a rectangle.
            once!("a rectangle pipeline drawn with another topology");
        }
        if !self.bind(list, p, false) {
            // (`bind` noted why.)
            return false;
        }
        let l = &list.list;
        // Vertex buffers the input layout reads.
        use crate::host::draw_inputs::Kind;
        let writer = list.draw_input_writer(|| can_alias_inputs(p) && (p.rects || self.topology != RECTANGLES));
        let mut views = [D3D12_VERTEX_BUFFER_VIEW::default(); 32];
        let mut count = 0;
        for (slot, (view, &v)) in views.iter_mut().zip(&self.vertex).enumerate() {
            if p.slots & 1 << slot == 0 {
                continue;
            }
            count = slot + 1;
            if v.address == 0 || v.size == 0 {
                continue;
            }
            let Some((shadow, aliased)) = list.draw_input(&writer, v.address, u64::from(v.size), Kind::Vertex) else {
                continue;
            };
            if !aliased {
                shadow.refresh(list, v.address, u64::from(v.size));
            }
            #[cfg(feature = "diagnostics")]
            crate::host::staledraws::read(&shadow, v.address, u64::from(v.size), crate::host::staledraws::Kind::Vertex { slot: slot as u8, stride: v.stride });
            *view = D3D12_VERTEX_BUFFER_VIEW {
                BufferLocation: shadow.gpu(v.address),
                SizeInBytes: v.size.min(u32::try_from(shadow.left(v.address)).unwrap_or(u32::MAX)),
                StrideInBytes: v.stride,
            };
        }
        // SAFETY: an open list; the views name live host buffers.
        unsafe {
            if count > 0 {
                l.IASetVertexBuffers(0, Some(&views[..count]));
            }
        }
        if indexed {
            let v = self.index;
            let Some((shadow, aliased)) = list.draw_input(&writer, v.address, u64::from(v.size), Kind::Index) else {
                return fail(Dropped::NoIndexBuffer);
            };
            if !aliased {
                shadow.refresh(list, v.address, u64::from(v.size));
            }
            #[cfg(feature = "diagnostics")]
            crate::host::staledraws::read(&shadow, v.address, u64::from(v.size), crate::host::staledraws::Kind::Index { format: v.format });
            let view = D3D12_INDEX_BUFFER_VIEW {
                BufferLocation: shadow.gpu(v.address),
                SizeInBytes: v.size.min(u32::try_from(shadow.left(v.address)).unwrap_or(u32::MAX)),
                Format: DXGI_FORMAT(v.format as i32),
            };
            // SAFETY: an open list; the view names a live host buffer.
            unsafe { l.IASetIndexBuffer(Some(&view)) };
        }
        const RENDER_TARGET: u32 = 0x4;
        for &t in &self.targets {
            crate::list::ensure_state(list, t as This, RENDER_TARGET);
        }
        if self.depth != 0 {
            // A depth texture shaders also write: what they wrote, first.
            list.twin_use(self.depth as This, false, true);
            let (bound_depth, _, read_mask) = TESTED_DEPTH.get();
            if crate::host::depth_planes() {
                // Keep shader-read state conditional on this draw's views
                // reading that plane (avoiding HTILE decompression on depth-
                // test-only passes), and never downgrade a tracked state that
                // already holds `DEPTH_READ` plus only read bits (Mode 1B).
                // `VICTORY_DEPTH_READ_SAMPLED=1`: a read-only plane no view
                // of this draw was seen to read is made readable by shaders
                // all the same: a view picked from the heap by an index
                // (Mode 1B, fixture case 10, the shoreline's water) reads it
                // and nothing tells the layer so ([`crate::host::depth_read_sampled`]).
                // The bits asked for are those of the stages that can read a
                // view ([`view_read_bits`]): pixel 0x80, vertex or mesh 0x40;
                // none for a draw no stage of which reads views (depth only).
                // A read-only state the plane holds is kept, and only the bits
                // it lacks are added; no read bit it has is taken away
                // (`crate::host::depth_read_kept`).
                let needed = if crate::host::depth_read_sampled() { view_read_bits(&p) } else { 0 };
                let mut wanted = [DEPTH_WRITE; 2];
                let mut keep_superset = [false; 2];
                let mut sampled_mask = 0u8;
                for p in 0..2 {
                    if self.depth_planes[p] == DEPTH_READ {
                        if bound_depth == self.depth && (read_mask & (1u8 << p)) != 0 {
                            wanted[p] = DEPTH_READ | SHADER_RESOURCE;
                        } else if needed != 0 {
                            wanted[p] = DEPTH_READ | needed;
                            keep_superset[p] = true;
                            sampled_mask |= 1u8 << p;
                        } else {
                            wanted[p] = DEPTH_READ;
                            keep_superset[p] = true;
                        }
                    }
                }
                let key = (list.epoch(), self.depth, wanted, keep_superset);
                if self.depth_draw_ready != key {
                    let last = self.depth_draw_ready.0;
                    let ensured = crate::list::ensure_depth_draw_states(
                        list,
                        self.depth as This,
                        wanted,
                        keep_superset,
                        sampled_mask,
                    );
                    if let Some((moved, held)) = ensured {
                        self.depth_draw_ready = (list.epoch(), self.depth, wanted, keep_superset);
                        // Moved now, or still held since a move (the last
                        // check was the one that saw it moved).
                        let on_moved = moved || (held && last != 0 && self.depth_sampled_moved == last);
                        self.depth_sampled_moved = if on_moved { list.epoch() } else { 0 };
                        if sampled_mask != 0 {
                            crate::host::note_depth_read_sampled(0, on_moved);
                        }
                    } else {
                        self.depth_sampled_moved = 0;
                    }
                } else if sampled_mask != 0 && self.depth_sampled_moved == key.0 {
                    crate::host::note_depth_read_sampled(0, true);
                }
            } else {
                // Old path (`VICTORY_DEPTH_PLANES=0`): whole-resource state.
                let (state, checking_1b) = if self.depth_state == DEPTH_READ {
                    if bound_depth == self.depth && read_mask != 0 {
                        (DEPTH_READ | SHADER_RESOURCE, false)
                    } else if crate::host::depth_read_sampled() && view_read_bits(&p) != 0 {
                        (DEPTH_READ | view_read_bits(&p), false)
                    } else {
                        (DEPTH_READ, true)
                    }
                } else {
                    (DEPTH_WRITE, false)
                };
                let moved = crate::list::ensure_state_old_depth(list, self.depth as This, state, checking_1b);
                if state & SHADER_RESOURCE != 0
                    && !(bound_depth == self.depth && read_mask != 0)
                    && crate::host::depth_read_sampled()
                {
                    // (This path keeps no title read bits: the old rule,
                    // `VICTORY_DEPTH_PLANES=0`.)
                    crate::host::note_depth_read_sampled(u64::from(moved), moved);
                }
            }
        }
        true
    }

    /// A descriptor a shader reads through a table: its host slot made if
    /// it changed, constant data copied, textures made readable.
    /// What draws and dispatches share: heaps, our root signature, the
    /// pipeline, and per stage the user data, root views and the
    /// descriptors its tables hold.
    /// False if the draw or dispatch must not run: a root SRV it reads
    /// could not be given a view.
    pub(crate) fn bind(&mut self, list: &HostList, p: &HostPipeline, compute: bool) -> bool {
        use crate::drops::{Dropped, fail};
        crate::drops::clear();
        self.picks_bound = false;
        self.gather_writes(compute);
        if list.has_draw_input_history()
            && (crate::pipeline::is_builder(self.pipeline as This)
                || p.stages.iter().any(|stage| {
                    let t = stage.translated();
                    t.stores || t.stores_by_address
                }))
        {
            list.invalidate_draw_inputs();
        }
        let l = &list.list;
        // Textures picked by index, before anything asks for them.
        self.early_textures(list, p, compute);
        if crate::host::walls_trace() {
            self.walls_census(p, compute);
        }
        // A list without a view heap: one of the title's for the views the
        // host itself puts into heap slots.
        if self.heaps[0] == 0
            && p.stages.iter().any(|s| !s.root_uavs.is_empty() || !s.root_srvs.is_empty())
            && let Some(heap) = crate::descriptor::lent_heap()
        {
            once!("a dispatch without a view heap that needs one gets the title's");
            self.heaps[0] = heap;
        }
        // Heaps first: a root signature with directly indexed heaps must be
        // set after them, with both a view heap and a sampler heap bound.
        // (`VICTORY_FALLBACK_HEAPS=1`, codec-d/cool_fox 641835a4: a host
        // heap of one slot for one the title did not set; else only those it
        // set, as before.)
        let fallback = crate::host::fallback_heaps();
        if (fallback && !self.host_heaps_set) || self.host_heaps != self.heaps {
            let mut view_heap: Option<ID3D12DescriptorHeap> = None;
            let mut sampler_heap: Option<ID3D12DescriptorHeap> = None;
            for &h in &self.heaps {
                if h == 0 {
                    continue;
                }
                let title_heap = crate::descriptor::heap(h as This);
                if let Some(host_heap) = title_heap.host_arc() {
                    self.descriptors.keep(host_heap);
                    list.record_title_heap(host_heap);
                    if title_heap.samplers() {
                        sampler_heap = Some(host_heap.heap.clone());
                    } else {
                        view_heap = Some(host_heap.heap.clone());
                    }
                }
            }
            if fallback && view_heap.is_none() {
                view_heap = crate::host::host().and_then(|h| h.fallback_view_heap().cloned());
            }
            if fallback && sampler_heap.is_none() {
                sampler_heap = crate::host::host().and_then(|h| h.fallback_sampler_heap().cloned());
            }
            let mut heaps: Vec<Option<ID3D12DescriptorHeap>> = Vec::with_capacity(2);
            if let Some(h) = view_heap {
                list.keep(&h);
                heaps.push(Some(h));
            }
            if let Some(h) = sampler_heap {
                list.keep(&h);
                heaps.push(Some(h));
            }
            if !heaps.is_empty() {
                // SAFETY: an open list and shader-visible heaps.
                unsafe { l.SetDescriptorHeaps(&heaps) };
            }
            self.host_heaps = self.heaps;
            self.host_heaps_set = true;
            self.host_roots = [0; 2];
        }
        // The depth target bound for this draw and which of its planes are
        // read-only, for the views of it that the draw's shaders read (`readable`).
        let bound_depth = if !compute { self.depth } else { 0 };
        let ro_mask = if bound_depth == 0 {
            0
        } else if crate::host::depth_planes() {
            u8::from(self.depth_planes[0] == DEPTH_READ)
                | (u8::from(self.depth_planes[1] == DEPTH_READ) << 1)
        } else if self.depth_state == DEPTH_READ {
            0b11
        } else {
            0
        };
        TESTED_DEPTH.set((bound_depth, ro_mask, 0));
        let root = p.root.as_raw() as usize;
        if self.host_roots[usize::from(compute)] != root {
            // SAFETY: an open list and a live root signature.
            unsafe {
                if compute {
                    l.SetComputeRootSignature(&p.root);
                } else {
                    l.SetGraphicsRootSignature(&p.root);
                }
            }
            self.host_roots[usize::from(compute)] = root;
        }
        // By host object: a title pipeline released and another made at its
        // address is another host pipeline (the list keeps the old one).
        if self.host_pipeline != p.pso.as_raw() as usize {
            // SAFETY: an open list and a live pipeline.
            unsafe { l.SetPipelineState(&p.pso) };
            self.host_pipeline = p.pso.as_raw() as usize;
            // The title may release the pipeline before it submits the list.
            list.bind_pipeline(&p.name, &p.pso, &p.root);
        }
        for stage in &p.stages {
            let t = stage.translated();
            STORES.set(t.stores);
            if t.stores && crate::picked::on() && crate::picked::picks(&stage.shader, &t.picks) {
                crate::picked::runs_in(list);
            }
            let made = self.tables(list, &t.tables, compute);
            STORES.set(true);
            if made.iter().any(|m| m.1 == u32::MAX) {
                once!("a draw whose descriptor table found no free slots is dropped");
                return fail(Dropped::TableFull);
            }
            if stage.shader.ambient.is_some() || stage.shader.probe.is_some() {
                self.ambient_tables.clear();
                self.ambient_tables.extend(made.iter().copied());
            }
            // What the shader stores through root views and raw addresses is
            // copied back into title memory afterwards.
            let writes = (t.stores || !write_skip())
                && !crate::pipeline::builder_quarantined(self.pipeline as This);
            // Title memory by address: what the shader finds it by.
            let memory = if t.host.root_srvs.contains(&victory_shader::emit::SLOT_MEMORY) {
                // Only through a store by address: what it stores through
                // views is declared with them.
                let use_ = if crate::pipeline::is_builder(self.pipeline as This) || writes && t.stores_by_address {
                    crate::memory::Use::Builds { back: writes }
                } else {
                    crate::memory::Use::Reads
                };
                let Some(ready) = self.memory_ready(list, t, compute, use_) else {
                    once!("a shader that reads title memory by address without a view heap to hold its views: the draw is dropped");
                    return fail(Dropped::MemoryNoHeap);
                };
                Some(ready)
            } else {
                None
            };
            if let Some((param, dwords)) = stage.user_data {
                // (A root signature holds 64 dwords.)
                let mut room = [0u32; 64];
                let mut more = Vec::new();
                let values: &mut [u32] = match room.get_mut(..dwords as usize) {
                    Some(values) => values,
                    None => {
                        more.resize(dwords as usize, 0);
                        &mut more
                    }
                };
                for u in &t.host.user_data {
                    if let RootType::Other(kind) = u.root {
                        values[u.index as usize] =
                            self.host_word(compute, kind, u.slot, u.dword, memory.as_ref());
                        continue;
                    }
                    let fresh = made
                        .iter()
                        .find(|m| m.0 == u.slot && u.root == RootType::Table);
                    values[u.index as usize] = match fresh {
                        Some(&(_, offset)) => offset,
                        None => self.user_value(compute, u.slot, u.root, u.dword),
                    };
                }
                #[cfg(feature = "diagnostics")]
                {
                    self.user.clear();
                    self.user.extend_from_slice(values);
                }
                // SAFETY: an open list; `values` covers the parameter.
                unsafe {
                    if compute {
                        l.SetComputeRoot32BitConstants(param, dwords, values.as_ptr().cast(), 0);
                    } else {
                        l.SetGraphicsRoot32BitConstants(param, dwords, values.as_ptr().cast(), 0);
                    }
                }
            }
            for (views, srv) in [(&stage.root_cbvs, false), (&stage.root_srvs, true)] {
                for &(slot, param) in views {
                    if srv && slot == victory_shader::emit::SLOT_MEMORY {
                        // Ours: the directory of title memory by address.
                        if let Some(m) = &memory {
                            // SAFETY: an open list; the directory lives as
                            // long as the process and the list holds it.
                            unsafe {
                                if compute {
                                    l.SetComputeRootShaderResourceView(param, m.directory);
                                } else {
                                    l.SetGraphicsRootShaderResourceView(param, m.directory);
                                }
                            }
                        }
                        continue;
                    }
                    if srv && slot == victory_shader::emit::SLOT_STRIDES {
                        self.picks_bound = true;
                        #[cfg(feature = "diagnostics")]
                        crate::host::staledraws::picks();
                        // Ours, not the title's: the shader picks buffers
                        // from the view heap by an index it computes.
                        match self.heap_buffers(list) {
                            // SAFETY: an open list; the table lives as long
                            // as the heap the list holds.
                            Some(gpu) => unsafe {
                                if compute {
                                    l.SetComputeRootShaderResourceView(param, gpu);
                                } else {
                                    l.SetGraphicsRootShaderResourceView(param, gpu);
                                }
                            },
                            None => once!("a shader picks buffers from a view heap that is not set"),
                        }
                        continue;
                    }
                    let tabled = srv && crate::pipeline::host::bounded_root_srvs();
                    let Some(&Root::View(address)) = self.roots_ref(compute).get(usize::from(slot))
                    else {
                        once!(slot, "a shader reads a root view the title did not set");
                        // A table left unset is undefined: a null view.
                        if tabled && !self.root_srv_table(list, None, param, compute, false) {
                            return fail(Dropped::RootView);
                        }
                        continue;
                    };
                    // The shader adds the bytes a raw view begins early by.
                    let biased = srv
                        && t.host.user_data.iter().any(|u| {
                            u.slot == slot
                                && u.root == RootType::Other(victory_shader::emit::USER_VIEW_BIAS)
                        });
                    if tabled {
                        if !self.root_srv_table(list, Some(address), param, compute, biased) {
                            return fail(Dropped::RootView);
                        }
                        continue;
                    }
                    let Some(mut gpu) = root_view(list, address, srv) else {
                        continue;
                    };
                    if biased {
                        gpu -= u64::from(self.host_word(
                            compute,
                            victory_shader::emit::USER_VIEW_BIAS,
                            slot,
                            0,
                            None,
                        ));
                    }
                    // SAFETY: an open list; the address is in live memory.
                    unsafe {
                        match (compute, srv) {
                            (false, false) => l.SetGraphicsRootConstantBufferView(param, gpu),
                            (false, true) => l.SetGraphicsRootShaderResourceView(param, gpu),
                            (true, false) => l.SetComputeRootConstantBufferView(param, gpu),
                            (true, true) => l.SetComputeRootShaderResourceView(param, gpu),
                        }
                    }
                }
            }
            for &(slot, param) in &stage.root_uavs {
                if slot == victory_shader::emit::SLOT_FAULTS {
                    // Ours: where shaders note the pages they found empty.
                    if let Some(m) = &memory {
                        // SAFETY: an open list; the buffer lives as long as
                        // the process and the list holds it.
                        unsafe {
                            if compute {
                                l.SetComputeRootUnorderedAccessView(param, m.faults);
                            } else {
                                l.SetGraphicsRootUnorderedAccessView(param, m.faults);
                            }
                        }
                    }
                    continue;
                }
                let address = match self.roots_ref(compute).get(usize::from(slot)) {
                    Some(&Root::View(address)) => Some(address),
                    _ => {
                        once!(slot, "a shader writes through a root view the title did not set");
                        None
                    }
                };
                if !self.root_uav(list, address, param, compute, writes) {
                    return fail(Dropped::RootView);
                }
            }
        }
        // Depth textures it writes through unordered access: their colour
        // twins hold what they lack from here on.
        list.twins_written();
        true
    }

    /// Binds a root UAV: a raw unordered access view of the title buffer's
    /// host copy from `address` on, as a one-view table (a null view
    /// without an address, without a host copy shaders can write, or at an
    /// address not on 16 bytes), or as a root descriptor with
    /// `VICTORY_ROOT_SRV_DIRECT=1` (the dispatch is dropped then if there
    /// is nothing to bind). With `writes`, what the shader stored is copied
    /// back into title memory when the list has run. False if the draw
    /// must be dropped.
    /// shortcut: a root view has no size: the view, the refresh and the
    /// copy back cover all that is left of the title's buffer
    /// (`VICTORY_ROOT_UAV_MB` sets a limit for all three).
    fn root_uav(
        &mut self,
        list: &HostList,
        address: Option<u64>,
        param: u32,
        compute: bool,
        writes: bool,
    ) -> bool {
        const UNORDERED: i32 = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0;
        static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let limit = *LIMIT.get_or_init(|| {
            std::env::var("VICTORY_ROOT_UAV_MB")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .map_or(u64::MAX, |mb| mb << 20)
        });
        let find = |a: u64| {
            let s = crate::shadow::find(a, 1)?;
            // SAFETY: a live buffer.
            let flags = unsafe { s.buffer.GetDesc() }.Flags;
            if flags.0 & UNORDERED == 0 {
                once!("a root UAV of a buffer whose host copy shaders cannot write");
                return None;
            }
            Some(s)
        };
        #[cfg(feature = "diagnostics")]
        let pipeline = self.pipeline;
        let ready = |a: u64, s: &std::sync::Arc<crate::shadow::Shadow>| {
            let len = s.left(a).min(limit);
            s.refresh(list, a, len);
            if writes {
                #[cfg(feature = "diagnostics")]
                crate::host::wide_write(a, len, pipeline);
                to_the_copys_end(|| s.gpu_writes(list, a, len));
            }
        };
        if !crate::pipeline::host::bounded_root_srvs() {
            let Some((a, s)) = address.and_then(|a| Some((a, find(a)?))) else {
                once!("a root UAV with nothing to bind: the draw is dropped");
                return false;
            };
            ready(a, &s);
            // From the 16 bytes below: the shader adds the rest.
            // SAFETY: a live buffer.
            let base = unsafe { s.buffer.GetGPUVirtualAddress() };
            let gpu = base + ((s.gpu(a) - base) & !15);
            // SAFETY: an open list; the address is in a live buffer.
            unsafe {
                if compute {
                    list.list.SetComputeRootUnorderedAccessView(param, gpu);
                } else {
                    list.list.SetGraphicsRootUnorderedAccessView(param, gpu);
                }
            }
            return true;
        }
        let heap = match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)),
        };
        let Some((heap, host)) = heap.and_then(|h| Some((h, h.host_arc()?))) else {
            once!("a root UAV without a bound view heap: the draw is dropped");
            return false;
        };
        let key = (std::ptr::from_ref(heap) as usize, address.unwrap_or(0));
        let (index, shadow) = match self.root_uav_slots.get(&key) {
            Some((index, shadow)) => (*index, address.zip(shadow.clone())),
            None => {
                let shadow = address.and_then(|a| find(a).map(|s| (a, s)));
                let Some(index) = self.reserve_descriptors(host, 1) else {
                    return false;
                };
                if let Some((a, s)) = &shadow {
                    // SAFETY: a live buffer.
                    let base = unsafe { s.buffer.GetGPUVirtualAddress() };
                    let offset = s.gpu(*a) - base;
                    // Raw views start on 16 bytes: from the 16 bytes
                    // below, and the shader adds the rest to its offsets
                    // (`victory_shader::emit::USER_VIEW_BIAS`). (An address
                    // not on 16 bytes got a null view at first: the
                    // builder's counters are at such addresses.)
                    let bias = offset & 15;
                    host.raw_uav_at(index, &s.buffer, offset - bias, s.left(*a).min(limit) + bias);
                }
                if shadow.is_none() {
                    host.null_raw_uav_at(index);
                }
                self.root_uav_slots
                    .insert(key, (index, shadow.as_ref().map(|(_, s)| s.clone())));
                (index, shadow)
            }
        };
        if let Some((a, s)) = &shadow {
            ready(*a, s);
        }
        let handle = host.gpu_handle(index);
        // SAFETY: an open list; the slot is in the bound view heap.
        unsafe {
            if compute {
                list.list.SetComputeRootDescriptorTable(param, handle);
            } else {
                list.list.SetGraphicsRootDescriptorTable(param, handle);
            }
        }
        true
    }

    /// Binds a root SRV as a one-view table
    /// ([`crate::pipeline::host::bounded_root_srvs`]): a raw view of the
    /// title buffer's host copy from `address` to the copy's end, or a null
    /// view (no address, no host copy, or an address not on 16 bytes). One
    /// dynamic slot per address per list, given back with the list's
    /// others. False if no slot could be had or no view heap is bound.
    fn root_srv_table(
        &mut self,
        list: &HostList,
        address: Option<u64>,
        param: u32,
        compute: bool,
        biased: bool,
    ) -> bool {
        let heap = match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)),
        };
        let Some((heap, host)) = heap.and_then(|h| Some((h, h.host_arc()?))) else {
            once!("a root SRV without a bound view heap: the draw is dropped");
            return false;
        };
        // A view that begins early is another view than one that does not
        // (title addresses stay below bit 63).
        let key = (
            std::ptr::from_ref(heap) as usize,
            address.unwrap_or(0) | u64::from(biased) << 63,
        );
        let (index, shadow) = match self.root_srv_slots.get(&key) {
            Some((index, shadow)) => (*index, address.zip(shadow.clone())),
            None => {
                let shadow = address.and_then(|a| crate::shadow::find(a, 1).map(|s| (a, s)));
                let Some(index) = self.reserve_descriptors(host, 1) else {
                    return false;
                };
                self.root_srv_slots
                    .insert(key, (index, shadow.as_ref().map(|(_, s)| s.clone())));
                match &shadow {
                    Some((a, s)) => {
                        // SAFETY: a live buffer.
                        let base = unsafe { s.buffer.GetGPUVirtualAddress() };
                        let offset = s.gpu(*a) - base;
                        if biased {
                            // From the 16 bytes below; the shader adds the
                            // rest (`victory_shader::emit::USER_VIEW_BIAS`).
                            let bias = offset & 15;
                            host.raw_at(index, &s.buffer, offset - bias, s.left(*a) + bias);
                        } else if offset.is_multiple_of(16) {
                            host.raw_at(index, &s.buffer, offset, s.left(*a));
                        } else {
                            // Raw views start on 16 bytes; one from the
                            // aligned start would shift every read.
                            once!(
                                address = format_args!("{a:#x}"),
                                "a root SRV not on 16 bytes reads zeros"
                            );
                            host.null_raw_at(index);
                        }
                    }
                    None => host.null_raw_at(index),
                }
                (index, shadow)
            }
        };
        // As for root descriptors (`root_view`): all that is left of the
        // buffer is brought up to date. The first 1 MiB only left what lay
        // past it stale (most mesh vertex streams reach further).
        if let Some((a, s)) = &shadow {
            s.refresh(list, *a, s.left(*a));
            #[cfg(feature = "diagnostics")]
            crate::host::staledraws::read(s, *a, s.left(*a), crate::host::staledraws::Kind::Root);
        }
        let handle = host.gpu_handle(index);
        // SAFETY: an open list; the slot is in the bound view heap.
        unsafe {
            if compute {
                list.list.SetComputeRootDescriptorTable(param, handle);
            } else {
                list.list.SetGraphicsRootDescriptorTable(param, handle);
            }
        }
        true
    }

    /// For a shader that picks buffers from the view heap by an index it
    /// computes (SM 6.6 dynamic resources): the GPU address of the heap's
    /// table of element strides, with every buffer view of the heap given
    /// its host slot and its memory brought up to date when `list` is
    /// submitted. Tables tell us which views a draw reads; nothing tells
    /// us which of the heap's a computed index names, so all of them are
    /// made ready, once per list.
    /// shortcut: the buffers are read, not written: what such a shader
    /// writes through a picked unordered access view stays in the host
    /// copy. A list refreshes them where it first runs such a shader;
    /// title writes recorded later in the same list are not seen.
    fn heap_buffers(&self, list: &HostList) -> Option<u64> {
        let heap = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())?;
        let host = heap.host_arc()?;
        let gpu = host.strides_gpu()?;
        list.record_title_heap(host);
        // One key per list, as textures have: no title resource is there.
        // (`VICTORY_SWEEP_PER_HEAP=1`, codec-d/cool_fox c64fc9b4: one per
        // heap's table of strides, whose GPU address is aligned; tagged so it
        // is not a title resource's.)
        const ONCE: usize = usize::MAX - 0x5e;
        let per_heap = sweep_per_heap();
        if !list.first_use(if per_heap { gpu as usize | 1 } else { ONCE }) {
            return Some(gpu);
        }
        // The list may outlive the title's heap object, which owns the table.
        if let Some(buffer) = host.strides_buffer() {
            list.keep(buffer);
        }
        // The pass itself once per frame: per list it ran up to 51 times a
        // frame over 81,000 views and 4,100 host copies, 18 s of every
        // frame (2026-11-24, run 11).
        // shortcut: what the title writes into such buffers between lists
        // of one frame is seen a frame late.
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        let frame = crate::frame::current();
        let last = if per_heap { &host.buffer_frame } else { &FRAME };
        if last.swap(frame, Ordering::Relaxed) == frame {
            return Some(gpu);
        }
        let started = std::time::Instant::now();
        let mut stage = crate::timeline::span("the heap pass: begun, or done here");
        if crate::host::aside::on() {
            let at = std::ptr::from_ref(heap) as usize;
            list.refreshes_coming(move || {
                crate::descriptor::with_heap(at, |heap| {
                    // The list retains the original stride buffer. A newly
                    // allocated heap at the same CPU address has another one.
                    heap.host()
                        .filter(|h| !per_heap || h.strides_gpu() == Some(gpu))
                        .map(|h| heap_buffer_pass(heap, h, frame))
                })
                    .flatten()
                    .unwrap_or_default()
            });
        } else {
            for (shadow, from, to) in heap_buffer_pass(heap, host, frame) {
                shadow.refresh(list, from, to - from);
            }
        }
        #[cfg(feature = "diagnostics")]
        let refreshed = std::time::Instant::now();
        stage.next("the heap pass: textures");
        self.heap_textures(list, heap, host);
        stage.end();
        #[cfg(feature = "diagnostics")]
        HEAP_SPLIT[2].fetch_add(refreshed.elapsed().as_nanos() as u64, Ordering::Relaxed);
        HEAP_BUFFER_PASSES.fetch_add(1, Ordering::Relaxed);
        HEAP_BUFFER_MICROS.fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        Some(gpu)
    }

    /// Runs the pass that uploads textures picked by index
    /// ([`State::heap_textures`]) where nothing has asked for it yet
    /// ([`early_budgets`]): once a frame for a few milliseconds, at the
    /// frame's first draw with a view heap set, and with a larger budget
    /// of its own before every draw whose pixel shader is one of the
    /// title's bake programs. The uploads are recorded into `list` ahead
    /// of the draw being bound, as the world's pass records them.
    fn early_textures(&self, list: &HostList, p: &HostPipeline, compute: bool) {
        let (early_ms, bake_ms) = early_budgets();
        if compute || (early_ms == 0 && bake_ms == 0) {
            return;
        }
        let bake = bake_ms > 0
            && p.stages.iter().any(|s| BAKE_PIXEL_SHADERS.contains(&s.shader.hash.as_str()));
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        // The milliseconds this frame's bake draws have taken so far: a
        // frame has several, and together they get `bake_ms`.
        static BAKED_MS: AtomicU64 = AtomicU64::new(0);
        let frame = crate::frame::current();
        let first = FRAME.swap(frame, Ordering::Relaxed) != frame;
        if first {
            BAKED_MS.store(0, Ordering::Relaxed);
        }
        let left = bake_ms.saturating_sub(BAKED_MS.load(Ordering::Relaxed));
        let budget = if bake && left > 0 {
            // What a bake may read must be there now: up to 2 GiB.
            (left, 2 << 30)
        } else if first && early_ms > 0 {
            (early_ms, 64 << 20)
        } else {
            return;
        };
        let Some(heap) = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())
        else {
            return;
        };
        let Some(host) = heap.host() else {
            return;
        };
        let bake = bake && left > 0;
        if bake && !first && bake_exact() {
            let (writes, noted) = host.texture_news();
            if !noted && BAKE_SERVED.load(Ordering::Relaxed) == writes + 1 {
                return;
            }
        }
        let n = EARLY_TEXTURE_PASSES[usize::from(bake)].fetch_add(1, Ordering::Relaxed) + 1;
        if bake && n.is_power_of_two() {
            let [slots, due, ..] = HEAP_TEXTURES_QUEUE.each_ref().map(|c| c.load(Ordering::Relaxed));
            tracing::info!(
                frame,
                bakes = n,
                queued_at_the_last_pass = slots,
                due_at_the_last_pass = due,
                uploaded_so_far = HEAP_TEXTURES.load(Ordering::Relaxed),
                "a draw of the title's decoration bake: textures picked by index are uploaded first (VICTORY_BAKE_TEXTURES_MS=0: not)"
            );
        }
        let began = std::time::Instant::now();
        PASS_BUDGET.set(Some((budget.0, budget.1, bake)));
        crate::texture::BAKING.set(bake && bake_exact());
        self.heap_textures(list, heap, host);
        crate::texture::BAKING.set(false);
        PASS_BUDGET.set(None);
        if bake {
            BAKED_MS.fetch_add(began.elapsed().as_millis() as u64, Ordering::Relaxed);
        }
    }

    /// The queue's side of the card accounting line
    /// (`crate::resource::card_accounting`, which says what the line
    /// holds): the slots that are due, by what their texture has on the
    /// card. Off unless `VICTORY_CARD_ACCOUNTING=1`; then at the first pass
    /// that finds the card without room, and every five seconds after it.
    /// Nothing is made, uploaded or counted as used here. For 18,000 due
    /// slots: 18,000 looks at a title slot and at the texture it views, a
    /// lock each, some milliseconds of the thread that records the frame.
    fn card_accounting(
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
        frame: u64,
        room: bool,
    ) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_CARD_ACCOUNTING").is_some_and(|v| v == "1")) {
            return;
        }
        // When the next line is due (0: none yet, the card has had room).
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let now = crate::host::now_ms().max(1);
        let next = NEXT.load(Ordering::Relaxed);
        // (With levels on demand the card may never be without room: the
        // lines then start with the first texture made that way.)
        let by_level = crate::tiles::STATS[4].load(Ordering::Relaxed) > 0;
        let due_now = if next == 0 { !room || by_level } else { now >= next };
        if !due_now || NEXT.compare_exchange(next, now + 5000, Ordering::Relaxed, Ordering::Relaxed).is_err() {
            return;
        }
        // Due slots; of them uploaded before; of them viewing nothing the
        // title fills; and the textures (each once) whose host copy is
        // alive, with their bytes on the card.
        let mut due = [0u64; 5];
        // Textures (each once) that never had a host copy, and ones whose
        // host copy was let go: where their memory is, and its bytes.
        let (mut never, mut gone) = (Vec::new(), Vec::new());
        let mut seen = std::collections::BTreeSet::new();
        for (index, uploaded) in host.texture_slots_all_due(frame) {
            due[0] += 1;
            due[1] += u64::from(uploaded);
            let state = match heap.handle(index).and_then(crate::descriptor::view) {
                Some(View::Placed(false, resource, desc)) if resource[0] != 1 => {
                    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                    match crate::resource::placed_known(address, &resource) {
                        Some(texture) => crate::resource::copy_state(texture),
                        // No title texture was made for it: the pass never
                        // got as far as making one.
                        None => Some((0, crate::resource::placed_bytes(&resource).unwrap_or(0), address)),
                    }
                }
                Some(View::Shader(object, _)) if crate::resource::title_fills(object as This) => {
                    crate::resource::copy_state(object as This)
                }
                _ => None,
            };
            let Some((state, bytes, memory)) = state else {
                due[2] += 1;
                continue;
            };
            if !seen.insert(memory) {
                continue;
            }
            match state {
                2 => {
                    due[3] += 1;
                    due[4] += bytes;
                }
                1 => gone.push((memory, bytes)),
                _ => never.push((memory, bytes)),
            }
        }
        crate::resource::card_accounting(room, due, never, gone);
    }

    /// The texture side of [`State::heap_buffers`]: textures the title fills
    /// itself (streamed pages, layout-library copies) whose views sit in the
    /// view heap are created (placed textures have no host texture until
    /// something reads them) and uploaded, as a table read would do, for
    /// shaders that pick them by a computed index. Within a budget of bytes
    /// per frame and in all; the rest waits for later lists and frames.
    /// The most recently written slots first (`TextureQueue::due`); slots
    /// draws read through tables are not in the queue.
    /// shortcut: uploaded once, and again only when the title rewrites the
    /// slot. A placed texture not all mapped yet is uploaded with what is
    /// there and looked at again (1, 2, 4, ... frames later, at most about
    /// a second): uploaded again when more of it is mapped. Pages mapped
    /// in place of others, and contents changed with no descriptor write,
    /// are missed (hook the page-mapping events for those).
    /// `VICTORY_HEAP_TEXTURES=0` turns it off.
    fn heap_textures(
        &self,
        list: &HostList,
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
    ) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_TEXTURES").is_none_or(|v| v != "0")) {
            return;
        }
        let entered = std::time::Instant::now();
        let memory = crate::host::host().and_then(|h| h.video_memory());
        // `VICTORY_TEXTURE_STAGE_MB` sets it: a backlog of tens of thousands of
        // textures (a scene's first minutes) then drains in fewer frames.
        static PER_FRAME_MB: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
        let asked = *PER_FRAME_MB.get_or_init(|| {
            std::env::var("VICTORY_TEXTURE_STAGE_MB").ok().and_then(|v| v.trim().parse::<u64>().ok())
        });
        let per_frame = match asked {
            Some(mb) => mb << 20,
            None => {
                let base = staging_budget_per_frame(memory.map(|[budget, ..]| budget));
                // (The memory budgets on a PC of limited RAM: 128 MiB at
                // 32 GiB, `crate::residency::staging_frame_cap`.)
                crate::residency::staging_frame_cap().map_or(base, |cap| base.min(cap))
            }
        };
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        static SPENT: AtomicU64 = AtomicU64::new(0);
        // The microseconds this frame's passes took, bakes apart
        // (`pass_ms`).
        static TOOK: AtomicU64 = AtomicU64::new(0);
        let frame = crate::frame::current();
        if FRAME.swap(frame, Ordering::Relaxed) != frame {
            SPENT.store(0, Ordering::Relaxed);
            PASS_EVER[2].fetch_max(TOOK.swap(0, Ordering::Relaxed), Ordering::Relaxed);
        }
        // No more of them are made while the card has no room
        // (`resource::room`): by what is alive now, not by what was ever
        // staged (4 GB in all, after which later textures stayed empty for
        // the run). The ones nothing names any more are let go, which
        // makes room again: so the slots are still looked at (the pass
        // returned here, and a slot whose texture had been streamed out
        // kept its host copy for as long as the card was full).
        say_rechecks(host, heap);
        let mut room = crate::resource::room(memory);
        // Bytes uploaded by this pass since the card was last asked
        // whether it has room: asked again every 32 MiB (a pass may upload
        // 192 MB and more, and one asking a pass let the queue run some
        // 400 MB past its line while the world loaded: run 193).
        let mut since_asked = 0u64;
        if !room {
            HEAP_TEXTURES_FULL.fetch_add(1, Ordering::Relaxed);
            once!("textures picked by index: the card has no room for more; they wait");
        }
        let mut refused = 0;
        // Room again: the slots held back while the card was full are due
        // now (`full_card_pass`).
        if room {
            host.texture_slots_room(frame);
        }
        // Slots whose texture's memory the runtime mapped, unmapped or
        // wrote since the last pass are due again.
        host.texture_slots_remapped(frame);
        host.texture_slots_short(frame);
        // The slots of textures whose first level with memory (levels on
        // demand), or whose host copy for one with more levels, changed since
        // the last pass are made again from it; those whose new view's upload
        // has run are made from that.
        host.texture_views_remade();
        host.texture_slots_flip();
        #[cfg(feature = "diagnostics")]
        crate::texture::refresh_trace::poll(host, heap, frame, |dir| texture_inventory(host, heap, dir, frame));
        // And with room, the textures whose upload left a held level
        // without the card's memory are uploaded again.
        if room {
            host.texture_slots_waiting(frame);
        }
        let baking = crate::texture::BAKING.get();
        let most_due = if baking { 1 << 16 } else { DUE_AT_MOST };
        let (mut due, census) = host.texture_slots_due(frame, most_due);
        // (Those that are due later after all that are due.)
        let on_time = due.len();
        if baking {
            let known: std::collections::HashSet<u32> = due.iter().map(|&(index, _)| index).collect();
            static AHEAD: AtomicU64 = AtomicU64::new(u64::MAX);
            let again = AHEAD.swap(frame, Ordering::Relaxed) == frame;
            let (ahead, _) = host.texture_slots_due(frame + BAKE_AHEAD[usize::from(again)], 1 << 16);
            due.extend(ahead.into_iter().filter(|(index, _)| !known.contains(index)));
        }
        HEAP_TEXTURES_WAITING.store(census[0], Ordering::Relaxed);
        for (count, now) in HEAP_TEXTURES_QUEUE.iter().zip(census) {
            count.store(now, Ordering::Relaxed);
        }
        // Where the card's memory is, and what the due slots would need
        // (`VICTORY_CARD_ACCOUNTING=1`; a line when the card first has no
        // room, and every five seconds after it).
        Self::card_accounting(heap, host, frame, room);
        // The frames in about four seconds, between 16 and 256: how long a
        // slot with nothing to upload waits at most for its next look. In
        // frames alone it was 120: four minutes at the opening cutscene's
        // half a frame per second, while the title streams by the clock.
        // (About a second before the runtime told of the memory it maps:
        // the looks are now only for what that does not tell.)
        static PASSED: AtomicU64 = AtomicU64::new(0);
        let now = crate::host::now_ms();
        let took = now.saturating_sub(PASSED.swap(now, Ordering::Relaxed)).max(1);
        // (`took` is since the last pass, of any heap and list: several a
        // frame, so this was often 256 frames, 13-18 s at 14-20 frames a
        // second; `VICTORY_TEXTURE_LOOK_MS` counts by the frame's time.)
        let most = match look_ms() {
            Some(ms) => (ms / frame_ms(frame, now)).clamp(1, 256),
            None => (4000 / took).clamp(16, 256),
        };
        // What a table entry of a texture a shader samples says.
        let sampled = UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 0,
            slot: 0,
        };
        // Also within a time per pass: the pass runs on a thread that
        // records the frame, and making and staging 192 MB of textures took
        // 1.6-2.2 s of each of the world's first twenty frames (run 20).
        // The rest waits for the next frames, as it does past the bytes.
        static SPAN_MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let span = std::time::Duration::from_millis(*SPAN_MS.get_or_init(|| {
            std::env::var("VICTORY_TEXTURE_STAGE_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(250)
        }));
        // A backlog (a scene's first minutes: 22,000 slots due, 2-3 minutes of black
        // surfaces at 192 MB a frame) gets three times the bytes and the time until it
        // drains; `VICTORY_TEXTURE_CATCHUP=0` keeps the plain budget.
        static CATCHUP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let catchup = *CATCHUP.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_CATCHUP").is_none_or(|v| v != "0"));
        let (per_frame, span) = if catchup && on_time >= 1024 { (per_frame * 3, span * 3) } else { (per_frame, span) };
        // A run made early (`State::early_textures`) has a budget of its
        // own: its bytes on top of what the frame has spent so far.
        // (Not `most`: that is the longest wait between looks, used below.)
        let (span, bytes_at_most) = match PASS_BUDGET.get() {
            Some((ms, bytes, _)) => {
                (std::time::Duration::from_millis(ms), SPENT.load(Ordering::Relaxed).saturating_add(bytes))
            }
            None => (span, per_frame),
        };
        // (`VICTORY_RESIDENCY=1`, codec-d/cool_fox: the frame's ceiling while
        // the system is short of memory, after the catch-up and early budgets;
        // not for a bake, which samples its textures at once.)
        let required = PASS_BUDGET.get().is_some_and(|(_, _, bake)| bake);
        let bytes_at_most = if required || asked.is_some() {
            bytes_at_most
        } else {
            crate::residency::prefetch_limit(
                bytes_at_most,
                crate::residency::pressured(),
                crate::residency::critical_commit(),
                crate::residency::limited_host_ram(),
                crate::texture::live_staging_bytes(),
            )
        };
        // The frame's time for these passes (`VICTORY_TEXTURE_PASS_MS`).
        let early = PASS_BUDGET.get().is_some();
        let asked_ms = pass_ms();
        let limit =
            pass_span(asked_ms, std::time::Duration::from_micros(TOOK.load(Ordering::Relaxed)), on_time, required || baking);
        if asked_ms != 0 && limit.is_none() && !required && !baking {
            PASS_TIMES[6].fetch_add(1, Ordering::Relaxed);
        }
        // With it, the slots in their turns: what a slot shows already
        // (with less than it should have, or its memory changed), then what
        // none shows yet, then the looks at textures uploaded whole (up to
        // four questions of the heap a due slot); ahead of them all, the
        // slots put off past the bound, the oldest first.
        let mut turns = Vec::new();
        // Something put off before, and this pass has no limit (the switch
        // went off, or a full list): the slots it takes are not put off any
        // more, and the backlog is said anew below.
        let pending = limit.is_none() && put_off_pending();
        // (A list cut at its most may leave out slots still due: those
        // keep what was noted of them.)
        let complete = on_time < most_due;
        if pending {
            PUT_OFF.lock().unwrap_or_else(|e| e.into_inner()).keep(host.id, &due[..on_time], complete);
        }
        if limit.is_some() {
            let turn = |index: u32| {
                let handle = heap.handle(index);
                let shows_this = handle.is_some_and(|handle| host.texture_slot_shows_this(index, handle));
                turn_of(
                    host.texture_slot_mapped(index) > 0,
                    host.texture_slot_checked(index).is_some(),
                    shows_this,
                    !shows_this && handle.is_some_and(|handle| host.texture_slot_shows_other(index, handle)),
                )
            };
            let ordered: Vec<(Turn, (u32, u64))> = due.iter().map(|&slot| (turn(slot.0), slot)).collect();
            let mut waiting = PUT_OFF.lock().unwrap_or_else(|e| e.into_inner());
            waiting.keep(host.id, &due, complete);
            let ordered = waiting.order(host.id, ordered, frame, crate::host::now_ms());
            drop(waiting);
            (turns, due) = ordered.into_iter().unzip();
        }
        let mut put_off = false;
        let began = std::time::Instant::now();
        BAKE_SERVED.store(0, Ordering::Relaxed);
        let mut served = true;
        let mut rechecks = recheck_metrics_on().then(RecheckMetrics::default);
        #[cfg(feature = "diagnostics")]
        use crate::texture::refresh_trace;
        #[cfg(feature = "diagnostics")]
        let selected = refresh_trace::selection(host);
        // The slot the pass took last, while put off slots are noted: no
        // longer put off once the pass is done with it (the next slot is
        // reached, or the loop ends but by a refusal of room).
        let mut taking: Option<u32> = None;
        let confirm = |taking: &mut Option<u32>| {
            if let Some(index) = taking.take() {
                PUT_OFF.lock().unwrap_or_else(|e| e.into_inner()).taken(host.id, index, frame, crate::host::now_ms());
            }
        };
        for (at, (index, write)) in due.into_iter().enumerate() {
            confirm(&mut taking);
            let elapsed = began.elapsed();
            if SPENT.load(Ordering::Relaxed) >= bytes_at_most || elapsed > span {
                served = false;
                break;
            }
            // Past the frame's time a slot stays due for the next frame's
            // pass, unless it shows its texture with less than it should
            // have or was put off as long as the bound allows.
            if let Some(limit) = limit {
                let now = crate::host::now_ms();
                let mut waiting = PUT_OFF.lock().unwrap_or_else(|e| e.into_inner());
                if !waiting.takes(host.id, (index, write), Some((turns[at], entered.elapsed() > limit)), frame, now) {
                    put_off = true;
                    served = false;
                    continue;
                }
                taking = Some(index);
            } else if pending {
                taking = Some(index);
            }
            LOOK_ENDS[0].fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            let selected = selected.filter(|s| s.slot == index && s.matches(index, heap.handle(index)));
            // A placed texture whose memory is not mapped (not streamed in
            // yet, or streamed out again: the heap keeps tens of thousands
            // of such views) gets no host texture; looked at again soon (a
            // title writes a texture's view before its pages are mapped,
            // and the pass runs early in a frame). One of which some is
            // mapped (a texture streaming in: its smaller mips lie at the
            // start of its memory and arrive first) is uploaded with what
            // is there, and again when more is. (It was uploaded again
            // every 120 frames, changed or not; and asked by its first
            // page alone, one whose first page is the one missing counted
            // as not there.)
            // A slot uploaded whole is looked at again a few times
            // (`RECHECK_FRAMES`): the title writes a texture's view, and
            // may fill the texture's memory itself only afterwards, with
            // no descriptor write and nothing from the runtime to tell of
            // it. The host copy then kept what the memory held at the
            // first look for the rest of the run. The look reads 48 KiB;
            // only a changed texture is uploaded again.
            // `VICTORY_HEAP_RECHECK=0`: uploaded once, as before.
            // One found changed by such a look is looked at in the next frame
            // again: the textures left that change unnoticed are ones the
            // title paints all the time through another view of their pages
            // (all their blocks are shown at other addresses too), and each
            // was shown four frames late, over and over.
            let mut again_in = RECHECK_FRAMES[0];
            let mut recheck_changed = false;
            if let Some((at, len, print, looks, uploaded)) = host.texture_slot_checked(index) {
                let started = rechecks.as_ref().map(|_| std::time::Instant::now());
                let current = crate::texture::fingerprint(at, len);
                if let (Some(metrics), Some(started)) = (rechecks.as_mut(), started) {
                    metrics.fingerprint(len, started.elapsed());
                }
                if current == print {
                    HEAP_TEXTURES_RECHECKED[0].fetch_add(1, Ordering::Relaxed);
                    match RECHECK_FRAMES.get(usize::from(looks) + 1) {
                        Some(wait) => {
                            host.texture_slot_recheck(index, write, frame + wait, (at, len), print, looks + 1, uploaded)
                        }
                        // Pages shown at other addresses too: looked at on,
                        // at a low rate (a write there may tell nothing here).
                        None if recheck_aliased() > 0
                            && !crate::inplace::shown_elsewhere(at as usize & !0xffff, (at + len) as usize).is_empty() =>
                        {
                            HEAP_TEXTURES_ALIASED_KEPT.fetch_add(1, Ordering::Relaxed);
                            host.texture_slot_recheck(index, write, frame + recheck_aliased(), (at, len), print, looks, uploaded)
                        }
                        None => host.texture_slot_done(index, write, None),
                    }
                    continue;
                }
                if recheck_soon() {
                    again_in = 1;
                }
                recheck_changed = rechecks.is_some();
                HEAP_TEXTURES_CHANGED_AT[usize::from(looks).min(4)].fetch_add(1, Ordering::Relaxed);
                // Whether its pages are the title's at other addresses
                // (looked up once, for the count and the warning).
                let elsewhere_now = crate::inplace::shown_elsewhere(at as usize & !0xffff, (at + len) as usize);
                if !elsewhere_now.is_empty() {
                    HEAP_TEXTURES_CHANGED_AT[5].fetch_add(1, Ordering::Relaxed);
                }
                let n = HEAP_TEXTURES_RECHECKED[1].fetch_add(1, Ordering::Relaxed);
                if n < 200 || n.is_multiple_of(1000) {
                    // Its pages the title's at other addresses too: what is
                    // written there is told of there alone.
                    let elsewhere = &elsewhere_now;
                    let first = heap.handle(index).and_then(crate::descriptor::view).map_or(0, |view| match view {
                        View::Placed(false, _, desc) => crate::resource::first_mip(&desc),
                        _ => 0,
                    });
                    tracing::warn!(
                        first_level = first,
                        blocks_shown_elsewhere = elsewhere.len(),
                        slot = index,
                        address = format_args!("{at:#x}"),
                        bytes = len,
                        frames_after_upload = frame.saturating_sub(uploaded),
                        looks,
                        changed = n + 1,
                        "a texture picked by index changed after its upload with nothing to tell of it: uploaded again"
                    );
                }
            }
            let mut partly = None;
            let mut there = None;
            if let Some(View::Placed(false, resource, desc)) = heap.handle(index).and_then(crate::descriptor::view) {
                let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                let first = crate::resource::first_mip(&desc);
                let len = crate::resource::placed_bytes_from(&resource, first).unwrap_or(1);
                let mapped = crate::texture::mapped_bytes(address as *const u8, len as usize);
                if mapped == 0 {
                    #[cfg(feature = "diagnostics")]
                    refresh_trace::waiting(selected, "source memory unmapped");
                    HEAP_TEXTURES_AWAY.fetch_add(1, Ordering::Relaxed);
                    // Streamed out: what the slot showed is let go.
                    host.texture_slot_gone(index);
                    host.texture_slot_later(index, write, frame, most);
                    continue;
                }
                host.texture_slot_here(index);
                there = Some(mapped);
                // Uploaded in part before and mapped whole now: it waits no more.
                if mapped >= len && crate::descriptor::host::awaiting_any() && host.texture_slot_mapped(index) > 0 {
                    crate::descriptor::host::not_waiting(address);
                }
                if mapped < len {
                    // A commit of the rest is noted (`VICTORY_PARTIAL_NOTICE`).
                    crate::descriptor::host::waiting_on(address, address + len, frame);
                    if mapped <= host.texture_slot_mapped(index) {
                        #[cfg(feature = "diagnostics")]
                        refresh_trace::waiting(selected, "source mapping incomplete");
                        HEAP_TEXTURES_PARTLY[0].fetch_add(1, Ordering::Relaxed);
                        host.texture_slot_later(index, write, frame, most);
                        continue;
                    }
                    if !crate::texture::committed(address as *const u8, 1) {
                        HEAP_TEXTURES_PARTLY[2].fetch_add(1, Ordering::Relaxed);
                    }
                    partly = Some(mapped);
                }
            }
            // A texture object the host renders to or writes holds the
            // host's own contents: nothing to bring up to date, and this
            // pass is no use of it (its host copy is made when something
            // uses it, and its slots then: `descriptor::make_waiting`).
            if let Some(View::Shader(object, _)) = heap.handle(index).and_then(crate::descriptor::view)
                && crate::resource::buffer_bytes(object as This).is_none()
                && !crate::resource::title_fills(object as This)
            {
                LOOK_ENDS[1].fetch_add(1, Ordering::Relaxed);
                host.texture_slot_done(index, write, None);
                continue;
            }
            // From here on a host texture is made: not without room. The
            // slot stays due.
            // Not so a slot already made from this very view: its host
            // texture exists, and uploading it again takes none of the
            // card's memory. It was refused all the same, so a texture the
            // title filled after its first upload kept its empty host copy
            // from the moment the card reached the line, which is the first
            // world frame in eight launches of nine: the same slots were
            // found changed again at every pass and never uploaded (run
            // 179: 33,000 such findings), and the main character's face
            // had its colour only in the launches that entered the world
            // under the line. `VICTORY_REUPLOAD_WHEN_FULL=0`: refused, as
            // before.
            // A slot that shows the texture by an earlier view of it (one
            // from another level) goes on doing so until the upload of what
            // the new one shows has run.
            let shows_other = !baking
                && crate::resource::held_only()
                && heap.handle(index).is_some_and(|handle| host.texture_slot_shows_other(index, handle));
            if !room {
                // (Or one that shows it by an earlier view whose host copy
                // holds every level the new one shows: the upload goes into
                // that copy, and no host texture is made. A copy that lacks
                // some is held back, as one to be made: showing it would
                // make a larger one, `resource::want_level`.)
                let has_its_texture = reupload_when_full()
                    && heap.handle(index).is_some_and(|handle| {
                        host.texture_slot_made_from(index, handle)
                            || (shows_other && same_view_publish() && same_view_covered(handle))
                    });
                if !has_its_texture {
                    #[cfg(feature = "diagnostics")]
                    refresh_trace::waiting(selected, "card memory budget refused host copy");
                    refused += 1;
                    // (Not taken: no room for it.)
                    taking = None;
                    if full_card_pass() {
                        // Held back for the frames of about four seconds
                        // (`most`), or until the card has room; the pass
                        // goes on, within a count that bounds one pass.
                        host.texture_slot_held(index, write, frame + most);
                        if refused > 1024 {
                            break;
                        }
                    } else if refused > 256 {
                        break;
                    }
                    continue;
                }
                let n = HEAP_TEXTURES_REUPLOADED_FULL.fetch_add(1, Ordering::Relaxed) + 1;
                if n == 1 || n.is_multiple_of(500) {
                    tracing::info!(
                        so_far = n,
                        slot = index,
                        "a texture already on the card is brought up to date although the card has no room for new ones"
                    );
                }
            }
            // (`VICTORY_RESIDENCY=1`: no new host texture or staging while
            // commit is short; after the unmapped slots above were let go.)
            if !crate::residency::admit_texture_pass(required) {
                #[cfg(feature = "diagnostics")]
                refresh_trace::waiting(selected, "commit budget deferred texture pass");
                served = false;
                taking = None;
                break;
            }
            // A slot that shows nothing of it yet, or something else, shows it
            // when the upload has run too.
            let late = !shows_other
                && !baking
                && crate::descriptor::host::show_after()
                && heap.handle(index).is_some_and(|handle| !host.texture_slot_made_from(index, handle));
            let view = heap.handle(index).and_then(|handle| {
                if shows_other || late { crate::descriptor::view(handle) } else { host.mirror(index, handle, true) }
            });
            let at_once = || {
                if late && let Some(handle) = heap.handle(index) {
                    let _ = host.mirror(index, handle, true);
                }
            };
            // Where nothing is to be uploaded: shown now, also by a slot
            // that shows the texture by an earlier view (no other pass
            // would make it: `same_view_publish`).
            let unmade = || {
                at_once();
                if shows_other
                    && same_view_publish()
                    && let Some(handle) = heap.handle(index)
                {
                    SAME_VIEWS_PUBLISHED.fetch_add(1, Ordering::Relaxed);
                    let _ = host.mirror(index, handle, true);
                }
            };
            let placed = view.as_ref().and_then(crate::descriptor::host::placed_texture);
            // (The memory budgets on, codec-d/cool_fox ab75ac3: a host
            // texture the card refused leaves the slot due, the pass stops.)
            let card_refused = || crate::residency::on() && crate::residency::upload_refused();
            if card_refused() {
                #[cfg(feature = "diagnostics")]
                refresh_trace::waiting(selected, "card allocation refused");
                served = false;
                taking = None;
                break;
            }
            let resource = match placed.as_ref().or(view.as_ref()) {
                Some(&View::Shader(resource, _)) => resource as This,
                _ => {
                    #[cfg(feature = "diagnostics")]
                    refresh_trace::waiting(selected, "no texture resource could be resolved");
                    LOOK_ENDS[3].fetch_add(1, Ordering::Relaxed);
                    unmade();
                    host.texture_slot_done(index, write, None);
                    continue;
                }
            };
            let texture = crate::resource::host_resource(resource);
            if card_refused() {
                #[cfg(feature = "diagnostics")]
                refresh_trace::waiting(selected, "card allocation refused");
                served = false;
                taking = None;
                break;
            }
            let title_fills = texture.is_some_and(crate::texture::title_written);
            if !title_fills {
                #[cfg(feature = "diagnostics")]
                refresh_trace::waiting(selected, "no title-filled copy");
                LOOK_ENDS[2].fetch_add(1, Ordering::Relaxed);
                unmade();
                // a render target, a depth or unordered access texture: the host's own
                host.texture_slot_done(index, write, None);
                continue;
            }
            // A texture that has a staging buffer now is one draws read
            // through a table: they upload it, and check it at every
            // submission that samples it.
            let tabled = crate::texture::is_staged(resource);
            // The host copy holds these very bytes: nothing to upload.
            let first = match (&placed, &view) {
                (Some(_), Some(View::Placed(_, _, desc))) => crate::resource::first_mip(desc),
                _ => 0,
            };
            let publication_source = (shows_other || late)
                .then(|| crate::descriptor::host::UploadSource::capture(resource, first))
                .flatten();
            #[cfg(feature = "diagnostics")]
            let forcing = selected.is_some();
            #[cfg(not(feature = "diagnostics"))]
            let forcing = false;
            let same = !forcing && !tabled && crate::texture::unchanged(resource, first);
            if same {
                if recheck_changed && let Some(metrics) = &mut rechecks {
                    metrics.changed_already_current += 1;
                }
                HEAP_TEXTURES_SAME.fetch_add(1, Ordering::Relaxed);
                if shows_other && let Some(handle) = heap.handle(index) {
                    let _ = host.mirror(index, handle, true);
                }
                // Its bytes are in, or on the way there in a list before.
                if late && texture.is_some_and(crate::pool::fresh) && !crate::texture::ahead::there(resource) {
                    if let Some(handle) = heap.handle(index) {
                        host.texture_slot_show_after(list, index, handle, publication_source);
                    }
                } else {
                    at_once();
                }
                let again = partly.map(|mapped| (frame + 1, mapped));
                let memory = if again.is_none() && heap_recheck() { crate::texture::title_span(resource, first) } else { None };
                match memory {
                    Some((at, len)) => {
                        let print = crate::texture::fingerprint(at, len);
                        host.texture_slot_recheck(index, write, frame + again_in, (at, len), print, 0, frame);
                    }
                    None => host.texture_slot_done(index, write, again),
                }
                continue;
            }
            // The first upload of a texture no list has used: on a queue of
            // its own, and the slot shows it as soon as that has run.
            let ahead = if late && !tabled && texture.is_some_and(crate::pool::fresh) {
                crate::texture::ahead::take(resource, first, there.filter(|_| partly.is_none()).unwrap_or(u64::MAX))
            } else {
                None
            };
            if let Some(ahead) = &ahead {
                use crate::texture::ahead::Taken;
                let (Taken::New(job) | Taken::Known(job)) = ahead;
                // (First in line if the slot showed another texture of its
                // kind and shows the neutral texture until it has run.)
                let hurry = heap.handle(index).is_some_and(|handle| host.texture_slot_show_ahead(job, index, handle));
                match ahead {
                    Taken::New(job) if hurry => crate::texture::ahead::hurry(job, false),
                    Taken::New(job) => crate::texture::ahead::send(job),
                    Taken::Known(job) if hurry => crate::texture::ahead::hurry(job, true),
                    Taken::Known(_) => {}
                }
            }
            if ahead.is_none() && card_refused() {
                served = false;
                taking = None;
                break;
            }
            let late = late && ahead.is_none();
            if let Some(view) = &view
                && ahead.is_none()
            {
                // (What was found mapped of it a moment ago is not asked
                // again, unless the host copy may need more.)
                crate::texture::PICKING.set(Some(there.filter(|_| partly.is_none()).unwrap_or(u64::MAX)));
                let _ = crate::residency::take_staging_deferred();
                #[cfg(feature = "diagnostics")]
                if let Some(selected) = selected.filter(|s| s.matches(index, heap.handle(index))) {
                    refresh_trace::requested(selected, resource as usize, || readable(list, sampled.kind, view));
                } else {
                    readable(list, sampled.kind, view);
                }
                #[cfg(not(feature = "diagnostics"))]
                readable(list, sampled.kind, view);
                crate::texture::PICKING.set(None);
            }
            // A staging buffer refused or put off (`crate::residency`) leaves
            // the slot due: marking it served would lose its only retry.
            if ahead.is_none()
                && (crate::residency::take_staging_deferred() || crate::residency::upload_refused())
            {
                #[cfg(feature = "diagnostics")]
                refresh_trace::waiting(selected, "staging allocation refused or deferred");
                served = false;
                taking = None;
                break;
            }
            #[cfg(feature = "diagnostics")]
            refresh_trace::waiting(selected, "no new prelude upload was queued");
            if let Some((since, waited, away)) = host.texture_slot_since(index) {
                use crate::texlate::{Kind, note};
                note(if waited { Kind::Waited } else { Kind::Ready }, since);
                note(Kind::Noticed, away);
            }
            if shows_other && let Some(handle) = heap.handle(index) {
                host.texture_slot_flip(list, index, handle, publication_source.clone());
            }
            if late && let Some(handle) = heap.handle(index) {
                host.texture_slot_show_after(list, index, handle, publication_source);
            }
            #[cfg(feature = "diagnostics")]
            if crate::book::on()
                && let Some(texture) = texture.filter(|t| crate::pool::fresh(t))
            {
                use windows::core::Interface;
                let raw = texture.as_raw() as usize;
                let asked = crate::host::submissions();
                list.defer_host(move || {
                    let (started, finished) = crate::host::submissions();
                    crate::book::note(raw, || {
                        format!(
                            "; upload for slot {index} recorded at submissions {asked:?}, sent as submission {started} (finished {finished}) at {:.3} s",
                            crate::host::now_ms() as f64 / 1e3
                        )
                    });
                });
            }
            // A texture view the host refuses removes the device: name it.
            static GONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !GONE.load(Ordering::Relaxed)
                && let Some(why) = crate::descriptor::host::device_removed()
            {
                GONE.store(true, Ordering::Relaxed);
                let text: String = format!("{view:?}").chars().take(300).collect();
                tracing::error!(why, slot = index, "the host device went while textures picked by index were made ready; last: {text}");
                crate::host::log_removal_context();
                return;
            }
            let (bytes, whole) = crate::texture::staged(resource, there.is_none()).unwrap_or((0, true));
            // Not all of it there: looked at again next frame, and from
            // then on as a slot with nothing new (a placed texture: until
            // more of it is mapped; a texture object at an address the
            // title mapped: again in 120 frames, as before).
            let again = match partly {
                Some(mapped) => Some((frame + 1, mapped)),
                None => (!whole).then_some((frame + 120, 0)),
            };
            if again.is_some() {
                HEAP_TEXTURES_PARTLY[1].fetch_add(1, Ordering::Relaxed);
            }
            if tabled {
                // Nothing was staged here, so nothing is counted or spent,
                // and the staging buffer stays: taking it away made the
                // next draw that reads the texture through a table stage,
                // detile and upload all of it once more.
                if recheck_changed && let Some(metrics) = &mut rechecks {
                    metrics.changed_tabled += 1;
                }
                HEAP_TEXTURES_TABLED.fetch_add(1, Ordering::Relaxed);
                host.texture_slot_done(index, write, again);
                continue;
            }
            if recheck_changed && let Some(metrics) = &mut rechecks {
                if ahead.is_some() {
                    metrics.changed_ahead += 1;
                } else if bytes != 0 {
                    metrics.changed_staged += 1;
                    metrics.changed_staged_bytes += bytes;
                }
            }
            // Uploaded: the list holds the staging buffer until it has run;
            // a table read, or the next look at a texture not all mapped
            // yet, makes it anew. (Kept for those until now: every partly
            // streamed texture of the heap held a staging buffer of its full
            // size for good.)
            let memory = if again.is_none() && heap_recheck() {
                crate::texture::staged_memory(resource)
            } else {
                None
            };
            crate::texture::unstage(resource);
            SPENT.fetch_add(bytes, Ordering::Relaxed);
            since_asked += bytes;
            if room && since_asked >= 32 << 20 {
                since_asked = 0;
                room = crate::resource::room(crate::host::host().and_then(|h| h.video_memory()));
            }
            HEAP_TEXTURE_BYTES.fetch_add(bytes, Ordering::Relaxed);
            HEAP_TEXTURES.fetch_add(1, Ordering::Relaxed);
            match memory {
                // Whole and uploaded: looked at again (see above).
                Some((at, len)) => {
                    let print = crate::texture::fingerprint(at, len);
                    host.texture_slot_recheck(index, write, frame + again_in, (at, len), print, 0, frame);
                }
                None => host.texture_slot_done(index, write, again),
            }
        }
        confirm(&mut taking);
        if baking && served {
            BAKE_SERVED.store(host.texture_news().0 + 1, Ordering::Relaxed);
        }
        if let Some(metrics) = rechecks {
            metrics.record();
        }
        if !required && !baking {
            let us = entered.elapsed().as_micros() as u64;
            TOOK.fetch_add(us, Ordering::Relaxed);
            let at = if early { 0 } else { 2 };
            PASS_TIMES[at].fetch_add(1, Ordering::Relaxed);
            PASS_TIMES[at + 1].fetch_add(us, Ordering::Relaxed);
            PASS_TIMES[4].fetch_max(us, Ordering::Relaxed);
            PASS_EVER[0].fetch_add(1, Ordering::Relaxed);
            PASS_EVER[1].fetch_add(us, Ordering::Relaxed);
            if put_off {
                PASS_TIMES[5].fetch_add(1, Ordering::Relaxed);
            }
        }
        // (Said anew by every pass that may have changed it.)
        if limit.is_some() || pending {
            let waiting = PUT_OFF.lock().unwrap_or_else(|e| e.into_inner());
            say_put_off(&waiting, frame, crate::host::now_ms());
        }
    }

    /// For the frame listing, after a dropped dispatch's line: its group
    /// counts and the compute root arguments it was recorded with (root
    /// constants as hex dwords, root views with the title buffer they
    /// point into). A program that does not translate has no bindings to
    /// list; these say which memory it would have read and written (the
    /// ray-tracing structure builder passes its buffers this way).
    #[cfg(feature = "diagnostics")]
    fn list_dropped_roots(&self, groups: [u32; 3]) {
        crate::capture::op(0, || {
            use std::fmt::Write;
            let [x, y, z] = groups;
            let mut text = format!("  its roots ({x}x{y}x{z}):");
            for (slot, root) in self.compute.iter().enumerate() {
                match root {
                    Root::None => {}
                    Root::Table(a) => {
                        let _ = write!(text, " {slot}=table {a:#x}");
                    }
                    Root::Constants(v) => {
                        let _ = write!(text, " {slot}=constants {:x?}", &v[..v.len().min(48)]);
                    }
                    Root::View(a) => {
                        let _ = write!(text, " {slot}=view {a:#x}");
                        match crate::shadow::extent(*a) {
                            Some((start, len)) => {
                                let _ = write!(text, " in buffer {start:#x}+{len:#x}");
                            }
                            None => text.push_str(" in no buffer"),
                        }
                    }
                }
            }
            text
        });
    }

    /// What the title has bound to draw into, for the line of the first draw
    /// with a stub pipeline (`crate::pipeline::unwritten_drew`), so that its
    /// pass can be told: how many targets, whether a depth texture, and the
    /// first viewport, all from this state's own records. Diagnostics builds
    /// add each target's and the depth texture's size and format (the
    /// host's number), read from the resources as `op_text` reads them;
    /// other builds follow no pointer of the title's here.
    fn bound_targets(&self) -> String {
        use std::fmt::Write;
        let mut text = format!(
            "{} targets, {}",
            self.targets.len(),
            if self.depth == 0 { "no depth texture" } else { "a depth texture" }
        );
        if let Some(v) = self.viewports.first() {
            let _ = write!(text, ", viewport {}x{} at {},{}", v.Width, v.Height, v.TopLeftX, v.TopLeftY);
        }
        #[cfg(feature = "diagnostics")]
        {
            let described = |t: usize| {
                crate::resource::host_made(t as This).map(|r| {
                    // SAFETY: a live resource.
                    let d = unsafe { r.GetDesc() };
                    format!("{}x{} format {}", d.Width, d.Height, d.Format.0)
                })
            };
            let targets: Vec<String> = self.targets.iter().filter_map(|&t| described(t)).collect();
            let _ = write!(text, ", targets {targets:?}, depth {:?}", described(self.depth));
        }
        text
    }
    /// Runs a dispatch on the host.
    pub(crate) fn dispatch(&mut self, list: &HostList, x: u32, y: u32, z: u32, flags: u32) {
        #[cfg(feature = "diagnostics")]
        list.begin_draw_input_trace();
        // It may write the arguments a window holds clamped.
        self.window = None;
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            drop_for(crate::drops::Dropped::Skipped);
            crate::pipeline::note_drop(self.pipeline as This);
            return;
        }
        // The ray-tracing structure builder's stages run all or none.
        if crate::pipeline::is_builder(self.pipeline as This) && !crate::pipeline::builder_runs() {
            drop_for(if crate::pipeline::builder_asked() {
                crate::drops::Dropped::BuilderResting
            } else {
                crate::drops::Dropped::BuilderOff
            });
            #[cfg(feature = "diagnostics")]
            {
                crate::pipeline::note_why("a stage of the ray-tracing structure builder, which is off".to_owned());
                self.list_dropped_roots([x, y, z]);
            }
            return;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            once!(
                pipeline = format_args!("{:#x}", self.pipeline),
                "a dispatch without a host pipeline dropped"
            );
            drop_for(missing_pipeline(self.pipeline, crate::pipeline::unwritten_kind::DISPATCH, || {
                "a dispatch".to_owned()
            }));
            #[cfg(feature = "diagnostics")]
            {
                crate::pipeline::note_drop(self.pipeline as This);
                self.list_dropped_roots([x, y, z]);
            }
            return;
        };
        if !p.compute {
            once!("a dispatch with a graphics pipeline");
            drop_for(crate::drops::Dropped::OtherKind);
            return;
        }
        if !self.bind(list, p, true) {
            drop_for(crate::drops::noted());
            // A stage of the structure builder that cannot be bound is a
            // dropped stage: the others stop too.
            if crate::pipeline::is_builder(self.pipeline as This) {
                crate::pipeline::builder_rests("one of its dispatches could not be bound");
            }
            return;
        }
        #[cfg(feature = "diagnostics")]
        list.note_op(|| self.op_text(format!("dispatch {x}x{y}x{z}"), true));
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_builder(self.pipeline as This) {
            crate::capture::op(list as *const _ as usize, || format!("builder {}", p.name));
            self.list_dropped_roots([x, y, z]);
        }
        // Counted in threads: whole groups of them, and the program is told
        // how many of the last one run, where it asks (its `bind` set that to
        // all of them).
        let size = (flags & THREAD_DIMENSIONS != 0 && thread_dimensions())
            .then(|| p.stages.first().and_then(|s| s.translated().threads))
            .flatten();
        let threads = [x, y, z];
        let [x, y, z] = size.map_or(threads, |size| dispatch_groups(threads, size));
        if size.is_some() {
            if !crate::pipeline::is_builder(self.pipeline as This) {
                once!(pipeline = p.name, "a dispatch counted in threads that is not the structure builder's");
            }
            if let Some((param, word)) = compute_word(p, victory_shader::emit::USER_DISPATCH_THREADS_X) {
                // SAFETY: an open list; the root signature has the word.
                unsafe { list.list.SetComputeRoot32BitConstant(param, threads[0], word) };
            }
        }
        // SAFETY: an open list with everything set.
        unsafe { list.list.Dispatch(x, y, z) };
        #[cfg(feature = "diagnostics")]
        self.trace_rr_dispatch(list, p, crate::rr_observe::Command::Dispatch([x, y, z]));
        self.buffers_written(list, p);
        DISPATCHED.fetch_add(1, Ordering::Relaxed);
        if let Some(role) = p.stages.first().and_then(|s| s.shader.ambient)
            && crate::ambient::on(role)
            && self.ambient(list, p, role)
        {
            self.host_pipeline = 0;
            self.host_roots[1] = 0;
        }
        if p.stages.first().and_then(|s| s.shader.ambient) == Some(crate::ambient::Role::Resolve)
            && crate::raygen::wanted()
            && self.ray_regeneration(list, p)
        {
            // (The denoiser set heaps, a root signature and a pipeline.)
            self.external_compute();
        }
        if p.stages.first().is_some_and(|s| s.shader.probe.is_some()) {
            self.light_probe(list, p, true);
        }
    }

    #[cfg(feature = "diagnostics")]
    fn trace_rr_dispatch(&self, list: &HostList, p: &HostPipeline, command: crate::rr_observe::Command) {
        if crate::rr_observe::enabled() && let Some(stage) = p.stages.first() {
            crate::rr_observe::record(
                stage.shader.ambient,
                &stage.shader.hash,
                list,
                command,
                &stage.translated().used,
                |slot, dwords| {
                    let Some(Root::Table(table)) = self.roots_ref(true).get(usize::from(slot)) else {
                        return None;
                    };
                    let handle = table.checked_add(u64::from(dwords) * 4)?;
                    let heap = self.heap_of(handle)?;
                    (!heap.samplers() && heap.handle(heap.index(handle)?) == Some(handle))
                        .then_some(handle)
                },
            );
        }
    }

    /// The stand-in for the indirect light after a dispatch of `p`
    /// (`crate::ambient`). Whether it recorded anything.
    fn ambient(&self, list: &HostList, p: &HostPipeline, role: crate::ambient::Role) -> bool {
        use crate::ambient::{AIR, DEPTH, LIGHT, RADIANCE, Role, Views};
        let Some(t) = p.stages.first().map(|s| s.translated()) else {
            return false;
        };
        let entry = |kind: ResourceType, at: (u8, u32)| self.table_view(t, true, kind, at);
        let at = match role {
            Role::Resolve => LIGHT,
            Role::Radiance => RADIANCE,
            Role::Air => AIR,
        };
        let image = entry(ResourceType::Uav, at);
        let depth = match role {
            Role::Resolve if crate::ambient::depth_plane() => self.resolve_depth(t),
            Role::Resolve => entry(ResourceType::Srv, DEPTH),
            Role::Radiance | Role::Air => image,
        };
        let (Some((of, image)), Some((seen, depth))) = (image, depth) else {
            once!(?role, "no stand-in for the indirect light: other tables");
            return false;
        };
        // (R32_UINT holding R9G9B9E5; R11G11B10_FLOAT.)
        let format = if role == Role::Resolve { 42 } else { 26 };
        let volume = of.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        if of.Format.0 != format || (seen.Width, seen.Height) != (of.Width, of.Height) || volume != (role == Role::Air) {
            once!(?role, format = of.Format.0, "no stand-in for the indirect light: another image");
            return false;
        }
        crate::ambient::after(list, role, &Views {
            image,
            depth,
            size: [of.Width as u32, of.Height],
            slices: u32::from(of.DepthOrArraySize),
        })
    }

    /// FidelityFX Ray Regeneration after the title's resolve of its diffuse
    /// indirect light (`crate::raygen`), with the motion vectors of its last
    /// FSR upscaling. Whether it recorded anything.
    fn ray_regeneration(&self, list: &HostList, p: &HostPipeline) -> bool {
        use crate::ambient::LIGHT;
        let Some(t) = p.stages.first().map(|s| s.translated()) else {
            return false;
        };
        // (The depth plane, checked by its view's format; never the stencil
        // plane the earlier (0, 464) was.)
        let (Some((of, light)), Some((seen, depth))) = (
            self.table_view(t, true, ResourceType::Uav, LIGHT),
            self.resolve_depth(t),
        ) else {
            once!("no Ray Regeneration: the resolve's light and depth are not where they were");
            return false;
        };
        // (R32_UINT holding R9G9B9E5.)
        if of.Format.0 != 42 || (seen.Width, seen.Height) != (of.Width, of.Height) {
            once!(format = of.Format.0, "no Ray Regeneration: the resolve wrote another image");
            return false;
        }
        let size = [of.Width as u32, of.Height];
        let Some(upscaled) = crate::raygen::last_upscaled() else {
            once!("no Ray Regeneration until the title's first FSR upscaling (its motion vectors)");
            return false;
        };
        if upscaled.render_size != size {
            once!(?size, render = ?upscaled.render_size, "Ray Regeneration: the resolve's light is not at the upscaler's render size");
        }
        let Some(heap) = (self.heaps[0] != 0)
            .then(|| crate::descriptor::heap(self.heaps[0] as This).host().map(|h| h.heap.clone()))
            .flatten()
        else {
            return false;
        };
        // The title's motion vectors, read by the denoiser on this list.
        let motion = upscaled.motion as This;
        let Some(texture) = crate::resource::host_resource(motion).cloned() else {
            once!("no Ray Regeneration: the upscaler's motion vectors have no host texture");
            return false;
        };
        // SAFETY: a plain query of a live texture.
        let desc = unsafe { texture.GetDesc() };
        let Some(format) = crate::raygen::motion_format(desc.Format) else {
            once!(format = desc.Format.0, "no Ray Regeneration: motion vectors of another format");
            return false;
        };
        if desc.Width < u64::from(size[0]) || desc.Height < size[1] {
            once!(?size, width = desc.Width, height = desc.Height, "no Ray Regeneration: motion vectors smaller than the light");
            return false;
        }
        // As an input of the title's upscaling is made ready
        // (`external::Recording::prepare_input`): aliases, uploads of what
        // the title wrote, depth twins.
        let aliased = crate::resource::alias_of(motion).is_some_and(|source| crate::texture::alias(list, motion, source.get()));
        if !aliased && crate::texture::title_written(&texture) {
            crate::texture::upload_from(list, motion, 0);
        }
        list.twin_use(motion, false, false);
        crate::list::ensure_state(list, motion, crate::raygen::HOST_READ);
        if crate::host::legal_state(&texture, crate::raygen::HOST_READ) != crate::raygen::HOST_READ {
            once!("no Ray Regeneration: the motion vectors cannot be read by shaders");
            return false;
        }
        list.keep(&texture);
        // The upscaler's vectors times its scale are render pixels to the
        // previous frame; the denoiser wants UV.
        let render = upscaled.render_size.map(|v| v.max(1) as f32);
        let inputs = crate::raygen::Inputs {
            light,
            depth,
            heap: &heap,
            size,
            motion: &texture,
            motion_format: format,
            motion_scale: [upscaled.motion_scale[0] / render[0], upscaled.motion_scale[1] / render[1]],
            camera: crate::raygen::Camera::of(Some(&upscaled)),
            frame: crate::queue::presents_asked() + 1,
            reset: upscaled.reset,
        };
        let Some(host) = crate::host::host() else {
            return false;
        };
        crate::raygen::denoise(&host.device, &list.list, &inputs)
    }

    /// The title's depth at its resolve of the indirect light: the view at
    /// [`crate::ambient::DEPTH_PLANE`] if its own format reads a depth plane,
    /// else the one at [`crate::ambient::DEPTH`] if its does; none if neither
    /// (said once, with the formats).
    fn resolve_depth(&self, t: &crate::pipeline::Translated) -> Option<(D3D12_RESOURCE_DESC, D3D12_GPU_DESCRIPTOR_HANDLE)> {
        use crate::ambient::{DEPTH, DEPTH_PLANE, reads_depth};
        use crate::ambient::{depth_plane_view, holds_depth};
        let view = |(slot, offset): (u8, u32)| {
            let Some(Root::Table(table)) = self.roots_ref(true).get(usize::from(slot)) else {
                return None;
            };
            match crate::descriptor::view(table + u64::from(offset) * 4)? {
                View::Shader(_, Some(desc)) => Some(desc),
                _ => None,
            }
        };
        let mut seen = Vec::new();
        for at in [DEPTH_PLANE, DEPTH] {
            let desc = view(at);
            seen.push((at, desc.map(|d| (d[0], d[1], d[6]))));
            // The view: a 2D depth plane from its top mip; the resource:
            // one that holds depth. A candidate that fails either, or whose
            // view the host cannot give, leaves the next one to be tried.
            if !desc.is_some_and(|d| depth_plane_view(&d) && reads_depth(d[0])) {
                continue;
            }
            if let Some(found) = self.table_view(t, true, ResourceType::Srv, at)
                && holds_depth(found.0.Format.0 as u32)
            {
                return Some(found);
            }
        }
        once!(?seen, "the resolve's depth: no view of a 2D depth plane at (0, 688) or (0, 464) (format, dimension, plane)");
        None
    }

    /// The view a shader of the bound pipeline reads through a table, at
    /// (root parameter, dwords into the table): its texture's or buffer's
    /// description and its place in the bound view heap. Tables made afresh
    /// for the draw are found where they were made (`ambient_tables`).
    fn table_view(
        &self,
        t: &crate::pipeline::Translated,
        compute: bool,
        kind: ResourceType,
        (slot, offset): (u8, u32),
    ) -> Option<(D3D12_RESOURCE_DESC, D3D12_GPU_DESCRIPTOR_HANDLE)> {
        let heap = (self.heaps[0] != 0).then(|| crate::descriptor::heap(self.heaps[0] as This).host()).flatten()?;
        t.used.iter().find(|u| {
            u.kind == kind && u.root == RootType::Table && (u.slot, u.table_offset_dwords) == (slot, offset)
        })?;
        let Some(Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
            return None;
        };
        let resource = match crate::descriptor::view(table + u64::from(offset) * 4)? {
            View::Shader(r, _) | View::Unordered(r, ..) => r,
            _ => return None,
        };
        let start = match self.ambient_tables.iter().find(|m| m.0 == slot) {
            Some(m) => m.1,
            None => self.user_value(compute, slot, RootType::Table, 0),
        };
        let host = crate::resource::host_resource(resource as This)?;
        // SAFETY: a live resource.
        let desc = unsafe { host.GetDesc() };
        Some((desc, heap.gpu_handle((start + offset * 4) / 32)))
    }

    /// The place in the bound view heap of the view a shader of the bound
    /// pipeline reads through a table at (root parameter, dwords into the
    /// table), whatever it views (buffers too).
    fn table_handle(
        &self,
        t: &crate::pipeline::Translated,
        compute: bool,
        kind: ResourceType,
        (slot, offset): (u8, u32),
    ) -> Option<D3D12_GPU_DESCRIPTOR_HANDLE> {
        let heap = (self.heaps[0] != 0).then(|| crate::descriptor::heap(self.heaps[0] as This).host()).flatten()?;
        t.used.iter().find(|u| {
            u.kind == kind && u.root == RootType::Table && (u.slot, u.table_offset_dwords) == (slot, offset)
        })?;
        let start = match self.ambient_tables.iter().find(|m| m.0 == slot) {
            Some(m) => m.1,
            None => self.user_value(compute, slot, RootType::Table, 0),
        };
        Some(heap.gpu_handle((start + offset * 4) / 32))
    }

    /// The light probe after a draw or dispatch (`crate::lightprobe`).
    fn light_probe(&mut self, list: &HostList, p: &HostPipeline, compute: bool) {
        use crate::lightprobe::{AVERAGE, BEFORE, LUX_IN, LUX_OUT, Role};
        let Some(stage) = p.stages.iter().find(|s| s.shader.probe.is_some()) else {
            return;
        };
        let t = stage.translated();
        let done = match (stage.shader.probe, compute) {
            (Some(Role::Exposure), false) => match (
                self.table_handle(t, false, ResourceType::Srv, AVERAGE),
                self.table_handle(t, false, ResourceType::Srv, BEFORE),
            ) {
                (Some(a), Some(b)) => crate::lightprobe::after_exposure(list, a, b),
                _ => {
                    once!("light probe: the exposure program's inputs are not where they were");
                    false
                }
            },
            (Some(Role::Lux), true) => match (
                self.table_handle(t, true, ResourceType::Srv, LUX_IN),
                self.table_handle(t, true, ResourceType::Uav, LUX_OUT),
            ) {
                (Some(a), Some(b)) => crate::lightprobe::after_lux(list, a, b),
                _ => {
                    once!("light probe: the lux program's views are not where they were");
                    false
                }
            },
            _ => false,
        };
        if done {
            self.host_pipeline = 0;
            self.host_roots[1] = 0;
        }
    }

    /// What a draw or dispatch runs, for the device-removed report
    /// (diagnostics): the pipeline, then per stage the user data it gets
    /// (with the view at that heap index, if one is), the host addresses
    /// of its root views and the views its tables name.
    #[cfg(feature = "diagnostics")]
    fn op_text(&self, kind: String, compute: bool) -> String {
        use std::fmt::Write;
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return kind;
        };
        let mut text = format!("{kind} {}", p.name);
        // What it draws into (a dispatch writes through its views below).
        if !compute {
            let described = |t: usize| {
                crate::resource::host_made(t as This).map(|r| {
                    // SAFETY: a live resource.
                    let d = unsafe { r.GetDesc() };
                    format!("{t:#x} {}x{} f{}", d.Width, d.Height, d.Format.0)
                })
            };
            let targets: Vec<String> = self.targets.iter().filter_map(|&t| described(t)).collect();
            let _ = write!(text, " targets {targets:?} depth {:?} state [{}]", described(self.depth), p.state);
            // The title's scissor and viewport at this draw (the first of
            // each): the title draws what it sees through a
            // portal (a window, from inside a room) under the portal's
            // rectangle, and the listing did not say which draws those are.
            if let Some(r) = self.scissors.first() {
                let _ = write!(text, " scissor [{} {} {} {}]", r.left, r.top, r.right, r.bottom);
            }
            if let Some(v) = self.viewports.first() {
                let _ = write!(
                    text,
                    " viewport [{} {} {} {} depth {}..{}]",
                    v.TopLeftX, v.TopLeftY, v.Width, v.Height, v.MinDepth, v.MaxDepth
                );
            }
        }
        let views = (self.heaps[0] != 0)
            .then(|| crate::descriptor::heap(self.heaps[0] as This).host())
            .flatten();
        for stage in &p.stages {
            let t = stage.translated();
            let _ = write!(text, " | {}:", stage.shader.hash);
            for u in &t.host.user_data {
                let v = match u.root {
                    RootType::Other(kind) => self.host_word(compute, kind, u.slot, u.dword, None),
                    _ => self.user_value(compute, u.slot, u.root, u.dword),
                };
                let _ = write!(text, " u{}={v:#x}", u.index);
                let index = if u.root == RootType::Table { v / 32 } else { v };
                if let Some(slot) = views.and_then(|h| h.describe_slot(index)) {
                    let _ = write!(text, " [heap {index}: {slot}]");
                }
            }
            for &(slot, _) in stage.root_cbvs.iter().chain(&stage.root_srvs).chain(&stage.root_uavs) {
                if let Some(Root::View(address)) = self.roots_ref(compute).get(usize::from(slot)) {
                    let host = crate::shadow::find(*address, 1)
                        .map(|s| (s.gpu(*address), s.left(*address)));
                    let _ = write!(text, " root{slot}={address:#x} host {host:#x?}");
                }
            }
        }
        let _ = write!(text, " tables {:?}", self.reads(compute));
        if !compute && !list_slots().is_empty() {
            text.push_str(&self.slots_text());
        }
        text
    }

    /// For the frame listing, after a draw whose shader `VICTORY_LIST_SLOTS`
    /// names: the heap slots it will pick textures from by index, and what
    /// the title and the host hold there (one `~slot` line each), with the
    /// words they were read from (`~raw` lines, to decode offline what is
    /// not decoded here).
    ///
    /// Where the slots are, for the title's character shaders
    /// (`PS_DeferredPedTexturedNC`, from their native code): in the small
    /// buffers and constants of the draw's own table (every word of those
    /// that names a texture view gets a line); in the material record, at
    /// the byte offset the draw's constants (table 1, dword 56) hold at
    /// 0x1c, of the buffer at table 0, dword 160; and in the record at the
    /// byte offset the second root constant holds of the buffer at table 0,
    /// dword 688. A word that is a small number by chance and names a
    /// texture gets a line too.
    #[cfg(feature = "diagnostics")]
    fn slots_text(&self) -> String {
        use std::fmt::Write;
        const MATERIALS: u32 = 160;
        const GLOBAL: u32 = 688;
        const DRAW_CONSTANTS: u32 = 56;
        let wanted = list_slots();
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return String::new();
        };
        let Some(stage) = p.stages.iter().find(|s| wanted.iter().any(|w| s.shader.hash.starts_with(w.as_str())))
        else {
            return String::new();
        };
        let Some(heap) = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())
        else {
            return String::new();
        };
        let t = stage.translated();
        let mut text = String::new();
        let entry = |slot: u8, dwords: u32| -> Option<View> {
            let Some(Root::Table(table)) = self.roots_ref(false).get(usize::from(slot)) else {
                return None;
            };
            crate::descriptor::view(table + u64::from(dwords) * 4)
        };
        let mut material = None;
        for u in t.used.iter().filter(|u| u.root == RootType::Table && u.kind != ResourceType::Sampler) {
            let label = format!("s{}+{}", u.slot, u.table_offset_dwords);
            let Some(view) = entry(u.slot, u.table_offset_dwords) else {
                let _ = write!(text, "\n    ~table {label} no view");
                continue;
            };
            let range = match &view {
                View::Constant(address, size) => Some((*address, u64::from(*size))),
                other => crate::descriptor::host::buffer_range(other),
            };
            match range {
                // A small buffer or constants: its words.
                Some((address, len)) if len <= 2048 => {
                    Self::slot_words(&mut text, heap, &label, address, len as usize);
                    if u.slot == 1 && u.table_offset_dwords == DRAW_CONSTANTS && len >= 0x20 {
                        let mut word = [0u8; 4];
                        if crate::host::read_into((address + 0x1c) as *const u8, &mut word) {
                            material = Some(u32::from_le_bytes(word));
                        }
                    }
                }
                Some(_) => {}
                // A texture read through the table: the title slot it sits in.
                None => {
                    let Some(Root::Table(table)) = self.roots_ref(false).get(usize::from(u.slot)) else {
                        continue;
                    };
                    match heap.index(table + u64::from(u.table_offset_dwords) * 4) {
                        Some(index) => text.push_str(&Self::slot_line(heap, &format!("table:{label}"), 0, index)),
                        None => {
                            let _ = write!(text, "\n    ~table {label} title=[{}]", view_state(Some(&view)));
                        }
                    }
                }
            }
        }
        let uses = |slot: u8, dwords: u32| {
            t.used.iter().any(|u| u.root == RootType::Table && u.slot == slot && u.table_offset_dwords == dwords)
        };
        if let Some(at) = material
            && uses(0, MATERIALS)
            && let Some((base, len)) = entry(0, MATERIALS).as_ref().and_then(crate::descriptor::host::buffer_range)
        {
            let at = u64::from(at);
            let _ = write!(text, "\n    ~material record at {at:#x} of the buffer at {base:#x} bytes {len}");
            if at + 64 <= len {
                Self::slot_words(&mut text, heap, "M", base + at, 64);
            }
            if at + 1936 + 512 <= len {
                Self::slot_words(&mut text, heap, "M+1936", base + at + 1936, 512);
            }
        }
        if uses(0, GLOBAL)
            && let Some(slot) = t.used.iter().find(|u| u.root == RootType::Constants).map(|u| u.slot)
            && let Some(Root::Constants(words)) = self.roots_ref(false).get(usize::from(slot))
            && let Some(&at) = words.get(1)
            && let Some((base, len)) = entry(0, GLOBAL).as_ref().and_then(crate::descriptor::host::buffer_range)
        {
            let at = u64::from(at);
            let _ = write!(text, "\n    ~root constants {words:08x?}: record at {at:#x} of the buffer at {base:#x} bytes {len}");
            if at + 64 <= len {
                Self::slot_words(&mut text, heap, "G", base + at, 64);
            }
        }
        text
    }

    /// Up to 512 bytes of title memory at `address` as hex words (a `~raw`
    /// line), and a `~slot` line for every word of them that names a
    /// texture view in `heap`.
    #[cfg(feature = "diagnostics")]
    fn slot_words(text: &mut String, heap: &crate::descriptor::Heap, label: &str, address: u64, len: usize) {
        use std::fmt::Write;
        let mut bytes = vec![0u8; len.min(512) & !3];
        if bytes.is_empty() || !crate::host::read_into(address as *const u8, &mut bytes) {
            let _ = write!(text, "\n    ~raw {label} at {address:#x} bytes {len}: unreadable");
            return;
        }
        let words: Vec<u32> =
            bytes.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect();
        let _ = write!(text, "\n    ~raw {label} at {address:#x} bytes {len}:");
        for w in &words {
            let _ = write!(text, " {w:08x}");
        }
        for (i, &index) in words.iter().enumerate() {
            let names = index != 0
                && heap
                    .handle(index)
                    .and_then(crate::descriptor::view)
                    .as_ref()
                    .is_some_and(crate::descriptor::host::is_texture_view);
            if names {
                text.push_str(&Self::slot_line(heap, label, i * 4, index));
            }
        }
    }

    /// One `~slot` line: where the slot number was read (`from`, byte
    /// `at`), what the title's heap holds in slot `index` with the state
    /// of that texture ([`view_state`]), what the host slot was made from,
    /// and what the queue of textures picked by index knows of it.
    #[cfg(feature = "diagnostics")]
    fn slot_line(heap: &crate::descriptor::Heap, from: &str, at: usize, index: u32) -> String {
        let title = heap.handle(index).and_then(crate::descriptor::view);
        let host: String = heap
            .host()
            .and_then(|h| h.describe_slot(index))
            .unwrap_or_else(|| "none".into())
            .chars()
            .take(90)
            .collect();
        let queue = match heap.host() {
            Some(h) => h.texture_slot_state(index, crate::frame::current()),
            None => "no host heap".into(),
        };
        format!(
            "\n    ~slot from={from}+{at:#x} slot={index} title=[{}] host=[{host}] queue=[{queue}]",
            view_state(title.as_ref())
        )
    }

    /// A mesh draw under `VICTORY_MESH_TEST=scissor` rasterises one pixel:
    /// the scissors before it (`on`), the title's after it.
    fn mesh_scissor(&self, list: &HostList, on: bool) {
        if mesh_test() != 2 {
            return;
        }
        if on {
            let one = RECT { left: 0, top: 0, right: 1, bottom: 1 };
            crate::draw::scissors(list, &vec![one; self.scissors.len().max(1)]);
        } else if !self.scissors.is_empty() {
            crate::draw::scissors(list, &self.scissors);
        }
    }

    /// Runs a mesh dispatch of `x` groups on the host (the title's mesh
    /// programs are one-dimensional).
    pub(crate) fn dispatch_mesh(&mut self, list: &HostList, x: u32) {
        #[cfg(feature = "diagnostics")]
        list.begin_draw_input_trace();
        self.window = None;
        #[cfg(feature = "diagnostics")]
        self.trace("mesh", x, 0);
        crate::drops::clear();
        let ran = (mesh_test() != 1 && mesh_kept(self.pipeline)
            || crate::drops::fail(crate::drops::Dropped::MeshTest))
            && self.prepare_for(list, false, true)
            && match list.list.cast::<ID3D12GraphicsCommandList6>() {
                Ok(l6) => {
                    #[cfg(feature = "diagnostics")]
                    list.note_op(|| self.op_text(format!("mesh {x}"), false));
                    self.mesh_scissor(list, true);
                    #[cfg(feature = "diagnostics")]
                    if let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) {
                        list.ran_indirect(p.pso.as_raw() as usize, &p.name, crate::host::indirects::DIRECT, x, &self.user);
                    }
                    // (The host takes 65,535 groups in a dimension: more is
                    // undefined there.)
                    if x > 65_535 {
                        once!(x, "a mesh dispatch of more groups than the host takes: cut");
                    }
                    // SAFETY: an open list with everything set.
                    unsafe { l6.DispatchMesh(x.min(65_535), 1, 1) };
                    self.drew(list, crate::pipeline::host_pipeline(self.pipeline as This));
                    self.mesh_scissor(list, false);
                    DRAWN.fetch_add(1, Ordering::Relaxed);
                    true
                }
                Err(_) => crate::drops::fail(crate::drops::Dropped::NoMeshList),
            };
        if !ran {
            drop_for(crate::drops::noted());
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }

    /// The walls trace (`crate::host::walls_trace`): one log line per
    /// frame with the draws of its main pass (four or more colour targets)
    /// by scissor rectangle, and how often each of the title's culling
    /// programs was dispatched. The title clips what it draws
    /// through a window or door to that opening's rectangle while it holds
    /// the camera to be in a room (run 182, frame 1529: 1,386 draws under
    /// `531 0 1789 1337`); in a launch without the room's walls the same
    /// shot has no such rectangle (run 187, frame 1414). The line shows
    /// the frame in which that changes.
    fn walls_census(&self, p: &HostPipeline, compute: bool) {
        const CULL: [(&str, &str); 9] = [
            ("55679a0547649d0b", "tree"),
            ("89d08e561897d4e5", "tree_imposter"),
            ("9209777e8face9dd", "grass"),
            ("17af15c4015cb4b6", "prop"),
            ("fdd56d97a806bcca", "prop_nocull"),
            ("42f717f1b4d18e94", "simple"),
            ("1c4b3c0547e3e6fa", "slod"),
            ("9146291b38ea9ce1", "meshlet_args"),
            ("42683eebec081520", "depth_pyramid_cpu_occlusion"),
        ];
        type Census = (u64, std::collections::BTreeMap<[i32; 4], u32>, [u32; 9]);
        static CENSUS: std::sync::Mutex<Census> =
            std::sync::Mutex::new((u64::MAX, std::collections::BTreeMap::new(), [0; 9]));
        let frame = crate::frame::current();
        let mut census = CENSUS.lock().unwrap_or_else(|e| e.into_inner());
        if census.0 != frame {
            let draws: u32 = census.1.values().sum();
            if draws > 0 {
                let mut rects: Vec<([i32; 4], u32)> = census.1.iter().map(|(r, n)| (*r, *n)).collect();
                rects.sort_unstable_by_key(|r| std::cmp::Reverse(r.1));
                let scissors: Vec<String> = rects
                    .iter()
                    .take(5)
                    .map(|(r, n)| format!("{} {} {} {} x{n}", r[0], r[1], r[2], r[3]))
                    .collect();
                let counts = census.2;
                let culling: Vec<String> = CULL
                    .iter()
                    .zip(counts)
                    .filter(|(_, n)| *n > 0)
                    .map(|(c, n)| format!("{}={n}", c.1))
                    .collect();
                tracing::info!(
                    frame = census.0,
                    main_pass_draws = draws,
                    rectangles = rects.len(),
                    scissors = ?scissors,
                    culling = ?culling,
                    "walls trace: the frame's main pass by scissor rectangle, and its culling dispatches"
                );
            }
            census.0 = frame;
            census.1.clear();
            census.2 = [0; 9];
        }
        if compute {
            for (i, c) in CULL.iter().enumerate() {
                if p.stages.iter().any(|s| s.shader.hash.as_str() == c.0) {
                    census.2[i] += 1;
                }
            }
        } else if self.targets.iter().filter(|&&t| t != 0).count() >= 4 {
            let r = self.scissors.first().map_or([0; 4], |r| [r.left, r.top, r.right, r.bottom]);
            *census.1.entry(r).or_insert(0) += 1;
        }
    }

    fn roots_ref(&self, compute: bool) -> &Vec<Root> {
        if compute {
            &self.compute
        } else {
            &self.graphics
        }
    }

    fn table_entry(&self, list: &HostList, u: &UsedResource, compute: bool) {
        let Some(Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
            return;
        };
        let handle = table + u64::from(u.table_offset_dwords) * 4;
        let Some(heap) = self.heap_of(handle) else {
            return;
        };
        let (Some(host), Some(index)) = (heap.host(), heap.index(handle)) else {
            return;
        };
        if let Some(view) = host.mirror(index, handle, true) {
            readable(list, u.kind, &view);
            // Up to date by this draw: not the texture pass's to make.
            if crate::descriptor::host::is_texture_view(&view) {
                host.texture_slot_tabled(index, true);
            } else {
                host.slot_tabled(index);
            }
        }
    }

    /// The descriptors a shader reads through tables. Tables holding a
    /// constant buffer are made afresh for the draw in dynamic slots, with
    /// the constant data copied to upload memory when the list is
    /// submitted: the host wants constant buffers 256-byte aligned, the
    /// console only 16. Returns those tables' new byte offsets by root
    /// parameter; the other tables' slots are made from the title's.
    ///
    /// Within a list, the same table holding the same descriptors is made
    /// once: its constant data is copied at submission either way, and the
    /// big tables the world binds would otherwise take hundreds of slots per
    /// draw, wrapping the dynamic slots onto lists not yet submitted.
    pub(crate) fn tables(
        &mut self,
        list: &HostList,
        plan: &TablePlan,
        compute: bool,
    ) -> Few<(u8, u32), 16> {
        let mut fresh = [0u64; 4];
        let selected_slot = |mask: &[u64; 4], slot: u8| mask[usize::from(slot / 64)] & (1u64 << (slot % 64)) != 0;
        for group in &plan.groups {
            let slot = group.slot;
            let needs_snapshot = group.has_cbv
                || match self.roots_ref(compute).get(usize::from(slot)) {
                    Some(&Root::Table(table)) => self.heap_of(table).is_some_and(|heap| {
                        heap.host()
                            .is_some_and(|host| group.needs_snapshot(heap, host.count(), table))
                    }),
                    _ => false,
                };
            if needs_snapshot {
                fresh[usize::from(slot / 64)] |= 1u64 << (slot % 64);
            }
        }
        for &(g, e) in &plan.direct {
            let group = &plan.groups[g];
            if !selected_slot(&fresh, group.slot) {
                self.table_entry(list, &group.entries[e], compute);
            }
        }
        let mut made = Few::default();
        for group in &plan.groups {
            let slot = group.slot;
            if !selected_slot(&fresh, slot) {
                continue;
            }
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
                continue;
            };
            let entries = &group.entries;
            let Some(heap) = self.heap_of(table) else {
                continue;
            };
            if heap.samplers() || (table - heap.start) % 32 != 0 {
                continue;
            }
            let Some(host) = heap.host_arc() else {
                continue;
            };
            let mut selected: Vec<u32> = group
                .indexed
                .iter()
                .map(|index| {
                    let constant = self.user_value(
                        compute,
                        index.constant_slot,
                        RootType::Constants,
                        index.constant_dword,
                    );
                    // The shader adds i32 byte offsets and shifts by 5.
                    index.byte_offset.wrapping_add(constant << index.shift) / 32
                })
                .collect();
            selected.sort_unstable();
            selected.dedup();
            let n = (group.max_dword / 8).max(selected.last().copied().unwrap_or(0)) + 1;
            let last = table.checked_add(u64::from(n - 1) * 32);
            if n > crate::descriptor::host::DYNAMIC
                || last.and_then(|handle| heap.index(handle)).is_none()
            {
                once!(slot, n, "fresh descriptor table exceeds the available span");
                continue;
            }
            // The table and what its entries hold (record words).
            let key = {
                let mut h = RecordHash::default();
                for k in 0..n {
                    let at = table + u64::from(k) * 32;
                    // SAFETY: a descriptor slot in title memory.
                    h.add(unsafe { (at as *const [u32; 3]).read_unaligned() });
                }
                (table, n, h.0)
            };
            // Who reads of it, and as what, as far as [`readable`] goes by it.
            let (bound_depth, ro_mask, _) = TESTED_DEPTH.get();
            let tested_key = if ro_mask != 0 { bound_depth } else { 0 };
            let reader = (
                std::ptr::from_ref(plan) as usize,
                plan.direct.len(),
                STORES.get(),
                tested_key,
                ro_mask,
            );
            if let Some(known) = self.fresh_tables.get_mut(&key) {
                let first = known.first;
                // This reader had it brought up to date, and nothing in the
                // list changed since: nothing to do again.
                let once = ready_once() && selected.is_empty() && !group.has_uav && !stale_collecting();
                if once
                    && known.epoch == list.epoch()
                    && let Some((_, depth_mask)) = known.ready.iter().find(|(r, _)| *r == reader)
                {
                    if *depth_mask != 0 {
                        let (bd, ro, rm) = TESTED_DEPTH.get();
                        TESTED_DEPTH.set((bd, ro, rm | *depth_mask));
                    }
                    made.push((slot, first * 32));
                    continue;
                }
                let depth_before = TESTED_DEPTH.get();
                TESTED_DEPTH.set((depth_before.0, depth_before.1, 0));
                for u in entries.iter().filter(|u| u.kind != ResourceType::Cbv) {
                    let handle = table + u64::from(u.table_offset_dwords) * 4;
                    if let Some(view) = crate::descriptor::view(handle) {
                        readable(list, u.kind, &view);
                    }
                }
                for k in selected {
                    if group.entry(k).is_some() {
                        continue;
                    }
                    let handle = table + u64::from(k) * 32;
                    if let Some(view) = crate::descriptor::view(handle)
                        && let Some(kind) = view_kind(&view)
                    {
                        readable(list, kind, &view);
                    }
                }
                let depth_mask = TESTED_DEPTH.get().2;
                TESTED_DEPTH.set((depth_before.0, depth_before.1, depth_before.2 | depth_mask));
                if once && let Some(known) = self.fresh_tables.get_mut(&key) {
                    // (The epoch as it is now: what this changed itself it
                    // need not do again.)
                    let epoch = list.epoch();
                    if known.epoch != epoch {
                        known.epoch = epoch;
                        known.ready.clear();
                    }
                    if known.ready.len() < 16 {
                        known.ready.push((reader, depth_mask));
                    }
                }
                made.push((slot, first * 32));
                continue;
            }
            let Some(first) = self.reserve_descriptors(host, n) else {
                // No room: the draw must not run with the title's own
                // offsets (slots never made for it); `bind` drops it.
                made.push((slot, u32::MAX));
                continue;
            };
            self.fresh_tables.insert(key, FreshTable { first, epoch: 0, ready: Vec::new() });
            // The title's own slots of this table: what the draw reads of
            // them it brings up to date here, in the dynamic slots.
            let title_first = heap.index(table).filter(|first| first + n <= host.count());
            // They are such a table's, whatever they hold. (Of a big one,
            // which may lie over slots shaders pick by index, only the ones
            // the shader names.)
            if let Some(title) = title_first {
                for k in (0..n).filter(|&k| n <= 64 || group.entry(k).is_some()) {
                    host.slot_tabled(title + k);
                }
            }
            let list_views = crate::descriptor::host::list_views();
            if self.recording == 0 {
                static NEXT: AtomicU64 = AtomicU64::new(1);
                self.recording = NEXT.fetch_add(1, Ordering::Relaxed);
            }
            let recording = self.recording;
            // The whole range: a shader may index past the entries its
            // used-resource list names (descriptor arrays).
            for k in 0..n {
                let index = first + k;
                // A view this list has made before: its descriptor copied,
                // and nothing more if nothing changed in the list since.
                if list_views
                    && let Some(words) = crate::descriptor::record_at(table + u64::from(k) * 32)
                    && let Some(mut listed) = host.make_listed(recording, words, index)
                {
                    let kind = group
                        .entry(k)
                        .map(|u| u.kind)
                        .or_else(|| selected.binary_search(&k).ok().and(listed.kind));
                    let was = (listed.ready, listed.tabled);
                    if let Some(kind) = kind {
                        let tested = TESTED_DEPTH.get();
                        let tested_key = if tested.1 != 0 { tested.0 } else { 0 };
                        if kind == ResourceType::Srv
                            && listed.ready.0 == list.epoch()
                            && listed.ready.1 == tested_key
                            && listed.ready.2 == tested.1
                            && !stale_collecting()
                        {
                            if listed.ready.3 != 0 {
                                TESTED_DEPTH.set((tested.0, tested.1, tested.2 | listed.ready.3));
                            }
                        } else if let Some(view) = crate::descriptor::host::listed_view(recording, words) {
                            TESTED_DEPTH.set((tested.0, tested.1, 0));
                            readable(list, kind, &view);
                            let depth_mask = TESTED_DEPTH.get().2;
                            TESTED_DEPTH.set((tested.0, tested.1, tested.2 | depth_mask));
                            if kind == ResourceType::Srv {
                                listed.ready = (list.epoch(), tested_key, tested.1, depth_mask);
                            }
                        }
                    }
                    if let Some(title) = title_first
                        && listed.texture
                        && listed.tabled != Some((title + k, kind.is_some()))
                    {
                        listed.tabled = Some((title + k, kind.is_some()));
                        host.texture_slot_tabled(title + k, kind.is_some());
                        if kind.is_some() {
                            host.mirror_after(list, title + k, table + u64::from(k) * 32);
                        }
                    }
                    if was != (listed.ready, listed.tabled) {
                        crate::descriptor::host::note_listed(recording, words, listed);
                    }
                    continue;
                }
                let used = group.entry(k);
                match crate::descriptor::view(table + u64::from(k) * 32) {
                    Some(View::Constant(address, size)) => {
                        // Renderer port 5: title memory in place is the
                        // card's to read where it is; nothing is copied.
                        if crate::port_cbv::in_place_on() {
                            match crate::shadow::find(address, u64::from(size)).filter(|s| s.in_place()) {
                                Some(shadow) => {
                                    if host.constant_raw_at(index, &shadow.buffer, shadow.gpu(address), size) {
                                        crate::port_cbv::in_place(size);
                                        continue;
                                    }
                                    crate::port_cbv::copied(false);
                                }
                                None => crate::port_cbv::copied(true),
                            }
                        }
                        let Some((buffer, gpu, to)) = list.scratch_held(u64::from(size)) else {
                            host.make_null(index);
                            continue;
                        };
                        list.defer_constants(to, address as *const u8, size as usize, (host, index), (&buffer, gpu));
                        host.constant_at(index, &buffer, gpu, size);
                    }
                    Some(view) => {
                        host.make_at(index, &view);
                        let kind = used.map(|u| u.kind).or_else(|| {
                            selected.binary_search(&k).ok().and_then(|_| view_kind(&view))
                        });
                        if let Some(kind) = kind {
                            readable(list, kind, &view);
                        }
                        // The title's slot is a table's: out of the queue
                        // of textures picked by index if the draw read it
                        // (its texture is up to date now), and made in
                        // place as the texture pass would have made it,
                        // for a shader that picks it by index all the same.
                        if let Some(title) = title_first
                            && crate::descriptor::host::is_texture_view(&view)
                        {
                            host.texture_slot_tabled(title + k, kind.is_some());
                            if kind.is_some() {
                                host.mirror_after(list, title + k, table + u64::from(k) * 32);
                            }
                        }
                    }
                    None => {
                        host.make_null(index);
                        if used.is_some() {
                            once!(slot, "a table entry without a view");
                        }
                    }
                }
            }
            made.push((slot, first * 32));
        }
        made
    }

    /// The first draws, at debug level: what they bind and read
    /// (diagnostics builds).
    #[cfg(feature = "diagnostics")]
    fn trace(&self, kind: &str, count: u32, first: u32) {
        static TRACED: AtomicU64 = AtomicU64::new(0);
        if !tracing::enabled!(tracing::Level::DEBUG) {
            return;
        }
        let listed = crate::capture::listed(crate::queue::presented() + 1);
        let logged = listed || TRACED.fetch_add(1, Ordering::Relaxed) < 64;
        let targets: Vec<String> = self
            .targets
            .iter()
            .filter_map(|&t| crate::resource::host_made(t as This))
            .map(|t| {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                format!("{}x{} f{}", d.Width, d.Height, d.Format.0)
            })
            .collect();
        let v = self.vertex[0];
        let line = format!(
            "{kind} {count} from {first} topology {} pipeline {:#x} targets {targets:?} vb {:#x}+{} stride {} reads {:?}",
            self.topology,
            self.pipeline,
            v.address,
            v.size,
            v.stride,
            self.reads(false)
        );
        if logged {
            tracing::debug!("draw {line}");
        }
        let mut frame = FRAME.lock().unwrap_or_else(|e| e.into_inner());
        if frame.len() < 256 {
            frame.push(line);
        }
    }

    /// What a draw's shaders read, one line per used resource (diagnostics
    /// builds).
    #[cfg(feature = "diagnostics")]
    fn reads(&self, compute: bool) -> Vec<String> {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return vec!["no host pipeline".into()];
        };
        let mut out = Vec::new();
        for stage in &p.stages {
            let t = stage.translated();
            for u in &t.used {
                let what = match (u.root, self.roots_ref(compute).get(usize::from(u.slot))) {
                    (RootType::Table, Some(Root::Table(table))) => {
                        let handle = table + u64::from(u.table_offset_dwords) * 4;
                        describe(crate::descriptor::view(handle).as_ref())
                    }
                    (root, _) => format!("{root:?}"),
                };
                out.push(format!(
                    "{} {:?} s{}+{}: {what}",
                    stage.shader.hash, u.kind, u.slot, u.table_offset_dwords
                ));
            }
        }
        out
    }

    pub(crate) fn draw(
        &mut self,
        list: &HostList,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    ) {
        #[cfg(feature = "diagnostics")]
        list.begin_draw_input_trace();
        self.window = None;
        #[cfg(feature = "diagnostics")]
        self.trace("draw", vertices, first);
        let ready = self.prepare(list, false);
        // A pipeline with the rectangle geometry stage draws the title's
        // vertices as they are; any other gets its rectangles expanded.
        let rects = self.topology == RECTANGLES && !self.completes_rects();
        let ran = ready
            && (!rects
                || self.rectangles(list, vertices, first)
                || crate::drops::fail(crate::drops::Dropped::Rectangles));
        if ran {
            // Rectangles were expanded into their own vertex buffers.
            let (count, from) = if rects {
                (vertices / 3 * 6, 0)
            } else {
                (vertices, first)
            };
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("draw {count}x{instances}"), false));
            // SAFETY: an open list with everything set.
            unsafe {
                list.list
                    .DrawInstanced(count, instances, from, first_instance)
            };
            self.drew(list, crate::pipeline::host_pipeline(self.pipeline as This));
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        if !ran {
            drop_for(crate::drops::noted());
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }

    /// Whether the bound pipeline completes rectangles itself, in the
    /// geometry stage rectangle pipelines get (`HostPipeline::rects`).
    fn completes_rects(&self) -> bool {
        crate::pipeline::host_pipeline(self.pipeline as This).is_some_and(|p| p.rects)
    }

    /// Binds vertex buffers holding the rectangles of vertices `first..first
    /// + count` as triangles, made when the list is submitted.
    fn rectangles(&self, list: &HostList, count: u32, first: u32) -> bool {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return false;
        };
        let rects = u64::from(count / 3);
        for slot in 0..32 {
            let elements: Vec<(u32, u32)> = p
                .inputs
                .iter()
                .filter(|e| e.slot == slot && !e.per_instance)
                .map(|e| (e.offset, e.format))
                .collect();
            if elements.is_empty() {
                continue;
            }
            let v = self.vertex[slot as usize];
            let stride = u64::from(v.stride);
            let from = v.address + u64::from(first) * stride;
            if v.address == 0
                || stride == 0
                || u64::from(first + count) * stride > u64::from(v.size)
                || crate::shadow::find(from, rects * 3 * stride).is_none()
            {
                once!(slot, "rectangle vertices outside their buffer");
                return false;
            }
            let Some((gpu, to)) = list.scratch(rects * 6 * stride) else {
                return false;
            };
            let (from, to, stride) = (from as usize, to as usize, stride as usize);
            let n = rects as usize;
            list.defer_host_read(from, n * 3 * stride, move || {
                // The vertices are read through the kernel, at submission; in
                // place only if that fails, with no change of mapping under
                // the read (see `crate::watch::title_memory_reading`): while
                // the world streams a change is under way most of the time,
                // and this is the thread that submits.
                let mut read = vec![0u8; n * 3 * stride];
                let held = (!crate::host::read_into(from as *const u8, &mut read)).then(crate::watch::title_memory_reading);
                // SAFETY: the vertices lie in a title buffer (checked when
                // recorded) and the scratch memory is the list's.
                let (src, dst) = unsafe {
                    (
                        if held.is_some() { std::slice::from_raw_parts(from as *const u8, n * 3 * stride) } else { &read[..] },
                        std::slice::from_raw_parts_mut(to as *mut u8, n * 6 * stride),
                    )
                };
                crate::primitive::expand_rects(src, dst, stride, &elements);
            });
            let view = D3D12_VERTEX_BUFFER_VIEW {
                BufferLocation: gpu,
                SizeInBytes: (rects * 6 * stride as u64) as u32,
                StrideInBytes: v.stride,
            };
            // SAFETY: an open list; the view names live scratch memory.
            unsafe { list.list.IASetVertexBuffers(slot, Some(&[view])) };
        }
        true
    }

    /// Why an indexed draw is not drawn for its rectangles, if it is not:
    /// the bound pipeline does not complete them. A stub of a creation
    /// method that is not written completes nothing either: its draw is
    /// counted for its description and as that reason, not as rectangles.
    fn indexed_rectangles_lost(&self) -> Option<crate::drops::Dropped> {
        if self.topology != RECTANGLES || self.completes_rects() {
            return None;
        }
        let kind = crate::pipeline::unwritten_kind::RECTANGLES;
        Some(if crate::pipeline::unwritten_drew_as(self.pipeline as This, kind, || self.bound_targets()) {
            crate::drops::Dropped::Unwritten
        } else {
            crate::drops::Dropped::Rectangles
        })
    }

    /// Tests elsewhere: [`State::indexed_rectangles_lost`] with the
    /// rectangle topology set, or with the triangle list.
    #[cfg(test)]
    pub(crate) fn test_indexed_rectangles_lost(&mut self, rectangles: bool) -> Option<crate::drops::Dropped> {
        self.topology = if rectangles { RECTANGLES } else { 4 };
        self.indexed_rectangles_lost()
    }

    pub(crate) fn draw_indexed(        &mut self,
        list: &HostList,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        #[cfg(feature = "diagnostics")]
        list.begin_draw_input_trace();
        self.window = None;
        #[cfg(feature = "diagnostics")]
        self.trace("indexed", indices, first);
        // Indexed rectangles are drawn by the rectangle geometry stage
        // alone (nothing expands them on the CPU).
        let lost = self.indexed_rectangles_lost();
        if let Some(why) = lost {
            once!("indexed rectangles not drawn");
            crate::drops::fail(why);
        }
        let ran = lost.is_none() && self.prepare(list, true);
        #[cfg(feature = "diagnostics")]
        if ran {
            crate::host::staledraws::counts(list, indices, first, base);
        }
        if ran {
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("indexed {indices}x{instances}"), false));
            // SAFETY: an open list with everything set.
            unsafe {
                list.list
                    .DrawIndexedInstanced(indices, instances, first, base, first_instance)
            };
            self.drew(list, crate::pipeline::host_pipeline(self.pipeline as This));
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        if !ran {
            drop_for(crate::drops::noted());
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }
}

impl State {
    /// Shaders of `p` that can write buffers were recorded: arguments may
    /// be others from here on.
    fn buffers_written(&mut self, list: &HostList, p: &HostPipeline) {
        #[cfg(feature = "diagnostics")]
        list.finish_draw_input_trace(false);
        let _ = list;
        // (Asked only of a batch kept open.)
        let (picks, pipeline) = (self.picks_bound, self.pipeline);
        self.arguments_written(|| {
            // (The builder's stages declare like stores by address, once a
            // list and buffer, whatever their code: `State::bind`.)
            let (mut stores, mut by_address) = (false, crate::pipeline::is_builder(pipeline as This));
            for stage in &p.stages {
                let t = stage.translated();
                (stores, by_address) = (stores || t.stores, by_address || t.stores_by_address);
            }
            (picks && stores, by_address)
        });
    }

    /// From the `bind` of a dispatch (`compute`) to its
    /// [`State::arguments_written`] the shader writes declared on this
    /// thread are gathered, if a batch is open that dispatches leave open:
    /// what the dispatch being bound writes, by range. A draw's `bind` does
    /// nothing here (draws end such a batch or wait for it): one branch.
    /// (A dispatch dropped after its `bind` leaves the gathering on until
    /// the thread's next one: `Shadow::gpu_writes` then adds to eight
    /// ranges nobody reads.)
    #[inline]
    fn gather_writes(&self, compute: bool) {
        if !compute {
            return;
        }
        let on = self.batch.is_some() && batches() == 2;
        GATHERING.set(on);
        if on {
            GATHERED.with_borrow_mut(|writes| (writes.n, writes.loose) = (0, 0));
        }
    }

    /// [`State::buffers_written`]; `hidden`: whether those shaders store to
    /// buffers through views they can pick by index, and whether they can
    /// store through raw addresses.
    fn arguments_written(&mut self, hidden: impl FnOnce() -> (bool, bool)) {
        let gathered = GATHERING.replace(false);
        match &mut self.batch {
            Some(batch) if batches() == 2 => {
                batch.wrote = true;
                let (unseen, by_address) = hidden();
                (batch.unseen, batch.by_address) = (batch.unseen || unseen, batch.by_address || by_address);
                if gathered {
                    GATHERED.with_borrow(|new| {
                        for (i, &range) in new.ranges[..new.n].iter().enumerate() {
                            batch.writes.add(range, new.loose & 1 << i != 0);
                        }
                    });
                }
            }
            batch => *batch = None,
        }
    }

    /// A draw with the pipeline `p` was recorded (as [`State::buffers_written`]
    /// if its shaders can store to buffers).
    fn drew(&mut self, list: &HostList, p: Option<&HostPipeline>) {
        #[cfg(feature = "diagnostics")]
        list.finish_draw_input_trace(true);
        if p.is_none_or(|p| p.stages.iter().any(|stage| stage.translated().stores)) {
            self.batch = None;
        }
        if let Some(p) = p
            && p.stages.iter().any(|s| s.shader.probe.is_some())
        {
            self.light_probe(list, p, false);
        }
    }

    /// A buffer was copied to: what was clamped of it ahead is clamped anew.
    pub(crate) fn copied(&mut self) {
        self.window = None;
        self.batch = None;
    }

    /// The title waits for earlier work (a barrier or a pipeline sync).
    pub(crate) fn synced(&mut self) {
        if self.batch.as_ref().is_some_and(|b| b.wrote) {
            self.batch = None;
        }
    }

    /// Where the clamped record of `kind` at `arguments` of the copy `args`
    /// is, from the open batch or a new one ([`batches`]), and whether a
    /// dispatch was recorded since that batch's pass (the record is as it
    /// was before it). `None` if it cannot be clamped in one.
    fn batched(
        &mut self,
        list: &HostList,
        args: &std::sync::Arc<crate::shadow::Shadow>,
        arguments: u64,
        kind: u32,
    ) -> Option<(ID3D12Resource, u64, bool)> {
        const BATCH_USE: usize = usize::MAX - 0x78;
        const DISPATCH: u32 = 2;
        // Another host list, or this one after its reset ([`windows`]).
        if list.first_use(BATCH_USE) {
            self.batch = None;
        }
        // Kept open over dispatches, and they end batches again (the mode
        // changed under `VICTORY_AB`).
        if self.batch.as_ref().is_some_and(|b| b.wrote) && batches() != 2 {
            self.batch = None;
        }
        // A draw after dispatches waits for them.
        if kind != DISPATCH {
            self.synced();
        }
        let (id, offset) = (args.id(), args.offset(arguments));
        // A batch kept open over dispatches, and a shader write to these
        // arguments recorded since its pass: counted, if the batch is one
        // this record would be read from (a copy its pass does not read
        // ends it below in any case).
        let mut found = Stale::No;
        if let Some(b) = &self.batch
            && b.wrote
            && b.table.reads(id)
            && let Some(mark) = b.marks.iter().find(|m| m.0 == id)
        {
            let declared = b.writes.overlap(id, offset, offset + record_bytes(kind));
            found = stale(declared, mark.1, args.write_asks(), b.unseen, b.by_address);
        }
        // `VICTORY_INDIRECT_BATCH_SAFE=1`: such a batch ends here, proven or
        // possible, and the record is clamped after that write.
        if found != Stale::No && batch_safe() {
            STALE_READS[if found == Stale::Proven { 4 } else { 5 }].fetch_add(1, Ordering::Relaxed);
            self.batch = None;
        }
        if let Some(b) = &mut self.batch
            && let Some(at) = b.table.place(id, offset, kind)
        {
            if found != Stale::No {
                note_stale_read(args, offset, kind, found == Stale::Proven, (b.unseen, b.by_address));
            }
            return Some((b.scratch.clone(), at, b.wrote));
        }
        self.batch = None;
        let others = argument_copies(args);
        let mut marks = [(0, 0); crate::indirect::batch::SOURCES];
        for (mark, s) in marks.iter_mut().zip(std::iter::once(args).chain(&others)) {
            *mark = (s.id(), s.write_asks());
        }
        let recent: Vec<(u64, ID3D12Resource)> = others.iter().map(|s| (s.id(), s.buffer.clone())).collect();
        let (mut table, scratch) = crate::indirect::open_batch(list, (id, &args.buffer), &recent)?;
        #[cfg(feature = "diagnostics")]
        INDIRECT_READS[reads::BATCHES].fetch_add(1, Ordering::Relaxed);
        self.host_pipeline = 0;
        self.host_roots[1] = 0;
        let at = table.place(id, offset, kind)?;
        self.batch = Some(Batch { table, scratch: scratch.clone(), wrote: false, unseen: false, by_address: false, marks, writes: Writes::default() });
        Some((scratch, at, false))
    }

    /// Diagnostics (`VICTORY_GEOMETRY_TRACE=1`): records a look at the
    /// record an indirect execution is about to run (`held`: the scratch
    /// buffer and the record's place in it) against the title's arguments
    /// as they are by then (`src`: their copy and the record's offset in
    /// it), `crate::indirect::check`. Looked at: every draw (its counts
    /// against the vertex and index buffers bound), every execution that
    /// reads a batch a dispatch was recorded after (`late`), and one in
    /// eight of those that read a window clamped before (`reused`; `ahead`:
    /// with others, ahead of their draws). True if a pass was recorded: the
    /// list's compute root signature and pipeline are ours then.
    #[cfg(feature = "diagnostics")]
    fn check_arguments(
        &self,
        list: &HostList,
        p: &HostPipeline,
        src: (&crate::shadow::Shadow, u64),
        held: (&ID3D12Resource, u64),
        kind: u32,
        (late, reused, ahead): (bool, bool, bool),
    ) -> bool {
        const INDEXED: u32 = 1;
        static TURN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if kind > INDEXED && !late && !(reused && TURN.fetch_add(1, Ordering::Relaxed) % 8 == 0) {
            return false;
        }
        // The elements of the buffers the input assembler reads: of the
        // smallest vertex buffer read per vertex, and of the index buffer.
        const UNKNOWN: u32 = u32::MAX;
        let per_vertex = |slot: usize| p.inputs.iter().any(|e| e.slot as usize == slot && !e.per_instance);
        let vertices = self
            .vertex
            .iter()
            .enumerate()
            .filter(|&(slot, v)| p.slots & 1 << slot != 0 && per_vertex(slot) && v.address != 0 && v.stride != 0)
            .map(|(_, v)| v.size / v.stride)
            .min()
            .unwrap_or(UNKNOWN);
        let indices = match self.index.format {
            crate::host::staledraws::INDEX_16 => self.index.size / 2,
            crate::host::staledraws::INDEX_32 => self.index.size / 4,
            _ => UNKNOWN,
        };
        let sizes = if kind == INDEXED { [UNKNOWN, indices] } else { [vertices, UNKNOWN] };
        crate::indirect::check::record(list, (&src.0.buffer, src.1), held, kind, ahead, sizes)
    }

    /// An indirect execution was not run (`kind`: its signature's one
    /// argument, if it has one). With a stub of a creation method that is
    /// not written bound, that is why, whichever way it was left (no host
    /// pipeline here, or a signature never brought here): it is counted for
    /// the stub's description and as [`crate::drops::Dropped::Unwritten`], as
    /// a direct draw is by [`missing_pipeline`]. Not through [`drop_for`]:
    /// the frame line counts dropped indirect executions by themselves
    /// (`crate::list::take_indirect`). A stub's counts by kind tell an
    /// indirect draw (plain or indexed), dispatch and mesh dispatch apart
    /// (`crate::pipeline::unwritten_kind`).
    pub(crate) fn indirect_dropped(&self, kind: Option<u32>) {
        use crate::pipeline::unwritten_kind::{INDIRECT_DISPATCH, INDIRECT_DRAW, INDIRECT_MESH, INDIRECT_OTHER};
        const DRAW: u32 = 0;
        const INDEXED: u32 = 1;
        const DISPATCH: u32 = 2;
        const MESH: u32 = 10;
        const DISPATCH_SINGLE: u32 = 105;
        let as_kind = match kind {
            Some(DRAW | INDEXED) => INDIRECT_DRAW,
            Some(DISPATCH | DISPATCH_SINGLE) => INDIRECT_DISPATCH,
            Some(MESH) => INDIRECT_MESH,
            _ => INDIRECT_OTHER,
        };
        let bound = || match kind {
            Some(DISPATCH | DISPATCH_SINGLE) => "an indirect dispatch".to_owned(),
            _ => format!("indirect, {}", self.bound_targets()),
        };
        if crate::pipeline::unwritten_drew_as(self.pipeline as This, as_kind, bound) {
            crate::drops::count(crate::drops::Dropped::Unwritten);
        }
    }

    /// Indirect execution of a one-argument signature of `kind` (PC
    /// numbering: 0 draw, 1 indexed draw, 2 dispatch, 10 mesh dispatch) with
    /// records `stride` bytes apart at title address `arguments`, and the
    /// record count at `count` if the title gives one: the GPU reads them
    /// from the buffer's host copy, where earlier dispatches may have
    /// written them. False if it cannot run on the host.
    pub(crate) fn execute_indirect(
        &mut self,
        list: &HostList,
        (kind, stride, max): (u32, u32, u32),
        arguments: u64,
        count: Option<u64>,
    ) -> bool {
        #[cfg(feature = "diagnostics")]
        list.begin_draw_input_trace();
        // Skip before the argument clamp can mutate the indirect buffer.
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            crate::pipeline::note_drop(self.pipeline as This);
            return false;
        }
        if crate::pipeline::is_builder(self.pipeline as This) && !crate::pipeline::builder_runs() {
            return false;
        }
        const DRAW: u32 = 0;
        const INDEXED: u32 = 1;
        const DISPATCH: u32 = 2;
        const MESH: u32 = 10;
        #[cfg(feature = "diagnostics")]
        let why = |what: &str| crate::pipeline::note_why(format!("indirect kind {kind}: {what}"));
        #[cfg(not(feature = "diagnostics"))]
        let why = |_: &str| {};
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_drop(self.pipeline as This);
            return false;
        };
        // Indirect rectangles (the title's tiled lighting, 256
        // indirect draws a frame, makes their corners from the vertex
        // number) are completed by the pipeline's geometry stage: the
        // arguments stay the title's, three vertices a rectangle. They
        // cannot be expanded on the CPU, which does not know their count.
        // shortcut: in a pipeline without that stage, a rectangle with no
        // per-vertex inputs is drawn as its first triangle (three vertices,
        // half of it), and one with vertex buffers is not drawn.
        let made_rects = !p.rects
            && kind == DRAW
            && self.topology == RECTANGLES
            && !p.inputs.iter().any(|e| !e.per_instance);
        if made_rects {
            once!("indirect rectangles without vertex inputs drawn as their first triangle");
        }
        let matches_kind = match kind {
            DRAW | INDEXED => {
                (self.topology != RECTANGLES || made_rects || p.rects) && !p.compute && !p.mesh
            }
            MESH => !p.compute && p.mesh,
            DISPATCH => p.compute,
            _ => false,
        };
        if !matches_kind {
            why(&format!(
                "pipeline mismatch (compute {}, mesh {}, topology {})",
                p.compute, p.mesh, self.topology
            ));
            return false;
        }
        let len = u64::from(stride) * u64::from(max.max(1));
        use crate::host::draw_inputs::Kind;
        let writer = list.draw_input_writer(|| can_alias_inputs(p) && !crate::pipeline::is_builder(self.pipeline as This));
        let Some((args, mut aliased)) = list.draw_input(&writer, arguments, len, Kind::Argument) else {
            why("arguments outside title buffers");
            return false;
        };
        let counter = match count {
            Some(at) => match list.draw_input(&writer, at, 4, Kind::Count) {
                Some((s, routed)) => {
                    aliased |= routed;
                    Some((s, at))
                }
                None => {
                    why("count outside title buffers");
                    return false;
                }
            },
            None => None,
        };
        let Some(signature) = matches!(kind, DRAW | INDEXED | DISPATCH | MESH)
            .then(|| host_signature(kind, stride))
            .flatten()
        else {
            why("no host signature");
            return false;
        };
        if kind == MESH && (mesh_test() == 1 || !mesh_kept(self.pipeline)) {
            why("mesh draws are switched off (VICTORY_MESH_TEST=skip)");
            return false;
        }
        // One record without a count: clamped in a batch (`batches`). (One
        // open when batches went off under `VICTORY_AB` is read no more.)
        let mode = batches();
        if mode == 0 || aliased {
            self.batch = None;
        }
        let batch = if !aliased && mode > 0 && max == 1 && count.is_none() {
            args.refresh(list, arguments, len);
            self.batched(list, &args, arguments, kind)
        } else {
            None
        };
        // Whether a dispatch was recorded since the batch's pass.
        #[cfg(feature = "diagnostics")]
        let late = batch.as_ref().is_some_and(|b| b.2);
        let batch = batch.map(|(scratch, at, _)| (scratch, at));
        if batch.is_some() {
            self.window = None;
        }
        // A window of records clamped in one pass (`windows`): for single
        // records without a count buffer, drawn by shaders that store to no
        // buffer. Anything else ends the window: it uses the scratch buffer
        // or may write the arguments.
        const WINDOW_USE: usize = usize::MAX - 0x77;
        let offset = args.offset(arguments);
        let windowed = !aliased && windows()
            && kind != DISPATCH
            && max == 1
            && count.is_none()
            && !p.stages.iter().any(|stage| stage.translated().stores);
        // Another host list (a new one after a cut, or this one after its
        // reset) has another scratch buffer, or this one's with old bytes.
        if !windowed || list.first_use(WINDOW_USE) {
            self.window = None;
        }
        let same = |w: &Window| w.copy == args.id() && w.kind == kind && w.stride == stride;
        let hit = self
            .window
            .as_ref()
            .filter(|w| same(w) && offset >= w.base)
            .filter(|w| (offset - w.base) % u64::from(w.step) == 0 && (offset - w.base) / u64::from(w.step) < u64::from(w.records))
            .map(|w| (w.scratch.clone(), offset - w.base));
        // Diagnostics: where the record is read (the frame line), and for
        // `VICTORY_GEOMETRY_TRACE` whether it was clamped before this
        // execution was recorded, and with others ahead of their draws.
        #[cfg(feature = "diagnostics")]
        let (reused, ahead) = {
            let reused = batch.is_none() && hit.is_some();
            let read = if batch.is_some() {
                reads::BATCH
            } else if reused {
                reads::WINDOW
            } else {
                reads::ALONE
            };
            if max == 1 && count.is_none() {
                INDIRECT_READS[read].fetch_add(1, Ordering::Relaxed);
                if late {
                    INDIRECT_READS[reads::LATE].fetch_add(1, Ordering::Relaxed);
                }
            }
            (reused, reused && self.window.as_ref().is_some_and(|w| w.records > 1))
        };
        let (bounded, at) = match batch.or(hit) {
            Some(hit) => hit,
            None => {
                // A record a short step after the last window's last one
                // (the same step as that window's, if it had one): the
                // title walks the buffer, so the ones that step apart
                // after it are clamped with it.
                let (step, records) = match &self.window {
                    Some(w) if windowed && same(w) => {
                        let last = w.base + u64::from(w.records - 1) * u64::from(w.step);
                        let step = offset.saturating_sub(last);
                        let walks = step >= u64::from(stride)
                            && step <= 256
                            && step % 4 == 0
                            && (w.records == 1 || step == u64::from(w.step));
                        if walks {
                            let fit = (args.left(arguments) / step).min(WINDOW_MOST) as u32;
                            (step as u32, (if w.records == 1 { 16 } else { w.records * 2 }).min(fit).max(1))
                        } else {
                            (stride, max)
                        }
                    }
                    _ => (stride, max),
                };
                args.refresh(list, arguments, len.max(u64::from(step) * u64::from(records)));
                if let Some((s, at)) = &counter {
                    s.refresh(list, *at, 4);
                }
                // Bounded first: the clamp binds a compute pipeline of its
                // own and copies clamped active records into a scratch
                // buffer at offset 0.
                let count_arg = counter.as_ref().map(|(s, at)| (&s.buffer, s.offset(*at)));
                // More than the record asked for: a window clamped ahead,
                // whose unfilled slots must not spend the list's budget.
                let bounded = if windowed && records > 1 {
                    #[cfg(feature = "diagnostics")]
                    INDIRECT_READS[reads::WINDOWS].fetch_add(1, Ordering::Relaxed);
                    crate::indirect::bound_ahead(list, (&args.buffer, offset), (kind, step, records))
                } else {
                    crate::indirect::bound(list, (&args.buffer, offset), count_arg, (kind, step, records))
                };
                let Some(bounded) = bounded else {
                    self.window = None;
                    why("not bounded (no clamp, or arguments not 4-byte aligned)");
                    return false;
                };
                self.host_pipeline = 0;
                self.host_roots[1] = 0;
                self.window = windowed.then(|| Window {
                    copy: args.id(),
                    kind,
                    stride,
                    step,
                    base: offset,
                    records,
                    scratch: bounded.clone(),
                });
                (bounded, 0)
            }
        };
        // `VICTORY_GEOMETRY_TRACE=1`: the record looked at again where it
        // runs, for one of a single record without a count.
        #[cfg(feature = "diagnostics")]
        if crate::host::geomtrace::checks()
            && max == 1
            && count.is_none()
            && self.check_arguments(list, p, (&*args, offset), (&bounded, at), kind, (late, reused, ahead))
        {
            self.host_pipeline = 0;
            self.host_roots[1] = 0;
        }
        let ran = match kind {
            DRAW | INDEXED => self.prepare(list, kind == INDEXED),
            MESH => self.prepare_for(list, false, true),
            DISPATCH => self.bind(list, p, true),
            _ => false,
        };
        if !ran {
            why("prepare failed");
            return false;
        }
        // `VICTORY_GEOMETRY_TRACE`: a sampled draw reads its arguments too.
        #[cfg(feature = "diagnostics")]
        if kind != DISPATCH {
            crate::host::staledraws::arguments(list, &args, arguments, len);
        }
        #[cfg(feature = "diagnostics")]
        list.note_op(|| {
            self.op_text(format!("indirect kind {kind} max {max} at {arguments:#x}"), kind == DISPATCH)
        });
        #[cfg(feature = "diagnostics")]
        list.ran_indirect(p.pso.as_raw() as usize, &p.name, kind, max, &self.user);
        if kind == MESH {
            self.mesh_scissor(list, true);
        }
        // SAFETY: an open list with everything set; the scratch buffer and
        // host copies are kept alive by the list, and the signature is cached.
        unsafe {
            list.list.ExecuteIndirect(
                &signature,
                max,
                &bounded,
                at,
                counter.as_ref().map(|(s, _)| &s.buffer),
                counter.as_ref().map_or(0, |(s, at)| s.offset(*at)),
            )
        };
        if kind == MESH {
            self.mesh_scissor(list, false);
        }
        if kind == DISPATCH {
            #[cfg(feature = "diagnostics")]
            self.trace_rr_dispatch(list, p, crate::rr_observe::Command::ExecuteIndirect { max_count: max });
            self.buffers_written(list, p);
        } else {
            self.drew(list, Some(p));
        }
        // The scratch buffer stays readable as arguments: the next draw of
        // the window reads it with no barrier, and the next clamp moves it
        // back (`crate::indirect`).
        if kind == DISPATCH {
            DISPATCHED.fetch_add(1, Ordering::Relaxed);
        } else {
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        true
    }
}

/// Sharing the copy with IA or a live indirect count requires a read-only
/// shader binding. A dynamically chosen UAV cannot be checked here.
fn can_alias_inputs(p: &HostPipeline) -> bool {
    p.stages.iter().all(|stage| {
        let t = stage.translated();
        !t.stores
            && !t.stores_by_address
            && stage.root_uavs.is_empty()
            && !t.used.iter().any(|u| u.kind == ResourceType::Uav)
            && !t.host.root_srvs.contains(&victory_shader::emit::SLOT_STRIDES)
    })
}

/// `DispatchX`: the counts are threads (the console's dispatch initiator bit
/// "use thread dimensions"; DexNom/VIctory bc3cd4b0). Taken for groups, a
/// rehydration stage of the structure builder ran up to 64 times its threads
/// and stored over the structures after its own (runs light-1 to light-9).
const THREAD_DIMENSIONS: u32 = 0x20;

/// `VICTORY_THREAD_DIMENSIONS=0`: such counts are taken for groups, as before.
fn thread_dimensions() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_THREAD_DIMENSIONS").is_none_or(|v| v != "0"))
}

/// The groups of `size` threads that hold `threads`.
fn dispatch_groups(threads: [u32; 3], size: [u32; 3]) -> [u32; 3] {
    std::array::from_fn(|i| threads[i].div_ceil(size[i]))
}

/// Where a compute pipeline's user data has a word the host computes: the
/// root parameter and the dword in it.
fn compute_word(p: &HostPipeline, kind: u32) -> Option<(u32, u32)> {
    let stage = p.stages.first().filter(|_| p.compute)?;
    let (param, _) = stage.user_data?;
    let word = stage.translated().host.user_data.iter().find(|u| u.root == RootType::Other(kind))?;
    Some((param, word.index))
}

#[cfg(test)]
mod thread_tests {
    use super::*;

    #[test]
    fn threads_are_counted_in_the_programs_groups() {
        assert_eq!(dispatch_groups([8847, 1, 1], [64, 1, 1]), [139, 1, 1]);
        assert_eq!(dispatch_groups([74, 1, 1], [64, 1, 1]), [2, 1, 1]);
        assert_eq!(dispatch_groups([32, 1, 1], [32, 1, 1]), [1, 1, 1]);
        assert_eq!(dispatch_groups([0, 12, 9], [64, 4, 4]), [0, 3, 3]);
    }
}

/// The host command signature for one argument of `kind` with records
/// `stride` bytes apart (no root arguments, so no root signature), made
/// once.
fn host_signature(kind: u32, stride: u32) -> Option<ID3D12CommandSignature> {
    static MADE: std::sync::Mutex<Vec<((u32, u32), ID3D12CommandSignature)>> =
        std::sync::Mutex::new(Vec::new());
    let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, s)) = made.iter().find(|(k, _)| *k == (kind, stride)) {
        return Some(s.clone());
    }
    let argument = D3D12_INDIRECT_ARGUMENT_DESC {
        Type: D3D12_INDIRECT_ARGUMENT_TYPE(kind as i32),
        ..Default::default()
    };
    let desc = D3D12_COMMAND_SIGNATURE_DESC {
        ByteStride: stride,
        NumArgumentDescs: 1,
        pArgumentDescs: &argument,
        NodeMask: 0,
    };
    let mut signature: Option<ID3D12CommandSignature> = None;
    // SAFETY: a description of one argument; no root arguments.
    let result = unsafe {
        crate::host::host()?.device.CreateCommandSignature(
            &desc,
            None::<&ID3D12RootSignature>,
            &mut signature,
        )
    };
    if let Err(e) = result {
        once!(error = %e, kind, stride, "host command signature refused");
        return None;
    }
    let signature = signature?;
    made.push(((kind, stride), signature.clone()));
    Some(signature)
}

/// Gets what a shader reads or writes through a view ready: buffer data
/// copied, textures moved to the state they need.
pub(crate) fn view_kind(view: &View) -> Option<ResourceType> {
    match view {
        View::Shader(..) | View::Placed(false, ..) => Some(ResourceType::Srv),
        View::Unordered(..) | View::Placed(true, ..) => Some(ResourceType::Uav),
        _ => None,
    }
}

/// Pure helper for [`depth_plane_states`]: computes per-plane states `[depth, stencil]`
/// (`DEPTH_READ` or `DEPTH_WRITE`, never unconditionally `SHADER_RESOURCE`) and
/// whether a two-plane format has exactly one read-only plane.
pub(super) fn depth_plane_states_for(format: i32, flags: i32) -> ([u32; 2], bool) {
    // D16_UNORM and D32_FLOAT: depth formats without a stencil plane.
    const ONE_PLANE: [i32; 2] = [55, 40];
    let ro_depth = flags & D3D12_DSV_FLAG_READ_ONLY_DEPTH.0 != 0;
    let p0 = if ro_depth { DEPTH_READ } else { DEPTH_WRITE };
    if ONE_PLANE.contains(&format) {
        return ([p0, p0], false);
    }
    let ro_stencil = flags & D3D12_DSV_FLAG_READ_ONLY_STENCIL.0 != 0;
    let p1 = if ro_stencil { DEPTH_READ } else { DEPTH_WRITE };
    ([p0, p1], ro_depth ^ ro_stencil)
}

/// The shader-resource bits a draw needs on a read-only depth plane that a
/// view the layer does not see may read (`VICTORY_DEPTH_READ_SAMPLED`): the
/// bit of each stage that can read a view
/// ([`crate::pipeline::Translated::reads_views`]), `PIXEL_SHADER_RESOURCE`
/// (0x80) for the pixel stage and `NON_PIXEL_SHADER_RESOURCE` (0x40) for
/// the vertex or mesh stage. Direct3D 12 asks for the bit of the stage that
/// reads, and which stage picks the depth is not known: each stage that can
/// gets its bit. `0`: no stage reads views (a depth-only draw).
fn view_read_bits(p: &crate::pipeline::host::HostPipeline) -> u32 {
    p.stages
        .iter()
        .filter(|s| s.translated().reads_views)
        .fold(0, |bits, s| bits | if s.shader.stage == "pixel" { 0x80 } else { 0x40 })
}

/// Per-plane host states `[depth, stencil]` a depth view needs of its texture:
/// each plane is `DEPTH_READ` if the DSV's corresponding read-only flag is set
/// (never unconditionally `SHADER_RESOURCE`), else `DEPTH_WRITE`. Also returns
/// whether a two-plane DSV has exactly one read-only plane (for the diagnostic
/// counter).
fn depth_plane_states(
    texture: &ID3D12Resource,
    desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>,
) -> ([u32; 2], bool) {
    let Some(desc) = desc else {
        return ([DEPTH_WRITE, DEPTH_WRITE], false);
    };
    let format = if desc.Format.0 == 0 {
        // SAFETY: a live texture; a view without a format has its own.
        unsafe { texture.GetDesc() }.Format.0
    } else {
        desc.Format.0
    };
    depth_plane_states_for(format, desc.Flags.0)
}

/// Which plane (`0` depth, `1` stencil) of a two-plane depth/stencil texture
/// a `View::Shader` descriptor reads: plane `1` for stencil SRV formats
/// (`X32_TYPELESS_G8X24_UINT = 22`, `X24_TYPELESS_G8_UINT = 47`, console
/// `120`), plane `0` otherwise.
pub(crate) fn srv_plane(desc: Option<&[u32; 10]>) -> u8 {
    match desc.map(|words| words[0]) {
        Some(22 | 47 | 120) => 1,
        _ => 0,
    }
}

/// A few things, up to `N` of them without memory of the heap: what a draw's
/// tables are gone through with, some six lists a stage.
pub(crate) struct Few<T, const N: usize> {
    few: [T; N],
    len: usize,
    /// All of them, if they are more.
    many: Vec<T>,
}

impl<T: Copy + Default, const N: usize> Default for Few<T, N> {
    fn default() -> Self {
        Few { few: [T::default(); N], len: 0, many: Vec::new() }
    }
}

impl<T: Copy, const N: usize> Few<T, N> {
    fn push(&mut self, what: T) {
        if self.many.is_empty() && self.len < N {
            self.few[self.len] = what;
            self.len += 1;
        } else {
            if self.many.is_empty() {
                self.many.extend_from_slice(&self.few);
            }
            self.many.push(what);
        }
    }
}

impl<T, const N: usize> std::ops::Deref for Few<T, N> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        if self.many.is_empty() { &self.few[..self.len] } else { &self.many }
    }
}

impl<T, const N: usize> std::ops::DerefMut for Few<T, N> {
    fn deref_mut(&mut self) -> &mut [T] {
        if self.many.is_empty() { &mut self.few[..self.len] } else { &mut self.many }
    }
}

/// A table made afresh in dynamic slots, in a list ([`State::tables`]).
struct FreshTable {
    first: u32,
    /// The list's epoch ([`HostList::epoch`]) at which all its entries that
    /// these readers (a stage's list of what it reads, whether it stores, the
    /// tested depth target) read were brought up to date, and whether that read the
    /// tested depth target.
    epoch: u64,
    ready: Vec<((usize, usize, bool, usize, u8), u8)>,
}

/// Whether a sampled draw of `VICTORY_STALE_DRAWS` is being prepared on this
/// thread: what the list made ready before is gone through again, so that its
/// reads are seen (`crate::host::staledraws`). Never in a release build.
#[inline(always)]
fn stale_collecting() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        crate::host::staledraws::collecting()
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        false
    }
}

/// Whether a table a list reads again, with nothing changed in the list
/// since, is left as it is (`VICTORY_READY_ONCE=0`: every entry is gone
/// through again at every draw).
fn ready_once() -> bool {
    crate::toggled!("VICTORY_READY_ONCE")
}

/// A hash of records' words: 64 bits, two multiplications a record. (The
/// standard library's took 3 % of the recording threads' time.)
#[derive(Default)]
struct RecordHash(u64);

impl RecordHash {
    fn add(&mut self, [a, b, c]: [u32; 3]) {
        let fold = |x: u64, y: u64| {
            let p = u128::from(x) * u128::from(y);
            p as u64 ^ (p >> 64) as u64
        };
        let words = u64::from(a) << 32 | u64::from(b);
        let first = fold(self.0 ^ words ^ 0x2d35_8dcc_aa6c_78a5, 0x8bb8_4b93_962e_acc9 ^ u64::from(c));
        self.0 = fold(first ^ 0x4b33_a62e_d433_d4a3, 0x4d5a_2da5_1de1_aa47 ^ self.0.rotate_left(23)) ^ first;
    }
}

fn readable(list: &HostList, kind: ResourceType, view: &View) {
    const UNORDERED_ACCESS: u32 = 0x8;
    let placed = crate::descriptor::host::placed_texture(view);
    let view = placed.as_ref().unwrap_or(view);
    // Buffer views read title memory: their range is copied at submission;
    // what shaders write through unordered access goes back to it after.
    if let Some((shadow, address, len)) = crate::descriptor::host::buffer_copy(view) {
        shadow.refresh(list, address, len);
        #[cfg(feature = "diagnostics")]
        if kind == ResourceType::Srv && crate::host::staledraws::collecting() {
            crate::host::staledraws::view_read(&shadow, address, len, view);
        }
        if kind == ResourceType::Uav {
            // A shader that cannot store to buffers leaves the range as
            // the title has it: nothing to find afterwards.
            if STORES.get() || !write_skip() {
                #[cfg(feature = "diagnostics")]
                crate::host::wide_write(address, len, 0);
                shadow.gpu_writes(list, address, len);
            } else {
                #[cfg(feature = "diagnostics")]
                {
                    crate::copystat::add(crate::copystat::C::GpuWritesLeftOut, 1);
                    crate::copystat::add(crate::copystat::C::GpuWritesLeftOutBytes, len);
                }
            }
        }
    }
    match (view, kind) {
        (View::Shader(resource, desc), ResourceType::Srv) => {
            // A view the title placed, in another format, in the memory of
            // a texture the host writes: that texture's texels, copied on
            // the host (title memory does not have them).
            let aliased = crate::resource::alias_of(*resource as This)
                .is_some_and(|source| crate::texture::alias(list, *resource as This, source.get()));
            if !aliased
                && let Some(t) = crate::resource::host_copy(*resource as This)
                && t.flags() & 0x7 == 0
            {
                // (A texture the title writes: no target, depth or unordered
                // access, `crate::texture::title_written`.)
                // Of a texture the title placed, the levels the view shows.
                let first = match (&placed, view) {
                    (Some(_), View::Shader(_, Some(desc))) => crate::resource::first_mip(desc),
                    _ => 0,
                };
                crate::texture::upload_from(list, *resource as This, first);
            }
            // A depth texture shaders also write: what they wrote, first.
            list.twin_use(*resource as This, false, false);
            // The depth target the draw only tests is read in both ways at
            // once: both read states, which its preparation asks for too.
            let (bound_depth, ro_mask, read_mask) = TESTED_DEPTH.get();
            if bound_depth != 0 && bound_depth == *resource {
                // Rare branch: shader reads the currently bound depth target.
                #[cfg(feature = "diagnostics")]
                if ro_mask != 0b11 {
                    crate::host::DEPTH_READ_MODES[2].fetch_add(1, Ordering::Relaxed);
                }
                if crate::host::depth_planes() {
                    let plane = srv_plane(desc.as_ref());
                    let bit = 1u8 << plane;
                    if ro_mask & bit != 0 {
                        TESTED_DEPTH.set((bound_depth, ro_mask, read_mask | bit));
                        crate::list::ensure_plane_state(
                            list,
                            *resource as This,
                            plane,
                            DEPTH_READ | SHADER_RESOURCE,
                        );
                    } else {
                        crate::list::ensure_plane_state(
                            list,
                            *resource as This,
                            plane,
                            SHADER_RESOURCE,
                        );
                    }
                } else if ro_mask == 0b11 {
                    TESTED_DEPTH.set((bound_depth, ro_mask, 0b11));
                    crate::list::ensure_state(list, *resource as This, DEPTH_READ | SHADER_RESOURCE);
                } else {
                    crate::list::ensure_state(list, *resource as This, SHADER_RESOURCE);
                }
            } else {
                crate::list::ensure_srv_state(
                    list,
                    *resource as This,
                    desc.as_ref(),
                    SHADER_RESOURCE,
                );
            }
            #[cfg(feature = "diagnostics")]
            if tracing::enabled!(tracing::Level::DEBUG)
                && let Some(t) = crate::resource::host_resource(*resource as This)
            {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                if d.Flags.0 & 7 == 0 {
                    tracing::debug!(
                        resource = format_args!("{resource:#x}"),
                        ?d,
                        "a shader reads a texture the title fills"
                    );
                }
            }
        }
        (View::Unordered(resource, _, _), ResourceType::Uav) => {
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(*resource as This);
            // Some compute-written textures are also read by the title CPU.
            list.texture_written(*resource as This);
            // Unordered access to a depth texture is its colour twin's.
            if !list.twin_use(*resource as This, true, true) {
                crate::list::ensure_state(list, *resource as This, UNORDERED_ACCESS);
            }
        }
        _ => {}
    }
}

/// The pixel shaders whose draws get their slots listed
/// ([`State::slots_text`]): `VICTORY_LIST_SLOTS`, hash prefixes separated
/// by commas. None by default.
#[cfg(feature = "diagnostics")]
fn list_slots() -> &'static [String] {
    static LIST: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    LIST.get_or_init(|| {
        std::env::var("VICTORY_LIST_SLOTS")
            .unwrap_or_default()
            .split(',')
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .collect()
    })
}

/// A fingerprint of the 4 KiB of title memory at `at` (FNV-1a, 64 bits; of
/// 4 KiB of zeros it is always the same value, which `slots.py` knows), or
/// "unreadable".
#[cfg(feature = "diagnostics")]
fn print_4k(at: u64) -> String {
    let mut bytes = [0u8; 4096];
    if at == 0 || !crate::host::read_into(at as *const u8, &mut bytes) {
        return "unreadable".into();
    }
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for b in bytes {
        hash = (hash ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

/// The `bytes` of title memory at `at`: how many are mapped, and the
/// fingerprints of the first and the last 4 KiB (a texture's smallest
/// levels lie first, its largest last).
#[cfg(feature = "diagnostics")]
fn memory_state(at: u64, bytes: u64) -> String {
    let mapped = crate::texture::mapped_bytes(at as *const u8, bytes as usize);
    let last = at + bytes.saturating_sub(4096);
    format!("memory={at:#x} mapped={mapped}/{bytes} first4k={} last4k={}", print_4k(at), print_4k(last))
}

/// Title texture `this` for the frame listing: its size, whether it has a
/// host copy (not made here), its staging buffer's state, whether the host
/// copied into it, and its memory ([`memory_state`]).
#[cfg(feature = "diagnostics")]
fn texture_state(this: This) -> String {
    let Some((at, desc)) = crate::resource::texture_memory(this) else {
        return "not a texture".into();
    };
    // SAFETY: 56 bytes in the description's layout.
    let words = unsafe { std::ptr::from_ref(&desc).cast::<[u32; 14]>().read_unaligned() };
    let bytes = crate::resource::placed_bytes(&words).unwrap_or(0);
    let staged = match crate::texture::staged_state(this) {
        Some((uploaded, dirty)) => format!("staged=yes uploaded={uploaded} dirty={dirty}"),
        None => "staged=no".into(),
    };
    format!(
        "{}x{} f{} levels={} host_copy={} {staged} host_written={} title_fills={} {}",
        u64::from(words[4]) | u64::from(words[5]) << 32,
        words[6],
        words[8],
        words[7] >> 16,
        crate::resource::host_made(this).is_some(),
        crate::texture::host_wrote(this as usize),
        crate::resource::title_fills(this),
        memory_state(at as u64, bytes)
    )
}

/// A view of the title's heap for the frame listing: a texture with its
/// state ([`texture_state`]; a placed one that has no resource yet with
/// its memory alone), anything else in a few words.
#[cfg(feature = "diagnostics")]
fn view_state(view: Option<&View>) -> String {
    match view {
        None => "no view".into(),
        Some(View::Placed(false, r, d)) if r[0] != 1 => {
            let address = u64::from(d[10]) | u64::from(d[11]) << 32;
            let state = match crate::resource::texture_at_made(address, r) {
                Some(this) => texture_state(this),
                None => format!(
                    "{}x{} f{} levels={} resource=none {}",
                    u64::from(r[4]) | u64::from(r[5]) << 32,
                    r[6],
                    r[8],
                    r[7] >> 16,
                    memory_state(address, crate::resource::placed_bytes(r).unwrap_or(0))
                ),
            };
            // (Last, so that readers of the older lines still find
            // theirs: the level the view starts at, and how many it shows.)
            format!("placed texture view_format={} {state} view_levels={}+{}", d[0], d[4], d[5] as i32)
        }
        Some(View::Shader(r, d)) if crate::resource::texture_memory(*r as This).is_some() => {
            format!(
                "texture object {r:#x} view_format={} {} view_levels={}",
                d.as_ref().map_or(0, |d| d[0]),
                texture_state(*r as This),
                d.as_ref().map_or("all".to_owned(), |d| format!("{}+{}", d[4], d[5] as i32))
            )
        }
        Some(v) => format!("{v:?}").chars().take(80).collect(),
    }
}

/// A view in a few words (diagnostics builds).
#[cfg(feature = "diagnostics")]
fn describe(view: Option<&View>) -> String {
    let texture = |r: This| {
        crate::resource::host_made(r).map(|t| {
            // SAFETY: a live resource.
            let d = unsafe { t.GetDesc() };
            format!("{}x{} f{} flags {:#x} of {r:?}", d.Width, d.Height, d.Format.0, d.Flags.0)
        })
    };
    match view {
        None => "no view".into(),
        Some(v @ View::Shader(r, _)) => texture(*r as This)
            .unwrap_or_else(|| format!("buffer {:?}", crate::descriptor::host::buffer_range(v))),
        Some(v @ View::Unordered(r, ..)) => match texture(*r as This) {
            Some(t) => format!("uav texture {t}"),
            None => format!(
                "uav resource {r:#x} buffer {:?}",
                crate::descriptor::host::buffer_range(v)
            ),
        },
        Some(View::Placed(u, r, d)) => format!(
            "placed uav={u} dim {} {}x{} f{} layout {:#x} at {:#x}",
            r[0],
            u64::from(r[4]) | u64::from(r[5]) << 32,
            r[6],
            r[8],
            r[11],
            u64::from(d[10]) | u64::from(d[11]) << 32
        ),
        // The first four values, as a colour rectangle's constants are.
        Some(View::Constant(address, size))
            if *size >= 16 && crate::texture::committed(*address as *const u8, 16) =>
        {
            // SAFETY: 16 committed bytes of title memory.
            let v = unsafe { (*address as *const [f32; 4]).read_unaligned() };
            format!("Constant({address:#x}, {size}) {v:?}")
        }
        Some(v) => format!("{v:?}").chars().take(60).collect(),
    }
}

/// The console's own primitive topologies.
const TRIANGLE_FAN: u32 = 6;
const RECTANGLES: u32 = 17;
const LINE_LOOP: u32 = 18;
const QUADS: u32 = 19;
const QUAD_STRIP: u32 = 20;

/// Fixed-function state, straight onto the host list.
pub(crate) fn viewports(list: &HostList, viewports: &[D3D12_VIEWPORT]) {
    // SAFETY: an open list.
    unsafe { list.list.RSSetViewports(viewports) };
}

pub(crate) fn scissors(list: &HostList, rects: &[RECT]) {
    // SAFETY: an open list.
    unsafe { list.list.RSSetScissorRects(rects) };
}

pub(crate) fn blend_factor(list: &HostList, factor: Option<&[f32; 4]>) {
    // SAFETY: an open list.
    unsafe { list.list.OMSetBlendFactor(factor) };
}

pub(crate) fn stencil_ref(list: &HostList, reference: u32) {
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || format!("STENCIL REF {reference:#x}"));
    // SAFETY: an open list.
    unsafe { list.list.OMSetStencilRef(reference) };
}

pub(crate) fn depth_bounds(list: &HostList, min: f32, max: f32) {
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || {
        format!("DEPTH BOUNDS {min}..{max}")
    });
    if crate::host::host().is_some_and(|h| h.depth_bounds())
        && let Ok(l1) = list.list.cast::<ID3D12GraphicsCommandList1>()
    {
        // SAFETY: an open list on a device that supports depth bounds.
        unsafe { l1.OMSetDepthBounds(min, max) };
    }
}

/// The longest wait, in milliseconds, between two looks at a texture slot
/// whose memory is not there yet (`VICTORY_TEXTURE_LOOK_MS`, 1000 unless
/// set; `0`: about four seconds counted in passes, as before). The looks
/// back off 1, 2, 4, ... frames up to it. Measured (run light-22,
/// `crate::texlate`): from the last look that found a slot's memory away to
/// its upload, half under 0.5 s but nine in ten under 32 s: the memory had
/// come long before. Counted in passes the wait was often 256 frames (the
/// passes run several times a frame), 8.5 s at 30 frames a second: the
/// owner's run of 2026-11-27 had textures that waited for their memory
/// shown 12.5 s after their slot was written, of it 2 s on average between
/// the last look that found the memory away and the upload.
fn look_ms() -> Option<u64> {
    static MS: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        let ms = match std::env::var("VICTORY_TEXTURE_LOOK_MS") {
            Ok(v) => v.trim().parse::<u64>().ok().filter(|&ms| ms > 0)?,
            Err(_) => 1000,
        };
        tracing::info!(ms, "texture slots waiting for their memory are looked at at least this often (VICTORY_TEXTURE_LOOK_MS)");
        Some(ms)
    })
}

/// The milliseconds of a frame lately (a mean over the last frames), from
/// the pass's frame number and clock.
fn frame_ms(frame: u64, now: u64) -> u64 {
    use std::sync::Mutex;
    static LAST: Mutex<(u64, u64, f64)> = Mutex::new((0, 0, 50.0));
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let (was_frame, was_ms, mean) = *last;
    if frame > was_frame {
        if was_frame != 0 {
            let each = now.saturating_sub(was_ms) as f64 / (frame - was_frame) as f64;
            last.2 = mean * 0.9 + each.clamp(1.0, 2000.0) * 0.1;
        }
        last.0 = frame;
        last.1 = now;
    }
    (last.2 as u64).max(1)
}

/// Per-frame texture staging byte budget scaled from the adapter's local VRAM
/// budget (`None` keeps the 192 MiB 12 GiB baseline).
fn staging_budget_per_frame(vram_budget: Option<u64>) -> u64 {
    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;
    match vram_budget {
        Some(budget) if budget <= 6 * GIB => 96 * MIB,
        Some(budget) if budget >= 20 * GIB => 384 * MIB,
        Some(budget) if budget > 12 * GIB => 256 * MIB,
        _ => 192 * MIB,
    }
}

#[cfg(test)]
mod tests {
    use super::{
        DUE_AT_MOST, PUT_OFF_FRAMES, PUT_OFF_MS, PutOff, RecheckMetrics, Turn, append_changed_buffer_slots, pass_span,
        staging_budget_per_frame, turn_of,
    };

    /// A heap's id in the tests of [`PutOff`].
    const H: u64 = 1;

    /// `VICTORY_TEXTURE_PASS_MS`: a frame's passes share its time, and
    /// neither a bake nor a full list of due slots is ended by it.
    #[test]
    fn a_frames_time_is_shared_by_its_texture_passes_but_not_for_a_bake_or_a_backlog() {
        let ms = std::time::Duration::from_millis;
        let none = ms(0);
        // Not asked: as before.
        assert_eq!(pass_span(0, none, 100, false), None);
        // The frame's first pass has all of it; the second what the first
        // left.
        assert_eq!(pass_span(10, none, 100, false), Some(ms(10)));
        assert_eq!(pass_span(10, ms(6), 100, false), Some(ms(4)));
        // Nothing left: every slot is over the time (and not without limit).
        assert_eq!(pass_span(10, ms(12), 100, false), Some(none));
        // A bake's textures must be there, and a scene's first frames have
        // a full list.
        assert_eq!(pass_span(10, none, 100, true), None);
        assert_eq!(pass_span(10, none, DUE_AT_MOST, false), None);
        assert!(pass_span(10, none, DUE_AT_MOST - 1, false).is_some());
    }

    /// `VICTORY_TEXTURE_PASS_MS` with more work than the time in every
    /// frame, for 300 frames: nothing waits past the bound, what a slot
    /// shows with less than it should have is never put off, and all of it
    /// is done in the end. A frame's pass as `heap_textures` runs it: the
    /// slots in their turns, each asked of [`PutOff::takes`].
    #[test]
    fn work_over_the_frames_time_waits_no_longer_than_the_bound() {
        // A slot's work costs 1; the time allows 20 a frame; 60 arrive a
        // frame (6 shown with less, 30 not shown yet, 24 looks).
        const TIME: usize = 20;
        for frame_ms in [10u64, 40] {
            let mut waiting = PutOff::default();
            // (slot, write) -> (turn, the frame it came due at)
            let mut due: std::collections::BTreeMap<(u32, u64), (Turn, u64)> = Default::default();
            let mut next = 0u32;
            let (mut done, mut came, mut longest, mut most_taken) = (0usize, 0usize, 0u64, 0usize);
            for frame in 0..340u64 {
                let now = frame * frame_ms;
                if frame < 300 {
                    for i in 0..60 {
                        let turn = [Turn::Shown, Turn::Fresh, Turn::Look][usize::from(i >= 6) + usize::from(i >= 36)];
                        due.insert((next, u64::from(next)), (turn, frame));
                        next += 1;
                        came += 1;
                    }
                }
                let list: Vec<(u32, u64)> = due.keys().copied().collect();
                waiting.keep(H, &list, true);
                let ordered: Vec<(Turn, (u32, u64))> = list.iter().map(|slot| (due[slot].0, *slot)).collect();
                let ordered = waiting.order(H, ordered, frame, now);
                let mut taken = 0;
                for (turn, slot) in ordered {
                    if !waiting.takes(H, slot, Some((turn, taken >= TIME)), frame, now) {
                        assert_ne!(turn, Turn::Shown, "put off though a slot shows it");
                        continue;
                    }
                    waiting.taken(H, slot.0, frame, now);
                    let (_, since) = due.remove(&slot).unwrap();
                    longest = longest.max(frame - since);
                    if turn == Turn::Shown {
                        assert_eq!(since, frame);
                    }
                    taken += 1;
                    done += 1;
                }
                most_taken = most_taken.max(taken);
                let [count, frames, ms] = waiting.waiting(frame, now);
                assert_eq!(count as usize, due.len());
                assert!(frames < PUT_OFF_FRAMES && ms < PUT_OFF_MS, "{frames} frames, {ms} ms");
            }
            // The bound, in frames or in milliseconds, whichever is first.
            let bound = PUT_OFF_FRAMES.min(PUT_OFF_MS.div_ceil(frame_ms));
            assert_eq!(longest, bound, "at {frame_ms} ms a frame");
            assert_eq!((done, due.len()), (came, 0));
            // Over the time in every frame: a frame takes what came in one.
            assert_eq!(most_taken, 60);
            assert_eq!(waiting.ever[3], bound);
            assert!(waiting.ever[1] > 0 && waiting.ever[0] > waiting.ever[1]);
            assert!(waiting.ever[2] <= 54 * (bound + 1));
        }
    }

    /// Review 1: a slot whose host slot is made from the record it holds
    /// shows its texture already. More of its memory mapped, or room back
    /// for it, makes the queue forget it was uploaded in part (`mapped` 0,
    /// not an earlier view either): it is still [`Turn::Shown`], never put
    /// off, and not [`Turn::Fresh`].
    #[test]
    fn a_slot_that_shows_its_texture_already_is_never_put_off() {
        // (mapped in part, due for a look, made from this record, from an earlier view)
        assert_eq!(turn_of(false, false, true, false), Turn::Shown);
        assert_eq!(turn_of(true, false, false, false), Turn::Shown);
        assert_eq!(turn_of(false, false, false, true), Turn::Shown);
        assert_eq!(turn_of(false, true, true, false), Turn::Look);
        assert_eq!(turn_of(false, false, false, false), Turn::Fresh);
        let mut waiting = PutOff::default();
        let turn = turn_of(false, false, true, false);
        assert!(waiting.takes(H, (5, 9), Some((turn, true)), 10, 1000), "taken over the time");
        assert_eq!(waiting.waiting(10, 1000), [0, 0, 0]);
    }

    /// Review 2a: slots put off past the bound go first, the oldest first,
    /// ahead of every turn, so that a pass ended by its bytes, its span or
    /// a full card still reaches them.
    #[test]
    fn slots_past_their_bound_go_first_the_oldest_first() {
        let mut waiting = PutOff::default();
        assert!(!waiting.takes(H, (1, 1), Some((Turn::Look, true)), 0, 0));
        assert!(!waiting.takes(H, (2, 1), Some((Turn::Fresh, true)), 1, 10));
        assert!(!waiting.takes(H, (6, 1), Some((Turn::Fresh, true)), 4, 40));
        // At frame 5, 50 ms: 1 and 2 are past the bound, 6 is not.
        let slots = vec![
            (Turn::Shown, (3, 1)),
            (Turn::Fresh, (6, 1)),
            (Turn::Fresh, (2, 1)),
            (Turn::Look, (4, 1)),
            (Turn::Look, (1, 1)),
        ];
        let order: Vec<u32> = waiting.order(H, slots, 5, 50).into_iter().map(|(_, (index, _))| index).collect();
        assert_eq!(order, vec![1, 2, 3, 6, 4]);
        // Another heap's slots of the same numbers are not past for this one.
        let other: Vec<u32> = waiting.order(H + 1, vec![(Turn::Look, (1, 1)), (Turn::Shown, (3, 1))], 5, 50).into_iter().map(|(_, (index, _))| index).collect();
        assert_eq!(other, vec![3, 1]);
    }

    /// Review 2b: a slot put off keeps the time it was first put off at
    /// while it is written again or its memory is noticed changed (a new
    /// write number each), until a pass takes it; one no longer due is
    /// forgotten.
    #[test]
    fn a_slot_put_off_keeps_its_first_time_until_it_is_taken() {
        let mut waiting = PutOff::default();
        assert!(!waiting.takes(H, (7, 1), Some((Turn::Fresh, true)), 10, 1000));
        assert!(!waiting.takes(H, (8, 1), Some((Turn::Look, true)), 10, 1000));
        // Written again (or a remap notice): due as write 2.
        waiting.keep(H, &[(7, 2), (8, 1)], true);
        assert!(!waiting.takes(H, (7, 2), Some((Turn::Fresh, true)), 12, 1020));
        assert!(!waiting.must((H, 7), 13, 1030));
        assert!(waiting.must((H, 7), 14, 1040), "4 frames after it was first put off");
        assert_eq!(waiting.waiting(14, 1040), [2, 4, 40]);
        // Taken by the bound, its wait counted from the first time.
        assert!(waiting.takes(H, (7, 3), Some((Turn::Fresh, true)), 14, 1040));
        waiting.taken(H, 7, 14, 1040);
        assert_eq!(waiting.ever[3], 4);
        // Slot 8 is no longer due: forgotten.
        waiting.keep(H, &[], true);
        assert_eq!(waiting.waiting(14, 1040), [0, 0, 0]);
    }

    /// Review 3: a pass with no limit (the switch gone off under
    /// `VICTORY_AB`, or a full list) takes what was put off, so the backlog
    /// it says next is what is left; slots are kept by heap and slot.
    #[test]
    fn a_pass_without_limit_ends_the_backlog_of_its_heap_only() {
        let mut waiting = PutOff::default();
        assert!(!waiting.takes(H, (7, 1), Some((Turn::Fresh, true)), 10, 1000));
        assert!(!waiting.takes(H + 1, (7, 1), Some((Turn::Fresh, true)), 10, 1000));
        assert_eq!(waiting.waiting(11, 1010), [2, 1, 10]);
        // Heap H's pass, no limit: it takes slot 7.
        assert!(waiting.takes(H, (7, 1), None, 11, 1010));
        waiting.taken(H, 7, 11, 1010);
        assert_eq!(waiting.waiting(11, 1010), [1, 1, 10]);
        // Heap H has nothing due: heap H + 1's slot 7 stays.
        waiting.keep(H, &[], true);
        assert_eq!(waiting.waiting(12, 1020), [1, 2, 20]);
        assert!(waiting.takes(H + 1, (7, 1), None, 12, 1020));
        waiting.taken(H + 1, 7, 12, 1020);
        assert_eq!(waiting.waiting(12, 1020), [0, 0, 0]);
    }

    /// Re-review 1: a slot the pass means to take, past its bound, and
    /// then finds no room for (the card or its staging refused) is not
    /// taken: it keeps the time it was first put off at and stays first in
    /// the next pass's order, so repeated refusals do not make it wait
    /// the bound again and again.
    #[test]
    fn a_slot_refused_room_keeps_its_time_and_its_place() {
        let mut waiting = PutOff::default();
        assert!(!waiting.takes(H, (7, 1), Some((Turn::Fresh, true)), 0, 0));
        // Frame 4: past the bound, the pass takes it, and is refused room
        // (no `taken`).
        assert!(waiting.takes(H, (7, 1), Some((Turn::Fresh, true)), 4, 40));
        assert_eq!(waiting.waiting(5, 50), [1, 5, 50]);
        // Frame 5: still past, first ahead of a shown slot, taken at once.
        let order: Vec<u32> =
            waiting.order(H, vec![(Turn::Shown, (3, 1)), (Turn::Fresh, (7, 1))], 5, 50).into_iter().map(|(_, (i, _))| i).collect();
        assert_eq!(order, vec![7, 3]);
        assert!(waiting.takes(H, (7, 1), Some((Turn::Fresh, true)), 5, 50));
        // Uploaded this time: its wait counted from the first put-off.
        waiting.taken(H, 7, 5, 50);
        assert_eq!((waiting.waiting(5, 50), waiting.ever[3], waiting.ever[4]), ([0, 0, 0], 5, 50));
    }

    /// Re-review 2: a pass over a full queue sees only the first slots due
    /// (its list is cut at its most): what was put off of the others is
    /// kept, not forgotten.
    #[test]
    fn a_list_cut_at_its_most_forgets_nothing() {
        let mut waiting = PutOff::default();
        assert!(!waiting.takes(H, (70, 1), Some((Turn::Fresh, true)), 0, 0));
        assert!(!waiting.takes(H, (9000, 1), Some((Turn::Fresh, true)), 0, 0));
        // A list of the first slots due, cut: slots 70 and 9000 are not in it.
        let cut: Vec<(u32, u64)> = (0..10).map(|i| (i, 1)).collect();
        waiting.keep(H, &cut, false);
        assert_eq!(waiting.waiting(1, 10), [2, 1, 10]);
        assert!(waiting.must((H, 9000), 4, 40), "its first time kept");
        // A whole list without them: both forgotten.
        waiting.keep(H, &cut, true);
        assert_eq!(waiting.waiting(1, 10), [0, 0, 0]);
    }

    #[test]
    fn heap_sweep_merges_dirty_slots_without_revisiting() {
        let mut scheduled = vec![0, 16, 32, 48];
        append_changed_buffer_slots(&mut scheduled, vec![2, 16, 20, 48, 64]);
        // Slot 64 can have left the buffer set since it was marked dirty.
        assert_eq!(scheduled, [0, 16, 32, 48, 2, 20, 64]);

        let mut scheduled = vec![1, 17, 33];
        append_changed_buffer_slots(&mut scheduled, vec![1, 17, 33]);
        assert_eq!(scheduled, [1, 17, 33]);
        append_changed_buffer_slots(&mut scheduled, vec![]);
        assert_eq!(scheduled, [1, 17, 33]);

        let mut scheduled = Vec::new();
        append_changed_buffer_slots(&mut scheduled, vec![1, 17, 33]);
        assert_eq!(scheduled, [1, 17, 33]);
    }

    #[test]
    fn texture_recheck_metrics_count_only_requested_samples_and_wall_time() {
        use std::time::Duration;
        let mut metrics = RecheckMetrics::default();
        metrics.fingerprint(24 << 10, Duration::from_nanos(500));
        metrics.fingerprint(256 << 10, Duration::from_nanos(2100));
        assert_eq!(metrics.fingerprints, 2);
        assert_eq!(metrics.requested_sample_bytes, 72 << 10);
        assert_eq!(metrics.fingerprint_wall_ns, 2600);
        assert_eq!(metrics.changed_staged, 0);
        assert_eq!(metrics.changed_ahead, 0);
    }

    #[test]
    fn staging_budget_scales_with_vram_budget() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        assert_eq!(staging_budget_per_frame(None), 192 * MIB);
        assert_eq!(staging_budget_per_frame(Some(4 * GIB)), 96 * MIB);
        assert_eq!(staging_budget_per_frame(Some(6 * GIB)), 96 * MIB);
        assert_eq!(staging_budget_per_frame(Some(8 * GIB)), 192 * MIB);
        assert_eq!(staging_budget_per_frame(Some(12 * GIB)), 192 * MIB);
        assert_eq!(staging_budget_per_frame(Some(13 * GIB)), 256 * MIB);
        assert_eq!(staging_budget_per_frame(Some(14 * GIB)), 256 * MIB);
        assert_eq!(staging_budget_per_frame(Some(16 * GIB)), 256 * MIB);
        assert_eq!(staging_budget_per_frame(Some(20 * GIB)), 384 * MIB);
        assert_eq!(staging_budget_per_frame(Some(24 * GIB)), 384 * MIB);
        assert_eq!(staging_budget_per_frame(Some(32 * GIB)), 384 * MIB);
    }
}

#[cfg(test)]
mod record_hash_tests {
    use super::{Few, RecordHash};

    #[test]
    fn a_few_things_are_kept_in_order_however_many() {
        for n in 0..10u32 {
            let mut few: Few<u32, 4> = Few::default();
            (0..n).for_each(|i| few.push(n - i));
            assert_eq!(few.to_vec(), (0..n).map(|i| n - i).collect::<Vec<_>>());
            few.sort_unstable();
            assert_eq!(few.to_vec(), (1..=n).collect::<Vec<_>>());
        }
    }

    #[test]
    fn records_that_differ_hash_apart() {
        let of = |records: &[[u32; 3]]| {
            let mut h = RecordHash::default();
            records.iter().for_each(|r| h.add(*r));
            h.0
        };
        let mut seen = std::collections::HashSet::new();
        // One record, one word or two of it different; runs of zeros; order.
        for a in 0..64u32 {
            for b in 0..64u32 {
                for c in [0, 1, 0x8000_0000, u32::MAX] {
                    assert!(seen.insert(of(&[[a, b, c]])));
                    assert!(seen.insert(of(&[[1, 2, 3], [a, b, c]])));
                    assert!(seen.insert(of(&[[a, b, c], [1, 2, 3], [0, 0, 0]])));
                }
            }
        }
        assert!(seen.insert(of(&[])));
        // (One record of zeros is among the above.)
        let zeros: Vec<u64> = (2..100).map(|n| of(&vec![[0; 3]; n])).collect();
        assert!(zeros.iter().all(|h| seen.insert(*h)));
    }
}

/// Tests: the pass over `heap`'s buffer views, as [`State::heap_buffers`]
/// runs it once a frame (not aside): host slots made, the copies' spans
/// refreshed at `list`'s submission.
#[cfg(all(test, windows))]
pub(crate) fn test_heap_buffer_pass(
    list: &HostList,
    heap: &crate::descriptor::Heap,
    host: &crate::descriptor::host::HostHeap,
) {
    for (shadow, from, to) in heap_buffer_pass(heap, host, crate::frame::current()) {
        shadow.refresh(list, from, to - from);
    }
}

/// Tests: what a draw does for a view it reads through a table ([`readable`]).
#[cfg(all(test, windows))]
pub(crate) fn test_readable(list: &HostList, unordered: bool, view: &View) {
    readable(list, if unordered { ResourceType::Uav } else { ResourceType::Srv }, view);
}

#[cfg(all(test, windows))]
pub(crate) fn test_heap_textures(
    list: &HostList,
    heap: &crate::descriptor::Heap,
    host: &crate::descriptor::host::HostHeap,
) {
    State::default().heap_textures(list, heap, host);
}

#[cfg(test)]
mod batch_mode_tests {
    use super::{alternated, batch_mode};

    /// `VICTORY_INDIRECT_BATCH` as it starts, and as `VICTORY_AB` alternates
    /// it: the whole of it against none, and dispatches leaving batches open
    /// against ending them (`VICTORY_INDIRECT_BATCH_LATE`).
    #[test]
    fn batches_as_asked_and_as_alternated() {
        assert_eq!([batch_mode(None), batch_mode(Some("1")), batch_mode(Some("0")), batch_mode(Some("2"))], [1, 1, 0, 2]);
        for asked in [0u8, 1, 2] {
            assert_eq!(alternated(asked, None, None), asked);
            assert_eq!(alternated(asked, Some(false), None), 0);
            assert_eq!(alternated(asked, Some(true), None), asked.max(1));
            // Off stays off, whatever dispatches would do.
            assert_eq!(alternated(asked, Some(false), Some(true)), 0);
            assert_eq!(alternated(asked, Some(true), Some(true)), 2);
            assert_eq!(alternated(asked, Some(true), Some(false)), 1);
        }
        assert_eq!([alternated(0, None, Some(true)), alternated(1, None, Some(true)), alternated(2, None, Some(false))], [0, 2, 1]);
    }

    /// A record read from a batch kept open over dispatches is proven old
    /// if a dispatch of the list since the pass was declared to write its
    /// bytes, and possibly old if a shader was recorded to write its copy
    /// since, or one since stores where nobody declares it.
    #[test]
    fn a_record_of_a_batch_kept_open_may_be_old() {
        use super::{Stale, Writes, record_bytes, stale};
        // Nothing recorded since.
        assert_eq!(stale(None, 7, 7, false, false), Stale::No);
        // A write of the copy recorded since the pass, not known to be of
        // the record's bytes: elsewhere in it, or by another thread's list.
        assert_eq!(stale(None, 7, 8, false, false), Stale::Possible);
        // A dispatch since that can pick views by index, and one that can
        // store through raw addresses (declared once a list and buffer: the
        // count is as it was): whatever the copy.
        assert_eq!(stale(None, 7, 7, true, false), Stale::Possible);
        assert_eq!(stale(None, 7, 7, false, true), Stale::Possible);
        // Declared to write the record's bytes through a view of that
        // extent: proven, whatever else. Through a root view only, which
        // is declared to the copy's end: possible.
        assert_eq!(stale(Some(true), 7, 8, false, false), Stale::Proven);
        assert_eq!(stale(Some(true), 7, 8, true, true), Stale::Proven);
        assert_eq!(stale(Some(false), 7, 8, false, false), Stale::Possible);

        // The ranges declared, against a dispatch record at byte 32.
        let mut writes = Writes::default();
        writes.add((5, 64, 128), false);
        writes.add((6, 0, 4096), false);
        let (from, to) = (32, 32 + record_bytes(2));
        assert_eq!(to, 44);
        // Elsewhere in the copy; another copy.
        assert_eq!(writes.overlap(5, from, to), None);
        assert_eq!(writes.overlap(7, from, to), None);
        // Up to its first byte and from its last one on: not, and one byte in.
        writes.add((5, 0, 32), false);
        writes.add((5, 44, 48), false);
        assert_eq!(writes.overlap(5, from, to), None);
        // A root view from byte 16 to the copy's end holds the record
        // without being known to: only that. A view's own extent: proven,
        // also when the same bytes were a root view's first.
        writes.add((5, 16, 4096), true);
        assert_eq!(writes.overlap(5, from, to), Some(false));
        writes.add((5, 43, 48), false);
        assert_eq!(writes.overlap(5, from, to), Some(true));
        assert_eq!(writes.overlap(6, from, to), Some(true));
        writes.add((8, 0, 64), true);
        assert_eq!(writes.overlap(8, from, to), Some(false));
        writes.add((8, 0, 64), false);
        assert_eq!(writes.overlap(8, from, to), Some(true));
        // The same range again takes no place; past eight nothing is kept.
        for k in 0..8 {
            writes.add((5, 43, 48), true);
            writes.add((9, k * 100, k * 100 + 4), false);
        }
        assert_eq!(writes.n, 8);
        assert_eq!(writes.overlap(5, from, to), Some(true));
        assert_eq!([record_bytes(0), record_bytes(1), record_bytes(10)], [16, 20, 12]);
    }

}

#[cfg(all(test, windows))]
mod depth_read_state_tests;
#[cfg(all(test, windows, feature = "diagnostics"))]
mod geometry_order_tests;

/// A list's root views' holds, counted for the holder line
/// (`VICTORY_WINDOW_HOLDS=1`, [`RootSlots`]).
#[cfg(test)]
mod root_holds_tests {
    /// Counted where the list is (open, closed, sent), moved when it closes
    /// and is sent, and given up when the list's state goes (its reset).
    /// `VICTORY_WINDOW_HOLDS=1 <test exe> draw::root_holds_tests::a_lists_root_views_are_counted_by_its_state_until_its_reset --exact --ignored --nocapture`.
    #[test]
    #[ignore = "native D3D12: a window on the host GPU; a process of its own (--exact --ignored --test-threads=1)"]
    fn a_lists_root_views_are_counted_by_its_state_until_its_reset() {
        if crate::host::host().is_none() {
            println!("SKIPPED: no host GPU");
            return;
        }
        assert!(crate::window_holds::on(), "run with VICTORY_WINDOW_HOLDS=1: nothing is counted without it");
        let at = 0xd_4000_0000u64;
        let copy = crate::shadow::find(at, 1).expect("a root view's window");
        let other = crate::shadow::find(at + 2 * (4 << 20), 1).expect("another");
        let mut slots = super::RootSlots::default();
        slots.insert((1, at), (7, Some(copy.clone())));
        slots.insert((1, 0), (8, None));
        assert_eq!((copy.root_holds(), std::sync::Arc::strong_count(&copy)), ([1, 0, 0], 3), "the table, this test and the list");
        slots.phase(1);
        assert_eq!(copy.root_holds(), [0, 1, 0], "closed");
        slots.phase(2);
        slots.phase(2);
        assert_eq!(copy.root_holds(), [0, 0, 1], "sent");
        // A key bound anew gives up what it held.
        slots.insert((1, at), (7, Some(other.clone())));
        assert_eq!((copy.root_holds(), other.root_holds()), ([0; 3], [0, 0, 1]));
        assert_eq!(slots.get(&(1, at)).map(|slot| slot.0), Some(7));
        drop(slots);
        assert_eq!((other.root_holds(), std::sync::Arc::strong_count(&other)), ([0; 3], 2), "given up with the list's state");
    }
}
