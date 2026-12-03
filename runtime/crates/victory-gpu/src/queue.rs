//! Command queues. Submitted lists run on the host GPU and are waited for,
//! so fence signals complete at once.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::object::{self, E_INVALIDARG, HRESULT, Iid, Object, QUEUE, S_OK, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

#[cfg(windows)]
mod behind;

pub(crate) const QUEUE_IIDS: [Iid; 4] = [
    guid(
        0x0ec870a6,
        0x5d7e,
        0x4c22,
        [0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct QueueDesc {
    pub(crate) kind: u32,
    pub(crate) priority: i32,
    pub(crate) flags: u32,
    pub(crate) nodes: u32,
}

/// The title reads the list type right after the header.
#[repr(C)]
struct Queue {
    object: Object,
    kind: u32,
    desc: QueueDesc,
    /// What the queue was given after a wait for a fence that had not been
    /// reached, in order; it runs when the fence gets there.
    #[cfg(windows)]
    held: std::sync::Mutex<Vec<Held>>,
    /// Strictly monotonic queue identity under `VICTORY_PREBUILD_V2=1`
    /// (`0` when disabled so `Drop` takes zero locks, R4-2).
    #[cfg(windows)]
    v2_id: u32,
    /// Set to `true` before pushing `this` onto [`WAITING`] so `Drop for Queue`
    /// removes `this` under [`RELEASING`] before deallocation (zero extra locks
    /// for queues that never enter [`WAITING`], R4-2).
    #[cfg(windows)]
    in_waiting: AtomicBool,
    #[cfg(all(test, windows))]
    drop_probe: DropProbe,
}
const _: () = assert!(std::mem::offset_of!(Queue, kind) == 0x10);

#[cfg(all(test, windows))]
#[derive(Default)]
struct DropProbe(Option<Box<dyn FnOnce() + Send>>);

#[cfg(all(test, windows))]
impl Drop for DropProbe {
    fn drop(&mut self) {
        if let Some(f) = self.0.take() {
            f();
        }
    }
}

#[cfg(windows)]
impl Drop for Queue {
    fn drop(&mut self) {
        let addr = std::ptr::from_ref(self) as usize;
        // Remove from `WAITING` under `RELEASING` BEFORE Box deallocation so
        // `release_held` can never observe or dereference a destroyed queue
        // or a newly allocated queue reusing `addr` (R4-2).
        if self.in_waiting.load(Ordering::Acquire) {
            let _releasing = lock(&RELEASING);
            lock(&WAITING).retain(|&q| q != addr);
        }
        // Clean up queue identity and provenance BEFORE deallocation so the
        // allocator cannot recycle `addr` while stale entries exist, and
        // delayed jobs carrying `v2_id` cannot republish metadata (R4-2).
        if self.v2_id != 0 {
            if let Some(ids) = QUEUE_IDENTITIES.get() {
                let mut guard = ids.write().unwrap_or_else(|e| e.into_inner());
                if guard.get(&addr).copied() == Some(self.v2_id) {
                    guard.remove(&addr);
                }
            }
            crate::prebuild_v2::on_queue_released(self.v2_id);
        }
    }
}

/// Maps live guest `ID3D12CommandQueue` addresses to globally unique monotonic
/// queue identities (`>= 16`; `0`/`2`/`3` remain reserved for fallback/internal
/// copy queues) so background submission threads distinguish multiple queues of
/// the same D3D12 type without dereferencing guest queue pointers (N-04, R3-2, R4-2).
#[cfg(windows)]
static QUEUE_IDENTITIES: std::sync::OnceLock<std::sync::RwLock<std::collections::HashMap<usize, u32>>> =
    std::sync::OnceLock::new();

#[cfg(windows)]
static NEXT_QUEUE_ID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(16);

#[cfg(windows)]
pub(super) fn queue_id(addr: usize) -> u32 {
    if !crate::prebuild_v2::on() || addr == 0 {
        return 0;
    }
    let Some(ids) = QUEUE_IDENTITIES.get() else {
        return 0;
    };
    ids.read()
        .unwrap_or_else(|e| e.into_inner())
        .get(&addr)
        .copied()
        .unwrap_or(0)
}

#[cfg(all(test, windows))]
pub(crate) fn test_queue_id(addr: usize) -> u32 {
    queue_id(addr)
}

#[cfg(all(test, windows))]
pub(crate) fn test_queue_identities_contains(addr: usize) -> bool {
    QUEUE_IDENTITIES.get().is_some_and(|ids| {
        ids.read()
            .unwrap_or_else(|e| e.into_inner())
            .contains_key(&addr)
    })
}

#[cfg(all(test, windows))]
pub(crate) fn test_waiting_contains(addr: usize) -> bool {
    lock(&WAITING).contains(&addr)
}

#[cfg(all(test, windows))]
pub(crate) fn test_set_drop_probe(this: This, f: impl FnOnce() + Send + 'static) {
    // SAFETY: caller holds exclusive access to live `Queue` prior to final `Release()`.
    unsafe { (*this.cast_mut().cast::<Queue>()).drop_probe = DropProbe(Some(Box::new(f))) };
}

#[cfg(all(test, windows))]
pub(crate) fn test_park_queue_in_waiting(this: This, fence: This, value: u64) {
    let fid = crate::fence::fence_id(fence);
    lock(&queue(this).held).push(Held::Wait(fence as usize, fid, value));
    note_waiting(this);
}

/// One thing a waiting queue holds back.
#[cfg(windows)]
enum Held {
    /// The queue waits for the fence `(addr, v2_id, value)` to reach the value.
    Wait(usize, u64, u64),
    /// A list of the next submission waits for a memory value.
    Value(crate::list::ValueWait),
    /// A submission: the lists' host sides, taken from the title's lists
    /// (which it may reset meanwhile), and the order they run in.
    Run(Vec<crate::list::Detached>, Vec<usize>),
    /// A signal of the queue's `(fence_addr, v2_id, value)`, due after what it holds before it.
    Signal(usize, u64, u64),
}

/// The queues that hold something (their addresses).
#[cfg(windows)]
static WAITING: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());

/// Serializes draining/clearing [`WAITING`] between [`release_held`] and
/// `Drop for Queue` (R4-2).
#[cfg(windows)]
static RELEASING: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(windows)]
fn note_waiting(this: This) {
    queue(this).in_waiting.store(true, Ordering::Release);
    let mut waiting = lock(&WAITING);
    if !waiting.contains(&(this as usize)) {
        waiting.push(this as usize);
    }
}

#[cfg(windows)]
fn lock<T>(mutex: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether queues wait for fences. `VICTORY_QUEUE_WAIT=0`: they do not,
/// and every submission runs when it is made (as before).
#[cfg(windows)]
fn waits() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_QUEUE_WAIT").is_none_or(|v| v != "0"))
}

/// Whether a submission is held list by list: the lists before the first
/// one whose wait for a memory value is not met run at once, and each list
/// that waits is held with the lists after it, behind its own waits.
/// Holding a submission whole made the title's queues wait for each other:
/// a graphics submission was held for a value a compute list writes, and
/// that compute list for a value an earlier list of the same graphics
/// submission writes. Nothing moved until the present forced it, and the
/// title reached its present only after waiting about 2.5 s, every frame
/// (runs 27-30: 2.4-2.9 s from the last submission to the present call,
/// 13-32 ms before waits were honoured; the frame's main graphics
/// submissions, 88 lists, ran forced, the compute lists before them).
/// On by default; `VICTORY_SPLIT_WAITS=0` holds whole submissions, as
/// before.
#[cfg(windows)]
fn split() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SPLIT_WAITS").is_none_or(|v| v != "0"))
}

/// Whether a list is cut into host lists at its waits for memory values
/// (`crate::list::cut`), and a queue runs a submission part by part: it
/// stands at each wait until the value is in memory, with everything
/// recorded before the wait run and its bottom-of-pipe writes done, as on
/// the console. Held list by list ([`split`]) a wait still held its whole
/// list: the title's lists are chains of jobs, each behind a wait for a
/// value another queue's list writes in the middle of its own chain
/// (frame 858 of run 33: a compute list of 433 commands with 13 waits;
/// graphics lists of the form "341 dispatches, wait, draws"), so two lists
/// each waited for a write behind the other's wait and only the present
/// moved them, in the wrong order.
/// On by default where waits are honoured list by list;
/// `VICTORY_CUT_WAITS=0` holds whole lists, as before.
#[cfg(windows)]
pub(crate) fn cuts() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    waits() && split() && *ON.get_or_init(|| std::env::var_os("VICTORY_CUT_WAITS").is_none_or(|v| v != "0"))
}

/// Whether a present runs what queues still hold (on by default: a wait
/// is not kept across frames). `VICTORY_WAIT_FORCE=0` keeps it held: for
/// finding out whether the title's waits reach across its presents; a
/// wait nothing ever meets then stops the title for good.
#[cfg(windows)]
fn forces() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WAIT_FORCE").is_none_or(|v| v != "0"))
}

/// A submission to a queue whose lists are cut at their waits ([`cuts`]).
/// The lists before the first one that waits run at once if the queue
/// holds nothing; the rest goes behind what the queue holds, part by part
/// (`crate::list::detach_parts`): the waits of a part, then its host
/// lists. [`release_held`] runs the queue's line as far as the values are
/// there, now and whenever a submission has run.
#[cfg(windows)]
fn submit_cut(this: This, lists: &[This]) {
    let Some(host) = crate::host::host() else {
        return;
    };
    let first = if lock(&queue(this).held).is_empty() {
        lists
            .iter()
            .position(|&l| crate::list::cut_list(l))
            .unwrap_or(lists.len())
    } else {
        0
    };
    #[cfg(feature = "diagnostics")]
    crate::capture::op(this as usize, || {
        let named: Vec<String> = lists
            .iter()
            .map(|&l| match crate::list::recording_address(l) {
                Some(address) => format!("{address:#x}"),
                None => format!("title {l:?}"),
            })
            .collect();
        format!(
            "SUBMIT queue kind {:?} held {} lists {named:?} (the first {first} run at once, the rest part by part)",
            Some(queue(this).kind),
            first < lists.len()
        )
    });
    if first > 0 && crate::host::late() {
        // Sent to the card and not waited for: their host sides are taken
        // from the title's lists (which it may reset before they have run)
        // and come back, with their tables' slots, when they are settled.
        let (taken, order) = crate::list::detach(&lists[..first]);
        let _q = crate::prebuild_v2::on()
            .then(|| crate::prebuild_v2::enter_submit_queue(queue_id(this as usize)));
        host.execute_late(taken, order);
    } else if first > 0 {
        let _q = crate::prebuild_v2::on()
            .then(|| crate::prebuild_v2::enter_submit_queue(queue_id(this as usize)));
        run_at_once(host, &lists[..first]);
    }
    if first < lists.len() {
        let parts = crate::list::detach_parts(&lists[first..]);
        static SEEN: AtomicU64 = AtomicU64::new(0);
        if SEEN.fetch_add(1, Ordering::Relaxed) < 8 {
            tracing::info!(
                kind = queue(this).kind,
                lists = lists.len(),
                run_at_once = first,
                parts = parts.len(),
                waits = parts.iter().map(|p| p.0.len()).sum::<usize>(),
                "a submission is given to its queue part by part (its lists wait for memory values)"
            );
        }
        {
            let mut held = lock(&queue(this).held);
            for (waits, taken, order) in parts {
                held.extend(waits.into_iter().map(Held::Value));
                held.push(Held::Run(taken, order));
            }
        }
        note_waiting(this);
    }
    // What ran may be what another queue waits for, and what was just
    // given to the queue may be free to run already.
    release_held(false);
}

/// Execute attached recordings. Their descriptor tables stay reserved
/// until reset or release because these lists can run again.
#[cfg(windows)]
fn run_at_once(host: &crate::host::Host, lists: &[This]) {
    let (taken, order) = crate::list::detach(lists);
    run_synchronous(host, taken, order);
}

#[cfg(windows)]
fn run_synchronous(host: &crate::host::Host, lists: Vec<crate::list::Detached>, order: Vec<usize>) {
    let cuts = crate::list::execution_ends(&lists, &order);
    let mut from = 0;
    for to in cuts.into_iter().chain([order.len()]) {
        let runs: Vec<_> = order[from..to].iter().map(|&i| lists[i].host()).collect();
        host.execute(&runs);
        from = to;
    }
    crate::list::recycle(lists, &order);
}

/// A submission to a queue that honours waits, list by list ([`split`]).
/// shortcut: a wait still holds its whole list, not only the commands
/// after it.
#[cfg(windows)]
fn submit_split(this: This, lists: &[This]) {
    let Some(host) = crate::host::host() else {
        return;
    };
    let by = crate::list::waits_by_list(lists);
    // Behind what the queue already holds, nothing runs now.
    let cut = if lock(&queue(this).held).is_empty() {
        (0..lists.len())
            .find(|&i| by[i].iter().any(|w| !w.met()))
            .unwrap_or(lists.len())
    } else {
        0
    };
    #[cfg(feature = "diagnostics")]
    crate::capture::op(this as usize, || {
        let named: Vec<String> = lists
            .iter()
            .map(|&l| match crate::list::recording_address(l) {
                Some(address) => format!("{address:#x}"),
                None => format!("title {l:?}"),
            })
            .collect();
        format!(
            "SUBMIT queue kind {:?} held {} lists {named:?} (the first {cut} run at once)",
            Some(queue(this).kind),
            cut < lists.len()
        )
    });
    if cut > 0 {
        let _q = crate::prebuild_v2::on()
            .then(|| crate::prebuild_v2::enter_submit_queue(queue_id(this as usize)));
        run_at_once(host, &lists[..cut]);
    }
    if cut < lists.len() {
        static SEEN: AtomicU64 = AtomicU64::new(0);
        if SEEN.fetch_add(1, Ordering::Relaxed) < 8 {
            tracing::info!(
                kind = queue(this).kind,
                lists = lists.len(),
                run_at_once = cut,
                waits = ?by[cut],
                "lists of a submission are held for a memory value"
            );
        }
        let mut pieces: Vec<Held> = Vec::new();
        let mut from = cut;
        while from < lists.len() {
            // Up to the next list that waits for anything (met or not: it
            // is looked at again when its turn comes).
            let to = (from + 1..lists.len())
                .find(|&i| !by[i].is_empty())
                .unwrap_or(lists.len());
            let waits: Vec<crate::list::ValueWait> = by[from..to].concat();
            pieces.extend(waits.into_iter().map(Held::Value));
            let (taken, order) = crate::list::detach(&lists[from..to]);
            pieces.push(Held::Run(taken, order));
            from = to;
        }
        lock(&queue(this).held).extend(pieces);
        note_waiting(this);
    }
    // What ran may be what another queue waits for, and what was just held
    // may be free to run already.
    release_held(false);
}

/// Adds `what()` to what the queue holds, if it holds anything (it waits
/// for a fence): whether it was added.
#[cfg(windows)]
fn hold(this: This, what: impl FnOnce() -> Held) -> bool {
    if this.is_null() {
        return false;
    }
    let mut held = lock(&queue(this).held);
    if held.is_empty() {
        return false;
    }
    held.push(what());
    true
}

/// Runs what waiting queues hold as far as their fences have been reached
/// (`all`: all of it), each queue's in the order it was given. Called
/// where a fence may have moved: after a signal and after a submission (a
/// list's bottom-of-pipe write may be into a fence), never from inside
/// one.
#[cfg(windows)]
pub(crate) fn release_held(all: bool) {
    if behind::on() {
        // What queues stand at is looked at by the thread that runs them.
        behind::wake();
        return;
    }
    if lock(&WAITING).is_empty() {
        return;
    }
    let _looking = crate::timeline::span("looking at what queues hold");
    let _one = lock(&RELEASING);
    loop {
        let queues = lock(&WAITING).clone();
        let mut moved = false;
        for q in queues {
            // SAFETY: `RELEASING` serializes `release_held` against `Drop for Queue`,
            // which removes `q` from `WAITING` strictly before Box deallocation (R4-2).
            let (held, qid) = unsafe {
                let queue_ref = &*(q as *const Queue);
                (&queue_ref.held, queue_ref.v2_id)
            };
            let mut held = lock(held);
            loop {
                match held.first() {
                    None => break,
                    Some(&Held::Wait(fence, _, value))
                        if !all && crate::fence::completed(fence as This) < value =>
                    {
                        break;
                    }
                    Some(Held::Value(wait)) if !all && !value_met(wait) => break,
                    Some(_) => {}
                }
                match held.remove(0) {
                    Held::Wait(_, fid, value) => {
                        if !all && fid != 0 {
                            crate::prebuild_v2::note_queue_wait(qid, fid, value);
                        }
                    }
                    Held::Value(wait) => {
                        // Passed at a present without being met: what the
                        // queue stood at.
                        if all && !value_met(&wait) {
                            static SEEN: AtomicU64 = AtomicU64::new(0);
                            if SEEN.fetch_add(1, Ordering::Relaxed) < 16 {
                                tracing::warn!(
                                    queue = format_args!("{q:#x}"),
                                    ?wait,
                                    "a wait for a memory value was not met at a present: the queue runs on"
                                );
                            }
                        }
                    }
                    Held::Run(lists, order) => {
                        #[cfg(feature = "diagnostics")]
                        crate::capture::op(q, || {
                            format!(
                                "RUN held submission of {} lists (forced {all})",
                                order.len()
                            )
                        });
                        // Diagnostics: the part behind this one stands at
                        // waits that are met already, so the two could have
                        // been one host submission (one wait for the card,
                        // each range shaders write compared once).
                        #[cfg(feature = "diagnostics")]
                        {
                            let waits = held.iter().take_while(|h| matches!(h, Held::Value(_))).count();
                            if waits > 0
                                && matches!(held.get(waits), Some(Held::Run(..)))
                                && held[..waits].iter().all(|h| matches!(h, Held::Value(w) if w.met()))
                            {
                                crate::copystat::add(crate::copystat::C::PartsTogether, 1);
                            }
                        }
                        if let Some(host) = crate::host::host() {
                            let _q = crate::prebuild_v2::on()
                                .then(|| crate::prebuild_v2::enter_submit_queue(qid));
                            if crate::host::late() {
                                // The host keeps these uses until they land.
                                host.execute_late(lists, order);
                            } else {
                                run_synchronous(host, lists, order);
                            }
                        }
                        if all {
                            #[cfg(feature = "diagnostics")]
                            crate::copystat::add(crate::copystat::C::Forced, 1);
                            static ONCE: AtomicBool = AtomicBool::new(false);
                            if !ONCE.swap(true, Ordering::Relaxed) {
                                tracing::warn!(
                                    "a queue still held a submission at a present: its fence was not reached"
                                );
                            }
                        }
                    }
                    // Behind what was sent to the card and not waited
                    // for, if anything was.
                    Held::Signal(fence, fid, value) => {
                        if fid != 0 {
                            crate::prebuild_v2::note_queue_signal(qid, fid, value);
                        }
                        if !crate::host::late_signal(fence, value) {
                            crate::fence::set(fence as This, value);
                        }
                    }
                }
                moved = true;
            }
            if held.is_empty() {
                lock(&WAITING).retain(|&w| w != q);
            }
        }
        if !moved {
            break;
        }
    }
}

/// Before a submission of ours that is waited for, or a wait for flights by
/// a thread of the title's: what the title gave its queues before goes to the
/// card first ([`behind`]).
#[cfg(windows)]
pub(crate) fn before_sync() {
    if behind::on() {
        behind::drain();
    }
}

/// Whether submissions go into the line of a thread of ours ([`behind`]).
#[cfg(windows)]
pub(crate) fn line_on() -> bool {
    behind::on()
}

/// Lists in the line may have been translated ([`crate::list::thin`]).
#[cfg(windows)]
pub(crate) fn line_moved() {
    behind::wake();
}

/// This thread does work the line waits for: it does not wait for the line.
#[cfg(windows)]
pub(crate) fn no_drain_here() {
    behind::no_drain_here();
}

/// Submissions the title made that the host has not begun ([`behind`]).
#[cfg(windows)]
pub(crate) fn queued() -> u64 {
    behind::queued()
}

/// Microseconds threads of the title waited at presents since the frame
/// line took them (`crate::frame_metrics::costs`).
#[cfg(windows)]
pub(crate) fn at_presents_us() -> u64 {
    behind::at_presents_us()
}

/// For the frame-rate line.
#[cfg(windows)]
pub(crate) fn behind_line(frames: f64) {
    if behind::on() {
        crate::list::thin::line(frames);
        behind::line(frames);
        crate::submit_take::line(frames);
    }
    page_map_line(frames);
}

/// Since the last line ([`copy_page_mappings`]): calls, calls made with
/// submissions waiting in the line, the most waiting at one, microseconds
/// the line was waited for ([`page_map_order`]), pages named.
static PAGE_MAPS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// Whether the title's page mappings wait for the line to prepare the
/// submissions given before them (`VICTORY_PAGE_MAP_ORDER=1`; off by
/// default until an A/B run, `VICTORY_AB=20,VICTORY_PAGE_MAP_ORDER`).
#[cfg(windows)]
fn page_map_order() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_PAGE_MAP_ORDER") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PAGE_MAP_ORDER").is_some_and(|v| v == "1"))
}

#[cfg(windows)]
fn page_map_line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    let s: Vec<u64> = PAGE_MAPS.iter().map(|a| a.swap(0, Relaxed)).collect();
    if s[0] == 0 {
        return;
    }
    let frames = frames.max(1.0);
    tracing::info!(
        "the title's page mappings (CopyPageMappingsBatchX) per frame: {:.2} calls naming {:.0} pages of 64 KiB, \
         {:.2} of them with submissions given before still waiting in the line (at most {}); {} \
         (VICTORY_PAGE_MAP_ORDER), {:.2} ms a frame waiting for it",
        s[0] as f64 / frames,
        s[4] as f64 / frames,
        s[1] as f64 / frames,
        s[2],
        if page_map_order() { "the line prepared them first" } else { "mapped at once" },
        s[3] as f64 / 1000.0 / frames
    );
}

/// Whether a queue may pass `wait`: memory holds the value, or, with
/// submissions sent to the card without a wait (`crate::host::late`), it
/// will once those in the air have run.
#[cfg(windows)]
fn value_met(wait: &crate::list::ValueWait) -> bool {
    wait.met() || (crate::host::late() && crate::host::late_met(wait))
}

fn queue<'a>(this: This) -> &'a Queue {
    // SAFETY: called from queue methods only.
    unsafe { &*this.cast::<Queue>() }
}

pub(crate) extern "system" fn create(
    _: This,
    desc: *const QueueDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    // Validate requested interface and output pointer BEFORE allocating
    // `v2_id`, registering in `QUEUE_IDENTITIES`, or constructing `Box<Queue>` (R4-2).
    if !object::is(iid, &QUEUE_IIDS) {
        return object::answer(QUEUE, iid, None, out);
    }
    if out.is_null() {
        return object::S_FALSE;
    }
    tracing::debug!(?desc, "command queue");
    #[cfg(windows)]
    let v2_id = if crate::prebuild_v2::on() {
        let id = NEXT_QUEUE_ID.fetch_add(1, Ordering::Relaxed);
        assert!(id >= 16, "queue v2_id overflowed u32");
        id
    } else {
        0
    };
    let queue = Box::new(Queue {
        object: if crate::device::newer() {
            Object::new(&NEWER_FUNCTIONS)
        } else {
            Object::new(&FUNCTIONS)
        },
        kind: desc.kind,
        desc,
        #[cfg(windows)]
        held: Default::default(),
        #[cfg(windows)]
        v2_id,
        #[cfg(windows)]
        in_waiting: AtomicBool::new(false),
        #[cfg(all(test, windows))]
        drop_probe: DropProbe::default(),
    });
    #[cfg(windows)]
    if v2_id != 0 {
        let addr = std::ptr::from_ref::<Queue>(&queue) as usize;
        QUEUE_IDENTITIES
            .get_or_init(|| std::sync::RwLock::new(std::collections::HashMap::new()))
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(addr, v2_id);
        crate::prebuild_v2::on_queue_created(v2_id);
    }
    object::hand_out(QUEUE, queue, iid, &QUEUE_IIDS, out)
}

/// The console's queue description: an engine or pipe and a queue on it
/// in place of PC's priority and node mask.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct QueueDescX {
    kind: u32,
    flags: u32,
    engine_or_pipe: u32,
    queue: u32,
}

/// Device method `CreateCommandQueueX`. The host picks engines itself, so
/// the queue is created as on PC.
pub(crate) extern "system" fn create_x(
    this: This,
    desc: *const QueueDescX,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&x) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(desc = ?x, "console command queue");
    let desc = QueueDesc {
        kind: x.kind,
        priority: 0,
        flags: x.flags,
        nodes: 1,
    };
    create(this, &desc, iid, out)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        QUEUE,
        iid,
        object::is(iid, &QUEUE_IIDS).then_some(this),
        out,
    )
}
extern "system" fn release(this: This) -> u32 {
    // `VICTORY_LATE_REFRESH_TRACE`: counted before the object may be let go
    // (its address may name another queue from then on), at every release:
    // whether this one is the last is known only after it.
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::late_refresh::queue_releasing();
    object::release_boxed::<Queue>(this)
}

/// Runs the lists' host lists and waits for them (decision 0007). A queue
/// that waits for a fence keeps them until the fence is reached.
extern "system" fn execute(this: This, count: u32, lists: *const This) {
    if lists.is_null() {
        return;
    }
    let _called = crate::timeline::span("the title's ExecuteCommandLists");
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::timeline::title_thread();
    #[cfg(windows)]
    if let Some(host) = crate::host::host() {
        // SAFETY: the title passes `count` lists.
        let lists = unsafe { std::slice::from_raw_parts(lists, count as usize) };
        // None of them is closed and not executed any more (the quiet
        // watch's hold, `crate::host::list_unsent`).
        crate::list::executed(lists);
        let _executing = crate::list::Executing(lists);
        // Frame generation: prepares on these lists are for the next present
        // (`VICTORY_FSR_FG_PAIR`), in the title's own order of the two.
        crate::framegen::submitted(lists);
        // (DLSS Frame Generation pairs the same way, `VICTORY_FRAMEGEN`.)
        crate::streamline::submitted(lists);
        if behind::on() && !this.is_null() {
            behind::submit(this, lists);
            return;
        }
        if cuts() && !this.is_null() {
            submit_cut(this, lists);
            return;
        }
        if waits() && split() && !this.is_null() {
            submit_split(this, lists);
            return;
        }
        // A list that waits for a memory value not there yet: the queue
        // holds the submission, as it does behind a fence.
        if waits() && !this.is_null() {
            let unmet = crate::list::unmet_waits(lists);
            if !unmet.is_empty() {
                static SEEN: AtomicU64 = AtomicU64::new(0);
                if SEEN.fetch_add(1, Ordering::Relaxed) < 8 {
                    tracing::info!(kind = queue(this).kind, ?unmet, "a submission is held for a memory value");
                }
                lock(&queue(this).held).extend(unmet.into_iter().map(Held::Value));
                note_waiting(this);
            }
        }
        let kept = hold(this, || {
            let (taken, order) = crate::list::detach(lists);
            Held::Run(taken, order)
        });
        // Diagnostics: the order submissions are made in, next to the
        // commands of the frame's `ops` file (which are in recording order).
        #[cfg(feature = "diagnostics")]
        crate::capture::op(this as usize, || {
            let kind = (!this.is_null()).then(|| queue(this).kind);
            // The lists as the frame's other lines name them (their host sides).
            let named: Vec<String> = lists
                .iter()
                .map(|&l| match crate::list::recording_address(l) {
                    Some(address) => format!("{address:#x}"),
                    None => format!("title {l:?}"),
                })
                .collect();
            format!("SUBMIT queue kind {kind:?} held {kept} lists {named:?}")
        });
        if kept {
            return;
        }
        {
            let _q = crate::prebuild_v2::on()
                .then(|| crate::prebuild_v2::enter_submit_queue(queue_id(this as usize)));
            run_at_once(host, lists);
        }
        // What the lists wrote at the bottom of the pipe may be a fence
        // another queue waits for.
        release_held(false);
        return;
    }
    let _ = this;
    static ONCE: AtomicBool = AtomicBool::new(false);
    if !ONCE.swap(true, Ordering::Relaxed) {
        tracing::warn!(count, "command lists submitted; no host GPU runs them");
    }
}

/// The start of a present plane: frame token, then the plane's resources.
#[repr(C)]
pub(crate) struct Plane {
    token: u64,
    count: u32,
    resources: *const This,
}
/// Retail PresentX adds source-rectangle and destination pointers, a color
/// space and seven option words after the common prefix. Older callers pass
/// only the prefix for single-plane presents.
#[cfg(windows)]
#[repr(C)]
struct RetailPlane {
    prefix: Plane,
    source_rects: *const (),
    destination: *const (),
    color_space: u32,
    options: [u32; 7],
}
#[cfg(windows)]
const _: () = assert!(size_of::<RetailPlane>() == 72);

/// Whether the second plane of a present is shown over the first
/// (`VICTORY_PLANES=1`, [`crate::compose::on`]). Says once, either way, that
/// the title presents more than one plane and what the second one is.
#[cfg(windows)]
fn planes_seen(planes: u32, parameters: *const Plane) -> bool {
    static ONCE: AtomicBool = AtomicBool::new(false);
    let on = crate::compose::on();
    if !ONCE.swap(true, Ordering::Relaxed) {
        let second = overlay_resource(parameters);
        tracing::info!(
            planes,
            second = ?second,
            second_known = second.is_some_and(|r| crate::resource::host_resource(r).is_some()),
            composed = on,
            "the title presents more than one plane (VICTORY_PLANES=1: the second is composed over the first)"
        );
    }
    on
}

#[cfg(windows)]
fn overlay_resource(parameters: *const Plane) -> Option<This> {
    // Read only the second prefix at the 72-byte retail PresentX stride. A
    // caller using a different layout can still present its base plane safely.
    let second = parameters.cast::<RetailPlane>().wrapping_add(1).cast::<u8>();
    let mut prefix = [0; size_of::<Plane>()];
    if !crate::host::read_into(second, &mut prefix) {
        return None;
    }
    // SAFETY: the prefix has the C layout above and its bytes were copied.
    let plane = unsafe { prefix.as_ptr().cast::<Plane>().read_unaligned() };
    let mut pointer = [0; size_of::<This>()];
    if plane.count == 0
        || plane.resources.is_null()
        || !crate::host::read_into(plane.resources.cast(), &mut pointer)
    {
        return None;
    }
    let resource = usize::from_ne_bytes(pointer) as This;
    crate::resource::is_resource(resource).then_some(resource)
}
/// Submission tagged with the frame it belongs to `(count, lists, frame
/// token, flags)`; frames are paced elsewhere, so it runs as a plain one.
extern "system" fn execute_x(this: This, count: u32, lists: *const This, _token: u64, _flags: u32) {
    execute(this, count, lists);
}
/// Signal with sync settings for the top and bottom of the pipe; our
/// submissions are complete when they return, so it signals at once.
extern "system" fn signal2_x(
    this: This,
    fence: This,
    value: u64,
    _bottom: *const u8,
    _top: *const u8,
) -> HRESULT {
    signal(this, fence, value)
}
/// Markers and events only matter to profilers.
extern "system" fn marker(_: This) {}
extern "system" fn signal(this: This, fence: This, value: u64) -> HRESULT {
    if fence.is_null() {
        return E_INVALIDARG;
    }
    let _called = crate::timeline::span("the title's queue Signal");
    #[cfg(windows)]
    if behind::on() && !this.is_null() {
        behind::signal(this, fence, value);
        return S_OK;
    }
    #[cfg(windows)]
    let fid = crate::fence::fence_id(fence);
    // A queue that waits signals after what it holds.
    #[cfg(windows)]
    if hold(this, || Held::Signal(fence as usize, fid, value)) {
        return S_OK;
    }
    #[cfg(windows)]
    if fid != 0 {
        let qid = queue_id(this as usize);
        crate::prebuild_v2::note_queue_signal(qid, fid, value);
    }
    // Behind the submissions sent to the card and not waited for: the
    // fence is set when they are settled.
    #[cfg(windows)]
    if crate::host::late_signal(fence as usize, value) {
        return S_OK;
    }
    let _ = this;
    crate::fence::signal_from_queue(fence, value)
}
/// From here on the queue runs nothing it is given until `fence` reaches
/// `value`: how the console orders work between queues (the title's
/// compute queue waits for the depth the graphics queue draws). Our
/// submissions run when they are made, so a wait for a value already
/// reached is nothing; otherwise what the queue is given next is held
/// ([`Held`]) until a signal or a list's bottom-of-pipe write gets the
/// fence there.
extern "system" fn wait(this: This, fence: This, value: u64) -> HRESULT {
    if fence.is_null() {
        return E_INVALIDARG;
    }
    let _called = crate::timeline::span("the title's queue Wait");
    #[cfg(windows)]
    if !this.is_null() {
        let now = crate::fence::completed(fence);
        // Whether the title uses this at all (the first calls).
        {
            static CALLS: AtomicU64 = AtomicU64::new(0);
            if CALLS.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::info!(kind = queue(this).kind, now, value, "a queue is told to wait for a fence");
            }
        }
        #[cfg(feature = "diagnostics")]
        crate::capture::op(this as usize, || format!("WAIT queue kind {} for fence {fence:?} value {value} (now {now})", queue(this).kind));
        if behind::on() && waits() {
            behind::wait(this, fence, value);
            return S_OK;
        }
        let fid = crate::fence::fence_id(fence);
        let behind = {
            let mut held = lock(&queue(this).held);
            let behind = !held.is_empty() || now < value;
            if behind && waits() {
                held.push(Held::Wait(fence as usize, fid, value));
            }
            behind
        };
        if !behind && fid != 0 {
            crate::prebuild_v2::note_queue_wait(queue_id(this as usize), fid, value);
        }
        if behind {
            static SEEN: AtomicU64 = AtomicU64::new(0);
            if SEEN.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::info!(
                    kind = queue(this).kind,
                    now,
                    value,
                    held = waits(),
                    "a queue waits for a fence not reached yet"
                );
            }
        }
        if behind && waits() {
            note_waiting(this);
            // The fence may have got there meanwhile.
            release_held(false);
        }
    }
    let _ = (this, value);
    S_OK
}
/// Ticks per second of GPU timestamps (see [`Written::GpuTimestamp`]).
extern "system" fn timestamp_frequency(_: This, out: *mut u64) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null.
    unsafe { out.write(TIMESTAMP_FREQUENCY) };
    S_OK
}
const TIMESTAMP_FREQUENCY: u64 = 100_000_000;

/// What a list's bottom-of-pipe write stores when the list has run.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Written {
    Value(u64),
    /// The GPU clock: [`TIMESTAMP_FREQUENCY`] ticks per second since the
    /// process started (our GPU work is done on the CPU's timeline).
    GpuTimestamp,
    /// The CPU's performance counter.
    SystemTimestamp,
    /// `bytes` of title memory from this address: a copy the title recorded,
    /// done once its list has run (`VICTORY_SIZE_COPY_LATE`), when what the
    /// card wrote there before it is in title memory.
    Copy(usize),
}

impl Written {
    /// Stores the low `bytes` (4 or 8) of the value at `at`; a copy, `bytes`
    /// of it.
    pub(crate) fn write(self, at: *mut u8, bytes: usize) {
        if let Written::Copy(from) = self {
            #[cfg(windows)]
            {
                crate::host::copy_into_title(crate::writes::Writer::CpuCopy, at, from as *const u8, bytes);
                // As a copy at submission: the journal learns it, and a host
                // copy made of the destination since it was recorded is told
                // that the card's side may differ.
                crate::watch::wrote(at as usize, bytes);
                crate::host::copied_late(at as usize, bytes);
            }
            #[cfg(not(windows))]
            // SAFETY: the title named both ranges as its memory.
            unsafe {
                std::ptr::copy(from as *const u8, at, bytes)
            };
            return;
        }
        let value = match self {
            Written::Copy(_) => unreachable!("done above"),
            Written::Value(v) => v,
            Written::GpuTimestamp => {
                static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
                let elapsed = START.get_or_init(std::time::Instant::now).elapsed();
                let now = (elapsed.as_nanos() / (1_000_000_000 / u128::from(TIMESTAMP_FREQUENCY))) as u64;
                #[cfg(all(windows, feature = "diagnostics"))]
                crate::host::spans::stamped(at as usize, now);
                as_loaded(now, at as usize, gpu_load())
            }
            Written::SystemTimestamp => system_timestamp(),
        };
        #[cfg(all(windows, feature = "diagnostics"))]
        crate::timeline::told("written when its list had run", at as usize, value);
        crate::writes::note(crate::writes::Writer::Label, at as usize, bytes);
        // (`VICTORY_TAKE_ONCE`: marked before, stamped after.)
        #[cfg(windows)]
        let _writing = crate::take_once::writing(crate::writes::Writer::Label, at as usize, bytes);
        // SAFETY: the title names writable GPU memory (unified with ours).
        unsafe {
            if bytes == 4 {
                at.cast::<u32>().write_unaligned(value as u32);
            } else {
                at.cast::<u64>().write_unaligned(value);
            }
        }
    }
}

/// What the title's GPU time is made to look like, in ticks
/// (`VICTORY_GPU_LOAD_MS`; unset: as it is).
///
/// The title asks for four GPU timestamps a frame, in pairs of 16 bytes, the
/// start in the second eight and the end in the first. All of them are written
/// when the frame's last submissions land, within microseconds, so every pair
/// says the card did nothing.
fn gpu_load() -> u64 {
    static LOAD: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *LOAD.get_or_init(|| {
        let ms = std::env::var("VICTORY_GPU_LOAD_MS").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0);
        ms * (TIMESTAMP_FREQUENCY / 1000)
    })
}

/// The timestamp written at `at` when the clock says `now`, if a pair's start
/// is to lie `load` ticks before its end.
fn as_loaded(now: u64, at: usize, load: u64) -> u64 {
    if at & 8 != 0 {
        now.saturating_sub(load).max(1)
    } else {
        now
    }
}

fn system_timestamp() -> u64 {
    #[cfg(windows)]
    {
        let mut count = 0;
        // SAFETY: a valid out pointer.
        unsafe { windows_sys::Win32::System::Performance::QueryPerformanceCounter(&mut count) };
        count as u64
    }
    #[cfg(not(windows))]
    0
}

/// Frames presented so far.
static FRAMES: AtomicU64 = AtomicU64::new(0);

#[cfg(feature = "diagnostics")]
pub(crate) fn presented() -> u64 {
    FRAMES.load(Ordering::Relaxed)
}

/// The title's presents so far, counted when it calls (the number the
/// next one shows as is one more): frame generation pairs the prepare
/// recorded at an upscaling with the present after it.
#[cfg(windows)]
pub(crate) fn presents_asked() -> u64 {
    FRAMES.load(Ordering::Relaxed)
}

/// Shows the first plane's first resource in our window.
///
/// shortcut: one plane, no scaling or placement, the source expected in
/// the common state.
extern "system" fn present(
    this: This,
    planes: u32,
    plane_parameters: *const Plane,
    _parameters: *const u8,
) -> HRESULT {
    #[cfg(not(windows))]
    let _ = this;
    crate::frame_metrics::presented();
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::copystat::present_begins();
    // The frame since the title's present before is judged (`VICTORY_SPIKES`).
    crate::spikes::presented();
    let called = crate::timeline::span("the title's Present");
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::timeline::title_thread();
    // Submissions sent to the card and not waited for are settled first,
    // and what that frees runs in its own order, before anything is forced.
    #[cfg(windows)]
    if behind::on() {
        // The present goes into the line of what the queues were given.
    } else if crate::host::late() && !crate::host::late_free_present() {
        crate::host::settle_for_present();
        release_held(false);
        crate::host::settle_for_present();
    } else if crate::host::late() {
        // The present is sent ahead too: what waits for a value a flight
        // will write runs behind that flight, and nothing is settled here.
        release_held(false);
    }
    // shortcut: what a queue still holds at a present runs now, whatever
    // its fence: a wait is not kept across frames.
    #[cfg(windows)]
    if !behind::on() {
        release_held(forces());
    }
    let frame = FRAMES.fetch_add(1, Ordering::Relaxed) + 1;
    victory_core::writering::set_frame(frame);
    if frame.is_power_of_two() {
        let (draws, dispatches) = crate::list::take_counts();
        #[cfg(windows)]
        let (drawn, dispatched) = {
            static DRAWN: AtomicU64 = AtomicU64::new(0);
            static DISPATCHED: AtomicU64 = AtomicU64::new(0);
            let since = |last: &AtomicU64, now: u64| now - last.swap(now, Ordering::Relaxed);
            (
                since(&DRAWN, crate::draw::drawn()),
                since(&DISPATCHED, crate::draw::dispatched()),
            )
        };
        #[cfg(not(windows))]
        let (drawn, dispatched) = (0, 0);
        tracing::info!(
            frame,
            draws,
            drawn,
            dispatches,
            dispatched,
            "frame presented (since the last line: draws and dispatches, and those run on the host)"
        );
        #[cfg(windows)]
        if frame >= 256 {
            let (hits, misses) = crate::shader_cache::counts();
            tracing::info!(hits, misses, "shaders from the cache and translated so far");
        }
    }
    #[cfg(all(windows, feature = "diagnostics"))]
    {
        crate::capture::frame_drew(frame, crate::draw::drawn());
        if crate::capture::listed(frame) {
            before_sync();
            crate::capture::dump_targets(frame);
        }
    }
    #[cfg(windows)]
    if behind::on() && !this.is_null() {
        const COPY_SOURCE: u32 = 0x800;
        let base_res = if planes > 0
            // SAFETY: the title passes `planes` plane descriptions.
            && let Some(plane) = unsafe { plane_parameters.as_ref() }
            && plane.count > 0
            && !plane.resources.is_null()
        {
            // SAFETY: the plane lists `count` resources.
            Some(unsafe { *plane.resources })
        } else {
            None
        };
        let take_copy = |resource: This| {
            crate::resource::host_copy(resource).map(|copy| {
                let state = crate::resource::host_transition(resource, COPY_SOURCE).map_or(COPY_SOURCE, |(_, before)| before);
                crate::resource::host_transition(resource, state);
                // (Lists not translated yet leave it in no state yet: the
                // one it is in when its turn in the line comes.)
                let state = if crate::list::thin::wanted() { u32::MAX } else { state };
                (resource as usize, copy, state)
            })
        };
        let texture = base_res.and_then(take_copy);
        let overlay = (planes > 1 && !plane_parameters.is_null() && planes_seen(planes, plane_parameters))
            .then(|| overlay_resource(plane_parameters))
            .flatten()
            .filter(|&over_res| base_res != Some(over_res))
            .and_then(take_copy);
        let resource = texture.as_ref().map_or(0, |t| t.0);
        behind::present(
            this,
            texture.map(|(_, copy, state)| (copy, state)),
            overlay.map(|(_, copy, state)| (copy, state)),
            Shown { frame, resource },
        );
        called.end();
        #[cfg(feature = "diagnostics")]
        frame_ends();
        return S_OK;
    }
    #[cfg(windows)]
    if planes > 0
        // SAFETY: the title passes `planes` plane descriptions.
        && let Some(plane) = unsafe { plane_parameters.as_ref() }
        && plane.count > 0
        && !plane.resources.is_null()
        // SAFETY: the plane lists `count` resources.
        && let resource = unsafe { *plane.resources }
        && let Some(texture) = crate::resource::host_resource(resource)
        && let Some(host) = crate::host::host()
    {
        const COPY_SOURCE: u32 = 0x800;
        let state = crate::resource::host_transition(resource, COPY_SOURCE)
            .map_or(COPY_SOURCE, |(_, before)| before);
        let overlay = (planes > 1 && planes_seen(planes, plane_parameters))
            .then(|| overlay_resource(plane_parameters))
            .flatten()
            .filter(|&over_res| over_res != resource)
            .and_then(|over_res| {
                crate::resource::host_resource(over_res).map(|over_tex| {
                    let over_state = crate::resource::host_transition(over_res, COPY_SOURCE)
                        .map_or(COPY_SOURCE, |(_, before)| before);
                    (over_res, over_tex, over_state)
                })
            });
        show_planes(
            texture,
            state,
            overlay.as_ref().map(|(_, tex, st)| (*tex, *st)),
            Shown { frame, resource: resource as usize },
        );
        crate::resource::host_transition(resource, state);
        if let Some((over_res, _, over_state)) = overlay {
            crate::resource::host_transition(over_res, over_state);
        }
        let _ = host;
    }
    #[cfg(not(windows))]
    let _ = (planes, plane_parameters);
    called.end();
    #[cfg(all(windows, feature = "diagnostics"))]
    frame_ends();
    S_OK
}

/// Diagnostics: the title's present is over.
#[cfg(all(windows, feature = "diagnostics"))]
fn frame_ends() {
    crate::timeline::presented();
    crate::faultbook::frame();
    crate::ab::presented(|switch, was, will| {
        if switch == "VICTORY_ASYNC_SUBMIT" && was && !will {
            behind::leave();
        }
    });
    if let Some(on) = crate::ab::pick("VICTORY_LANE_CORE") {
        static WAS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if WAS.swap(on, std::sync::atomic::Ordering::Relaxed) != on {
            crate::cores::settle();
        }
    }
    if let Some(on) = crate::ab::pick("VICTORY_CACHE_CORES") {
        static WAS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if WAS.swap(on, std::sync::atomic::Ordering::Relaxed) != on {
            crate::cores::settle();
        }
    }
    if let Some(on) = crate::ab::pick("VICTORY_TITLE_AFFINITY") {
        static WAS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if WAS.swap(on, std::sync::atomic::Ordering::Relaxed) != on {
            crate::title_affinity::reapply();
        }
    }
}

/// The frame a present shows, and the title's resource it shows.
#[cfg(windows)]
#[derive(Clone, Copy)]
struct Shown {
    frame: u64,
    resource: usize,
}

/// Shows `texture` (with optional `overlay` plane blended over it) in our window.
#[cfg(windows)]
fn show_planes(
    texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    state: u32,
    overlay: Option<(&windows::Win32::Graphics::Direct3D12::ID3D12Resource, u32)>,
    what: Shown,
) {
    let Some(host) = crate::host::host() else {
        return;
    };
    let shown = host.present_planes(texture, state, overlay, what.frame);
    #[cfg(feature = "diagnostics")]
    blinks(what.frame, what.resource as This, state, shown);
    #[cfg(not(feature = "diagnostics"))]
    let _ = (shown, what.resource);
}

/// Diagnostics: logs a presented frame that is black after one that was
/// not, with what was presented and how many draws ran since.
#[cfg(all(windows, feature = "diagnostics"))]
fn blinks(frame: u64, resource: This, state: u32, shown: Option<bool>) {
    static LAST: std::sync::Mutex<(bool, u64, u64)> = std::sync::Mutex::new((false, 0, 0));
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let drawn = crate::draw::drawn();
    let black = shown.unwrap_or(false);
    let draws = crate::draw::take_frame();
    if black && !last.0 {
        last.2 += 1;
        tracing::warn!(
            frame,
            resource = ?resource,
            state = format_args!("{state:#x}"),
            draws = drawn - last.1,
            copied = shown.is_some(),
            black_frames = last.2,
            levels = ?crate::capture::recent_levels(),
            "a black frame after a frame that was not"
        );
        for d in draws {
            tracing::warn!("black frame {frame}: {d}");
        }
        AFTER.store(frame + 6, Ordering::Relaxed);
    }
    // Six frames on: the levels around it (a fade or a single drop).
    static AFTER: AtomicU64 = AtomicU64::new(0);
    if AFTER.load(Ordering::Relaxed) == frame {
        tracing::warn!(frame, levels = ?crate::capture::recent_levels(), "levels after the black frame");
    }
    *last = (black, drawn, last.2);
}

/// A run of destination pages: how they are mapped (0 pool pages from
/// `start` on, 1 pool page `start` each, 2 unmapped, 3 left as they are)
/// and how many.
#[repr(C)]
pub(crate) struct PageRange {
    kind: u32,
    start: u32,
    count: u32,
}

/// The ranges mapped from a destination address on.
#[repr(C)]
pub(crate) struct PageBatch {
    destination: u64,
    count: u32,
    ranges: *const PageRange,
}

/// Bytes per mapped page.
const PAGE: u64 = 64 << 10;

/// `CopyPageMappingsBatchX(count, batches, pool, pool pages, flags)`: maps
/// pages of a pool (memory the title mapped physical pages into) at the
/// batches' addresses. The title streams textures into pool pages
/// and maps them into its tiled heap this way (title+0xf2c470, ranges of
/// one constant page or of unmapped pages).
///
/// It is a queue's call: the console maps the pages in the queue's order,
/// after the submissions given to it before. Here it was done at once, and
/// with the line of submissions (`VICTORY_ASYNC_SUBMIT`, on with
/// `VICTORY_THIN`) up to 43 earlier submissions may not be prepared yet:
/// their refreshes then read the new pages (another model's bytes, or
/// zeros) - a candidate for the stretched triangles of boats while an area
/// loads (runs of 2026-11-29). `VICTORY_PAGE_MAP_ORDER=1` ([`page_map_order`])
/// first has the line prepare what was given before.
extern "system" fn copy_page_mappings(
    _queue: This,
    count: u32,
    batches: *const PageBatch,
    pool: u64,
    pool_pages: u32,
    _flags: u32,
) -> HRESULT {
    let Some(map) = crate::resource::page_mapper() else {
        return E_INVALIDARG;
    };
    if batches.is_null() && count > 0 {
        return E_INVALIDARG;
    }
    let _called = crate::timeline::span("the title's CopyPageMappings");
    // `VICTORY_LATE_REFRESH_TRACE`: the maps this thread makes below are this
    // queue's, called when the line's next entry was to get this number (read
    // before any drain). Maps the mapper makes on other threads stay unknown.
    // With the trace off the line is not asked (no lock, no thread local).
    #[cfg(all(windows, feature = "diagnostics"))]
    let _origin = crate::late_refresh::queue_map(_queue as usize, behind::next_number);
    #[cfg(windows)]
    {
        use std::sync::atomic::Ordering::Relaxed;
        let waiting = queued();
        PAGE_MAPS[0].fetch_add(1, Relaxed);
        if waiting > 0 {
            PAGE_MAPS[1].fetch_add(1, Relaxed);
            PAGE_MAPS[2].fetch_max(waiting, Relaxed);
            if page_map_order() {
                let began = std::time::Instant::now();
                before_sync();
                PAGE_MAPS[3].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
            }
        }
    }
    let batches = (count > 0).then(|| {
        // SAFETY: the title passes `count` batches.
        unsafe { std::slice::from_raw_parts(batches, count as usize) }
    });
    let mut ok = true;
    let many = crate::resource::many_page_mapper();
    let mut gathered: Vec<(u64, u64, u64)> = Vec::new();
    let mut map = |to: u64, from: u64, len: u64| match many {
        Some(_) => {
            gathered.push((to, from, len));
            true
        }
        None => map(to, from, len),
    };
    for b in batches.into_iter().flatten() {
        if b.ranges.is_null() {
            continue;
        }
        // SAFETY: each batch holds `count` ranges.
        let ranges = unsafe { std::slice::from_raw_parts(b.ranges, b.count as usize) };
        let mut at = b.destination;
        for r in ranges {
            let len = u64::from(r.count) * PAGE;
            PAGE_MAPS[4].fetch_add(u64::from(r.count), std::sync::atomic::Ordering::Relaxed);
            let inside = |pages: u32| r.start.checked_add(pages).is_some_and(|e| e <= pool_pages);
            let source = pool + u64::from(r.start) * PAGE;
            ok &= match r.kind {
                0 if inside(r.count) => map(at, source, len),
                1 if inside(1) => (0..u64::from(r.count)).all(|k| map(at + k * PAGE, source, PAGE)),
                2 => map(at, 0, len),
                3 => true,
                _ => false,
            };
            at += len;
        }
    }
    if let Some(many) = many {
        ok &= many(&gathered);
    }
    if !ok {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!(pool = format_args!("{pool:#x}"), "a page mapping failed"));
    }
    S_OK
}

extern "system" fn desc(this: This, out: *mut QueueDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(queue(this).desc) };
    }
}

/// The queue methods by their slot in older titles' queues (the 2020-era
/// layout): IUnknown 3, object 4, device child 1, queue 26 (12 as on PC,
/// then console ones).
const METHODS: [(usize, *const ()); 15] = [
    (0, query as *const ()),
    (2, release as *const ()),
    (7, object::parent_device as *const ()), // 0x38
    (10, execute as *const ()),              // 0x50
    (11, marker as *const ()),               // 0x58 set marker
    (12, marker as *const ()),               // 0x60 begin event
    (13, marker as *const ()),               // 0x68 end event
    (14, signal as *const ()),               // 0x70
    (15, wait as *const ()),                 // 0x78
    (16, timestamp_frequency as *const ()),  // 0x80
    (26, desc as *const ()),                 // 0xd0
    (29, copy_page_mappings as *const ()),   // 0xe8 page mapping batch
    (30, present as *const ()),              // 0xf0
    (33, execute_x as *const ()),            // 0x108
    (32, signal2_x as *const ()),            // 0x100
];

/// Newer titles' queues have two more methods before Signal, which moved
/// from 0x70 to 0x80: every slot from 0x70 on is two later (taken here as
/// starting exactly at 0x70, the methods before it kept in place).
/// Inferred from the title's calls: Signal 0x80 `(fence,
/// value)`, timestamp frequency 0x90 (title+0x24841a6), suspend and resume
/// 0xb8/0xc0, PresentX 0x100, the frame-token submission 0x118 `(count,
/// lists, token, flags)` (title+0x24821dd).
const fn newer_slot(slot: usize) -> usize {
    if slot >= 14 { slot + 2 } else { slot }
}

const fn queue_table(newer: bool) -> [*const (); 36] {
    let mut f = object::d3d12_object(object::missing_table::<QUEUE, 36>());
    let mut i = 0;
    while i < METHODS.len() {
        let (slot, method) = METHODS[i];
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    f
}

static FUNCTIONS: Table<36> = Table(queue_table(false));
static NEWER_FUNCTIONS: Table<36> = Table(queue_table(true));

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::slot;

    /// Where a queue's signal is: newer layouts have it two slots later.
    /// Another test may switch layouts while this one runs, so the queue's
    /// own table decides.
    fn signal_slot(q: This) -> usize {
        // SAFETY: one of our queues; its first field is the table.
        let table = unsafe { *q.cast::<*const *const ()>() };
        if table == NEWER_FUNCTIONS.0.as_ptr() {
            0x80
        } else {
            0x70
        }
    }

    #[test]
    fn queue_signals_complete_at_once() {
        let null = std::ptr::null();
        let desc = QueueDesc {
            kind: 0,
            priority: 0,
            flags: 0,
            nodes: 0,
        };
        let mut q = null;
        assert_eq!(create(null, &desc, &QUEUE_IIDS[0], &mut q), S_OK);
        // SAFETY: the title reads the type at +0x10.
        assert_eq!(unsafe { q.cast::<u8>().add(0x10).cast::<u32>().read() }, 0);
        let mut fence = null;
        let fence_iid = &crate::fence::FENCE_IIDS[0];
        assert_eq!(
            crate::fence::create(null, 0, 0, fence_iid, &mut fence),
            S_OK
        );
        let signal = slot::<extern "system" fn(This, This, u64) -> HRESULT>(q, signal_slot(q));
        assert_eq!(signal(q, fence, 7), S_OK);
        assert_eq!(
            slot::<extern "system" fn(This) -> u64>(fence, 0x40)(fence),
            7
        );
        assert_eq!(slot::<extern "system" fn(This) -> u32>(q, 0x10)(q), 0);
    }

    /// The title's compute queue: `{COMPUTE, 0, pipe 1, queue 0}`.
    #[test]
    fn console_queues_are_created_as_on_pc() {
        let null = std::ptr::null();
        let desc = QueueDescX {
            kind: 2,
            flags: 0,
            engine_or_pipe: 1,
            queue: 0,
        };
        let mut q = null;
        assert_eq!(create_x(null, &desc, &QUEUE_IIDS[0], &mut q), S_OK);
        assert_eq!(queue(q).desc.kind, 2);
        let none = std::ptr::null();
        assert_eq!(create_x(null, none, &QUEUE_IIDS[0], &mut q), E_INVALIDARG);
    }

    #[test]
    fn newer_queues_have_their_methods_two_slots_later() {
        let (old, new) = (queue_table(false), queue_table(true));
        assert_eq!(old[10], new[10]); // submission stays at 0x50
        assert_eq!(old[14], new[16]); // signal 0x70 → 0x80
        assert_eq!(old[30], new[32]); // present 0xf0 → 0x100
        assert_eq!(new[35], execute_x as *const ()); // 0x118
    }

    #[test]
    fn a_pair_of_timestamps_shows_the_load_it_is_given() {
        let (start, end) = (0xd_0419_6698, 0xd_0419_6690);
        assert_eq!(as_loaded(5_000_000, end, 4_000_000) - as_loaded(5_000_000, start, 4_000_000), 4_000_000);
        assert_eq!(as_loaded(5_000_000, start, 0), 5_000_000);
        assert_eq!(as_loaded(5, start, 100), 1);
    }

    #[test]
    fn timestamps_and_values_are_written() {
        let mut at = [0u64; 2];
        Written::Value(0x1_0000_0002).write(at.as_mut_ptr().cast(), 4);
        assert_eq!(at[0], 2);
        Written::GpuTimestamp.write(at[1..].as_mut_ptr().cast(), 8);
        let first = at[1];
        std::thread::sleep(std::time::Duration::from_millis(2));
        Written::GpuTimestamp.write(at[1..].as_mut_ptr().cast(), 8);
        assert!(at[1] > first);
    }

    /// Set in the isolated children of the page-mapping order tests: the
    /// value of `VICTORY_PAGE_MAP_ORDER` the child runs with.
    #[cfg(windows)]
    const PAGE_MAP_CHILD: &str = "VICTORY_PAGE_MAP_ORDER_CHILD";

    /// Runs `test` again in a process of its own for each value of
    /// `VICTORY_PAGE_MAP_ORDER` in `orders`, with the line of submissions on
    /// and the switches that would change it removed. A child that has not
    /// ended after 15 s is killed and reaped, and fails the test.
    #[cfg(windows)]
    fn page_map_children(test: &str, orders: &[&str]) {
        use std::time::{Duration, Instant};
        let exe = std::env::current_exe().expect("test executable");
        for &ordered in orders {
            let mut child = std::process::Command::new(&exe)
                .args(["--exact", test, "--nocapture"])
                .env_remove("VICTORY_THIN")
                .env_remove("VICTORY_AB")
                .env_remove("VICTORY_LATE_FREE_PRESENT")
                .env_remove("VICTORY_GPU_TIMING")
                .env_remove("VICTORY_QUEUE_WAIT")
                .env_remove("VICTORY_SPLIT_WAITS")
                .env_remove("VICTORY_CUT_WAITS")
                .env_remove("VICTORY_COPY_MODE")
                .env(PAGE_MAP_CHILD, ordered)
                .env("VICTORY_LATE_WAIT", "3")
                .env("VICTORY_PAGE_MAP_ORDER", ordered)
                .env("VICTORY_ASYNC_SUBMIT", "1")
                // (Read by diagnostics builds only.)
                .env("VICTORY_LATE_REFRESH_TRACE", "1")
                .spawn()
                .expect("spawn isolated page-map-order child");
            let deadline = Instant::now() + Duration::from_secs(15);
            let status = loop {
                if let Some(status) = child.try_wait().expect("poll child status") {
                    break status;
                }
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    panic!(
                        "isolated child with VICTORY_PAGE_MAP_ORDER={ordered} timed out after 15s"
                    );
                }
                std::thread::yield_now();
            };
            assert!(
                status.success(),
                "child with VICTORY_PAGE_MAP_ORDER={ordered} failed"
            );
        }
    }

    /// Set by [`synthetic_mapper`] once it has replaced the backing.
    #[cfg(windows)]
    static MAPPER_RAN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    /// Serializes raw access to the synthetic backing pages.
    #[cfg(windows)]
    static BACKING_IO: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// The children's page mapper: copies the pool page over the destination.
    #[cfg(windows)]
    fn synthetic_mapper(to: u64, from: u64, bytes: u64) -> bool {
        let _io = BACKING_IO.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: process-lifetime synthetic backing pages remain committed
        // until the disposable child exits, and `BACKING_IO` serializes raw
        // byte access even on a watchdog timeout or drain regression.
        unsafe {
            std::ptr::copy_nonoverlapping(from as *const u8, to as *mut u8, bytes as usize);
        }
        // As the runtime's notice of a mapping does (`watch::title_memory_remapped`).
        #[cfg(feature = "diagnostics")]
        crate::late_refresh::mapped(to as usize, bytes as usize);
        MAPPER_RAN.store(true, std::sync::atomic::Ordering::Release);
        true
    }

    /// What the bracketed reads of [`traced_read`] were classed as.
    #[cfg(all(windows, feature = "diagnostics"))]
    static READ_CLASSES: std::sync::Mutex<Vec<crate::late_refresh::Class>> =
        std::sync::Mutex::new(Vec::new());

    /// The synthetic page at `dst` read into `copy` (with `BACKING_IO` held),
    /// bracketed as a refresh's runs are in diagnostics builds.
    ///
    /// A second bracket over the same run, of nothing read on the CPU (as
    /// a card copy without a CPU side, `Shadow::copy`'s direct branch), is
    /// classed after it: `Unobserved`, whatever met the run.
    #[cfg(windows)]
    fn traced_read(copy: &mut [u8], dst: usize) {
        #[cfg(feature = "diagnostics")]
        let before = crate::late_refresh::before(true);
        crate::host::copy_mapped(copy.as_mut_ptr(), dst as *const u8, copy.len(), false);
        #[cfg(feature = "diagnostics")]
        if let Some(before) = before {
            let run = [(dst, dst + copy.len())];
            let mut classes = crate::late_refresh::after(before, &run);
            if let Some(unread) = crate::late_refresh::before(false) {
                classes.extend(crate::late_refresh::after(unread, &run));
            }
            READ_CLASSES
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .extend(classes);
        }
    }

    /// The classes [`traced_read`] found so far, taken.
    #[cfg(all(windows, feature = "diagnostics"))]
    fn read_classes() -> Vec<crate::late_refresh::Class> {
        std::mem::take(&mut *READ_CLASSES.lock().unwrap_or_else(|e| e.into_inner()))
    }

    /// What the bracketed reads of [`traced_send`] were classed as.
    #[cfg(all(windows, feature = "diagnostics"))]
    static SEND_CLASSES: std::sync::Mutex<Vec<crate::late_refresh::Class>> =
        std::sync::Mutex::new(Vec::new());

    /// The synthetic page at `dst` read as a card send of a copy without a
    /// CPU side reads title memory (`host::send::take`, with `BACKING_IO`
    /// held): after the refresh, which only noted the range, bracketed from
    /// just before the read and counted apart from the refreshes.
    #[cfg(all(windows, feature = "diagnostics"))]
    fn traced_send(dst: usize, len: usize) {
        let mut sent = vec![0u8; len];
        let before = crate::late_refresh::before(true);
        crate::host::copy_mapped(sent.as_mut_ptr(), dst as *const u8, len, false);
        if let Some(before) = before {
            let classes = crate::late_refresh::after_send(before, &[(dst, dst + len)]);
            SEND_CLASSES
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .extend(classes);
        }
    }

    /// The classes [`traced_send`] found so far, taken.
    #[cfg(all(windows, feature = "diagnostics"))]
    fn send_classes() -> Vec<crate::late_refresh::Class> {
        std::mem::take(&mut *SEND_CLASSES.lock().unwrap_or_else(|e| e.into_inner()))
    }

    /// A send outside the line (a submission of a title thread, as
    /// `Host::execute`'s) has no provenance: untracked. And no send is ever
    /// "not read here", nor counted among the refreshes' classes.
    #[cfg(all(windows, feature = "diagnostics"))]
    fn sends_apart(dst: usize, len: usize) {
        use crate::late_refresh::{Class, Why, counted};
        traced_send(dst, len);
        assert_eq!(send_classes(), [Class::Unknown(Why::Untracked)]);
        assert_eq!(counted(Class::Unobserved).1, 0, "a send is never unobserved");
        assert_eq!(counted(Class::Unknown(Why::Untracked)).0, 0, "sends are not refreshes");
    }

    /// Two committed 64 KiB pages, the destination filled with `old` and the
    /// pool page with `new`; their addresses. [`synthetic_mapper`] is the
    /// page mapper from here on.
    #[cfg(windows)]
    fn synthetic_backing(old: u8, new: u8) -> (usize, usize) {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
        };
        let len = PAGE as usize;
        // SAFETY: allocates two committed 64 KiB synthetic pages for this
        // disposable child process. Intentionally kept for the child's
        // lifetime (reclaimed by the OS on process exit) so neither `LANE`
        // nor a mapper thread can ever touch freed memory on an unwind or
        // timeout failure path.
        let base = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                2 * len,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
            .cast::<u8>()
        };
        assert!(!base.is_null(), "VirtualAlloc synthetic pages");
        let dst = base as usize;
        let pool = (base as usize) + len;
        // SAFETY: both 64 KiB pages are committed and exclusively initialized here.
        unsafe {
            std::ptr::write_bytes(dst as *mut u8, old, len);
            std::ptr::write_bytes(pool as *mut u8, new, len);
        }
        crate::resource::use_page_mapper(synthetic_mapper);
        (dst, pool)
    }

    #[cfg(windows)]
    #[test]
    fn copy_page_mappings_order_discriminates_vertex_refresh_backing() {
        use std::sync::{Arc, Condvar, Mutex, atomic::Ordering, mpsc};
        use std::time::{Duration, Instant};

        let Some(mode) = std::env::var_os(PAGE_MAP_CHILD) else {
            page_map_children(
                "queue::tests::copy_page_mappings_order_discriminates_vertex_refresh_backing",
                &["0", "1"],
            );
            return;
        };
        let ordered = mode == "1";
        assert_eq!(page_map_order(), ordered);

        const OLD: u8 = 0x11;
        const NEW: u8 = 0x22;
        let len = PAGE as usize;
        let (dst, pool) = synthetic_backing(OLD, NEW);

        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let (entered_tx, entered_rx) = mpsc::channel();
        let (observed_tx, observed_rx) = mpsc::channel();
        let (watchdog_stop_tx, watchdog_stop_rx) = mpsc::channel();
        let watchdog_gate = Arc::clone(&gate);
        let watchdog = std::thread::spawn(move || {
            let clean = watchdog_stop_rx.recv_timeout(Duration::from_secs(5)).is_ok();
            let mut open = watchdog_gate.0.lock().unwrap_or_else(|e| e.into_inner());
            *open = true;
            watchdog_gate.1.notify_all();
            clean
        });

        let blocker_gate = Arc::clone(&gate);
        behind::push_test(1, move || {
            let _ = entered_tx.send(());
            let mut open = blocker_gate.0.lock().unwrap_or_else(|e| e.into_inner());
            while !*open {
                open = blocker_gate.1.wait(open).unwrap_or_else(|e| e.into_inner());
            }
        });
        behind::push_test(1, move || {
            let mut copy = vec![0u8; len];
            let mapper_before = {
                let _io = BACKING_IO.lock().unwrap_or_else(|e| e.into_inner());
                traced_read(&mut copy, dst);
                #[cfg(feature = "diagnostics")]
                traced_send(dst, len);
                MAPPER_RAN.load(Ordering::Acquire)
            };
            let _ = observed_tx.send((copy, mapper_before));
        });

        entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("blocker job entered LANE");
        assert!(behind::queued() >= 2, "unparked vertex refresh must be queued");
        let drains_before = behind::drains();
        let tickets_before = behind::drain_tickets();

        let range = PageRange { kind: 0, start: 0, count: 1 };
        let batch = PageBatch {
            destination: dst as u64,
            ranges: &range,
            count: 1,
        };
        // (Mapped on the read's own queue, as the line keys it.)
        if !ordered {
            assert_eq!(
                copy_page_mappings(1 as This, 1, &batch, pool as u64, 1, 0),
                S_OK
            );
            assert!(MAPPER_RAN.load(Ordering::Acquire), "unordered map ran immediately");
            {
                let mut open = gate.0.lock().unwrap_or_else(|e| e.into_inner());
                *open = true;
                gate.1.notify_all();
            }
            let (copy, mapper_before) = observed_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("vertex refresh completed");
            assert!(
                copy.iter().all(|&b| b == NEW),
                "unordered map overwrote full vertex page before refresh"
            );
            assert!(mapper_before);
            assert_eq!(behind::drain_tickets(), tickets_before, "unordered map must not take drain ticket");
            assert_eq!(behind::drains(), drains_before, "unordered map must not drain");
            // The map of its queue, called after its entry, was over before the read.
            #[cfg(feature = "diagnostics")]
            assert_eq!(
                read_classes(),
                [crate::late_refresh::Class::LateSameQueue, crate::late_refresh::Class::Unobserved]
            );
            // Its send's read, after the refresh, met it too.
            #[cfg(feature = "diagnostics")]
            assert_eq!(send_classes(), [crate::late_refresh::Class::LateSameQueue]);
        } else {
            let (map_done_tx, map_done_rx) = mpsc::channel();
            let mapper_thread = std::thread::spawn(move || {
                let range = PageRange { kind: 0, start: 0, count: 1 };
                let batch = PageBatch {
                    destination: dst as u64,
                    ranges: &range,
                    count: 1,
                };
                let hr = copy_page_mappings(1 as This, 1, &batch, pool as u64, 1, 0);
                let _ = map_done_tx.send(hr);
            });
            let deadline = Instant::now() + Duration::from_secs(5);
            while behind::drain_tickets() == tickets_before {
                assert!(Instant::now() < deadline, "ordered map did not take a Lane drain ticket");
                std::thread::yield_now();
            }
            assert!(!MAPPER_RAN.load(Ordering::Acquire), "ordered map must wait for drain");
            {
                let mut open = gate.0.lock().unwrap_or_else(|e| e.into_inner());
                *open = true;
                gate.1.notify_all();
            }
            let (copy, mapper_before) = observed_rx
                .recv_timeout(Duration::from_secs(5))
                .expect("vertex refresh completed");
            assert_eq!(map_done_rx.recv_timeout(Duration::from_secs(5)).expect("map done"), S_OK);
            mapper_thread.join().expect("mapper thread");
            assert!(
                copy.iter().all(|&b| b == OLD),
                "ordered map preserved full OLD page for queued vertex refresh"
            );
            assert!(!mapper_before, "mapper ran only after queued refresh");
            assert!(MAPPER_RAN.load(Ordering::Acquire), "mapper ran after drain");
            assert!(behind::drains() > drains_before, "ordered map entered behind::drain");
            // The map waited for the read: nothing met it.
            #[cfg(feature = "diagnostics")]
            assert_eq!(
                read_classes(),
                [crate::late_refresh::Class::Early, crate::late_refresh::Class::Unobserved]
            );
            #[cfg(feature = "diagnostics")]
            assert_eq!(send_classes(), [crate::late_refresh::Class::Early]);
        }
        #[cfg(feature = "diagnostics")]
        sends_apart(dst, len);

        let _ = watchdog_stop_tx.send(());
        assert!(watchdog.join().expect("watchdog"), "watchdog had to unblock test");
    }

    /// A read parked behind an unreached fence wait on its own queue is not
    /// prepared by the drain that `VICTORY_PAGE_MAP_ORDER=1` puts before a page
    /// mapping: the drain is one pass of the line, and a queue whose first
    /// entry stands at a wait that is not met stays standing. The mapping
    /// returns with the read still in the line, and the read, released by the
    /// fence's signal afterwards, takes the new backing whole. (This shows the
    /// drain's reach only: nothing of the console's mapping order, nor of what
    /// a game frame does.)
    #[cfg(windows)]
    #[test]
    fn copy_page_mappings_order_leaves_a_parked_read_behind_the_map() {
        use std::sync::{atomic::Ordering, mpsc};
        use std::time::Duration;

        let Some(mode) = std::env::var_os(PAGE_MAP_CHILD) else {
            page_map_children(
                "queue::tests::copy_page_mappings_order_leaves_a_parked_read_behind_the_map",
                &["1"],
            );
            return;
        };
        assert_eq!(mode, "1");
        assert!(
            page_map_order(),
            "the child maps with VICTORY_PAGE_MAP_ORDER=1"
        );
        assert!(
            line_on(),
            "the line of submissions runs on a thread of ours"
        );

        const OLD: u8 = 0x33;
        const NEW: u8 = 0x44;
        // A queue of the line no other test entry uses.
        const QUEUE: usize = 7;
        let len = PAGE as usize;
        let (dst, pool) = synthetic_backing(OLD, NEW);
        let null = std::ptr::null();
        let mut fence = null;
        assert_eq!(
            crate::fence::create(null, 0, 0, &crate::fence::FENCE_IIDS[0], &mut fence),
            S_OK
        );

        // The queue waits for a value the fence has not reached, then reads.
        behind::wait(QUEUE as This, fence, 1);
        let (observed_tx, observed_rx) = mpsc::channel();
        behind::push_test(QUEUE, move || {
            let mut copy = vec![0u8; len];
            let mapper_before = {
                let _io = BACKING_IO.lock().unwrap_or_else(|e| e.into_inner());
                traced_read(&mut copy, dst);
                #[cfg(feature = "diagnostics")]
                traced_send(dst, len);
                MAPPER_RAN.load(Ordering::Acquire)
            };
            let _ = observed_tx.send((copy, mapper_before));
        });
        assert!(behind::queued() >= 1, "the read is in the line");
        let drains_before = behind::drains();
        let tickets_before = behind::drain_tickets();

        // The mapping on a thread of its own: a drain that waited for the
        // parked read would not return (bounded here, and by the parent).
        let (map_done_tx, map_done_rx) = mpsc::channel();
        let mapper_thread = std::thread::spawn(move || {
            let range = PageRange {
                kind: 0,
                start: 0,
                count: 1,
            };
            let batch = PageBatch {
                destination: dst as u64,
                ranges: &range,
                count: 1,
            };
            let hr = copy_page_mappings(QUEUE as This, 1, &batch, pool as u64, 1, 0);
            let _ = map_done_tx.send(hr);
        });
        let hr = map_done_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("the mapping returned while the read was parked");
        assert_eq!(hr, S_OK);
        mapper_thread.join().expect("mapper thread");
        assert!(
            MAPPER_RAN.load(Ordering::Acquire),
            "the backing was replaced"
        );
        assert!(
            behind::drain_tickets() > tickets_before && behind::drains() > drains_before,
            "the ordered mapping drained the line first"
        );
        assert!(
            matches!(observed_rx.try_recv(), Err(mpsc::TryRecvError::Empty)),
            "the drain did not prepare the parked read"
        );
        assert!(
            behind::queued() >= 1,
            "the parked read is still in the line"
        );

        // The release: the fence's own signal, which looks at the line again.
        assert_eq!(crate::fence::signal(fence, 1), S_OK);
        let (copy, mapper_before) = observed_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("the released read ran");
        assert!(mapper_before, "the released read ran after the mapping");
        assert!(
            copy.iter().all(|&b| b == NEW),
            "the released read took the full new backing"
        );
        // Parked through the drain: the map of its queue met it, late.
        #[cfg(feature = "diagnostics")]
        assert_eq!(
            read_classes(),
            [crate::late_refresh::Class::LateSameQueue, crate::late_refresh::Class::Unobserved]
        );
        #[cfg(feature = "diagnostics")]
        assert_eq!(send_classes(), [crate::late_refresh::Class::LateSameQueue]);
        #[cfg(feature = "diagnostics")]
        sends_apart(dst, len);
    }

    #[test]
    fn behind_signal_and_wait_do_not_dereference_synthetic_queue_id_n04() {
        const SYNTHETIC_QUEUE: usize = 0x777;
        let mut fence = std::ptr::null();
        assert_eq!(
            crate::fence::create(
                std::ptr::null(),
                0,
                0,
                &crate::fence::FENCE_IIDS[0],
                &mut fence
            ),
            S_OK
        );
        assert_eq!(crate::fence::signal(fence, 2), S_OK);
        // Must not dereference `SYNTHETIC_QUEUE` when VICTORY_PREBUILD_V2=0 (legacy path).
        behind::wait(SYNTHETIC_QUEUE as This, fence, 1);
        behind::signal(SYNTHETIC_QUEUE as This, fence, 2);
        // Must also use safe `queue_kind` lookup when VICTORY_PREBUILD_V2=1.
        let _v2 = crate::prebuild_v2::ScopedPrebuildV2::enable();
        behind::wait(SYNTHETIC_QUEUE as This, fence, 2);
        behind::signal(SYNTHETIC_QUEUE as This, fence, 3);
        assert!(crate::fence::completed(fence) >= 2);
    }

    /// R4-2 (part 1): `Drop for Queue` and `Drop for Fence` MUST clean up
    /// `WAITING`, `QUEUE_IDENTITIES`, and `PROVENANCE` (`last_submissions` /
    /// `fences` + live signal entries) strictly BEFORE `Box` deallocation,
    /// queued operations carrying stale monotonic IDs MUST NOT republish
    /// metadata for destroyed objects, `Job::take_along` rejects mismatched
    /// queue IDs, and `VICTORY_PREBUILD_V2=0` performs zero registry inserts.
    #[cfg(windows)]
    #[test]
    fn queue_and_fence_drop_cleans_registries_before_dealloc_and_blocks_republish_r4_2() {
        let release_com = |obj: This| -> u32 { slot::<extern "system" fn(This) -> u32>(obj, 0x10)(obj) };
        let desc = QueueDesc {
            kind: 0,
            priority: 0,
            flags: 0,
            nodes: 1,
        };

        // --- 1. VICTORY_PREBUILD_V2=0 parity: probes & normal create/release add 0 entries ---
        {
            let _off = crate::prebuild_v2::ScopedPrebuildV2::disable();
            let bad_iid = [0xFFu8; 16];
            let mut out = 0x1usize as This;
            assert_eq!(create(std::ptr::null(), &desc, &QUEUE_IIDS[0], std::ptr::null_mut()), crate::object::S_FALSE);
            assert_eq!(create(std::ptr::null(), &desc, &bad_iid, &mut out), crate::object::E_NOINTERFACE);
            assert!(out.is_null());
            assert_eq!(crate::fence::create(std::ptr::null(), 5, 0, &crate::fence::FENCE_IIDS[0], std::ptr::null_mut()), crate::object::S_FALSE);
            assert_eq!(crate::fence::create(std::ptr::null(), 5, 0, &bad_iid, &mut out), crate::object::E_NOINTERFACE);
            assert!(out.is_null());

            let (mut q, mut f) = (std::ptr::null(), std::ptr::null());
            assert_eq!(create(std::ptr::null(), &desc, &QUEUE_IIDS[0], &mut q), S_OK);
            assert_eq!(crate::fence::create(std::ptr::null(), 5, 0, &crate::fence::FENCE_IIDS[0], &mut f), S_OK);
            assert!(!test_queue_identities_contains(q as usize));
            assert_eq!(release_com(q), 0);
            assert_eq!(release_com(f), 0);
        }

        // --- 2. VICTORY_PREBUILD_V2=1: DropProbe fires strictly AFTER Drop::drop()
        // and BEFORE Box::dealloc! Verify ALL cleanups already finished inside DropProbe! ---
        let _v2 = crate::prebuild_v2::ScopedPrebuildV2::enable();
        let (mut q, mut f_target, mut f_surviving) =
            (std::ptr::null(), std::ptr::null(), std::ptr::null());
        assert_eq!(create(std::ptr::null(), &desc, &QUEUE_IIDS[0], &mut q), S_OK);
        assert_eq!(crate::fence::create(std::ptr::null(), 5, 0, &crate::fence::FENCE_IIDS[0], &mut f_target), S_OK);
        assert_eq!(crate::fence::create(std::ptr::null(), 0, 0, &crate::fence::FENCE_IIDS[0], &mut f_surviving), S_OK);

        let q_addr = q as usize;
        let qid = test_queue_id(q_addr);
        let fid_target = crate::fence::test_fence_id(f_target);
        let fid_surviving = crate::fence::test_fence_id(f_surviving);
        assert!(qid >= 16 && fid_target != 0 && fid_surviving != 0);
        assert!(test_queue_identities_contains(q_addr));
        assert!(crate::prebuild_v2::test_has_queue_submission(qid));
        assert!(crate::prebuild_v2::test_has_fence_provenance(fid_target));

        // Populate `LAST_SUBMISSION`, `fences[fid_target].live`, `fences[fid_surviving].live`, and `WAITING`.
        {
            let _scope = crate::prebuild_v2::enter_submit_queue(qid);
            crate::prebuild_v2::note_queue_submitted(880_000_001);
        }
        crate::prebuild_v2::note_queue_signal(qid, fid_target, 6);
        crate::prebuild_v2::note_queue_signal(qid, fid_surviving, 1);
        assert_eq!(crate::prebuild_v2::test_fence_live_signal_count(fid_target), 1);
        assert_eq!(crate::prebuild_v2::test_fence_live_signal_count(fid_surviving), 1);
        test_park_queue_in_waiting(q, f_surviving, u64::MAX);
        assert!(test_waiting_contains(q_addr));

        let q_cleaned_before_dealloc = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let f_cleaned_before_dealloc = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let q_flag = std::sync::Arc::clone(&q_cleaned_before_dealloc);
        let f_flag = std::sync::Arc::clone(&f_cleaned_before_dealloc);

        test_set_drop_probe(q, move || {
            // Runs AFTER `impl Drop for Queue` and BEFORE `Box::dealloc(q)`!
            let ok = !test_waiting_contains(q_addr)
                && !test_queue_identities_contains(q_addr)
                && !crate::prebuild_v2::test_has_queue_submission(qid)
                && crate::prebuild_v2::test_fence_live_signal_count(fid_surviving) == 0;
            q_flag.store(ok, Ordering::Release);
        });
        crate::fence::test_set_drop_probe(f_target, move || {
            // Runs AFTER `impl Drop for Fence` and BEFORE `Box::dealloc(f_target)`!
            let ok = !crate::prebuild_v2::test_has_fence_provenance(fid_target);
            f_flag.store(ok, Ordering::Release);
        });

        assert_eq!(release_com(q), 0);
        assert!(
            q_cleaned_before_dealloc.load(Ordering::Acquire),
            "Drop for Queue MUST clear WAITING, QUEUE_IDENTITIES, and PROVENANCE before Box deallocation (R4-2)"
        );
        assert_eq!(release_com(f_target), 0);
        assert!(
            f_cleaned_before_dealloc.load(Ordering::Acquire),
            "Drop for Fence MUST clear PROVENANCE strictly before Box deallocation (R4-2)"
        );

        // --- 3. Simulated delayed queued operations MUST NOT republish destroyed qid/fid ---
        {
            let _scope = crate::prebuild_v2::enter_submit_queue(qid);
            crate::prebuild_v2::note_queue_submitted(880_000_099);
        }
        crate::prebuild_v2::note_queue_signal(qid, fid_target, 9);
        crate::prebuild_v2::note_queue_signal_at(qid, fid_target, 10, 880_000_099);
        crate::prebuild_v2::note_cpu_fence_signal(fid_target, 11);
        crate::prebuild_v2::note_queue_wait(qid, fid_target, 9);
        // Even signaling a still-live fence from dead `qid` must never insert dead `qid` into `live`!
        crate::prebuild_v2::note_queue_signal_at(qid, fid_surviving, 2, 880_000_099);
        assert!(!crate::prebuild_v2::test_has_queue_submission(qid));
        assert!(!crate::prebuild_v2::test_has_fence_provenance(fid_target));
        assert_eq!(crate::prebuild_v2::test_fence_live_signal_count(fid_surviving), 0);

        // --- 4. `Job::take_along` must reject coalescing mismatched queue IDs on recycled pointers ---
        behind::test_take_along_rejects_mismatched_queue_ids();

        assert_eq!(release_com(f_surviving), 0);
        assert!(!crate::prebuild_v2::test_has_fence_provenance(fid_surviving));
    }

    /// R4-2 (part 2): Multi-threaded allocation/release address-recycling stress
    /// test verifying every `Queue` and `Fence` cleans up pre-deallocation and
    /// delayed stale IDs never corrupt live objects reusing the same heap address.
    #[cfg(windows)]
    #[test]
    fn concurrent_queue_and_fence_create_release_preserves_live_registries_r4_2() {
        let threads: Vec<_> = (0..6)
            .map(|_| {
                std::thread::spawn(|| {
                    let _v2 = crate::prebuild_v2::ScopedPrebuildV2::enable();
                    let release_com =
                        |obj: This| -> u32 { slot::<extern "system" fn(This) -> u32>(obj, 0x10)(obj) };
                    let desc = QueueDesc {
                        kind: 0,
                        priority: 0,
                        flags: 0,
                        nodes: 1,
                    };
                    for i in 0..400u64 {
                        let (mut q, mut f) = (std::ptr::null(), std::ptr::null());
                        assert_eq!(create(std::ptr::null(), &desc, &QUEUE_IIDS[0], &mut q), S_OK);
                        assert_eq!(
                            crate::fence::create(
                                std::ptr::null(),
                                3,
                                0,
                                &crate::fence::FENCE_IIDS[0],
                                &mut f
                            ),
                            S_OK
                        );
                        let q_addr = q as usize;
                        let qid = test_queue_id(q_addr);
                        let fid = crate::fence::test_fence_id(f);
                        assert!(qid >= 16 && fid != 0);
                        assert!(test_queue_identities_contains(q_addr));
                        assert!(crate::prebuild_v2::test_has_queue_submission(qid));
                        assert!(crate::prebuild_v2::test_has_fence_provenance(fid));

                        {
                            let _scope = crate::prebuild_v2::enter_submit_queue(qid);
                            crate::prebuild_v2::note_queue_submitted(890_000_000 + i);
                        }
                        crate::prebuild_v2::note_queue_signal(qid, fid, 4 + i);
                        test_park_queue_in_waiting(q, f, u64::MAX);

                        let q_done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
                        let f_done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
                        let q_done_c = std::sync::Arc::clone(&q_done);
                        let f_done_c = std::sync::Arc::clone(&f_done);
                        test_set_drop_probe(q, move || {
                            q_done_c.store(
                                !test_waiting_contains(q_addr)
                                    && !test_queue_identities_contains(q_addr)
                                    && !crate::prebuild_v2::test_has_queue_submission(qid),
                                Ordering::Release,
                            );
                        });
                        crate::fence::test_set_drop_probe(f, move || {
                            f_done_c.store(
                                !crate::prebuild_v2::test_has_fence_provenance(fid),
                                Ordering::Release,
                            );
                        });

                        if i % 8 == 0 {
                            release_held(false);
                        }
                        assert_eq!(release_com(q), 0);
                        assert!(q_done.load(Ordering::Acquire));
                        assert_eq!(release_com(f), 0);
                        assert!(f_done.load(Ordering::Acquire));

                        // Fire delayed ops with destroyed IDs on every iteration while
                        // sibling threads allocate/recycle at overlapping addresses!
                        crate::prebuild_v2::note_queue_signal_at(qid, fid, 99, 890_000_001 + i);
                        crate::prebuild_v2::note_cpu_fence_signal(fid, 100);
                        assert!(!crate::prebuild_v2::test_has_queue_submission(qid));
                        assert!(!crate::prebuild_v2::test_has_fence_provenance(fid));
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().expect("concurrent queue/fence stress thread panicked");
        }
    }
}

#[cfg(all(test, windows))]
#[path = "queue/descriptor_replay_tests.rs"]
mod descriptor_replay_tests;
