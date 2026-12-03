//! List calls that only write down their arguments (`VICTORY_THIN=1`); what
//! they mean is worked out by threads of ours, beside the title's.
//!
//! Why: the title makes 45,000 to 60,000 list calls a frame. Each was
//! translated inside the call, 3.5 us of it, 160 to 190 ms of processor time a
//! frame on the title's five recording threads; its own code between the calls
//! is a tenth of that. Nothing else of the title's frame could go on
//! meanwhile: recording took 55 of 65 ms, and behind it the card stood idle
//! for half the frame (timeline waits-3). On the console such a call writes a
//! few words into the list's memory and the card reads them when the list
//! runs. So it is here now: a call appends its arguments (and copies of what
//! they point at) to a stream of words; threads of ours run the stream, call
//! by call and in order, through the list methods there were before, on a list
//! of ours ([`Recording::back`]) that the title never sees. They begin while
//! the title still records (every [`CHUNK`] words are handed over), several
//! lists at a time. A submission goes into the line of submissions
//! (`crate::queue::behind`) as it was made, by the recordings' names; the
//! thread that serves the line goes on with it when they are translated.
//!
//! What may be looked at later than before, and why that is all right: all
//! that the card of the console looks at when the list runs (descriptor heaps,
//! constants, upload memory, indirect arguments): it must stay as it is until
//! the list has run, and no fence behind the list is set before. What D3D12
//! reads at the call is copied at the call: the arrays and structures passed,
//! and the render target and depth views, whose slots may be written again
//! right after. Objects named (pipelines, resources) must live until the list
//! has run; a recording the title resets or releases without submitting it is
//! not run any further.

use super::*;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use crate::descriptor::RtvRecord;
use crate::draw::{IndexView, VertexView};
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

/// Words after which a stream is handed to the translating threads.
const CHUNK: usize = 1024;

/// Whether list calls are only written down (`VICTORY_THIN=1`; needs the line
/// of submissions, which it turns on).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        wanted() && crate::host::host().is_some() && crate::queue::line_on() && {
            owner_rule_off_is_said();
            start();
            true
        }
    })
}

/// Said once as thin lists start, if `VICTORY_RETIRE_BY_OWNER` is `0` or
/// one of `VICTORY_AB`'s: with the rule off a title object's last release
/// frees it at once (`crate::object::release_with`), while recordings not
/// translated yet still name it by address. That is RC2's behaviour, and
/// RC2's risk: every off phase of an A/B run carries it.
fn owner_rule_off_is_said() {
    const NAME: &str = "VICTORY_RETIRE_BY_OWNER";
    let alternating = crate::switch::alternates(NAME);
    let off = std::env::var_os(NAME).is_some_and(|v| v == "0");
    if let Some(when) = owner_rule_off(alternating, off) {
        tracing::warn!(
            "thin lists are on and VICTORY_RETIRE_BY_OWNER is off {when}: a title object's last release then frees it at once while recordings not translated yet still name it by address, a use after free on a translating thread if the title releases before it submits. This is RC2's behaviour and RC2's risk, not a new one; a crash or a removed device in such a run is not evidence against the build with the rule on"
        );
    }
}

/// When the owner rule is off in this run, if ever: `alternating`, named
/// in `VICTORY_AB` (which then decides, not its own variable); `off`, its
/// variable is `0`.
fn owner_rule_off(alternating: bool, off: bool) -> Option<&'static str> {
    match (alternating, off) {
        (true, _) => Some("in the off phases of VICTORY_AB"),
        (false, true) => Some("for the whole run (VICTORY_RETIRE_BY_OWNER=0)"),
        (false, false) => None,
    }
}

/// Whether it is asked for.
pub(crate) fn wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_THIN").is_some_and(|v| v == "1"))
}

/// What a title list keeps: the recording being written and the words of it
/// not handed over yet.
#[derive(Default)]
pub(super) struct Front {
    recording: Option<Arc<Recording>>,
    words: Vec<u64>,
    closed: bool,
    submitted: bool,
    /// A recording open and counted among those untranslated ([`begun`]): a
    /// call's word goes straight in. Until a recording's first word that may
    /// name a title object it is not counted (a list reset and left empty
    /// names nothing), and the first such word counts it ([`Front::first_word`]):
    /// the one test a call made before, folded into one.
    ready: bool,
    /// `VICTORY_SUBMIT_TAKE`: the vertex and index views set since the last
    /// submit, `(address, bytes)`, and whether there were too many to keep.
    geometry: Vec<(u64, u64)>,
    geometry_over: bool,
}

impl Drop for Front {
    fn drop(&mut self) {
        self.leave();
    }
}

impl Front {
    /// `VICTORY_SUBMIT_TAKE`: `count` views at `views` (a vertex or an index
    /// view: an address and a 32-bit size first, 16 bytes each) are set.
    fn geometry_views(&mut self, views: *const u8, count: usize) {
        if self.geometry_over {
            return;
        }
        for i in 0..count {
            // SAFETY: the title passes `count` views of 16 bytes.
            let (address, size) = unsafe {
                let at = views.add(i * 16);
                (at.cast::<u64>().read_unaligned(), u64::from(at.add(8).cast::<u32>().read_unaligned()))
            };
            if address == 0 || size == 0 || self.geometry.last() == Some(&(address, size)) {
                continue;
            }
            self.geometry.push((address, size));
        }
        if self.geometry.len() > crate::submit_take::MOST_VIEWS {
            self.geometry_over = true;
            self.geometry = Vec::new();
        }
    }

    /// `VICTORY_SUBMIT_TAKE`: the views noted since the last submit go to
    /// the recording, which keeps them for each of its submissions.
    fn give_geometry(&mut self) {
        let new = std::mem::take(&mut self.geometry);
        let over = std::mem::take(&mut self.geometry_over);
        let Some(r) = &self.recording else {
            return;
        };
        let mut kept = r.geometry.lock().unwrap_or_else(|e| e.into_inner());
        if over {
            *kept = None;
        }
        if let Some(all) = kept.as_mut() {
            all.extend(new);
            all.sort_unstable();
            all.dedup();
            if all.len() > crate::submit_take::MOST_VIEWS {
                *kept = None;
            }
        }
    }

    /// Lets go of the recording there is: one never submitted is not run any
    /// further.
    fn leave(&mut self) {
        if let Some(recording) = self.recording.take()
            && !self.submitted
        {
            recording.abandoned.store(true, Release);
        }
        self.words.clear();
        self.ready = false;
        self.geometry.clear();
        self.geometry_over = false;
    }

    /// A word may name a title object and the recording is not counted yet
    /// ([`Front::ready`]): it is counted now, once a recording. Whether the
    /// word goes in (not if the recording is closed or there is none).
    #[cold]
    #[inline(never)]
    fn first_word(&mut self) -> bool {
        if self.closed {
            return false;
        }
        let Some(recording) = &self.recording else { return false };
        if recording.number.load(Relaxed) == 0 {
            recording.number.store(begun(recording), Relaxed);
        }
        self.ready = true;
        true
    }

    /// A word that names no title object (the reset without a pipeline, the
    /// close of a recording that named none), put without counting the
    /// recording.
    fn put_uncounted(&mut self, op: u64, args: &[u64]) {
        if self.ready {
            self.put(op, args);
            return;
        }
        if self.closed || self.recording.is_none() {
            return;
        }
        self.words.push(op | (args.len() as u64) << 16);
        self.words.extend_from_slice(args);
    }

    /// Begins a recording, with `pipeline` bound.
    pub(super) fn begin(&mut self, kind: u32, pipeline: This) {
        self.leave();
        self.recording = Some(Arc::new(Recording::new(kind)));
        self.closed = false;
        self.submitted = false;
        if pipeline.is_null() {
            self.put_uncounted(RESET, &[0]);
        } else {
            self.put(RESET, &[pipeline as u64]);
        }
    }

    #[inline]
    fn put(&mut self, op: u64, args: &[u64]) {
        if !self.ready && !self.first_word() {
            return;
        }
        self.words.push(op | (args.len() as u64) << 16);
        self.words.extend_from_slice(args);
        if self.words.len() >= CHUNK {
            self.hand_over();
        }
    }

    /// [`Self::put`] of some words and then the bytes of some things.
    fn put_with(&mut self, op: u64, args: &[u64], blobs: &[&[u8]]) {
        if !self.ready && !self.first_word() {
            return;
        }
        let at = self.words.len();
        self.words.push(0);
        self.words.extend_from_slice(args);
        for blob in blobs {
            let from = self.words.len();
            self.words.resize(from + blob.len().div_ceil(8), 0);
            // SAFETY: the words just made hold the bytes; plain data.
            unsafe {
                std::ptr::copy_nonoverlapping(blob.as_ptr(), self.words.as_mut_ptr().add(from).cast(), blob.len())
            };
        }
        let len = (self.words.len() - at - 1) as u64;
        self.words[at] = op | len << 16;
        if self.words.len() >= CHUNK {
            self.hand_over();
        }
    }

    fn hand_over(&mut self) {
        let Some(recording) = &self.recording else { return };
        if self.words.is_empty() {
            return;
        }
        let fresh = held(&WORDS).pop().unwrap_or_else(|| Vec::with_capacity(CHUNK + 256));
        let words = std::mem::replace(&mut self.words, fresh);
        CHUNKS.fetch_add(1, Relaxed);
        recording.words.fetch_add(words.len() as u64, Relaxed);
        let schedule = {
            let mut inner = held(&recording.inner);
            inner.chunks.push_back(words);
            !std::mem::replace(&mut inner.scheduled, true)
        };
        if schedule {
            held(&READY).push_back(recording.clone());
            WORK.notify_one();
        }
    }

    fn close(&mut self) {
        if self.closed {
            return;
        }
        self.put_uncounted(CLOSE, &[]);
        self.closed = true;
        self.ready = false;
        self.hand_over();
    }
}

/// Streams' memory to use again.
static WORDS: Mutex<Vec<Vec<u64>>> = Mutex::new(Vec::new());
/// Recordings with words to translate.
static READY: Mutex<VecDeque<Arc<Recording>>> = Mutex::new(VecDeque::new());
static WORK: Condvar = Condvar::new();
/// Lists of ours nobody uses, closed.
static BACKS: Mutex<Vec<usize>> = Mutex::new(Vec::new());
/// Since the last line of the log: streams handed over; calls translated and
/// the microseconds that took (all threads), recordings translated, and
/// recordings let go of in the middle.
static CHUNKS: AtomicU64 = AtomicU64::new(0);
static STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The microseconds of [`STATS`], for `crate::frame_metrics::costs`.
pub(crate) fn translated_us() -> u64 {
    STATS[1].load(Relaxed)
}

fn held<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Recordings begun, numbered from 1 (retirement by ownership, F5): the
/// stream names title objects by address until it is translated, so an object
/// whose last reference goes meanwhile is freed only once every recording
/// begun before is translated (`crate::object::release_recorded`).
static BEGUN: AtomicU64 = AtomicU64::new(0);
/// The numbers of the recordings begun and not yet translated to their end
/// nor let go of, and the oldest of them (`u64::MAX`: none), for a release
/// to look at with one load.
static UNTRANSLATED: Mutex<std::collections::BTreeMap<u64, (u64, std::sync::Weak<Recording>)>> =
    Mutex::new(std::collections::BTreeMap::new());
static OLDEST: AtomicU64 = AtomicU64::new(u64::MAX);

/// A recording writes its first word that may name a title object: its
/// number, kept with the time ([`crate::host::now_us`]). Once a recording,
/// not per call.
fn begun(recording: &Arc<Recording>) -> u64 {
    let mut untranslated = held(&UNTRANSLATED);
    let number = BEGUN.fetch_add(1, SeqCst) + 1;
    untranslated.insert(number, (crate::host::now_us(), Arc::downgrade(recording)));
    OLDEST.store(untranslated.first_key_value().map_or(u64::MAX, |(&n, _)| n), SeqCst);
    number
}

/// How long the oldest recording counted untranslated has been, in
/// milliseconds (0: none), for the thin lists' line.
pub(crate) fn oldest_untranslated_ms() -> u64 {
    oldest_holder().0
}

/// The oldest recording counted untranslated: how long it has been
/// counted, in milliseconds, and the words it has handed over so far (0, 0:
/// none).
pub(crate) fn oldest_holder() -> (u64, u64) {
    held(&UNTRANSLATED).first_key_value().map_or((0, 0), |(_, (at, recording))| {
        (
            crate::host::now_us().saturating_sub(*at) / 1000,
            recording.upgrade().map_or(0, |r| r.words.load(Relaxed)),
        )
    })
}

/// Recording `number` is translated to its end or let go of (once counts):
/// what waited for it is freed ([`crate::object::translated_through`]).
fn translated(number: u64) {
    let oldest = {
        if number == 0 {
            return; // never counted
        }
        let mut untranslated = held(&UNTRANSLATED);
        if untranslated.remove(&number).is_none() {
            return;
        }
        let oldest = untranslated.first_key_value().map_or(u64::MAX, |(&n, _)| n);
        OLDEST.store(oldest, SeqCst);
        oldest
    };
    crate::object::translated_through(oldest);
}

/// For an object's last release: the number of the newest recording begun,
/// if any recording begun is not translated yet (`None`: nothing can name
/// the object). One load when none is (without thin lists, always).
pub(crate) fn untranslated() -> Option<u64> {
    (OLDEST.load(SeqCst) != u64::MAX).then(|| BEGUN.load(SeqCst))
}

/// The oldest recording not translated yet (`u64::MAX`: none).
pub(crate) fn oldest_untranslated() -> u64 {
    OLDEST.load(SeqCst)
}

/// Count of currently active [`RematerializeBarrier`] guards across
/// [`CompactRecording::build`] and [`CompactRecording::rematerialize`].
///
/// Checked unconditionally by `object::release_with` so concurrent guest
/// `Release()` NEVER frees watched COM objects mid-build or mid-rematerialize
/// even if `VICTORY_AB` toggles `VICTORY_RETIRE_BY_OWNER=0` (R3-3).
static ACTIVE_BARRIERS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Returns `true` if at least one [`RematerializeBarrier`] is currently active
/// (`CompactRecording::build` or `CompactRecording::rematerialize`, R3-3).
pub(crate) fn rematerialize_barrier_active() -> bool {
    ACTIVE_BARRIERS.load(SeqCst) != 0
}

/// One recording of a title list: what was written of it and not translated
/// yet, and the list of ours it goes to.
pub(crate) struct Recording {
    kind: u32,
    /// Its place among the recordings counted as untranslated ([`begun`],
    /// at its first word that may name a title object; 0: not counted).
    number: AtomicU64,
    /// Words handed over to translation so far (for the log of a long wait).
    words: AtomicU64,
    inner: Mutex<Inner>,
    /// Translated to its end.
    done: AtomicBool,
    moved: Condvar,
    abandoned: AtomicBool,
    /// Set if an external host API recorded directly onto the back list via
    /// [`for_external`]; such recordings cannot be rematerialized purely from
    /// the thin word stream and stay pinned.
    external_touched: AtomicBool,
    /// Set while a `victory-list-*` worker thread is asynchronously
    /// rematerializing an idle-evicted closed recording off `victory-submit` (F-10).
    rematerializing: AtomicBool,
    /// Shared pending-submission counter handed to `List::compact` ->
    /// `SubmittedRecording` under `VICTORY_PREBUILD_V2=1` so EVERY queued
    /// submission — including repeated submissions while `rematerializing == true`
    /// or before the first `Job::unfold` creates `SubmittedRecording` — holds an
    /// eviction-blocking `PendingSubmitLease` (N-01, R3-4).
    /// Zero heap allocation when `VICTORY_PREBUILD_V2=0`.
    pending_submits: OnceLock<Arc<super::PendingSubmitState>>,
    /// `VICTORY_SUBMIT_TAKE`: every vertex and index view the recording set
    /// (`None`: too many to keep), for each of its submissions.
    geometry: Mutex<Option<Vec<(u64, u64)>>>,
}

#[derive(Default)]
struct Inner {
    chunks: VecDeque<Vec<u64>>,
    /// Streams translated (commands may name places in them until the end).
    kept: Vec<Vec<u64>>,
    /// It is among [`READY`] or being translated.
    scheduled: bool,
    /// The title needs the open back list for a synchronous host API call.
    waiting_for_back: bool,
    /// The list of ours (0: none yet).
    back: usize,
    /// That list was closed by the stream.
    closed: bool,
}

impl Recording {
    fn new(kind: u32) -> Self {
        Recording {
            kind,
            number: AtomicU64::new(0),
            words: AtomicU64::new(0),
            inner: Mutex::default(),
            done: AtomicBool::new(false),
            moved: Condvar::new(),
            abandoned: AtomicBool::new(false),
            external_touched: AtomicBool::new(false),
            rematerializing: AtomicBool::new(false),
            pending_submits: OnceLock::new(),
            geometry: Mutex::new(Some(Vec::new())),
        }
    }

    /// Lazily initializes and returns the shared pending-submission state for
    /// this recording (only called when `VICTORY_PREBUILD_V2=1`, R3-4).
    fn pending_state(&self) -> &Arc<super::PendingSubmitState> {
        self.pending_submits.get_or_init(super::PendingSubmitState::new)
    }

    /// Acquires an eviction-blocking [`super::PendingSubmitLease`] for one
    /// queued submission of this recording (N-01, R3-4).
    fn acquire_pending_submit_lease(&self) -> super::PendingSubmitLease {
        self.pending_state().acquire()
    }

    pub(crate) fn done(&self) -> bool {
        self.done.load(Acquire)
    }

    /// Waits until it is translated.
    pub(crate) fn wait(&self) {
        let mut inner = held(&self.inner);
        while !self.done() {
            inner = self.moved.wait(inner).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// The list of ours it went to (null: it was never begun).
    pub(crate) fn back(&self) -> This {
        held(&self.inner).back as This
    }

    /// Translates what there is, or asynchronously rematerializes an evicted
    /// closed recording off the submitting lane (F-10).
    fn run(&self) {
        if self.rematerializing.load(Acquire) {
            let back = self.back();
            if !back.is_null() {
                super::prewarm_rematerialized(back);
            }
            let num = self.number.swap(0, AcqRel);
            {
                let mut inner = held(&self.inner);
                inner.scheduled = false;
                self.rematerializing.store(false, Release);
                self.done.store(true, Release);
            }
            self.moved.notify_all();
            let wake_first = crate::object::leave_once();
            if wake_first {
                crate::queue::line_moved();
            }
            translated(num);
            if !wake_first {
                crate::queue::line_moved();
            }
            return;
        }
        loop {
            let (chunk, back) = {
                let mut inner = held(&self.inner);
                let Some(chunk) = inner.chunks.pop_front() else {
                    inner.scheduled = false;
                    if inner.waiting_for_back {
                        self.moved.notify_all();
                    }
                    return;
                };
                if inner.back == 0 {
                    inner.back = back_list(self.kind) as usize;
                }
                (chunk, inner.back as This)
            };
            let began = std::time::Instant::now();
            let (calls, closed) = translate(back, &chunk, || self.abandoned.load(Acquire));
            STATS[0].fetch_add(calls, Relaxed);
            STATS[1].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
            let mut inner = held(&self.inner);
            inner.kept.push(chunk);
            if closed {
                inner.closed = true;
                let kept = std::mem::take(&mut inner.kept);
                let back_ptr = inner.back as This;
                let external = self.external_touched.load(Acquire);
                let abandoned = self.abandoned.load(Acquire);
                drop(inner);
                // Under `VICTORY_PREBUILD_V2=1`, capture a compact persistent
                // command stream BEFORE `translated(self.number)` can free any
                // deferred COM object, and BEFORE `self.done` publishes the
                // back list to the submission lane.
                if crate::prebuild_v2::on() && !abandoned && !back_ptr.is_null() {
                    if external {
                        crate::prebuild_v2::note_pinned_external();
                    } else if let Some(compact) = CompactRecording::build(self.kind, &kept) {
                        super::set_compact_recording_with_pending(
                            back_ptr,
                            compact,
                            Arc::clone(self.pending_state()),
                        );
                    }
                }
                self.done.store(true, Release);
                self.moved.notify_all();
                give_back(kept);
                STATS[2].fetch_add(1, Relaxed);
                // (`VICTORY_RELEASE_LEAVE_ONCE`: the line is woken before
                // what waited for this recording is freed, not after.)
                let wake_first = crate::object::leave_once();
                if wake_first {
                    crate::queue::line_moved();
                }
                translated(self.number.load(Relaxed));
                if !wake_first {
                    crate::queue::line_moved();
                }
            }
        }
    }
}

impl Drop for Recording {
    fn drop(&mut self) {
        translated(*self.number.get_mut());
        let inner = self.inner.get_mut().unwrap_or_else(|e| e.into_inner());
        give_back(inner.chunks.drain(..).chain(std::mem::take(&mut inner.kept)).collect());
        if inner.back != 0 {
            // Clear `submitted`, `compact`, `uploads`, `earlier`, and `gate`
            // BEFORE returning `inner.back` to LIFO `BACKS` so released
            // recordings never linger inside pooled back lists (F-04).
            super::clear_back_recording(inner.back as This);
            if !inner.closed {
                // Left in the middle.
                STATS[3].fetch_add(1, Relaxed);
                super::close_list(inner.back as This);
            }
            held(&BACKS).push(inner.back);
        }
    }
}

fn give_back(streams: Vec<Vec<u64>>) {
    let mut words = held(&WORDS);
    for mut s in streams {
        if words.len() < 1024 && s.capacity() <= 16 * CHUNK {
            s.clear();
            words.push(s);
        }
    }
}

/// A list of ours, closed.
fn back_list(kind: u32) -> This {
    if let Some(back) = held(&BACKS).pop() {
        // SAFETY: a list of ours nobody uses.
        unsafe { (*(back as *mut List)).kind = kind };
        return back as This;
    }
    let list: This = Box::into_raw(super::boxed(kind, std::ptr::null(), false)).cast_const().cast();
    super::close_list(list);
    list
}

/// How many threads translate lists: `VICTORY_THIN_THREADS`, else eight, or
/// with `VICTORY_CPU_PLACEMENT=auto|vcache` one a fast physical core with two
/// cores left to the title (2..8; eight on a 12900K and a 9950X3D, six on a
/// 7800X3D: `crate::placement::list_threads_for`).
fn start() {
    let threads = std::env::var("VICTORY_THIN_THREADS")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or_else(crate::placement::list_threads)
        .clamp(1, 32);
    for i in 0..threads {
        let worker = move || {
            TRANSLATING.set(true);
            crate::cores::keep_many_on_fast_cores("victory-list");
            crate::queue::no_drain_here();
            loop {
                let recording = {
                    let mut ready = held(&READY);
                    loop {
                        match ready.pop_front() {
                            Some(r) => break r,
                            None => ready = WORK.wait(ready).unwrap_or_else(|e| e.into_inner()),
                        }
                    }
                };
                if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| recording.run())).is_err() {
                    crate::host::fail(format_args!("a thread that translates lists panicked"));
                }
            }
        };
        if let Err(e) = std::thread::Builder::new().name(format!("victory-list-{i}")).spawn(worker) {
            tracing::warn!(error = %e, "a thread less to translate lists");
        }
    }
    tracing::info!(threads, "list calls are written down and translated by threads of ours (VICTORY_THIN=1)");
}

thread_local! {
    /// This is one of the threads that translate lists ([`start`]).
    static TRANSLATING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether this thread is one of those that translate lists (for the count
/// of where waiting objects are let go of, `crate::object::LET_GO`).
pub(crate) fn translating_here() -> bool {
    TRANSLATING.get()
}

/// The recordings of submitted lists, in order (one that was not begun is left
/// out), paired with pending-submission leases pinning each recording against
/// idle eviction until `Job::unfold` -> `detach()` acquires `active_flights`
/// (N-01, R3-4).
///
/// Under `VICTORY_PREBUILD_V2=1`, EVERY queued submission acquires a
/// [`super::PendingSubmitLease`] from `recording`'s shared
/// [`super::PendingSubmitState`] — including repeated submissions arriving while
/// `rematerializing == true` (`done == false`) and multiple submissions arriving
/// before the first `Job::unfold()` creates `SubmittedRecording`. If an
/// idle-evicted closed recording needs rematerialization, schedules
/// rematerialization asynchronously on the `victory-list-*` worker pool off
/// `victory-submit` (F-10).
pub(crate) fn submitted(lists: &[This]) -> (Arc<[Arc<Recording>]>, Vec<super::PendingSubmitLease>) {
    let v2 = crate::prebuild_v2::on();
    let mut pending_leases = Vec::new();
    let recordings: Arc<[Arc<Recording>]> = lists
        .iter()
        .filter(|l| !l.is_null())
        .filter_map(|&l| {
            // SAFETY: the title passes its lists, which nobody records into now.
            let front = unsafe { &mut (*l.cast_mut().cast::<List>()).thin };
            front.close();
            front.submitted = true;
            front.give_geometry();
            let recording = front.recording.clone()?;
            if v2 {
                // Acquire pending-submission ownership UNCONDITIONALLY FIRST so
                // neither repeated submissions while `rematerializing == true`
                // nor multiple submissions prior to first `Job::unfold()` can
                // lose eviction protection (N-01, R3-4).
                pending_leases.push(recording.acquire_pending_submit_lease());
                if recording.done() {
                    let back = recording.back();
                    if !back.is_null() && super::needs_rematerialization(back) {
                        let schedule = {
                            let mut inner = held(&recording.inner);
                            if !inner.scheduled && !recording.rematerializing.load(Acquire) {
                                recording.rematerializing.store(true, Release);
                                let num = begun(&recording);
                                recording.number.store(num, Release);
                                recording.done.store(false, Release);
                                inner.scheduled = true;
                                true
                            } else {
                                false
                            }
                        };
                        if schedule {
                            held(&READY).push_back(Arc::clone(&recording));
                            WORK.notify_one();
                        }
                    }
                }
            }
            Some(recording)
        })
        .collect();
    (recordings, pending_leases)
}

/// Test-only helper attaching a closed [`Recording`] backed by `back` (without
/// returning `back` to `BACKS` on drop — caller calls [`test_detach_back`]
/// before dropping) so unit tests can exercise the real [`submitted`] and
/// [`Recording::run`] paths deterministically (R3-4).
#[cfg(test)]
pub(super) fn test_attach_closed_front(
    front: &mut Front,
    back: This,
    done: bool,
) -> (Arc<Recording>, Arc<super::PendingSubmitState>) {
    let rec = Arc::new(Recording::new(0));
    {
        let mut inner = held(&rec.inner);
        inner.back = back as usize;
        inner.closed = true;
    }
    rec.done.store(done, Release);
    let pending = Arc::clone(rec.pending_state());
    front.recording = Some(Arc::clone(&rec));
    front.closed = true;
    (rec, pending)
}

#[cfg(test)]
pub(super) fn test_set_recording_done(rec: &Recording, done: bool) {
    rec.done.store(done, Release);
}

#[cfg(test)]
pub(super) fn test_recording_rematerializing(rec: &Recording) -> bool {
    rec.rematerializing.load(Acquire)
}

#[cfg(test)]
pub(super) fn test_detach_back(rec: &Recording) {
    held(&rec.inner).back = 0;
}

/// Test-only helper draining and executing `target` if queued on [`READY`],
/// running the real `Recording::run()` async prewarm and `translated(num)`
/// cleanup without spawning background worker threads (R3-4).
#[cfg(test)]
pub(super) fn test_run_ready(target: &Arc<Recording>) -> bool {
    let found = {
        let mut ready = held(&READY);
        if let Some(pos) = ready.iter().position(|r| Arc::ptr_eq(r, target)) {
            ready.remove(pos)
        } else {
            None
        }
    };
    if let Some(rec) = found {
        rec.run();
        true
    } else {
        false
    }
}

/// For the frame-rate line.
pub(crate) fn line(frames: f64) {
    if !wanted() || !on() {
        return;
    }
    let s: Vec<f64> = STATS.iter().map(|s| s.swap(0, Relaxed) as f64 / frames).collect();
    crate::object::look_at_waits();
    let deferrals = &crate::object::DEFERRALS;
    let g: Vec<u64> = crate::object::LET_GO.iter().map(|c| c.swap(0, Relaxed)).collect();
    // What the releases that waited did themselves, since the last line;
    // and the goes and that work since the start, for whole sessions.
    let r: Vec<u64> = crate::object::RELEASE_WORK.iter().map(|c| c.swap(0, Relaxed)).collect();
    let ever: Vec<u64> = crate::object::RETIRED_EVER.iter().map(|c| c.load(Relaxed)).collect();
    let ms = |us: u64| us as f64 / 1000.0;
    // The buffers' table's changes since the last line, all and in goes.
    // (And the waited resources that left their tables once.)
    static CHANGED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
    let [all, in_go] = crate::shadow::buffers_changed();
    let now = [all, in_go, crate::object::LEFT_ONCE.load(Relaxed)];
    let changed: Vec<f64> =
        (0..3).map(|i| now[i].saturating_sub(CHANGED[i].swap(now[i], Relaxed)) as f64 / frames).collect();
    tracing::info!(
        "list calls translated by threads of ours per frame (VICTORY_THIN): {:.0} in {:.1} ms (all threads), {:.1} lists, {:.1} pieces; left in the middle {:.2}; \
         objects whose last release waited for a recording begun before to be translated {:.2} ({} since the start, at most {} waiting at once, {} now holding {} MB of host texture copies; the oldest recording not translated yet began {} ms ago); \
         those let go of: {:.2} goes a frame freeing {:.2} objects a frame, at most {} in one go, {:.3} ms a frame, the longest go {:.2} ms; \
         of the goes, on threads other than the translating ones (any thread not named victory-list-*; by the code a title's, at its reset or release of a list or its release of an object) {:.2} a frame, {:.3} ms a frame, the longest {:.2} ms; \
         the buffers' table taken to be changed {:.1} times a frame (each makes every thread look its buffers up again), {:.2} of them in a go; \
         waited resources that left their tables once {:.2} a frame (VICTORY_RELEASE_LEAVE_ONCE, {} now); \
         retirement by ownership {} now (VICTORY_RETIRE_BY_OWNER=0: no release waits); \
         a waiting release's own work {:.3} ms a frame, the longest {:.2} ms ({:.2} such releases a frame); \
         since the start: {} goes freeing {} objects in {:.1} ms, the longest go {:.2} ms, {} waiting releases' own work {:.1} ms, the longest {:.2} ms",
        s[0],
        s[1] / 1000.0,
        s[2],
        CHUNKS.swap(0, Relaxed) as f64 / frames,
        s[3],
        deferrals[0].swap(0, Relaxed) as f64 / frames,
        deferrals[1].load(Relaxed),
        deferrals[2].swap(0, Relaxed),
        crate::object::deferred_now(),
        crate::object::deferred_bytes() >> 20,
        oldest_untranslated_ms(),
        g[0] as f64 / frames,
        g[1] as f64 / frames,
        g[2],
        ms(g[3]) / frames,
        ms(g[4]),
        g[5] as f64 / frames,
        ms(g[6]) / frames,
        ms(g[7]),
        changed[0],
        changed[1],
        changed[2],
        if crate::object::leave_once() { "on" } else { "off" },
        if crate::host::retire_by_owner() { "on" } else { "off" },
        ms(r[1]) / frames,
        ms(r[2]),
        r[0] as f64 / frames,
        ever[0],
        ever[1],
        ms(ever[2]),
        ms(ever[3]),
        ever[4],
        ms(ever[5]),
        ms(ever[6]),
    );
}

#[inline]
fn front<'a>(this: This) -> &'a mut Front {
    // SAFETY: the title passes one of our lists; a list is recorded by one
    // thread at a time.
    unsafe { &mut (*this.cast_mut().cast::<List>()).thin }
}

/// Lets a host API record at the current position of the title's open list.
/// The caller is the sole writer of this list until its API call returns.
/// Only preceding chunks of this recording have to finish translation.
pub(crate) fn for_external(this: This) -> Option<This> {
    if this.is_null() {
        return None;
    }
    if super::host_list(this).is_some() {
        return Some(this);
    }
    let front = front(this);
    if front.closed {
        return None;
    }
    front.hand_over();
    let recording = front.recording.as_ref()?;
    recording.external_touched.store(true, Release);
    let mut inner = held(&recording.inner);
    if inner.scheduled {
        inner.waiting_for_back = true;
        inner = recording.moved.wait_while(inner, |i| i.scheduled).unwrap_or_else(|e| e.into_inner());
        inner.waiting_for_back = false;
    }
    (inner.back != 0).then_some(inner.back as This)
}

/// An argument as a word.
trait Word: Copy {
    fn word(self) -> u64;
    fn unword(w: u64) -> Self;
}
macro_rules! words {
    ($($t:ty),*) => { $(impl Word for $t {
        #[inline]
        fn word(self) -> u64 { self as u64 }
        #[inline]
        fn unword(w: u64) -> Self { w as $t }
    })* };
}
words!(u8, u32, i32, u64, This);
impl Word for f32 {
    #[inline]
    fn word(self) -> u64 {
        u64::from(self.to_bits())
    }
    #[inline]
    fn unword(w: u64) -> Self {
        f32::from_bits(w as u32)
    }
}

/// The methods whose arguments are all plain values: the one the title calls,
/// and the call made of it later.
macro_rules! plain {
    ($($op:ident $name:ident = $was:path, ($($a:ident: $t:ty),*);)*) => {
        #[allow(clippy::upper_case_acronyms, non_camel_case_types)]
        #[repr(u64)]
        enum Plain { $($op),* , END }
        $(extern "system" fn $name(this: This $(, $a: $t)*) {
            front(this).put(Plain::$op as u64, &[$(Word::word($a)),*]);
        })*
        /// Whether `op` was one of them; done on `list`.
        #[inline]
        fn run_plain(op: u64, list: This, w: &[u64]) -> bool {
            match op {
                $(n if n == Plain::$op as u64 => {
                    let mut words = w.iter();
                    $(let $a: $t = Word::unword(words.next().copied().unwrap_or(0));)*
                    let _ = words;
                    $was(list $(, $a)*);
                })*
                _ => return false,
            }
            true
        }
    };
}

plain! {
    TOPOLOGY topology = state::topology, (v: u32);
    STENCIL_REF stencil_ref = state::stencil_ref, (v: u32);
    DEPTH_BOUNDS depth_bounds = state::depth_bounds, (min: f32, max: f32);
    COMPUTE_TABLE compute_table = state::compute_table, (slot: u32, handle: u64);
    GRAPHICS_TABLE graphics_table = state::graphics_table, (slot: u32, handle: u64);
    COMPUTE_CONSTANT compute_constant = state::compute_constant, (slot: u32, value: u32, offset: u32);
    GRAPHICS_CONSTANT graphics_constant = state::graphics_constant, (slot: u32, value: u32, offset: u32);
    COMPUTE_VIEW compute_view = state::compute_view, (slot: u32, address: u64);
    GRAPHICS_VIEW graphics_view = state::graphics_view, (slot: u32, address: u64);
    SET_PIPELINE set_pipeline = super::set_pipeline, (pipeline: This);
    DRAW draw = state::draw, (vertices: u32, instances: u32, first: u32, first_instance: u32);
    DRAW_INDEXED draw_indexed = state::draw_indexed, (indices: u32, instances: u32, first: u32, base: i32, first_instance: u32);
    DISPATCH dispatch = state::dispatch, (x: u32, y: u32, z: u32);
    DISPATCH_X dispatch_x = super::dispatch_x, (x: u32, y: u32, z: u32, flags: u32);
    DISPATCH_MESH dispatch_mesh = state::dispatch_mesh, (x: u32, y: u32, z: u32);
    DISPATCH_MESH_X dispatch_mesh_x = state::dispatch_mesh_x, (x: u32, flags: u64, indirect: u64, payload: u64);
    COPY_BUFFER copy_buffer_region = super::copy_buffer_region, (dst: This, dst_offset: u64, src: This, src_offset: u64, len: u64);
    COPY_RESOURCE copy_resource = super::copy_resource, (dst: This, src: This);
    COPY_RESOURCE_X copy_resource_x = super::copy_resource_x, (dst: This, src: This, flags: u32);
    COPY_MEMORY copy_memory = super::copy_memory, (dst: u64, src: u64, len: u64, flags: u32);
    RESOLVE resolve = super::resolve, (dst: This, dst_sub: u32, src: This, src_sub: u32, format: u32);
    RESOLVE_QUERIES resolve_queries = super::resolve_queries, (heap: This, kind: u32, first: u32, count: u32, buffer: This, offset: u64);
    EXECUTE_INDIRECT execute_indirect = super::execute_indirect, (signature: This, max: u32, arguments: This, offset: u64, count: This, count_offset: u64);
    WRITE32 write32 = super::write32, (address: u64, value: u32, flush: u32, flags: u32);
    WRITE64 write64 = super::write64, (address: u64, value: u64, flush: u32, flags: u32);
    WAIT_VALUE wait_value = super::wait_value, (address: u64, comparison: u32, reference: u64);
    WAIT_VALUE64 wait_value64 = super::wait_value64, (address: u64, comparison: u32, reference: u64);
    SYNC sync = super::sync, (flags: u32, control: u32, address: u64, size: u64);
}

const fn after(n: u64) -> u64 {
    Plain::END as u64 + n
}
const RESET: u64 = after(0);
const CLOSE: u64 = after(1);
const UPLOAD: u64 = after(2);
const BARRIER: u64 = after(3);
const BARRIER_GROUPS: u64 = after(4);
const VIEWPORTS: u64 = after(5);
const SCISSORS: u64 = after(6);
const BLEND_FACTOR: u64 = after(7);
const HEAPS: u64 = after(8);
const COMPUTE_CONSTANTS: u64 = after(9);
const GRAPHICS_CONSTANTS: u64 = after(10);
const INDEX_BUFFER: u64 = after(11);
const VERTEX_BUFFERS: u64 = after(12);
const TARGETS: u64 = after(13);
const CLEAR_RTV: u64 = after(14);
const CLEAR_DSV: u64 = after(15);
const COPY_TEXTURE: u64 = after(16);

/// The bytes of `count` things at `items` (none if null).
fn bytes_of<'a, T>(items: *const T, count: usize) -> &'a [u8] {
    if items.is_null() || count == 0 {
        return &[];
    }
    // SAFETY: the title passes `count` items.
    unsafe { std::slice::from_raw_parts(items.cast(), count * size_of::<T>()) }
}

/// Where the things are in a stream (null for none).
fn at<T>(w: &[u64], from: usize, count: usize) -> *const T {
    if count == 0 || from >= w.len() { std::ptr::null() } else { w[from..].as_ptr().cast() }
}

/// [`at`] where an empty array is not null.
fn at_or<T>(w: &[u64], from: usize) -> *const T {
    // SAFETY: at most one past the end.
    unsafe { w.as_ptr().add(from.min(w.len())).cast() }
}

/// A view's record as it is now (zeros for no view), so that its slot may be
/// written again: the copy stands for the handle.
fn record(handle: u64) -> [u64; RECORD] {
    let mut words = [0u64; RECORD];
    if handle != 0 {
        // SAFETY: a descriptor slot the title passes (they are larger).
        unsafe {
            std::ptr::copy_nonoverlapping(handle as *const u8, words.as_mut_ptr().cast(), size_of::<RtvRecord>())
        };
    }
    words
}
const RECORD: usize = size_of::<RtvRecord>().div_ceil(8);

extern "system" fn list_close(this: This) -> HRESULT {
    front(this).close();
    #[cfg(windows)]
    super::set_open(this, false);
    #[cfg(windows)]
    super::set_unsent(this, true);
    S_OK
}
extern "system" fn list_reset(this: This, allocator: This, pipeline: This) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes one of our lists.
    let kind = unsafe { (*this.cast::<List>()).kind };
    front(this).begin(kind, pipeline);
    #[cfg(windows)]
    super::set_open(this, true);
    #[cfg(windows)]
    super::set_unsent(this, false);
    S_OK
}
extern "system" fn list_reset_x(this: This, allocator: This, pipeline: This, _flags: u32) -> HRESULT {
    list_reset(this, allocator, pipeline)
}
extern "system" fn allocate_upload(this: This, size: u64, alignment: u64) -> *mut u8 {
    let align = usize::try_from(alignment).unwrap_or(0).max(16);
    let Some(len) = usize::try_from(size).ok().and_then(|s| s.checked_add(align)) else {
        return std::ptr::null_mut();
    };
    if this.is_null() || !align.is_power_of_two() {
        return std::ptr::null_mut();
    }
    let front = front(this);
    if front.closed || front.recording.is_none() {
        return std::ptr::null_mut();
    }
    let Some(mut block) = Upload::new(len) else {
        return std::ptr::null_mut();
    };
    let start = block.start();
    // SAFETY: the offset is below `align`, so `size` bytes fit after it.
    let place = unsafe { start.add(start.align_offset(align)) };
    front.put(UPLOAD, &[Box::into_raw(Box::new(block)) as u64]);
    place
}
extern "system" fn barrier(this: This, count: u32, barriers: *const Barrier) -> u32 {
    if !barriers.is_null() {
        front(this).put_with(BARRIER, &[u64::from(count)], &[bytes_of(barriers, count as usize)]);
    }
    0
}
extern "system" fn barrier_groups(this: This, count: u32, _groups: *const u8) {
    front(this).put(BARRIER_GROUPS, &[u64::from(count)]);
}
extern "system" fn viewports(this: This, count: u32, items: *const D3D12_VIEWPORT) {
    let count = if items.is_null() { 0 } else { count };
    front(this).put_with(VIEWPORTS, &[u64::from(count)], &[bytes_of(items, count as usize)]);
}
extern "system" fn scissors(this: This, count: u32, items: *const RECT) {
    let count = if items.is_null() { 0 } else { count };
    front(this).put_with(SCISSORS, &[u64::from(count)], &[bytes_of(items, count as usize)]);
}
extern "system" fn blend_factor(this: This, factor: *const [f32; 4]) {
    let given = !factor.is_null();
    front(this).put_with(BLEND_FACTOR, &[u64::from(given)], &[bytes_of(factor, usize::from(given))]);
}
extern "system" fn heaps(this: This, count: u32, items: *const This) {
    let count = if items.is_null() { 0 } else { count };
    front(this).put_with(HEAPS, &[u64::from(count)], &[bytes_of(items, count as usize)]);
}
fn constants(this: This, op: u64, slot: u32, count: u32, values: *const u32, offset: u32) {
    let count = if values.is_null() { 0 } else { count };
    front(this).put_with(
        op,
        &[u64::from(slot) | u64::from(offset) << 32, u64::from(count)],
        &[bytes_of(values, count as usize)],
    );
}
extern "system" fn compute_constants(this: This, slot: u32, count: u32, values: *const u32, offset: u32) {
    constants(this, COMPUTE_CONSTANTS, slot, count, values, offset);
}
extern "system" fn graphics_constants(this: This, slot: u32, count: u32, values: *const u32, offset: u32) {
    constants(this, GRAPHICS_CONSTANTS, slot, count, values, offset);
}
extern "system" fn index_buffer(this: This, view: *const IndexView) {
    let given = !view.is_null();
    let front = front(this);
    front.put_with(INDEX_BUFFER, &[u64::from(given)], &[bytes_of(view, usize::from(given))]);
    if given && crate::submit_take::on() {
        front.geometry_views(view.cast(), 1);
    }
}
extern "system" fn vertex_buffers(this: This, start: u32, count: u32, views: *const VertexView) {
    let given = !views.is_null();
    let front = front(this);
    front.put_with(
        VERTEX_BUFFERS,
        &[u64::from(start) | u64::from(count) << 32, u64::from(given)],
        &[bytes_of(views, count as usize)],
    );
    if given && crate::submit_take::on() {
        front.geometry_views(views.cast(), count as usize);
    }
}

/// `VICTORY_SUBMIT_TAKE`: the vertex and index views of `recordings`, for
/// the submission of them (`None`: one had too many to keep).
pub(crate) fn geometry_of(recordings: &[Arc<Recording>]) -> Option<Vec<(u64, u64)>> {
    let mut all = Vec::new();
    for r in recordings {
        all.extend_from_slice(r.geometry.lock().unwrap_or_else(|e| e.into_inner()).as_ref()?);
    }
    Some(all)
}
extern "system" fn targets(this: This, count: u32, handles: *const u64, one_range: i32, depth: *const u64) {
    let count = if handles.is_null() { 0 } else { (count as usize).min(8) };
    // SAFETY: the title passes a handle or null.
    let depth = unsafe { depth.as_ref() }.copied().unwrap_or(0);
    let mut records = [0u64; RECORD * 9];
    let mut present = 0u64;
    for i in 0..count {
        // SAFETY: the title passes `count` handles, or the first of a range
        // of views of 128 bytes.
        let handle = unsafe { if one_range != 0 { *handles + 128 * i as u64 } else { *handles.add(i) } };
        present |= u64::from(handle != 0) << i;
        records[i * RECORD..(i + 1) * RECORD].copy_from_slice(&record(handle));
    }
    records[count * RECORD..(count + 1) * RECORD].copy_from_slice(&record(depth));
    let records = &records[..(count + 1) * RECORD];
    front(this).put_with(
        TARGETS,
        &[count as u64, present, u64::from(depth != 0)],
        &[bytes_of(records.as_ptr(), records.len())],
    );
}
extern "system" fn clear_rtv(this: This, handle: u64, color: *const [f32; 4], count: u32, rects: *const Rect) {
    if handle == 0 || color.is_null() {
        return;
    }
    let count = if rects.is_null() { 0 } else { count };
    let view = record(handle);
    front(this).put_with(
        CLEAR_RTV,
        &[u64::from(count)],
        &[bytes_of(view.as_ptr(), RECORD), bytes_of(color, 1), bytes_of(rects, count as usize)],
    );
}
extern "system" fn clear_dsv(
    this: This,
    handle: u64,
    flags: u32,
    depth: f32,
    stencil: u8,
    count: u32,
    rects: *const Rect,
) {
    if handle == 0 {
        return;
    }
    let count = if rects.is_null() { 0 } else { count };
    let view = record(handle);
    front(this).put_with(
        CLEAR_DSV,
        &[u64::from(count), u64::from(flags) | u64::from(stencil) << 32, Word::word(depth)],
        &[bytes_of(view.as_ptr(), RECORD), bytes_of(rects, count as usize)],
    );
}
extern "system" fn copy_texture_region(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
) {
    if dst.is_null() || src.is_null() {
        return;
    }
    let boxed = !source_box.is_null();
    front(this).put_with(
        COPY_TEXTURE,
        &[u64::from(x) | u64::from(y) << 32, u64::from(z) | u64::from(boxed) << 32],
        &[bytes_of(dst, 1), bytes_of(src, 1), bytes_of(source_box, usize::from(boxed))],
    );
}
#[allow(clippy::too_many_arguments)] // the method's own arguments
extern "system" fn copy_texture_region_x(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
    _flags: u32,
) {
    copy_texture_region(this, dst, x, y, z, src, source_box);
}

/// Makes the calls of a stream on `list`: how many, and whether the last one
/// closed it. Once `left` says so only what must not be lost is done.
fn translate(list: This, stream: &[u64], left: impl Fn() -> bool) -> (u64, bool) {
    let (mut i, mut calls, mut closed) = (0, 0, false);
    let mut skip = left();
    while i < stream.len() {
        let (op, len) = (stream[i] & 0xffff, (stream[i] >> 16) as usize);
        let w = &stream[i + 1..i + 1 + len];
        i += 1 + len;
        calls += 1;
        if calls % 64 == 0 {
            skip = left();
        }
        if op == UPLOAD {
            // SAFETY: made by `allocate_upload`, named once.
            let block = *unsafe { Box::from_raw(w[0] as *mut Upload) };
            // SAFETY: a list of ours.
            let uploads = unsafe { &(*list.cast::<List>()).uploads };
            held(uploads).push(block);
            continue;
        }
        if skip && op != CLOSE && op != RESET {
            continue;
        }
        if run_plain(op, list, w) {
            continue;
        }
        let n = w.first().map_or(0, |&n| n as usize);
        match op {
            RESET => {
                // (Only whether there is an allocator is looked at.)
                let allocator: This = std::ptr::NonNull::<u64>::dangling().as_ptr().cast_const().cast();
                super::reset(list, allocator, w[0] as This);
                #[cfg(windows)]
                super::not_counted(list);
            }
            CLOSE => {
                super::close_list(list);
                closed = true;
            }
            BARRIER => {
                super::barrier(list, n as u32, at_or(w, 1));
            }
            BARRIER_GROUPS => super::barrier_groups(list, n as u32, std::ptr::null()),
            VIEWPORTS => state::viewports(list, n as u32, at(w, 1, n)),
            SCISSORS => state::scissors(list, n as u32, at(w, 1, n)),
            BLEND_FACTOR => state::blend_factor(list, at(w, 1, n)),
            HEAPS => state::heaps(list, n as u32, at(w, 1, n)),
            COMPUTE_CONSTANTS => {
                state::compute_constants(list, w[0] as u32, w[1] as u32, at(w, 2, w[1] as usize), (w[0] >> 32) as u32)
            }
            GRAPHICS_CONSTANTS => {
                state::graphics_constants(list, w[0] as u32, w[1] as u32, at(w, 2, w[1] as usize), (w[0] >> 32) as u32)
            }
            INDEX_BUFFER => state::index_buffer(list, at(w, 1, n)),
            VERTEX_BUFFERS => {
                let views = if w[1] != 0 { at_or(w, 2) } else { std::ptr::null() };
                state::vertex_buffers(list, w[0] as u32, (w[0] >> 32) as u32, views);
            }
            TARGETS => {
                let mut handles = [0u64; 8];
                let place = |k: usize| w[3 + k * RECORD..].as_ptr() as u64;
                for (k, h) in handles.iter_mut().enumerate().take(n) {
                    if w[1] >> k & 1 != 0 {
                        *h = place(k);
                    }
                }
                let depth = if w[2] != 0 { place(n) } else { 0 };
                state::targets(list, n as u32, handles.as_ptr(), 0, &depth);
            }
            CLEAR_RTV => {
                super::clear_rtv(
                    list,
                    w[1..].as_ptr() as u64,
                    at_or(w, 1 + RECORD),
                    n as u32,
                    at(w, 1 + RECORD + 2, n),
                );
            }
            CLEAR_DSV => {
                super::clear_dsv(
                    list,
                    w[3..].as_ptr() as u64,
                    w[1] as u32,
                    Word::unword(w[2]),
                    (w[1] >> 32) as u8,
                    n as u32,
                    at(w, 3 + RECORD, n),
                );
            }
            COPY_TEXTURE => {
                let step = size_of::<CopyLocation>().div_ceil(8);
                let boxed = (w[1] >> 32) as usize;
                super::copy_texture_region(
                    list,
                    at_or(w, 2),
                    w[0] as u32,
                    (w[0] >> 32) as u32,
                    w[1] as u32,
                    at_or(w, 2 + step),
                    at(w, 2 + 2 * step, boxed),
                );
            }
            _ => {}
        }
    }
    (calls, closed)
}

/// Failure modes when rematerializing an idle-evicted [`CompactRecording`] (F-05).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum RematerializeError {
    /// A guest COM object referenced by the compact stream was released by the
    /// title after capture (`object::release_with` invalidated the watcher).
    Invalidated,
    /// Host GPU device is unavailable.
    NoHost,
    /// Host command list allocation (`fresh_list()`) failed even after recovery.
    HostListAllocFailed,
    /// Compact stream is empty or malformed (missing leading `RESET` or trailing `CLOSE`).
    EmptyOrInvalidStream,
}

impl std::fmt::Display for RematerializeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Invalidated => write!(f, "referenced guest COM object was released"),
            Self::NoHost => write!(f, "host D3D12 device is unavailable"),
            Self::HostListAllocFailed => write!(f, "host command list allocation failed"),
            Self::EmptyOrInvalidStream => write!(f, "compact stream missing RESET/CLOSE framing"),
        }
    }
}

/// Non-owning watcher registry mapping live guest COM object addresses to weak
/// [`CompactRecording`] observers.
///
/// Never calls `object::add_ref_alive` and never alters guest COM refcounts or
/// address-table retirement (F-04). When a guest object's refcount reaches 0 in
/// `object::release_with`, [`on_guest_object_released`] marks watching compact
/// recordings invalidated BEFORE unregistration or free.
static COMPACT_WATCHERS: OnceLock<
    std::sync::RwLock<std::collections::HashMap<usize, Vec<std::sync::Weak<CompactRecording>>>>,
> = OnceLock::new();

fn compact_watchers() -> &'static std::sync::RwLock<
    std::collections::HashMap<usize, Vec<std::sync::Weak<CompactRecording>>>,
> {
    COMPACT_WATCHERS.get_or_init(|| std::sync::RwLock::new(std::collections::HashMap::new()))
}

/// Notifies all compact recordings watching `address` that the guest COM object
/// has reached refcount 0 (called from `object::release_with` BEFORE
/// unregistration or drop — never delays guest `Release() == 0` or
/// `shadow::unregister`, F-04).
pub(crate) fn on_guest_object_released(address: usize) {
    let Some(table) = COMPACT_WATCHERS.get() else {
        return;
    };
    let watchers = {
        let mut map = table.write().unwrap_or_else(|e| e.into_inner());
        map.remove(&address)
    };
    if let Some(watchers) = watchers {
        for weak in watchers {
            if let Some(compact) = weak.upgrade() {
                // SeqCst pairs with `RematerializeBarrier` (`OLDEST`/`ACTIVE_BARRIERS`
                // SeqCst) and `is_invalidated()` (SeqCst) for formal SC-DRF Dekker
                // synchronization (R3-3).
                compact.invalidated.store(true, SeqCst);
            }
        }
    }
}

/// Compact persistent representation of a closed thin recording retained under
/// `VICTORY_PREBUILD_V2=1` so idle closed command lists can release their heavy
/// D3D12 host materialization (`HostList`, `RootSlots`, `RecordingDescriptors`,
/// `Deferred` shadows, shared allocator `Use`) and safely rematerialize on
/// demand if executed again.
///
/// Guest COM lifetime separation (F-04):
/// * Holds **zero** guest COM `AddRef`s (`Object::refs` is never inflated, so
///   guest `Release()` returns `0` and unregisters from `shadow::BUFFERS` /
///   `resource::TEXTURES` immediately).
/// * Watches every referenced guest COM address via [`COMPACT_WATCHERS`]; if
///   any watched object is released by the guest, `invalidated` flips to `true`
///   immediately, preventing idle eviction of a live `Materialized` payload and
///   preventing UAF rematerialization against freed pointers.
pub(super) struct CompactRecording {
    kind: u32,
    /// Flattened thin command stream with `UPLOAD` opcodes omitted (because
    /// `SubmittedRecording` retains guest `Upload` arenas persistently).
    words: Arc<[u64]>,
    /// Deduplicated guest COM object addresses watched via [`COMPACT_WATCHERS`].
    watched_objects: Box<[usize]>,
    /// Set to `true` by [`on_guest_object_released`] the instant any watched
    /// guest COM object reaches refcount 0.
    invalidated: AtomicBool,
}

// SAFETY: `words` and `watched_objects` are immutable; `invalidated` is atomic.
unsafe impl Send for CompactRecording {}
unsafe impl Sync for CompactRecording {}

impl Drop for CompactRecording {
    fn drop(&mut self) {
        if self.watched_objects.is_empty() {
            return;
        }
        let Some(table) = COMPACT_WATCHERS.get() else {
            return;
        };
        let mut map = table.write().unwrap_or_else(|e| e.into_inner());
        for &addr in &self.watched_objects {
            let empty = if let Some(list) = map.get_mut(&addr) {
                list.retain(|w| w.strong_count() > 0);
                list.is_empty()
            } else {
                false
            };
            if empty {
                map.remove(&addr);
            }
        }
    }
}

/// RAII barrier inserting a synthetic `UNTRANSLATED` token and incrementing
/// [`ACTIVE_BARRIERS`] for the duration of [`CompactRecording::build`] and
/// [`CompactRecording::rematerialize`] so concurrent guest `Release()` ALWAYS
/// defers `drop_boxed::<T>` until all raw COM accesses exit — even if
/// `VICTORY_AB` toggles `VICTORY_RETIRE_BY_OWNER=0` (N-01, R3-3).
struct RematerializeBarrier(u64);

impl RematerializeBarrier {
    fn acquire() -> Self {
        let mut untranslated = held(&UNTRANSLATED);
        let number = BEGUN.fetch_add(1, SeqCst) + 1;
        untranslated.insert(number, (crate::host::now_us(), std::sync::Weak::new()));
        OLDEST.store(
            untranslated.first_key_value().map_or(u64::MAX, |(&n, _)| n),
            SeqCst,
        );
        // Publish `ACTIVE_BARRIERS` strictly AFTER `BEGUN` and `OLDEST` (SeqCst)
        // so any `object::release_with` observing `rematerialize_barrier_active()`
        // is guaranteed to see `OLDEST <= number` and `BEGUN >= number` (R3-3).
        ACTIVE_BARRIERS.fetch_add(1, SeqCst);
        Self(number)
    }
}

impl Drop for RematerializeBarrier {
    fn drop(&mut self) {
        // Decrement `ACTIVE_BARRIERS` strictly AFTER `translated(self.0)` so no
        // concurrent `release_with` can observe `ACTIVE_BARRIERS == 0` while
        // `self.0` is still protecting live accesses (R3-3).
        translated(self.0);
        ACTIVE_BARRIERS.fetch_sub(1, SeqCst);
    }
}

#[cfg(test)]
thread_local! {
    /// Deterministic test hook invoked inside [`CompactRecording::rematerialize`]
    /// right after the leading `RESET` executes and while `RematerializeBarrier`
    /// is held, allowing tests to fire concurrent guest `Release()` mid-flight.
    static TEST_MID_REMAT_HOOK: std::cell::RefCell<Option<Box<dyn FnOnce()>>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
pub(super) fn set_test_mid_remat_hook(hook: impl FnOnce() + 'static) {
    TEST_MID_REMAT_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

/// Returns `true` if thin opcode `op` consumes the currently bound pipeline
/// state (so any pending `RESET` initial PSO or `SET_PIPELINE` must be retained).
#[inline]
fn op_uses_pipeline(op: u64) -> bool {
    op == Plain::DRAW as u64
        || op == Plain::DRAW_INDEXED as u64
        || op == Plain::DISPATCH as u64
        || op == Plain::DISPATCH_X as u64
        || op == Plain::DISPATCH_MESH as u64
        || op == Plain::DISPATCH_MESH_X as u64
        || op == Plain::EXECUTE_INDIRECT as u64
}

impl CompactRecording {
    /// Captures a compact persistent stream from `chunks` while all referenced
    /// title objects are still protected by `thin::UNTRANSLATED` and an active
    /// [`RematerializeBarrier`] (F-04, R3-3).
    ///
    /// Returns `None` if `retire_by_owner` is disabled, `chunks` lacks valid
    /// `RESET`..`CLOSE` framing, any descriptor record points to an invalid
    /// resource, or any referenced guest COM object has already reached refcount 0.
    pub(super) fn build(kind: u32, chunks: &[Vec<u64>]) -> Option<Arc<Self>> {
        // Without `VICTORY_RETIRE_BY_OWNER`, guest objects may be freed before
        // async translation finishes (F-04).
        if !crate::host::retire_by_owner() {
            return None;
        }
        // Hold an unconditional `RematerializeBarrier` across the entire build
        // pass (`is_live_resource` -> `COMPACT_WATCHERS` -> `object::references`)
        // so concurrent guest `Release()` defers freeing any observed live
        // resource even if `VICTORY_AB` flips `VICTORY_RETIRE_BY_OWNER=0` (R3-3).
        let _barrier = RematerializeBarrier::acquire();
        let total_words: usize = chunks.iter().map(Vec::len).sum();
        if total_words == 0 {
            return None;
        }
        let mut object_ptrs = std::collections::HashSet::new();
        let mut flat = Vec::with_capacity(total_words);
        let mut first_op: Option<u64> = None;
        let mut last_op: Option<u64> = None;
        // Track a pending `RESET` initial PSO or `SET_PIPELINE` PSO that has
        // not yet been consumed by a draw/dispatch/execute_indirect: if
        // overwritten by a subsequent `SET_PIPELINE` (or unused before `CLOSE`),
        // zero/replace it so releasing a dead transient PSO never invalidates
        // this compact recording (N-01).
        let mut pending_pso: Option<(usize, usize, bool)> = None; // (word_idx, pso_addr, is_reset)
        for chunk in chunks {
            let mut i = 0;
            while i < chunk.len() {
                let header = chunk[i];
                let (op, len) = (header & 0xffff, (header >> 16) as usize);
                if i + 1 + len > chunk.len() {
                    return None;
                }
                let w = &chunk[i + 1..i + 1 + len];
                i += 1 + len;
                // `UPLOAD` hands a `Box<Upload>` pointer to `List::uploads` once
                // during the first translation; `SubmittedRecording` keeps those
                // `Upload` arenas persistently, so never replay `UPLOAD`.
                if op == UPLOAD {
                    continue;
                }
                if first_op.is_none() {
                    first_op = Some(op);
                }
                last_op = Some(op);
                if op == RESET {
                    if w.is_empty() {
                        return None;
                    }
                    let pso_word_idx = flat.len() + 1;
                    flat.push(header);
                    flat.extend_from_slice(w);
                    if let Some(&pso) = w.first()
                        && pso != 0
                    {
                        pending_pso = Some((pso_word_idx, pso as usize, true));
                    }
                    continue;
                }
                if op == Plain::SET_PIPELINE as u64 {
                    if w.is_empty() {
                        return None;
                    }
                    let new_pso = w[0] as usize;
                    if let Some((prev_idx, _, is_reset)) = pending_pso.take() {
                        if is_reset {
                            // Overwritten dead initial PSO in `RESET`: zero it in place.
                            flat[prev_idx] = 0;
                        } else {
                            // Overwritten dead `SET_PIPELINE`: replace in place.
                            flat[prev_idx] = new_pso as u64;
                            if new_pso != 0 {
                                pending_pso = Some((prev_idx, new_pso, false));
                            }
                            continue;
                        }
                    }
                    let pso_word_idx = flat.len() + 1;
                    flat.push(header);
                    flat.extend_from_slice(w);
                    if new_pso != 0 {
                        pending_pso = Some((pso_word_idx, new_pso, false));
                    }
                    continue;
                }
                if op_uses_pipeline(op)
                    && let Some((_, pso_addr, _)) = pending_pso.take()
                {
                    object_ptrs.insert(pso_addr);
                }
                if !collect_op_objects(op, w, &mut object_ptrs) {
                    return None;
                }
                flat.push(header);
                flat.extend_from_slice(w);
            }
        }
        // Any trailing PSO never consumed by a draw/dispatch/indirect is dead.
        if let Some((prev_idx, _, _)) = pending_pso.take() {
            flat[prev_idx] = 0;
        }
        // Validate `RESET`..`CLOSE` framing (F-05).
        if first_op != Some(RESET) || last_op != Some(CLOSE) {
            return None;
        }
        let mut watched: Vec<usize> = object_ptrs.into_iter().collect();
        watched.sort_unstable();
        let compact = Arc::new(Self {
            kind,
            words: flat.into(),
            watched_objects: watched.into_boxed_slice(),
            invalidated: AtomicBool::new(false),
        });
        // Two-step Dekker-ordered watch registration (F-04):
        // 1. Register `Weak<CompactRecording>` in `COMPACT_WATCHERS` FIRST.
        if !compact.watched_objects.is_empty() {
            let mut map = compact_watchers().write().unwrap_or_else(|e| e.into_inner());
            for &addr in &compact.watched_objects {
                map.entry(addr).or_default().push(Arc::downgrade(&compact));
            }
        }
        // 2. Verify every watched guest COM object still has `refs > 0` AFTER
        //    registration. Because `RematerializeBarrier` protects objects
        //    during this call, dereferencing `object::references` is sound; if
        //    any object already hit 0 (or raced with `release_with` before
        //    registration), abort and leave the recording pinned.
        for &addr in &compact.watched_objects {
            if compact.invalidated.load(SeqCst) || crate::object::references(addr as This) == 0 {
                crate::prebuild_v2::note_pinned_released_object();
                return None;
            }
        }
        crate::prebuild_v2::note_compact_retained();
        Some(compact)
    }

    /// Returns `true` if any guest COM object referenced by this compact stream
    /// has been released since capture (F-04, R3-3).
    #[inline]
    pub(super) fn is_invalidated(&self) -> bool {
        self.invalidated.load(SeqCst)
    }

    /// Replays this compact command stream onto a fresh pooled `HostList` and
    /// `draw::State`, protected by an `UNTRANSLATED` [`RematerializeBarrier`]
    /// so concurrent guest `Release()` defers freeing watched COM objects until
    /// `translate()` exits, and re-validates `is_invalidated()` post-translate
    /// before returning (F-04, F-05, N-01).
    pub(super) fn rematerialize(&self) -> Result<(Vec<Part>, crate::draw::State), RematerializeError> {
        // Acquire UNTRANSLATED barrier FIRST (SeqCst) before checking
        // `is_invalidated()` so any concurrent `object::release_with` either
        // already set `invalidated = true` or defers `drop_boxed::<T>` until
        // `_barrier` drops on exit (N-01).
        let _barrier = RematerializeBarrier::acquire();
        if self.is_invalidated() {
            return Err(RematerializeError::Invalidated);
        }
        if self.words.is_empty() {
            return Err(RematerializeError::EmptyOrInvalidStream);
        }
        let first_hdr = self.words[0];
        let first_op = first_hdr & 0xffff;
        let first_len = (first_hdr >> 16) as usize;
        if first_op != RESET || 1 + first_len > self.words.len() {
            return Err(RematerializeError::EmptyOrInvalidStream);
        }
        let mut temp = super::boxed_for_rematerialize(self.kind)?;
        let temp_this: This = std::ptr::from_mut(temp.as_mut()).cast_const().cast();
        // Execute leading RESET first and verify `fresh_list()` succeeded
        // BEFORE translating any commands so allocation failure never silently
        // no-ops the recording (F-05).
        let split = 1 + first_len;
        let (_, closed_first) = translate(temp_this, &self.words[..split], || self.is_invalidated());
        if temp.host.is_none() {
            return Err(RematerializeError::HostListAllocFailed);
        }
        #[cfg(test)]
        if let Some(hook) = TEST_MID_REMAT_HOOK.with(|slot| slot.borrow_mut().take()) {
            hook();
        }
        let (_, closed_rest) = if !closed_first && split < self.words.len() {
            translate(temp_this, &self.words[split..], || self.is_invalidated())
        } else {
            (0, closed_first)
        };
        if self.is_invalidated() {
            return Err(RematerializeError::Invalidated);
        }
        if !closed_rest {
            super::close_list(temp_this);
        }
        let extracted = super::extract_materialized(&mut temp)
            .ok_or(RematerializeError::HostListAllocFailed)?;
        // Final post-extract check before returning to prevent publishing a
        // translation whose guest resource unregistered mid-flight via
        // `released_waiting()` (N-01).
        if self.is_invalidated() {
            return Err(RematerializeError::Invalidated);
        }
        crate::prebuild_v2::note_rematerialized();
        Ok(extracted)
    }

    /// Compact word count retained for this recording (used by adaptive eviction
    /// victim scoring, F-10).
    #[inline]
    pub(super) fn word_count(&self) -> usize {
        self.words.len()
    }

    /// Test-only helper constructing a minimal closed compact recording (`RESET` + `CLOSE`).
    #[cfg(test)]
    pub(super) fn test_empty_compact(kind: u32) -> Arc<Self> {
        Arc::new(Self {
            kind,
            words: vec![RESET | (1u64 << 16), 0, CLOSE].into(),
            watched_objects: Box::new([]),
            invalidated: AtomicBool::new(false),
        })
    }

    /// Test-only helper constructing a malformed compact recording lacking `RESET` (F-05).
    #[cfg(test)]
    pub(super) fn test_malformed_compact(kind: u32) -> Arc<Self> {
        Arc::new(Self {
            kind,
            words: vec![CLOSE].into(),
            watched_objects: Box::new([]),
            invalidated: AtomicBool::new(false),
        })
    }

    /// Test-only helper exercising the real [`CompactRecording::build`] path
    /// over a `RESET` + `COPY_BUFFER(dst, 0, src, 0, 64)` + `CLOSE` stream (F-04).
    #[cfg(test)]
    pub(super) fn test_build_copy_buffer_compact(dst: This, src: This) -> Option<Arc<Self>> {
        let stream = vec![
            RESET | (1u64 << 16),
            0,
            (Plain::COPY_BUFFER as u64) | (5u64 << 16),
            dst as u64,
            0,
            src as u64,
            0,
            64,
            CLOSE,
        ];
        Self::build(0, &[stream])
    }

    /// Test-only helper verifying [`CompactRecording::build`] rejects malformed
    /// streams (missing `RESET`, OOB `BARRIER` count, invalid `Barrier::kind > 2`,
    /// and bogus `RtvRecord` pointers) without UB/UAF (F-04, F-05).
    #[cfg(test)]
    pub(super) fn test_rejects_malformed_streams() {
        // Missing leading RESET
        assert!(Self::build(0, &[vec![CLOSE]]).is_none());
        // Missing trailing CLOSE
        assert!(Self::build(0, &[vec![RESET | (1u64 << 16), 0]]).is_none());
        // OOB BARRIER count (`n = 10` but only 2 payload words)
        let oob_barrier = vec![
            RESET | (1u64 << 16),
            0,
            BARRIER | (2u64 << 16),
            10,
            0,
            CLOSE,
        ];
        assert!(Self::build(0, &[oob_barrier]).is_none());
        // Invalid Barrier::kind == 99 (> 2)
        let b = Barrier {
            kind: 99,
            flags: 0,
            first: std::ptr::null(),
            second: 0,
            last: 0,
        };
        let mut bad_kind = vec![
            RESET | (1u64 << 16),
            0,
            BARRIER | (((1 + size_of::<Barrier>().div_ceil(8)) as u64) << 16),
            1,
        ];
        let bw = size_of::<Barrier>().div_ceil(8);
        let at = bad_kind.len();
        bad_kind.resize(at + bw, 0);
        // SAFETY: copying POD `Barrier` bytes into freshly sized word buffer.
        unsafe {
            std::ptr::copy_nonoverlapping(
                std::ptr::from_ref(&b).cast::<u8>(),
                bad_kind.as_mut_ptr().add(at).cast::<u8>(),
                size_of::<Barrier>(),
            );
        }
        bad_kind.push(CLOSE);
        assert!(Self::build(0, &[bad_kind]).is_none());
    }
}

/// Collects every non-null title COM `This` pointer referenced by opcode `op`.
///
/// Returns `false` if an opcode has malformed bounds or a copied `RtvRecord` /
/// `DsvRecord` contains a stale non-resource handle (aborting compact capture
/// cleanly without dereferencing invalid pointers — F-04).
fn collect_op_objects(op: u64, w: &[u64], out: &mut std::collections::HashSet<usize>) -> bool {
    let mut note = |ptr: u64| {
        if ptr != 0 {
            out.insert(ptr as usize);
        }
    };
    let n = w.first().map_or(0, |&v| v as usize);
    match op {
        RESET => {
            if let Some(&pipeline) = w.first() {
                note(pipeline);
            }
        }
        x if x == Plain::SET_PIPELINE as u64 => {
            if let Some(&pipeline) = w.first() {
                note(pipeline);
            }
        }
        x if x == Plain::COPY_BUFFER as u64 => {
            if w.len() >= 3 {
                note(w[0]);
                note(w[2]);
            }
        }
        x if x == Plain::COPY_RESOURCE as u64 || x == Plain::COPY_RESOURCE_X as u64 => {
            if w.len() >= 2 {
                note(w[0]);
                note(w[1]);
            }
        }
        x if x == Plain::RESOLVE as u64 => {
            if w.len() >= 3 {
                note(w[0]);
                note(w[2]);
            }
        }
        x if x == Plain::RESOLVE_QUERIES as u64 => {
            if w.len() >= 5 {
                note(w[0]);
                note(w[4]);
            }
        }
        x if x == Plain::EXECUTE_INDIRECT as u64 => {
            if w.len() >= 5 {
                note(w[0]);
                note(w[2]);
                note(w[4]);
            }
        }
        HEAPS => {
            if 1usize.checked_add(n).is_none_or(|need| need > w.len()) {
                return false;
            }
            for &heap in w.iter().skip(1).take(n) {
                note(heap);
            }
        }
        BARRIER => {
            let barrier_words = size_of::<Barrier>().div_ceil(8);
            let Some(need) = n.checked_mul(barrier_words).and_then(|m| m.checked_add(1)) else {
                return false;
            };
            if need > w.len() {
                return false;
            }
            let ptr = at_or::<Barrier>(w, 1);
            if n > 0 && !ptr.is_null() {
                // SAFETY: `1 + n * barrier_words <= w.len()` verified above.
                let barriers = unsafe { std::slice::from_raw_parts(ptr, n) };
                for b in barriers {
                    // Only D3D12 transition (0), aliasing (1), and UAV (2)
                    // barriers store resource pointers in `first`/`second` (F-04).
                    if b.kind > 2 {
                        return false;
                    }
                    note(b.first as u64);
                    if b.kind == 1 {
                        note(b.second);
                    }
                }
            }
        }
        TARGETS => {
            if w.len() >= 3 {
                let present = w[1];
                let has_depth = w[2] != 0;
                for k in 0..n {
                    if (present >> k) & 1 != 0 {
                        let start = 3 + k * RECORD;
                        if start + RECORD <= w.len()
                            && let Some(rec) = crate::descriptor::rtv_record(w[start..].as_ptr() as u64)
                            && !rec.resource.is_null()
                        {
                            if !crate::resource::is_live_resource(rec.resource) {
                                return false;
                            }
                            note(rec.resource as u64);
                        }
                    }
                }
                if has_depth {
                    let start = 3 + n * RECORD;
                    if start + RECORD <= w.len()
                        && let Some(rec) = crate::descriptor::dsv_record(w[start..].as_ptr() as u64)
                        && !rec.resource.is_null()
                    {
                        if !crate::resource::is_live_resource(rec.resource) {
                            return false;
                        }
                        note(rec.resource as u64);
                    }
                }
            }
        }
        CLEAR_RTV => {
            if w.len() > RECORD
                && let Some(rec) = crate::descriptor::rtv_record(w[1..].as_ptr() as u64)
                && !rec.resource.is_null()
            {
                if !crate::resource::is_live_resource(rec.resource) {
                    return false;
                }
                note(rec.resource as u64);
            }
        }
        CLEAR_DSV => {
            if 3 + RECORD <= w.len()
                && let Some(rec) = crate::descriptor::dsv_record(w[3..].as_ptr() as u64)
                && !rec.resource.is_null()
            {
                if !crate::resource::is_live_resource(rec.resource) {
                    return false;
                }
                note(rec.resource as u64);
            }
        }
        COPY_TEXTURE => {
            let step = size_of::<CopyLocation>().div_ceil(8);
            if 2 + 2 * step <= w.len() {
                // SAFETY: `COPY_TEXTURE` wrote `dst` and `src` `CopyLocation` structs.
                let dst = unsafe { &*at_or::<CopyLocation>(w, 2) };
                let src = unsafe { &*at_or::<CopyLocation>(w, 2 + step) };
                note(dst.resource as u64);
                note(src.resource as u64);
            }
        }
        _ => {}
    }
    true
}

/// The table of a list whose calls are written down: that of the others with
/// the methods that record replaced (slots as in [`super::METHODS`]).
pub(super) const fn table(newer: bool) -> [*const (); 160] {
    let mut f = super::list_table(newer);
    let mut i = 0;
    while i < MINE.len() {
        let (slot, method) = MINE[i];
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    if newer {
        f[146] = barrier_groups as *const ();
        f[148] = allocate_upload as *const ();
    }
    f
}

const MINE: [(usize, *const ()); 50] = [
    (9, list_close as *const ()),
    (10, list_reset as *const ()),
    (12, draw as *const ()),
    (13, draw_indexed as *const ()),
    (14, dispatch as *const ()),
    (15, copy_buffer_region as *const ()),
    (16, copy_texture_region as *const ()),
    (17, copy_resource as *const ()),
    (19, resolve as *const ()),
    (20, topology as *const ()),
    (21, viewports as *const ()),
    (22, scissors as *const ()),
    (23, blend_factor as *const ()),
    (24, stencil_ref as *const ()),
    (25, set_pipeline as *const ()),
    (26, barrier as *const ()),
    (30, resolve_queries as *const ()),
    (32, heaps as *const ()),
    (35, compute_table as *const ()),
    (36, graphics_table as *const ()),
    (37, compute_constant as *const ()),
    (38, graphics_constant as *const ()),
    (39, compute_constants as *const ()),
    (40, graphics_constants as *const ()),
    (41, compute_view as *const ()),
    (42, graphics_view as *const ()),
    (43, compute_view as *const ()),
    (44, graphics_view as *const ()),
    (45, compute_view as *const ()),
    (46, graphics_view as *const ()),
    (47, index_buffer as *const ()),
    (48, vertex_buffers as *const ()),
    (50, targets as *const ()),
    (51, clear_dsv as *const ()),
    (52, clear_rtv as *const ()),
    (59, execute_indirect as *const ()),
    (60, copy_memory as *const ()),
    (68, depth_bounds as *const ()),
    (69, write32 as *const ()),
    (70, write64 as *const ()),
    (71, wait_value as *const ()),
    (72, wait_value64 as *const ()),
    (78, dispatch_x as *const ()),
    (83, copy_texture_region_x as *const ()),
    (84, copy_resource_x as *const ()),
    (98, dispatch_mesh_x as *const ()),
    (127, dispatch_mesh as *const ()),
    (129, sync as *const ()),
    (130, sync as *const ()),
    (137, list_reset_x as *const ()),
];

#[cfg(test)]
mod tests {
    use super::*;

    /// With thin lists the start says when the owner rule is off: for the
    /// whole run, or in the off phases of an A/B run, whatever the
    /// variable says then; and nothing when it is on throughout.
    #[test]
    fn the_start_says_when_the_owner_rule_is_off() {
        assert_eq!(owner_rule_off(false, false), None);
        assert!(owner_rule_off(false, true).is_some_and(|s| s.contains("whole run")));
        assert!(owner_rule_off(true, false).is_some_and(|s| s.contains("VICTORY_AB")));
        assert!(owner_rule_off(true, true).is_some_and(|s| s.contains("VICTORY_AB")));
    }

    /// Every method of the tables that records is written down too: what is
    /// left in both tables alike records nothing.
    #[test]
    fn every_recording_method_is_written_down() {
        const NOTHING: [usize; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 28, 29, 33, 34, 73, 99, 124];
        let mine: Vec<usize> = MINE.iter().map(|m| m.0).collect();
        for (slot, _) in METHODS.iter().chain(MORE_METHODS.iter()) {
            assert!(mine.contains(slot) != NOTHING.contains(slot), "slot {slot}");
        }
        for &slot in &mine {
            assert!(
                METHODS.iter().chain(MORE_METHODS.iter()).any(|m| m.0 == slot),
                "slot {slot} is written down and not there"
            );
        }
    }

    /// Arguments come out of a stream as they went in.
    #[test]
    fn a_stream_gives_back_what_was_written() {
        let mut f = Front::default();
        f.recording = Some(Arc::new(Recording::new(0)));
        f.put(Plain::DRAW_INDEXED as u64, &[3, 1, 0, Word::word(-7i32), 5]);
        let viewport = [1.0f32, 2.0, 3.0, 4.0, 0.0, 1.0];
        f.put_with(VIEWPORTS, &[1], &[bytes_of(viewport.as_ptr(), 6)]);
        f.put_with(COMPUTE_CONSTANTS, &[4 | 2 << 32, 3], &[bytes_of([7u32, 8, 9].as_ptr(), 3)]);
        let s = std::mem::take(&mut f.words);
        assert_eq!((s[0] & 0xffff, s[0] >> 16), (Plain::DRAW_INDEXED as u64, 5));
        assert_eq!(<i32 as Word>::unword(s[4]), -7);
        let w = &s[6..];
        assert_eq!((w[0] & 0xffff, w[0] >> 16, w[1]), (VIEWPORTS, 4, 1));
        // SAFETY: what was written just now.
        assert_eq!(unsafe { *at::<[f32; 6]>(&w[1..], 1, 1) }, viewport);
        let w = &w[5..];
        assert_eq!((w[0] & 0xffff, w[0] >> 16), (COMPUTE_CONSTANTS, 4));
        // SAFETY: as above.
        assert_eq!(unsafe { *at::<[u32; 3]>(&w[1..], 2, 3) }, [7, 8, 9]);
        assert!(at::<u32>(&w[1..], 2, 0).is_null());
    }

    /// The F5 tests one at a time: a recording one counts holds the other's
    /// releases.
    static F5: Mutex<()> = Mutex::new(());

    /// The title's `Release` of one of its objects (the third method).
    fn title_release(object: This) -> u32 {
        // SAFETY: a title object of ours.
        unsafe {
            let table = *(object as *const *const extern "system" fn(This) -> u32);
            (*table.add(2))(object)
        }
    }

    /// A transition of `texture`, written on `f`.
    fn name(f: &mut Front, texture: This) {
        const COPY_SOURCE: u64 = 0x800;
        let transition = Barrier { kind: 0, flags: 0, first: texture, second: 0xffff_ffff, last: COPY_SOURCE };
        f.put_with(BARRIER, &[1], &[bytes_of(&transition, 1)]);
    }

    /// Whether the object at `address` was let go of: at once, or once
    /// recordings counted elsewhere in the binary meanwhile (other tests'
    /// thin lists, translated by our threads) are translated too.
    fn let_go(address: This) -> bool {
        let until = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while crate::object::is_waiting(address as usize) {
            if std::time::Instant::now() > until {
                return false;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        true
    }

    /// Retirement by ownership, F5: a title texture recorded into a list,
    /// the list closed, the texture's last reference released before our
    /// threads translate the list: the texture waits for its free while the
    /// recording is not translated, the translation reads it alive, and it is
    /// let go of after.
    #[test]
    fn an_object_released_before_its_recording_is_translated_lives_until_then() {
        if crate::host::host().is_none() || !crate::host::retire_by_owner() {
            return; // no host GPU here, or `VICTORY_RETIRE_BY_OWNER=0`
        }
        let _one = F5.lock().unwrap_or_else(|e| e.into_inner());
        let texture = crate::resource::test_create_committed_tex2d(4, 4, 28, 0, 0, None);
        let recording = Arc::new(Recording::new(0));
        // Recorded and closed; not handed to our threads (translated below).
        let mut f = Front::default();
        f.recording = Some(recording.clone());
        // (A list of ours comes closed: the stream opens it, as a title's
        // reset does.)
        f.put_uncounted(RESET, &[0]);
        name(&mut f, texture);
        f.put(CLOSE, &[]);
        let chunk = std::mem::take(&mut f.words);
        f.recording = None;
        held(&recording.inner).chunks.push_back(chunk);

        // The title's last release, before the translation: it waits.
        assert_eq!(title_release(texture), 0);
        assert!(crate::object::is_waiting(texture as usize), "freed at once");
        assert!(crate::resource::is_resource(texture), "the texture went before its recording was translated");

        // Translated: the transition reads it, and then it is let go of.
        recording.run();
        assert!(recording.done());
        assert!(let_go(texture), "still waiting after the translation");
        drop(recording);
    }

    /// F5: a list reset (no pipeline) and left empty names nothing and is
    /// not counted, so it holds no release; once the recording names a title
    /// object it is counted and a release waits; a reset of the list, or its
    /// release, lets the object go (as the translation does, above).
    #[test]
    fn only_a_recording_that_names_objects_holds_a_release_and_reset_or_release_let_it_go() {
        if crate::host::host().is_none() || !crate::host::retire_by_owner() {
            return; // no host GPU here, or `VICTORY_RETIRE_BY_OWNER=0`
        }
        let _one = F5.lock().unwrap_or_else(|e| e.into_inner());
        let made = || crate::resource::test_create_committed_tex2d(4, 4, 28, 0, 0, None);
        let number = |f: &Front| f.recording.as_ref().unwrap().number.load(Relaxed);

        // Reset and empty: not counted.
        let mut f = Front::default();
        f.begin(0, std::ptr::null());
        assert_eq!(number(&f), 0, "an empty recording was counted");
        f.close();
        assert_eq!(number(&f), 0, "an empty recording was counted at its close");

        // Names a texture: counted at that word, and its release waits.
        f.begin(0, std::ptr::null());
        let texture = made();
        name(&mut f, texture);
        assert_ne!(number(&f), 0);
        assert_eq!(title_release(texture), 0);
        assert!(crate::object::is_waiting(texture as usize));
        assert!(crate::resource::is_resource(texture));
        // The title resets the list: the recording is let go of, and so is
        // the texture.
        f.begin(0, std::ptr::null());
        assert!(let_go(texture), "the reset did not let it go");

        // Again, and the title releases the list (its front goes).
        let texture = made();
        name(&mut f, texture);
        assert_eq!(title_release(texture), 0);
        assert!(crate::object::is_waiting(texture as usize));
        drop(f);
        assert!(let_go(texture), "the list's release did not let it go");
    }

    /// `VICTORY_RETIRE_BY_OWNER=0`, as RC2: a recording that names a title
    /// object is counted all the same (a release after the switch turns on
    /// finds it), the object's last release frees it at once, and a list
    /// whose barrier names a host copy by raw pointer does not hold it.
    #[test]
    #[ignore = "needs VICTORY_RETIRE_BY_OWNER=0"]
    fn with_the_owner_rule_off_a_release_does_not_wait_and_a_list_holds_nothing() {
        let Some(host) = crate::host::host() else {
            return; // no host GPU here
        };
        assert!(!crate::host::retire_by_owner(), "run with VICTORY_RETIRE_BY_OWNER=0");
        let _one = F5.lock().unwrap_or_else(|e| e.into_inner());
        let made = || crate::resource::test_create_committed_tex2d(4, 4, 28, 0, 0, None);
        let mut f = Front::default();
        f.begin(0, std::ptr::null());
        let texture = made();
        name(&mut f, texture);
        assert_ne!(f.recording.as_ref().unwrap().number.load(Relaxed), 0, "the recording was not counted");
        assert_eq!(title_release(texture), 0);
        assert!(!crate::object::is_waiting(texture as usize), "the release waited with the rule off");
        drop(f);

        // (One shaders may write: the barrier is an unordered access one.)
        const UNORDERED: u32 = 4;
        let texture = crate::resource::test_create_committed_tex2d(4, 4, 28, UNORDERED, 0, None);
        let list = host.new_list().unwrap();
        let before = crate::host::BY_OWNER[0].load(Relaxed);
        crate::list::test_uav_barrier(&list, texture);
        let copy = crate::resource::host_copy(texture).expect("a host copy");
        assert!(!list.holds(Arc::as_ptr(&copy) as usize), "the list holds the copy with the rule off");
        assert_eq!(crate::host::BY_OWNER[0].load(Relaxed), before, "a hold was counted with the rule off");
        drop(copy);
        list.close();
        host.execute(&[&list]);
        assert_eq!(title_release(texture), 0);
    }

    /// `VICTORY_RELEASE_LEAVE_ONCE` (on unless `0`): a resource whose last release waited
    /// left its tables then, and its free, in the go, does not take them
    /// again (counted); it is let go of all the same.
    #[test]
    #[ignore = "needs a host GPU, without VICTORY_RELEASE_LEAVE_ONCE=0"]
    fn a_waited_resource_leaves_its_tables_once() {
        if crate::host::host().is_none() {
            return; // no host GPU here
        }
        assert!(crate::object::leave_once(), "run without VICTORY_RELEASE_LEAVE_ONCE=0");
        assert!(crate::host::retire_by_owner(), "and without VICTORY_RETIRE_BY_OWNER=0");
        let _one = F5.lock().unwrap_or_else(|e| e.into_inner());
        let before = crate::object::LEFT_ONCE.load(Relaxed);
        let mut f = Front::default();
        f.begin(0, std::ptr::null());
        let texture = crate::resource::test_create_committed_tex2d(4, 4, 28, 0, 0, None);
        name(&mut f, texture);
        assert_eq!(title_release(texture), 0);
        assert!(crate::object::is_waiting(texture as usize));
        drop(f);
        assert!(let_go(texture), "the list's release did not let it go");
        assert!(crate::object::LEFT_ONCE.load(Relaxed) > before, "its free took the tables again");
    }

    /// A view's record is the one at the call, also if its slot is written
    /// again right after.
    #[test]
    fn a_target_is_the_one_at_the_call() {
        let mut slot = [0x5256_5476u64, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        let kept = record(slot.as_ptr() as u64);
        slot[1] = 99;
        assert_eq!(slot[1], 99);
        assert_eq!(kept[1], 2);
        assert_eq!(record(0), [0; RECORD]);
    }
}
