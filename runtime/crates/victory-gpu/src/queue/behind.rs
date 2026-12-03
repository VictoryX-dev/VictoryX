//! Submissions prepared and sent by a thread of ours, in order, instead of by
//! the thread of the title that submits them (`VICTORY_ASYNC_SUBMIT=1`).
//!
//! The idea and the argument are fxceless/victory-fork's, commit f85101b6
//! (GPL-3.0-or-later, as this): a profile had the title's render thread inside
//! `queue::execute` for 202 of 292 ms of a frame while its recording threads
//! and the card stood idle, and the title does nothing with the result of that
//! work: it only has to be done before the lists run, in order. (Here, at
//! 77-79 ms a frame: 58 ms of it in the submit calls, the card idle for 37 ms
//! behind them.) What differs from that commit: one line for all queues, kept
//! in the order of the title's calls; the present stands in it too; nobody but
//! our thread runs what is in it.
//!
//! With the switch a submission's lists are taken from the title's lists (as
//! they are for every flight, `crate::list::detach`) and put in the [`Lane`],
//! with what they wait for, the queues' fence waits and signals, and the
//! presents. [`Lane::serve`], on a thread of ours, takes from it whatever is
//! free to run, the oldest first; within a queue the order is the title's,
//! always. What tells the title that work is done (fence values,
//! bottom-of-pipe writes) is told by the flights as before, when the card has
//! run them: later than the title's call by more than before, never earlier.
//!
//! What the title may do between its submit call and the moment our thread
//! prepares the lists, and why that is all right:
//!
//! - Reset or release the lists and allocators: their host sides, upload
//!   memory and draw state were taken out of them.
//! - Write upload memory, descriptors, constants for later lists: those of
//!   lists submitted are the card's to read until a fence behind them is
//!   reached, on the console as here; no fence behind them is reached before
//!   the lists have run ([`signal`] goes into the line behind them).
//! - Signal, wait, present on the queue: in the line behind them.
//! - Write a fence or a value in memory by the CPU: at once; our thread looks
//!   at what it stands at again ([`wake`], and every millisecond).
//! - Map pages (`CopyPageMappingsBatchX`): at once, as before, where the lists
//!   on the card may be reading them too; the bytes of uploads were read when
//!   the lists were recorded.
//! - Ask for something that has to see earlier submissions done (a read-back,
//!   a fence waited for without an event): [`drain`] first.
//! - Release a texture or a view's memory: what is retired waits for what is
//!   in the line too ([`queued`]).
//!
//! The line is bounded: a present returns when the one before it was shown
//! ([`frames_most`]), and a submission when at most [`runs_most`] are in the
//! line.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use super::This;

/// One thing in the line: what it stands at, if it does, and what it does.
pub(super) trait Work: Send {
    /// What has to be met before it goes.
    type Ask;
    fn ask(&self) -> Option<Self::Ask>;
    fn met(ask: &Self::Ask) -> bool;
    /// Whether it is a present: everything before it goes first, met or not.
    fn shows(&self) -> bool;
    /// Whether it is a submission.
    fn runs(&self) -> bool;
    /// Whether it stands for other work, which takes its place in the line
    /// once it is free to go ([`Work::unfold`]).
    fn folded(&self) -> bool {
        false
    }
    fn unfold(self) -> Vec<Self>
    where
        Self: Sized,
    {
        vec![self]
    }
    /// Waits until a folded one is free to go.
    fn settle(_: &Self::Ask) {}
    /// Takes `next`, what its queue was given behind it, along to be done with
    /// it; or gives it back. Whether it is a submission that was taken.
    /// With `keep_rounds`, a wait observed in guest memory starts a new batch.
    fn take_along(&mut self, next: Self, _keep_rounds: bool) -> Result<bool, Self>
    where
        Self: Sized,
    {
        Err(next)
    }
    /// Does it. `forced`: its wait was not met.
    fn go(self, forced: bool);
    /// Renderer port #7 (`crate::port_journal`, from renderer patch #4): a mark taken when an entry is
    /// put in the line (by the thread that puts it, before the line's lock):
    /// the round of the heaps' records begun after that. 0: none.
    fn mark_now() -> u64 {
        0
    }
    /// Whether a batch must preserve each submission's descriptor round.
    fn keep_descriptor_rounds() -> bool {
        false
    }
    /// A mark taken when a wait goes or is taken along (on our thread): a
    /// round that begins after.
    fn mark_later() -> u64 {
        0
    }
    /// Whether what its queue has behind this wait may have been written
    /// only just before the wait was met (by the CPU, which writes, then
    /// meets the wait): it was met in memory. A wait met by a bottom-of-pipe
    /// write of a flight or of the submission it is taken along with is the
    /// card's order, not the CPU's.
    fn raises(&self) -> bool {
        true
    }
    /// Told just before [`Work::go`] of a submission: the highest mark of
    /// what it is made of and of the waits its queue went past.
    fn marked(&mut self, _mark: u64) {}
    /// `VICTORY_TAKE_ONCE` (`crate::take_once`): the write watch's asking
    /// number when an entry is put in the line, or a wait goes or is taken
    /// along. 0: none.
    fn since_now() -> u64 {
        0
    }
    /// Told just before [`Work::go`] of a submission: the highest
    /// [`Work::since_now`] of what it is made of and of the waits its queue
    /// went past.
    fn since(&mut self, _since: u64) {}
    /// [`Work::go`] of a submission that was told [`Work::since`] returned.
    fn gone() {}
}

struct Entry<W> {
    number: u64,
    queue: usize,
    what: W,
    /// [`Work::mark_now`] when it was put in the line.
    mark: u64,
    /// [`Work::since_now`] when it was put in the line.
    since: u64,
    /// A caller is waiting for this recording to be issued by itself.
    claimed: bool,
    /// When it was put in the line, for `VICTORY_LATE_REFRESH_TRACE`; kept by
    /// the parts it unfolds into (nothing in builds without diagnostics).
    stamp: Stamp,
}

#[cfg(feature = "diagnostics")]
type Stamp = crate::late_refresh::Stamp;
#[cfg(not(feature = "diagnostics"))]
type Stamp = ();

#[cfg(feature = "diagnostics")]
fn stamp_now() -> Stamp {
    crate::late_refresh::stamp()
}

#[cfg(not(feature = "diagnostics"))]
fn stamp_now() -> Stamp {}

struct State<W> {
    /// In the order of the title's calls, whatever queue they were made on.
    items: VecDeque<Entry<W>>,
    /// The number the next entry gets.
    next: u64,
    /// The queue whose entry is being done now (it is no longer in `items`;
    /// what that queue is given stays behind it all the same).
    running: Option<usize>,
    /// One beyond the number of the latest issued claim, or zero.
    issued: u64,
    /// Times a look at the line was asked for, and the last of them that a
    /// whole look has followed.
    asked: u64,
    served: u64,
    /// Presents and submissions in the line or being done.
    presents: usize,
    runs: usize,
    /// Per queue, the highest [`Work::mark_later`] of the waits it went past:
    /// what is behind a wait may have been written only before the wait was
    /// met, not before it was put in the line.
    floors: Vec<(usize, u64)>,
    /// Per queue, the highest [`Work::since_now`] of the waits it went past.
    sinces: Vec<(usize, u64)>,
}

impl<W> State<W> {
    fn floor(&self, queue: usize) -> u64 {
        self.floors.iter().find(|f| f.0 == queue).map_or(0, |f| f.1)
    }

    fn raise(&mut self, queue: usize, mark: u64, since: u64) {
        match self.floors.iter_mut().find(|f| f.0 == queue) {
            Some(f) => f.1 = f.1.max(mark),
            None => self.floors.push((queue, mark)),
        }
        match self.sinces.iter_mut().find(|f| f.0 == queue) {
            Some(f) => f.1 = f.1.max(since),
            None => self.sinces.push((queue, since)),
        }
    }

    fn since_floor(&self, queue: usize) -> u64 {
        self.sinces.iter().find(|f| f.0 == queue).map_or(0, |f| f.1)
    }
}

/// See the module's text.
pub(super) struct Lane<W: Work> {
    state: Mutex<State<W>>,
    /// Something to look at.
    work: Condvar,
    /// Something was done, or a look at the line ended.
    moved: Condvar,
}

impl<W: Work> Lane<W> {
    pub(super) const fn new() -> Self {
        Lane {
            state: Mutex::new(State {
                items: VecDeque::new(),
                next: 0,
                running: None,
                issued: 0,
                asked: 0,
                served: 0,
                presents: 0,
                runs: 0,
                floors: Vec::new(),
                sinces: Vec::new(),
            }),
            work: Condvar::new(),
            moved: Condvar::new(),
        }
    }

    fn lock(&self) -> MutexGuard<'_, State<W>> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn put(state: &mut State<W>, queue: usize, what: W, mark: u64, claimed: bool) {
        state.presents += usize::from(what.shows());
        state.runs += usize::from(what.runs());
        let number = state.next;
        state.next += 1;
        state.items.push_back(Entry {
            number,
            queue,
            what,
            mark,
            // (Under the line's lock: later than the title's call, which
            // only makes fewer pages spare.)
            since: W::since_now(),
            claimed,
            stamp: stamp_now(),
        });
    }

    /// Adds to the end of the line, and has it looked at.
    pub(super) fn push(&self, queue: usize, what: impl IntoIterator<Item = W>) {
        let what: Vec<W> = what.into_iter().collect();
        let mark = if what.iter().any(W::runs) { W::mark_now() } else { 0 };
        let mut state = self.lock();
        for what in what {
            Self::put(&mut state, queue, what, mark, false);
        }
        state.asked += 1;
        drop(state);
        self.work.notify_one();
    }

    /// Enqueues a runnable recording and claims it only on an idle lane.
    /// Older work on a busy lane might need the guest caller to make progress.
    fn push_claimable(&self, queue: usize, what: W) -> Option<u64> {
        debug_assert!(what.runs() && !what.folded() && what.ask().is_none());
        let mark = W::mark_now();
        let mut state = self.lock();
        let claim = (state.running.is_none() && state.items.is_empty()).then_some(state.next);
        Self::put(&mut state, queue, what, mark, claim.is_some());
        state.asked += 1;
        drop(state);
        self.work.notify_one();
        claim
    }

    fn wait_issued(&self, number: u64) {
        let mut state = self.lock();
        while state.issued <= number {
            state = self.moved.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Adds `what` if `queue` has anything in the line or being done (or
    /// `always`); else does `now`, with nothing of the queue's able to come
    /// in between.
    pub(super) fn push_behind(&self, queue: usize, always: bool, what: W, now: impl FnOnce()) {
        let mut state = self.lock();
        if always || state.running == Some(queue) || state.items.iter().any(|e| e.queue == queue) {
            Self::put(&mut state, queue, what, 0, false);
        } else {
            now();
        }
        state.asked += 1;
        drop(state);
        self.work.notify_one();
    }

    /// Has the line looked at: something an entry stands at may have moved.
    pub(super) fn wake(&self) {
        let mut state = self.lock();
        if state.items.is_empty() {
            return;
        }
        state.asked += 1;
        drop(state);
        self.work.notify_one();
    }

    /// Waits until everything in the line that is free to run has been done
    /// (what comes in after this call may not be).
    pub(super) fn drain(&self) {
        let folded: Vec<W::Ask> =
            self.lock().items.iter().filter(|e| e.what.folded()).filter_map(|e| e.what.ask()).collect();
        folded.iter().for_each(W::settle);
        let mut state = self.lock();
        if state.items.is_empty() && state.running.is_none() {
            return;
        }
        state.asked += 1;
        let ticket = state.asked;
        self.work.notify_one();
        while state.served < ticket {
            state = self.moved.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Waits until at most `most` presents are in the line.
    pub(super) fn wait_presents(&self, most: usize) {
        let mut state = self.lock();
        while state.presents > most {
            state = self.moved.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Waits until at most `most` submissions are in the line, or what is
    /// left of it stands at something.
    pub(super) fn wait_runs(&self, most: usize) {
        let mut state = self.lock();
        while state.runs > most && state.served < state.asked {
            state = self.moved.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Looks at the line for as long as the process runs.
    fn serve(&self) -> ! {
        loop {
            let (asked, limit) = {
                let mut state = self.lock();
                while state.asked == state.served {
                    if state.items.is_empty() {
                        state = self.work.wait(state).unwrap_or_else(|e| e.into_inner());
                    } else {
                        // It stands at something the CPU may write without
                        // a call of ours.
                        let (back, out) =
                            self.work.wait_timeout(state, Duration::from_millis(1)).unwrap_or_else(|e| e.into_inner());
                        state = back;
                        if out.timed_out() {
                            break;
                        }
                    }
                }
                (state.asked, state.next)
            };
            self.look(limit);
            let mut state = self.lock();
            state.served = state.served.max(asked);
            drop(state);
            self.moved.notify_all();
        }
    }

    /// Does what is free to run of the entries before number `limit`.
    pub(super) fn look(&self, limit: u64) {
        while self.step(limit) {}
    }

    /// The parts of `entry`, which stands for them, in place `at`.
    fn unfold(state: &mut State<W>, at: usize, entry: Entry<W>) {
        let (number, queue, runs, mark) = (entry.number, entry.queue, usize::from(entry.what.runs()), entry.mark);
        let since = entry.since;
        let parts = entry.what.unfold();
        state.runs -= runs;
        state.runs += parts.iter().filter(|p| p.runs()).count();
        for (i, what) in parts.into_iter().enumerate() {
            state.items.insert(
                at + i,
                Entry {
                    number,
                    queue,
                    what,
                    mark,
                    since,
                    claimed: false,
                    // The parts were put in the line when the whole was.
                    stamp: entry.stamp,
                },
            );
        }
    }

    /// Does one entry: the oldest that is the first of its queue and free to
    /// run. Whether there was one. Only one thread calls this.
    fn step(&self, limit: u64) -> bool {
        // Each queue's first entry, oldest first.
        let mut heads: Vec<(u64, usize, Option<W::Ask>, bool)> = Vec::new();
        // Whether one of them stands for others not known yet.
        let mut folded = false;
        {
            let state = self.lock();
            for e in state.items.iter().take_while(|e| e.number < limit) {
                if !heads.iter().any(|h| h.1 == e.queue) {
                    heads.push((e.number, e.queue, e.what.ask(), e.what.shows()));
                    folded |= e.what.folded();
                }
            }
        }
        let Some(&(first, ..)) = heads.first() else {
            return false;
        };
        let ready = heads.iter().find(|(number, _, ask, shows)| match ask {
            Some(ask) => W::met(ask),
            // A present comes behind everything given before it.
            None => !shows || *number == first || !super::forces(),
        });
        let (number, forced) = match ready {
            Some(head) => (head.0, false),
            None => {
                // Nothing is free to run. With a present in the line the
                // oldest goes on regardless: a wait is not kept across
                // frames (`super::present`). (Not while there is work whose
                // parts are not known: it may be what is waited for.)
                if folded {
                    return false;
                }
                let state = self.lock();
                if !super::forces() || !state.items.iter().any(|e| e.number < limit && e.what.shows()) {
                    return false;
                }
                (first, true)
            }
        };
        let mut entry = {
            let mut state = self.lock();
            let Some(at) = state.items.iter().position(|e| e.number == number) else {
                return false;
            };
            let Some(entry) = state.items.remove(at) else {
                return false;
            };
            state.running = Some(entry.queue);
            entry
        };
        let (shows, mut runs) = (entry.what.shows(), usize::from(entry.what.runs()));
        // The highest mark of what it is made of (renderer port #7).
        let mut mark = entry.mark;
        let mut since = entry.since;
        // For `VICTORY_LATE_REFRESH_TRACE`: the highest entry number and the
        // lowest and highest stamps of what it is made of.
        // (Only with the trace on: off, nothing is gathered.)
        #[cfg(feature = "diagnostics")]
        let traced = crate::late_refresh::on();
        #[cfg(feature = "diagnostics")]
        let (mut last, mut stamps) = (entry.number, (entry.stamp, entry.stamp));
        if entry.what.ask().is_some() && !entry.what.folded() && entry.what.raises() {
            // A wait that goes: what its queue has behind it was written
            // before it was met, which is now at the latest.
            let later = W::mark_later();
            let since_later = W::since_now();
            self.lock().raise(entry.queue, later, since_later);
        }
        if entry.what.ask().is_some() && !entry.what.folded() {
            // (Whatever met it: what is taken along behind it was the
            // title's to write until now.)
            since = since.max(W::since_now());
        }
        if entry.what.folded() {
            // Its parts take its place: behind everything before it, before
            // everything after it (they share its number; the first of them
            // is found first).
            let mut state = self.lock();
            state.running = None;
            let at = state.items.iter().position(|e| e.number > entry.number).unwrap_or(state.items.len());
            Self::unfold(&mut state, at, entry);
            drop(state);
            self.moved.notify_all();
            return true;
        }
        // Joining has one descriptor prep for the whole batch. A higher
        // requested round or a CPU-visible wait applies to the later work.
        let keep_rounds = runs > 0 && W::keep_descriptor_rounds();
        let floor = if keep_rounds { self.lock().floor(entry.queue) } else { 0 };
        // What follows it in its queue, if that can go with it. (Nobody else
        // takes anything out, and what comes in goes to the end.)
        while runs > 0 && !forced && !entry.claimed {
            let next = {
                let mut state = self.lock();
                let at = state.items.iter().position(|e| e.queue == entry.queue && e.number < limit);
                at.and_then(|at| Some((at, state.items.remove(at)?)))
            };
            let Some((at, next)) = next else {
                break;
            };
            // (Back where it was: parts of one submission share a number.)
            if next.claimed {
                self.lock().items.insert(at, next);
                break;
            }
            if next.what.folded() {
                let free = next.what.ask().is_none_or(|ask| W::met(&ask));
                let mut state = self.lock();
                if free {
                    Self::unfold(&mut state, at, next);
                    continue;
                }
                state.items.insert(at, next);
                break;
            }
            if keep_rounds && next.what.runs() && next.mark.max(floor) != mark.max(floor) {
                STATS[ROUND_SPLITS].fetch_add(1, Relaxed);
                self.lock().items.insert(at, next);
                break;
            }
            let Entry {
                number,
                queue,
                what,
                mark: theirs,
                since: their_since,
                claimed,
                stamp,
            } = next;
            let waits = !keep_rounds && what.ask().is_some() && what.raises();
            let asks = what.ask().is_some();
            match entry.what.take_along(what, keep_rounds) {
                Ok(run) => {
                    runs += usize::from(run);
                    mark = mark.max(theirs);
                    since = since.max(their_since);
                    if asks {
                        // A wait taken along: as one that goes.
                        let since_later = W::since_now();
                        since = since.max(since_later);
                        self.lock().raise(queue, 0, since_later);
                    }
                    if waits {
                        let later = W::mark_later();
                        self.lock().raise(queue, later, 0);
                    }
                    #[cfg(feature = "diagnostics")]
                    if traced {
                        last = last.max(number);
                        stamps = crate::late_refresh::widen(stamps, stamp);
                    }
                }
                Err(what) => {
                    self.lock().items.insert(
                        at,
                        Entry {
                            number,
                            queue,
                            what,
                            mark: theirs,
                            since: their_since,
                            claimed,
                            stamp,
                        },
                    );
                    break;
                }
            }
        }
        if runs > 0 {
            let floor = if keep_rounds { floor } else { self.lock().floor(entry.queue) };
            entry.what.marked(mark.max(floor));
            let since_floor = self.lock().since_floor(entry.queue);
            entry.what.since(since.max(since_floor));
        }
        // What this thread reads while preparing it is its own (dropped
        // after `go`).
        #[cfg(feature = "diagnostics")]
        let _preparing = (traced && runs > 0)
            .then(|| crate::late_refresh::preparing(entry.queue, last, stamps))
            .flatten();
        entry.what.go(forced);
        if runs > 0 {
            W::gone();
        }
        {
            let mut state = self.lock();
            state.running = None;
            state.presents -= usize::from(shows);
            state.runs -= runs;
            if entry.claimed {
                state.issued = entry.number + 1;
            }
        }
        self.moved.notify_all();
        true
    }
}

type Recordings = std::sync::Arc<[std::sync::Arc<crate::list::thin::Recording>]>;

/// What the title's queues put in the line.
enum Job {
    /// The queue waits for the fence `(queue_id, fence_addr, fence_id, value)`.
    Wait(u32, usize, u64, u64),
    /// A part of a submission waits for a memory value.
    Value(crate::list::ValueWait),
    /// A submission, or a part of one: `(queue_addr, queue_id, lists, order)`.
    Run(usize, u32, Vec<crate::list::Detached>, Vec<usize>),
    /// A submission whose lists are being translated ([`crate::list::thin`]):
    /// `(queue_addr, queue_id, recordings, pending_leases)`. Holds
    /// pending-submission leases until `Job::unfold` -> `detach()` acquires
    /// `active_flights` (N-01, R4-2).
    Lists(usize, u32, Recordings, Vec<crate::list::PendingSubmitLease>),
    /// Parts taken along with a submission ([`crate::host::joins`]):
    /// `(queue_addr, queue_id, lists, order, parts, signals: (fence_addr, fence_id, value))`.
    Joined(
        usize,
        u32,
        Vec<crate::list::Detached>,
        Vec<usize>,
        Vec<usize>,
        Vec<(usize, u64, u64)>,
    ),
    /// A signal of the queue's: `(queue_id, fence_addr, fence_id, value)`.
    Signal(u32, usize, u64, u64),
    /// A frame is shown: the base texture (and optional overlay plane) and the states their lists leave them in.
    Present(
        Option<(std::sync::Arc<crate::resource::HostTexture>, u32)>,
        Option<(std::sync::Arc<crate::resource::HostTexture>, u32)>,
        super::Shown,
    ),
    /// Tests: a synthetic unparked job on the real `LANE`.
    #[cfg(test)]
    Test(Box<dyn FnOnce() + Send>),
}

// SAFETY: D3D12 objects are free-threaded; a job is touched by whoever put it
// in the line and then, once it is taken out, by our thread alone (the flights
// it becomes are handed to other threads the same way).
unsafe impl Send for Job {}

impl Job {
    fn matches_queue_id(self_qid: u32, next: &Job) -> bool {
        match next {
            Job::Wait(kind, ..) | Job::Signal(kind, ..) | Job::Run(_, kind, ..) => {
                *kind == self_qid
            }
            Job::Value(_) => true,
            _ => false,
        }
    }
}

enum Ask {
    Wait(usize, u64),
    Value(crate::list::ValueWait),
    Lists(Recordings),
}

impl Work for Job {
    type Ask = Ask;

    fn ask(&self) -> Option<Ask> {
        match self {
            &Job::Wait(_, fence, _, value) => Some(Ask::Wait(fence, value)),
            Job::Value(wait) => Some(Ask::Value(*wait)),
            Job::Lists(_, _, lists, _) => Some(Ask::Lists(lists.clone())),
            _ => None,
        }
    }

    fn folded(&self) -> bool {
        matches!(self, Job::Lists(..))
    }

    fn unfold(self) -> Vec<Self> {
        let Job::Lists(queue, qid, recordings, _pending_leases) = self else {
            return vec![self];
        };
        let lists: Vec<This> = recordings.iter().map(|r| r.back()).collect();
        let jobs = jobs_of(queue as This, qid, &lists, first_cut(&lists));
        // `_pending_leases` drops AFTER `jobs_of` -> `detach()`/`detach_parts()`
        // has incremented `active_flights`, closing the eviction window between
        // scheduling/prewarm and execution (N-01).
        drop(_pending_leases);
        // It stood for one submission not begun.
        let runs = jobs.iter().filter(|j| j.runs()).count() as u64;
        QUEUED.fetch_add(runs, Relaxed);
        QUEUED.fetch_sub(1, Relaxed);
        STATS[RUNS].fetch_add(runs, Relaxed);
        jobs
    }

    fn settle(ask: &Ask) {
        if let Ask::Lists(recordings) = ask {
            let _stall = crate::stall::enter(crate::stall::what::RECORDING, recordings.len() as u64, 0);
            recordings.iter().for_each(|r| r.wait());
        }
    }

    fn mark_now() -> u64 {
        if crate::port_journal::on() { crate::descriptor::round_after_now() } else { 0 }
    }

    fn keep_descriptor_rounds() -> bool {
        keep_descriptor_rounds()
    }

    fn mark_later() -> u64 {
        // (Asked for now: the round runs while the lane does what is before
        // the part behind the wait.)
        if crate::port_journal::on() { crate::descriptor::round_after_now() } else { 0 }
    }

    fn raises(&self) -> bool {
        // (Without the switch no mark is taken: the memory is not read.)
        if !crate::port_journal::on() {
            return true;
        }
        match self {
            Job::Value(wait) => wait.met(),
            _ => true,
        }
    }

    fn marked(&mut self, mark: u64) {
        crate::port_journal::set_mark(mark);
    }

    fn since_now() -> u64 {
        #[cfg(windows)]
        return crate::take_once::since_now();
        #[cfg(not(windows))]
        0
    }

    fn since(&mut self, since: u64) {
        #[cfg(windows)]
        crate::take_once::submitted(since);
        #[cfg(not(windows))]
        let _ = since;
    }

    fn gone() {
        #[cfg(windows)]
        crate::take_once::gone();
    }

    fn met(ask: &Ask) -> bool {
        match ask {
            &Ask::Wait(fence, value) => crate::fence::completed(fence as This) >= value,
            Ask::Value(wait) => super::value_met(wait),
            Ask::Lists(recordings) => recordings.iter().all(|r| r.done()),
        }
    }

    fn shows(&self) -> bool {
        matches!(self, Job::Present(..))
    }

    fn runs(&self) -> bool {
        #[cfg(test)]
        if matches!(self, Job::Test(..)) {
            return true;
        }
        matches!(self, Job::Run(..) | Job::Joined(..) | Job::Lists(..))
    }

    fn take_along(&mut self, next: Job, keep_rounds: bool) -> Result<bool, Job> {
        let (most, most_lists) = crate::host::joins();
        if most < 2 {
            return Err(next);
        }
        // Nothing but waits and signals that a submission may follow.
        let (self_qid, count, lists, signals) = match self {
            Job::Run(_, qid, lists, order) => (*qid, 1, (&*lists, &*order), &[][..]),
            Job::Joined(_, qid, lists, order, parts, signals) => (*qid, 1 + parts.len(), (&*lists, &*order), &signals[..]),
            _ => return Err(next),
        };
        if !Self::matches_queue_id(self_qid, &next) {
            return Err(next);
        }
        let hosts = || lists.1.iter().map(|&i| lists.0[i].host());
        match &next {
            Job::Value(wait) => {
                let cpu_met = wait.met();
                if keep_rounds && cpu_met {
                    STATS[WAIT_SPLITS].fetch_add(1, Relaxed);
                    return Err(next);
                }
                let met = cpu_met
                    || crate::host::late_met_known(wait) == Some(true)
                    || hosts().any(|list| crate::host::will_meet(list, wait));
                if !met {
                    return Err(next);
                }
            }
            &Job::Wait(kind, fence, fid, value) => {
                let cpu_met = crate::fence::completed(fence as This) >= value;
                if (keep_rounds || crate::prebuild_v2::has_cross_queue_signal(kind, fid)) && cpu_met {
                    STATS[WAIT_SPLITS].fetch_add(1, Relaxed);
                    return Err(next);
                }
                if !cpu_met && !signals.iter().any(|&(f, sfid, v)| f == fence && sfid == fid && v >= value) {
                    return Err(next);
                }
            }
            Job::Signal(..) => {}
            Job::Run(_, _, more, order) => {
                let runs: Vec<&crate::host::HostList> = order.iter().map(|&i| more[i].host()).collect();
                if count >= most || lists.1.len() + runs.len() > most_lists || !crate::host::joinable(hosts(), &runs) {
                    return Err(next);
                }
            }
            Job::Joined(..) | Job::Present(..) | Job::Lists(..) => return Err(next),
            #[cfg(test)]
            Job::Test(..) => return Err(next),
        }
        let taken = std::mem::replace(self, Job::Wait(0, 0, 0, 0));
        let (queue, qid, mut lists, mut order, mut parts, mut signals) = match taken {
            Job::Run(queue, qid, lists, order) => (queue, qid, lists, order, Vec::new(), Vec::new()),
            Job::Joined(queue, qid, lists, order, parts, signals) => (queue, qid, lists, order, parts, signals),
            other => {
                *self = other;
                return Err(next);
            }
        };
        let run = matches!(next, Job::Run(..));
        match next {
            Job::Run(_, _, more, then) => {
                parts.push(order.len());
                order.extend(then.into_iter().map(|i| i + lists.len()));
                lists.extend(more);
                STATS[JOINED].fetch_add(1, Relaxed);
            }
            Job::Signal(_, fence, fid, value) => signals.push((fence, fid, value)),
            _ => {}
        }
        *self = Job::Joined(queue, qid, lists, order, parts, signals);
        Ok(run)
    }

    fn go(self, forced: bool) {
        let began = Instant::now();
        let _doing = crate::timeline::span(match self {
            Job::Run(..) => "the line: a submission",
            Job::Joined(..) => "the line: submissions joined",
            Job::Present(..) => "the line: a present",
            Job::Signal(..) => "the line: a signal",
            _ => "the line: a wait that is met",
        });
        if forced {
            STATS[FORCED].fetch_add(1, Relaxed);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::Forced, 1);
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("a queue still stood at a wait at a present: it was not met"));
        }
        match self {
            // (A folded one is unfolded, never done.)
            Job::Wait(kind, _fence, fid, value) => {
                if !forced {
                    crate::prebuild_v2::note_queue_wait(kind, fid, value);
                }
            }
            Job::Value(..) | Job::Lists(..) => {}
            Job::Run(queue, qid, lists, order) => {
                #[cfg(feature = "diagnostics")]
                crate::capture::op(queue, || format!("RUN submission of {} lists (its thread's)", order.len()));
                #[cfg(not(feature = "diagnostics"))]
                let _ = queue;
                let _queue_scope = crate::prebuild_v2::on()
                    .then(|| crate::prebuild_v2::enter_submit_queue(qid));
                match crate::host::host() {
                    Some(host) => host.execute_late(lists, order),
                    None => drop(lists),
                }
                QUEUED.fetch_sub(1, Relaxed);
            }
            Job::Joined(queue, qid, lists, order, parts, signals) => {
                #[cfg(feature = "diagnostics")]
                crate::capture::op(queue, || {
                    format!("RUN {} parts of submissions in one, {} lists (its thread's)", 1 + parts.len(), order.len())
                });
                #[cfg(not(feature = "diagnostics"))]
                let _ = queue;
                {
                    let _queue_scope = crate::prebuild_v2::on()
                        .then(|| crate::prebuild_v2::enter_submit_queue(qid));
                    match crate::host::host() {
                        Some(host) => host.execute_parts(lists, order, &parts),
                        None => drop(lists),
                    }
                }
                // (A part that had no list is one all the same.)
                QUEUED.fetch_sub(1 + parts.len() as u64, Relaxed);
                for (fence, fid, value) in signals {
                    crate::prebuild_v2::note_queue_signal(qid, fid, value);
                    if !crate::host::late_signal(fence, value) {
                        crate::fence::set(fence as This, value);
                    }
                }
            }
            Job::Signal(kind, fence, fid, value) => {
                crate::prebuild_v2::note_queue_signal(kind, fid, value);
                if !crate::host::late_signal(fence, value) {
                    crate::fence::set(fence as This, value);
                }
            }
            Job::Present(texture, overlay, shown) => {
                let presenting = Instant::now();
                if let Some((texture, state)) = texture {
                    // (Where its lists were not translated when the title
                    // presented: the state they left it in.)
                    let state = if state == u32::MAX { texture.state.load(Relaxed) } else { state };
                    let over = overlay.as_ref().map(|(ov, ov_state)| {
                        let st = if *ov_state == u32::MAX { ov.state.load(Relaxed) } else { *ov_state };
                        (&ov.texture, st)
                    });
                    super::show_planes(&texture.texture, state, over, shown);
                }
                STATS[PRESENT_BUSY].fetch_add(presenting.elapsed().as_micros() as u64, Relaxed);
                QUEUED.fetch_sub(1, Relaxed);
            }
            #[cfg(test)]
            Job::Test(run) => {
                run();
                QUEUED.fetch_sub(1, Relaxed);
            }
        }
        // (The mark was this submission's alone.)
        crate::port_journal::set_mark(0);
        STATS[BUSY].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    }
}

static LANE: Lane<Job> = Lane::new();

/// Submissions and presents in the line that have not been given to the host
/// yet.
static QUEUED: AtomicU64 = AtomicU64::new(0);

/// Since the last frame-rate line: submissions put in the line, presents, the
/// times they found things in it (the sum of their numbers) and the most; what
/// threads of the title waited, in microseconds, for room in the line, at a
/// present, and for a drain, and the drains; what our thread worked; waits
/// not met at a present.
static STATS: [AtomicU64; 17] = [const { AtomicU64::new(0) }; 17];

/// Microseconds threads of the title waited at presents since the line took
/// them, for `crate::frame_metrics::costs`.
pub(super) fn at_presents_us() -> u64 {
    STATS[AT_PRESENT].load(Relaxed)
}
const RUNS: usize = 0;
const PRESENTS: usize = 1;
const DEPTH: usize = 2;
const DEEPEST: usize = 3;
const ROOM: usize = 4;
const AT_PRESENT: usize = 5;
const DRAINING: usize = 6;
const DRAINS: usize = 7;
const BUSY: usize = 8;
const FORCED: usize = 9;
/// Parts prepared together with the one before them.
const JOINED: usize = 10;
/// Of [`BUSY`], the presents (the copy to the swap chain, the overlay,
/// frame generation's pacing and the host's Present).
const PRESENT_BUSY: usize = 11;
const CLAIMED: usize = 12;
const CLAIM_BUSY: usize = 13;
const CLAIM_WAIT: usize = 14;
const ROUND_SPLITS: usize = 15;
const WAIT_SPLITS: usize = 16;

#[cfg(test)]
pub(super) fn descriptor_claim_counts() -> [u64; 2] {
    [STATS[CLAIMED].load(Relaxed), STATS[CLAIM_BUSY].load(Relaxed)]
}

/// How many submissions may be in the line when a submit call returns
/// (`VICTORY_SUBMIT_DEPTH`; 64: about two frames of the title's).
fn runs_most() -> usize {
    static MOST: OnceLock<usize> = OnceLock::new();
    *MOST.get_or_init(|| number("VICTORY_SUBMIT_DEPTH").unwrap_or(64).max(1))
}

/// How many presents may be in the line when a present call returns
/// (`VICTORY_SUBMIT_FRAMES`; 1: the frame before is sent, this one may not be;
/// 0: both are).
fn frames_most() -> usize {
    static MOST: OnceLock<usize> = OnceLock::new();
    *MOST.get_or_init(|| number("VICTORY_SUBMIT_FRAMES").unwrap_or(1))
}

fn number(name: &str) -> Option<usize> {
    std::env::var(name).ok()?.trim().parse().ok()
}

thread_local! {
    /// This is the thread that does what is in the line.
    static OURS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether submissions are prepared by a thread of ours
/// (`VICTORY_ASYNC_SUBMIT=1`; needs flights with the present sent ahead, as
/// the relay has them, and lists cut at their waits).
pub(super) fn on() -> bool {
    // Diagnostics: on and off while the title runs (`crate::ab`).
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_ASYNC_SUBMIT") {
        return on && started();
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        (std::env::var_os("VICTORY_ASYNC_SUBMIT").is_some_and(|v| v == "1") || crate::list::thin::wanted()) && started()
    })
}

/// The line is about to be left for the way without it: everything in it is
/// done first. (At a present, by the title's thread that submits.)
#[cfg(feature = "diagnostics")]
pub(super) fn leave() {
    LANE.wait_presents(0);
    LANE.drain();
}

/// Starts the thread, once: whether there is one.
fn started() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        if !crate::host::late_free_present() || !super::cuts() {
            tracing::warn!("VICTORY_ASYNC_SUBMIT=1 needs the relay and lists cut at their waits: submissions are prepared by the thread that makes them");
            return false;
        }
        let worker = || {
            use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL};
            // SAFETY: this thread's own priority.
            unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL) };
            crate::cores::keep_on_fast_cores("victory-submit");
            OURS.set(true);
            let ended = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| LANE.serve()));
            if ended.is_err() {
                // Nothing would ever be sent again, and the title's thread
                // would stand at its next present for good.
                crate::host::fail(format_args!("the thread that prepares and sends submissions panicked"));
            }
        };
        match std::thread::Builder::new().name("victory-submit".into()).spawn(worker) {
            Ok(_) => {
                tracing::info!(
                    frames = frames_most(),
                    runs = runs_most(),
                    "submissions are prepared and sent by a thread of ours, not by the thread that submits (VICTORY_ASYNC_SUBMIT=1)"
                );
                true
            }
            Err(e) => {
                tracing::warn!(error = %e, "no thread to prepare submissions: the threads that make them do");
                false
            }
        }
    })
}

/// Submissions in the line that the host has not begun
/// (`crate::host::retire` waits for them too).
pub(super) fn queued() -> u64 {
    QUEUED.load(Relaxed)
}

#[cfg(test)]
pub(super) fn push_test(queue: usize, f: impl FnOnce() + Send + 'static) {
    assert!(on(), "VICTORY_ASYNC_SUBMIT=1 must be active for push_test");
    QUEUED.fetch_add(1, Relaxed);
    LANE.push(queue, [Job::Test(Box::new(f))]);
}

#[cfg(test)]
pub(super) fn drains() -> u64 {
    STATS[DRAINS].load(Relaxed)
}

#[cfg(test)]
pub(super) fn drain_tickets() -> u64 {
    LANE.lock().asked
}

/// The number the line's next entry gets: entries below it were put in
/// before now (`VICTORY_LATE_REFRESH_TRACE`).
#[cfg(feature = "diagnostics")]
pub(super) fn next_number() -> u64 {
    LANE.lock().next
}

/// Something a queue may stand at moved.
pub(super) fn wake() {
    LANE.wake();
}

/// This thread does work the line waits for.
pub(super) fn no_drain_here() {
    OURS.set(true);
}

/// Before something that has to see the submissions made so far sent: they
/// are, as far as they are free to run. Not on our own thread, which is
/// inside one of them.
pub(super) fn drain() {
    if OURS.get() {
        return;
    }
    let began = Instant::now();
    LANE.drain();
    STATS[DRAINING].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
    STATS[DRAINS].fetch_add(1, Relaxed);
}

// Only the opt-in shared SRV path protects an old physical reader once the
// host has issued its recording. The acknowledgement serializes that issue
// with subsequent writes ordered after the caller; it cannot snapshot raw
// guest heap writes, parked work, or other descriptor families.
fn descriptor_claim_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        crate::host::shared_descriptor_readers()
            && std::env::var_os("VICTORY_DESCRIPTOR_QUEUE_CLAIM").is_some_and(|v| v == "1")
    })
}

// A round is a lower bound for scanning the current guest records. Keep
// known different bounds apart without claiming a snapshot of old bytes.
fn keep_descriptor_rounds() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DESCRIPTOR_QUEUE_ROUNDS").is_some_and(|v| v == "1"))
        && crate::port_journal::on()
}

/// A submission of `lists` to queue `this`.
pub(super) fn submit(this: This, lists: &[This]) {
    let queue = this as usize;
    let qid = super::queue_id(queue);
    if crate::list::thin::on() {
        let (recordings, pending_leases) = crate::list::thin::submitted(lists);
        if recordings.is_empty() {
            return;
        }
        // `VICTORY_SUBMIT_TAKE`: the vertex and index bytes as they are now,
        // under a key that the line's entries put below take as their
        // `since` (until this is dropped, at the end of the call).
        let _submitting = crate::submit_take::on()
            .then(|| crate::submit_take::submitted(crate::list::thin::geometry_of(&recordings)))
            .flatten();
        if descriptor_claim_on() && !OURS.get() && recordings.iter().all(|r| r.done()) {
            let backs: Vec<_> = recordings.iter().map(|r| r.back()).collect();
            if first_cut(&backs) == backs.len() {
                submit_jobs(queue, jobs_of(this, qid, &backs, backs.len()), true);
                drop(pending_leases);
                return;
            }
        }
        let before = QUEUED.fetch_add(1, Relaxed);
        STATS[DEPTH].fetch_add(before, Relaxed);
        STATS[DEEPEST].fetch_max(before + 1, Relaxed);
        LANE.push(queue, [Job::Lists(queue, qid, recordings, pending_leases)]);
        room(before + 1);
        return;
    }
    let first = first_cut(lists);
    submit_jobs(queue, jobs_of(this, qid, lists, first), first == lists.len());
}

fn submit_jobs(queue: usize, mut jobs: Vec<Job>, uncut: bool) {
    let runs = jobs.iter().filter(|j| j.runs()).count() as u64;
    let before = QUEUED.fetch_add(runs, Relaxed);
    STATS[RUNS].fetch_add(runs, Relaxed);
    STATS[DEPTH].fetch_add(before, Relaxed);
    STATS[DEEPEST].fetch_max(before + runs, Relaxed);
    if uncut
        && descriptor_claim_on()
        && !OURS.get()
        && matches!(jobs.as_slice(), [Job::Run(_, _, lists, _)] if lists.iter().any(|list| list.host().has_title_readers()))
    {
        let job = jobs.pop().unwrap();
        let began = Instant::now();
        if let Some(number) = LANE.push_claimable(queue, job) {
            LANE.wait_issued(number);
            STATS[CLAIMED].fetch_add(1, Relaxed);
            STATS[CLAIM_WAIT].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
            return;
        }
        STATS[CLAIM_BUSY].fetch_add(1, Relaxed);
    } else {
        LANE.push(queue, jobs);
    }
    room(before + runs);
}

/// Waits for room in the line, with `queued` submissions in it.
fn room(queued: u64) {
    if queued > runs_most() as u64 {
        let began = Instant::now();
        let _waiting = crate::timeline::span("a submission waits for room in the line");
        let _stall = crate::stall::enter(crate::stall::what::TITLE_ROOM, 0, 0);
        LANE.wait_runs(runs_most());
        let us = began.elapsed().as_micros() as u64;
        STATS[ROOM].fetch_add(us, Relaxed);
        crate::spikes::add(crate::spikes::k::TITLE_ROOM, us);
    }
}

fn first_cut(lists: &[This]) -> usize {
    lists.iter().position(|&l| crate::list::cut_list(l)).unwrap_or(lists.len())
}

/// What a submission of `lists` is in the line. In one piece up to its
/// `first` list that waits for a memory value, then part by part.
fn jobs_of(this: This, qid: u32, lists: &[This], first: usize) -> Vec<Job> {
    let queue = this as usize;
    #[cfg(feature = "diagnostics")]
    crate::capture::op(queue, || {
        let named: Vec<String> = lists
            .iter()
            .map(|&l| match crate::list::recording_address(l) {
                Some(address) => format!("{address:#x}"),
                None => format!("title {l:?}"),
            })
            .collect();
        format!(
            "SUBMIT queue kind {} lists {named:?} to the line (the first {first} in one piece)",
            super::queue(this).kind
        )
    });
    let mut jobs: Vec<Job> = Vec::new();
    if first > 0 {
        let (taken, order) = crate::list::detach(&lists[..first]);
        jobs.push(Job::Run(queue, qid, taken, order));
    }
    if first < lists.len() {
        for (waits, taken, order) in crate::list::detach_parts(&lists[first..]) {
            jobs.extend(waits.into_iter().map(Job::Value));
            jobs.push(Job::Run(queue, qid, taken, order));
        }
    }
    jobs
}

/// A signal of queue `this`: behind what it has in the line; if that is
/// nothing, behind the flights in the air, or now.
pub(super) fn signal(this: This, fence: This, value: u64) {
    let kind = super::queue_id(this as usize);
    let fid = crate::fence::fence_id(fence);
    let fence = fence as usize;
    LANE.push_behind(this as usize, false, Job::Signal(kind, fence, fid, value), || {
        crate::prebuild_v2::note_queue_signal(kind, fid, value);
        if !crate::host::late_signal(fence, value) {
            crate::fence::set(fence as This, value);
        }
    });
}

/// Queue `this` waits for `fence`: nothing if it has nothing in the line and
/// the fence is there already.
pub(super) fn wait(this: This, fence: This, value: u64) {
    let kind = super::queue_id(this as usize);
    let fid = crate::fence::fence_id(fence);
    let fence_addr = fence as usize;
    let always = crate::fence::completed(fence) < value;
    LANE.push_behind(this as usize, always, Job::Wait(kind, fence_addr, fid, value), || {
        crate::prebuild_v2::note_queue_wait(kind, fid, value);
    });
}

/// A present on queue `this` of `texture`, in the state the lists recorded so
/// far leave it in.
pub(super) fn present(
    this: This,
    texture: Option<(std::sync::Arc<crate::resource::HostTexture>, u32)>,
    overlay: Option<(std::sync::Arc<crate::resource::HostTexture>, u32)>,
    shown: super::Shown,
) {
    QUEUED.fetch_add(1, Relaxed);
    STATS[PRESENTS].fetch_add(1, Relaxed);
    LANE.push(this as usize, [Job::Present(texture, overlay, shown)]);
    let began = Instant::now();
    let _waiting = crate::timeline::span("a present waits for the one before it to be sent");
    let _stall = crate::stall::enter(crate::stall::what::TITLE_PRESENT, 0, 0);
    LANE.wait_presents(frames_most());
    let us = began.elapsed().as_micros() as u64;
    STATS[AT_PRESENT].fetch_add(us, Relaxed);
    crate::spikes::add(crate::spikes::k::TITLE_PRESENT, us);
}

/// For the frame-rate line.
pub(super) fn line(frames: f64) {
    let s: Vec<f64> = STATS.iter().map(|s| s.swap(0, Relaxed) as f64).collect();
    let ms = |i: usize| s[i] / 1000.0 / frames;
    tracing::info!(
        "submissions prepared by a thread of ours, per frame (VICTORY_ASYNC_SUBMIT): {:.1} in {:.1} presents, {:.1} in the line \
         when one was added (at most {:.0}); that thread worked {:.1} ms (of it {:.1} ms presenting, {:.1} ms after the \
         submissions were sent: the line, the waits after sending and the lists given back; {:.1} ms waiting for other threads' \
         askings before the submissions' own; \
         {}); threads of the title waited {:.1} ms for room in the \
         line, {:.1} ms at presents, {:.1} ms in {:.1} drains; waits not met at a present {:.2}; {:.1} of the \
         submissions were prepared together with the one before them (VICTORY_JOIN_PARTS)",
        s[RUNS] / frames,
        s[PRESENTS] / frames,
        s[DEPTH] / s[RUNS].max(1.0),
        s[DEEPEST],
        ms(BUSY),
        ms(PRESENT_BUSY),
        crate::host::take_after_send_us() as f64 / 1000.0 / frames,
        crate::watch::take_hold_all_us() as f64 / 1000.0 / frames,
        {
            let t: Vec<f64> = crate::host::PRESENT_THREAD_STATS.iter().map(|s| s.swap(0, Relaxed) as f64).collect();
            if crate::host::present_thread() {
                format!(
                    "presents on their own thread (VICTORY_PRESENT_THREAD=1): {:.1} a frame, {:.1} ms a frame in them, {:.1} ms a frame waited for before sending",
                    t[0] / frames,
                    t[1] / 1000.0 / frames,
                    t[2] / 1000.0 / frames
                )
            } else {
                String::from("presents made by this thread (VICTORY_PRESENT_THREAD=0)")
            }
        },
        ms(ROOM),
        ms(AT_PRESENT),
        ms(DRAINING),
        s[DRAINS] / frames,
        s[FORCED] / frames,
        s[JOINED] / frames
    );
    if keep_descriptor_rounds() {
        tracing::info!(
            round_splits_per_frame = s[ROUND_SPLITS] / frames,
            cpu_wait_splits_per_frame = s[WAIT_SPLITS] / frames,
            "descriptor prep batches split at journal boundaries"
        );
    }
    if descriptor_claim_on() {
        tracing::info!(
            issued_per_frame = s[CLAIMED] / frames,
            busy_per_frame = s[CLAIM_BUSY] / frames,
            issue_wait_ms_per_frame = ms(CLAIM_WAIT),
            "idle-lane descriptor reader issue acknowledgements"
        );
    }
}

/// Test-only helper verifying `Job::take_along` and `Job::matches_queue_id` never
/// coalesce jobs carrying distinct queue IDs even when sharing a recycled raw
/// queue pointer (R4-2).
#[cfg(test)]
pub(super) fn test_take_along_rejects_mismatched_queue_ids() {
    let dummy_addr = 0x1234_5678usize;
    assert!(Job::matches_queue_id(16, &Job::Signal(16, dummy_addr, 9, 1)));
    assert!(!Job::matches_queue_id(16, &Job::Signal(17, dummy_addr, 9, 1)));
    assert!(Job::matches_queue_id(16, &Job::Wait(16, dummy_addr, 9, 1)));
    assert!(!Job::matches_queue_id(16, &Job::Wait(17, dummy_addr, 9, 1)));
    assert!(Job::matches_queue_id(
        16,
        &Job::Run(dummy_addr, 16, Vec::new(), Vec::new()),
    ));
    assert!(!Job::matches_queue_id(
        16,
        &Job::Run(dummy_addr, 17, Vec::new(), Vec::new()),
    ));

    let mut job = Job::Run(dummy_addr, 16, Vec::new(), Vec::new());
    assert!(job.take_along(Job::Signal(17, dummy_addr, 9, 1), false).is_err());
    assert!(job.take_along(Job::Wait(17, dummy_addr, 9, 1), false).is_err());
    assert!(job.take_along(Job::Run(dummy_addr, 17, Vec::new(), Vec::new()), false).is_err());
    assert!(matches!(job, Job::Run(_, 16, _, _)));

    if crate::host::joins().0 >= 2 {
        assert!(job.take_along(Job::Signal(16, dummy_addr, 9, 1), false).is_ok());
        assert!(!Job::matches_queue_id(16, &job));
        assert!(job.take_along(Job::Signal(17, dummy_addr, 9, 1), false).is_err());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    type Log = Arc<Mutex<Vec<String>>>;

    /// A job of a test: what it stands at, and what it does.
    enum T {
        /// Stands until the fence has the value.
        Wait(usize, u64),
        /// Unfolds only when the fence has the value.
        Folded(Box<T>, usize, u64),
        Run(&'static str, Log),
        /// Runs once the gate is open: a submission that takes long.
        Slow(&'static str, Log, Arc<(Mutex<bool>, Condvar)>),
        Signal(usize, u64, Log),
        Present(&'static str, Log),
        /// Takes others of its kind, waits that are met, and signals along.
        Group(Vec<&'static str>, Log, Vec<(usize, u64)>),
    }

    impl Work for T {
        type Ask = (usize, u64);
        fn ask(&self) -> Option<(usize, u64)> {
            match self {
                &T::Wait(fence, value) | &T::Folded(_, fence, value) => Some((fence, value)),
                _ => None,
            }
        }
        fn met(ask: &(usize, u64)) -> bool {
            crate::fence::completed(ask.0 as This) >= ask.1
        }
        fn shows(&self) -> bool {
            matches!(self, T::Present(..))
        }
        fn runs(&self) -> bool {
            matches!(self, T::Run(..) | T::Slow(..) | T::Group(..) | T::Folded(..))
        }
        fn folded(&self) -> bool {
            matches!(self, T::Folded(..))
        }
        fn unfold(self) -> Vec<T> {
            match self {
                T::Folded(job, ..) => vec![*job],
                job => vec![job],
            }
        }
        fn take_along(&mut self, next: T, keep_rounds: bool) -> Result<bool, T> {
            let T::Group(names, _, signals) = self else {
                return Err(next);
            };
            match next {
                T::Group(more, ..) if names.len() < 3 => {
                    names.extend(more);
                    Ok(true)
                }
                T::Wait(f, v) => {
                    let cpu_met = crate::fence::completed(f as This) >= v;
                    if keep_rounds && cpu_met || !cpu_met && !signals.contains(&(f, v)) {
                        Err(T::Wait(f, v))
                    } else {
                        Ok(false)
                    }
                }
                T::Signal(f, v, _) => {
                    signals.push((f, v));
                    Ok(false)
                }
                other => Err(other),
            }
        }
        fn go(self, forced: bool) {
            match self {
                T::Wait(..) => {
                    if forced {
                        FORCED_HERE.with(|f| f.set(f.get() + 1));
                    }
                }
                T::Folded(..) => panic!("a folded job must unfold before running"),
                T::Run(name, log) | T::Present(name, log) => log.lock().unwrap().push(name.into()),
                T::Slow(name, log, gate) => {
                    let mut open = gate.0.lock().unwrap();
                    while !*open {
                        open = gate.1.wait(open).unwrap();
                    }
                    log.lock().unwrap().push(name.into());
                }
                T::Signal(fence, value, log) => {
                    log.lock().unwrap().push(format!("signal {value}"));
                    crate::fence::set(fence as This, value);
                }
                T::Group(names, log, signals) => {
                    log.lock().unwrap().push(names.join("+"));
                    for (fence, value) in signals {
                        crate::fence::set(fence as This, value);
                    }
                }
            }
        }
        fn mark_now() -> u64 {
            NOW.get()
        }
        fn keep_descriptor_rounds() -> bool {
            KEEP_ROUNDS.get()
        }
        fn mark_later() -> u64 {
            LATER.get()
        }
        fn marked(&mut self, mark: u64) {
            let name = match self {
                T::Run(name, _) | T::Slow(name, ..) => name.to_string(),
                T::Group(names, ..) => names.join("+"),
                _ => "?".into(),
            };
            MARKS.with(|m| m.borrow_mut().push((name, mark)));
        }
    }

    thread_local! {
        static FORCED_HERE: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
        /// What [`Work::mark_now`] and [`Work::mark_later`] give in a test.
        static NOW: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
        static KEEP_ROUNDS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        static LATER: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
        /// The marks submissions were done with, by name.
        static MARKS: std::cell::RefCell<Vec<(String, u64)>> = const { std::cell::RefCell::new(Vec::new()) };
    }

    /// Renderer port #7: a submission is done with the mark taken when it
    /// was put in the line, or, behind a wait of its queue, at least the one
    /// taken when that wait went (what is behind a wait may be written only
    /// before it is met); one taken along with others, the highest of all.
    #[test]
    fn a_submission_needs_what_was_written_before_it_and_its_queues_waits() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        let run = |name| T::Run(name, log.clone());
        NOW.set(5);
        lane.push(1, [run("a")]);
        NOW.set(6);
        lane.push(1, [T::Wait(f, 1), run("b")]);
        look(&lane);
        assert_eq!(MARKS.take(), [("a".to_string(), 5)], "b stands at its wait");
        // The wait is met later; what b reads may have been written just
        // before that.
        LATER.set(9);
        crate::fence::set(f as This, 1);
        look(&lane);
        assert_eq!(MARKS.take(), [("b".to_string(), 9)]);
        // Another queue went past no wait; this one did, for good.
        NOW.set(7);
        lane.push(2, [run("c")]);
        NOW.set(3);
        lane.push(1, [run("d")]);
        look(&lane);
        assert_eq!(MARKS.take(), [("c".to_string(), 7), ("d".to_string(), 9)]);
        // Taken along: a met wait between two parts raises them both.
        let part = |name| T::Group(vec![name], log.clone(), Vec::new());
        NOW.set(10);
        LATER.set(12);
        lane.push(3, [part("x"), T::Wait(f, 1), part("y")]);
        look(&lane);
        assert_eq!(MARKS.take(), [("x+y".to_string(), 12)]);
        // A present is no submission: it is told no mark.
        lane.push(3, [T::Present("present", log.clone())]);
        look(&lane);
        assert!(MARKS.take().is_empty());
        assert_eq!(*log.lock().unwrap(), ["a", "b", "c", "d", "x+y", "present"]);
    }

    #[test]
    fn queued_descriptor_rounds_separate_ready_work_and_cpu_waits() {
        KEEP_ROUNDS.set(true);
        let lane = Lane::new();
        let log: Log = Default::default();
        let ready = fence();
        crate::fence::set(ready as This, 1);
        let part = |name| T::Group(vec![name], log.clone(), Vec::new());
        NOW.set(5);
        lane.push(1, [part("a")]);
        NOW.set(6);
        lane.push(1, [T::Folded(Box::new(part("b")), ready, 1), part("c")]);
        lane.push(1, [T::Wait(ready, 1), part("d")]);
        NOW.set(8);
        lane.push(1, [part("e")]);
        LATER.set(9);

        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["a", "b+c", "d+e"]);
        assert_eq!(MARKS.take(), [("a".to_string(), 5), ("b+c".to_string(), 6), ("d+e".to_string(), 9)]);
        assert!(lane.lock().items.is_empty());
    }

    #[test]
    fn claimed_recording_issues_alone_before_later_same_queue_work() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let part = |name| T::Group(vec![name], log.clone(), Vec::new());
        let claimed = lane.push_claimable(1, part("claimed")).expect("idle lane");
        lane.push(1, [part("next")]);

        assert_eq!(lane.lock().issued, 0);
        let limit = lane.lock().next;
        assert!(lane.step(limit));
        assert_eq!(lane.lock().issued, claimed + 1);
        lane.wait_issued(claimed);
        assert_eq!(*log.lock().unwrap(), ["claimed"]);
        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["claimed", "next"]);
    }

    #[test]
    fn claim_leaves_work_untouched_when_another_queue_is_parked() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        lane.push(1, [T::Wait(f, 1)]);
        assert_eq!(lane.push_claimable(2, T::Run("other", log.clone())), None);

        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["other"]);
        assert_eq!(lane.lock().issued, 0);
        assert_eq!(lane.lock().items.len(), 1);
        crate::fence::set(f as This, 1);
        look(&lane);
        assert!(lane.lock().items.is_empty());
    }

    fn fence() -> usize {
        let mut f = std::ptr::null();
        assert_eq!(crate::fence::create(std::ptr::null(), 0, 0, &crate::fence::FENCE_IIDS[0], &mut f), super::super::S_OK);
        f as usize
    }

    fn value(f: usize) -> u64 {
        crate::fence::completed(f as This)
    }

    fn look(lane: &Lane<T>) {
        let limit = lane.lock().next;
        lane.look(limit);
    }

    /// A queue's order is kept, a wait for another queue's signal holds only
    /// what is behind it on its own queue, and the oldest goes first.
    #[test]
    fn queues_keep_their_order_and_wait_for_each_others_fences() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        let run = |name| T::Run(name, log.clone());
        // The compute queue waits for what the graphics queue signals later.
        lane.push(2, [T::Wait(f, 1), run("compute")]);
        lane.push(1, [run("draw 1")]);
        lane.push_behind(1, false, T::Signal(f, 1, log.clone()), || panic!("the queue is not empty"));
        lane.push(1, [run("draw 2")]);
        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["draw 1", "signal 1", "compute", "draw 2"]);
        assert_eq!(value(f), 1);
        // Nothing in the line: a signal is at once.
        let mut done = false;
        lane.push_behind(1, false, T::Signal(f, 2, log.clone()), || done = true);
        assert!(done);
    }

    /// A submission takes what follows it in its queue along, up to what it
    /// cannot take, which stays at its place; the counts come out even.
    #[test]
    fn submissions_take_those_behind_them_along() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        let part = |name| T::Group(vec![name], log.clone(), Vec::new());
        lane.push(1, [part("a"), T::Wait(f, 0), part("b")]);
        lane.push(2, [part("other queue"), T::Wait(f, 1), part("behind a's signal")]);
        lane.push(1, [T::Signal(f, 1, log.clone()), T::Wait(f, 1), part("c"), part("d")]);
        lane.push(1, [T::Wait(f, 9), part("held"), T::Present("present", log.clone()), part("next frame")]);
        // What came after the look was asked for is not touched.
        let limit = lane.lock().next;
        lane.push(1, [part("later")]);
        lane.look(limit);
        assert_eq!(
            *log.lock().unwrap(),
            ["a+b+c", "other queue+behind a's signal", "d", "held", "present", "next frame"],
            "{:?}",
            lane.lock().items.len()
        );
        look(&lane);
        assert_eq!(log.lock().unwrap().last().unwrap(), "later");
        let state = lane.lock();
        assert_eq!((state.presents, state.runs, state.items.len()), (0, 0, 0));
    }

    /// A wait that nothing meets holds its queue until a present, which
    /// comes behind everything given before it and before what comes after.
    #[test]
    fn a_present_goes_behind_everything_before_it_met_or_not() {
        let lane = Lane::new();
        let log: Log = Default::default();
        let f = fence();
        let run = |name| T::Run(name, log.clone());
        lane.push(2, [T::Wait(f, 9), run("held")]);
        lane.push(1, [run("draw")]);
        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["draw"], "the wait holds its queue and no other");
        lane.push(1, [T::Present("present", log.clone())]);
        lane.push(1, [run("next frame")]);
        lane.push(2, [T::Wait(f, 10), run("held again")]);
        look(&lane);
        assert_eq!(*log.lock().unwrap(), ["draw", "held", "present", "next frame"]);
        assert_eq!(FORCED_HERE.get(), 1);
        // The second wait is met by a signal of the CPU.
        crate::fence::set(f as This, 10);
        look(&lane);
        assert_eq!(log.lock().unwrap().last().unwrap(), "held again");
        assert_eq!(FORCED_HERE.get(), 1);
        let state = lane.lock();
        assert_eq!((state.presents, state.runs, state.items.len()), (0, 0, 0));
    }

    /// With the thread: a fence behind a submission is not reached before the
    /// submission has been done, presents hold the title back a frame later,
    /// and a drain comes back when everything was done.
    #[test]
    fn the_title_goes_on_and_is_told_in_order() {
        let lane: &'static Lane<T> = Box::leak(Box::new(Lane::new()));
        std::thread::spawn(|| lane.serve());
        let log: Log = Default::default();
        let f = fence();
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        lane.push(1, [T::Slow("slow", log.clone(), gate.clone())]);
        lane.push_behind(1, false, T::Signal(f, 1, log.clone()), || panic!("behind the submission"));
        lane.push(1, [T::Present("present 1", log.clone())]);
        // One present may be in the line: this returns with it there.
        lane.wait_presents(1);
        assert_eq!(value(f), 0);
        assert!(log.lock().unwrap().is_empty());
        // A fence behind a submission being done (no longer in the line).
        while lane.lock().running.is_none() {
            std::thread::yield_now();
        }
        lane.push(1, [T::Run("second", log.clone())]);
        lane.push(1, [T::Present("present 2", log.clone())]);
        let opener = {
            let gate = gate.clone();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(20));
                *gate.0.lock().unwrap() = true;
                gate.1.notify_all();
            })
        };
        lane.wait_presents(1);
        assert!(value(f) == 1, "the first frame was done");
        lane.drain();
        assert_eq!(*log.lock().unwrap(), ["slow", "signal 1", "present 1", "second", "present 2"]);
        opener.join().unwrap();
        // A wait the CPU meets without telling anybody; a drain does not
        // stand at it.
        lane.push(1, [T::Wait(f, 5), T::Run("after the wait", log.clone())]);
        lane.drain();
        assert_eq!(log.lock().unwrap().len(), 5);
        lane.wait_runs(0);
        crate::fence::set(f as This, 5);
        while log.lock().unwrap().len() < 6 {
            std::thread::yield_now();
        }
    }
}
