//! A list's refresh steps folded per copy when the list is closed
//! (`VICTORY_LIST_FOLD=1`; off by default; `VICTORY_AB` may turn it,
//! diagnostics builds).
//!
//! Why: at the boats a frame's lists hold some 28,000 refresh steps of some
//! 4,500 copies (sessions 2 and 5 of 2026-12-02), and the submitting thread
//! walks every one of them several times for each submission, a table asked
//! by the copy's address each time: for what to ask the write watch about
//! ([`super::Host::submit`]), for the copies flights' shaders may be writing
//! ([`super::stale_under_flights`]), for the spans brought up to date in
//! front ([`super::Batch::refresh_front`]) and once more among the steps
//! ([`super::Batch::add`]). That thread works 20 ms of a 25 ms frame there.
//! Every one of those walks only wants, per copy, the span of what the list
//! refreshes of it (the front: up to the list's first write of it by
//! shaders). So the list says that once, where it is closed: on the thread
//! that recorded it, with thin lists one of those that translate, beside
//! the submitting thread and not on it.
//!
//! What stays as it was: the steps themselves, their order, and everything
//! that is done for them. A fold is of the steps as they were at the close;
//! a list whose steps were added to since ([`Fold::of_these`]) is walked as
//! before, as is every list with the switch off, whenever it was closed.

use super::{Batch, ByCopy, Deferred, HostList, ListFront, Step, Touch, fold_touches, prep_pipeline};
use crate::shadow::Shadow;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Whether lists are folded at their close and the folds taken at
/// submission. Safe to turn at any moment: a list closed while it was off
/// has no fold and is walked, one closed while it was on keeps a fold that
/// is not looked at while it is off.
pub(super) fn on() -> bool {
    crate::asked!("VICTORY_LIST_FOLD") || crate::prebuild_v2::on()
}

/// Since the last line ([`take`]): lists folded at their close, their
/// steps, the copies those came to, nanoseconds of the folding (on the
/// closing threads); lists' refreshes taken from a fold at submission, and
/// walked step by step with the switch on (no fold, or steps added since);
/// lists' fronts taken from a fold, and made from the steps with the switch
/// on; refresh steps passed over among the steps as covered by the front
/// ([`super::Batch::covered`]).
static COUNTS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

const FOLDED: usize = 0;
const STEPS: usize = 1;
const COPIES: usize = 2;
const NS: usize = 3;
const TAKEN: usize = 4;
const WALKED: usize = 5;
const FRONTS: usize = 6;
const FRONTS_WALKED: usize = 7;
const PASSED: usize = 8;

/// Refresh steps passed over among a list's steps ([`super::Batch::covered`]).
pub(super) fn passed(n: u64) {
    if n > 0 {
        COUNTS[PASSED].fetch_add(n, Relaxed);
    }
}

/// For the frame's transfer line (`crate::xfer`), per frame.
pub(crate) fn line(frames: f64) -> String {
    let c = COUNTS.each_ref().map(|c| c.swap(0, Relaxed) as f64 / frames.max(1.0));
    format!(
        "lists' refreshes folded per copy at their close (VICTORY_LIST_FOLD, {} now): {:.1} lists a frame, {:.0} steps to {:.0} copies' spans, \
         {:.2} ms on the closing threads; at submission {:.1} lists' refreshes taken folded and {:.1} walked for want of a fold, \
         {:.1} lists' fronts taken folded and {:.1} made from the steps, {:.0} refresh steps passed over as covered by the front",
        if on() { "on" } else { "off" },
        c[FOLDED],
        c[STEPS],
        c[COPIES],
        c[NS] / 1e6,
        c[TAKEN],
        c[WALKED],
        c[FRONTS],
        c[FRONTS_WALKED],
        c[PASSED]
    )
}

/// What a closed list refreshes, per copy.
pub(super) struct Fold {
    /// How many steps the list had when this was made: with another number
    /// the fold is of other steps, and not taken.
    steps: usize,
    /// The copies it refreshes, in the order of their first refresh, each
    /// with the span of all its refreshes (from, to).
    all: Vec<(Arc<Shadow>, usize, usize)>,
    /// [`fold_touches`] of its refreshes and its shaders' writes: what
    /// [`super::list_front`] gives [`super::join_fronts`].
    touches: Vec<(usize, usize, usize, bool)>,
    /// Where its texture steps are.
    textures: Vec<usize>,
    commit: Option<Compact>,
}

#[derive(Clone)]
struct Compact {
    indices: Arc<[usize]>,
    skipped: u64,
    #[cfg(feature = "diagnostics")]
    bytes: u64,
}

pub(super) struct CommitSteps {
    positions: std::ops::Range<usize>,
    compact: Option<Compact>,
}

impl Iterator for CommitSteps {
    type Item = usize;

    fn next(&mut self) -> Option<usize> {
        let i = self.positions.next()?;
        Some(self.compact.as_ref().map_or(i, |compact| compact.indices[i]))
    }
}

impl CommitSteps {
    #[cfg(feature = "diagnostics")]
    pub(super) fn skipped(&self) -> (u64, u64) {
        self.compact.as_ref().map_or((0, 0), |compact| (compact.skipped, compact.bytes))
    }
}

impl Compact {
    /// Keep original step indices. The front can cover this whole list
    /// through a shader declaration, but a title writer resets coverage.
    fn of(steps: &[Step]) -> Option<Self> {
        let mut indices = Vec::new();
        let mut skipped = 0;
        #[cfg(feature = "diagnostics")]
        let mut bytes = 0;
        for (i, step) in steps.iter().enumerate() {
            match step {
                Step::Copy(..) | Step::Placed(_) | Step::Run(_) => return None,
                Step::Refresh(_, _, len) if *len != 0 => {
                    skipped += 1;
                    #[cfg(feature = "diagnostics")]
                    { bytes += *len as u64; }
                }
                _ => indices.push(i),
            }
        }
        (skipped > 0).then(|| Self {
            indices: indices.into(),
            skipped,
            #[cfg(feature = "diagnostics")]
            bytes,
        })
    }
}

pub(super) fn commit_steps(deferred: &Deferred, batch: &Batch, pipeline: bool) -> CommitSteps {
    let mut walk = CommitSteps { positions: 0..deferred.copies.len(), compact: None };
    if batch.front && pipeline
        && let Some(fold) = deferred.fold.as_ref().filter(|f| f.of_these(&deferred.copies))
        && let Some(compact) = &fold.commit
        && compact.skipped >= 8.max(2 * fold.all.len() as u64)
        && fold.all.iter().all(|(shadow, from, to)| batch.covers(Arc::as_ptr(shadow) as usize, *from, *to))
    {
        walk.positions.end = compact.indices.len();
        walk.compact = Some(compact.clone());
        prep_pipeline::compacted(compact.skipped);
    }
    walk
}

/// Per copy (by `key`) the span of its refreshes, in the order of their
/// first: (key, the first one's `copy`, from, to). Any walk that takes a
/// copy's refreshes together (the lowest start, the highest end) and looks
/// at a copy when it first meets it finds the same in these as in the
/// refreshes themselves (`tests`).
fn per_copy<C>(refreshes: impl Iterator<Item = (usize, C, usize, usize)>) -> Vec<(usize, C, usize, usize)> {
    let mut at: ByCopy<usize> = ByCopy::default();
    let mut spans: Vec<(usize, C, usize, usize)> = Vec::new();
    let mut last = usize::MAX;
    for (key, copy, from, to) in refreshes {
        // (Most come several times on end.)
        let i = if spans.get(last).is_some_and(|s| s.0 == key) {
            last
        } else {
            match at.get(&key) {
                Some(&i) => i,
                None => {
                    at.insert(key, spans.len());
                    spans.push((key, copy, from, to));
                    last = spans.len() - 1;
                    continue;
                }
            }
        };
        last = i;
        let s = &mut spans[i];
        (s.2, s.3) = (s.2.min(from), s.3.max(to));
    }
    spans
}

impl Fold {
    /// Of `steps`, a list's as it is closed.
    pub(super) fn of(steps: &[Step], plan: bool) -> Fold {
        let all = per_copy(steps.iter().filter_map(|step| match step {
            Step::Refresh(shadow, from, len) => Some((Arc::as_ptr(shadow) as usize, shadow, *from, *from + *len)),
            _ => None,
        }))
        .into_iter()
        .map(|(_, shadow, from, to)| (shadow.clone(), from, to))
        .collect();
        let touches = fold_touches(steps.iter().filter_map(|step| match step {
            Step::Refresh(shadow, from, len) => Some(Touch::Refresh(Arc::as_ptr(shadow) as usize, *from, *from + *len)),
            Step::GpuWrite(shadow, ..) => Some(Touch::Write(Arc::as_ptr(shadow) as usize)),
            _ => None,
        }));
        let textures = steps.iter().enumerate().filter(|(_, step)| matches!(step, Step::Texture(_))).map(|(i, _)| i).collect();
        let commit = plan.then(|| Compact::of(steps)).flatten();
        Fold { steps: steps.len(), all, touches, textures, commit }
    }

    /// Whether it is of `steps` still (nothing takes a step out of a closed
    /// list or changes one; what is put in makes them more).
    fn of_these(&self, steps: &[Step]) -> bool {
        self.steps == steps.len()
    }

    /// What [`super::list_front`] makes of the steps this is of.
    fn front(&self, steps: &[Step], textures: bool) -> ListFront {
        let staged = self
            .textures
            .iter()
            .filter_map(|&i| match steps.get(i) {
                // (Whether it is left out is known now, not at the close.)
                Some(Step::Texture(upload)) if textures && !upload.left_out() => Some(upload.staging.clone()),
                _ => None,
            })
            .collect();
        ListFront {
            copies: self.touches.clone(),
            shadows: self.all.iter().map(|(shadow, ..)| (Arc::as_ptr(shadow) as usize, shadow.clone())).collect(),
            textures: staged,
        }
    }
}

impl HostList {
    /// The list is closed: its refreshes are folded ([`on`]).
    pub(super) fn fold(&self) {
        let pipeline = prep_pipeline::on();
        let list_fold = on();
        if !list_fold && !pipeline {
            return;
        }
        let began = std::time::Instant::now();
        let mut deferred = self.deferred();
        let mut fold = Fold::of(&deferred.copies, pipeline && !list_fold);
        // When LIST_FOLD already pays for the shared summary, charge A2
        // only for its compact commit plan.
        let added = (pipeline && list_fold).then(|| {
            let began = std::time::Instant::now();
            fold.commit = Compact::of(&deferred.copies);
            began.elapsed()
        });
        for (count, n) in [(FOLDED, 1), (STEPS, fold.steps as u64), (COPIES, fold.all.len() as u64)] {
            COUNTS[count].fetch_add(n, Relaxed);
        }
        deferred.fold = Some(fold);
        drop(deferred);
        let elapsed = began.elapsed();
        COUNTS[NS].fetch_add(elapsed.as_nanos() as u64, Relaxed);
        if pipeline {
            prep_pipeline::closed(added.unwrap_or(elapsed));
        }
    }
}

/// Calls `each` with the refreshes of `runs`, in order: a list's refresh
/// steps (copy, address, bytes), or, of a list folded at its close, each
/// copy once with the span of its refreshes ([`per_copy`]).
pub(super) fn refreshes(runs: &[&HostList], pipeline: bool, mut each: impl FnMut(&Arc<Shadow>, usize, usize)) {
    let on = on() || pipeline;
    for list in runs {
        let deferred = list.deferred();
        if on {
            if let Some(fold) = deferred.fold.as_ref().filter(|f| f.of_these(&deferred.copies)) {
                COUNTS[TAKEN].fetch_add(1, Relaxed);
                for (shadow, from, to) in &fold.all {
                    each(shadow, *from, *to - *from);
                }
                continue;
            }
            COUNTS[WALKED].fetch_add(1, Relaxed);
        }
        for step in &deferred.copies {
            if let Step::Refresh(shadow, address, len) = step {
                each(shadow, *address, *len);
            }
        }
    }
}

/// Each list's part of the front ([`super::list_front`]), from its fold
/// where it has one; `None` with the switch off.
pub(super) fn fronts(runs: &[&HostList], textures: bool, pipeline: bool) -> Option<Vec<ListFront>> {
    if !on() && !pipeline {
        return None;
    }
    Some(
        runs.iter()
            .map(|list| {
                let deferred = list.deferred();
                match deferred.fold.as_ref().filter(|f| f.of_these(&deferred.copies)) {
                    Some(fold) => {
                        COUNTS[FRONTS].fetch_add(1, Relaxed);
                        fold.front(&deferred.copies, textures)
                    }
                    None => {
                        COUNTS[FRONTS_WALKED].fetch_add(1, Relaxed);
                        super::list_front(&deferred.copies, textures)
                    }
                }
            })
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::super::{ByCopy, Touch, fold_touches, front_spans, join_keys};
    use super::per_copy;

    #[test]
    fn compact_commit_checks_after_write_coverage_and_keeps_original_indices() {
        use super::{Batch, Deferred, Fold, Step, commit_steps};
        use crate::host::AheadRefresh;
        use crate::shadow::Shadow;
        use std::{ptr, sync::Arc};

        let shadow = Shadow::unbacked(65536, ptr::null_mut(), 65536, false);
        let key = Arc::as_ptr(&shadow) as usize;
        let mut list = Deferred::default();
        list.copies.extend((0..8).map(|_| Step::Refresh(shadow.clone(), 65536, 16)));
        list.copies.push(Step::GpuWrite(shadow.clone(), 65536, 16));
        list.copies.push(Step::Refresh(shadow, 65552, 16));
        list.copies.push(Step::Budget(0, 4));
        list.fold = Some(Fold::of(&list.copies, true));

        let mut batch = Batch { front: true, covered: true, ..Default::default() };
        batch.ahead.insert(key, AheadRefresh { from: 65536, to: 65552, job: 0 });
        assert_eq!(commit_steps(&list, &batch, true).count(), 11);
        batch.ahead.get_mut(&key).unwrap().to = 65568;
        assert_eq!(commit_steps(&list, &batch, true).collect::<Vec<_>>(), [8, 10]);
        assert_eq!(commit_steps(&list, &batch, false).count(), 11);
        list.copies.push(Step::Run(Box::new(|| {})));
        assert_eq!(commit_steps(&list, &batch, true).count(), 12);
        list.fold = Some(Fold::of(&list.copies, true));
        assert_eq!(commit_steps(&list, &batch, true).count(), 12);
    }

    fn random(seed: u64) -> impl FnMut(usize) -> usize {
        let mut seed = seed;
        move |n: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as usize % n
        }
    }

    /// What the submission's walks make of refreshes: per copy the span of
    /// them, and the copies in the order they are first met (the write
    /// watch's ranges, the copies shaders may be writing).
    fn walked(refreshes: impl Iterator<Item = (usize, usize, usize)>) -> (Vec<usize>, ByCopy<(usize, usize)>) {
        let mut order = Vec::new();
        let mut spans: ByCopy<(usize, usize)> = ByCopy::default();
        for (key, from, to) in refreshes {
            let span = spans.entry(key).or_insert_with(|| {
                order.push(key);
                (from, to)
            });
            *span = (span.0.min(from), span.1.max(to));
        }
        (order, spans)
    }

    /// Random submissions of lists: the walks find in the lists' folds, one
    /// after the other, what they find in the lists' refreshes; and with
    /// some of the lists folded and the others not, as when the switch
    /// turns or a list's steps were added to.
    #[test]
    fn a_walk_of_the_folds_finds_what_a_walk_of_the_steps_finds() {
        let mut next = random(0x51ed_270b);
        for round in 0..3000 {
            let lists: Vec<Vec<(usize, usize, usize)>> = (0..1 + next(8))
                .map(|_| {
                    (0..next(40))
                        .map(|_| {
                            let key = 0x1000 * (1 + next(7));
                            let from = next(1000);
                            (key, from, from + next(300))
                        })
                        .collect()
                })
                .collect();
            let want = walked(lists.iter().flatten().copied());
            let folded = |list: &Vec<(usize, usize, usize)>| -> Vec<(usize, usize, usize)> {
                per_copy(list.iter().map(|&(key, from, to)| (key, (), from, to))).into_iter().map(|(key, (), from, to)| (key, from, to)).collect()
            };
            let all = walked(lists.iter().flat_map(folded));
            assert_eq!(all, want, "round {round}");
            let some = walked(lists.iter().enumerate().flat_map(|(n, list)| if (round + n) % 2 == 0 { folded(list) } else { list.clone() }));
            assert_eq!(some, want, "round {round}, every other list folded");
        }
    }

    /// A fold names each copy once, where the list first refreshes it.
    #[test]
    fn a_fold_names_each_copy_once_in_the_order_of_its_first_refresh() {
        let folded = per_copy([(3, 'a', 10, 20), (3, 'b', 5, 12), (1, 'c', 0, 4), (3, 'd', 40, 41), (2, 'e', 7, 7), (1, 'f', 2, 9)].into_iter());
        assert_eq!(folded, [(3, 'a', 5, 41), (1, 'c', 0, 9), (2, 'e', 7, 7)]);
    }

    /// What lets a refresh step be passed over among the steps
    /// ([`super::super::Batch::covered`]): in random submissions (refreshes
    /// and shaders' writes of a few copies, new parts now and then), every
    /// refresh that comes before the submission's first write by shaders
    /// lies inside the span the front brought up to date for its copy; and
    /// the fronts joined from the lists' folds are those spans.
    #[test]
    fn until_a_shader_writes_every_refresh_lies_in_its_copys_front_span() {
        let mut next = random(0x9e37_79b9);
        let mut before_a_write = 0;
        for round in 0..3000 {
            let lists = 1 + next(8);
            let copies = 1 + next(6);
            let mut parts = Vec::new();
            let mut whole: Vec<(usize, Option<(usize, usize)>)> = Vec::new();
            let mut touches: Vec<Touch> = Vec::new();
            let mut folds = Vec::new();
            for n in 0..lists {
                if n > 0 && next(4) == 0 {
                    parts.push(n);
                    touches.push(Touch::Part);
                }
                let mut mine = Vec::new();
                for _ in 0..next(12) {
                    let key = 0x1000 * (1 + next(copies));
                    if next(9) == 0 {
                        whole.push((key, None));
                        touches.push(Touch::Write(key));
                        mine.push(Touch::Write(key));
                    } else {
                        let from = next(100);
                        let to = from + 1 + next(50);
                        whole.push((key, Some((from, to))));
                        touches.push(Touch::Refresh(key, from, to));
                        mine.push(Touch::Refresh(key, from, to));
                    }
                }
                folds.push(fold_touches(mine.into_iter()));
            }
            let spans = front_spans(touches.into_iter());
            assert_eq!(join_keys(folds.iter().map(|f| f.as_slice()), &parts), spans, "round {round}");
            let ahead: ByCopy<(usize, usize)> = spans.iter().map(|&(key, from, to)| (key, (from, to))).collect();
            for (key, range) in whole {
                let Some((from, to)) = range else {
                    break;
                };
                before_a_write += 1;
                assert!(ahead.get(&key).is_some_and(|&(a, b)| a <= from && to <= b), "round {round}: {key:#x} {from}..{to} of {ahead:?}");
            }
        }
        assert!(before_a_write > 5_000);
    }

    /// What the fold saves the submitting thread, in numbers: a frame of the
    /// boats (200 lists, 28,000 refresh steps of 4,500 copies, most of a
    /// list's on end in a few copies), walked as a submission walks it (the
    /// asking's spans, the copies shaders may be writing, the front's folds,
    /// the steps' own look: four tables asked by address a step), against the
    /// same walks of the lists' folds, with the look among the steps passed
    /// over; and what the folding costs the closing threads.
    #[test]
    #[ignore = "a measurement"]
    fn fold_cost() {
        use std::hint::black_box;
        const LISTS: usize = 200;
        const STEPS: usize = 140;
        const ROUNDS: usize = 41;
        let mut next = random(0x0bad_5eed);
        let frame: Vec<Vec<(usize, usize, usize)>> = (0..LISTS)
            .map(|_| {
                let mut key = 0;
                (0..STEPS)
                    .map(|k| {
                        if k % 6 == 0 {
                            key = 0x7ff6_0000_0000 + 0x140 * next(4500);
                        }
                        let from = 0x1_0000 * next(4096);
                        (key, from, from + 64 + next(4096))
                    })
                    .collect()
            })
            .collect();
        let walks = |lists: &[Vec<(usize, usize, usize)>], among_the_steps: bool| -> usize {
            let mut found = 0;
            // The asking's spans, and the copies shaders may be writing.
            for _ in 0..2 {
                found += walked(lists.iter().flatten().copied()).0.len();
            }
            // The front: each list's touches, then joined.
            let folds: Vec<_> = lists.iter().map(|l| fold_touches(l.iter().map(|&(key, from, to)| Touch::Refresh(key, from, to)))).collect();
            let spans = join_keys(folds.iter().map(|f| f.as_slice()), &[]);
            found += spans.len();
            if among_the_steps {
                let ahead: ByCopy<(usize, usize)> = spans.iter().map(|&(key, from, to)| (key, (from, to))).collect();
                found += lists.iter().flatten().filter(|&&(key, from, to)| ahead.get(&key).is_some_and(|&(a, b)| a <= from && to <= b)).count();
            }
            found
        };
        let fold = |lists: &[Vec<(usize, usize, usize)>]| -> Vec<Vec<(usize, usize, usize)>> {
            lists
                .iter()
                .map(|l| {
                    // (The close makes both: the spans and the touches.)
                    black_box(fold_touches(l.iter().map(|&(key, from, to)| Touch::Refresh(key, from, to))));
                    per_copy(l.iter().map(|&(key, from, to)| (key, (), from, to))).into_iter().map(|(key, (), from, to)| (key, from, to)).collect()
                })
                .collect()
        };
        let folded = fold(&frame);
        let mut ms: [Vec<f64>; 3] = Default::default();
        for _ in 0..ROUNDS {
            let began = std::time::Instant::now();
            black_box(walks(black_box(&frame), true));
            ms[0].push(began.elapsed().as_secs_f64() * 1e3);
            let began = std::time::Instant::now();
            black_box(walks(black_box(&folded), false));
            ms[1].push(began.elapsed().as_secs_f64() * 1e3);
            let began = std::time::Instant::now();
            black_box(fold(black_box(&frame)));
            ms[2].push(began.elapsed().as_secs_f64() * 1e3);
        }
        let median = |v: &mut Vec<f64>| {
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        };
        let [steps, folds, folding] = ms.each_mut().map(median);
        let spans: usize = folded.iter().map(Vec::len).sum();
        println!(
            "FOLD: {} steps in {LISTS} lists, {spans} spans folded; one submission's walks {steps:.3} ms of the steps, {folds:.3} ms of the folds; \
             folding {folding:.3} ms (on the closing threads); medians of {ROUNDS}",
            LISTS * STEPS
        );
        assert!(spans < LISTS * STEPS / 2, "the frame folds to under half its steps");
    }
}
