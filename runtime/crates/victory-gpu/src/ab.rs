//! Diagnostics: switches that change while the title runs, so that one run
//! measures both sides in the same scene. `VICTORY_AB=<seconds>,<switch>[,<switch>..]`:
//! every so many seconds, at a present, the next phase begins; switch number
//! n is on in the phases whose number has bit n, so that all combinations
//! come one after another, again and again. Each phase's frame times are
//! logged at its end (the frames of its first second left out), with the
//! card's memory in use and the process's private bytes then. A switch
//! named here does not go by its own variable any more.

use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

struct Asked {
    seconds: f64,
    switches: Vec<String>,
}

fn parse(text: &str) -> Option<Asked> {
    let mut parts = text.split(',').map(str::trim);
    let seconds = parts.next()?.parse::<f64>().ok().filter(|s| *s > 1.0)?;
    let switches: Vec<String> = parts.filter(|s| !s.is_empty()).map(str::to_string).collect();
    (!switches.is_empty() && switches.len() <= 8).then_some(Asked { seconds, switches })
}

fn asked() -> Option<&'static Asked> {
    static ASKED: OnceLock<Option<Asked>> = OnceLock::new();
    ASKED.get_or_init(|| parse(&std::env::var("VICTORY_AB").ok()?)).as_ref()
}

/// The switches this build reads while it runs (through [`pick`], [`bit`],
/// `toggled!`, `asked!`, `crate::switch::alternates` or `crate::switched`),
/// in the order of the alphabet. Any other name is taken by `VICTORY_AB`
/// and changes nothing: the round before this list was lost to that, with
/// no word in the log. Kept by hand: a switch that is made alternable is
/// added here, or the start's line calls it not read.
const READ: &[&str] = &[
    "VICTORY_ALLOCATOR_SPARES",
    "VICTORY_AMBIENT_DEPTH_PLANE",
    "VICTORY_AMBIENT_TILED",
    "VICTORY_ASK_BETWEEN",
    "VICTORY_ASK_NORESET",
    "VICTORY_ASK_SPREAD",
    "VICTORY_ASYNC_SUBMIT",
    "VICTORY_BACK_RENEW",
    "VICTORY_CACHE_CORES",
    "VICTORY_CARD_COMPARE_EVERY",
    "VICTORY_CARD_DIRTY_QUEUE",
    "VICTORY_COMPILE_BANNER",
    "VICTORY_COPY_BESIDE",
    "VICTORY_COPY_MEMORY_AS_COPY",
    "VICTORY_DEPTH_READ_SAMPLED",
    "VICTORY_DRAW_INPUT_ALIAS",
    "VICTORY_FG_BARS",
    "VICTORY_FG_HUDLESS",
    "VICTORY_FILL_TITLE",
    "VICTORY_GUARD_HOT",
    "VICTORY_GUARD_REST",
    "VICTORY_HOLD_NAMED",
    "VICTORY_INDIRECT_BATCH",
    "VICTORY_INDIRECT_BATCH_LATE",
    "VICTORY_INDIRECT_BATCH_SAFE",
    "VICTORY_INDIRECT_WINDOW",
    "VICTORY_INPLACE_HEAP_HELD",
    "VICTORY_JOIN_BARRIERS",
    "VICTORY_JOIN_COMPARES",
    "VICTORY_JOIN_PARTS",
    "VICTORY_KEEP_CHECKED",
    "VICTORY_KEEP_SHOWN",
    "VICTORY_KNOWN_FAST",
    "VICTORY_LAND_ECHO",
    "VICTORY_LANE_CORE",
    "VICTORY_LIST_FOLD",
    "VICTORY_LIST_VIEWS",
    "VICTORY_MAP_THREADS",
    "VICTORY_MERGE_REFRESHES",
    "VICTORY_METER_THREAD",
    "VICTORY_NO_CACHE_ZEROS",
    "VICTORY_OPEN_ONE_VIEW",
    "VICTORY_PAGE_MAP_ORDER",
    "VICTORY_PARTIAL_NOTICE",
    "VICTORY_PARTIAL_WRITTEN",
    "VICTORY_PASS_SHOWN_ONLY",
    "VICTORY_PICKED_WRITES",
    "VICTORY_PLACED_ORDER",
    "VICTORY_PLACE_COPY_STATES",
    "VICTORY_POOL_SMALL",
    "VICTORY_PORT_CBV_PLACE",
    "VICTORY_PORT_GUARD",
    "VICTORY_PORT_GUARD_PLAN",
    "VICTORY_PORT_JOURNAL",
    "VICTORY_PREP_PIPELINE",
    "VICTORY_PRESENT_THREAD",
    "VICTORY_QUICK_FIND",
    "VICTORY_READY_ONCE",
    "VICTORY_REAPER",
    "VICTORY_RECHECK_ALIASED",
    "VICTORY_RELEASE_LEAVE_ONCE",
    "VICTORY_RETIRE_BY_OWNER",
    "VICTORY_SAME_RECORDS",
    "VICTORY_SAME_VIEW_PUBLISH",
    "VICTORY_SCRATCH_CARD",
    "VICTORY_SECTION_MB",
    "VICTORY_SHOW_NEW_LATER",
    "VICTORY_SIZE_COPY_LATE",
    "VICTORY_SOURCE_RETRY",
    "VICTORY_SPANS_QUICK",
    "VICTORY_STORE_BESIDE",
    "VICTORY_STREAMED_SLOTS",
    "VICTORY_SWEEP_SLICES",
    "VICTORY_SYNC_FINE",
    "VICTORY_SYNC_IN_PLACE",
    "VICTORY_TAKE_PARTS",
    "VICTORY_TEXTURE_HOST_WRITTEN_UNQUEUED",
    "VICTORY_TEXTURE_PASS_MS",
    "VICTORY_TEXTURE_SWEEP_MB",
    "VICTORY_TILES_BY_RESOURCE",
    "VICTORY_TITLE_AFFINITY",
    "VICTORY_UAV_KEEP",
    "VICTORY_UAV_TWINS",
    "VICTORY_UNDER_FUSED",
    "VICTORY_UNDER_IN_ASK",
    "VICTORY_UNDER_WIDE",
    "VICTORY_UPLOAD_AHEAD",
    "VICTORY_UPLOAD_POOL",
    "VICTORY_UP_QUEUE",
    "VICTORY_WC_NO_BACK",
    "VICTORY_WINDOWS_ORDERED",
];

/// Whether this build reads `switch` while it runs ([`READ`]).
fn read(switch: &str) -> bool {
    READ.contains(&switch)
}

/// Says at the first present, once, what `VICTORY_AB` was taken as: the
/// seconds, the switches in the order of their bits and whether each is
/// one this build reads while it runs; a name that is not is warned of,
/// and so is a value that was not taken at all. Without it a run whose
/// switches never changed anything looks like one where they did.
fn say_asked() {
    let Ok(text) = std::env::var("VICTORY_AB") else {
        return;
    };
    let Some(asked) = asked() else {
        tracing::warn!(
            "VICTORY_AB={text:?} is not taken (<seconds over 1>,<switch>[,<switch>..], one to eight switches): no switch alternates in this run"
        );
        return;
    };
    let names: Vec<String> = asked
        .switches
        .iter()
        .enumerate()
        .map(|(n, s)| format!("bit {n} {s} ({})", if read(s) { "read while running" } else { "NOT read while running" }))
        .collect();
    tracing::info!(
        "A/B asked (VICTORY_AB): a phase every {} s, {} phases a round; switches in bit order: {}",
        asked.seconds,
        1u32 << asked.switches.len(),
        names.join(", ")
    );
    for switch in asked.switches.iter().filter(|s| !read(s)) {
        tracing::warn!("VICTORY_AB names {switch}, which is not read while running: its phases will not differ");
    }
}

/// How many counts a phase's line takes the difference of ([`counts`]).
const COUNTS: usize = 30;

/// Counts since the start that a phase's line says the phase's own part
/// of, read once as a phase begins and once as it ends. The sweep's
/// slices (`crate::resource::SLICED`): slices, rounds, looks where a round
/// took the place of a walk of the table, looks that walked it whole,
/// slices put off; the looks and their microseconds
/// (`crate::resource::SWEPT_US`). Releases: waited resources that left
/// their tables once, releases that waited, and of
/// `crate::object::RETIRED_EVER` the goes, their objects and microseconds
/// and the waiting releases' own work, count and microseconds. Indirect
/// executions (`crate::host::INDIRECT_READS_EVER` by `crate::draw::reads`,
/// then `crate::host::STALE_READS_EVER`), which are summed up by the frame
/// line and so up to a second behind. The passes that make textures picked
/// by index ready (`crate::draw::PASS_EVER`): passes, their microseconds,
/// times a slot was put off by the frame's time, slots taken by the bound.
fn counts() -> [u64; COUNTS] {
    let sliced = |i: usize| crate::resource::SLICED[i].load(Relaxed);
    let retired = |i: usize| crate::object::RETIRED_EVER[i].load(Relaxed);
    let mut c = [0; COUNTS];
    c[..14].copy_from_slice(&[
        sliced(0),
        sliced(3),
        sliced(4),
        sliced(5),
        sliced(13),
        crate::resource::SWEPT_US[0].load(Relaxed),
        crate::resource::SWEPT_US[1].load(Relaxed),
        crate::object::LEFT_ONCE.load(Relaxed),
        crate::object::DEFERRALS[1].load(Relaxed),
        retired(0),
        retired(1),
        retired(2),
        retired(4),
        retired(5),
    ]);
    for (i, n) in crate::host::INDIRECT_READS_EVER.iter().enumerate() {
        c[14 + i] = n.load(Relaxed);
    }
    for (i, n) in crate::host::STALE_READS_EVER.iter().enumerate() {
        c[20 + i] = n.load(Relaxed);
    }
    for (i, at) in [0, 1, 3, 4].into_iter().enumerate() {
        c[26 + i] = crate::draw::PASS_EVER[at].load(Relaxed);
    }
    c
}

/// The longest look, go and waiting release's own work since the start, in
/// microseconds: a longest one cannot be taken the difference of, so the
/// phase's line says these as they stand. Then, of the passes that make
/// textures picked by index ready: the most one frame's took, the most
/// slots put off at once, and the longest a slot was put off in frames and
/// in milliseconds (`crate::draw::PASS_EVER`), and the slots put off now
/// with the oldest's frames and milliseconds (`crate::draw::PUT_OFF_NOW`).
fn longest() -> [u64; 10] {
    let passes = |i: usize| crate::draw::PASS_EVER[i].load(Relaxed);
    let waiting = |i: usize| crate::draw::PUT_OFF_NOW[i].load(Relaxed);
    [
        crate::resource::SWEPT_US[2].load(Relaxed),
        crate::object::RETIRED_EVER[3].load(Relaxed),
        crate::object::RETIRED_EVER[6].load(Relaxed),
        passes(2),
        passes(5),
        passes(6),
        passes(7),
        waiting(0),
        waiting(1),
        waiting(2),
    ]
}

/// The end of a phase's line: what `d`, the phase's part of [`counts`],
/// and [`longest`] say. All groups every time, whichever switches change,
/// so that a field is found under the same name in every run.
fn counts_text(d: &[u64; COUNTS], longest: [u64; 10]) -> String {
    use crate::draw::reads::{ALONE, BATCH, BATCHES, LATE, WINDOW, WINDOWS};
    let ms = |us: u64| us as f64 / 1e3;
    let reads = &d[14..20];
    format!(
        "; in this phase (all of it, its first second too): sweep slices {}, rounds {}, looks {} ({:.2} ms each), looks where a round took the place of a walk {}, looks that walked the table whole {}, slices put off {}, longest look since the start {:.1} ms; \
         left their tables once {}, releases that waited {}, goes {} freeing {} objects in {:.1} ms, longest go since the start {:.2} ms, waiting releases' own work {:.1} ms, longest since the start {:.2} ms; \
         indirect (summed up by the frame line, up to a second behind): read a batch {}, batches opened {}, read a batch a dispatch was recorded after {}, read a window clamped before {}, windows clamped ahead {}, clamped alone {}, \
         stale reads proven {} possible {}, batches ended for one {}; passes for textures picked by index {} ({:.2} ms each; the most in one frame since the start {:.1} ms), a frame's time for them (VICTORY_TEXTURE_PASS_MS): slots put off a frame {} times, taken by the bound {}, put off now {} (the oldest {} frames, {} ms), since the start at most {} at once and the longest {} frames, {} ms",
        d[0],
        d[1],
        d[5],
        ms(d[6]) / d[5].max(1) as f64,
        d[2],
        d[3],
        d[4],
        ms(longest[0]),
        d[7],
        d[8],
        d[9],
        d[10],
        ms(d[11]),
        ms(longest[1]),
        ms(d[13]),
        ms(longest[2]),
        reads[BATCH],
        reads[BATCHES],
        reads[LATE],
        reads[WINDOW],
        reads[WINDOWS],
        reads[ALONE],
        d[20] + d[21],
        d[22] + d[23],
        d[24] + d[25],
        d[26],
        ms(d[27]) / d[26].max(1) as f64,
        ms(longest[3]),
        d[28],
        d[29],
        longest[7],
        longest[8],
        longest[9],
        longest[4],
        longest[5],
        longest[6],
    )
}

/// The switches that are on now, a bit each.
static BITS: AtomicU32 = AtomicU32::new(0);

/// Whether `switch` is on now, if it is one of those that change.
pub(crate) fn pick(switch: &str) -> Option<bool> {
    bit(switch).map(on)
}

/// The number of `switch` among those that change.
pub(crate) fn bit(switch: &str) -> Option<u32> {
    Some(asked()?.switches.iter().position(|s| s == switch)? as u32)
}

/// Whether the switch of that number is on now.
pub(crate) fn on(bit: u32) -> bool {
    BITS.load(Relaxed) >> bit & 1 != 0
}

/// What the run has seen of the phase under way.
struct Phase {
    started: std::time::Instant,
    number: u64,
    began: std::time::Instant,
    last: std::time::Instant,
    drawn: u64,
    frames: Vec<f32>,
    draws: u64,
    /// [`counts`] as the phase began.
    counts: [u64; COUNTS],
}

/// A frame over this many ms missed 30 frames a second.
const LONG_MS: f32 = 33.3;

/// The frames' mean, median, nine tenths, 95th and 99th hundredths, and the
/// share of them over [`LONG_MS`], in per cent.
fn summary(frames: &mut [f32]) -> (f32, f32, f32, f32, f32, f32) {
    if frames.is_empty() {
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    }
    let n = frames.len();
    let mean = frames.iter().sum::<f32>() / n as f32;
    frames.sort_by(f32::total_cmp);
    // (p95 and p99 nearest rank, as `crate::frame_metrics` takes them; the
    // median and p90 stay the frame at `n / 2` and `n * 9 / 10`, a rank
    // higher where those divide evenly, so that lines of sessions before
    // compare. The line says so.)
    let rank = |per_cent: usize| frames[(n * per_cent).div_ceil(100) - 1];
    let long = frames.iter().filter(|&&ms| ms > LONG_MS).count();
    (mean, frames[n / 2], frames[n * 9 / 10], rank(95), rank(99), long as f32 * 100.0 / n as f32)
}

/// The card's memory in use and the process's private bytes, in MB (0: not known).
fn memory_mb() -> (u64, u64) {
    let card = crate::host::host().and_then(|h| h.video_memory()).map_or(0, |m| m[1]);
    (card >> 20, crate::host::private_bytes() >> 20)
}

/// The title's present ends on this thread. `change`: called when another
/// phase begins, before any switch changes, with what `switch` is and what it
/// will be.
pub(crate) fn presented(change: impl Fn(&str, bool, bool)) {
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(say_asked);
    let Some(asked) = asked() else {
        return;
    };
    static PHASE: Mutex<Option<Phase>> = Mutex::new(None);
    let now = std::time::Instant::now();
    let drawn = crate::draw::drawn();
    let mut phase = PHASE.lock().unwrap_or_else(|e| e.into_inner());
    let p = phase.get_or_insert_with(|| Phase {
        started: now,
        number: 0,
        began: now,
        last: now,
        drawn,
        frames: Vec::new(),
        draws: 0,
        counts: counts(),
    });
    if (now - p.began).as_secs_f64() > 1.0 {
        p.frames.push((now - p.last).as_secs_f32() * 1000.0);
        p.draws += drawn.saturating_sub(p.drawn);
    }
    (p.last, p.drawn) = (now, drawn);
    let number = ((now - p.started).as_secs_f64() / asked.seconds) as u64;
    if number == p.number {
        return;
    }
    let bits = |number: u64| (number % (1 << asked.switches.len())) as u32;
    let (was, will) = (bits(p.number), bits(number));
    let (mean, median, most, p95, p99, long) = summary(&mut p.frames);
    let (card_mb, private_mb) = memory_mb();
    let on: Vec<&str> = asked.switches.iter().enumerate().filter(|(n, _)| was >> n & 1 != 0).map(|(_, s)| s.as_str()).collect();
    // The phase's part of the counts kept since the start, read here once.
    let now_counts = counts();
    let in_phase: [u64; COUNTS] = std::array::from_fn(|i| now_counts[i].saturating_sub(p.counts[i]));
    p.counts = now_counts;
    tracing::info!(
        "A/B phase {} bits {was} on [{}]: {} frames, mean {mean:.1} ms, median {median:.1}, p90 {most:.1} (both the frame at that part of the sorted ones, as before), p95 {p95:.1}, p99 {p99:.1} (nearest rank),          {long:.1} % over {LONG_MS} ms, {:.0} draws a frame; at its end the card {card_mb} MB in use, private bytes {private_mb} MB{}",
        p.number,
        on.join(" "),
        p.frames.len(),
        p.draws as f64 / p.frames.len().max(1) as f64,
        counts_text(&in_phase, longest())
    );
    for (n, switch) in asked.switches.iter().enumerate() {
        change(switch, was >> n & 1 != 0, will >> n & 1 != 0);
    }
    BITS.store(will, Relaxed);
    (p.number, p.began, p.draws) = (number, now, 0);
    p.frames.clear();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switches_and_seconds_are_read_and_frames_summed_up() {
        let a = parse("10, VICTORY_A,VICTORY_B").unwrap();
        assert_eq!((a.seconds, a.switches), (10.0, vec!["VICTORY_A".to_string(), "VICTORY_B".to_string()]));
        assert!(parse("10").is_none());
        assert!(parse("x,VICTORY_A").is_none());
        assert!(parse("0,VICTORY_A").is_none());
        assert_eq!(summary(&mut [30.0, 10.0, 20.0]), (20.0, 20.0, 30.0, 30.0, 30.0, 0.0));
        assert_eq!(summary(&mut []), (0.0, 0.0, 0.0, 0.0, 0.0, 0.0));
        // 200 frames: 190 at 20 ms, 8 at 40 ms, 2 at 60 ms.
        let mut frames: Vec<f32> = [vec![20.0; 190], vec![40.0; 8], vec![60.0; 2]].concat();
        frames.reverse();
        assert_eq!(summary(&mut frames), (21.2, 20.0, 20.0, 20.0, 40.0, 5.0));
        assert_eq!(pick("VICTORY_NONE_SUCH"), None);
    }

    #[test]
    fn a_switch_is_known_as_read_while_running_or_not() {
        for switch in [
            "VICTORY_SWEEP_SLICES",
            "VICTORY_RELEASE_LEAVE_ONCE",
            "VICTORY_TEXTURE_PASS_MS",
            "VICTORY_INDIRECT_BATCH",
            "VICTORY_INDIRECT_BATCH_LATE",
            "VICTORY_INDIRECT_WINDOW",
            "VICTORY_RETIRE_BY_OWNER",
            "VICTORY_UAV_TWINS",
            "VICTORY_PORT_GUARD",
            "VICTORY_NO_CACHE_ZEROS",
        ] {
            assert!(read(switch), "{switch}");
        }
        // Startup-only switches must NOT be in `READ` (live A/B toggling is unsafe).
        assert!(!read("VICTORY_PREBUILD_V2"));
        // (A variable that is read once at the start, and a misspelt one.)
        assert!(!read("VICTORY_WINDOW_KB"));
        assert!(!read("VICTORY_SWEEP_SLICE"));
        assert!(!read(""));
        // Strictly sorted and no name twice.
        let mut names = READ.to_vec();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.as_slice(), READ);
    }

    #[test]
    fn a_phase_says_its_part_of_the_counts() {
        let mut d = [0u64; COUNTS];
        (d[0], d[1], d[5], d[6]) = (120, 4, 10, 25_000);
        (d[9], d[10], d[11], d[13]) = (7, 300, 4_500, 1_300);
        (d[14], d[20], d[21]) = (33, 2, 1);
        (d[26], d[27], d[28], d[29]) = (400, 1_200_000, 90, 12);
        let text = counts_text(&d, [9_100, 2_340, 560, 14_500, 310, 4, 97, 25, 2, 41]);
        assert!(text.starts_with("; in this phase (all of it, its first second too): sweep slices 120, rounds 4, looks 10 (2.50 ms each),"), "{text}");
        assert!(text.contains("longest look since the start 9.1 ms; left their tables once 0, releases that waited 0, goes 7 freeing 300 objects in 4.5 ms, longest go since the start 2.34 ms, waiting releases' own work 1.3 ms, longest since the start 0.56 ms; indirect"), "{text}");
        assert!(text.contains("read a batch 33, batches opened 0,"), "{text}");
        assert!(text.contains("stale reads proven 3 possible 0, batches ended for one 0; passes for textures picked by index 400 (3.00 ms each; the most in one frame since the start 14.5 ms)"), "{text}");
        assert!(text.ends_with("slots put off a frame 90 times, taken by the bound 12, put off now 25 (the oldest 2 frames, 41 ms), since the start at most 310 at once and the longest 4 frames, 97 ms"), "{text}");
    }
}
