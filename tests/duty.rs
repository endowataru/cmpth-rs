//! Duties run within their period without any worker, touches stand in
//! for polls, idle polls back the period off, and a dropped duty is never
//! polled again; parties blocked on a duty and deadlines bring polls
//! forward, and `sleep`
//! suspends a ULT whose worker may park meanwhile.  One test function:
//! duties share one process-wide keeper.

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use cmpth::{
    BlockOnSystem, duty_fn, DutyClock, DutyLike, DutyService, DutySystem, ParkDualTaskSystem, SpawnableStackfulTaskSystem, Spec, StackfulBuilder,
    StackfulInitSystem,
};

/// Counts its polls; `blocked` parties are blocked on it.
fn counted(polls: &Arc<AtomicU64>, blocked: &Arc<AtomicU32>) -> <D as DutyService>::Handle {
    let polls = Arc::clone(polls);
    D::register(Spec { first: None, presumed: 0, blocked: Some(blocked.clone()) }, duty_fn(move |_| {
        polls.fetch_add(1, Ordering::Relaxed);
        None
    }))
}

type D = <ParkDualTaskSystem as DutySystem>::Duties;

#[test]
fn duties() {
    // Kept by the keeper alone: about one poll per period, 500 in 100 ms.
    // (Bounds are loose: on a loaded machine timers fire late.)
    let n = Arc::new(AtomicU64::new(0));
    let n2 = Arc::clone(&n);
    let period = Duration::from_micros(200);
    let d = ParkDualTaskSystem::duty(period, period, move || {
        n2.fetch_add(1, Ordering::Relaxed);
        true
    });
    std::thread::sleep(Duration::from_millis(100));
    let polls = n.load(Ordering::Relaxed);
    assert!((20..=600).contains(&polls), "{polls} polls in 100 ms at 200 us");

    // Touched more often than the period: `poll` does not run (the keeper
    // still wakes, and finds the touch), but for touches that come late: a
    // sleep of 20 us takes milliseconds when the CPUs are busy, and the
    // polls then due are counted.  (A touch may count as up to a quarter of
    // a period older than it is.)
    let before = n.load(Ordering::Relaxed);
    let t0 = Instant::now();
    let (mut last, mut late) = (t0, 0);
    while t0.elapsed() < Duration::from_millis(50) {
        d.touch();
        std::thread::sleep(Duration::from_micros(20));
        let now = Instant::now();
        late += ((now - last).as_nanos() / (period / 2).as_nanos()) as u64;
        last = now;
    }
    let during = n.load(Ordering::Relaxed) - before;
    assert!(during <= 25 + late, "{during} polls while touched (250 untouched), {late} from late touches");

    // Dropped: never polled again.
    drop(d);
    let after = n.load(Ordering::Relaxed);
    std::thread::sleep(Duration::from_millis(20));
    assert_eq!(n.load(Ordering::Relaxed), after);

    // Nothing to do: the period backs off to its maximum.
    let m = Arc::new(AtomicU64::new(0));
    let m2 = Arc::clone(&m);
    let d = ParkDualTaskSystem::duty(Duration::from_micros(100), Duration::from_millis(10), move || {
        m2.fetch_add(1, Ordering::Relaxed);
        false
    });
    std::thread::sleep(Duration::from_millis(300));
    let polls = m.load(Ordering::Relaxed);
    // 50 at 100 us, 50 at 200 us, ...: about 280 polls in 300 ms, against
    // about 3000 without backoff.
    assert!(polls < 600, "{polls} polls with backoff");
    drop(d);

    // Blocked parties: never polled while there are none; with one, ready
    // from the last run on and run by the keeper once the party's lost
    // time exceeds the poll's and the keeper's cost (about every 20 us
    // here, no worker being idle).
    let m = Arc::new(AtomicU64::new(0));
    let blocked = Arc::new(AtomicU32::new(0));
    let d = counted(&m, &blocked);
    std::thread::sleep(Duration::from_millis(30));
    assert_eq!(m.load(Ordering::Relaxed), 0, "polled with no one blocked");
    blocked.store(1, Ordering::Relaxed);
    // Seen when the keeper next looks; a request makes that now.
    cmpth::DutyHandleLike::request(&d, <D as DutyService>::Clock::now());
    // (No number of polls is sure to fit in a given time on a busy machine.)
    let t0 = Instant::now();
    while m.load(Ordering::Relaxed) < 10 {
        assert!(t0.elapsed() < Duration::from_secs(10), "not polled with one blocked");
        std::thread::sleep(Duration::from_millis(1));
    }
    blocked.store(0, Ordering::Relaxed);
    // A run that saw the blocked party may still poll after it left: a
    // loaded CI machine can stop its thread for milliseconds in between.
    std::thread::sleep(Duration::from_millis(50));
    let after = m.load(Ordering::Relaxed);
    std::thread::sleep(Duration::from_millis(30));
    assert_eq!(m.load(Ordering::Relaxed), after, "polled after no one was blocked");
    drop(d);

    // A deadline: one poll, then none.  (Waits up to 1 s for the poll: a
    // loaded machine's timers fire late, but a keeper that missed the
    // deadline would sleep for good.)
    let m = Arc::new(AtomicU64::new(0));
    let m2 = Arc::clone(&m);
    let d = ParkDualTaskSystem::on_demand(move || {
        m2.fetch_add(1, Ordering::Relaxed);
        false
    });
    let after = 0;
    let t0 = Instant::now();
    d.set_deadline(Some(t0 + Duration::from_millis(5)));
    while m.load(Ordering::Relaxed) == after && t0.elapsed() < Duration::from_secs(1) {
        std::thread::sleep(Duration::from_millis(1));
    }
    std::thread::sleep(Duration::from_millis(30));
    assert_eq!(m.load(Ordering::Relaxed), after + 1, "polls for one deadline");
    drop(d);

    // `sleep` on parking workers: 64 ULTs on 4 workers sleep 2 ms each;
    // all wake, none early, and the run takes about 2 ms, not 64 x 2.
    let t0 = Instant::now();
    ParkDualTaskSystem::builder().workers(4).run(|| {
        let hs: Vec<_> = (0..64)
            .map(|_| {
                ParkDualTaskSystem::spawn(|| {
                    let t = Instant::now();
                    ParkDualTaskSystem::block_on(ParkDualTaskSystem::sleep(Duration::from_millis(2)));
                    t.elapsed()
                })
            })
            .collect();
        for h in hs {
            let e = h.join().unwrap();
            assert!(e >= Duration::from_millis(2), "woke after {e:?}");
        }
    });
    let e = t0.elapsed();
    assert!(e < Duration::from_millis(100), "64 sleeps of 2 ms took {e:?}");

    // All workers parked, one party blocked on a duty: it runs on.
    let blocked = Arc::new(AtomicU32::new(0));
    let polls = Arc::new(AtomicU64::new(0));
    let p2 = Arc::clone(&polls);
    let d = counted(&polls, &blocked);
    ParkDualTaskSystem::builder().workers(2).run(move || {
        blocked.store(1, Ordering::Relaxed);
        let t0 = Instant::now();
        while p2.load(Ordering::Relaxed) < 25 {
            assert!(t0.elapsed() < Duration::from_secs(10), "not run while all workers are parked");
            ParkDualTaskSystem::block_on(ParkDualTaskSystem::sleep(Duration::from_millis(5)));
        }
        blocked.store(0, Ordering::Relaxed);
    });
    drop(d);
}
