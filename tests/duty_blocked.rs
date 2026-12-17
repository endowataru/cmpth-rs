//! A duty that reports who is blocked on it ([`cmpth::DutyBase::num_blocked`]):
//! while that is above 0 it runs without being requested, on the workers'
//! yields or on the keeper; at 0 only when its poll says.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use cmpth::{
    Duty, DutyBase, DutyClock, DutyDomain, DutyHandleLike, DutyOptions, DutyRegistry, DutyService, SpawnableStackfulTaskSystem,
    StackfulBuilder, StackfulInitSystem, StdClock,
};

/// Sets `flag` when polled while someone is blocked on it; never asks for
/// a run of its own.
struct FlagDuty {
    blocked: Arc<AtomicU32>,
    flag: Arc<AtomicBool>,
    polls: Arc<AtomicU64>,
}

impl DutyBase for FlagDuty {
    type Time = Instant;
    const HAS_NUM_BLOCKED: bool = true;

    fn num_blocked(&self) -> u32 {
        self.blocked.load(Ordering::Relaxed)
    }
}

impl Duty for FlagDuty {
    fn run(&self, _now: Instant) -> Option<Instant> {
        self.polls.fetch_add(1, Ordering::Relaxed);
        if self.blocked.load(Ordering::Relaxed) != 0 {
            self.flag.store(true, Ordering::Relaxed);
        }
        None
    }
}

static SLOW_KEEPER: DutyRegistry = DutyRegistry::new(DutyOptions {
    keeper_cost: Duration::from_secs(10),
    idle_cap: Duration::from_secs(10),
    ..DutyOptions::DEFAULT
});

pub struct SlowKeeperDuties;
impl DutyDomain for SlowKeeperDuties {
    type Clock = StdClock;
    fn registry() -> &'static DutyRegistry {
        &SLOW_KEEPER
    }
}

pub struct Sys;
cmpth::worker_tls_anchor!(Sys);
cmpth::impl_with_defaults! {
    impl cmpth::UltConfig for Sys {
        type Duties = SlowKeeperDuties;
    }
}

#[test]
fn yields_run_a_duty_with_blocked_parties() {
    let blocked = Arc::new(AtomicU32::new(0));
    let flag = Arc::new(AtomicBool::new(false));
    let polls = Arc::new(AtomicU64::new(0));
    let d = SlowKeeperDuties::register(
        None,
        FlagDuty { blocked: Arc::clone(&blocked), flag: Arc::clone(&flag), polls: Arc::clone(&polls) },
    );
    let t0 = Instant::now();
    Sys::builder().workers(2).run(move || {
        // No one blocked: never run (no request, no time named).
        let hs: Vec<_> = (0..3)
            .map(|_| {
                Sys::spawn(move || {
                    let t = Instant::now();
                    while t.elapsed() < Duration::from_millis(10) {
                        Sys::yield_now();
                    }
                })
            })
            .collect();
        for h in hs {
            h.join().unwrap();
        }
        assert_eq!(polls.load(Ordering::Relaxed), 0, "ran with no one blocked");
        // Blocked: the yields run it, with no request.
        blocked.store(1, Ordering::Relaxed);
        let hs: Vec<_> = (0..3)
            .map(|_| {
                let flag = Arc::clone(&flag);
                Sys::spawn(move || {
                    while !flag.load(Ordering::Relaxed) {
                        Sys::yield_now();
                        assert!(t0.elapsed() < Duration::from_secs(5), "the duty never ran");
                    }
                })
            })
            .collect();
        for h in hs {
            h.join().unwrap();
        }
        blocked.store(0, Ordering::Relaxed);
    });
    let st = d.stats();
    assert!(st.worker_polls > 0, "{st:?}");
    assert_eq!(st.keeper_polls, 0, "{st:?}");
}

#[test]
fn keeper_runs_a_duty_with_blocked_parties() {
    type D = cmpth::GlobalDuties;
    let blocked = Arc::new(AtomicU32::new(0));
    let flag = Arc::new(AtomicBool::new(false));
    let polls = Arc::new(AtomicU64::new(0));
    let d = D::register(
        None,
        FlagDuty { blocked: Arc::clone(&blocked), flag: Arc::clone(&flag), polls: Arc::clone(&polls) },
    );
    // No workers at all: the keeper runs it once someone is blocked and it
    // is told so by a request.
    blocked.store(1, Ordering::Relaxed);
    d.request(<D as DutyService>::Clock::now());
    let t0 = Instant::now();
    while !flag.load(Ordering::Relaxed) {
        assert!(t0.elapsed() < Duration::from_secs(5), "the keeper never ran it");
        std::thread::sleep(Duration::from_micros(100));
    }
    // Still blocked: it keeps running without requests.
    let k = polls.load(Ordering::Relaxed);
    let t0 = Instant::now();
    while polls.load(Ordering::Relaxed) < k + 10 {
        assert!(t0.elapsed() < Duration::from_secs(5), "the keeper stopped running it");
        std::thread::sleep(Duration::from_micros(100));
    }
    // No one blocked: it stops.
    blocked.store(0, Ordering::Relaxed);
    std::thread::sleep(Duration::from_millis(5));
    let k = polls.load(Ordering::Relaxed);
    std::thread::sleep(Duration::from_millis(20));
    assert_eq!(polls.load(Ordering::Relaxed), k, "ran with no one blocked");
    drop(d);
}
