//! A duty whose poll waits ([`cmpth::WaitingDutySystem`]): its run is a
//! task that suspends while it waits, and the other duties keep running
//! meanwhile, with no pool of the program's own.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use cmpth::{BlockOnSystem, DutyClock, DutyHandleLike, DutyPlace, DutyService, DutySystem, ParkDualTaskSystem, StackfulSyncSystem, WaitingDutySystem};
use cmpth::traits::StackfulMutex;

type Sys = ParkDualTaskSystem;
type D = <Sys as DutySystem>::Duties;

#[test]
fn waiting_duty_suspends() {
    // A plain duty, every 100 us.
    let polls = Arc::new(AtomicU64::new(0));
    let p2 = Arc::clone(&polls);
    let plain = D::register(Some(<D as DutyService>::Clock::now()), DutyPlace::Anywhere, move |now| {
        p2.fetch_add(1, Ordering::Relaxed);
        Some(now + Duration::from_micros(100))
    });

    // A waiting duty: once, sleeps 50 ms (a lock taken across the wait),
    // and records how many plain polls ran meanwhile.
    let lock: Arc<<Sys as StackfulSyncSystem>::Mutex<u64>> = Arc::new(StackfulMutex::new(0));
    let (l2, p3) = (Arc::clone(&lock), Arc::clone(&polls));
    let during = Arc::new(AtomicU64::new(u64::MAX));
    let d2 = Arc::clone(&during);
    let waiting = Sys::register_waiting(Some(<D as DutyService>::Clock::now()), move |_now| {
        let mut g = l2.lock();
        let before = p3.load(Ordering::Relaxed);
        Sys::block_on(Sys::sleep(Duration::from_millis(50)));
        *g += 1;
        d2.store(p3.load(Ordering::Relaxed) - before, Ordering::Relaxed);
        None
    });
    let t0 = Instant::now();
    while during.load(Ordering::Relaxed) == u64::MAX {
        assert!(t0.elapsed() < Duration::from_secs(5), "the waiting duty never finished");
        std::thread::sleep(Duration::from_millis(1));
    }
    let n = during.load(Ordering::Relaxed);
    // About 500 at 100 us; a stalled keeper would give 0.
    assert!(n >= 20, "{n} plain polls while the waiting duty waited");
    assert_eq!(*lock.lock(), 1);
    assert_eq!(waiting.stats().keeper_polls, 1);
    drop(waiting);
    drop(plain);
}
