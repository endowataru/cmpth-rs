//! The duty core: a poll names its next run on the service's clock, and
//! requests only bring runs forward.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use cmpth::{Due, DutyClock, DutyHandleLike, DutyPlace, DutyRequesterLike, DutyService, GlobalDuties};

type D = GlobalDuties;
type C = <D as DutyService>::Clock;

fn wait_until(what: &str, f: impl Fn() -> bool) {
    let t0 = Instant::now();
    while !f() {
        assert!(t0.elapsed() < Duration::from_secs(5), "timed out: {what}");
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn core() {
    // The poll names its own next run: every 1 ms, about 50 in 50 ms (a
    // loaded CI machine's timers manage under 10).
    let n = Arc::new(AtomicU64::new(0));
    let n2 = Arc::clone(&n);
    let now = C::now();
    let h = D::register(Some(Due::at(now + Duration::from_millis(1))), DutyPlace::Anywhere, move |t| {
        n2.fetch_add(1, Ordering::Relaxed);
        Some(Due::at(t + Duration::from_millis(1)))
    });
    std::thread::sleep(Duration::from_millis(50));
    let k = n.load(Ordering::Relaxed);
    assert!((3..=60).contains(&k), "{k} runs in 50 ms at 1 ms");
    drop(h);
    let k = n.load(Ordering::Relaxed);
    std::thread::sleep(Duration::from_millis(10));
    assert_eq!(n.load(Ordering::Relaxed), k, "ran after the drop");

    // Only when requested: none at first, one per request, and a request
    // for a later time does not delay an earlier one.
    let m = Arc::new(AtomicU64::new(0));
    let m2 = Arc::clone(&m);
    let h = D::register(None, DutyPlace::Anywhere, move |_| {
        m2.fetch_add(1, Ordering::Relaxed);
        None
    });
    std::thread::sleep(Duration::from_millis(10));
    assert_eq!(m.load(Ordering::Relaxed), 0, "ran without a request");
    let r = h.requester();
    let now = C::now();
    r.request(Due::at(now + Duration::from_millis(2)));
    h.request(Due::at(now + Duration::from_secs(60)));
    wait_until("requested run", || m.load(Ordering::Relaxed) == 1);
    std::thread::sleep(Duration::from_millis(10));
    assert_eq!(m.load(Ordering::Relaxed), 1, "more than one run for the requests");

    // Requests from several threads at once: each one asked before a run
    // started is served by it, none is lost.
    for _ in 0..20 {
        let before = m.load(Ordering::Relaxed);
        std::thread::scope(|s| {
            for _ in 0..4 {
                let r = r.clone();
                s.spawn(move || r.request(Due::at(C::now())));
            }
        });
        wait_until("concurrent requests", || m.load(Ordering::Relaxed) > before);
    }
    drop(h);
}
