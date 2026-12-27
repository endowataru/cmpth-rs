//! The duty core: a poll names when it next becomes worth running, on the
//! service's clock, and requests only bring runs forward.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use cmpth::{duty_fn, SpawnableStackfulTaskSystem, StackfulBuilder, StackfulInitSystem, DutyClock, DutyHandleLike, DutyRequesterLike, DutyService, GlobalDuties};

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
    let h = D::register(Some(now + Duration::from_millis(1)), duty_fn(move |t| {
        n2.fetch_add(1, Ordering::Relaxed);
        Some(t + Duration::from_millis(1))
    }));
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
    let h = D::register(None, duty_fn(move |_| {
        m2.fetch_add(1, Ordering::Relaxed);
        None
    }));
    std::thread::sleep(Duration::from_millis(10));
    assert_eq!(m.load(Ordering::Relaxed), 0, "ran without a request");
    let r = h.requester();
    let now = C::now();
    r.request(now + Duration::from_millis(2));
    h.request(now + Duration::from_secs(60));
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
                s.spawn(move || r.request(C::now()));
            }
        });
        wait_until("concurrent requests", || m.load(Ordering::Relaxed) > before);
    }
    drop(h);
}

static OWN: cmpth::DutyRegistry = cmpth::DutyRegistry::new(cmpth::DutyOptions::DEFAULT);

/// A registry nothing else wakes the runner of.
pub struct OwnDuties;
impl cmpth::DutyDomain for OwnDuties {
    type Clock = cmpth::StdClock;
    fn registry() -> &'static cmpth::DutyRegistry {
        &OWN
    }
}

pub struct Own;
cmpth::worker_tls_anchor!(Own);
cmpth::impl_with_defaults! {
    impl cmpth::UltConfig for Own {
        type Duties = OwnDuties;
    }
}

/// A worker runs a duty for so long that the backup runner looks for it
/// meanwhile and finds it running, and the pool ends right after: the
/// time that run names must still be kept.
#[test]
fn next_run_after_a_worker_ran_it() {
    let n = Arc::new(AtomicU64::new(0));
    let n2 = Arc::clone(&n);
    let h = Arc::new(OwnDuties::register(None, duty_fn(move |t| {
        let t0 = Instant::now();
        while t0.elapsed() < Duration::from_millis(3) {
            std::hint::spin_loop();
        }
        // Every other run names the next one.
        (n2.fetch_add(1, Ordering::Relaxed) % 2 == 0).then(|| t + Duration::from_millis(5))
    })));
    let mut by_worker = 0;
    for i in 0..200 {
        let (h2, n2) = (Arc::clone(&h), Arc::clone(&n));
        let before = h.stats().worker_polls;
        Own::builder().workers(1).run(move || {
            h2.request(C::now());
            while n2.load(Ordering::Relaxed) == 2 * i {
                <Own as SpawnableStackfulTaskSystem>::yield_now();
            }
        });
        by_worker += h.stats().worker_polls - before;
        wait_until("the run a worker's run named", || n.load(Ordering::Relaxed) == 2 * i + 2);
        if by_worker >= 5 {
            return;
        }
    }
    panic!("no worker ever ran it");
}

/// [`cmpth::DutyService::IDLE_POLLS`] polls that did nothing double the
/// period, up to the maximum; one that did something resets it.
#[test]
fn a_domain_sets_the_backoff() {
    use cmpth::{DutyClock, DutyService, GlobalDuties};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;

    struct AtOnce;
    impl cmpth::DutyDomain for AtOnce {
        type Clock = <GlobalDuties as DutyService>::Clock;
        fn registry() -> &'static cmpth::DutyRegistry {
            <GlobalDuties as cmpth::DutyDomain>::registry()
        }
        const IDLE_POLLS: u32 = 1;
    }

    let ms = Duration::from_millis;
    let work = Arc::new(AtomicBool::new(false));
    let w2 = Arc::clone(&work);
    let (mut run, _) = cmpth::paced::<AtOnce>(ms(10), ms(40), move || w2.load(Ordering::Relaxed));
    let mut now = <GlobalDuties as DutyService>::Clock::now() + Duration::from_secs(1);
    let mut gap = || {
        let next = run(now).unwrap();
        let g = next - now;
        now = next;
        g.as_millis()
    };
    assert_eq!([gap(), gap(), gap()], [20, 40, 40]);
    work.store(true, Ordering::Relaxed);
    assert_eq!(gap(), 10);

    let (mut run, _) = cmpth::paced::<GlobalDuties>(ms(10), ms(40), || false);
    let now = <GlobalDuties as DutyService>::Clock::now() + Duration::from_secs(1);
    assert_eq!((run(now).unwrap() - now).as_millis(), 10);
}
