//! What a duty's run may do to the registry: register duties, drop others,
//! drop itself, panic.  Each hung (or stopped every duty) while runs were
//! made under the registry's lock.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use cmpth::{duty_fn, Blocked, DutyClock, DutyHandleLike, DutyHandleOf, DutyService, DutySystem, ParkDualTaskSystem, Spec};

type Sys = ParkDualTaskSystem;
type D = <Sys as DutySystem>::Duties;
type Slot = Arc<Mutex<Option<DutyHandleOf<Sys>>>>;

fn now() -> Instant {
    <D as DutyService>::Clock::now()
}

/// Exits instead of panicking: unwinding would drop a handle, which waits
/// for the very run that hangs.
fn wait(what: &str, ok: &AtomicBool) {
    let t0 = Instant::now();
    while !ok.load(Ordering::Acquire) {
        if t0.elapsed() > Duration::from_secs(10) {
            eprintln!("{what}: hung");
            std::process::exit(101);
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

fn take(s: &Slot) -> Option<DutyHandleOf<Sys>> {
    s.lock().unwrap().take()
}

#[test]
fn register() {
    let ok = Arc::new(AtomicBool::new(false));
    let inner: Slot = Slot::default();
    let (o, i) = (ok.clone(), inner.clone());
    let d = D::register(
        Some(now()),
        duty_fn(move |t| {
            let o = o.clone();
            *i.lock().unwrap() = Some(D::register(Some(t), duty_fn(move |_| {
                o.store(true, Ordering::Release);
                None
            })));
            None
        }),
    );
    wait("register", &ok);
    drop(d);
    drop(take(&inner));
}

/// Both are ready at once, so one runner picks them together: the first
/// to run drops the other, which must not wait for a run not started yet.
#[test]
fn drop_other() {
    for _ in 0..20 {
        let ok = Arc::new(AtomicBool::new(false));
        let slots: [Slot; 2] = Default::default();
        let at = now() + Duration::from_millis(2);
        let first = Arc::new(AtomicBool::new(true));
        let hold: Vec<_> = slots.iter().map(|s| s.lock().unwrap()).collect();
        let mut made = Vec::new();
        for i in 0..2 {
            let (o, other, first) = (ok.clone(), slots[1 - i].clone(), first.clone());
            made.push(D::register(Some(at), duty_fn(move |_| {
                // Only one drops: two would wait for each other.
                if first.swap(false, Ordering::AcqRel) {
                    drop(take(&other));
                    o.store(true, Ordering::Release);
                }
                None
            })));
        }
        for (mut h, d) in hold.into_iter().zip(made) {
            *h = Some(d);
        }
        wait("drop_other", &ok);
        slots.iter().for_each(|s| drop(take(s)));
    }
}

#[test]
fn drop_self() {
    let ok = Arc::new(AtomicBool::new(false));
    let runs = Arc::new(AtomicU32::new(0));
    let slot: Slot = Slot::default();
    let (o, r, s) = (ok.clone(), runs.clone(), slot.clone());
    let mut g = slot.lock().unwrap();
    *g = Some(D::register(Some(now()), duty_fn(move |t| {
        r.fetch_add(1, Ordering::Relaxed);
        drop(take(&s));
        o.store(true, Ordering::Release);
        Some(t)
    })));
    drop(g);
    wait("drop_self", &ok);
    std::thread::sleep(Duration::from_millis(20));
    assert_eq!(runs.load(Ordering::Relaxed), 1, "a dropped duty ran again");
}

#[test]
fn panic_stops_only_its_duty() {
    let runs = Arc::new(AtomicU32::new(0));
    let r = runs.clone();
    let bad = D::register(Some(now()), duty_fn(move |_| {
        r.fetch_add(1, Ordering::Release);
        panic!("this duty panics (expected)");
    }));
    let t0 = Instant::now();
    while runs.load(Ordering::Acquire) == 0 && t0.elapsed() < Duration::from_secs(10) {
        std::thread::sleep(Duration::from_millis(1));
    }
    let ok = Arc::new(AtomicBool::new(false));
    let o = ok.clone();
    let good = D::register(Some(now()), duty_fn(move |_| {
        o.store(true, Ordering::Release);
        None
    }));
    wait("panic", &ok);
    bad.request(now());
    std::thread::sleep(Duration::from_millis(20));
    assert_eq!(runs.load(Ordering::Relaxed), 1, "a duty that panicked ran again");
    drop((bad, good));
}

/// No run starts or goes on once the drop returned.
#[test]
fn no_run_after_drop() {
    use cmpth::{StackfulBuilder, StackfulInitSystem};
    use cmpth::DefaultDualTaskSystem as Spin; // its idle workers never sleep
    fn watch(gone: Arc<AtomicBool>, late: Arc<AtomicU32>) -> DutyHandleOf<Sys> {
        let spec = Spec { first: Some(now()), presumed: 0, blocked: Some(Arc::new(AtomicU32::new(1))) };
        D::register(spec, duty_fn(move |_| {
            if gone.load(Ordering::SeqCst) {
                late.fetch_add(1, Ordering::SeqCst);
            }
            None
        }))
    }
    let late = Arc::new(AtomicU32::new(0));
    let l = late.clone();
    Spin::builder().workers(3).run(move || {
        for _ in 0..3000 {
            let gone: Vec<_> = (0..2).map(|_| Arc::new(AtomicBool::new(false))).collect();
            let ds: Vec<_> = gone.iter().map(|g| watch(g.clone(), l.clone())).collect();
            for _ in 0..50 {
                std::hint::spin_loop();
            }
            for (d, g) in ds.into_iter().zip(&gone) {
                drop(d);
                g.store(true, Ordering::SeqCst);
            }
        }
    });
    assert_eq!(late.load(Ordering::SeqCst), 0, "a dropped duty ran");
}

/// A `blocked` that panics ends its duty, as a panicking run does.
#[test]
fn panic_in_blocked() {
    struct Bad(AtomicU32);
    impl Blocked for Bad {
        fn blocked(&self) -> u32 {
            self.0.fetch_add(1, Ordering::Release);
            panic!("blocked panics (expected)");
        }
    }
    let calls = Arc::new(Bad(AtomicU32::new(0)));
    let spec = Spec { first: Some(now()), presumed: 0, blocked: Some(calls.clone() as _) };
    let bad = D::register(spec, duty_fn(|_| None));
    let ok = Arc::new(AtomicBool::new(false));
    let o = ok.clone();
    let good = D::register(Some(now()), duty_fn(move |_| {
        o.store(true, Ordering::Release);
        None
    }));
    wait("panic_in_blocked", &ok);
    assert!(calls.0.load(Ordering::Acquire) >= 1);
    drop((bad, good));
}
