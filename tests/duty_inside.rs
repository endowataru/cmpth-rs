//! What a duty's run may do to the registry: register duties, drop others,
//! drop itself, panic.  Each hung (or stopped every duty) while runs were
//! made under the registry's lock.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use cmpth::{duty_fn, AsyncWaitingDuty, DutyBase, DutyClock, DutyHandleLike, DutyHandleOf, DutyService, DutySystem, ParkDualTaskSystem};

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
fn drop_self_async() {
    struct Once(Slot, Arc<AtomicBool>);
    impl DutyBase for Once {
        type Time = Instant;
    }
    impl AsyncWaitingDuty for Once {
        fn run(self: Arc<Self>, _now: Instant) -> impl std::future::Future<Output = Option<Instant>> + Send + 'static {
            async move {
                Sys::sleep(Duration::from_millis(1)).await;
                drop(take(&self.0));
                self.1.store(true, Ordering::Release);
                None
            }
        }
    }
    let ok = Arc::new(AtomicBool::new(false));
    let slot: Slot = Slot::default();
    let mut g = slot.lock().unwrap();
    *g = Some(D::register_async_waiting(Some(now()), Once(slot.clone(), ok.clone())));
    drop(g);
    wait("drop_self_async", &ok);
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

/// Neither `run` nor `num_blocked` is called once the drop returned.
#[test]
fn no_code_after_drop() {
    use cmpth::{Duty, StackfulBuilder, StackfulInitSystem};
    use cmpth::DefaultDualTaskSystem as Spin; // its idle workers never sleep
    struct Watch(Arc<AtomicBool>, Arc<AtomicU32>);
    impl Watch {
        fn check(&self) {
            if self.0.load(Ordering::SeqCst) {
                self.1.fetch_add(1, Ordering::SeqCst);
            }
        }
    }
    impl DutyBase for Watch {
        type Time = Instant;
        const HAS_NUM_BLOCKED: bool = true;
        fn num_blocked(&self) -> u32 {
            self.check();
            1
        }
    }
    impl Duty for Watch {
        fn run(&self, _now: Instant) -> Option<Instant> {
            self.check();
            None
        }
    }
    let late = Arc::new(AtomicU32::new(0));
    let l = late.clone();
    Spin::builder().workers(3).run(move || {
        for _ in 0..3000 {
            let gone: Vec<_> = (0..2).map(|_| Arc::new(AtomicBool::new(false))).collect();
            let ds: Vec<_> = gone.iter().map(|g| D::register(Some(now()), Watch(g.clone(), l.clone()))).collect();
            for _ in 0..50 {
                std::hint::spin_loop();
            }
            for (d, g) in ds.into_iter().zip(&gone) {
                drop(d);
                g.store(true, Ordering::SeqCst);
            }
        }
    });
    assert_eq!(late.load(Ordering::SeqCst), 0, "a dropped duty's code ran");
}

/// A `num_blocked` that panics ends its duty, as a panicking run does.
#[test]
fn panic_in_num_blocked() {
    use cmpth::Duty;
    struct Bad(Arc<AtomicU32>);
    impl DutyBase for Bad {
        type Time = Instant;
        const HAS_NUM_BLOCKED: bool = true;
        fn num_blocked(&self) -> u32 {
            self.0.fetch_add(1, Ordering::Release);
            panic!("num_blocked panics (expected)");
        }
    }
    impl Duty for Bad {
        fn run(&self, _now: Instant) -> Option<Instant> {
            None
        }
    }
    let calls = Arc::new(AtomicU32::new(0));
    let bad = D::register(Some(now()), Bad(calls.clone()));
    let ok = Arc::new(AtomicBool::new(false));
    let o = ok.clone();
    let good = D::register(Some(now()), duty_fn(move |_| {
        o.store(true, Ordering::Release);
        None
    }));
    wait("panic_in_num_blocked", &ok);
    assert!(calls.load(Ordering::Acquire) >= 1);
    drop((bad, good));
}
