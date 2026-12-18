//! `StackfulBuilder::run` takes a closure that borrows from the caller's
//! frame and may return a borrow: `f` runs on the caller's own stack and
//! finishes before `run` returns, so nothing needs to be `'static`.

use cmpth::{
    DefaultDualTaskSystem, DefaultScopedMarker, DefaultStackfulOnlyTaskSystem, ParkDualTaskSystem,
    ScopedStackfulTaskSystem, ScopedSystem, StackfulBuilder, StackfulInitSystem,
    YieldDualTaskSystem,
};

// `parallel_call` still needs `'static` closures, so the parallel part
// works on an owned copy; the borrow is in `run` itself.
fn sum<S: ScopedStackfulTaskSystem>(xs: std::sync::Arc<[u64]>, lo: usize, hi: usize) -> u64 {
    if hi - lo <= 16 {
        return xs[lo..hi].iter().sum();
    }
    let mid = (lo + hi) / 2;
    let ys = xs.clone();
    let (x, y) = S::parallel_call(move || sum::<S>(xs, lo, mid), move || sum::<S>(ys, mid, hi));
    x + y
}

fn borrows<S: StackfulInitSystem + ScopedStackfulTaskSystem>() {
    let data: Vec<u64> = (1..=10_000).collect();
    let mut log = Vec::new();

    // Shared borrow in, plain value out.
    let total = S::builder().workers(4).run(|| sum::<S>(data.as_slice().into(), 0, data.len()));
    assert_eq!(total, 10_000 * 10_001 / 2);

    // Mutable borrow in.
    S::builder().workers(2).run(|| log.push(total));
    assert_eq!(log, [total]);

    // Borrow out: the result refers to `data`.
    let max = S::builder().workers(2).run(|| data.iter().max().unwrap());
    assert_eq!(*max, 10_000);
}

#[test]
fn run_borrows_default_dual() {
    borrows::<DefaultDualTaskSystem>();
}

#[test]
fn run_borrows_park_dual() {
    borrows::<ParkDualTaskSystem>();
}

#[test]
fn run_borrows_yield_dual() {
    borrows::<YieldDualTaskSystem>();
}

#[test]
fn run_borrows_stackful_only() {
    borrows::<DefaultStackfulOnlyTaskSystem>();
}

#[test]
fn run_borrows_scoped() {
    borrows::<ScopedSystem<DefaultScopedMarker>>();
}

#[test]
fn run_borrow_survives_panic() {
    let data = vec![1u64, 2, 3];
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        DefaultDualTaskSystem::builder().workers(2).run(|| {
            if data.len() == 3 {
                panic!("boom");
            }
        })
    }));
    assert!(r.is_err());
    // The pool is gone and `data` is still ours.
    assert_eq!(data.iter().sum::<u64>(), 6);
    assert_eq!(DefaultDualTaskSystem::builder().workers(2).run(|| data.len()), 3);
}
