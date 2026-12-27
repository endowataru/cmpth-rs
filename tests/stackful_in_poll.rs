//! Stackful operations inside an async task's poll: the poll is suspended
//! and resumed like a ULT, and the worker's scheduler loop goes on.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use cmpth::traits::{StackfulMutex, StackfulResumable};
use cmpth::{
    BlockOnSystem, DefaultDualTaskSystem, DualResumable, ScopedStackfulTaskSystem, StacklessTaskSystem, UltDualMutex,
};

mod common;
use common::*;

type S = DefaultDualTaskSystem;

const TASKS: usize = 200;

/// Runs `op` in many async tasks at once, on one worker and on four.
fn in_polls(op: fn(usize) -> usize) {
    for workers in [1, 4] {
        run(workers, move || {
            for _ in 0..5 {
                let hs: Vec<_> = (0..TASKS)
                    .map(|i| {
                        spawn_async(async move {
                            <S as StacklessTaskSystem>::yield_now().await;
                            let r = op(i);
                            // The task goes on as an async one.
                            <S as StacklessTaskSystem>::yield_now().await;
                            r + op(i)
                        })
                    })
                    .collect();
                for (i, h) in hs.into_iter().enumerate() {
                    assert_eq!(h.join().unwrap(), 2 * i);
                }
            }
            assert_eq!(fib::<S>(12), 144);
        });
    }
}

fn spin() {
    for _ in 0..500 {
        std::hint::spin_loop();
    }
}

#[test]
fn spawn_and_join() {
    in_polls(|i| {
        let h = spawn(move || {
            spin();
            i
        });
        spin();
        h.join().unwrap()
    });
}

#[test]
fn yields() {
    in_polls(|i| {
        yield_now();
        spin();
        yield_now();
        i
    });
}

#[test]
fn forks() {
    in_polls(|i| {
        let (a, b) = <S as ScopedStackfulTaskSystem>::parallel_call(
            || {
                spin();
                fib::<S>(5) as usize
            },
            move || {
                spin();
                i
            },
        );
        a - 5 + b
    });
}

#[test]
fn block_on_in_a_poll() {
    in_polls(|i| {
        S::block_on(async move {
            <S as StacklessTaskSystem>::yield_now().await;
            let h = cmpth::resumable::stackless::thread::spawn_async::<S, _, _, _>(move || async move { i }).await;
            h.await
        })
    });
}

#[test]
fn locks() {
    for workers in [1, 4] {
        run(workers, || {
            let dual: Arc<UltDualMutex<S, u64, DualResumable<S>>> = Arc::new(UltDualMutex::new(0));
            let mcs = Arc::new(Mutex::new(0u64));
            let hs: Vec<_> = (0..64)
                .map(|_| {
                    let (dual, mcs) = (Arc::clone(&dual), Arc::clone(&mcs));
                    spawn_async(async move {
                        for _ in 0..50 {
                            let mut g = StackfulMutex::lock(&*dual);
                            yield_now();
                            *g += 1;
                            drop(g);
                            *mcs.lock() += 1;
                        }
                    })
                })
                .collect();
            for h in hs {
                h.join().unwrap();
            }
            assert_eq!((*StackfulMutex::lock(&*dual), *mcs.lock()), (3200, 3200));
        });
    }
}

/// An awaited child is polled on its parent's stack, here a ULT's or, one
/// deeper, the loop's: both polls learn that the stack moved.
#[test]
fn nested_polls() {
    fn tree(n: usize) -> std::pin::Pin<Box<dyn Future<Output = usize> + Send>> {
        Box::pin(async move {
            if n == 0 {
                yield_now();
                return spawn(|| 1).join().unwrap();
            }
            let h = cmpth::resumable::stackless::thread::spawn_async::<S, _, _, _>(move || tree(n - 1)).await;
            let a = tree(n - 1).await;
            spawn(spin).join().unwrap();
            a + h.await
        })
    }
    for workers in [1, 4] {
        run(workers, || {
            for _ in 0..20 {
                assert_eq!(S::block_on(tree(6)), 64);
                assert_eq!(spawn_async(tree(6)).join().unwrap(), 64);
            }
        });
    }
}

/// A poll that waits holds its task back, not its worker.
#[test]
fn a_waiting_poll_leaves_the_worker_free() {
    run(1, || {
        let slot = Arc::new(DualResumable::<S>::default());
        let ran = Arc::new(AtomicUsize::new(0));
        let waiting = spawn_async({
            let (slot, ran) = (Arc::clone(&slot), Arc::clone(&ran));
            async move {
                StackfulResumable::wait_with(&*slot, || {});
                ran.load(Ordering::Relaxed)
            }
        });
        yield_now();
        let others: Vec<_> = (0..100)
            .map(|_| {
                let ran = Arc::clone(&ran);
                spawn_async(async move { ran.fetch_add(1, Ordering::Relaxed) })
            })
            .collect();
        for h in others {
            h.join().unwrap();
        }
        cmpth::traits::Resumable::notify(&*slot);
        assert_eq!(waiting.join().unwrap(), 100);
    });
}

#[test]
fn a_panic_after_a_suspension() {
    in_polls(|i| {
        let h = spawn_async(async {
            yield_now();
            panic!("after a suspension");
        });
        assert!(h.join().is_err());
        i
    });
}

/// An async `yield_now` lets the worker's other tasks run, also in a poll
/// that suspended before it.
#[test]
fn yields_after_a_suspension_are_fair() {
    run(1, || {
        let flag = Arc::new(AtomicUsize::new(0));
        let other = spawn_async({
            let flag = Arc::clone(&flag);
            async move { flag.store(1, Ordering::Relaxed) }
        });
        let waiting = spawn_async(async move {
            let mut rounds = 0;
            while flag.load(Ordering::Relaxed) == 0 {
                spawn(|| {}).join().unwrap();
                <S as StacklessTaskSystem>::yield_now().await;
                rounds += 1;
                assert!(rounds < 100_000, "the other task never ran");
            }
        });
        waiting.join().unwrap();
        other.join().unwrap();
    });
}
