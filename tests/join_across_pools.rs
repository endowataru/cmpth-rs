//! A task may be joined, awaited or dropped from a task of another pool of
//! the same system: the joiner goes on in its own pool, and the finished
//! descriptor never ends up in a pool it does not belong to.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::thread::ThreadId;

use cmpth::{DefaultDualTaskSystem as S, SpawnableStackfulTaskSystem, StackfulBuilder, StackfulInitSystem};
use cmpth::resumable::stackless::thread::{recurse, spawn_async};
use cmpth::BlockOnSystem;

const N: usize = 200;

fn me() -> ThreadId {
    std::thread::current().id()
}

type Handle = <S as SpawnableStackfulTaskSystem>::JoinHandle<usize>;

/// `make` runs in a pool of four workers and `take` in one of one worker,
/// both at once; the first pool stays until the second is done.
fn two_pools<H: Send + 'static>(make: impl Fn(usize) -> H + Sync, take: impl Fn(Vec<H>)) {
    for _ in 0..20 {
        std::thread::scope(|s| {
            let (tx, rx) = mpsc::channel();
            let done = Arc::new(AtomicBool::new(false));
            let d = done.clone();
            let make = &make;
            let first = std::thread::Builder::new();
            first
                .spawn_scoped(s, move || {
                    let _g = S::builder().workers(4).init();
                    let hs: Vec<H> = (0..N).map(|i| make(i)).collect();
                    tx.send(hs).ok().unwrap();
                    while !d.load(Ordering::Acquire) {
                        S::yield_now();
                    }
                })
                .unwrap();
            let hs = rx.recv().unwrap();
            {
                let _g = S::builder().workers(1).init();
                take(hs);
                // The pool still works, on descriptors of its own.
                let t = me();
                for i in 0..N {
                    assert_eq!(S::spawn(move || (i, me())).join().unwrap(), (i, t));
                }
            }
            done.store(true, Ordering::Release);
        });
    }
}

fn spin(i: usize) -> usize {
    for _ in 0..i % 7 {
        S::yield_now();
    }
    i
}

/// A handle made by a task of any of the four workers.
fn spawned(i: usize) -> Handle {
    S::spawn(move || {
        S::yield_now();
        S::spawn(move || spin(i))
    })
    .join()
    .unwrap()
}

#[test]
fn join() {
    two_pools(spawned, |hs| {
        let t = me();
        for (i, h) in hs.into_iter().enumerate() {
            assert_eq!(h.join().unwrap(), i);
            assert_eq!(me(), t, "the joiner went on in the other pool");
        }
    });
}

#[test]
fn drop_handle() {
    two_pools(spawned, |hs| {
        for h in hs {
            drop(h);
            S::yield_now();
        }
    });
}

#[test]
fn await_in_block_on() {
    two_pools(spawned, |hs| {
        let t = me();
        for (i, h) in hs.into_iter().enumerate() {
            assert_eq!(S::block_on(h), i);
            assert_eq!(me(), t, "the joiner went on in the other pool");
        }
    });
}

/// Both sides stackless: the finished task hands over to a polled task.
#[test]
fn await_in_async_task() {
    let make = |i| {
        S::block_on(async move {
            spawn_async::<S, _, _, _>(move || async move {
                // Finishes on whichever worker, before or after the await.
                for _ in 0..i % 7 {
                    spawn_async::<S, _, _, _>(|| async {}).await.await;
                }
                i
            })
            .await
        })
    };
    two_pools(make, |hs| {
        let t = me();
        S::block_on(async move {
            let all = spawn_async::<S, _, _, _>(move || async move {
                for (i, h) in hs.into_iter().enumerate() {
                    assert_eq!(h.await, i);
                    assert_eq!(me(), t, "the joiner went on in the other pool");
                }
            })
            .await;
            all.await
        });
    });
}

/// `recurse`'s frames may be dropped in another pool than the one that made
/// them, or outside every pool, and the other way round.
#[test]
fn recursion_frames() {
    let frame = |i: usize| recurse::<S, _, _>(move || async move { [i; 8] });
    two_pools(frame, |fs| {
        for (i, f) in fs.into_iter().enumerate() {
            assert_eq!(S::block_on(f), [i; 8]);
        }
    });
    for _ in 0..20 {
        let off: Vec<_> = (0..N).map(frame).collect();
        let on: Vec<_> = {
            let _g = S::builder().workers(2).init();
            drop(off);
            (0..N).map(frame).collect()
        };
        drop(on);
    }
}
