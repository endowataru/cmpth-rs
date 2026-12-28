//! Tasks that keep their base thread (`StackfulBlockingSystem`).

mod common;

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use cmpth::{
    JoinHandleLike, SpawnableStackfulTaskSystem, StackfulBackgroundSystem,
    StackfulBlockingSystem, StackfulBuilder, StackfulInitSystem,
};

#[inline(never)]
fn thread() -> std::thread::ThreadId {
    std::thread::current().id()
}

/// Spins, for at most a while: on a hang the test fails instead.
fn until(f: impl Fn() -> bool) {
    let t0 = Instant::now();
    while !f() {
        assert!(t0.elapsed() < Duration::from_secs(20), "never happened");
        std::thread::yield_now();
    }
}

/// Let other tasks run, so that the caller likely changes its thread.
fn churn<S: SpawnableStackfulTaskSystem>() {
    let hs: Vec<_> = (0..4).map(|_| S::spawn(|| for _ in 0..10 { S::yield_now() })).collect();
    for h in hs {
        JoinHandleLike::join(h);
    }
}

macro_rules! suite {
    ($m:ident, $s:ty) => {
        mod $m {
            use super::*;
            type S = $s;

            /// With one worker, others run while a task blocks its thread.
            #[test]
            fn others_run_while_one_blocks() {
                S::builder().workers(1).run(|| {
                    let flag = Arc::new(AtomicBool::new(false));
                    let f2 = Arc::clone(&flag);
                    let h = S::spawn(move || {
                        let before = thread();
                        let r = S::blocking(|| {
                            until(|| f2.load(Ordering::Acquire));
                            assert_eq!(thread(), before);
                            7
                        });
                        assert_eq!(thread(), before);
                        r
                    });
                    flag.store(true, Ordering::Release);
                    assert_eq!(JoinHandleLike::join(h), 7);
                });
            }

            /// Many at once, more than there are workers, all blocked together.
            #[test]
            fn all_block_together() {
                const N: usize = 12;
                S::builder().workers(2).run(|| {
                    let n = Arc::new(AtomicUsize::new(0));
                    let hs: Vec<_> = (0..N)
                        .map(|i| {
                            let n = Arc::clone(&n);
                            S::spawn(move || {
                                S::blocking(|| {
                                    n.fetch_add(1, Ordering::AcqRel);
                                    until(|| n.load(Ordering::Acquire) == N);
                                });
                                churn::<S>();
                                i
                            })
                        })
                        .collect();
                    assert_eq!(hs.into_iter().map(|h| JoinHandleLike::join(h)).sum::<usize>(), N * (N - 1) / 2);
                });
            }

            /// The caller stays on its thread whatever the other task does,
            /// and no other task gets in: a lock that belongs to the thread
            /// stays held by the caller alone.
            #[test]
            fn elsewhere_keeps_the_thread() {
                S::builder().workers(3).run(|| {
                    let hs: Vec<_> = (0..8)
                        .map(|t| {
                            S::spawn(move || {
                                for i in 0..100 {
                                    let before = thread();
                                    let depth = common::enter();
                                    assert_eq!(depth, 0, "another task inside on this thread");
                                    let r = S::elsewhere(|| {
                                        churn::<S>();
                                        t * i
                                    });
                                    assert_eq!(thread(), before);
                                    common::leave();
                                    assert_eq!(r, t * i);
                                    S::yield_now();
                                }
                            })
                        })
                        .collect();
                    for h in hs {
                        JoinHandleLike::join(h);
                    }
                });
            }

            #[test]
            fn nested() {
                S::builder().workers(2).run(|| {
                    let r = S::elsewhere(|| {
                        let a = S::elsewhere(|| { churn::<S>(); 1 });
                        let b = S::blocking(|| 2);
                        a + b + S::elsewhere(|| S::blocking(|| 3))
                    });
                    assert_eq!(r, 6);
                });
            }

            /// Panics come back to the caller, which is a task again.
            #[test]
            fn panics_come_back() {
                S::builder().workers(2).run(|| {
                    let h = S::spawn(|| {
                        let a = std::panic::catch_unwind(|| S::blocking(|| panic!("a")));
                        churn::<S>();
                        let b = std::panic::catch_unwind(|| S::elsewhere(|| panic!("b")));
                        churn::<S>();
                        (a.is_err(), b.is_err())
                    });
                    assert_eq!(JoinHandleLike::join(h), (true, true));
                });
            }

            /// From the starting task, on the starting thread or not, and
            /// pools one after another: threads all end.
            #[test]
            fn from_the_starting_task() {
                for i in 0..40 {
                    S::builder().workers(1 + i % 3).run(|| {
                        let before = thread();
                        S::blocking(|| std::thread::sleep(Duration::from_micros(200)));
                        S::elsewhere(churn::<S>);
                        assert_eq!(thread(), before);
                        churn::<S>();
                        S::elsewhere(|| ());
                    });
                }
            }

            /// The starting thread comes back to its caller itself.
            #[test]
            fn run_returns_on_its_thread() {
                let before = thread();
                for _ in 0..40 {
                    S::builder().workers(2).run(|| {
                        let hs: Vec<_> = (0..6).map(|_| S::spawn(|| { S::elsewhere(churn::<S>); S::blocking(|| ()); })).collect();
                        for h in hs {
                            JoinHandleLike::join(h);
                        }
                    });
                    assert_eq!(thread(), before);
                }
            }

            /// In an async task's poll.
            #[test]
            fn in_a_poll() {
                S::builder().workers(2).run(|| {
                    let sum = <S as cmpth::BlockOnSystem>::block_on(async {
                        let mut hs = Vec::new();
                        for i in 0..8 {
                            hs.push(
                                <S as cmpth::StacklessTaskSystem>::spawn(move || async move {
                                    let before = thread();
                                    let r = S::elsewhere(|| { churn::<S>(); i }) + S::blocking(|| 1);
                                    assert_eq!(thread(), before);
                                    r
                                })
                                .await,
                            );
                        }
                        let mut sum = 0;
                        for h in hs {
                            sum += h.await;
                        }
                        sum
                    });
                    assert_eq!(sum, 36);
                });
            }

            /// A background task that blocks holds up neither another one
            /// nor the program's worker that may be running it.
            #[test]
            fn a_background_task_blocks() {
                static LOCK: Mutex<()> = Mutex::new(());
                let _one = LOCK.lock().unwrap_or_else(|e| e.into_inner());
                S::builder().workers(1).run(|| {
                    for _ in 0..50 {
                        let flag = Arc::new(AtomicBool::new(false));
                        let (f1, f2) = (Arc::clone(&flag), Arc::clone(&flag));
                        let a = <S as StackfulBackgroundSystem>::background(move || {
                            S::blocking(|| until(|| f1.load(Ordering::Acquire)));
                            S::yield_now();
                        });
                        let b = <S as StackfulBackgroundSystem>::background(move || f2.store(true, Ordering::Release));
                        JoinHandleLike::join(b);
                        JoinHandleLike::join(a);
                    }
                });
            }

            /// Likewise while the idle workers of another system run the
            /// background tasks: their threads are not theirs to keep.
            #[test]
            fn background_tasks_block_beside_another_system() {
                cmpth::DefaultDualTaskSystem::builder().workers(2).run(|| {
                    let ended = Arc::new(AtomicUsize::new(0));
                    for _ in 0..50 {
                        for i in 0..4 {
                            let ended = Arc::clone(&ended);
                            let _ = <S as StackfulBackgroundSystem>::background(move || {
                                S::yield_now();
                                let r = S::blocking(|| i) + S::elsewhere(|| { churn::<S>(); 1 });
                                assert_eq!(r, i + 1);
                                ended.fetch_add(1, Ordering::Release);
                            });
                        }
                        cmpth::DefaultDualTaskSystem::yield_now();
                    }
                    until(|| {
                        cmpth::DefaultDualTaskSystem::yield_now();
                        ended.load(Ordering::Acquire) == 200
                    });
                });
            }

            #[test]
            fn without_a_worker_it_runs_in_place() {
                assert_eq!(S::blocking(|| 1) + S::elsewhere(|| 2), 3);
            }
        }
    };
}

pub struct Spin;
cmpth::worker_tls_anchor!(Spin);
cmpth::impl_with_defaults! {
    impl cmpth::UltDualConfig for Spin {
        type Threads = cmpth::SwitchingThreads;
    }
}

pub struct Park;
cmpth::worker_tls_anchor!(Park);
cmpth::impl_with_defaults! {
    impl cmpth::UltDualConfig for Park {
        type Threads = cmpth::SwitchingThreads;
        type Idle = cmpth::SearchIdle;
        const SPARE_THREADS: usize = 1;
    }
}

/// Background tasks of two systems, each run by the other's workers while
/// those run the first's: only the outermost worker's thread can change.
#[test]
fn background_tasks_of_two_systems() {
    type A = cmpth::UltDualSystem<Spin>;
    type B = cmpth::UltDualSystem<Park>;
    fn go<S: StackfulBlockingSystem + StackfulBackgroundSystem>(ended: &Arc<AtomicUsize>) {
        let ended = Arc::clone(ended);
        let _ = <S as StackfulBackgroundSystem>::background(move || {
            for i in 0..20 {
                S::yield_now();
                assert_eq!(S::blocking(|| i), i);
            }
            churn::<S>();
            ended.fetch_add(1, Ordering::Release);
        });
    }
    A::builder().workers(2).run(|| {
        for _ in 0..50 {
            let ended = Arc::new(AtomicUsize::new(0));
            for _ in 0..4 {
                go::<A>(&ended);
                go::<B>(&ended);
            }
            until(|| {
                A::yield_now();
                ended.load(Ordering::Acquire) == 8
            });
            churn::<A>();
        }
    });
}

suite!(spin, cmpth::UltDualSystem<Spin>);
suite!(park, cmpth::UltDualSystem<Park>);
