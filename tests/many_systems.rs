//! More systems in one process than there are fast thread-local slots
//! (`FAST_SLOTS` in `os.rs`): the later ones work like the first.

use cmpth::{JoinHandleLike, SpawnableStackfulTaskSystem, StackfulBuilder, StackfulInitSystem};

fn fib<S: SpawnableStackfulTaskSystem>(n: u64) -> u64 {
    if n < 2 {
        return n;
    }
    let a = S::spawn(move || fib::<S>(n - 1));
    let b = fib::<S>(n - 2);
    JoinHandleLike::join(a) + b
}

fn check<S: StackfulInitSystem + SpawnableStackfulTaskSystem>() {
    let r = S::builder().workers(2).run(|| fib::<S>(12));
    assert_eq!(r, 144);
}

macro_rules! systems {
    ($($name:ident)*) => {
        $(
            pub struct $name;
            cmpth::worker_tls_anchor!($name);
            cmpth::impl_with_defaults! {
                impl cmpth::UltConfig for $name {}
            }
        )*

        /// Twice, on two threads: a slot is used again, and each thread has
        /// its own.
        #[test]
        fn many_systems_in_one_process() {
            let all = || {
                for _ in 0..2 {
                    $(check::<$name>();)*
                }
            };
            std::thread::scope(|s| {
                s.spawn(all);
                s.spawn(all);
            });
        }
    };
}

systems! {
    S00 S01 S02 S03 S04 S05 S06 S07 S08 S09
    S10 S11 S12 S13 S14 S15 S16 S17 S18 S19
    S20 S21 S22 S23 S24 S25 S26 S27 S28 S29
    S30 S31 S32 S33 S34 S35 S36 S37 S38 S39
}
