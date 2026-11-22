//! Cost of bringing a one-worker pool up and down from an OS thread, the
//! shape of "run this batch as ULTs, then go back to being a plain thread".
//!
//! ```text
//! cargo run --release -p cmpth-bench --example init_cost [ITERS]
//! ```
//!
//! Prints the mean nanoseconds of `builder().workers(1).init()` + drop,
//! empty and with 4 spawned-and-joined tasks inside, for a few systems.
use cmpth::{JoinHandleLike, SpawnableStackfulTaskSystem, StackfulBuilder, StackfulInitSystem};
use std::time::Instant;

fn measure<S>(name: &str, iters: u32)
where
    S: StackfulInitSystem + SpawnableStackfulTaskSystem,
{
    for (label, tasks) in [("empty", 0usize), ("4 tasks", 4)] {
        // warm up the allocator and the TLS slot
        for _ in 0..100 {
            let g = S::builder().workers(1).init();
            drop(g);
        }
        let t = Instant::now();
        for _ in 0..iters {
            let g = S::builder().workers(1).init();
            let hs: Vec<_> = (0..tasks).map(|i| S::spawn(move || i)).collect();
            for h in hs {
                std::hint::black_box(h.join());
            }
            drop(g);
        }
        let ns = t.elapsed().as_nanos() as f64 / iters as f64;
        println!("{name:24} {label:8} {ns:10.0} ns");
    }
    // reference: the same 4 tasks inside one long-lived pool
    let g = S::builder().workers(1).init();
    let t = Instant::now();
    for _ in 0..iters {
        let hs: Vec<_> = (0..4usize).map(|i| S::spawn(move || i)).collect();
        for h in hs {
            std::hint::black_box(h.join());
        }
    }
    let ns = t.elapsed().as_nanos() as f64 / iters as f64;
    drop(g);
    println!("{name:24} {:8} {ns:10.0} ns", "4 in one");
}

fn main() {
    let iters: u32 = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(20_000);
    measure::<cmpth::DefaultDualTaskSystem>("DefaultDualTaskSystem", iters);
    measure::<cmpth::YieldDualTaskSystem>("YieldDualTaskSystem", iters);
    measure::<cmpth::ParkDualTaskSystem>("ParkDualTaskSystem", iters);
}
