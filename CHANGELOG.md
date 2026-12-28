# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/),
but this crate is **experimental**: the API may change between releases
without a deprecation cycle (see README "Status").

## [Unreleased]

### Breaking

- `CombiningDelegator` takes its bound from the consumer, which knows what a
  request costs: `DelegatorConsumer::HOLDER_BOUND` (default 0, no bound, as
  before).  `CombiningConfig`, `DefaultCombining` and the delegator's third
  type parameter are gone.  Code that names neither needs no change;
  otherwise move `const BOUND: usize = N;` from the config to
  `const HOLDER_BOUND: usize = N;` in the `impl DelegatorConsumer`, and
  write `CombiningDelegator<S, C>` for `CombiningDelegator<S, C, K>`.
  `FnConsumer` has no bound; a bounded delegator needs a consumer of its
  own.
- The idle policies have one type parameter, an `IdleConfig` (see Added)
  that names their parts.  `ParkIdle`, `SearchIdle` and
  `ParkDualTaskSystem` as such are unchanged; for `SearchIdle<HalfCap>`
  write `SearchIdle<MyIdle>` with

  ```rust
  struct MyIdle;
  cmpth::impl_with_defaults! {
      impl cmpth::IdleConfig for MyIdle {
          type Cap = cmpth::HalfCap;
      }
  }
  ```

  and for `ParkIdle<CondvarWait>` one with `type Wait = cmpth::CondvarWait;`.
- A parked worker no longer keeps the duties' due times; the backup thread
  does.  An `IdlePolicy` of your own parks without a timeout, drops its calls
  of `IdleContext::duty_park_timeout` and `duty_idle_done`, and its `shutdown`
  has no type parameter.  `ParkWait::wait_timeout` and
  `IdleDuties::park_timeout`, `idle_done` and `release_timed` are gone: remove
  them from your implementations.
- `DutyOptions` has more fields: end a literal with `..DutyOptions::DEFAULT`.

### Added

- **More of the scheduler's numbers can be set**, with the previous values
  as defaults:
  - `IdleConfig`, the type parameter of `SpinIdle`, `ParkIdle` and
    `SearchIdle`: their counts and times, and the `Wait` and `Cap` they
    use.  Implement it on a marker type with `impl_with_defaults!` to
    change some of them (`ParkIdle<MyIdle>`).
  - `UltConfig::DEFERRED_YIELD_INTERVAL` and
    `UltDualConfig::DEFERRED_YIELD_INTERVAL` (10 us): how often a worker
    with only deferred tasks yields its base thread.
  - `ScopedConfig::WAIT_DUTY_INTERVAL` (64): how often a task waiting for a
    stolen branch runs the duties.
  - `HANDOFF_YIELD_INTERVAL` of `UltConfig`, `UltDualConfig` and
    `SuspendableSystem` (64): how often a `McsMutex` unlock that waits for
    the next owner yields.
  - `PostConsumer::IDLE_BACKOFF` (16) and `LOCK_SPINS` (64): how far the
    polls of an idle `SlotPostDelegator` back off, and how long
    `with_lock` spins before it yields.

### Changed

- **Duties, alarms and background tasks: when, how and who, apart.**
  - *When*: a `Duty` is a `run(now)` that never waits.  It does one step
    and returns when it next becomes worth running, or `None` until
    requested.  `DutyService::register(spec, duty)` takes a `Spec`: the
    `first` run, and who waits for the duty, `presumed` (a number) or
    `blocked` (a `Blocked` that is asked).  It returns a handle
    (`DutyHandleLike`) whose `request`, like its requesters'
    (`DutyRequesterLike`), only brings a run forward.  Times are on the
    service's own clock (`DutyService::Clock: DutyClock`) and are hints,
    not deadlines.  `duty_fn` makes a closure a `Duty`.
  - *How*: a job that waits is an ordinary task, stackful or stackless.
    `AlarmLike::wait` resumes it at a time or when rung
    (`DutySystem::alarm`, `AlarmRingerLike`).
  - *Who*: `StackfulBackgroundSystem::background` and
    `StacklessBackgroundSystem::background` spawn a task that proceeds
    whatever the program's tasks do, and without a pool.  Systems whose
    base is `OsSystem` have it; one thread at a time runs the background
    tasks of a system, its own or an idle worker's (for
    `DutyOptions::background_turn`, default 20 us), so a background task
    must wait through the system, not block its OS thread.
    `BackgroundLoop` is the loop most such jobs need: a run at a
    time or when rung, and a drop that waits for it.
  - A ready duty runs at once on a worker that loses nothing by it (an
    idle worker, or a task's `yield_now`), most valuable first: the
    parties blocked on it per nanosecond of its measured cost.  A backup
    thread runs it once the blocked parties' lost time exceeds its cost
    plus `DutyOptions::keeper_cost` (default 20 us), or after
    `DutyOptions::idle_cap` (default 1 ms) if no one is blocked.  It is
    the background tasks' thread once there is one.
  - Duties run outside the registry's lock, claimed one at a time.  A run
    may register, request and drop duties, its own included, and a slow
    run delays only its runner.  A duty whose run panics never runs again;
    the others go on.
  - Periods with backoff, deadlines and touches are `PeriodicDuty`, built
    on these (`DutyService::duty` / `on_demand`, `DutyLike`); `paced`
    gives the same pacing to a `BackgroundLoop`.  A service's `IDLE_POLLS`
    and `TOUCHES_PER_PERIOD` (set in `DutyDomain`) say when the period
    backs off and how often a touch counts.  An obligation counts as
    one blocked party, and a touch no longer keeps the backup thread
    asleep.
  - Removed:
    - `DutyPlace`, and the `place` arguments: a poll that may wait is a
      background task.  Without `PostOptions::place`, a post delegator
      whose consumer may wait starts with `PostDelegator::start_waiting`.
    - Waiters (`DutyLike::waiter`, `set_wait_period`,
      `DutyToucherLike::waiter`, `DutyWaiter`, `DutyWaiterOf`): a resource
      that tasks wait on reports them through `Spec::blocked`.
    - `on_demand`'s wait period.
    - `DutyService::Duty`, replaced by `DutyOf<S>` =
      `PeriodicDuty<S::Duties>`, and `DutyToucher` by `PeriodicToucher`.
    - `DutyRegistry::duty` / `on_demand`, replaced by
      `DutyRegistry::register`.
- **A task can keep its base thread while it waits**
  (`StackfulBlockingSystem`), for code in the middle of something that
  belongs to its thread, such as a callback of a C library that holds a
  lock.  A dual system on `OsSystem` opts in with
  `type Threads = SwitchingThreads` in its `UltDualConfig`; the default,
  `FixedThreads`, leaves all of it out.  `blocking(f)`: `f` blocks the thread, and
  the worker goes on on another one.  `elsewhere(f)`: `f` runs as another
  task while the caller stands still on its thread, where nothing else
  runs meanwhile.
- **In a dual system, an async task's poll may use stackful operations**
  (`spawn`, `join`, `yield_now`, `parallel_call`, `block_on`, blocking
  locks).  The poll is suspended and resumed like a ULT, on any worker,
  and its worker goes on with other tasks.  Before, some such calls
  panicked, and a `spawn` could hand the worker's scheduler loop to
  another worker.  The async task itself makes no progress meanwhile, so
  the async forms remain the better choice where there is one.
- **A task's `yield_now` runs the ready duties**, and a worker whose
  yields find no ordinary work acts as idle: it yields its base thread
  once such yields have gone on for 10 µs, and deferring a task there no longer wakes a
  sleeping worker (`WorkerRunQueue::has_ordinary`).
- **`block_on` on a ULT yields when its future woke during its own poll**
  (a future that yields by waking itself, or a completion racing the
  poll): it polls again after the worker's other ready tasks and the ready
  duties, as `yield_now` does.  It used to re-poll at once, so such a wait
  was a spin no other task of the worker could interrupt.

### Fixed

- A process could use at most 16 systems on OS threads; the 17th panicked.
  There is no limit now.
- Yielding tasks of different workers could take several times as long, in
  some processes only: the workers' deferred queues shared a cache line.
- A task may be joined, awaited or dropped from a task of another pool of
  the same system: its descriptor is freed instead of entering that pool's
  lists (an index out of bounds), and the joiner goes on in its own pool.
- A `recurse` frame may be dropped in another pool than the one that made
  it, or outside every pool.
- `JoinHandle::join` could return a wrong value on weakly ordered CPUs
  (ARM): a task found finished while its joiner was about to suspend was
  read without synchronizing with the write of its result.
- **A task woken from another pool of the same system ran there.**  A
  wake (`notify`, a waker, a lock's hand-off) from a worker pushed the
  task onto that worker, or switched into it, even when the task belonged
  to another live pool of the system (two `run`s on different threads):
  it then finished in the wrong pool, whose teardown failed.  Such a task
  now goes to its own pool's external queue.
- **`init()` leaked its pool.**  Dropping the guard never freed the
  scheduler (workers, task pools and their stacks): the scheduler loop's
  abandoned frame kept two references to it.

## [0.5.0] - 2026-11-15

A system is now composed from more axes, each a trait with a default:
what idle workers do (with a parking policy that searches the way Go's
and Tokio's schedulers do), victim selection, dispatch order, duties,
observers and per-worker hooks; `impl_with_defaults!` lets a system name
only what it changes.  The delegator interface is redesigned around
requests and `Poll`, with new delegators beside it; the context switch is
inline assembly with no build script; and duties and post delegators
serve work that only polling can drive (61 commits since 0.4.0).

### Breaking

- **Systems name more axes.** `WorkerSystem` and the config traits gain
  `type Idle: IdlePolicy`, `type Steal: StealPolicy`,
  `type Dispatch: DispatchPolicy`, `type Duties: DutyDomain`,
  `type Observe: SchedObserver` and `type Hooks: WorkerHooks`;
  `UltConfig` and `UltDualConfig` also take `ExternalQueue` and
  `PostConfig`, `UltAsyncConfig` `ExternalQueue`.  Wrap a config impl in
  `impl_with_defaults!` to get the defaults for what it leaves out.  The
  old behaviour is `SpinIdle`, `SweepSteal`, `StandardDispatch`,
  `GlobalDuties`, `NoObserver` and `NoHooks`; the default steal policy is
  now `RandomSweepSteal` (see Changed).  A hand-written `LocalQueue` has
  one more method.
- **Config traits renamed.** `UltIdentity` and `UltAsyncIdentity` are
  `UltConfig` and `UltAsyncConfig`.  Names now follow
  one rule (see README): `*Config` for traits that choose types and
  constants, `*Options` for run-time value structs, `*Policy` for
  behaviour the scheduler calls.
- **A config type gets its TLS anchor through `WorkerTlsAnchor`**, an
  unsafe supertrait of the config traits that
  `cmpth::worker_tls_anchor!(T)` implements; the `worker_tls_anchor`
  member of the config traits is gone.
- **The dual systems are built through the new `UltDualConfig`.**
  `DefaultDualTaskSystem` and `DefaultNestedDualTaskSystem` are aliases
  of `UltDualSystem<M>` over hidden markers instead of structs.  Code
  that names them as types or calls their functions is unchanged; code
  that used one as a value or implemented a foreign trait for it is not.
- **`DefaultDualTaskSystem`'s `SuspendedThread` is `DualResumable`**, so
  its delegator, mutex and barrier can be shared with plain OS threads.
- **Delegator interface redesigned.** A consumer now declares
  `Request<'a>`/`Response` and runs a request with
  `execute(req, cx) -> Poll<Response>`: `Poll::Ready` finishes the call,
  `Poll::Pending` keeps it, with the `Completion` taken by `cx.defer()`;
  a completed call comes back to the delegator from `progress` as a
  `Ready`.  `progress`/`is_active` have defaults.  Callers use
  `Delegator::call(req)` (returns the response; requests may borrow from
  the caller's frame), `with_lock` and, for closures, `FnConsumer` with
  `DelegatorRun::run`.  `start` returns `Pin<Box<Self>>` and dropping the
  delegator stops it (no `stop`).  The `imm`/`del` closure pair,
  `DelegatorConsumer::Work` and the mpsc-style `delegator()`/`Producer`
  are removed.
- **The stackful mutex, condvar and barrier are written against traits.**
  `Mutex`/`MutexCore`, `McsMutex`/`McsCondvar` and `Barrier`/`BarrierCore`
  take `S: StackfulParking` instead of the resumable engine, so a system
  with a scheduler of its own gets them by implementing the traits.
  `MutexCore` and `BarrierCore`'s associated type
  `StackfulSchedulerSystem` is renamed `System`.
- **`ContextPolicy` callbacks are traits that own the switch-out.** The
  `SwitchFn`/`CondSwitchFn` function-pointer types are replaced by one
  callback trait per switch primitive (`SwitchFnLike`, `SwapFnLike`,
  `CondSwitchFnLike`, `RestoreFnLike`); `EntryFn` stays.  A callback
  lands on its destination itself through the new `ContextPolicy::land`
  instead of returning a `Transfer` for the primitive to act on (only a
  conditional switch's callback returns, and only to cancel), so
  `CondTransfer` is removed.  Only custom `ContextPolicy` implementations
  and their direct callers are affected.
- **New system-level traits `DutySystem` and `PostingSystem`.** Every
  system in the crate implements them, as do the config traits' blanket
  impls; a fully hand-written system implements them to use duties and
  post delegators.

### Added

- **Idle policies** (`IdlePolicy`, in `traits`, over an `IdleContext`):
  `SpinIdle` (the previous behaviour, compiled away), `ParkIdle` (block
  the OS thread; `FutexWait` on Linux futex / macOS
  `os_sync_wait_on_address`, or `CondvarWait`), and
  `SearchIdle<C: SearchCap = GoCap>`, the standard parking policy: at most
  `C::cap` idle workers search (`GoCap`: half the busy workers, Go's rule;
  `HalfCap`: half the workers, Tokio's; `FixedCap<N>`) and the others park
  at once.  A searcher spins for twice its average idle period when that
  is below 100 us; producers wake a sleeper only when nobody searches.
- `ParkDualTaskSystem` (`SearchIdle`) and `ParkHalfDualTaskSystem`
  (`SearchIdle<HalfCap>`): `DefaultDualTaskSystem` with parking workers.
- **Steal policies** (`StealPolicy`): `SweepSteal` (every other worker
  once, starting one place further each round), `RandomSteal` (one
  random victim per round) and `RandomSweepSteal` (every other worker
  once from a random start).
- **Dispatch policies** (`DispatchPolicy`): the order of the worker's own
  queue, a steal round and the external queue, one policy for the three
  places a worker picks a task (`Site::Loop`, `Site::Switch`,
  `Site::Wait`).  `StandardDispatch` keeps the previous orders.
- **Scheduler observers** (`SchedObserver`): steal rounds, dispatches,
  idle rounds and parks; `NoObserver` compiles to nothing.
- **Worker hooks** (`WorkerHooks`): `start` runs on a worker's thread
  before it first looks for work and returns a `State` that `stop` takes
  back after it last did.  `NoHooks` (the default), `PinWorkers` (pins
  worker i to the i-th CPU the process may use, Linux) and
  `BackgroundWorkers` (macOS background QoS: efficiency cores at a low
  clock; on fib with 12 workers about a ninth of the energy for 5.5 times
  the time).
- `impl_with_defaults! { impl UltConfig for T { ... } }`: an ordinary
  impl block that gets the documented default for each type it leaves
  out, for `UltConfig`, `UltDualConfig`, `UltAsyncConfig` and
  `ScopedConfig`; a type the trait lacks is a compile error.
- `UltDualSystem<M: UltDualConfig>` and `ScopedSystem<M: ScopedConfig>`.
  `ScopedTaskSystem` is now an alias for `ScopedSystem<DefaultScopedMarker>`
  (`SpinIdle`), so existing code compiles unchanged.
- `LeanFrameContext`, a second `ContextPolicy`: it declares callee-saved
  registers as clobbers instead of saving them all, which wins on
  switch-heavy loops (about 9-13 % on a spawn/join microbenchmark) and
  loses narrowly on register-heavy recursion (1-2 % on fib/nqueens).
  `NativeContext` stays the default.
- **Delegators:** `CombiningDelegator`, with no consumer thread: the lock
  holder runs the requests queued behind it, so it works before any
  worker pool exists and for OS threads.  `CombiningDelegator<S, C, K>`
  takes a `CombiningConfig`; a nonzero `K::BOUND` makes the holder hand
  the lock to the next queued caller after serving that many requests of
  others (`DefaultCombining`: 0, no bound).
- Plain OS threads (not workers) can wait on `DualResumable`;
  `OsSuspendedThread` implements `StackfulResumable`, so the delegators
  also run on `OsSystem`.
- **Duties** (`DutySystem`, `DutyService`, `DutyLike`): work that must be
  checked every so often because nothing announces its result.  A duty is
  an obligation to run at least every period (`S::duty`, e.g. a
  transport's progress engine serving other processes), a wait
  (`S::on_demand`, `DutyLike::waiter`: run every wait period while tasks
  wait on it) or a deadline (`DutyLike::set_deadline`; `S::sleep`
  suspends a task until a timer duty wakes it).  A duty is run, cheapest
  first, by whoever makes the progress anyway (`DutyLike::touch`), by
  idle workers once it is half due, or by a keeper thread asleep until
  the earliest due time; `DutyPlace::Keeper` keeps blocking polls off the
  workers.  Busy workers never check.  While tasks wait on a duty, an
  idle worker searches for a while before it parks, and one parked worker
  sleeps until the duties' next due time so the keeper need not wake.
  A system's `Duties` picks the registry: `GlobalDuties` (the default,
  process-wide; `CMPTH_WAIT_SPIN_US` sets the search time, default 100,
  and `CMPTH_DUTY_QOS=background` lowers the keeper's QoS), `NoDuties`, or
  a static `DutyRegistry::new(DutyOptions)` with its own keeper.  Scoped
  tasks waiting on a join run the duties too.
- **Post delegators** (`PostDelegator`, `PostConsumer`, in
  `resumable::common::sync::post`, re-exported at the root): a post asks
  a consumer to catch up with everything the posting thread did so far
  and returns at once; the consumer serves later, once for many posts,
  and reports the `Ticket`s it covered.  The consumer states which cost
  to keep low (`FavorPosting` or `FavorServing`) and the system's
  `PostConfig` maps that to `SlotPostDelegator` (a post is a store to the
  thread's own slot; the server polls every slot) or `QueuePostDelegator`
  (the first post after a serve lists the slot and asks for a poll; an
  idle delegator never polls).  `PostDelegatorOf<S, C>` names the pick;
  `PostOptions` sets its latency and place.
- `MallocFrame`, a `StackAlloc` from the global allocator without guard
  pages, for stackless frames.
- `bench/`: `ctxbench` (context primitives) and a microbenchmark of one
  delegated call.

### Changed

- **The context switch is inline assembly** (`asm!`) on both AArch64 and
  x86-64, inlined into its call sites, and `make_context` is plain Rust.
  `asm/` and the `cc` build dependency are gone: no build script and no
  assembler are needed.
- The default steal policy is `RandomSweepSteal` instead of the fixed
  sweep: interleaved fib runs at 2/6/12 workers showed no consistent
  difference among the three policies, and it keeps every round a full
  search, which the parking protocol's last check relies on.
- Pool-backed `parallel_call` for `ScopedStackfulTaskSystem` and
  `ScopedStacklessTaskSystem` on the ULT systems (stackful-only,
  stackless-only and dual): `a` runs inline, `b` is a real pushed task;
  an un-stolen `b` is popped back and run as a plain call, with no context
  switch and no join protocol.
- The scoped engine shares its worker core, pool core and idle loop with
  `resumable` instead of keeping its own.
- The dual systems' stackless frames come from `MallocFrame`: about
  0.8 KiB per waiting task instead of 16.7 KiB (a guard-paged page per
  frame on Apple silicon), with no measurable change in spawn/await time.
  Spawned ULTs keep guard-paged stacks.
- `WorkerRunQueue`/`RunQueueStealer`/`Steal`, `IdlePolicy`, `StealPolicy`,
  `DispatchPolicy` and `SchedObserver` moved to `traits::component`;
  still re-exported from their old `resumable::common` modules.
- Workers take tasks woken from outside the pool before their own queue,
  not only when idle.

### Fixed

- Stackless `parallel_call` with a self-recursive `b` failed to compile
  (an infinitely sized future; `b` is now a pushed task).
- `McsDelegator`: releasing the lock to a caller waiting for it parked the
  releasing thread in the consumer's slot; a caller whose call was kept
  could be left asleep with the lock held (`unlock_and_wait` now follows
  the C++ reference); a caller completed by `progress` just before the
  consumer went idle was never woken.
- `RingBufDelegator`: the lock was never released and the holder never
  found its successor; a caller could queue behind a holder that had
  already released the lock, and sleep forever.
- `OsDelegator`: it crashed once moved (e.g. into an `Arc`), since its
  consumer thread kept the old address; a caller that missed the lock was
  never woken; the consumer held the lock while waiting, so every call
  went to the consumer thread.  Calls now run inline under the mutex.
- A task woken by an OS thread never ran while its worker's tasks kept
  yielding to each other (it waited in the external queue, which only the
  idle path drained); a lock handed to it from an OS thread deadlocked
  everything behind it.

## [0.4.0] - 2026-08-11

Large internal trait-ladder refactor (52 commits since 0.3.2). The
worker-pool axis (`Base`/`SuspendedToken`/`RunQueue`/`Lookup`/`Worker`) and
the task-descriptor-pooling axis (`Desc`/`Pool`/`AsyncPool`/`ExternalQueue`)
are now independent traits (`WorkerSystem` / `PoolSystem`) instead of one
combined `SchedulerSystem`, and `scoped::ScopedTaskSystem` implements
`WorkerSystem` directly — the first non-`resumable` implementation, proving
the axis is genuinely swappable rather than declared-but-single-implementation.

### Breaking

- **`ThreadSystem` removed**, split into independent capability traits:
  - `SpawnableStackfulTaskSystem` — `spawn`/`yield_now` (what `ThreadSystem`
    used to require of everyone).
  - `StackfulSyncSystem` — `Mutex`/`Barrier`.
  - `BlockOnSystem` — `block_on`.
  - `DelegationSystem` — `Delegator` (RDMA-style request delegation).
  - `NestableSystem` — `ThreadSpecific` (TLS, needed to nest one system
    inside another).

  Code that did `use cmpth::ThreadSystem;` and called `.spawn()`/`.join()`
  only needs `SpawnableStackfulTaskSystem` now. Code that also used
  `block_on`/`Mutex`/`Barrier`/`Delegator`/nesting needs the matching trait(s)
  imported alongside it.

- **`WorkerDeque` replaced by `WorkerRunQueue`.** The old trait's
  position-based `push_top`/`push_bottom`/`try_pop_top`/`try_steal_bottom`
  is replaced by intent-based `push` (run next)/`defer` (run after
  already-queued work)/`try_pop`/`try_steal`. `CrossbeamDeque` and
  `SpinDeque` are renamed to `HybridRunQueue` and `SpinRunQueue`. This also
  fixes stackful `yield_now()`, which previously silently degraded to LIFO
  re-queueing because no lock-free deque could actually implement
  `push_bottom` (see `HybridRunQueue`'s two-queue design).

- **`Worker` trait narrowed and renamed to `WorkerOps`.** It now only
  exposes `current()`. The descriptor-typed accessors it used to carry
  (`cur_task`, `external_queue`, `polling_async`, …) moved to an
  internal-only `DescWorkerOps` trait (not part of the public API), since a
  `WorkerSystem` with no pooled-descriptor concept (like `scoped`) has no
  use for them.

- **`DescPool::alloc` returns an owned `SuspendedTaskToken<D>` instead of a
  raw `*mut D`.** Affects anyone implementing a custom `DescPool`.

- **`run(num_workers, f)` free function replaced by a builder.** Use
  `StackfulBuilder`/`StacklessBuilder`, or `StackfulInitSystem`/
  `StacklessInitSystem` for standalone (non-blocking) pool initialization.
  ULT stack size is now configurable through the same builder.

- **`StackfulOnlyResumable` renamed to `StackfulOnlyResumableCore`.**

- **`ExternalQueue::on_start` removed.** A queue that needs a dedicated
  poller (`PollerUltQueue`) now declares `NEEDS_SERVICE = true` and
  implements `run_service`/`stop_service`; the pool's own `init` spawns and
  joins it as an ordinary task instead of the queue managing its own thread
  lifecycle.

- **`SchedulerSystem` split into `WorkerSystem` + `PoolSystem`.** Anyone
  implementing `SchedulerSystem` by hand (the documented escape hatch for
  fully custom policy composition) now implements both narrower traits
  instead of one combined one.

### Added

- `available_parallelism()` helper.
- `scoped::ScopedTaskSystem` now implements `WorkerSystem`, sharing the
  worker-pool/deque/lookup infrastructure with `resumable`'s stackful and
  stackless engines instead of a fully separate implementation. Task
  representation (`TaskRef`, stack-resident, no pooled allocation) is
  unchanged — this integration does not affect `parallel_call`'s
  measured performance advantage.
  `TaskExitSink`, `HandoffTaskDesc`, `WakerTaskDesc` — replace the previous
  `JoinState`/`WakeOutcome` enum-returning join protocol with a
  method-based one that doesn't expose flavor-irrelevant variants to
  descriptors that can't reach them.

### Fixed

- Stackless `yield_now()` was a no-op in some paths; it now actually
  yields.
- A `PollerUltQueue` hang (a pre-existing defect, not a regression from
  this release) is fixed; its previously-`#[ignore]`d regression test now
  runs.

## [0.3.2] and earlier

Not tracked in this file. See `git tag` / `git log` for history up to
`v0.3.2`.
