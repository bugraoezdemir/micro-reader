//! The decoding budget (`memory::reserve`) when one thread reserves twice: it must not
//! wait for room it holds itself. Found 2026-12-14: micro-glancer read through dyna's
//! thread pool under a 64 MB limit, and every read hung.
//!
//! The limit is per process: these tests set it, so they run in their own test program,
//! one at a time.

use std::sync::mpsc;
use std::sync::Mutex;
use std::time::Duration;

use micro_reader::memory;
use rayon::prelude::*;

const MB: usize = 1 << 20;

/// One test at a time: they share the process's budget.
static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

/// Run `f` on a thread of its own; false when it has not finished after `secs` seconds
/// (it hung: the thread is left behind).
fn finishes_within(secs: u64, f: impl FnOnce() + Send + 'static) -> bool {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        f();
        let _ = tx.send(());
    });
    rx.recv_timeout(Duration::from_secs(secs)).is_ok()
}

#[test]
fn a_thread_that_holds_part_of_the_budget_does_not_wait_for_more() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|p| p.into_inner());
    memory::set_limit(Some(64 * MB));
    let (held_tx, held_rx) = mpsc::channel();
    let (free_tx, free_rx) = mpsc::channel::<()>();
    let holder = std::thread::spawn(move || {
        let outer = memory::reserve(60 * MB, "an outer block").unwrap();
        // above the limit, on the thread that holds the rest: taken at once
        let inner = memory::reserve(20 * MB, "an inner block").unwrap();
        held_tx.send(()).unwrap();
        free_rx.recv().unwrap();
        drop(inner);
        drop(outer);
    });
    held_rx
        .recv_timeout(Duration::from_secs(10))
        .expect("the nested reservation waited for room its own thread holds");

    // a thread that holds nothing still waits while the budget is full
    let (got_tx, got_rx) = mpsc::channel();
    let other = std::thread::spawn(move || {
        let r = memory::reserve(20 * MB, "another block").unwrap();
        got_tx.send(()).unwrap();
        drop(r);
    });
    assert!(
        got_rx.recv_timeout(Duration::from_millis(300)).is_err(),
        "a thread holding nothing took room the budget does not have"
    );
    free_tx.send(()).unwrap();
    got_rx
        .recv_timeout(Duration::from_secs(10))
        .expect("the waiting thread never got its room");
    holder.join().unwrap();
    other.join().unwrap();
    memory::set_limit(None);
}

#[test]
fn reads_on_a_callers_thread_pool_that_wait_in_another_pool_do_not_hang() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|p| p.into_inner());
    memory::set_limit(Some(64 * MB));
    // what the read engine does under a caller's pool (dyna's): reserve a batch's memory,
    // then wait for the engine's own pool. While a caller's thread waits in `install`,
    // rayon runs the caller's other reads on it, which reserve again on that thread.
    let done = finishes_within(60, || {
        let caller = rayon::ThreadPoolBuilder::new().num_threads(3).build().unwrap();
        let engine = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        caller.install(|| {
            (0..24).into_par_iter().for_each(|_| {
                let _hold = memory::reserve(20 * MB, "a batch").unwrap();
                engine.install(|| {
                    (0..4).into_par_iter().for_each(|_| {
                        std::thread::sleep(Duration::from_millis(20));
                    })
                });
            })
        });
    });
    memory::set_limit(None);
    assert!(done, "the reads hung: each thread waited for room it held itself");
}
