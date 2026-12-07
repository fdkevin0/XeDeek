//! Physical-first CPU topology detection, core pinning, and hybrid spin-then-park pool.
//!
//! Spins for `200_000` `std::hint::spin_loop()` iterations (~1-2 ms on Zen 4)
//! between consecutive MoE layers to eliminate OS futex wake jitter, then parks
//! cleanly via `std::thread::park()` when idle between requests.

use std::collections::BTreeMap;
use std::fs;
use std::hint::spin_loop;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{fence, AtomicBool, AtomicPtr, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle, Thread};

const SPIN_LIMIT: u32 = 200_000;

/// Detected CPU core topology with physical cores spread round-robin across L3/CCD domains
/// before SMT siblings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CpuTopology {
    /// Number of distinct physical cores detected.
    pub physical_cores: usize,
    /// Number of physical cores in each detected `(package, L3/CCX)` cache domain.
    pub l3_domain_sizes: Vec<usize>,
    /// Logical CPU IDs ordered round-robin across L3/CCD domains (physical cores first, then SMT siblings).
    pub cpu_order: Vec<usize>,
}

impl CpuTopology {
    /// Returns strictly increasing cumulative physical core counts at each L3/CCX boundary
    /// (e.g. `[4, 8, 12, 16, ...]` on 4-core/CCX Zen 2 EPYC, `[6]` on 6-core single-CCD Zen 4).
    #[must_use]
    pub fn ccx_cumulative_physical_counts(&self) -> Vec<usize> {
        let mut out = Vec::with_capacity(self.l3_domain_sizes.len());
        let mut acc = 0usize;
        for &sz in &self.l3_domain_sizes {
            if sz > 0 {
                acc += sz;
                out.push(acc);
            }
        }
        if out.is_empty() {
            out.push(self.physical_cores.max(1));
        }
        out
    }
}

/// Detects physical-cores-first, L3/CCD-spread logical CPU ordering restricted to
/// the process's `sched_getaffinity` mask (safe inside non-contiguous container / LXC `cpuset`s).
#[must_use]
pub fn detect_cpu_topology() -> CpuTopology {
    let allowed = allowed_cpu_ids();
    let entries: Vec<(usize, i32, i32, usize)> = allowed
        .into_iter()
        .map(|cpu| {
            let pkg_id = read_sysfs_i32(cpu, "topology/physical_package_id").unwrap_or(0);
            let core_id = read_sysfs_i32(cpu, "topology/core_id").unwrap_or(cpu as i32);
            let l3_id = read_sysfs_l3_domain(cpu).unwrap_or(pkg_id.max(0) as usize);
            (cpu, pkg_id, core_id, l3_id)
        })
        .collect();
    order_cpus_from_info(&entries)
}

/// Orders `(cpu_id, pkg_id, core_id, l3_id)` physical-cores-first and round-robin across
/// L3/CCD domains so `SpinPool` saturates all memory channels on multi-CCD EPYC at `1T-2T/CCD`
/// while preserving identical linear core order on single-CCD CPUs.
#[must_use]
pub fn order_cpus_from_info(entries: &[(usize, i32, i32, usize)]) -> CpuTopology {
    if entries.is_empty() {
        return CpuTopology {
            physical_cores: 1,
            l3_domain_sizes: vec![1],
            cpu_order: vec![0],
        };
    }
    let mut core_to_cpus: BTreeMap<(i32, i32), (usize, Vec<usize>)> = BTreeMap::new();
    for &(cpu, pkg_id, core_id, l3_id) in entries {
        let entry = core_to_cpus
            .entry((pkg_id, core_id))
            .or_insert_with(|| (l3_id, Vec::new()));
        if !entry.1.contains(&cpu) {
            entry.1.push(cpu);
        }
    }
    let physical_cores = core_to_cpus.len().max(1);
    let mut ccd_cores: BTreeMap<(i32, usize), Vec<Vec<usize>>> = BTreeMap::new();
    let mut max_smt = 1usize;
    for ((pkg_id, _core_id), (l3_id, mut cpus)) in core_to_cpus {
        cpus.sort_unstable();
        max_smt = max_smt.max(cpus.len());
        ccd_cores.entry((pkg_id, l3_id)).or_default().push(cpus);
    }

    let l3_domain_sizes: Vec<usize> = ccd_cores.values().map(Vec::len).collect();
    let max_in_ccd = ccd_cores.values().map(Vec::len).max().unwrap_or(0);
    let mut cpu_order = Vec::with_capacity(entries.len());
    for smt_slot in 0..max_smt {
        for ccd_idx in 0..max_in_ccd {
            for cores in ccd_cores.values() {
                if let Some(cpu) = cores.get(ccd_idx).and_then(|c| c.get(smt_slot).copied()) {
                    cpu_order.push(cpu);
                }
            }
        }
    }
    CpuTopology {
        physical_cores,
        l3_domain_sizes,
        cpu_order,
    }
}

/// Returns logical CPU IDs ordered physical-cores-first before SMT siblings.
#[must_use]
pub fn build_physical_first_cpu_order() -> Vec<usize> {
    detect_cpu_topology().cpu_order
}

fn allowed_cpu_ids() -> Vec<usize> {
    #[cfg(target_os = "linux")]
    {
        // SAFETY: `cpu_set_t` is a plain C bitmask POD type; all-zeroes is a valid empty set.
        let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
        // SAFETY: `set` is valid and `sched_getaffinity(0, ...)` writes at most `size_of::<libc::cpu_set_t>()`.
        let rc = unsafe {
            libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &raw mut set)
        };
        if rc == 0 {
            let mut out = Vec::new();
            for cpu in 0..libc::CPU_SETSIZE as usize {
                // SAFETY: `cpu < CPU_SETSIZE`.
                if unsafe { libc::CPU_ISSET(cpu, &set) } {
                    out.push(cpu);
                }
            }
            if !out.is_empty() {
                return out;
            }
        }
    }
    let hw = thread::available_parallelism()
        .map_or(1, usize::from)
        .max(1);
    (0..hw).collect()
}

fn read_sysfs_i32(cpu: usize, rel: &str) -> Option<i32> {
    let path = format!("/sys/devices/system/cpu/cpu{cpu}/{rel}");
    fs::read_to_string(path).ok()?.trim().parse::<i32>().ok()
}

fn read_sysfs_l3_domain(cpu: usize) -> Option<usize> {
    let path = format!("/sys/devices/system/cpu/cpu{cpu}/cache/index3/shared_cpu_list");
    let text = fs::read_to_string(path).ok()?;
    parse_min_cpu_in_list(&text)
}

fn parse_min_cpu_in_list(list: &str) -> Option<usize> {
    list.trim()
        .split(',')
        .filter_map(|part| part.split('-').next()?.trim().parse::<usize>().ok())
        .min()
}

/// Pins the calling thread to logical CPU `cpu_id` via `libc::sched_setaffinity`.
pub fn pin_current_thread(cpu_id: usize) {
    #[cfg(target_os = "linux")]
    {
        if cpu_id >= libc::CPU_SETSIZE as usize {
            return;
        }
        // SAFETY: `cpu_set_t` is zero-initialized via `CPU_ZERO`, `cpu_id < CPU_SETSIZE`
        // is verified, and `sched_setaffinity(0, ...)` pins the calling thread.
        unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            libc::CPU_ZERO(&mut set);
            libc::CPU_SET(cpu_id, &mut set);
            let _ =
                libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &raw const set);
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = cpu_id;
    }
}

#[repr(align(64))]
struct CacheAligned<T>(T);

struct PoolShared {
    num_threads: usize,
    epoch: CacheAligned<AtomicU64>,
    done_epochs: Vec<CacheAligned<AtomicU64>>,
    stop: CacheAligned<AtomicBool>,
    task_ptr: CacheAligned<AtomicPtr<()>>,
    task_fn: CacheAligned<AtomicPtr<()>>,
    parked: Vec<CacheAligned<AtomicBool>>,
    worker_panic: std::sync::Mutex<Option<Box<dyn std::any::Any + Send>>>,
}

/// Persistent physical-core-pinned thread pool with 200k-cycle hybrid spin-then-park.
pub struct SpinPool {
    shared: Arc<PoolShared>,
    workers: Vec<JoinHandle<()>>,
    worker_threads: Vec<Thread>,
    cpu0: Option<usize>,
}

impl std::fmt::Debug for SpinPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SpinPool")
            .field("num_threads", &self.shared.num_threads)
            .field("cpu0", &self.cpu0)
            .finish_non_exhaustive()
    }
}

impl SpinPool {
    /// Creates a `SpinPool` with `num_threads` threads (`0` = detected physical cores).
    ///
    /// # Panics
    /// Panics if the OS refuses to spawn a worker thread. Prefer [`Self::try_new`] when
    /// thread creation failure should be handled gracefully.
    #[must_use]
    pub fn new(num_threads: usize) -> Self {
        Self::try_new(num_threads).expect("failed to spawn SpinPool worker thread")
    }

    /// Fallible constructor creating a `SpinPool` with `num_threads` threads (`0` = physical cores).
    pub fn try_new(num_threads: usize) -> Result<Self, crate::error::CpuMoeError> {
        let topo = detect_cpu_topology();
        Self::try_with_topology(num_threads, &topo)
    }

    /// Creates a `SpinPool` using an explicit `CpuTopology`.
    ///
    /// # Panics
    /// Panics if the OS refuses to spawn a worker thread.
    #[must_use]
    pub fn with_topology(num_threads: usize, topo: &CpuTopology) -> Self {
        Self::try_with_topology(num_threads, topo).expect("failed to spawn SpinPool worker thread")
    }

    /// Fallible constructor creating a `SpinPool` using an explicit `CpuTopology`.
    pub fn try_with_topology(
        num_threads: usize,
        topo: &CpuTopology,
    ) -> Result<Self, crate::error::CpuMoeError> {
        let count = if num_threads == 0 {
            topo.physical_cores.max(1)
        } else {
            num_threads.max(1)
        };

        let cpu0 = if count > 1 {
            topo.cpu_order.first().copied()
        } else {
            None
        };
        if let Some(c0) = cpu0 {
            pin_current_thread(c0);
        }

        let worker_count = count - 1;
        let mut parked = Vec::with_capacity(worker_count);
        let mut done_epochs = Vec::with_capacity(worker_count);
        for _ in 0..worker_count {
            parked.push(CacheAligned(AtomicBool::new(false)));
            done_epochs.push(CacheAligned(AtomicU64::new(0)));
        }

        let shared = Arc::new(PoolShared {
            num_threads: count,
            epoch: CacheAligned(AtomicU64::new(0)),
            done_epochs,
            stop: CacheAligned(AtomicBool::new(false)),
            task_ptr: CacheAligned(AtomicPtr::new(std::ptr::null_mut())),
            task_fn: CacheAligned(AtomicPtr::new(std::ptr::null_mut())),
            parked,
            worker_panic: std::sync::Mutex::new(None),
        });

        let mut workers = Vec::with_capacity(worker_count);
        let mut worker_threads = Vec::with_capacity(worker_count);
        for tid in 1..count {
            let cpu = if topo.cpu_order.is_empty() {
                tid
            } else {
                topo.cpu_order[tid % topo.cpu_order.len()]
            };
            let shared_w = Arc::clone(&shared);
            match thread::Builder::new()
                .name(format!("xedeek-moe-{tid}"))
                .spawn(move || worker_loop(&shared_w, tid, cpu))
            {
                Ok(handle) => {
                    worker_threads.push(handle.thread().clone());
                    workers.push(handle);
                }
                Err(err) => {
                    shared.stop.0.store(true, Ordering::Release);
                    shared.epoch.0.fetch_add(1, Ordering::Release);
                    fence(Ordering::SeqCst);
                    for thr in &worker_threads {
                        thr.unpark();
                    }
                    for handle in workers.drain(..) {
                        let _ = handle.join();
                    }
                    return Err(err.into());
                }
            }
        }

        Ok(Self {
            shared,
            workers,
            worker_threads,
            cpu0,
        })
    }

    /// Designated primary CPU core for the coordinator thread (`tid = 0`), if pinned.
    #[must_use]
    pub const fn primary_cpu(&self) -> Option<usize> {
        self.cpu0
    }

    /// Pins the calling coordinator thread (`tid = 0`) to the first physical core in `cpu_order`.
    pub fn pin_main_thread(&self) {
        if let Some(cpu0) = self.cpu0 {
            pin_current_thread(cpu0);
        }
    }

    /// Number of threads in this pool (including the caller thread `tid = 0`).
    #[must_use]
    pub fn num_threads(&self) -> usize {
        self.shared.num_threads
    }

    /// Executes `f(tid, num_threads)` in parallel across all threads in the pool.
    ///
    /// Requires `&mut self` so concurrent or re-entrant dispatches are prevented at compile time.
    pub fn run<F>(&mut self, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        let n = self.shared.num_threads;
        if n <= 1 {
            f(0, 1);
            return;
        }

        fn call_task<F: Fn(usize, usize) + Sync>(ctx: *const (), tid: usize, n: usize) {
            // SAFETY: `ctx` points to the live stack-allocated `F` on the coordinator
            // thread, which holds `&mut SpinPool` exclusively and waits for every
            // worker's `done_epochs` before returning.
            let func = unsafe { &*(ctx.cast::<F>()) };
            func(tid, n);
        }

        let fn_ptr = (call_task::<F> as fn(*const (), usize, usize)) as *mut ();
        let ctx_ptr = (&raw const f).cast::<()>().cast_mut();

        self.shared.task_ptr.0.store(ctx_ptr, Ordering::Relaxed);
        self.shared.task_fn.0.store(fn_ptr, Ordering::Relaxed);
        let next_ep = self.shared.epoch.0.fetch_add(1, Ordering::Release) + 1;
        fence(Ordering::SeqCst);

        for (idx, thr) in self.worker_threads.iter().enumerate() {
            if self.shared.parked[idx].0.load(Ordering::Acquire) {
                thr.unpark();
            }
        }

        let res = catch_unwind(AssertUnwindSafe(|| f(0, n)));
        for done_slot in &self.shared.done_epochs {
            while done_slot.0.load(Ordering::Acquire) < next_ep {
                spin_loop();
            }
        }
        self.shared
            .task_ptr
            .0
            .store(std::ptr::null_mut(), Ordering::Relaxed);
        self.shared
            .task_fn
            .0
            .store(std::ptr::null_mut(), Ordering::Relaxed);

        let worker_err = self
            .shared
            .worker_panic
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();

        if let Err(payload) = res {
            std::panic::resume_unwind(payload);
        }
        if let Some(payload) = worker_err {
            std::panic::resume_unwind(payload);
        }
    }

    /// Splits `slice` into up to `num_threads()` disjoint mutable chunks aligned to
    /// `granularity` elements (except possibly the final chunk) and runs
    /// `f(tid, num_threads, elem_offset, chunk)` in parallel across the pool.
    ///
    /// Threads assigned an empty range are skipped.
    pub fn run_chunks_mut<T: Send, F>(&mut self, slice: &mut [T], granularity: usize, f: F)
    where
        F: Fn(usize, usize, usize, &mut [T]) + Sync,
    {
        struct DisjointMutPtr<T>(*mut T);
        impl<T> DisjointMutPtr<T> {
            fn ptr(&self) -> *mut T {
                self.0
            }
        }
        // SAFETY: Each worker accesses a strictly disjoint index sub-range of `slice`
        // and `SpinPool::run` joins all workers before `slice` borrow ends.
        unsafe impl<T: Send> Sync for DisjointMutPtr<T> {}

        let len = slice.len();
        if len == 0 {
            return;
        }
        let gran = granularity.max(1);
        let units = len / gran;
        if units == 0 || self.shared.num_threads <= 1 {
            f(0, self.shared.num_threads, 0, slice);
            return;
        }
        let base = DisjointMutPtr(slice.as_mut_ptr());
        self.run(|tid, nt| {
            let ub = (units * tid) / nt;
            let ue = (units * (tid + 1)) / nt;
            let start = ub * gran;
            let end = if tid + 1 == nt { len } else { ue * gran };
            if start >= end {
                return;
            }
            // SAFETY: Ranges `[start..end)` partition `0..len` with zero overlap across `tid`,
            // and `base.ptr()` remains valid for the entire duration of `self.run`.
            let chunk =
                unsafe { std::slice::from_raw_parts_mut(base.ptr().add(start), end - start) };
            f(tid, nt, start, chunk);
        });
    }
}

impl Drop for SpinPool {
    fn drop(&mut self) {
        self.shared.stop.0.store(true, Ordering::Release);
        self.shared.epoch.0.fetch_add(1, Ordering::Release);
        fence(Ordering::SeqCst);
        for thr in &self.worker_threads {
            thr.unpark();
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

fn worker_loop(shared: &PoolShared, tid: usize, cpu: usize) {
    pin_current_thread(cpu);
    let mut seen = 0u64;
    let n = shared.num_threads;
    let park_slot = &shared.parked[tid - 1].0;

    loop {
        let mut spins = 0u32;
        loop {
            let ep = shared.epoch.0.load(Ordering::Acquire);
            if ep != seen {
                seen = ep;
                break;
            }
            if shared.stop.0.load(Ordering::Acquire) {
                return;
            }
            if spins < SPIN_LIMIT {
                spin_loop();
                spins += 1;
            } else {
                park_slot.store(true, Ordering::Release);
                fence(Ordering::SeqCst);
                if shared.epoch.0.load(Ordering::Acquire) == seen
                    && !shared.stop.0.load(Ordering::Acquire)
                {
                    thread::park();
                }
                park_slot.store(false, Ordering::Release);
                spins = 0;
            }
        }

        if shared.stop.0.load(Ordering::Acquire) {
            return;
        }

        let ctx = shared.task_ptr.0.load(Ordering::Relaxed);
        let fn_ptr = shared.task_fn.0.load(Ordering::Relaxed);
        if !ctx.is_null() && !fn_ptr.is_null() {
            // SAFETY: `fn_ptr` was converted from `fn(*const (), usize, usize)` and
            // `ctx` stays valid until `done_count` reaches `n - 1`.
            let func: fn(*const (), usize, usize) = unsafe { std::mem::transmute(fn_ptr) };
            if let Err(payload) = catch_unwind(AssertUnwindSafe(|| func(ctx, tid, n))) {
                let mut slot = shared
                    .worker_panic
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if slot.is_none() {
                    *slot = Some(payload);
                }
            }
        }
        shared.done_epochs[tid - 1].0.store(seen, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn container_lxc_non_contiguous_cpuset_ccd_spread() {
        // EPYC 7532 mock: 8 L3/CCD domains (4 cores/domain, SMT +32), non-contiguous container / LXC
        // cpuset mixing SMT pairs like 0/32, 6/38, 9/41 while omitting offline CPUs.
        let allowed: [usize; 32] = [
            0, 1, 4, 5, 6, 9, 10, 11, 12, 14, 16, 17, 20, 23, 24, 25, 26, 27, 28, 29, 32, 38, 39,
            40, 41, 45, 50, 56, 58, 61, 62, 63,
        ];
        let entries: Vec<(usize, i32, i32, usize)> = allowed
            .iter()
            .map(|&cpu| {
                let phys = cpu % 32;
                let l3 = (phys / 4) * 4;
                (cpu, 0, phys as i32, l3)
            })
            .collect();
        let topo = order_cpus_from_info(&entries);
        // Physical cores = 26 unique cores (32 CPUs minus 6 SMT sibling pairs: 0/32, 6/38, 9/41, 24/56, 26/58, 29/61).
        assert_eq!(topo.physical_cores, 26);
        assert_eq!(topo.cpu_order.len(), 32);
        assert_eq!(topo.l3_domain_sizes, vec![2, 4, 4, 3, 3, 2, 4, 4]);
        assert_eq!(
            topo.ccx_cumulative_physical_counts(),
            vec![2, 6, 10, 13, 16, 18, 22, 26]
        );
        // Round-robin CCD-spread hits all 8 L3/CCD domains once in first 8T and twice in first 16T.
        let first8_ccds: Vec<usize> = topo.cpu_order[..8].iter().map(|&c| (c % 32) / 4).collect();
        assert_eq!(first8_ccds, vec![0, 1, 2, 3, 4, 5, 6, 7]);
        let next8_ccds: Vec<usize> = topo.cpu_order[8..16]
            .iter()
            .map(|&c| (c % 32) / 4)
            .collect();
        assert_eq!(next8_ccds, vec![0, 1, 2, 3, 4, 5, 6, 7]);
        // All first `physical_cores` entries must have distinct core IDs (no SMT collision).
        let mut phys_cores: Vec<usize> = topo.cpu_order[..topo.physical_cores]
            .iter()
            .map(|&c| c % 32)
            .collect();
        phys_cores.sort_unstable();
        phys_cores.dedup();
        assert_eq!(phys_cores.len(), topo.physical_cores);
    }

    #[test]
    fn parse_min_cpu_in_list_handles_sysfs_ranges_and_commas() {
        assert_eq!(parse_min_cpu_in_list("0-3\n"), Some(0));
        assert_eq!(parse_min_cpu_in_list("4-7,36-39"), Some(4));
        assert_eq!(parse_min_cpu_in_list("12,13,14,15"), Some(12));
        assert_eq!(parse_min_cpu_in_list("16-19,8-11"), Some(8));
        assert_eq!(parse_min_cpu_in_list(""), None);
    }

    #[test]
    fn run_chunks_mut_writes_disjoint_aligned_ranges() {
        let mut pool = SpinPool::new(4);
        let mut buf = vec![0usize; 16 * 13 + 5];
        pool.run_chunks_mut(&mut buf, 16, |_tid, _nt, elem_offset, chunk| {
            assert_eq!(
                elem_offset % 16,
                0,
                "chunk offset must be granularity-aligned"
            );
            for (i, slot) in chunk.iter_mut().enumerate() {
                *slot = elem_offset + i + 1;
            }
        });
        let expected: Vec<usize> = (1..=buf.len()).collect();
        assert_eq!(buf, expected);
    }
}
