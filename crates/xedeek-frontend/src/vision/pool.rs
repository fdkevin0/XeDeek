//! Dedicated isolated `rayon::ThreadPool` for CPU Vision Encoding (`xedeek-vit-*`).
//!
//! Isolates nested Rayon parallelism inside [`super::CpuVisionEncoder`] away from the global
//! Rayon pool and `SpinPool` MoE cores, pinning each worker thread on startup via an injected
//! affinity callback so `xedeek-frontend` stays independent of OS/FFI crates.

use std::sync::Arc;

use super::error::VisionError;

/// Isolated CPU thread pool executing ViT SGEMM/attention parallelism on planned CPU cores.
#[derive(Debug)]
pub struct VisionThreadPool {
    pool: rayon::ThreadPool,
    cpus: Vec<usize>,
}

impl VisionThreadPool {
    /// Creates a dedicated `rayon::ThreadPool` with `cpus.len().max(1)` worker threads named
    /// `xedeek-vit-{i}`, invoking `pin_fn(cpu)` once per worker thread on startup.
    pub fn new<F>(cpus: Vec<usize>, pin_fn: F) -> Result<Self, VisionError>
    where
        F: Fn(usize) + Send + Sync + 'static,
    {
        let num_threads = cpus.len().max(1);
        let pin_cpus = Arc::new(cpus.clone());
        let pin_fn = Arc::new(pin_fn);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(num_threads)
            .thread_name(|idx| format!("xedeek-vit-{idx}"))
            .start_handler(move |idx| {
                if let Some(&cpu) = pin_cpus.get(idx) {
                    pin_fn(cpu);
                }
            })
            .build()
            .map_err(|e| VisionError::ThreadPoolBuild(e.to_string()))?;
        Ok(Self { pool, cpus })
    }

    /// Executes `op` inside this isolated Rayon pool so all nested `par_iter` calls stay on
    /// the dedicated `xedeek-vit-*` worker threads.
    pub fn install<OP, R>(&self, op: OP) -> R
    where
        OP: FnOnce() -> R + Send,
        R: Send,
    {
        self.pool.install(op)
    }

    /// Number of worker threads in this isolated pool (`>= 1`).
    #[must_use]
    pub fn num_threads(&self) -> usize {
        self.pool.current_num_threads()
    }

    /// Logical CPU IDs assigned to worker threads.
    #[must_use]
    pub fn cpus(&self) -> &[usize] {
        &self.cpus
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use rayon::prelude::*;

    use super::*;

    fn collect_sorted_names(pool: &VisionThreadPool) -> Vec<String> {
        let mut names: Vec<String> = pool.install(|| {
            rayon::broadcast(|_| std::thread::current().name().unwrap_or_default().to_owned())
        });
        names.sort();
        names
    }

    fn collect_sorted_cpus(recorded: &Mutex<Vec<usize>>) -> Vec<usize> {
        let mut cpus = recorded
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        cpus.sort_unstable();
        cpus
    }

    #[test]
    fn vision_thread_pool_names_workers_pins_planned_cpus_and_isolates_par_iter() {
        let planned = vec![4, 5, 6];
        let recorded = Arc::new(Mutex::new(Vec::new()));
        let rec_clone = Arc::clone(&recorded);
        let pool = VisionThreadPool::new(planned.clone(), move |cpu| {
            rec_clone
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(cpu);
        })
        .expect("build isolated vision pool");

        assert_eq!(pool.num_threads(), 3);
        assert_eq!(pool.cpus(), &[4, 5, 6]);
        assert_eq!(
            collect_sorted_names(&pool),
            vec!["xedeek-vit-0", "xedeek-vit-1", "xedeek-vit-2"]
        );
        assert_eq!(collect_sorted_cpus(&recorded), planned);

        let all_isolated = pool.install(|| {
            (0..64)
                .into_par_iter()
                .map(|_| {
                    std::thread::current()
                        .name()
                        .is_some_and(|n| n.starts_with("xedeek-vit-"))
                })
                .all(|ok| ok)
        });
        assert!(all_isolated);
    }
}
