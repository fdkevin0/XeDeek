//! Permanent CPU & Instruction-Set (AVX-512 / AVX2 / SpinPool) LLM Operator Benchmark Suite.
//!
//! Measures:
//! 1. Host CPU & topology fingerprint (model, SIMD ISA flags, visible cores, L3/CCD count).
//! 2. Host memory read roofline & CCD thread scaling across `SpinPool` (`>= 256 MiB` cold-L3).
//! 3. Cold-MoE dequant-GEMV operators (`M=1`, `>= 256 MiB` weight rotation) across AVX-512 & AVX2.
//! 4. PLE `ReadOnlyMmap` random small-row lookup latency under `MADV_NOHUGEPAGE + MADV_RANDOM`.
//!
//! Usage:
//! ```bash
//! CARGO_TARGET_DIR=/tmp/xedeek-cpu-bench-target RUSTFLAGS="-Ctarget-cpu=x86-64-v3" \
//!   cargo run --release -p xedeek-cpu-moe --example cpu_op_bench -- [--json] [--filter <substr>] [--threads <N>]
//! ```

#![forbid(unsafe_code)]
#![allow(
    clippy::print_stdout,
    reason = "Benchmark example reports throughput metrics on stdout"
)]

use std::env;
use std::process::ExitCode;

use xedeek_cpu_moe::{
    bench_moe_spec_with_verify, bench_ple_mmap_random_lookup, candidate_benchmark_isas,
    detect_cpu_host_info, detect_cpu_topology, resolve_cpu_moe_isa, run_host_ram_sweep,
    CpuHostInfo, CpuOpBenchSample, CpuOpCorrectnessResult, MoeOpSpec, PleMmapBenchSample, SpinPool,
    ThreadScaleSample, COLD_L3_TARGET_BYTES, CPU_OP_BENCH_SPECS,
};

struct CliArgs {
    json: bool,
    filter: Option<String>,
    threads: Option<usize>,
    iters: usize,
    warmup: usize,
    verify: bool,
}

fn parse_args() -> Result<CliArgs, String> {
    let mut json = false;
    let mut filter = None;
    let mut threads = None;
    let mut iters = 40usize;
    let mut warmup = 6usize;
    let mut verify = true;

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--json" => json = true,
            "--no-verify" => verify = false,
            "--filter" => {
                let val = args.next().ok_or("--filter requires a value")?;
                filter = Some(val);
            }
            "--threads" => {
                let val = args.next().ok_or("--threads requires a value")?;
                let parsed = val
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --threads '{val}': {e}"))?;
                if parsed == 0 {
                    return Err("--threads must be > 0".into());
                }
                threads = Some(parsed);
            }
            "--iters" => {
                let val = args.next().ok_or("--iters requires a value")?;
                iters = val
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --iters '{val}': {e}"))?;
                if iters == 0 {
                    return Err("--iters must be > 0".into());
                }
            }
            "--warmup" => {
                let val = args.next().ok_or("--warmup requires a value")?;
                warmup = val
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --warmup '{val}': {e}"))?;
            }
            "--help" | "-h" => {
                eprintln!(
                    "Usage: cpu_op_bench [--json] [--no-verify] [--filter <substr>] [--threads <N>] [--iters <N>] [--warmup <N>]"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }

    Ok(CliArgs {
        json,
        filter,
        threads,
        iters,
        warmup,
        verify,
    })
}

fn format_correctness_cell(c: Option<&CpuOpCorrectnessResult>) -> String {
    match c {
        None => "-".into(),
        Some(r) if r.passed => "PASS".into(),
        Some(r) => format!(
            "FAIL (max_diff={:.2e}, cos={:.5}, nan={})",
            r.max_abs_diff, r.cos_sim, r.nan_count
        ),
    }
}

fn format_correctness_json(c: Option<&CpuOpCorrectnessResult>) -> String {
    match c {
        None => "null".into(),
        Some(r) => {
            let max_diff = if r.max_abs_diff.is_finite() {
                format!("{:.6e}", r.max_abs_diff)
            } else {
                "null".into()
            };
            let cos_sim = if r.cos_sim.is_finite() {
                format!("{:.6}", r.cos_sim)
            } else {
                "null".into()
            };
            let note = match r.note.as_deref() {
                Some(n) => format!("{n:?}"),
                None => "null".into(),
            };
            format!(
                "{{\"passed\": {}, \"nan_count\": {}, \"max_abs_diff\": {max_diff}, \"cos_sim\": {cos_sim}, \"note\": {note}}}",
                r.passed, r.nan_count
            )
        }
    }
}

fn should_run(filter: Option<&str>, name: &str) -> bool {
    match filter {
        None => true,
        Some(f) => name.contains(f),
    }
}

fn print_json(
    fp: &CpuHostInfo,
    host_ram_ceiling_gb_s: f64,
    thread_scaling: &[ThreadScaleSample],
    op_results: &[CpuOpBenchSample],
    ple_result: Option<&PleMmapBenchSample>,
    cli: &CliArgs,
) {
    println!("{{");
    println!("  \"cpu\": {{");
    println!("    \"model\": {:?},", fp.model);
    println!("    \"isa_active\": {:?},", fp.active_isa.name());
    println!(
        "    \"isa_flags\": {{\"avx512f\": {}, \"avx512bw\": {}, \"avx512vl\": {}, \"avx512vnni\": {}, \"avx2\": {}, \"fma\": {}, \"f16c\": {}}},",
        fp.isa_flags.avx512f,
        fp.isa_flags.avx512bw,
        fp.isa_flags.avx512vl,
        fp.isa_flags.avx512vnni,
        fp.isa_flags.avx2,
        fp.isa_flags.fma,
        fp.isa_flags.f16c,
    );
    println!(
        "    \"visible_logical_cores\": {},",
        fp.visible_logical_cores
    );
    println!("    \"physical_cores\": {},", fp.physical_cores);
    println!("    \"l3_domains\": {},", fp.l3_domains);
    println!("    \"l3_size\": {:?},", fp.l3_size);
    println!("    \"spin_pool_threads\": {}", fp.spin_pool_threads);
    println!("  }},");
    println!("  \"host_ram_ceiling_gb_s\": {host_ram_ceiling_gb_s:.2},");
    println!("  \"iters\": {},", cli.iters);
    println!("  \"warmup\": {},", cli.warmup);
    println!("  \"verify\": {},", cli.verify);
    println!("  \"thread_scaling\": [");
    for (idx, r) in thread_scaling.iter().enumerate() {
        let comma = if idx + 1 < thread_scaling.len() {
            ","
        } else {
            ""
        };
        println!(
            "    {{\"threads\": {}, \"pool_mib\": {:.1}, \"median_us\": {:.3}, \"min_us\": {:.3}, \"p90_us\": {:.3}, \"achieved_gb_s\": {:.2}, \"pct_of_peak\": {:.1}}}{comma}",
            r.threads,
            r.pool_mib,
            r.median_us,
            r.min_us,
            r.p90_us,
            r.achieved_gb_s,
            r.pct_of_peak,
        );
    }
    println!("  ],");
    println!("  \"results\": [");
    for (idx, r) in op_results.iter().enumerate() {
        let comma = if idx + 1 < op_results.len() { "," } else { "" };
        let corr_json = format_correctness_json(r.correctness.as_ref());
        println!(
            "    {{\"op\": {:?}, \"isa\": {:?}, \"threads\": {}, \"num_slots\": {}, \"pool_mib\": {:.1}, \"median_us\": {:.3}, \"min_us\": {:.3}, \"p90_us\": {:.3}, \"bytes_per_op\": {}, \"achieved_gb_s\": {:.2}, \"pct_of_host_ram_ceiling\": {:.1}, \"correctness\": {corr_json}}}{comma}",
            r.op,
            r.isa.name(),
            r.threads,
            r.num_slots,
            r.pool_mib,
            r.median_us,
            r.min_us,
            r.p90_us,
            r.bytes_per_op,
            r.achieved_gb_s,
            r.pct_of_host_ram_ceiling,
        );
    }
    println!("  ],");
    if let Some(ple) = ple_result {
        println!(
            "  \"ple_mmap_lookup\": {{\"op\": {:?}, \"file_mib\": {:.1}, \"row_bytes\": {}, \"lookups_per_batch\": {}, \"ns_per_lookup\": {:.2}, \"min_ns_per_lookup\": {:.2}, \"p90_ns_per_lookup\": {:.2}, \"achieved_gb_s\": {:.2}}}",
            ple.op,
            ple.file_mib,
            ple.row_bytes,
            ple.lookups_per_batch,
            ple.ns_per_lookup,
            ple.min_ns_per_lookup,
            ple.p90_ns_per_lookup,
            ple.achieved_gb_s,
        );
    } else {
        println!("  \"ple_mmap_lookup\": null");
    }
    println!("}}");
}

fn print_table(
    fp: &CpuHostInfo,
    host_ram_ceiling_gb_s: f64,
    thread_scaling: &[ThreadScaleSample],
    show_scaling: bool,
    op_results: &[CpuOpBenchSample],
    ple_result: Option<&PleMmapBenchSample>,
    cli: &CliArgs,
) {
    println!("CPU & Instruction-Set LLM Operator Benchmark Suite (xedeek-cpu-moe)");
    println!("  CPU Model      : {}", fp.model);
    println!(
        "  SIMD ISA Flags : {} (default active: {})",
        fp.isa_flags.summary(),
        fp.active_isa.name()
    );
    println!(
        "  Topology       : {} physical cores / {} visible logical cores, {} L3/CCD domain(s) (L3: {}), SpinPool={}T",
        fp.physical_cores,
        fp.visible_logical_cores,
        fp.l3_domains,
        fp.l3_size,
        fp.spin_pool_threads
    );
    println!(
        "  Host RAM Roof  : {:.2} GB/s (cold-L3 >= {:.0} MiB, iters={}, warmup={})",
        host_ram_ceiling_gb_s,
        (COLD_L3_TARGET_BYTES as f64) / (1024.0 * 1024.0),
        cli.iters,
        cli.warmup
    );

    if show_scaling && !thread_scaling.is_empty() {
        println!();
        println!("Host Memory Read Roofline & CCD Thread Scaling (SpinPool sequential read):");
        println!(
            "{:<10} {:>9} {:>10} {:>10} {:>10} {:>8}",
            "threads", "pool_mib", "med_us", "min_us", "GB/s", "%peak"
        );
        println!("{}", "-".repeat(62));
        for r in thread_scaling {
            println!(
                "{:<10} {:>9.1} {:>10.1} {:>10.1} {:>10.2} {:>7.1}%",
                r.threads, r.pool_mib, r.median_us, r.min_us, r.achieved_gb_s, r.pct_of_peak
            );
        }
    }

    if !op_results.is_empty() {
        println!();
        println!("Cold-MoE Dequant-GEMV Operators (M=1, Cold-L3 >= 256 MiB rotation):");
        println!(
            "{:<42} {:<8} {:>7} {:>9} {:>10} {:>13} {:>8}  verify",
            "op", "isa", "threads", "us/op", "bytes/op", "achieved_gb_s", "%RAM"
        );
        println!("{}", "-".repeat(117));
        for r in op_results {
            let verify_col = format_correctness_cell(r.correctness.as_ref());
            println!(
                "{:<42} {:<8} {:>7} {:>9.2} {:>10} {:>13.2} {:>7.1}%  {}",
                r.op,
                r.isa.name(),
                r.threads,
                r.median_us,
                r.bytes_per_op,
                r.achieved_gb_s,
                r.pct_of_host_ram_ceiling,
                verify_col,
            );
        }
    }

    if let Some(ple) = ple_result {
        println!();
        println!(
            "PLE ReadOnlyMmap Random-Row Lookup (MADV_NOHUGEPAGE + MADV_RANDOM, {:.0} MiB file, {} B row):",
            ple.file_mib, ple.row_bytes
        );
        println!(
            "{:<26} {:>10} {:>10} {:>10} {:>10} {:>10}",
            "op", "row_bytes", "ns/lookup", "min_ns", "p90_ns", "GB/s"
        );
        println!("{}", "-".repeat(82));
        println!(
            "{:<26} {:>10} {:>10.2} {:>10.2} {:>10.2} {:>10.2}",
            ple.op,
            ple.row_bytes,
            ple.ns_per_lookup,
            ple.min_ns_per_lookup,
            ple.p90_ns_per_lookup,
            ple.achieved_gb_s
        );
    }
}

fn run(cli: &CliArgs) -> Result<bool, String> {
    let topo = detect_cpu_topology();
    let selected_threads = cli.threads.unwrap_or_else(|| topo.physical_cores.max(1));
    let active_isa = resolve_cpu_moe_isa();
    let fp = detect_cpu_host_info(&topo, selected_threads);

    let filter = cli.filter.as_deref();
    let show_scaling = should_run(filter, "host_ram_read");
    let (thread_scaling, host_ram_ceiling_gb_s) =
        run_host_ram_sweep(active_isa, &topo, selected_threads, show_scaling, cli.iters);

    let isas_to_bench = candidate_benchmark_isas();
    let mut op_results = Vec::new();
    let active_specs: Vec<&MoeOpSpec> = CPU_OP_BENCH_SPECS
        .iter()
        .filter(|s| should_run(filter, s.name))
        .collect();
    if !active_specs.is_empty() {
        let mut pool = SpinPool::with_topology(selected_threads, &topo);
        pool.pin_main_thread();
        for spec in active_specs {
            op_results.extend(bench_moe_spec_with_verify(
                &mut pool,
                spec,
                &isas_to_bench,
                cli.warmup,
                cli.iters,
                host_ram_ceiling_gb_s,
                cli.verify,
            ));
        }
    }

    let ple_result = if should_run(filter, "ple_mmap_random_lookup") {
        Some(bench_ple_mmap_random_lookup(cli.warmup, cli.iters)?)
    } else {
        None
    };

    if cli.json {
        print_json(
            &fp,
            host_ram_ceiling_gb_s,
            &thread_scaling,
            &op_results,
            ple_result.as_ref(),
            cli,
        );
    } else {
        print_table(
            &fp,
            host_ram_ceiling_gb_s,
            &thread_scaling,
            show_scaling,
            &op_results,
            ple_result.as_ref(),
            cli,
        );
    }

    let all_passed = op_results
        .iter()
        .all(|r| r.correctness.as_ref().is_none_or(|c| c.passed));
    Ok(all_passed)
}

fn main() -> ExitCode {
    let cli = match parse_args() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    match run(&cli) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => {
            eprintln!("cpu_op_bench: one or more operator correctness checks FAILED");
            ExitCode::FAILURE
        }
        Err(e) => {
            eprintln!("cpu_op_bench failed: {e}");
            ExitCode::FAILURE
        }
    }
}
