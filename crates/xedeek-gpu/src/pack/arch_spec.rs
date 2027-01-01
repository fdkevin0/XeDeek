//! Declarative Intel Xe GPU architecture & SKU specification table (`GpuArchSpec`).
//!
//! Consolidates PCI device ID ranges, command-streamer generation ([`XeGen`]), AOT target names,
//! Xe-core counts, theoretical peak memory bandwidth, discrete/integrated classification, and
//! zero-UMD `xe_direct` support into a single authoritative source of truth.

#![forbid(unsafe_code)]

/// Intel PCI vendor ID (`0x8086`).
pub const INTEL_PCI_VENDOR_ID: u32 = 0x8086;
/// Default GPU architecture tag embedded in `.zebin_pack` headers (Intel Arc Alchemist).
pub const DEFAULT_DEVICE_ARCH: &str = "acm-g10";
/// GPU architecture tag for Intel Arc Battlemage (`bmg-g21`, e.g. B580 / B570 / Pro B60).
pub const BMG_G21_DEVICE_ARCH: &str = "bmg-g21";
/// Architecture-independent SPIR-V IL target tag for Level Zero JIT fallback.
pub const SPIRV_DEVICE_ARCH: &str = "spir64";
/// Fallback sustained-to-theoretical VRAM bandwidth efficiency when no live `HardwareProfile`
/// calibration is available (`0.65 * theoretical_bw_gb_s`).
pub const UNCALIBRATED_BW_EFFICIENCY: f64 = 0.65;
/// Default Xe-core count used only for offline mock catalogs without a live GPU handle.
pub const DEFAULT_XE_CORES: u32 = 32;

/// Command-streamer hardware generation selecting packet layouts and cache attributes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum XeGen {
    /// Gen12.5 Xe-HPG (`DG2` / Arc Alchemist, `acm-g1x`): Mesa `gen125.xml` packets.
    Gen125,
    /// Xe2-HPG (`BMG` / Arc Battlemage, `bmg-g21`): Mesa `xe2.xml` packets.
    Xe2,
}

impl XeGen {
    /// Packet generation of an AOT architecture tag, or `None` when `xe_direct` has no encoder.
    #[must_use]
    pub const fn from_arch(arch: &str) -> Option<Self> {
        match GpuArchSpec::from_target_name(arch) {
            Some(spec) => Some(spec.xe_gen),
            None => None,
        }
    }

    /// Packet generation of an Intel PCI device ID.
    #[must_use]
    pub const fn from_device_id(device_id: u16) -> Option<Self> {
        match GpuArchSpec::from_pci_id(INTEL_PCI_VENDOR_ID, device_id as u32) {
            Some(spec) => Some(spec.xe_gen),
            None => None,
        }
    }
}

/// Declarative hardware specification for an Intel Xe GPU SKU / architecture target.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GpuArchSpec {
    /// Hardware command-streamer generation.
    pub xe_gen: XeGen,
    /// AOT `.zebin_pack` / `ocloc` target architecture tag (e.g. `"acm-g10"`, `"bmg-g21"`).
    pub target_name: &'static str,
    /// Human-readable SKU/architecture label for diagnostics.
    pub display_name: &'static str,
    /// Inclusive PCI device ID ranges `(start, end)` mapped to this entry.
    pub pci_id_ranges: &'static [(u32, u32)],
    /// Number of Xe-cores (DSS / dual-subslices) on this SKU.
    pub xe_cores: u32,
    /// Theoretical peak device memory bandwidth in GB/s (`1e9` bytes/s).
    pub theoretical_bw_gb_s: f64,
    /// `true` for discrete GPUs with dedicated VRAM, `false` for integrated GPUs.
    pub is_discrete: bool,
    /// `true` when zero-UMD `xe_direct` encodes packets for this target architecture.
    pub xe_direct_supported: bool,
}

/// Single authoritative Intel Xe GPU architecture & SKU table.
pub const GPU_ARCH_SPECS: &[GpuArchSpec] = &[
    // Intel Arc Alchemist ACM-G10 desktop SKUs
    GpuArchSpec {
        xe_gen: XeGen::Gen125,
        target_name: DEFAULT_DEVICE_ARCH,
        display_name: "Intel(R) Arc(TM) A770 Graphics",
        pci_id_ranges: &[(0x56a0, 0x56a0)],
        xe_cores: 32,
        theoretical_bw_gb_s: 560.0,
        is_discrete: true,
        xe_direct_supported: true,
    },
    GpuArchSpec {
        xe_gen: XeGen::Gen125,
        target_name: DEFAULT_DEVICE_ARCH,
        display_name: "Intel(R) Arc(TM) A750 Graphics",
        pci_id_ranges: &[(0x56a1, 0x56a1)],
        xe_cores: 28,
        theoretical_bw_gb_s: 512.0,
        is_discrete: true,
        xe_direct_supported: true,
    },
    GpuArchSpec {
        xe_gen: XeGen::Gen125,
        target_name: DEFAULT_DEVICE_ARCH,
        display_name: "Intel(R) Arc(TM) A580 Graphics",
        pci_id_ranges: &[(0x56a2, 0x56a2)],
        xe_cores: 24,
        theoretical_bw_gb_s: 512.0,
        is_discrete: true,
        xe_direct_supported: true,
    },
    // Intel Arc Alchemist ACM-G10 mobile / workstation / Data Center GPU Flex 170
    GpuArchSpec {
        xe_gen: XeGen::Gen125,
        target_name: DEFAULT_DEVICE_ARCH,
        display_name: "Intel(R) Arc(TM) ACM-G10 Graphics",
        pci_id_ranges: &[(0x5690, 0x5692), (0x56b2, 0x56b3), (0x56c0, 0x56c0)],
        xe_cores: 32,
        theoretical_bw_gb_s: 512.0,
        is_discrete: true,
        xe_direct_supported: true,
    },
    // Intel Arc Alchemist ACM-G11 (A380 / A310 / A370M / A350M / Flex 140)
    GpuArchSpec {
        xe_gen: XeGen::Gen125,
        target_name: "acm-g11",
        display_name: "Intel(R) Arc(TM) ACM-G11 Graphics",
        pci_id_ranges: &[
            (0x5693, 0x5695),
            (0x56a5, 0x56a6),
            (0x56b0, 0x56b1),
            (0x56c1, 0x56c1),
        ],
        xe_cores: 8,
        theoretical_bw_gb_s: 186.0,
        is_discrete: true,
        xe_direct_supported: false,
    },
    // Intel Arc Alchemist ACM-G12 (A570M / A530M / Pro A60)
    GpuArchSpec {
        xe_gen: XeGen::Gen125,
        target_name: "acm-g12",
        display_name: "Intel(R) Arc(TM) ACM-G12 Graphics",
        pci_id_ranges: &[
            (0x5696, 0x5697),
            (0x56a3, 0x56a4),
            (0x56ba, 0x56bd),
            (0x56c2, 0x56c2),
        ],
        xe_cores: 16,
        theoretical_bw_gb_s: 256.0,
        is_discrete: true,
        xe_direct_supported: false,
    },
    // Intel Arc Battlemage BMG-G21 desktop SKUs (B580 / B570 / Pro B60 / Pro B50)
    GpuArchSpec {
        xe_gen: XeGen::Xe2,
        target_name: BMG_G21_DEVICE_ARCH,
        display_name: "Intel(R) Arc(TM) B580 Graphics",
        pci_id_ranges: &[(0xe20b, 0xe20b)],
        xe_cores: 20,
        theoretical_bw_gb_s: 456.0,
        is_discrete: true,
        xe_direct_supported: true,
    },
    GpuArchSpec {
        xe_gen: XeGen::Xe2,
        target_name: BMG_G21_DEVICE_ARCH,
        display_name: "Intel(R) Arc(TM) B570 Graphics",
        pci_id_ranges: &[(0xe20c, 0xe20c)],
        xe_cores: 18,
        theoretical_bw_gb_s: 380.0,
        is_discrete: true,
        xe_direct_supported: true,
    },
    GpuArchSpec {
        xe_gen: XeGen::Xe2,
        target_name: BMG_G21_DEVICE_ARCH,
        display_name: "Intel(R) Arc(TM) BMG-G21 Graphics",
        pci_id_ranges: &[(0xe202, 0xe20a), (0xe20d, 0xe216)],
        xe_cores: 20,
        theoretical_bw_gb_s: 456.0,
        is_discrete: true,
        xe_direct_supported: true,
    },
];

const fn bytes_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut i = 0;
    while i < a.len() {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    true
}

impl GpuArchSpec {
    /// Looks up the authoritative [`GpuArchSpec`] for PCI `(vendor_id, device_id)`.
    #[must_use]
    pub const fn from_pci_id(vendor_id: u32, device_id: u32) -> Option<&'static Self> {
        if vendor_id != INTEL_PCI_VENDOR_ID {
            return None;
        }
        let mut i = 0;
        while i < GPU_ARCH_SPECS.len() {
            let spec = &GPU_ARCH_SPECS[i];
            let mut r = 0;
            while r < spec.pci_id_ranges.len() {
                let (lo, hi) = spec.pci_id_ranges[r];
                if device_id >= lo && device_id <= hi {
                    return Some(spec);
                }
                r += 1;
            }
            i += 1;
        }
        None
    }

    /// Looks up the canonical [`GpuArchSpec`] for an AOT architecture tag (e.g. `"acm-g10"`, `"bmg-g21"`).
    #[must_use]
    pub const fn from_target_name(arch: &str) -> Option<&'static Self> {
        let mut i = 0;
        while i < GPU_ARCH_SPECS.len() {
            let spec = &GPU_ARCH_SPECS[i];
            if bytes_eq(spec.target_name.as_bytes(), arch.as_bytes()) {
                return Some(spec);
            }
            i += 1;
        }
        None
    }

    /// Default fallback architecture spec when no hardware PCI ID or profile is available.
    #[must_use]
    pub const fn default_fallback() -> &'static Self {
        &GPU_ARCH_SPECS[0]
    }

    /// Conservative uncalibrated sustained VRAM bandwidth estimate (`0.65 * theoretical_bw_gb_s`).
    #[must_use]
    pub const fn estimated_sustained_bw_gb_s(&self) -> f64 {
        self.theoretical_bw_gb_s * UNCALIBRATED_BW_EFFICIENCY
    }

    /// Maximum active MoE groups kept in Split-K `SmallBatchVerify` before switching to XMX (`4 * xe_cores`).
    #[must_use]
    pub const fn moe_splitk_max_groups(&self) -> i32 {
        (4 * self.xe_cores) as i32
    }
}

/// Maps Intel PCI `(vendor_id, device_id)` to the expected `ocloc` / `.zebin_pack`
/// AOT architecture tag (`"acm-g10"`, `"acm-g11"`, `"acm-g12"`, `"bmg-g21"`), or
/// `None` for unrecognized GPUs.
#[must_use]
pub const fn intel_gpu_arch(vendor_id: u32, device_id: u32) -> Option<&'static str> {
    match GpuArchSpec::from_pci_id(vendor_id, device_id) {
        Some(spec) => Some(spec.target_name),
        None => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_arch_spec_table_resolves_pci_ids_targets_and_xe_core_thresholds() {
        let acm_g10 = GpuArchSpec::from_pci_id(INTEL_PCI_VENDOR_ID, 0x56a0).expect("acm-g10");
        assert_eq!(acm_g10.xe_gen, XeGen::Gen125);
        assert_eq!(acm_g10.target_name, "acm-g10");
        assert_eq!(acm_g10.xe_cores, 32);
        assert_eq!(acm_g10.moe_splitk_max_groups(), 128);
        assert!(acm_g10.xe_direct_supported);
        assert!((acm_g10.estimated_sustained_bw_gb_s() - 560.0 * 0.65).abs() < 1e-9);

        let bmg_b580 = GpuArchSpec::from_pci_id(INTEL_PCI_VENDOR_ID, 0xe20b).expect("bmg-g21");
        assert_eq!(bmg_b580.xe_gen, XeGen::Xe2);
        assert_eq!(bmg_b580.target_name, "bmg-g21");
        assert_eq!(bmg_b580.xe_cores, 20);
        assert_eq!(bmg_b580.moe_splitk_max_groups(), 80);
        assert!(bmg_b580.xe_direct_supported);

        let acm_g11 = GpuArchSpec::from_pci_id(INTEL_PCI_VENDOR_ID, 0x56a5).expect("acm-g11");
        assert_eq!(acm_g11.xe_gen, XeGen::Gen125);
        assert_eq!(acm_g11.target_name, "acm-g11");
        assert_eq!(acm_g11.xe_cores, 8);
        assert_eq!(acm_g11.moe_splitk_max_groups(), 32);
        assert!(!acm_g11.xe_direct_supported);

        assert_eq!(GpuArchSpec::from_pci_id(0x10de, 0x56a0), None);
        assert_eq!(GpuArchSpec::from_pci_id(INTEL_PCI_VENDOR_ID, 0x7d55), None);
        assert_eq!(
            GpuArchSpec::from_target_name("bmg-g21").map(|s| s.xe_gen),
            Some(XeGen::Xe2)
        );
        assert_eq!(GpuArchSpec::from_target_name("spir64"), None);
    }
}
