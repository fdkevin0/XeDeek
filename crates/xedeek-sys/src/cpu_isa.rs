//! Canonical host CPU SIMD ISA detection, clamping, and persisted dispatch choices.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};
use xedeek_core::CoreError;

/// Canonical runtime CPU SIMD instruction set across all XeDeek crates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CpuIsa {
    /// Portable scalar fallback.
    Scalar,
    /// x86-64 AVX2 (`avx2 + f16c + fma`).
    Avx2,
    /// x86-64 AVX-512 (`avx512f/bw/vl + f16c + fma`).
    Avx512,
    /// x86-64 AVX-512 BF16 (`avx512bf16` + base AVX-512).
    Avx512Bf16,
}

macro_rules! x86_feature_fns {
    ($(#[doc = $d:literal] $fn:ident => ($($f:tt),+);)+) => {$(
        #[doc = $d] #[must_use]
        pub fn $fn() -> bool {
            #[cfg(target_arch = "x86_64")] { true $(&& std::is_x86_feature_detected!($f))+ }
            #[cfg(not(target_arch = "x86_64"))] { false }
        }
    )+};
}

impl CpuIsa {
    const fn labels(self) -> (&'static str, &'static str) {
        match self {
            Self::Scalar => ("scalar", "Scalar"),
            Self::Avx2 => ("avx2", "AVX2"),
            Self::Avx512 => ("avx512", "AVX-512"),
            Self::Avx512Bf16 => ("avx512_bf16", "AVX-512 BF16"),
        }
    }
    /// Canonical lowercase snake_case label matching serde and CLI representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        self.labels().0
    }
    /// Human-readable ISA label for diagnostics and benchmark reports.
    #[must_use]
    pub const fn name(self) -> &'static str {
        self.labels().1
    }
    x86_feature_fns! {
        #[doc = "True if host CPU supports AVX2 + F16C + FMA (`x86-64-v3`)."] supports_avx2 => ("avx2", "f16c", "fma");
        #[doc = "True if host CPU supports base AVX-512 (`avx512f/bw/vl + f16c + fma`)."] supports_avx512 => ("avx512f", "avx512bw", "avx512vl", "f16c", "fma");
        #[doc = "True if host CPU supports `AVX-512 BF16` plus base AVX-512."] supports_avx512_bf16 => ("avx512f", "avx512bw", "avx512vl", "f16c", "fma", "avx512bf16");
        #[doc = "True if host CPU supports `AVX-512 VBMI` (`vpermt2b`) plus base AVX-512."] supports_avx512_vbmi => ("avx512f", "avx512bw", "avx512vl", "f16c", "fma", "avx512vbmi");
        #[doc = "True if host CPU supports both `AVX-512 BF16` and `AVX-512 VBMI`."] supports_avx512_bf16_vbmi => ("avx512f", "avx512bw", "avx512vl", "f16c", "fma", "avx512bf16", "avx512vbmi");
    }
    /// Detects the highest SIMD ISA supported by the host CPU.
    #[must_use]
    pub fn detect() -> Self {
        Self::Avx512Bf16.clamp_to_supported()
    }
    /// Clamps `self` to the highest ISA supported by the host CPU.
    #[must_use]
    pub fn clamp_to_supported(self) -> Self {
        match self {
            Self::Avx512Bf16 if Self::supports_avx512_bf16() => Self::Avx512Bf16,
            Self::Avx512Bf16 | Self::Avx512 if Self::supports_avx512() => Self::Avx512,
            Self::Scalar => Self::Scalar,
            _ if Self::supports_avx2() => Self::Avx2,
            _ => Self::Scalar,
        }
    }
    /// Parses `XEDEEK_CPU_ISA` env override, clamped to host support.
    #[must_use]
    pub fn from_env() -> Option<Self> {
        let raw = std::env::var("XEDEEK_CPU_ISA").ok()?;
        raw.parse::<Self>().ok().map(Self::clamp_to_supported)
    }
    /// Resolves active host CPU ISA, respecting `XEDEEK_CPU_ISA` when set.
    #[must_use]
    pub fn resolve_from_env() -> Self {
        Self::from_env().unwrap_or_else(Self::detect)
    }
    /// Converts this concrete ISA into a persisted [`CpuIsaChoice`].
    #[must_use]
    pub const fn to_choice(self) -> CpuIsaChoice {
        CpuIsaChoice::Fixed(self)
    }
}

impl FromStr for CpuIsa {
    type Err = CoreError;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "scalar" => Ok(Self::Scalar),
            "avx2" => Ok(Self::Avx2),
            "avx512" | "avx-512" => Ok(Self::Avx512),
            "avx512_bf16" | "avx512bf16" | "avx512-bf16" => Ok(Self::Avx512Bf16),
            other => Err(CoreError::Validation(format!("unknown CPU ISA '{other}'"))),
        }
    }
}

/// Preferred CPU SIMD ISA persisted in `hardware_profile.json` as a flat lowercase string.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum CpuIsaChoice {
    /// Select the highest ISA supported by the host CPU at runtime.
    #[default]
    Auto,
    /// Prefer a specific [`CpuIsa`], safely clamped down to host capabilities.
    Fixed(CpuIsa),
}

impl CpuIsaChoice {
    /// Canonical lowercase snake_case label matching the persisted JSON representation.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Fixed(isa) => isa.as_str(),
        }
    }
    /// Resolves against explicit host capabilities (`Avx512Bf16 -> Avx512 -> Avx2 -> Scalar`).
    #[must_use]
    pub const fn resolve_with_caps(self, bf16: bool, avx512: bool, avx2: bool) -> CpuIsa {
        // Legacy `"avx512"` profiles also unlock BF16 on BF16-capable hosts.
        match self {
            Self::Fixed(CpuIsa::Scalar) => CpuIsa::Scalar,
            Self::Auto | Self::Fixed(CpuIsa::Avx512Bf16 | CpuIsa::Avx512) if bf16 => {
                CpuIsa::Avx512Bf16
            }
            Self::Auto | Self::Fixed(CpuIsa::Avx512Bf16 | CpuIsa::Avx512) if avx512 => {
                CpuIsa::Avx512
            }
            _ if avx2 => CpuIsa::Avx2,
            _ => CpuIsa::Scalar,
        }
    }
    /// Resolves against the current host CPU's detected SIMD capabilities.
    #[must_use]
    pub fn resolve(self) -> CpuIsa {
        let (b, a5, a2) = (
            CpuIsa::supports_avx512_bf16(),
            CpuIsa::supports_avx512(),
            CpuIsa::supports_avx2(),
        );
        self.resolve_with_caps(b, a5, a2)
    }
}

impl FromStr for CpuIsaChoice {
    type Err = CoreError;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let t = s.trim();
        if t.eq_ignore_ascii_case("auto") {
            return Ok(Self::Auto);
        }
        t.parse::<CpuIsa>()
            .map(Self::Fixed)
            .map_err(|_| CoreError::Validation(format!("unknown CPU ISA choice '{t}'")))
    }
}

macro_rules! impl_str_serde {
    ($($ty:ty),+) => {$(
        impl fmt::Display for $ty {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { f.write_str(self.as_str()) }
        }
        impl Serialize for $ty {
            fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> { s.serialize_str(self.as_str()) }
        }
        impl<'de> Deserialize<'de> for $ty {
            fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
                String::deserialize(d)?.parse().map_err(serde::de::Error::custom)
            }
        }
    )+};
}
impl_str_serde!(CpuIsa, CpuIsaChoice);

#[cfg(test)]
mod tests {
    use super::{CpuIsa::*, CpuIsaChoice::*, *};

    fn from_json(s: &str) -> Result<CpuIsaChoice, serde_json::Error> {
        serde_json::from_str(s)
    }
    fn check_rt(json: &str, exp: CpuIsaChoice) {
        let got = from_json(json).unwrap();
        assert_eq!(got, exp);
        assert_eq!(serde_json::to_string(&got).unwrap(), json);
        assert_eq!(exp.to_string().parse::<CpuIsaChoice>().unwrap(), exp);
    }
    fn check_cap(c: CpuIsaChoice, (b, a5, a2): (bool, bool, bool), exp: CpuIsa) {
        assert_eq!(c.resolve_with_caps(b, a5, a2), exp);
    }

    #[test]
    fn cpu_isa_choice_serde_backward_compat_and_clamp() {
        check_rt(r#""auto""#, Auto);
        check_rt(r#""avx512""#, Fixed(Avx512));
        check_rt(r#""avx2""#, Fixed(Avx2));
        check_rt(r#""scalar""#, Fixed(Scalar));
        check_rt(r#""avx512_bf16""#, Fixed(Avx512Bf16));
        assert_eq!(from_json(r#""avx-512""#).unwrap(), Fixed(Avx512));
        assert_eq!(from_json(r#""avx512bf16""#).unwrap(), Fixed(Avx512Bf16));
        assert!(from_json(r#""neon""#).is_err());
        check_cap(Auto, (true, true, true), Avx512Bf16);
        check_cap(Fixed(Avx512), (true, true, true), Avx512Bf16);
        check_cap(Fixed(Avx512Bf16), (false, true, true), Avx512);
        check_cap(Fixed(Avx512), (false, false, true), Avx2);
        check_cap(Fixed(Avx2), (false, false, false), Scalar);
        check_cap(Fixed(Scalar), (true, true, true), Scalar);
    }
}
