//! Bulk `.zebin` Instruction Heap loader for direct `xe.ko` kernel dispatch.
//!
//! Packs all `.text.<kernel>` ISA sections from one or more `EM_INTELGT` `.zebin` ELFs
//! into a single resident, 256-byte-aligned VRAM buffer object with trailing prefetch
//! padding and full parsed `.ze_info` dispatch metadata.

use std::collections::HashMap;

use crate::error::{L0Error, L0Result};
use crate::pack::zebin::{
    extract_zebin_kernel_texts, parse_ze_info_from_zebin, ZeArgSchema, ZeImplicitArg, ZeKernelInfo,
};
use crate::pack::zebin_pack::ZebinPack;

use super::device::{align_up, XeDevice};
use super::mem::XeBuffer;

/// Required per-kernel ISA alignment inside the instruction heap (`256 B`,
/// satisfying 64 B `INTERFACE_DESCRIPTOR_DATA.KernelStartPointer` alignment and EU I-cache lines).
pub(crate) const INSTRUCTION_ALIGN: usize = 256;

/// Trailing zero-filled padding appended after the final kernel (`4 KiB`) so the
/// hardware EU instruction prefetcher never reads past the end of the resident BO.
pub(crate) const INSTRUCTION_TAIL_PAD: usize = 4096;

/// One resident kernel entry inside an [`InstructionHeap`].
#[derive(Debug, Clone)]
pub struct LoadedKernel {
    /// Exact mangled kernel symbol name.
    pub name: String,
    /// Byte offset of `.text.<name>` relative to [`InstructionHeap::gpu_va`] (256 B aligned).
    pub text_offset: u32,
    /// Raw ISA byte length of `.text.<name>`.
    pub text_size: u32,
    /// Full `.ze_info` metadata parsed from the owning `.zebin` ELF.
    pub ze_info: ZeKernelInfo,
    /// Validated explicit `0..N` argument schemas from `.ze_info`.
    pub explicit_schemas: Vec<ZeArgSchema>,
    /// Validated implicit cross-thread and per-thread payload arguments.
    pub implicit_args: Vec<ZeImplicitArg>,
    /// Cross-thread payload size rounded up to a 32-byte GRF boundary.
    pub cross_thread_size: u32,
}

/// CPU-staged instruction heap image ready to upload to a single VRAM BO.
#[derive(Debug)]
pub(crate) struct StagedInstructionHeap {
    /// Contiguous ISA image containing all aligned `.text.<kernel>` binaries plus trailing pad.
    pub image: Vec<u8>,
    /// Loaded kernel table with offsets into `image`.
    pub kernels: Vec<LoadedKernel>,
    /// Exact name-to-index lookup map.
    pub by_name: HashMap<String, usize>,
    /// Sum of raw `.text.*` byte sizes before alignment/tail padding.
    pub raw_text_bytes: usize,
}

/// Stage `.text.<kernel>` sections and full `.ze_info` metadata from raw `.zebin` ELF slices.
///
/// Parses `.zebin` ELFs across worker threads (`std::thread::scope`) when multiple blobs
/// are provided so bulk cold-loading all 818 kernels stays well under 20 ms.
pub(crate) fn stage_zebin_blobs(blobs: &[&[u8]]) -> L0Result<StagedInstructionHeap> {
    if blobs.is_empty() {
        return Err(L0Error::Zebin(
            "cannot build InstructionHeap from empty .zebin slice".into(),
        ));
    }

    let parsed_blobs = parse_zebin_blobs_parallel(blobs)?;

    let mut total_est = INSTRUCTION_TAIL_PAD;
    let mut total_kernels = 0usize;
    for parsed in &parsed_blobs {
        total_kernels += parsed.len();
        for item in parsed {
            total_est += item.isa_bytes.len() + INSTRUCTION_ALIGN;
        }
    }

    let mut image = Vec::with_capacity(total_est);
    let mut kernels = Vec::with_capacity(total_kernels);
    let mut by_name = HashMap::with_capacity(total_kernels);
    let mut raw_text_bytes = 0usize;

    for parsed in parsed_blobs {
        for item in parsed {
            let aligned_off = align_up(image.len() as u64, INSTRUCTION_ALIGN as u64)
                .ok_or_else(|| L0Error::Zebin("instruction heap offset overflow".into()))?
                as usize;
            if aligned_off > image.len() {
                image.resize(aligned_off, 0);
            }
            let text_offset = u32::try_from(aligned_off).map_err(|_| {
                L0Error::Zebin("instruction heap exceeds 4 GiB 32-bit kernel_start_pointer".into())
            })?;
            let text_size = u32::try_from(item.isa_bytes.len())
                .map_err(|_| L0Error::Zebin("kernel ISA section exceeds u32::MAX".into()))?;
            image.extend_from_slice(item.isa_bytes);
            raw_text_bytes = raw_text_bytes.saturating_add(item.isa_bytes.len());

            let idx = kernels.len();
            if by_name.insert(item.ze_info.name.clone(), idx).is_some() {
                return Err(L0Error::Zebin(format!(
                    "duplicate kernel symbol `{}` in instruction heap",
                    item.ze_info.name
                )));
            }
            kernels.push(LoadedKernel {
                name: item.ze_info.name.clone(),
                text_offset,
                text_size,
                ze_info: item.ze_info,
                explicit_schemas: item.explicit_schemas,
                implicit_args: item.implicit_args,
                cross_thread_size: item.cross_thread_size,
            });
        }
    }

    if kernels.is_empty() {
        return Err(L0Error::Zebin(
            "no kernels found across provided .zebin ELFs".into(),
        ));
    }

    image.resize(image.len() + INSTRUCTION_TAIL_PAD, 0);
    Ok(StagedInstructionHeap {
        image,
        kernels,
        by_name,
        raw_text_bytes,
    })
}

struct ParsedKernelEntry<'a> {
    ze_info: ZeKernelInfo,
    isa_bytes: &'a [u8],
    explicit_schemas: Vec<ZeArgSchema>,
    implicit_args: Vec<ZeImplicitArg>,
    cross_thread_size: u32,
}

fn parse_zebin_blobs_parallel<'a>(blobs: &[&'a [u8]]) -> L0Result<Vec<Vec<ParsedKernelEntry<'a>>>> {
    let workers = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(blobs.len());
    if workers <= 1 || blobs.len() < 4 {
        return blobs.iter().map(|&b| parse_one_zebin(b)).collect();
    }

    let chunk_size = blobs.len().div_ceil(workers);
    let mut results: Vec<L0Result<Vec<Vec<ParsedKernelEntry<'a>>>>> = Vec::new();
    std::thread::scope(|scope| {
        let handles: Vec<_> = blobs
            .chunks(chunk_size)
            .map(|chunk| {
                scope.spawn(move || -> L0Result<Vec<Vec<ParsedKernelEntry<'a>>>> {
                    chunk.iter().map(|&b| parse_one_zebin(b)).collect()
                })
            })
            .collect();
        for handle in handles {
            match handle.join() {
                Ok(res) => results.push(res),
                Err(_) => results.push(Err(L0Error::Zebin(
                    "worker thread panicked while parsing .zebin".into(),
                ))),
            }
        }
    });

    let mut flat = Vec::with_capacity(blobs.len());
    for chunk_res in results {
        flat.extend(chunk_res?);
    }
    Ok(flat)
}

fn parse_one_zebin(zebin_bytes: &[u8]) -> L0Result<Vec<ParsedKernelEntry<'_>>> {
    let ze_info = parse_ze_info_from_zebin(zebin_bytes)?;
    let texts = extract_zebin_kernel_texts(zebin_bytes)?;
    let text_map: HashMap<&str, &[u8]> = texts.iter().map(|t| (t.name.as_str(), t.bytes)).collect();

    let mut entries = Vec::with_capacity(ze_info.kernels.len());
    for info in ze_info.kernels {
        let &isa_bytes = text_map.get(info.name.as_str()).ok_or_else(|| {
            L0Error::Zebin(format!(
                "missing `.text.{}` section in .zebin ELF",
                info.name
            ))
        })?;
        let explicit_schemas = info.arg_schemas()?;
        let implicit_args = info.implicit_args()?;
        let raw_ct = u64::from(info.cross_thread_payload_size());
        let cross_thread_size = if raw_ct == 0 {
            0
        } else {
            align_up(raw_ct, 32)
                .ok_or_else(|| L0Error::Zebin("cross-thread payload size overflow".into()))?
                as u32
        };
        entries.push(ParsedKernelEntry {
            ze_info: info,
            isa_bytes,
            explicit_schemas,
            implicit_args,
            cross_thread_size,
        });
    }
    Ok(entries)
}

/// Resident VRAM Instruction Heap holding compiled `.text.<kernel>` ISA binaries
/// for zero-UMD `COMPUTE_WALKER` execution.
pub struct InstructionHeap {
    bo: XeBuffer,
    kernels: Vec<LoadedKernel>,
    by_name: HashMap<String, usize>,
    raw_text_bytes: usize,
}

impl InstructionHeap {
    /// Bulk-load all `.zebin` ELF blobs from a [`ZebinPack`] into a single resident VRAM BO.
    pub fn from_zebin_pack(device: &XeDevice, pack: &ZebinPack) -> L0Result<Self> {
        let blobs: Vec<&[u8]> = pack
            .iter_bundles()
            .flat_map(|(_, bundle)| bundle.blobs.iter().map(|b| b.bytes.as_slice()))
            .collect();
        Self::from_zebin_blobs(device, &blobs)
    }

    /// Bulk-load raw `.zebin` ELF byte slices into a single resident VRAM BO.
    pub(crate) fn from_zebin_blobs(device: &XeDevice, blobs: &[&[u8]]) -> L0Result<Self> {
        let staged = stage_zebin_blobs(blobs)?;
        Self::upload_staged(device, staged)
    }

    /// Upload a pre-staged [`StagedInstructionHeap`] directly into CPU-visible VRAM.
    pub(crate) fn upload_staged(
        device: &XeDevice,
        staged: StagedInstructionHeap,
    ) -> L0Result<Self> {
        let mut bo = XeBuffer::alloc_vram_mappable(device, staged.image.len())?;
        bo.write_bytes(0, &staged.image)?;
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        Ok(Self {
            bo,
            kernels: staged.kernels,
            by_name: staged.by_name,
            raw_text_bytes: staged.raw_text_bytes,
        })
    }

    /// Packet generation of the device owning this heap.
    #[must_use]
    pub(crate) fn gen(&self) -> super::device::XeGen {
        self.bo.gen()
    }

    /// GPU virtual address of the instruction heap base (programmed into `STATE_BASE_ADDRESS`).
    #[must_use]
    pub const fn gpu_va(&self) -> u64 {
        self.bo.gpu_va()
    }

    /// Total kernel count loaded in this heap.
    #[must_use]
    pub fn kernel_count(&self) -> usize {
        self.kernels.len()
    }

    /// Total raw `.text.*` ISA bytes loaded (excluding alignment/tail padding).
    #[must_use]
    pub const fn raw_text_bytes(&self) -> usize {
        self.raw_text_bytes
    }

    /// Allocated resident VRAM BO size in bytes.
    #[must_use]
    pub const fn vram_bo_bytes(&self) -> u64 {
        self.bo.bo_size()
    }

    /// Look up a kernel by its exact mangled symbol name.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&LoadedKernel> {
        self.by_name.get(name).map(|&idx| &self.kernels[idx])
    }

    /// Look up the first kernel whose mangled symbol name contains `needle`.
    #[must_use]
    pub fn find_containing(&self, needle: &str) -> Option<&LoadedKernel> {
        self.kernels.iter().find(|k| k.name.contains(needle))
    }

    /// Return all loaded kernels.
    #[must_use]
    pub fn kernels(&self) -> &[LoadedKernel] {
        &self.kernels
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pack::zebin::EM_INTELGT;

    fn build_synthetic_zebin(kernel_name: &str, isa: &[u8]) -> Vec<u8> {
        let ze_info = format!(
            "---\nversion: '1.74'\nkernels:\n  - name: {kernel_name}\n    execution_env:\n      grf_count: 128\n      simd_size: 1\n      offset_to_skip_per_thread_data_load: 128\n    payload_arguments:\n      - arg_type: arg_bypointer\n        offset: 0\n        size: 8\n        arg_index: 0\n        addrspace: global\n    per_thread_payload_arguments:\n      - arg_type: packed_local_ids\n        offset: 0\n        size: 6\n"
        );
        let text_sec_name = format!(".text.{kernel_name}");
        let mut shstrtab = vec![0u8];
        let shstr_off = shstrtab.len() as u32;
        shstrtab.extend_from_slice(b".shstrtab\0");
        let ze_off = shstrtab.len() as u32;
        shstrtab.extend_from_slice(b".ze_info\0");
        let text_off = shstrtab.len() as u32;
        shstrtab.extend_from_slice(text_sec_name.as_bytes());
        shstrtab.push(0);

        let ehdr_len = 64usize;
        let shstr_file_off = ehdr_len;
        let ze_file_off = shstr_file_off + shstrtab.len();
        let text_file_off = ze_file_off + ze_info.len();
        let shdr_off = (text_file_off + isa.len()).next_multiple_of(8);

        let mut elf = vec![0u8; shdr_off + 4 * 64];
        elf[0..4].copy_from_slice(b"\x7fELF");
        elf[4] = 2; // ELF64
        elf[5] = 1; // little endian
        elf[6] = 1; // EV_CURRENT
        elf[16..18].copy_from_slice(&1u16.to_le_bytes()); // ET_REL
        elf[18..20].copy_from_slice(&EM_INTELGT.to_le_bytes());
        elf[20..24].copy_from_slice(&1u32.to_le_bytes());
        elf[40..48].copy_from_slice(&(shdr_off as u64).to_le_bytes());
        elf[52..54].copy_from_slice(&64u16.to_le_bytes());
        elf[58..60].copy_from_slice(&64u16.to_le_bytes());
        elf[60..62].copy_from_slice(&4u16.to_le_bytes());
        elf[62..64].copy_from_slice(&1u16.to_le_bytes());

        elf[shstr_file_off..shstr_file_off + shstrtab.len()].copy_from_slice(&shstrtab);
        elf[ze_file_off..ze_file_off + ze_info.len()].copy_from_slice(ze_info.as_bytes());
        elf[text_file_off..text_file_off + isa.len()].copy_from_slice(isa);

        let write_shdr = |buf: &mut [u8], idx: usize, name: u32, ty: u32, off: usize, sz: usize| {
            let base = shdr_off + idx * 64;
            buf[base..base + 4].copy_from_slice(&name.to_le_bytes());
            buf[base + 4..base + 8].copy_from_slice(&ty.to_le_bytes());
            buf[base + 24..base + 32].copy_from_slice(&(off as u64).to_le_bytes());
            buf[base + 32..base + 40].copy_from_slice(&(sz as u64).to_le_bytes());
        };
        write_shdr(&mut elf, 1, shstr_off, 3, shstr_file_off, shstrtab.len());
        write_shdr(&mut elf, 2, ze_off, 1, ze_file_off, ze_info.len());
        write_shdr(&mut elf, 3, text_off, 1, text_file_off, isa.len());
        elf
    }

    #[test]
    fn stages_multiple_zebins_with_256b_alignment_and_tail_padding() {
        let z1 = build_synthetic_zebin("kernel_a", &[0xAAu8; 70]);
        let z2 = build_synthetic_zebin("kernel_b", &[0xBBu8; 130]);
        let staged = stage_zebin_blobs(&[&z1, &z2]).expect("stage");

        assert_eq!(staged.kernels.len(), 2);
        assert_eq!(staged.raw_text_bytes, 200);
        assert_eq!(staged.kernels[0].text_offset, 0);
        assert_eq!(staged.kernels[0].text_size, 70);
        assert_eq!(staged.kernels[1].text_offset, INSTRUCTION_ALIGN as u32);
        assert_eq!(staged.kernels[1].text_size, 130);
        assert_eq!(staged.kernels[0].cross_thread_size, 32);
        assert_eq!(
            staged.image.len(),
            INSTRUCTION_ALIGN + 130 + INSTRUCTION_TAIL_PAD
        );
        assert_eq!(&staged.image[0..70], &[0xAAu8; 70]);
        assert_eq!(
            &staged.image[INSTRUCTION_ALIGN..INSTRUCTION_ALIGN + 130],
            &[0xBBu8; 130]
        );
        assert_eq!(staged.by_name.get("kernel_b"), Some(&1));
    }

    #[test]
    fn rejects_empty_and_duplicate_kernel_staging() {
        assert!(stage_zebin_blobs(&[]).is_err());
        let z1 = build_synthetic_zebin("dup_k", &[0x11u8; 32]);
        assert!(stage_zebin_blobs(&[&z1, &z1]).is_err());
    }
}
