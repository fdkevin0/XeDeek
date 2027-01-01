//! Direct Linux `xe.ko` DRM UAPI backend for Intel Arc GPUs (zero Level Zero UMD).
//!
//! This module bypasses `libze_loader.so.1` and `libze_intel_gpu.so.1` by speaking
//! directly to `/dev/dri/renderD*` via pure-Rust Linux 7.0 `xe` ioctls and
//! `@generated` Mesa `gen125.xml` / `xe2.xml` hardware packets selected per [`XeGen`]:
//! - [`uapi`]: `#[repr(C)]` DRM/Xe UAPI structs, ioctl numbers, and syscall wrappers.
//! - [`device`]: Render-node discovery, `DEVICE_QUERY`, [`XeGen`] PAT/MOCS selection, LR-mode
//!   VM, CCS/BCS exec queues, deterministic 48-bit PPGTT VA allocation, and `WAIT_USER_FENCE`.
//! - [`mem`]: 2 MiB VA-aligned VRAM BOs, mapped coherent host BOs, `USERPTR` bindings,
//!   and strict VRAM budget enforcement (`<= 96 MiB` default).
//! - [`packets_gen`]: `@generated` Gen12.5 (`DG2` / Alchemist) command packet encoders.
//! - [`packets_gen20`]: `@generated` Xe2 (`BMG` / Battlemage) command packet encoders.
//! - [`heap`]: Bulk `.zebin` `.text.<kernel>` resident VRAM Instruction Heap loader.
//! - [`dispatch`]: Streaming batch buffer ring and synchronous CCS/BCS dispatcher.
//! - `backend` / `stream` / `sync`: the `L0Context` `XeDirect` backend (instruction window,
//!   in-order CCS/BCS command streams, and event slots) behind the public `xedeek-gpu` handles.

pub(crate) mod backend;
pub(crate) mod device;
pub(crate) mod direct_io;
pub(crate) mod dispatch;
pub(crate) mod heap;
pub(crate) mod interlock;
pub(crate) mod mem;
/// `@generated` Gen12.5 (`DG2` / Alchemist) hardware command packet encoders from Mesa `gen125.xml`.
#[allow(
    missing_docs,
    reason = "Generated hardware packet definitions from MIT Mesa gen125.xml"
)]
pub(crate) mod packets_gen;
/// `@generated` Xe2 (`BMG` / Battlemage) hardware command packet encoders from Mesa `xe2.xml`.
#[allow(
    missing_docs,
    reason = "Generated hardware packet definitions from MIT Mesa xe2.xml"
)]
pub(crate) mod packets_gen20;
pub(crate) mod prebaked;
pub(crate) mod ring;
pub(crate) mod stream;
pub(crate) mod sync;
pub(crate) mod uapi;

pub(crate) use device::{XeDevice, XeDeviceInfo, XeGen};
#[cfg(test)]
pub(crate) use device::{XePatTable, PAGE_ALIGN_4K, VRAM_ALIGN_2MIB};
pub(crate) use dispatch::XeKernelArg;
pub(crate) use heap::LoadedKernel;
#[cfg(test)]
pub(crate) use mem::XeMemoryPolicy;
pub(crate) use mem::{XeBuffer, XeBufferPlacement};
pub(crate) use prebaked::{XePrebakedBatch, XePrebakedBuilder};

#[cfg(test)]
mod packets_tests {
    use super::dispatch::{
        encode_bcs_copy_packets, encode_ccs_preamble, encode_compute_walker, pack_kernel_payload,
        walker_inline_data_byte_offset, XeKernelArg,
    };
    use super::packets_gen::{
        l1_cache_control, pref_slm_allocation_size, CfeState, ComputeWalker, ComputeWalkerBody,
        InterfaceDescriptorData, MiBatchBufferEnd, MiBatchBufferStart, MiCopyMemMem, MiFlushDw,
        MiLoadRegisterImm, MiLoadRegisterMem, MiMath, MiMathAluInstruction, MiSemaphoreWait,
        MiStoreDataImm, PipeControl, PipelineSelect, PostsyncData, StateBaseAddress,
        StateComputeMode, XyBlockCopyBlt,
    };
    use super::packets_gen20 as xe2;
    use super::uapi::{XE2_MOCS_UC, XE2_MOCS_WB};
    use super::{
        LoadedKernel, XeBufferPlacement, XeGen, XeMemoryPolicy, XePatTable, PAGE_ALIGN_4K,
        VRAM_ALIGN_2MIB,
    };
    use crate::pack::zebin::parse_ze_info;
    use xedeek_core::MemoryClass;

    #[test]
    fn pipeline_select_encodes_gpgpu_and_systolic_mode() {
        // CommandType=3 [31:29], SubType=1 [28:27], Opcode=1 [26:24], SubOpcode=4 [23:16] => 0x6904_0000.
        let cmd = PipelineSelect {
            pipeline_selection: PipelineSelect::PIPELINE_SELECTION_GPGPU,
            systolic_mode_enable: true,
            mask_bits: 0x13,
            ..Default::default()
        };
        let dw = cmd.encode();
        assert_eq!(PipelineSelect::LENGTH_DWORDS, 1);
        assert_eq!(dw, [0x6904_0000 | (0x13 << 8) | (1 << 7) | 2]);

        let mut buf = Vec::new();
        cmd.emit(&mut buf);
        assert_eq!(buf, dw);
    }

    #[test]
    fn state_base_address_encodes_headers_64bit_bases_mocs_and_sizes() {
        // CommandType=3 [31:29], SubType=0 [28:27], Opcode=1 [26:24], SubOpcode=1 [23:16], Len=20 [7:0].
        let inst_base = 0x0000_7fff_8000_1000u64;
        let indirect_base = 0x0000_0001_2345_6000u64;
        let general_base = 0x0000_0002_0000_0000u64;
        let cmd = StateBaseAddress {
            general_state_base_address_modify_enable: true,
            general_state_mocs: 2,
            general_state_base_address: general_base,
            stateless_data_port_access_mocs: 2,
            l1_cache_control: l1_cache_control::L1CC_WB,
            indirect_object_base_address_modify_enable: true,
            indirect_object_mocs: 2,
            indirect_object_base_address: indirect_base,
            instruction_base_address_modify_enable: true,
            instruction_mocs: 2,
            instruction_base_address: inst_base,
            indirect_object_buffer_size_modify_enable: true,
            indirect_object_buffer_size: 0x000f_ffff,
            instruction_buffer_size_modify_enable: true,
            instruction_buffer_size: 0x0000_1000,
            ..Default::default()
        };
        let dw = cmd.encode();
        assert_eq!(StateBaseAddress::LENGTH_DWORDS, 22);
        assert_eq!(dw[0], 0x6101_0014);
        assert_eq!(dw[1], (general_base as u32) | (2 << 4) | 1);
        assert_eq!(dw[2], (general_base >> 32) as u32);
        assert_eq!(dw[3], (2 << 16) | (l1_cache_control::L1CC_WB << 23));
        assert_eq!(dw[8], (indirect_base as u32) | (2 << 4) | 1);
        assert_eq!(dw[9], (indirect_base >> 32) as u32);
        assert_eq!(dw[10], (inst_base as u32) | (2 << 4) | 1);
        assert_eq!(dw[11], (inst_base >> 32) as u32);
        assert_eq!(dw[14], (0x000f_ffff << 12) | 1);
        assert_eq!(dw[15], (0x0000_1000 << 12) | 1);
    }

    #[test]
    fn state_compute_mode_encodes_large_grf_and_masked_bits() {
        // CommandType=3 [31:29], SubType=0 [28:27], Opcode=1 [26:24], SubOpcode=5 [23:16], Len=0 [7:0].
        let cmd = StateComputeMode {
            large_grf_mode: true,
            large_grf_mode_mask: true,
            force_non_coherent_dg2: StateComputeMode::FORCE_NON_COHERENT_DG2_FORCE_GPU_NON_COHERENT,
            force_non_coherent_dg2_mask: 0x3,
            ..Default::default()
        };
        let dw = cmd.encode();
        assert_eq!(StateComputeMode::LENGTH_DWORDS, 2);
        assert_eq!(dw[0], 0x6105_0000);
        assert_eq!(dw[1], (1 << 31) | (1 << 15) | (0x3 << 19) | (2 << 3));
    }

    #[test]
    fn cfe_state_encodes_fused_eu_and_max_threads() {
        // CommandType=3 [31:29], Pipeline=2 [28:27], Opcode=2 [26:24], SubOpcode=0 [23:18], Len=4 [7:0].
        let cmd = CfeState {
            scratch_space_buffer: 0x0012_3456,
            number_of_walkers: 1,
            fused_eu_dispatch: true,
            single_slice_dispatch_ccs_mode: false,
            over_dispatch_control: CfeState::OVER_DISPATCH_CONTROL_OVER_DISPATCH_NORMAL,
            maximum_number_of_threads: 2047,
            ..Default::default()
        };
        let dw = cmd.encode();
        assert_eq!(CfeState::LENGTH_DWORDS, 6);
        assert_eq!(dw[0], 0x7200_0004);
        assert_eq!(dw[1], 0x0012_3456 << 10);
        assert_eq!(dw[2], 0);
        assert_eq!(dw[3], (2047 << 16) | (2 << 14) | (1 << 6) | (1 << 3));
        assert_eq!(dw[4], 0);
        assert_eq!(dw[5], 0);
    }

    #[test]
    fn compute_walker_encodes_idd_postsync_and_inline_data() {
        // CommandType=3 [31:29], Pipeline=2 [28:27], Opcode=2 [26:24], SubOpcode=2 [23:18], Len=37 [7:0].
        let postsync_addr = 0x0000_0004_abcd_0080u64;
        let postsync_val = 0x1122_3344_5566_7788u64;
        let idd = InterfaceDescriptorData {
            kernel_start_pointer: 0x0000_2400,
            thread_preemption_disable: 1,
            number_of_threads_in_gpgpu_thread_group: 16,
            shared_local_memory_size: InterfaceDescriptorData::SHARED_LOCAL_MEMORY_SIZE_ENCODES_32K,
            barrier_enable: true,
            number_of_barriers: InterfaceDescriptorData::BARRIER_SIZE_B1,
            preferred_slm_allocation_size: pref_slm_allocation_size::SLM_ENCODES_64K,
            ..Default::default()
        };
        let postsync = PostsyncData {
            operation: PostsyncData::OPERATION_WRITE_IMMEDIATE_DATA,
            hdc_pipeline_flush: true,
            l3_flush: true,
            mocs: 2,
            destination_address: postsync_addr,
            immediate_data: postsync_val,
        };
        let cmd = ComputeWalker {
            systolic_mode_enable: true,
            indirect_parameter_enable: false,
            body: ComputeWalkerBody {
                indirect_data_length: 128,
                indirect_data_start_address: 0x0000_0400,
                message_simd: ComputeWalkerBody::MESSAGE_SIMD_SIMD16,
                walk_order: ComputeWalkerBody::WALK_ORDER_WALK_012,
                emit_inline_parameter: true,
                emit_local: ComputeWalkerBody::EMIT_LOCAL_EMIT_XYZ,
                generate_local_id: true,
                simd_size: ComputeWalkerBody::SIMD_SIZE_SIMD16,
                execution_mask: 0xffff_ffff,
                local_x_maximum: 15,
                local_y_maximum: 3,
                local_z_maximum: 1,
                thread_group_id_x_dimension: 64,
                thread_group_id_y_dimension: 2,
                thread_group_id_z_dimension: 1,
                interface_descriptor: idd,
                post_sync: postsync,
                inline_data: [1, 2, 3, 4, 5, 6, 7, 8],
                ..Default::default()
            },
            ..Default::default()
        };

        let dw = cmd.encode();
        assert_eq!(ComputeWalker::LENGTH_DWORDS, 39);
        // Header DW0: 0x7208_0025 | Systolic(bit 14).
        assert_eq!(dw[0], 0x7208_0025 | (1 << 14));
        // DW1 is COMPUTE_WALKER_BODY DW0 (MBZ).
        assert_eq!(dw[1], 0);
        // DW2 = Indirect Data Length.
        assert_eq!(dw[2], 128);
        // DW3 = Indirect Data Start Address (64B-aligned offset in bits 31:6, in place).
        assert_eq!(dw[3], 0x0000_0400);
        // DW4 = SIMD16(1<<30) | GenLocalId(1<<29) | EmitXYZ(7<<26) | EmitInline(1<<25) | MsgSIMD16(1<<17).
        assert_eq!(
            dw[4],
            (1 << 30) | (1 << 29) | (7 << 26) | (1 << 25) | (1 << 17)
        );
        assert_eq!(dw[5], 0xffff_ffff);
        assert_eq!(dw[6], 15 | (3 << 10) | (1 << 20));
        assert_eq!([dw[7], dw[8], dw[9]], [64, 2, 1]);
        // Embedded IDD starts at DW18 (body DW17):
        assert_eq!(dw[18], 0x0000_2400);
        assert_eq!(dw[20], 1 << 20);
        assert_eq!(dw[23], 16 | (6 << 16) | (1 << 21) | (1 << 28));
        assert_eq!(dw[24], pref_slm_allocation_size::SLM_ENCODES_64K);
        // Embedded PostSync starts at DW26 (body DW25):
        assert_eq!(dw[26], 1 | (1 << 2) | (1 << 3) | (2 << 4));
        assert_eq!(dw[27], postsync_addr as u32);
        assert_eq!(dw[28], (postsync_addr >> 32) as u32);
        assert_eq!(dw[29], postsync_val as u32);
        assert_eq!(dw[30], (postsync_val >> 32) as u32);
        // Inline Data[0..8] occupies DW31..DW38:
        assert_eq!(&dw[31..39], &[1, 2, 3, 4, 5, 6, 7, 8]);
    }

    #[test]
    fn pipe_control_encodes_flushes_cs_stall_and_64bit_postsync() {
        // CommandType=3 [31:29], SubType=3 [28:27], Opcode=2 [26:24], SubOpcode=0 [23:16], Len=4 [7:0].
        let addr = 0x0000_1234_5678_9abcu64;
        let imm = 0xfedc_ba98_7654_3210u64;
        let cmd = PipeControl {
            hdc_pipeline_flush_enable: true,
            l3_read_only_cache_invalidation_enable: true,
            untyped_data_port_cache_flush_enable: true,
            dc_flush_enable: true,
            pipe_control_flush_enable: true,
            command_streamer_stall_enable: true,
            l3_fabric_flush: true,
            post_sync_operation: PipeControl::POST_SYNC_OPERATION_WRITE_IMMEDIATE_DATA,
            address: addr,
            immediate_data: imm,
            ..Default::default()
        };
        let dw = cmd.encode();
        assert_eq!(PipeControl::LENGTH_DWORDS, 6);
        assert_eq!(dw[0], 0x7a00_0004 | (1 << 9) | (1 << 10) | (1 << 11));
        assert_eq!(
            dw[1],
            (1 << 5) | (1 << 7) | (1 << 14) | (1 << 20) | (1 << 30)
        );
        assert_eq!(dw[2], addr as u32);
        assert_eq!(dw[3], (addr >> 32) as u32);
        assert_eq!(dw[4], imm as u32);
        assert_eq!(dw[5], (imm >> 32) as u32);
    }

    #[test]
    fn mi_store_data_imm_supports_both_dword_and_qword_fence_writes() {
        let addr = 0x0000_0001_0020_0040u64;
        let val = 0xdead_beef_cafe_babeu64;

        // 32-bit DWord write (nominal length = 4, DWord Length = 2).
        let dw_cmd = MiStoreDataImm {
            address: addr,
            immediate_data: 0x1234_5678,
            ..Default::default()
        };
        let mut dw_out = Vec::new();
        dw_cmd.emit(&mut dw_out);
        assert_eq!(dw_out.len(), 4);
        assert_eq!(dw_out[0], (32 << 23) | 2);
        assert_eq!(dw_out[1], addr as u32);
        assert_eq!(dw_out[2], (addr >> 32) as u32);
        assert_eq!(dw_out[3], 0x1234_5678);

        // 64-bit QWord user-fence write (length = 5, DWord Length = 3, Store Qword = 1).
        let qw_cmd = MiStoreDataImm {
            dword_length: 3,
            force_write_completion_check: true,
            store_qword: 1,
            address: addr,
            immediate_data: val,
            ..Default::default()
        };
        let mut qw_out = Vec::new();
        qw_cmd.emit(&mut qw_out);
        assert_eq!(MiStoreDataImm::MAX_LENGTH_DWORDS, 5);
        assert_eq!(qw_out.len(), 5);
        assert_eq!(qw_out[0], (32 << 23) | (1 << 21) | (1 << 10) | 3);
        assert_eq!(qw_out[1], addr as u32);
        assert_eq!(qw_out[2], (addr >> 32) as u32);
        assert_eq!(qw_out[3], val as u32);
        assert_eq!(qw_out[4], (val >> 32) as u32);
    }

    #[test]
    fn mi_semaphore_wait_and_copy_mem_mem_encode_exact_bitfields() {
        let sem_addr = 0x0000_0008_0000_1004u64;
        let sem = MiSemaphoreWait {
            compare_operation: MiSemaphoreWait::COMPARE_SAD_GREATER_THAN_OR_EQUAL_SDD,
            wait_mode: MiSemaphoreWait::WAIT_MODE_POLLING_MODE,
            memory_type: MiSemaphoreWait::MEMORY_TYPE_PER_PROCESS_GRAPHICS_ADDRESS,
            semaphore_data_dword: 42,
            semaphore_address: sem_addr,
            ..Default::default()
        };
        let sdw = sem.encode();
        assert_eq!(MiSemaphoreWait::LENGTH_DWORDS, 4);
        assert_eq!(sdw[0], (28 << 23) | (1 << 15) | (1 << 12) | 2);
        assert_eq!(sdw[1], 42);
        assert_eq!(sdw[2], sem_addr as u32);
        assert_eq!(sdw[3], (sem_addr >> 32) as u32);

        let dst = 0x0000_0003_0000_2000u64;
        let src = 0x0000_0004_0000_3008u64;
        let copy = MiCopyMemMem {
            destination_memory_address: dst,
            source_memory_address: src,
            ..Default::default()
        };
        let cdw = copy.encode();
        assert_eq!(MiCopyMemMem::LENGTH_DWORDS, 5);
        assert_eq!(cdw[0], (46 << 23) | 3);
        assert_eq!(cdw[1], dst as u32);
        assert_eq!(cdw[2], (dst >> 32) as u32);
        assert_eq!(cdw[3], src as u32);
        assert_eq!(cdw[4], (src >> 32) as u32);
    }

    #[test]
    fn mi_math_lri_lrm_and_batch_buffer_commands_encode_exact_opcodes() {
        let alu = [
            MiMathAluInstruction {
                alu_opcode: MiMathAluInstruction::MI_ALU_LOAD,
                operand_1: MiMathAluInstruction::MI_ALU_SRCA,
                operand_2: MiMathAluInstruction::MI_ALU_REG0,
            },
            MiMathAluInstruction {
                alu_opcode: MiMathAluInstruction::MI_ALU_ADD,
                operand_1: 0,
                operand_2: 0,
            },
            MiMathAluInstruction {
                alu_opcode: MiMathAluInstruction::MI_ALU_STORE,
                operand_1: MiMathAluInstruction::MI_ALU_REG1,
                operand_2: MiMathAluInstruction::MI_ALU_ACCU,
            },
        ];
        let mut math_out = Vec::new();
        MiMath::default().emit(&alu, &mut math_out);
        // 1 header + 3 ALU = 4 DWords => DWord Length = 4 - 2 = 2.
        assert_eq!(math_out.len(), 4);
        assert_eq!(math_out[0], (26 << 23) | 2);
        assert_eq!(math_out[1], (0x080 << 20) | (0x20 << 10));
        assert_eq!(math_out[2], 0x100 << 20);
        assert_eq!(math_out[3], (0x180 << 20) | (0x01 << 10) | 0x31);

        let lri = MiLoadRegisterImm {
            register_offset: 0x0000_2600,
            data_dword: 0xdead_beef,
            ..Default::default()
        };
        assert_eq!(lri.encode(), [(34 << 23) | 1, 0x0000_2600, 0xdead_beef]);
        let mut lri_multi = Vec::new();
        lri.emit_with_extra_pairs(&[(0x0000_2604, 0x1234_5678)], &mut lri_multi);
        assert_eq!(
            lri_multi,
            [
                (34 << 23) | 3,
                0x0000_2600,
                0xdead_beef,
                0x0000_2604,
                0x1234_5678
            ]
        );

        let lrm_addr = 0x0000_0005_0000_4004u64;
        let lrm = MiLoadRegisterMem {
            register_address: 0x0000_2608,
            memory_address: lrm_addr,
            ..Default::default()
        };
        assert_eq!(
            lrm.encode(),
            [
                (41 << 23) | 2,
                0x0000_2608,
                lrm_addr as u32,
                (lrm_addr >> 32) as u32,
            ]
        );

        let bb_addr = 0x0000_0002_1000_0040u64;
        let bb_start = MiBatchBufferStart {
            address_space_indicator: MiBatchBufferStart::ASI_PPGTT,
            second_level_batch_buffer:
                MiBatchBufferStart::SECOND_LEVEL_BATCH_BUFFER_SECOND_LEVEL_BATCH,
            batch_buffer_start_address: bb_addr,
            ..Default::default()
        };
        assert_eq!(
            bb_start.encode(),
            [
                (49 << 23) | (1 << 22) | (1 << 8) | 1,
                bb_addr as u32,
                (bb_addr >> 32) as u32,
            ]
        );

        assert_eq!(MiBatchBufferEnd::default().encode(), [10 << 23]);
        assert_eq!(
            MiBatchBufferEnd {
                end_context: true,
                ..Default::default()
            }
            .encode(),
            [(10 << 23) | 1]
        );
    }

    #[test]
    fn mi_flush_dw_and_xy_block_copy_blt_encode_dg2_bcs_packets() {
        let flush_addr = 0x0000_0001_0000_0108u64;
        let flush_val = 0x0000_0000_0000_0099u64;
        let flush = MiFlushDw {
            flush_llc: true,
            flush_ccs: true,
            post_sync_operation: MiFlushDw::POST_SYNC_OPERATION_WRITE_IMMEDIATE_DATA,
            destination_address_type: MiFlushDw::DAT_PPGTT,
            address: flush_addr,
            immediate_data: flush_val,
            ..Default::default()
        };
        let fdw = flush.encode();
        assert_eq!(MiFlushDw::LENGTH_DWORDS, 5);
        assert_eq!(fdw[0], (38 << 23) | (1 << 16) | (1 << 14) | (1 << 9) | 3);
        assert_eq!(fdw[1], flush_addr as u32);
        assert_eq!(fdw[2], (flush_addr >> 32) as u32);
        assert_eq!(fdw[3], flush_val as u32);
        assert_eq!(fdw[4], (flush_val >> 32) as u32);

        // XY_BLOCK_COPY_BLT: Client=2 [31:29], Opcode=0x41 [28:22], Len=20 [7:0] => 0x5040_0014.
        let dst_addr = 0x0000_0002_0020_0000u64;
        let src_addr = 0x0000_0001_0040_0000u64;
        let blt = XyBlockCopyBlt {
            color_depth: XyBlockCopyBlt::XY_BPP_8_BIT,
            destination_pitch: 4095,
            destination_mocs: 2,
            destination_tiling: XyBlockCopyBlt::XY_TILE_LINEAR,
            destination_x2: 4096,
            destination_y2: 16,
            destination_base_address: dst_addr,
            destination_target_memory: XyBlockCopyBlt::XY_MEM_LOCAL,
            source_pitch: 4095,
            source_mocs: 2,
            source_tiling: XyBlockCopyBlt::XY_TILE_LINEAR,
            source_base_address: src_addr,
            source_target_memory: XyBlockCopyBlt::XY_MEM_SYSTEM,
            destination_surface_type: XyBlockCopyBlt::XY_SURFTYPE_2D,
            destination_surface_width: 4095,
            destination_surface_height: 15,
            source_surface_type: XyBlockCopyBlt::XY_SURFTYPE_2D,
            source_surface_width: 4095,
            source_surface_height: 15,
            ..Default::default()
        };
        let bdw = blt.encode();
        assert_eq!(XyBlockCopyBlt::LENGTH_DWORDS, 22);
        assert_eq!(bdw[0], (2 << 29) | (0x41 << 22) | 0x14);
        assert_eq!(bdw[1], 4095 | (2 << 21));
        assert_eq!(bdw[2], 0);
        assert_eq!(bdw[3], 4096 | (16 << 16));
        assert_eq!(bdw[4], dst_addr as u32);
        assert_eq!(bdw[5], (dst_addr >> 32) as u32);
        assert_eq!(bdw[6], 0);
        assert_eq!(bdw[8], 4095 | (2 << 21));
        assert_eq!(bdw[9], src_addr as u32);
        assert_eq!(bdw[10], (src_addr >> 32) as u32);
        assert_eq!(bdw[11], 1 << 31);
        assert_eq!(bdw[16], (1 << 29) | (4095 << 14) | 15);
        assert_eq!(bdw[19], (1 << 29) | (4095 << 14) | 15);
    }

    // --- Xe2 / Battlemage (`packets_gen20`, Mesa `xe2.xml`) ---

    #[test]
    fn xe2_compute_walker_encodes_40dw_layout_with_relocated_idd_postsync_and_inline_data() {
        // Xe2 grows COMPUTE_WALKER to 40 DWs (Len=38): body DW17 gains Walker ID / over-dispatch,
        // which shifts IDD to DW19, PostSync to DW27 and Inline Data to DW32..40.
        let postsync_addr = 0x0000_0004_abcd_0080u64;
        let postsync_val = 0x1122_3344_5566_7788u64;
        let idd = xe2::InterfaceDescriptorData {
            kernel_start_pointer: 0x0000_2400,
            thread_preemption: true,
            number_of_threads_in_gpgpu_thread_group: 16,
            thread_group_forward_progress_guarantee: true,
            shared_local_memory_size:
                xe2::InterfaceDescriptorData::SHARED_LOCAL_MEMORY_SIZE_ENCODES_96K,
            number_of_barriers: xe2::InterfaceDescriptorData::BARRIER_SIZE_B1,
            preferred_slm_allocation_size: xe2::pref_slm_allocation_size::SLM_ENCODES_96K,
            ..Default::default()
        };
        let postsync = xe2::PostsyncData {
            operation: xe2::PostsyncData::OPERATION_WRITE_IMMEDIATE_DATA,
            hdc_pipeline_flush: true,
            mocs: XE2_MOCS_WB << 1,
            system_memory_fence_request: true,
            dataport_subslice_cache_flush: true,
            destination_address: postsync_addr,
            immediate_data: postsync_val,
        };
        let cmd = xe2::ComputeWalker {
            body: xe2::ComputeWalkerBody {
                indirect_data_length: 128,
                indirect_data_start_address: 0x0000_0400,
                compute_dispatch_all_walker_enable:
                    xe2::ComputeWalkerBody::COMPUTE_DISPATCH_ALL_WALKER_ENABLE_ENABLED,
                dispatch_walk_order: xe2::ComputeWalkerBody::DISPATCH_WALK_ORDER_Y_ORDER_WALK,
                message_simd: xe2::ComputeWalkerBody::MESSAGE_SIMD_SIMT16,
                emit_inline_parameter: true,
                emit_local: xe2::ComputeWalkerBody::EMIT_LOCAL_EMIT_XYZ,
                generate_local_id: true,
                simd_size: xe2::ComputeWalkerBody::SIMD_SIZE_SIMT16,
                execution_mask: 0xffff_ffff,
                local_x_maximum: 15,
                thread_group_id_x_dimension: 64,
                thread_group_id_y_dimension: 2,
                thread_group_id_z_dimension: 1,
                walker_id: 3,
                over_dispatch_tg_count: 0x1234,
                interface_descriptor: idd,
                post_sync: postsync,
                inline_data: [1, 2, 3, 4, 5, 6, 7, 8],
                ..Default::default()
            },
            ..Default::default()
        };

        let dw = cmd.encode();
        assert_eq!(xe2::ComputeWalker::LENGTH_DWORDS, 40);
        assert_eq!(dw.len(), 40);
        assert_eq!(dw[0], 0x7208_0026);
        assert_eq!(dw[1], 0);
        assert_eq!(dw[2], 128);
        assert_eq!(dw[3], 0x0000_0400);
        assert_eq!(
            dw[4],
            (1 << 30) | (1 << 29) | (7 << 26) | (1 << 25) | (1 << 17) | (1 << 5) | 1
        );
        assert_eq!(dw[5], 0xffff_ffff);
        assert_eq!(dw[6], 15);
        assert_eq!([dw[7], dw[8], dw[9]], [64, 2, 1]);
        assert_eq!(dw[18], 3 | (0x1234 << 8));
        assert_eq!(dw[19], 0x0000_2400);
        assert_eq!(dw[21], 1 << 20);
        assert_eq!(dw[24], 16 | (1 << 13) | (10 << 16) | (1 << 28));
        assert_eq!(dw[25], 0);
        assert_eq!(dw[26], 4);
        assert_eq!(dw[27], 1 | (1 << 2) | (8 << 4) | (1 << 11) | (1 << 12));
        assert_eq!(dw[28], postsync_addr as u32);
        assert_eq!(dw[29], (postsync_addr >> 32) as u32);
        assert_eq!(dw[30], postsync_val as u32);
        assert_eq!(dw[31], (postsync_val >> 32) as u32);
        assert_eq!(&dw[32..40], &[1, 2, 3, 4, 5, 6, 7, 8]);
    }

    #[test]
    fn xe2_cfe_state_and_inherited_state_base_address_encode_xe2_fields() {
        // Xe2 CFE_STATE drops Number of Walkers / Fused EU Dispatch for Stack ID Control and
        // Compute Dispatch All Walker; STATE_BASE_ADDRESS is inherited unchanged from gen125.xml.
        let cfe = xe2::CfeState {
            scratch_space_buffer: 0x0012_3456,
            stack_id_control: xe2::CfeState::STACK_ID_CONTROL_STACKIDS_256,
            compute_dispatch_all_walker_enable: true,
            over_dispatch_control: xe2::CfeState::OVER_DISPATCH_CONTROL_OVER_DISPATCH_NORMAL,
            maximum_number_of_threads: 2047,
            ..Default::default()
        };
        let cdw = cfe.encode();
        assert_eq!(xe2::CfeState::LENGTH_DWORDS, 6);
        assert_eq!(
            cdw,
            [
                0x7200_0004,
                0x0012_3456 << 10,
                0,
                (2047 << 16) | (2 << 14) | (1 << 12) | 3,
                0,
                0
            ]
        );

        let inst_base = 0x0000_7fff_8000_1000u64;
        let sba = xe2::StateBaseAddress {
            stateless_data_port_access_mocs: XE2_MOCS_WB << 1,
            l1_cache_control: xe2::l1_cache_control::L1CC_WB,
            instruction_base_address_modify_enable: true,
            instruction_mocs: XE2_MOCS_WB << 1,
            instruction_base_address: inst_base,
            ..Default::default()
        };
        let sdw = sba.encode();
        assert_eq!(xe2::StateBaseAddress::LENGTH_DWORDS, 22);
        assert_eq!(sdw[0], 0x6101_0014);
        assert_eq!(sdw[3], (8 << 16) | (2 << 23));
        assert_eq!(sdw[10], (inst_base as u32) | (8 << 4) | 1);
        assert_eq!(sdw[11], (inst_base >> 32) as u32);
    }

    #[test]
    fn xe2_pipe_control_encodes_force_device_coherency_in_former_dc_flush_bit() {
        // Xe2 PIPE_CONTROL DW1 bit 5 is Force Device Coherency (DG2: DC Flush Enable).
        let addr = 0x0000_1234_5678_9abcu64;
        let imm = 0xfedc_ba98_7654_3210u64;
        let cmd = xe2::PipeControl {
            hdc_pipeline_flush_enable: true,
            untyped_data_port_cache_flush_enable: true,
            force_device_coherency: true,
            command_streamer_stall_enable: true,
            post_sync_operation: xe2::PipeControl::POST_SYNC_OPERATION_WRITE_IMMEDIATE_DATA,
            address: addr,
            immediate_data: imm,
            ..Default::default()
        };
        let dw = cmd.encode();
        assert_eq!(xe2::PipeControl::LENGTH_DWORDS, 6);
        assert_eq!(dw[0], 0x7a00_0004 | (1 << 11) | (1 << 9));
        assert_eq!(dw[1], (1 << 20) | (1 << 14) | (1 << 5));
        assert_eq!(dw[2], addr as u32);
        assert_eq!(dw[3], (addr >> 32) as u32);
        assert_eq!(dw[4], imm as u32);
        assert_eq!(dw[5], (imm >> 32) as u32);
    }

    #[test]
    fn xe2_xy_block_copy_blt_encodes_unshifted_4bit_mocs_index() {
        // Xe2 replaces the 7-bit `MOCS` (index << 1) at [27:21] with a raw 4-bit index at [27:24].
        let dst_addr = 0x0000_0002_0020_0000u64;
        let src_addr = 0x0000_0001_0040_0000u64;
        let blt = xe2::XyBlockCopyBlt {
            color_depth: xe2::XyBlockCopyBlt::XY_BPP_32_BIT,
            destination_pitch: 4095,
            destination_mocs_index: XE2_MOCS_UC,
            destination_tiling: xe2::XyBlockCopyBlt::XY_TILE_4,
            destination_x2: 1024,
            destination_y2: 16,
            destination_base_address: dst_addr,
            source_pitch: 4095,
            source_mocs_index: XE2_MOCS_WB,
            source_base_address: src_addr,
            source_target_memory: xe2::XyBlockCopyBlt::XY_MEM_SYSTEM,
            ..Default::default()
        };
        let dw = blt.encode();
        assert_eq!(xe2::XyBlockCopyBlt::LENGTH_DWORDS, 22);
        assert_eq!(dw[0], 0x5040_0014 | (2 << 19));
        assert_eq!(dw[1], 4095 | (3 << 24) | (2 << 30));
        assert_eq!(dw[3], 1024 | (16 << 16));
        assert_eq!(dw[4], dst_addr as u32);
        assert_eq!(dw[5], (dst_addr >> 32) as u32);
        assert_eq!(dw[8], 4095 | (4 << 24));
        assert_eq!(dw[9], src_addr as u32);
        assert_eq!(dw[10], (src_addr >> 32) as u32);
        assert_eq!(dw[11], 1 << 31);
    }

    #[test]
    fn xe2_memory_policy_matches_linux_xe2_pat_and_mocs_tables() {
        // `xe_pat.c`: XE_CACHE_WB=2, XE_CACHE_NONE=3, XE_CACHE_WT=15; `xe_mocs.c`: uc=3, wb=4.
        let pat = XePatTable::xe2();
        assert_eq!(
            pat,
            XePatTable {
                wb: 2,
                wc: 0,
                wt: 15,
                uc: 3
            }
        );
        assert_eq!(
            XeMemoryPolicy::for_gen(XeGen::Xe2, MemoryClass::StreamingWeight),
            XeMemoryPolicy {
                placement: XeBufferPlacement::Vram,
                pat_index: 3,
                mocs_index: 3,
                va_align: VRAM_ALIGN_2MIB,
                prefer_huge_pages: true,
            }
        );
        let resident = XeMemoryPolicy {
            placement: XeBufferPlacement::Vram,
            pat_index: 2,
            mocs_index: 4,
            va_align: VRAM_ALIGN_2MIB,
            prefer_huge_pages: true,
        };
        assert_eq!(
            XeMemoryPolicy::for_gen(XeGen::Xe2, MemoryClass::L3ResidentState),
            resident
        );
        assert_eq!(
            XeMemoryPolicy::for_gen(XeGen::Xe2, MemoryClass::L3ResidentScratch),
            resident
        );
        assert_eq!(
            XeMemoryPolicy::for_gen(XeGen::Xe2, MemoryClass::HostShared),
            XeMemoryPolicy {
                placement: XeBufferPlacement::System,
                pat_index: 2,
                mocs_index: 4,
                va_align: PAGE_ALIGN_4K,
                prefer_huge_pages: false,
            }
        );
    }

    // --- Per-generation encoder routing (`XeGen`) ---

    fn simt16_kernel() -> LoadedKernel {
        let yaml = "---
    version: '1.74'
    kernels:
      - name: simt16
        execution_env:
          grf_count: 128
          simd_size: 16
          slm_size: 1000
          inline_data_payload_size: 32
          offset_to_skip_per_thread_data_load: 192
        payload_arguments:
          - arg_type: arg_bypointer
            offset: 0
            size: 8
            arg_index: 0
            addrspace: global
        per_thread_payload_arguments:
          - arg_type: local_id
            offset: 0
            size: 96
    ";
        let ze_info = parse_ze_info(yaml).expect("yaml").kernels.remove(0);
        LoadedKernel {
            name: ze_info.name.clone(),
            text_offset: 512,
            text_size: 1024,
            explicit_schemas: ze_info.arg_schemas().expect("schemas"),
            implicit_args: ze_info.implicit_args().expect("implicit"),
            ze_info,
            cross_thread_size: 32,
        }
    }

    fn encode_simt16_walker(gen: XeGen) -> Vec<u32> {
        let k = simt16_kernel();
        let payload = pack_kernel_payload(
            gen,
            &k,
            [16, 1, 1],
            [7, 2, 1],
            &[XeKernelArg::DevicePtr(0x9_0000_1000)],
            0x5000,
        )
        .expect("pack");
        let mut dw = Vec::new();
        encode_compute_walker(gen, &k, &payload, 8192, [16, 1, 1], [7, 2, 1], &mut dw);
        dw
    }

    #[test]
    fn xe_gen_routes_acm_to_gen125_and_bmg_g21_to_xe2() {
        assert_eq!(XeGen::from_device_id(0x56a0), Some(XeGen::Gen125));
        assert_eq!(XeGen::from_device_id(0x5693), Some(XeGen::Gen125));
        assert_eq!(XeGen::from_device_id(0xe20b), Some(XeGen::Xe2));
        assert_eq!(XeGen::from_device_id(0x7d55), None);
        assert_eq!(XeGen::from_arch("bmg-g21"), Some(XeGen::Xe2));
        assert_eq!(XeGen::from_arch("spir64"), None);
        assert_eq!(
            super::device::pat_table_for(XeGen::Gen125),
            XePatTable::dg2()
        );
    }

    #[test]
    fn xe2_ccs_preamble_skips_pipeline_select_and_programs_xe2_compute_mode_mocs_and_cfe() {
        let mut dw = Vec::new();
        encode_ccs_preamble(
            XeGen::Xe2,
            0x10_0000_0000,
            0x10_0020_0000,
            true,
            true,
            true,
            &mut dw,
        );
        // PIPE_CONTROL(6) + STATE_COMPUTE_MODE(3) + STATE_BASE_ADDRESS(22) + CFE_STATE(6).
        assert_eq!(dw.len(), 37);
        assert_eq!(&dw[6..9], &[0x6105_0001, (1 << 31) | (1 << 15), 0]);
        assert_eq!(dw[9], 0x6101_0014);
        // General State Base Address + Xe2 MOCS 4 (`L3 WB + L4 WB`, field `4 << 1`) + modify enable.
        assert_eq!(dw[10], 0x0020_0000 | (8 << 4) | 1);
        // Stateless MOCS 0 defers to per-buffer PAT (UC `StreamingWeight`); L1 cache control WB.
        assert_eq!(dw[12], 2 << 23);
        assert_eq!(dw[31], 0x7200_0004);
        assert_eq!(dw[34], (1279 << 16) | (2 << 14));
    }

    #[test]
    fn gen125_ccs_preamble_keeps_dg2_pipeline_select_mocs_and_fused_eu_cfe() {
        let mut dw = Vec::new();
        encode_ccs_preamble(
            XeGen::Gen125,
            0x10_0000_0000,
            0x10_0020_0000,
            true,
            true,
            true,
            &mut dw,
        );
        // PIPE_CONTROL(6) + PIPELINE_SELECT(1) + STATE_COMPUTE_MODE(2) + SBA(22) + CFE_STATE(6).
        assert_eq!(dw.len(), 37);
        assert_eq!(dw[6], 0x6904_0000 | (0x83 << 8) | (1 << 7) | 2);
        assert_eq!(dw[10], 0x0020_0000 | (6 << 4) | 1);
        assert_eq!(dw[12], (6 << 16) | (2 << 23));
        assert_eq!(dw[34], (4095 << 16) | (2 << 14) | (1 << 6) | (1 << 3));
    }

    #[test]
    fn xe2_compute_walker_encodes_40dw_simt16_with_xe2_idd_and_mocs() {
        let dw = encode_simt16_walker(XeGen::Xe2);
        // COMPUTE_WALKER(40) + post-dispatch PIPE_CONTROL(6).
        assert_eq!(dw.len(), 46);
        assert_eq!(dw[0], 0x7208_0026);
        assert_eq!(
            dw[4],
            (1 << 30) | (1 << 29) | (7 << 26) | (1 << 25) | (1 << 17)
        );
        assert_eq!(dw[5], 0xffff);
        assert_eq!(&dw[6..10], &[15, 7, 2, 1]);
        // IDD at DW19: kernel start (text + skip 192), SetByKernel denorm without mid-thread
        // preemption, 1 thread / TG_SIZE_2 / SLM 1K, Xe2 preferred SLM 16K encoding (1).
        assert_eq!(dw[19], 512 + 192);
        assert_eq!(dw[21], 1 << 19);
        assert_eq!(dw[24], 1 | (1 << 16) | (2 << 26));
        assert_eq!(dw[26], 1);
        assert_eq!(dw[27], 8 << 4);
        assert_eq!(dw[40] >> 16, 0x7a00);
    }

    #[test]
    fn compute_walker_inline_data_lands_at_per_gen_patch_offset() {
        let gen125 = encode_simt16_walker(XeGen::Gen125);
        let xe2 = encode_simt16_walker(XeGen::Xe2);
        assert_eq!(walker_inline_data_byte_offset(XeGen::Gen125), 31 * 4);
        assert_eq!(walker_inline_data_byte_offset(XeGen::Xe2), 32 * 4);
        assert_eq!(&gen125[31..33], &[0x0000_1000, 0x9]);
        assert_eq!(&xe2[32..34], &[0x0000_1000, 0x9]);
    }

    #[test]
    fn bcs_copy_encodes_shifted_dg2_mocs_and_raw_xe2_mocs_index() {
        let mut gen125 = Vec::new();
        let mut xe2 = Vec::new();
        let copy = |gen, out: &mut Vec<u32>| {
            encode_bcs_copy_packets(
                gen,
                0x10_0000_0000,
                XeBufferPlacement::System,
                0x10_0020_0000,
                XeBufferPlacement::Vram,
                64,
                out,
            )
        };
        copy(XeGen::Gen125, &mut gen125).expect("gen125 blt");
        copy(XeGen::Xe2, &mut xe2).expect("xe2 blt");
        // One 4-pixel 128 bpp XY_BLOCK_COPY_BLT (22) + MI_FLUSH_DW (5).
        assert_eq!([gen125.len(), xe2.len()], [27, 27]);
        assert_eq!(gen125[0], xe2[0]);
        // DG2 MOCS 1 (`GO:Memory`) as `1 << 1` at [27:21]; Xe2 uc MOCS 3 raw at [27:24].
        assert_eq!(gen125[1], 63 | (2 << 21));
        assert_eq!(xe2[1], 63 | (3 << 24));
        assert_eq!(xe2[8], 63 | (3 << 24));
    }

    #[test]
    fn shared_state_base_address_and_pipe_control_encode_identically_on_xe2() {
        let addr = 0x0000_0001_2345_6000u64;
        let gen125_sba = StateBaseAddress {
            general_state_base_address_modify_enable: true,
            general_state_mocs: 8,
            general_state_base_address: addr,
            l1_cache_control: l1_cache_control::L1CC_WB,
            ..Default::default()
        };
        let xe2_sba = xe2::StateBaseAddress {
            general_state_base_address_modify_enable: true,
            general_state_mocs: 8,
            general_state_base_address: addr,
            l1_cache_control: xe2::l1_cache_control::L1CC_WB,
            ..Default::default()
        };
        assert_eq!(gen125_sba.encode(), xe2_sba.encode());

        // DG2 `DC Flush Enable` and Xe2 `Force Device Coherency` share DW1 bit 5.
        let gen125_pc = PipeControl {
            hdc_pipeline_flush_enable: true,
            untyped_data_port_cache_flush_enable: true,
            dc_flush_enable: true,
            command_streamer_stall_enable: true,
            flush_llc: true,
            post_sync_operation: PipeControl::POST_SYNC_OPERATION_WRITE_TIMESTAMP,
            address: addr,
            ..Default::default()
        };
        let xe2_pc = xe2::PipeControl {
            hdc_pipeline_flush_enable: true,
            untyped_data_port_cache_flush_enable: true,
            force_device_coherency: true,
            command_streamer_stall_enable: true,
            flush_llc: true,
            post_sync_operation: xe2::PipeControl::POST_SYNC_OPERATION_WRITE_TIMESTAMP,
            address: addr,
            ..Default::default()
        };
        assert_eq!(gen125_pc.encode(), xe2_pc.encode());
    }
}
