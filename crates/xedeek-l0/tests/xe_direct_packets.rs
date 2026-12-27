//! Offline golden DWord bitfield verification tests for `@generated` GFX125 packets
//! derived from upstream MIT Mesa `src/intel/genxml/gen125.xml`.

#![forbid(unsafe_code)]

#[path = "../src/xe_direct/packets_gen.rs"]
mod packets_gen;

use packets_gen::{
    l1_cache_control, pref_slm_allocation_size, CfeState, ComputeWalker, ComputeWalkerBody,
    InterfaceDescriptorData, MiBatchBufferEnd, MiBatchBufferStart, MiCopyMemMem, MiFlushDw,
    MiLoadRegisterImm, MiLoadRegisterMem, MiMath, MiMathAluInstruction, MiSemaphoreWait,
    MiStoreDataImm, PipeControl, PipelineSelect, PostsyncData, StateBaseAddress, StateComputeMode,
    XyBlockCopyBlt,
};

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
        second_level_batch_buffer: MiBatchBufferStart::SECOND_LEVEL_BATCH_BUFFER_SECOND_LEVEL_BATCH,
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
