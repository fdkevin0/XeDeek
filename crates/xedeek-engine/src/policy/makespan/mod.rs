//! Heterogeneous CPU/GPU MoE wave makespan planner.

pub mod planner;
pub mod profile;

pub use planner::HeterogeneousMakespanPlanner;
pub use profile::{
    BranchReadyUs, CostCurve, DeviceTopologyProfile, ExpertStorage, ExpertWork, Placement,
    StageCalibration, TopologyMemory,
};
