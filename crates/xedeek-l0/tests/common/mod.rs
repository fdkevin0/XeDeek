//! Read the same explicit kernel source used by the live catalog.

use std::path::Path;

use xedeek_l0::{resolve_pack_path, ZebinPack, DEFAULT_DEVICE_ARCH};

pub(crate) fn read_pack(source: &Path) -> ZebinPack {
    resolve_pack_path(source)
        .map_or_else(
            || ZebinPack::from_kernels_dir(source, DEFAULT_DEVICE_ARCH),
            ZebinPack::from_file,
        )
        .expect("read kernel pack or compiled objects")
}
