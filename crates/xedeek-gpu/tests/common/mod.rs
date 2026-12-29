//! Read the same explicit kernel source used by the live catalog.

use std::path::Path;

use xedeek_gpu::{read_embedded_pack, resolve_pack_path, ZebinPack, DEFAULT_DEVICE_ARCH};

pub(crate) fn read_pack(source: &Path) -> ZebinPack {
    if let Some(pack) = read_embedded_pack(source, None).expect("read embedded XZFB kernel pack") {
        return pack;
    }
    resolve_pack_path(source)
        .map_or_else(
            || ZebinPack::from_kernels_dir(source, DEFAULT_DEVICE_ARCH),
            ZebinPack::from_file,
        )
        .expect("read kernel pack or compiled objects")
}
