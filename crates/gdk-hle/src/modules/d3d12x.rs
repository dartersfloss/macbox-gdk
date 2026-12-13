//! `d3d12_xs.dll`: virtual memory setup, device creation, root signature
//! serialization. The device and everything it creates live in
//! `gdk-gpu`.

use std::ffi::c_void;

use gdk_gpu::device;
use gdk_gpu::object::{HRESULT, Iid, Object};

use crate::{HleExport, HleModule};

/// Device creation; first hands the device the title's general allocator
/// (`XMemAlloc`, which honours the title's hooks) for resource memory.
extern "system" fn create_device(
    adapter: *const c_void,
    parameters: *const u32,
    iid: *const Iid,
    out: *mut *const Object,
) -> HRESULT {
    #[cfg(windows)]
    gdk_gpu::resource::use_allocator(super::xmem::XMemAlloc, super::xmem::XMemFree);
    #[cfg(windows)]
    gdk_gpu::resource::use_page_mapper(super::xmem::map_alias);
    #[cfg(windows)]
    gdk_gpu::on_failure(host_gpu_failed);
    device::create(adapter, parameters, iid, out)
}

/// A host GPU failure ends the run like a crash: reported to the crash log,
/// then the process ends as the console ends a title.
#[cfg(windows)]
fn host_gpu_failed(what: &str) -> ! {
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, TerminateProcess};
    gdk_loader::log_crash(&format!("MacBox: host GPU failure: {what}"));
    gdk_gpu::shutdown();
    const DXGI_ERROR_DEVICE_REMOVED: u32 = 0x887A_0005;
    // SAFETY: ends our own process.
    unsafe { TerminateProcess(GetCurrentProcess(), DXGI_ERROR_DEVICE_REMOVED) };
    unreachable!("the process has ended")
}

/// Keeps the host's translations of the title's shaders in `dir` (a
/// folder of the cache) across runs, and its compiled pipelines beside it
/// (`pipelines`).
pub fn use_shader_cache(dir: std::path::PathBuf) {
    #[cfg(windows)]
    {
        gdk_gpu::pipeline::use_pipeline_cache(dir.with_file_name("pipelines"));
        if let Some(sub) = gdk_gpu::shader_cache::use_shader_cache(dir)
            && !holds_a_file(&sub)
        {
            // The folder is keyed by the translator's sources: after a rebuild
            // that changed them every shader is translated again as the title
            // first draws with it, which stalls frames for the whole first run.
            tracing::warn!(
                dir = %sub.display(),
                "shader cache is empty for this translator build: expect hitches on this run; \
                 `./macbox.sh prebuild` (or `./macbox.sh prebuild --capture <title.exe>` on a first run) fills it offline ahead of play"
            );
        }
    }
    #[cfg(not(windows))]
    let _ = dir;
}

/// Whether `dir` or one of its folders, one level down, holds a file: the
/// shader cache keeps its entries in folders named by their key's start.
#[cfg(any(windows, test))]
fn holds_a_file(dir: &std::path::Path) -> bool {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    entries.flatten().any(|e| match e.file_type() {
        Ok(t) if t.is_file() => true,
        Ok(t) if t.is_dir() => std::fs::read_dir(e.path()).is_ok_and(|inner| {
            inner
                .flatten()
                .any(|f| f.file_type().is_ok_and(|t| t.is_file()))
        }),
        _ => false,
    })
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "d3d12x",
        dlls: &["d3d12_xs.dll"],
        exports: vec![
            HleExport {
                name: "D3D12ConfigureVirtualMemoryX",
                address: device::configure_virtual_memory as *const () as usize,
            },
            HleExport {
                name: "D3D12XboxCreateDevice",
                address: create_device as *const () as usize,
            },
            HleExport {
                name: "D3D12SerializeRootSignature",
                address: gdk_gpu::root::serialize as *const () as usize,
            },
            HleExport {
                name: "D3D12SerializeVersionedRootSignature",
                address: gdk_gpu::root::serialize_versioned as *const () as usize,
            },
            // The AMD upscaler's (Series S).
            HleExport {
                name: "D3D12CreateRootSignatureDeserializer",
                address: gdk_gpu::root::create_deserializer as *const () as usize,
            },
            // A data import: the title reads the id at this address.
            HleExport {
                name: "IID_ID3D12Device",
                address: (&raw const device::IID) as usize,
            },
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{HleResolver, HostPolicy};
    use gdk_loader::ImportResolver;
    use gdk_loader::Resolution;
    use gdk_pe::ImportSymbol;

    #[test]
    fn the_interface_id_import_is_bound_to_data() {
        let symbol = ImportSymbol::Name {
            hint: 0,
            name: "IID_ID3D12Device".into(),
        };
        let r = HleResolver::new(HostPolicy::none());
        let Resolution::Found { address, .. } = r.resolve("d3d12_xs.dll", &symbol) else {
            panic!("not bound");
        };
        // SAFETY: the address is our static id.
        assert_eq!(unsafe { *(address as *const [u8; 16]) }, device::IID);
    }

    #[test]
    fn a_cache_folder_holds_a_file_only_once_an_entry_is_written() {
        let dir = tempfile::tempdir().unwrap();
        assert!(!holds_a_file(&dir.path().join("missing")));
        assert!(!holds_a_file(dir.path()));
        let sub = dir.path().join("00");
        std::fs::create_dir(&sub).unwrap();
        assert!(!holds_a_file(dir.path()), "an empty key folder is no entry");
        std::fs::write(sub.join("entry"), b"x").unwrap();
        assert!(holds_a_file(dir.path()));
    }
}
