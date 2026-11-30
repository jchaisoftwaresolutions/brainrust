use aes::cipher::{KeyIvInit, StreamCipher, StreamCipherSeek};
use aes_gcm::{
    aead::{Aead, Payload},
    Aes256Gcm, KeyInit, Nonce,
};
use anyhow::Result;
use hkdf::Hkdf;
use rand::RngCore;
use rusqlite::ffi;
use sha2::Sha256;
use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::path::Path;
use std::sync::{LazyLock, Once, RwLock};
use tracing::error;
use zeroize::Zeroizing;

type Aes256Ctr = ctr::Ctr128BE<aes::Aes256>;

pub const VFS_NAME: &str = "brvault";
pub const BRVAULT_MAGIC: &[u8; 8] = b"BRVAULT1";
pub const BRVAULT_VERSION: u32 = 1;
pub const HEADER_SIZE: usize = 4096;
pub const PAGE_SIZE: usize = 4096;
const NONCE_SIZE: usize = 12;
const TAG_SIZE: usize = 16;
const FRAME_SIZE: usize = NONCE_SIZE + PAGE_SIZE + TAG_SIZE; // 4124 bytes
const HEADER_VERIFY_PT: &[u8] = b"BRAINRUST_VAULT_OK_V1"; // 21 bytes (+16B tag = 37B)

static INIT_VFS: Once = Once::new();
static VFS_NAME_C: LazyLock<CString> = LazyLock::new(|| CString::new(VFS_NAME).unwrap());

static VAULT_KEYS: LazyLock<RwLock<HashMap<String, Zeroizing<[u8; 32]>>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));

/// Normalize a vault path into a canonical lookup key for the VFS key registry.
pub fn normalize_vault_path_key(path: &Path) -> String {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else if let Ok(cwd) = std::env::current_dir() {
        cwd.join(path)
    } else {
        path.to_path_buf()
    };

    let resolved = if let (Some(parent), Some(name)) = (abs.parent(), abs.file_name()) {
        if let Ok(canon_parent) = std::fs::canonicalize(parent) {
            canon_parent.join(name)
        } else {
            abs
        }
    } else {
        abs
    };

    let mut s = resolved.to_string_lossy().to_string();
    if let Some(stripped) = s.strip_prefix(r"\\?\") {
        s = stripped.to_string();
    }
    #[cfg(windows)]
    {
        s = s.replace('/', "\\").to_ascii_lowercase();
    }
    #[cfg(not(windows))]
    {
        s = s.replace('\\', "/");
    }
    s
}

/// Register the 256-bit master key for a `.brvault` path prior to opening via `"brvault"`.
pub fn register_vault_key(path: &Path, key: &[u8; 32]) {
    let norm = normalize_vault_path_key(path);
    let mut guard = VAULT_KEYS.write().expect("VAULT_KEYS write lock poisoned");
    guard.insert(norm, Zeroizing::new(*key));
}

/// Remove a registered vault key from memory (e.g., on explicit lock).
pub fn unregister_vault_key(path: &Path) {
    let norm = normalize_vault_path_key(path);
    let mut guard = VAULT_KEYS.write().expect("VAULT_KEYS write lock poisoned");
    guard.remove(&norm);
}

fn lookup_vault_key(z_name: *const c_char) -> Option<Zeroizing<[u8; 32]>> {
    if z_name.is_null() {
        return None;
    }
    let c_str = unsafe { CStr::from_ptr(z_name) };
    let path_str = c_str.to_str().ok()?;
    let norm = normalize_vault_path_key(Path::new(path_str));
    let guard = VAULT_KEYS.read().expect("VAULT_KEYS read lock poisoned");
    guard.get(&norm).cloned()
}

/// Initialize the `"brvault"` AES-256-GCM SQLite VFS and `sqlite-vec` auto-extension once per process.
pub fn init_sqlite_extensions() -> Result<()> {
    let mut init_err: Option<String> = None;
    INIT_VFS.call_once(|| unsafe {
        // 1. Register sqlite-vec globally
        let vec_rc = ffi::sqlite3_auto_extension(Some(std::mem::transmute::<
            *const (),
            unsafe extern "C" fn(
                *mut ffi::sqlite3,
                *mut *mut c_char,
                *const ffi::sqlite3_api_routines,
            ) -> c_int,
        >(sqlite_vec::sqlite3_vec_init as *const ())));
        if vec_rc != ffi::SQLITE_OK {
            init_err = Some(format!("sqlite3_auto_extension(sqlite-vec) failed: {vec_rc}"));
            return;
        }

        // 2. Clone default OS VFS and wrap xOpen/xDelete
        let default_vfs = ffi::sqlite3_vfs_find(std::ptr::null());
        if default_vfs.is_null() {
            init_err = Some("sqlite3_vfs_find(NULL) returned null".to_string());
            return;
        }
        let parent = &*default_vfs;

        let mut custom = *parent;
        custom.iVersion = parent.iVersion.min(3);
        custom.szOsFile = std::mem::size_of::<BrVaultFile>() as c_int;
        custom.pNext = std::ptr::null_mut();
        custom.zName = VFS_NAME_C.as_ptr();
        custom.pAppData = default_vfs as *mut c_void;
        custom.xOpen = Some(vfs_open);
        custom.xDelete = Some(vfs_delete);

        let vfs_ptr = Box::into_raw(Box::new(custom));
        let rc = ffi::sqlite3_vfs_register(
            vfs_ptr,
            0, // non-default: used explicitly when opening .brvault files
        );
        if rc != ffi::SQLITE_OK {
            drop(Box::from_raw(vfs_ptr));
            init_err = Some(format!("sqlite3_vfs_register(brvault) failed: {rc}"));
        }
    });

    if let Some(err) = init_err {
        anyhow::bail!(err);
    }
    Ok(())
}

#[repr(C)]
struct BrVaultFile {
    base: ffi::sqlite3_file,
    inner: *mut BrVaultFileInner,
}

enum FileCryptoMode {
    MainDb {
        salt: [u8; 32],
        verify_key: Zeroizing<[u8; 32]>,
        page_key: Zeroizing<[u8; 32]>,
        header_written: bool,
    },
    EphemeralCtr {
        key: Zeroizing<[u8; 32]>,
        iv: [u8; 16],
    },
}

struct BrVaultFileInner {
    parent_buf: Vec<u64>, // 8-byte aligned backing storage for parent sqlite3_file
    mode: FileCryptoMode,
}

impl BrVaultFileInner {
    fn parent_ptr(&mut self) -> *mut ffi::sqlite3_file {
        self.parent_buf.as_mut_ptr() as *mut ffi::sqlite3_file
    }

    unsafe fn parent_methods(&mut self) -> *const ffi::sqlite3_io_methods {
        (*self.parent_ptr()).pMethods
    }
}

fn derive_subkeys(master_key: &[u8; 32], salt: &[u8; 32]) -> (Zeroizing<[u8; 32]>, Zeroizing<[u8; 32]>) {
    let hk = Hkdf::<Sha256>::new(Some(salt), master_key);
    let mut verify_key = Zeroizing::new([0u8; 32]);
    let mut page_key = Zeroizing::new([0u8; 32]);
    hk.expand(b"brvault-verify-v1", &mut *verify_key)
        .expect("HKDF verify key length valid");
    hk.expand(b"brvault-pages-v1", &mut *page_key)
        .expect("HKDF page key length valid");
    (verify_key, page_key)
}

fn build_header(salt: &[u8; 32], verify_key: &[u8; 32]) -> Result<[u8; HEADER_SIZE]> {
    let mut header = [0u8; HEADER_SIZE];
    header[0..8].copy_from_slice(BRVAULT_MAGIC);
    header[8..12].copy_from_slice(&BRVAULT_VERSION.to_le_bytes());
    header[12..44].copy_from_slice(salt);

    let mut verify_nonce = [0u8; NONCE_SIZE];
    rand::rngs::OsRng.fill_bytes(&mut verify_nonce);
    header[44..56].copy_from_slice(&verify_nonce);

    let cipher = Aes256Gcm::new_from_slice(verify_key)?;
    let ct = cipher
        .encrypt(
            Nonce::from_slice(&verify_nonce),
            Payload {
                msg: HEADER_VERIFY_PT,
                aad: &header[0..44],
            },
        )
        .map_err(|_| anyhow::anyhow!("Header encryption failed"))?;
    debug_assert_eq!(ct.len(), 37);
    header[56..56 + ct.len()].copy_from_slice(&ct);
    Ok(header)
}

fn verify_and_parse_header(
    header: &[u8; HEADER_SIZE],
    master_key: &[u8; 32],
) -> Result<([u8; 32], Zeroizing<[u8; 32]>, Zeroizing<[u8; 32]>)> {
    if &header[0..8] != BRVAULT_MAGIC {
        anyhow::bail!("Invalid BRVAULT magic header");
    }
    let version = u32::from_le_bytes(header[8..12].try_into()?);
    if version != BRVAULT_VERSION {
        anyhow::bail!("Unsupported BRVAULT format version {version}");
    }
    let mut salt = [0u8; 32];
    salt.copy_from_slice(&header[12..44]);
    let (verify_key, page_key) = derive_subkeys(master_key, &salt);

    let verify_nonce = &header[44..56];
    let verify_ct = &header[56..56 + HEADER_VERIFY_PT.len() + TAG_SIZE];
    let cipher = Aes256Gcm::new_from_slice(&*verify_key)?;
    let pt = cipher
        .decrypt(
            Nonce::from_slice(verify_nonce),
            Payload {
                msg: verify_ct,
                aad: &header[0..44],
            },
        )
        .map_err(|_| anyhow::anyhow!("Vault master key verification failed"))?;
    if pt.as_slice() != HEADER_VERIFY_PT {
        anyhow::bail!("Vault verification plaintext mismatch");
    }
    Ok((salt, verify_key, page_key))
}

unsafe fn raw_file_size(parent: *mut ffi::sqlite3_file) -> std::result::Result<i64, c_int> {
    let methods = (*parent).pMethods;
    let mut sz: ffi::sqlite3_int64 = 0;
    let rc = ((*methods).xFileSize.unwrap())(parent, &mut sz);
    if rc != ffi::SQLITE_OK {
        Err(rc)
    } else {
        Ok(sz)
    }
}

unsafe fn raw_read_exact(
    parent: *mut ffi::sqlite3_file,
    buf: &mut [u8],
    offset: i64,
) -> std::result::Result<(), c_int> {
    let methods = (*parent).pMethods;
    let rc = ((*methods).xRead.unwrap())(
        parent,
        buf.as_mut_ptr() as *mut c_void,
        buf.len() as c_int,
        offset,
    );
    if rc == ffi::SQLITE_OK {
        Ok(())
    } else {
        Err(rc)
    }
}

unsafe fn raw_write_all(
    parent: *mut ffi::sqlite3_file,
    buf: &[u8],
    offset: i64,
) -> std::result::Result<(), c_int> {
    let methods = (*parent).pMethods;
    let rc = ((*methods).xWrite.unwrap())(
        parent,
        buf.as_ptr() as *const c_void,
        buf.len() as c_int,
        offset,
    );
    if rc == ffi::SQLITE_OK {
        Ok(())
    } else {
        Err(rc)
    }
}

fn encrypt_page(page_key: &[u8; 32], page_idx: u64, pt: &[u8; PAGE_SIZE]) -> Result<[u8; FRAME_SIZE]> {
    let mut frame = [0u8; FRAME_SIZE];
    let mut nonce = [0u8; NONCE_SIZE];
    rand::rngs::OsRng.fill_bytes(&mut nonce);
    frame[0..NONCE_SIZE].copy_from_slice(&nonce);

    let cipher = Aes256Gcm::new_from_slice(page_key)?;
    let ct = cipher
        .encrypt(
            Nonce::from_slice(&nonce),
            Payload {
                msg: pt.as_slice(),
                aad: &page_idx.to_le_bytes(),
            },
        )
        .map_err(|_| anyhow::anyhow!("AES-256-GCM page encryption failed"))?;
    debug_assert_eq!(ct.len(), PAGE_SIZE + TAG_SIZE);
    frame[NONCE_SIZE..].copy_from_slice(&ct);
    Ok(frame)
}

fn decrypt_page(page_key: &[u8; 32], page_idx: u64, frame: &[u8; FRAME_SIZE]) -> Result<[u8; PAGE_SIZE]> {
    let nonce = &frame[0..NONCE_SIZE];
    let ct = &frame[NONCE_SIZE..];
    let cipher = Aes256Gcm::new_from_slice(page_key)?;
    let pt = cipher
        .decrypt(
            Nonce::from_slice(nonce),
            Payload {
                msg: ct,
                aad: &page_idx.to_le_bytes(),
            },
        )
        .map_err(|_| anyhow::anyhow!("AES-256-GCM page authentication failed at page {page_idx}"))?;
    let mut out = [0u8; PAGE_SIZE];
    out.copy_from_slice(&pt);
    Ok(out)
}

static BRVAULT_IO_METHODS: ffi::sqlite3_io_methods = ffi::sqlite3_io_methods {
    iVersion: 1,
    xClose: Some(io_close),
    xRead: Some(io_read),
    xWrite: Some(io_write),
    xTruncate: Some(io_truncate),
    xSync: Some(io_sync),
    xFileSize: Some(io_file_size),
    xLock: Some(io_lock),
    xUnlock: Some(io_unlock),
    xCheckReservedLock: Some(io_check_reserved_lock),
    xFileControl: Some(io_file_control),
    xSectorSize: Some(io_sector_size),
    xDeviceCharacteristics: Some(io_device_characteristics),
    xShmMap: None,
    xShmLock: None,
    xShmBarrier: None,
    xShmUnmap: None,
    xFetch: None,
    xUnfetch: None,
};

unsafe extern "C" fn vfs_open(
    vfs: *mut ffi::sqlite3_vfs,
    z_name: *const c_char,
    p_file: *mut ffi::sqlite3_file,
    flags: c_int,
    p_out_flags: *mut c_int,
) -> c_int {
    let parent_vfs = (*vfs).pAppData as *mut ffi::sqlite3_vfs;
    if parent_vfs.is_null() {
        return ffi::SQLITE_ERROR;
    }

    let sz_words = ((*parent_vfs).szOsFile as usize).div_ceil(8).max(1);
    let mut parent_buf = vec![0u64; sz_words];
    let parent_ptr = parent_buf.as_mut_ptr() as *mut ffi::sqlite3_file;

    let rc = ((*parent_vfs).xOpen.unwrap())(parent_vfs, z_name, parent_ptr, flags, p_out_flags);
    if rc != ffi::SQLITE_OK {
        return rc;
    }

    let is_main_db = (flags & ffi::SQLITE_OPEN_MAIN_DB) != 0 && !z_name.is_null();
    let mode = if is_main_db {
        let Some(master_key) = lookup_vault_key(z_name) else {
            let methods = (*parent_ptr).pMethods;
            if !methods.is_null() {
                if let Some(close_fn) = (*methods).xClose {
                    let _ = close_fn(parent_ptr);
                }
            }
            error!("No registered master key for vault opened via brvault VFS");
            return ffi::SQLITE_CANTOPEN;
        };

        let phys_size = match raw_file_size(parent_ptr) {
            Ok(sz) => sz,
            Err(e) => {
                let _ = ((*(*parent_ptr).pMethods).xClose.unwrap())(parent_ptr);
                return e;
            }
        };

        if phys_size == 0 {
            let mut salt = [0u8; 32];
            rand::rngs::OsRng.fill_bytes(&mut salt);
            let (verify_key, page_key) = derive_subkeys(&master_key, &salt);
            FileCryptoMode::MainDb {
                salt,
                verify_key,
                page_key,
                header_written: false,
            }
        } else if phys_size < HEADER_SIZE as i64 {
            let _ = ((*(*parent_ptr).pMethods).xClose.unwrap())(parent_ptr);
            return ffi::SQLITE_NOTADB;
        } else {
            let mut header = [0u8; HEADER_SIZE];
            if let Err(_e) = raw_read_exact(parent_ptr, &mut header, 0) {
                let _ = ((*(*parent_ptr).pMethods).xClose.unwrap())(parent_ptr);
                return ffi::SQLITE_NOTADB;
            }
            match verify_and_parse_header(&header, &master_key) {
                Ok((salt, verify_key, page_key)) => FileCryptoMode::MainDb {
                    salt,
                    verify_key,
                    page_key,
                    header_written: true,
                },
                Err(err) => {
                    error!("Vault header verification failed: {err}");
                    let _ = ((*(*parent_ptr).pMethods).xClose.unwrap())(parent_ptr);
                    return ffi::SQLITE_NOTADB;
                }
            }
        }
    } else {
        let mut key = Zeroizing::new([0u8; 32]);
        let mut iv = [0u8; 16];
        rand::rngs::OsRng.fill_bytes(&mut *key);
        rand::rngs::OsRng.fill_bytes(&mut iv);
        FileCryptoMode::EphemeralCtr { key, iv }
    };

    let inner = Box::into_raw(Box::new(BrVaultFileInner { parent_buf, mode }));
    let wrapper = p_file as *mut BrVaultFile;
    (*wrapper).base.pMethods = &BRVAULT_IO_METHODS;
    (*wrapper).inner = inner;
    ffi::SQLITE_OK
}

unsafe extern "C" fn vfs_delete(
    vfs: *mut ffi::sqlite3_vfs,
    z_name: *const c_char,
    sync_dir: c_int,
) -> c_int {
    let parent_vfs = (*vfs).pAppData as *mut ffi::sqlite3_vfs;
    ((*parent_vfs).xDelete.unwrap())(parent_vfs, z_name, sync_dir)
}

unsafe fn inner_mut<'a>(p_file: *mut ffi::sqlite3_file) -> &'a mut BrVaultFileInner {
    let wrapper = &mut *(p_file as *mut BrVaultFile);
    &mut *wrapper.inner
}

unsafe extern "C" fn io_close(p_file: *mut ffi::sqlite3_file) -> c_int {
    let wrapper = &mut *(p_file as *mut BrVaultFile);
    if wrapper.inner.is_null() {
        return ffi::SQLITE_OK;
    }
    let mut inner = Box::from_raw(wrapper.inner);
    wrapper.inner = std::ptr::null_mut();
    let parent = inner.parent_ptr();
    let methods = (*parent).pMethods;
    if !methods.is_null() {
        if let Some(close_fn) = (*methods).xClose {
            return close_fn(parent);
        }
    }
    ffi::SQLITE_OK
}

unsafe extern "C" fn io_file_size(
    p_file: *mut ffi::sqlite3_file,
    p_size: *mut ffi::sqlite3_int64,
) -> c_int {
    let inner = inner_mut(p_file);
    let parent = inner.parent_ptr();
    let phys_size = match raw_file_size(parent) {
        Ok(sz) => sz,
        Err(rc) => return rc,
    };

    match inner.mode {
        FileCryptoMode::MainDb { .. } => {
            if phys_size <= HEADER_SIZE as i64 {
                *p_size = 0;
            } else {
                let data_bytes = (phys_size - HEADER_SIZE as i64) as usize;
                let num_pages = data_bytes / FRAME_SIZE;
                *p_size = (num_pages * PAGE_SIZE) as ffi::sqlite3_int64;
            }
        }
        FileCryptoMode::EphemeralCtr { .. } => {
            *p_size = phys_size;
        }
    }
    ffi::SQLITE_OK
}

unsafe extern "C" fn io_read(
    p_file: *mut ffi::sqlite3_file,
    z_buf: *mut c_void,
    i_amt: c_int,
    i_ofst: ffi::sqlite3_int64,
) -> c_int {
    if i_amt <= 0 {
        return ffi::SQLITE_OK;
    }
    let amt = i_amt as usize;
    let out_buf = std::slice::from_raw_parts_mut(z_buf as *mut u8, amt);
    let inner = inner_mut(p_file);
    let parent = inner.parent_ptr();

    match &inner.mode {
        FileCryptoMode::EphemeralCtr { key, iv } => {
            let methods = (*parent).pMethods;
            let rc = ((*methods).xRead.unwrap())(parent, z_buf, i_amt, i_ofst);
            if rc != ffi::SQLITE_OK && rc != ffi::SQLITE_IOERR_SHORT_READ {
                return rc;
            }
            let mut cipher = Aes256Ctr::new(key.as_slice().into(), iv.as_slice().into());
            cipher.seek(i_ofst as u64);
            cipher.apply_keystream(out_buf);
            rc
        }
        FileCryptoMode::MainDb { page_key, .. } => {
            let phys_size = match raw_file_size(parent) {
                Ok(sz) => sz,
                Err(rc) => return rc,
            };
            let logical_size: u64 = if phys_size <= HEADER_SIZE as i64 {
                0
            } else {
                (((phys_size - HEADER_SIZE as i64) as u64) / FRAME_SIZE as u64) * PAGE_SIZE as u64
            };

            let start = i_ofst as u64;
            if start >= logical_size {
                out_buf.fill(0);
                return ffi::SQLITE_IOERR_SHORT_READ;
            }

            let readable = (amt as u64).min(logical_size - start) as usize;
            let end = start + readable as u64;
            let first_page = start / PAGE_SIZE as u64;
            let last_page = (end - 1) / PAGE_SIZE as u64;

            for page_idx in first_page..=last_page {
                let phys_off = HEADER_SIZE as i64 + (page_idx as i64) * (FRAME_SIZE as i64);
                let mut frame = [0u8; FRAME_SIZE];
                if let Err(rc) = raw_read_exact(parent, &mut frame, phys_off) {
                    return rc;
                }
                let pt = match decrypt_page(page_key, page_idx, &frame) {
                    Ok(pt) => pt,
                    Err(err) => {
                        error!("{err}");
                        return ffi::SQLITE_CORRUPT;
                    }
                };
                let page_start = page_idx * PAGE_SIZE as u64;
                let copy_start = start.max(page_start);
                let copy_end = end.min(page_start + PAGE_SIZE as u64);
                let src_from = (copy_start - page_start) as usize;
                let src_to = (copy_end - page_start) as usize;
                let dst_from = (copy_start - start) as usize;
                let dst_to = (copy_end - start) as usize;
                out_buf[dst_from..dst_to].copy_from_slice(&pt[src_from..src_to]);
            }

            if readable < amt {
                out_buf[readable..].fill(0);
                ffi::SQLITE_IOERR_SHORT_READ
            } else {
                ffi::SQLITE_OK
            }
        }
    }
}

unsafe extern "C" fn io_write(
    p_file: *mut ffi::sqlite3_file,
    z_buf: *const c_void,
    i_amt: c_int,
    i_ofst: ffi::sqlite3_int64,
) -> c_int {
    if i_amt <= 0 {
        return ffi::SQLITE_OK;
    }
    let amt = i_amt as usize;
    let in_buf = std::slice::from_raw_parts(z_buf as *const u8, amt);
    let inner = inner_mut(p_file);
    let parent = inner.parent_ptr();

    match &mut inner.mode {
        FileCryptoMode::EphemeralCtr { key, iv } => {
            let mut encrypted = in_buf.to_vec();
            let mut cipher = Aes256Ctr::new(key.as_slice().into(), iv.as_slice().into());
            cipher.seek(i_ofst as u64);
            cipher.apply_keystream(&mut encrypted);
            let methods = (*parent).pMethods;
            ((*methods).xWrite.unwrap())(
                parent,
                encrypted.as_ptr() as *const c_void,
                i_amt,
                i_ofst,
            )
        }
        FileCryptoMode::MainDb {
            salt,
            verify_key,
            page_key,
            header_written,
            ..
        } => {
            if !*header_written {
                let header = match build_header(salt, verify_key) {
                    Ok(h) => h,
                    Err(_) => return ffi::SQLITE_IOERR_WRITE,
                };
                if let Err(rc) = raw_write_all(parent, &header, 0) {
                    return rc;
                }
                *header_written = true;
            }

            let phys_size = match raw_file_size(parent) {
                Ok(sz) => sz,
                Err(rc) => return rc,
            };
            let current_pages: u64 = if phys_size <= HEADER_SIZE as i64 {
                0
            } else {
                ((phys_size - HEADER_SIZE as i64) as u64) / FRAME_SIZE as u64
            };

            let start = i_ofst as u64;
            let end = start + amt as u64;
            let first_page = start / PAGE_SIZE as u64;
            let last_page = (end - 1) / PAGE_SIZE as u64;

            // Pad any sparse gap pages with encrypted zeroes
            if first_page > current_pages {
                let zeros = [0u8; PAGE_SIZE];
                for gap_page in current_pages..first_page {
                    let frame = match encrypt_page(page_key, gap_page, &zeros) {
                        Ok(f) => f,
                        Err(_) => return ffi::SQLITE_IOERR_WRITE,
                    };
                    let phys_off = HEADER_SIZE as i64 + (gap_page as i64) * (FRAME_SIZE as i64);
                    if let Err(rc) = raw_write_all(parent, &frame, phys_off) {
                        return rc;
                    }
                }
            }

            for page_idx in first_page..=last_page {
                let page_start = page_idx * PAGE_SIZE as u64;
                let page_end = page_start + PAGE_SIZE as u64;
                let copy_start = start.max(page_start);
                let copy_end = end.min(page_end);
                let dst_from = (copy_start - page_start) as usize;
                let dst_to = (copy_end - page_start) as usize;
                let src_from = (copy_start - start) as usize;
                let src_to = (copy_end - start) as usize;

                let mut page_pt = [0u8; PAGE_SIZE];
                let full_page = dst_from == 0 && dst_to == PAGE_SIZE;
                if !full_page && page_idx < current_pages {
                    let phys_off = HEADER_SIZE as i64 + (page_idx as i64) * (FRAME_SIZE as i64);
                    let mut existing_frame = [0u8; FRAME_SIZE];
                    if let Err(rc) = raw_read_exact(parent, &mut existing_frame, phys_off) {
                        return rc;
                    }
                    page_pt = match decrypt_page(page_key, page_idx, &existing_frame) {
                        Ok(pt) => pt,
                        Err(_) => return ffi::SQLITE_CORRUPT,
                    };
                }

                page_pt[dst_from..dst_to].copy_from_slice(&in_buf[src_from..src_to]);
                let frame = match encrypt_page(page_key, page_idx, &page_pt) {
                    Ok(f) => f,
                    Err(_) => return ffi::SQLITE_IOERR_WRITE,
                };
                let phys_off = HEADER_SIZE as i64 + (page_idx as i64) * (FRAME_SIZE as i64);
                if let Err(rc) = raw_write_all(parent, &frame, phys_off) {
                    return rc;
                }
            }

            ffi::SQLITE_OK
        }
    }
}

unsafe extern "C" fn io_truncate(
    p_file: *mut ffi::sqlite3_file,
    size: ffi::sqlite3_int64,
) -> c_int {
    let inner = inner_mut(p_file);
    let parent = inner.parent_ptr();
    let methods = (*parent).pMethods;

    match inner.mode {
        FileCryptoMode::EphemeralCtr { .. } => ((*methods).xTruncate.unwrap())(parent, size),
        FileCryptoMode::MainDb { .. } => {
            let num_pages = ((size.max(0) as u64) + PAGE_SIZE as u64 - 1) / PAGE_SIZE as u64;
            let phys_size = HEADER_SIZE as i64 + (num_pages as i64) * (FRAME_SIZE as i64);
            ((*methods).xTruncate.unwrap())(parent, phys_size)
        }
    }
}

unsafe extern "C" fn io_sync(p_file: *mut ffi::sqlite3_file, flags: c_int) -> c_int {
    let inner = inner_mut(p_file);
    let methods = inner.parent_methods();
    ((*methods).xSync.unwrap())(inner.parent_ptr(), flags)
}

unsafe extern "C" fn io_lock(p_file: *mut ffi::sqlite3_file, level: c_int) -> c_int {
    let inner = inner_mut(p_file);
    let methods = inner.parent_methods();
    ((*methods).xLock.unwrap())(inner.parent_ptr(), level)
}

unsafe extern "C" fn io_unlock(p_file: *mut ffi::sqlite3_file, level: c_int) -> c_int {
    let inner = inner_mut(p_file);
    let methods = inner.parent_methods();
    ((*methods).xUnlock.unwrap())(inner.parent_ptr(), level)
}

unsafe extern "C" fn io_check_reserved_lock(
    p_file: *mut ffi::sqlite3_file,
    p_res_out: *mut c_int,
) -> c_int {
    let inner = inner_mut(p_file);
    let methods = inner.parent_methods();
    ((*methods).xCheckReservedLock.unwrap())(inner.parent_ptr(), p_res_out)
}

unsafe extern "C" fn io_file_control(
    p_file: *mut ffi::sqlite3_file,
    op: c_int,
    p_arg: *mut c_void,
) -> c_int {
    let inner = inner_mut(p_file);
    if matches!(inner.mode, FileCryptoMode::MainDb { .. })
        && (op == ffi::SQLITE_FCNTL_SIZE_HINT || op == ffi::SQLITE_FCNTL_CHUNK_SIZE)
    {
        return ffi::SQLITE_NOTFOUND;
    }
    let methods = inner.parent_methods();
    ((*methods).xFileControl.unwrap())(inner.parent_ptr(), op, p_arg)
}

unsafe extern "C" fn io_sector_size(p_file: *mut ffi::sqlite3_file) -> c_int {
    let inner = inner_mut(p_file);
    match inner.mode {
        FileCryptoMode::MainDb { .. } => PAGE_SIZE as c_int,
        FileCryptoMode::EphemeralCtr { .. } => {
            let methods = inner.parent_methods();
            ((*methods).xSectorSize.unwrap())(inner.parent_ptr())
        }
    }
}

unsafe extern "C" fn io_device_characteristics(p_file: *mut ffi::sqlite3_file) -> c_int {
    let inner = inner_mut(p_file);
    match inner.mode {
        FileCryptoMode::MainDb { .. } => ffi::SQLITE_IOCAP_ATOMIC4K | ffi::SQLITE_IOCAP_SAFE_APPEND,
        FileCryptoMode::EphemeralCtr { .. } => {
            let methods = inner.parent_methods();
            ((*methods).xDeviceCharacteristics.unwrap())(inner.parent_ptr())
        }
    }
}
