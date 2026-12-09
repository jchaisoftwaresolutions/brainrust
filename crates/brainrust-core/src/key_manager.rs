use anyhow::{Context, Result};
use argon2::{Algorithm, Argon2, Params, Version};
use bip39::{Language, Mnemonic};
use rand::RngCore;
use std::path::{Path, PathBuf};
use tracing::{info, warn};
use zeroize::Zeroizing;

const KEYRING_SERVICE: &str = "brainrust";
const KEYRING_USER: &str = "master_key_v1";
const KEYFILE_NAME: &str = "master.key";
const KEYFILE_ARGON_PREFIX: &str = "BRKEY1:";
const BREAKGLASS_PASS_PREFIX: &str = "BRBG1:";

/// Source from which the vault master key was loaded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeySource {
    EnvVar,
    OsKeychain,
    HeadlessKeyfile,
}

/// Generate a fresh 256-bit master key and its deterministic 24-word BIP-39 recovery mnemonic.
pub fn generate_new_master_key() -> Result<(Zeroizing<[u8; 32]>, String)> {
    let mut entropy = Zeroizing::new([0u8; 32]);
    rand::rngs::OsRng.fill_bytes(&mut *entropy);
    let mnemonic = Mnemonic::from_entropy_in(Language::English, &*entropy)
        .context("Failed to encode BIP-39 24-word mnemonic")?;
    let words = mnemonic.to_string();
    let derived = recover_from_mnemonic(&words)?;
    Ok((derived, words))
}

/// Recover the 256-bit master key from a 24-word BIP-39 mnemonic phrase.
pub fn recover_from_mnemonic(words: &str) -> Result<Zeroizing<[u8; 32]>> {
    let normalized = words.split_whitespace().collect::<Vec<_>>().join(" ");
    let mnemonic = Mnemonic::parse_in_normalized(Language::English, &normalized)
        .context("Invalid 24-word BIP-39 recovery mnemonic")?;
    let entropy = mnemonic.to_entropy();
    if entropy.len() != 32 {
        anyhow::bail!(
            "Expected 256-bit (24-word) mnemonic entropy, got {} bytes",
            entropy.len()
        );
    }
    let mut key = Zeroizing::new([0u8; 32]);
    key.copy_from_slice(&entropy);
    Ok(key)
}

/// Parse either a 64-char hex string or a 24-word mnemonic into a 32-byte key.
pub fn parse_key_material(raw: &str) -> Result<Zeroizing<[u8; 32]>> {
    let trimmed = raw.trim();
    if trimmed.len() == 64 && trimmed.chars().all(|c| c.is_ascii_hexdigit()) {
        let bytes = hex::decode(trimmed).context("Invalid hex master key")?;
        let mut key = Zeroizing::new([0u8; 32]);
        key.copy_from_slice(&bytes);
        return Ok(key);
    }
    recover_from_mnemonic(trimmed)
}

pub fn keyfile_path(data_dir: &Path) -> PathBuf {
    data_dir.join(KEYFILE_NAME)
}

/// Store the master key using the OS Keychain when available, falling back to a restricted keyfile in headless mode.
pub fn store_master_key(
    data_dir: &Path,
    key: &[u8; 32],
    prefer_headless_keyfile: bool,
) -> Result<KeySource> {
    let hex_key = Zeroizing::new(hex::encode(key));

    if !prefer_headless_keyfile {
        match keyring::Entry::new(KEYRING_SERVICE, KEYRING_USER) {
            Ok(entry) => match entry.set_password(&hex_key) {
                Ok(()) => {
                    info!("Stored BrainRust master key in OS keychain");
                    return Ok(KeySource::OsKeychain);
                }
                Err(err) => {
                    warn!("OS keychain unavailable ({err}); falling back to local keyfile");
                }
            },
            Err(err) => {
                warn!("OS keychain initialization failed ({err}); falling back to local keyfile");
            }
        }
    }

    write_keyfile(data_dir, key)?;
    Ok(KeySource::HeadlessKeyfile)
}

/// Resolve the active master key in order: `BRAINRUST_MASTER_KEY` env -> OS keychain -> `<data_dir>/master.key`.
pub fn load_master_key(data_dir: &Path) -> Result<(Zeroizing<[u8; 32]>, KeySource)> {
    if let Ok(env_val) = std::env::var("BRAINRUST_MASTER_KEY") {
        let trimmed = env_val.trim();
        if !trimmed.is_empty() {
            let key = parse_key_material(trimmed)
                .context("Failed to parse BRAINRUST_MASTER_KEY environment variable")?;
            return Ok((key, KeySource::EnvVar));
        }
    }

    if let Ok(entry) = keyring::Entry::new(KEYRING_SERVICE, KEYRING_USER) {
        if let Ok(secret) = entry.get_password() {
            let key = parse_key_material(&secret)
                .context("Corrupt master key entry stored in OS keychain")?;
            return Ok((key, KeySource::OsKeychain));
        }
    }

    let kf = keyfile_path(data_dir);
    if kf.exists() {
        let key = read_keyfile(&kf)?;
        return Ok((key, KeySource::HeadlessKeyfile));
    }

    anyhow::bail!(
        "No BrainRust master key found (checked BRAINRUST_MASTER_KEY, OS keychain, and {}). Run `brainrust init` or `brainrust recover` first.",
        kf.display()
    )
}

fn write_keyfile(data_dir: &Path, key: &[u8; 32]) -> Result<()> {
    std::fs::create_dir_all(data_dir)?;
    let path = keyfile_path(data_dir);
    let content = if let Ok(passphrase) = std::env::var("BRAINRUST_PASSPHRASE") {
        if !passphrase.is_empty() {
            encrypt_keyfile_with_passphrase(key, &passphrase)?
        } else {
            Zeroizing::new(hex::encode(key))
        }
    } else {
        Zeroizing::new(hex::encode(key))
    };
    std::fs::write(&path, content.as_bytes())
        .with_context(|| format!("Failed to write keyfile at {}", path.display()))?;
    restrict_file_permissions(&path);
    info!("Stored BrainRust master keyfile at {}", path.display());
    Ok(())
}

fn read_keyfile(path: &Path) -> Result<Zeroizing<[u8; 32]>> {
    let raw = Zeroizing::new(
        std::fs::read_to_string(path)
            .with_context(|| format!("Failed to read keyfile {}", path.display()))?,
    );
    let trimmed = raw.trim();
    if let Some(rest) = trimmed.strip_prefix(KEYFILE_ARGON_PREFIX) {
        let passphrase = std::env::var("BRAINRUST_PASSPHRASE").context(
            "Keyfile is passphrase-protected; set BRAINRUST_PASSPHRASE to unlock",
        )?;
        decrypt_keyfile_with_passphrase(rest, &passphrase)
    } else {
        parse_key_material(trimmed)
    }
}

fn encrypt_keyfile_with_passphrase(key: &[u8; 32], passphrase: &str) -> Result<Zeroizing<String>> {
    use aes_gcm::{aead::Aead, Aes256Gcm, KeyInit, Nonce};
    let mut salt = [0u8; 16];
    let mut nonce_bytes = [0u8; 12];
    rand::rngs::OsRng.fill_bytes(&mut salt);
    rand::rngs::OsRng.fill_bytes(&mut nonce_bytes);

    let kek = derive_kek(passphrase, &salt)?;
    let cipher = Aes256Gcm::new_from_slice(&*kek)?;
    let ct = cipher
        .encrypt(Nonce::from_slice(&nonce_bytes), key.as_slice())
        .map_err(|_| anyhow::anyhow!("Failed to encrypt master keyfile"))?;

    Ok(Zeroizing::new(format!(
        "{KEYFILE_ARGON_PREFIX}{}:{}:{}",
        hex::encode(salt),
        hex::encode(nonce_bytes),
        hex::encode(ct)
    )))
}

fn decrypt_keyfile_with_passphrase(payload: &str, passphrase: &str) -> Result<Zeroizing<[u8; 32]>> {
    use aes_gcm::{aead::Aead, Aes256Gcm, KeyInit, Nonce};
    let parts: Vec<&str> = payload.split(':').collect();
    if parts.len() != 3 {
        anyhow::bail!("Malformed encrypted keyfile format");
    }
    let salt = hex::decode(parts[0])?;
    let nonce_bytes = hex::decode(parts[1])?;
    let ct = hex::decode(parts[2])?;
    if nonce_bytes.len() != 12 {
        anyhow::bail!("Invalid keyfile nonce length");
    }

    let kek = derive_kek(passphrase, &salt)?;
    let cipher = Aes256Gcm::new_from_slice(&*kek)?;
    let pt = cipher
        .decrypt(Nonce::from_slice(&nonce_bytes), ct.as_slice())
        .map_err(|_| anyhow::anyhow!("Invalid BRAINRUST_PASSPHRASE for keyfile"))?;
    if pt.len() != 32 {
        anyhow::bail!("Unexpected decrypted master key length");
    }
    let mut key = Zeroizing::new([0u8; 32]);
    key.copy_from_slice(&pt);
    Ok(key)
}

fn derive_kek(passphrase: &str, salt: &[u8]) -> Result<Zeroizing<[u8; 32]>> {
    let params = Params::new(19456, 2, 1, Some(32))
        .map_err(|e| anyhow::anyhow!("Argon2 params error: {e}"))?;
    let argon2 = Argon2::new(Algorithm::Argon2id, Version::V0x13, params);
    let mut out = Zeroizing::new([0u8; 32]);
    argon2
        .hash_password_into(passphrase.as_bytes(), salt, &mut *out)
        .map_err(|e| anyhow::anyhow!("Argon2 derivation failed: {e}"))?;
    Ok(out)
}

/// Hash a human Break-Glass approval passphrase with Argon2id (19 MiB, 2 iterations) and a random 128-bit salt.
pub fn hash_breakglass_passphrase(passphrase: &str) -> Result<String> {
    if passphrase.trim().is_empty() {
        anyhow::bail!("Break-Glass passphrase cannot be empty");
    }
    let mut salt = [0u8; 16];
    rand::rngs::OsRng.fill_bytes(&mut salt);
    let digest = derive_kek(passphrase, &salt)?;
    Ok(format!(
        "{BREAKGLASS_PASS_PREFIX}{}:{}",
        hex::encode(salt),
        hex::encode(&*digest)
    ))
}

/// Verify a candidate Break-Glass approval passphrase against an Argon2id hash in constant time.
pub fn verify_breakglass_passphrase(encoded: &str, candidate: &str) -> bool {
    let Some(rest) = encoded.trim().strip_prefix(BREAKGLASS_PASS_PREFIX) else {
        return false;
    };
    let parts: Vec<&str> = rest.split(':').collect();
    if parts.len() != 2 {
        return false;
    }
    let (Ok(salt), Ok(expected)) = (hex::decode(parts[0]), hex::decode(parts[1])) else {
        return false;
    };
    if salt.len() != 16 || expected.len() != 32 {
        return false;
    }
    let Ok(actual) = derive_kek(candidate, &salt) else {
        return false;
    };
    let mut diff = 0u8;
    for (a, b) in actual.iter().zip(expected.iter()) {
        diff |= a ^ b;
    }
    diff == 0
}

#[cfg(unix)]
fn restrict_file_permissions(path: &Path) {
    use std::os::unix::fs::PermissionsExt;
    let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
}

#[cfg(not(unix))]
fn restrict_file_permissions(_path: &Path) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bip39_24_word_round_trip() {
        let (key1, words) = generate_new_master_key().unwrap();
        assert_eq!(words.split_whitespace().count(), 24);
        let key2 = recover_from_mnemonic(&words).unwrap();
        assert_eq!(&*key1, &*key2);
    }

    #[test]
    fn passphrase_encrypted_keyfile_round_trip() {
        let (key, _) = generate_new_master_key().unwrap();
        let encoded = encrypt_keyfile_with_passphrase(&key, "correct-horse-battery").unwrap();
        let rest = encoded.strip_prefix(KEYFILE_ARGON_PREFIX).unwrap();
        let decoded = decrypt_keyfile_with_passphrase(rest, "correct-horse-battery").unwrap();
        assert_eq!(&*key, &*decoded);
        assert!(decrypt_keyfile_with_passphrase(rest, "wrong-pass").is_err());
    }

    #[test]
    fn breakglass_passphrase_argon2id_round_trip() {
        let hashed = hash_breakglass_passphrase("human-only-secret-42").unwrap();
        assert!(hashed.starts_with(BREAKGLASS_PASS_PREFIX));
        assert!(verify_breakglass_passphrase(&hashed, "human-only-secret-42"));
        assert!(!verify_breakglass_passphrase(&hashed, "wrong-secret"));
        assert!(!verify_breakglass_passphrase("corrupt", "human-only-secret-42"));
    }
}
