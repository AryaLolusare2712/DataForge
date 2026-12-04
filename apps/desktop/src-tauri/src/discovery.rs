//! The discovery token is a credential; both its directory and file must be private.
use std::{fs, io, path::Path};

fn denied() -> io::Error {
    io::Error::new(
        io::ErrorKind::PermissionDenied,
        "unsafe live discovery permissions or type",
    )
}

pub(crate) fn validate(path: &Path, directory: bool) -> io::Result<()> {
    let meta = fs::symlink_metadata(path)?;
    if meta.file_type().is_symlink()
        || (if directory {
            !meta.is_dir()
        } else {
            !meta.is_file()
        })
    {
        return Err(denied());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if meta.uid() != unsafe { libc::geteuid() } || meta.mode() & 0o077 != 0 {
            return Err(denied());
        }
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        if meta.file_attributes() & 0x400 != 0 {
            return Err(denied());
        }
        windows_acl(path, false)?;
    }
    Ok(())
}

pub(crate) fn prepare_directory(path: &Path) -> io::Result<()> {
    if !path.try_exists()? {
        let mut builder = fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        builder.create(path)?;
        #[cfg(windows)]
        windows_acl(path, true)?;
    }
    validate(path, true)
}

pub(crate) fn open_private(path: &Path, create: bool) -> io::Result<fs::File> {
    validate(path.parent().ok_or_else(denied)?, true)?;
    let mut opts = fs::OpenOptions::new();
    opts.read(!create).write(create).create_new(create);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    if !create {
        validate(path, false)?;
    }
    let file = opts.open(path)?;
    #[cfg(windows)]
    if create {
        windows_acl(path, true)?;
    }
    validate(path, false)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let opened = file.metadata()?;
        let named = fs::symlink_metadata(path)?;
        if opened.dev() != named.dev() || opened.ino() != named.ino() {
            return Err(denied());
        }
    }
    Ok(file)
}

#[cfg(windows)]
fn windows_acl(path: &Path, set: bool) -> io::Result<()> {
    use std::os::windows::process::CommandExt;
    let script = r#"
      $ErrorActionPreference = 'Stop'
      $p = $env:DF_DISCOVERY_PATH
      $sid = [Security.Principal.WindowsIdentity]::GetCurrent().User
      if ($env:DF_SET_ACL -eq '1') {
        $a = Get-Acl -LiteralPath $p
        $a.SetOwner($sid)
        $a.SetAccessRuleProtection($true, $false)
        foreach ($r in @($a.Access)) { [void]$a.RemoveAccessRuleSpecific($r) }
        $rule = [Security.AccessControl.FileSystemAccessRule]::new($sid, 'FullControl', 'Allow')
        $a.AddAccessRule($rule)
        Set-Acl -LiteralPath $p -AclObject $a
      }
      $a = Get-Acl -LiteralPath $p
      if ($a.GetOwner([Security.Principal.SecurityIdentifier]).Value -ne $sid.Value) { exit 1 }
      foreach ($r in $a.GetAccessRules($true, $true, [Security.Principal.SecurityIdentifier])) {
        if ($r.AccessControlType -eq 'Allow' -and $r.IdentityReference.Value -ne $sid.Value) { exit 1 }
      }
    "#;
    let powershell = std::path::PathBuf::from(std::env::var_os("SystemRoot").ok_or_else(denied)?)
        .join("System32/WindowsPowerShell/v1.0/powershell.exe");
    let status = std::process::Command::new(powershell)
        .args(["-NoProfile", "-NonInteractive", "-Command", script])
        .env("DF_DISCOVERY_PATH", path)
        .env("DF_SET_ACL", if set { "1" } else { "0" })
        .creation_flags(0x0800_0000)
        .status()?;
    if status.success() {
        Ok(())
    } else {
        Err(denied())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(unix)]
    use std::os::unix::fs::{symlink, PermissionsExt};
    #[test]
    fn private_discovery_roundtrip() {
        use std::io::{Read, Write};
        let root = std::env::temp_dir().join(format!("df-private-{}", uuid::Uuid::new_v4()));
        prepare_directory(&root).unwrap();
        let path = root.join("live.json");
        let mut file = open_private(&path, true).unwrap();
        file.write_all(b"private token").unwrap();
        drop(file);
        let mut token = String::new();
        open_private(&path, false)
            .unwrap()
            .read_to_string(&mut token)
            .unwrap();
        assert_eq!(token, "private token");
        fs::remove_dir_all(root).unwrap();
    }

    #[cfg(windows)]
    #[test]
    fn rejects_windows_discovery_with_a_public_acl() {
        let root = std::env::temp_dir().join(format!("df-acl-{}", uuid::Uuid::new_v4()));
        prepare_directory(&root).unwrap();
        let path = root.join("live.json");
        drop(open_private(&path, true).unwrap());
        assert!(std::process::Command::new("icacls.exe")
            .arg(&path)
            .args(["/grant", "*S-1-1-0:(R)"])
            .status()
            .unwrap()
            .success());
        assert!(open_private(&path, false).is_err());
        fs::remove_dir_all(root).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn rejects_public_directories_files_and_symlinks() {
        let root = std::env::temp_dir().join(format!("df-discovery-{}", uuid::Uuid::new_v4()));
        prepare_directory(&root).unwrap();
        let path = root.join("live.json");
        let file = open_private(&path, true).unwrap();
        assert_eq!(file.metadata().unwrap().permissions().mode() & 0o777, 0o600);
        assert!(open_private(&path, true).is_err());
        fs::set_permissions(&path, fs::Permissions::from_mode(0o644)).unwrap();
        assert!(open_private(&path, false).is_err());
        fs::remove_file(&path).unwrap();
        symlink(root.join("victim"), &path).unwrap();
        assert!(open_private(&path, true).is_err());
        assert!(open_private(&path, false).is_err());
        fs::set_permissions(&root, fs::Permissions::from_mode(0o755)).unwrap();
        assert!(prepare_directory(&root).is_err());
        fs::remove_dir_all(root).unwrap();
    }
}
