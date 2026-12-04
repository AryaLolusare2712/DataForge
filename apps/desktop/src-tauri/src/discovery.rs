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
        if meta.uid() != unsafe { libc::geteuid() } || meta.mode() & 0o077 != 0
            || (!directory && meta.nlink() != 1)
        {
            return Err(denied());
        }
    }
    #[cfg(target_os = "macos")]
    macos_acl::validate(path)?;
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
        #[cfg(target_os = "macos")]
        macos_acl::clear(&fs::File::open(path)?)?;
        #[cfg(windows)]
        windows_acl(path, true)?;
    }
    validate(path, true)
}

pub(crate) fn open_private(path: &Path, create: bool) -> io::Result<fs::File> {
    open_private_mode(path, create, create)
}

pub(crate) fn open_private_read_write(path: &Path) -> io::Result<fs::File> {
    open_private_mode(path, false, true)
}

fn open_private_mode(path: &Path, create: bool, write: bool) -> io::Result<fs::File> {
    validate(path.parent().ok_or_else(denied)?, true)?;
    let mut opts = fs::OpenOptions::new();
    opts.read(!create).write(write).create_new(create);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        // Open a reparse point itself; allow concurrent readers on read-only opens, deny sharing on writes.
        let share = if write { 0 } else { 0x0000_0001 };
        opts.custom_flags(0x0020_0000).share_mode(share);
    }
    if !create {
        validate(path, false)?;
    }
    let file = opts.open(path)?;
    #[cfg(target_os = "macos")]
    if create {
        macos_acl::clear(&file)?;
    }
    #[cfg(windows)]
    if create {
        windows_acl(path, true)?;
    }
    validate_open_file(path, &file)?;
    Ok(file)
}

pub(crate) fn validate_open_file(path: &Path, file: &fs::File) -> io::Result<()> {
    validate(path.parent().ok_or_else(denied)?, true)?;
    validate(path, false)?;
    let opened = file.metadata()?;
    if !opened.is_file() { return Err(denied()); }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let named = fs::symlink_metadata(path)?;
        if opened.dev() != named.dev() || opened.ino() != named.ino()
            || opened.uid() != unsafe { libc::geteuid() } || opened.mode() & 0o077 != 0
            || opened.nlink() != 1
        {
            return Err(denied());
        }
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::Storage::FileSystem::{GetFileInformationByHandle, BY_HANDLE_FILE_INFORMATION};
        let mut info: BY_HANDLE_FILE_INFORMATION = unsafe { std::mem::zeroed() };
        if opened.file_attributes() & 0x400 != 0
            || unsafe { GetFileInformationByHandle(file.as_raw_handle(), &mut info) } == 0
            || info.nNumberOfLinks != 1
        { return Err(denied()); }
    }
    Ok(())
}

#[cfg(target_os = "macos")]
mod macos_acl {
    use super::*;
    use std::{
        ffi::CString,
        os::{fd::AsRawFd, unix::ffi::OsStrExt},
    };
    type Acl = *mut libc::c_void;
    extern "C" {
        fn acl_get_file(path: *const libc::c_char, kind: libc::c_int) -> Acl;
        fn acl_init(count: libc::c_int) -> Acl;
        fn acl_free(object: Acl) -> libc::c_int;
        fn acl_get_entry(acl: Acl, id: libc::c_int, entry: *mut Acl) -> libc::c_int;
        fn acl_get_tag_type(entry: Acl, tag: *mut libc::c_int) -> libc::c_int;
        fn acl_get_qualifier(entry: Acl) -> Acl;
        fn acl_set_fd(fd: libc::c_int, acl: Acl) -> libc::c_int;
        fn mbr_uid_to_uuid(uid: libc::uid_t, uuid: *mut u8) -> libc::c_int;
    }
    struct OwnedAcl(Acl);
    impl Drop for OwnedAcl {
        fn drop(&mut self) {
            unsafe {
                acl_free(self.0);
            }
        }
    }
    pub(super) fn clear(file: &fs::File) -> io::Result<()> {
        let acl = OwnedAcl(unsafe { acl_init(0) });
        if acl.0.is_null() || unsafe { acl_set_fd(file.as_raw_fd(), acl.0) } != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }
    pub(super) fn validate(path: &Path) -> io::Result<()> {
        let cpath = CString::new(path.as_os_str().as_bytes()).map_err(|_| denied())?;
        let acl = OwnedAcl(unsafe { acl_get_file(cpath.as_ptr(), 0x100) }); // ACL_TYPE_EXTENDED
        if acl.0.is_null() {
            let error = io::Error::last_os_error();
            // Darwin also uses ENOENT for an existing object with no extended ACL.
            if error.raw_os_error() == Some(libc::ENOENT) && fs::symlink_metadata(path).is_ok() {
                return Ok(());
            }
            return Err(error);
        }
        let mut owner = [0u8; 16];
        if unsafe { mbr_uid_to_uuid(libc::geteuid(), owner.as_mut_ptr()) } != 0 {
            return Err(denied());
        }
        let mut entry = std::ptr::null_mut();
        let mut id = 0; // ACL_FIRST_ENTRY; subsequent entries use ACL_NEXT_ENTRY (-1).
        loop {
            if unsafe { acl_get_entry(acl.0, id, &mut entry) } != 0 {
                // Darwin signals end of entries with EINVAL, not a zero entry count.
                return if io::Error::last_os_error().raw_os_error() == Some(libc::EINVAL) {
                    Ok(())
                } else {
                    Err(io::Error::last_os_error())
                };
            }
            id = -1;
            let mut tag = 0;
            if unsafe { acl_get_tag_type(entry, &mut tag) } != 0 {
                return Err(denied());
            }
            if tag == 1 {
                // ACL_EXTENDED_ALLOW
                let who = OwnedAcl(unsafe { acl_get_qualifier(entry) });
                if who.0.is_null()
                    || unsafe { std::slice::from_raw_parts(who.0.cast::<u8>(), 16) } != owner
                {
                    return Err(denied());
                }
            }
        }
    }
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

    #[cfg(target_os = "macos")]
    #[test]
    fn rejects_macos_acl_grants_and_clears_inherited_acl_before_writing() {
        fn chmod(path: &Path, rule: &str) {
            assert!(std::process::Command::new("/bin/chmod")
                .args(["+a", rule])
                .arg(path)
                .status()
                .unwrap()
                .success());
        }
        let root = std::env::temp_dir().join(format!("df-acl-{}", uuid::Uuid::new_v4()));
        prepare_directory(&root).unwrap();
        let path = root.join("live.json");
        drop(open_private(&path, true).unwrap());
        chmod(&path, "everyone allow read");
        assert_eq!(
            validate(&path, false).unwrap_err().kind(),
            io::ErrorKind::PermissionDenied
        );
        assert!(open_private(&path, false).is_err());
        fs::remove_file(&path).unwrap();
        chmod(
            &root,
            "everyone allow read,search,file_inherit,directory_inherit",
        );
        assert!(prepare_directory(&root).is_err());
        assert!(open_private(&path, true).is_err());
        let private = root.join("private");
        prepare_directory(&private).unwrap();
        drop(open_private(&private.join("live.json"), true).unwrap());
        assert!(validate(&private, true).is_ok());
        // Exercise file creation beneath an inheritable owner-only ACL as well.
        macos_acl::clear(&fs::File::open(&root).unwrap()).unwrap();
        let user = std::env::var("USER").unwrap();
        chmod(
            &private,
            &format!("user:{user} allow read,write,file_inherit"),
        );
        drop(open_private(&private.join("other.json"), true).unwrap());
        assert!(validate(&private.join("other.json"), false).is_ok());
        fs::remove_dir_all(root).unwrap();
    }

    #[cfg(windows)]
    #[test]
    fn windows_private_handles_reject_hardlinks_and_block_replacement() {
        let root = std::env::temp_dir().join(format!("df-handle-{}", uuid::Uuid::new_v4()));
        prepare_directory(&root).unwrap();
        let path = root.join("private");
        drop(open_private(&path, true).unwrap());
        let alias = root.join("alias");
        fs::hard_link(&path, &alias).unwrap();
        assert!(open_private(&path, false).is_err());
        assert!(open_private_read_write(&alias).is_err());
        fs::remove_file(&alias).unwrap();
        let file = open_private_read_write(&path).unwrap();
        assert!(fs::rename(&path, &alias).is_err());
        drop(file);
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
