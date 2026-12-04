//! Updater transport: fixed HTTPS authorities, bounded bodies, and no ambient curl config.
use crate::{DesktopDiagnostic, TempUpdateDir};
use std::{
    fs,
    io::{self, Read, Seek, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::{Duration, Instant},
};

pub(super) const MAX_METADATA_BYTES: u64 = 1024 * 1024;
pub(super) const MAX_SIGNATURE_BYTES: u64 = 16 * 1024;
pub(super) const MAX_INSTALLER_BYTES: u64 = 1024 * 1024 * 1024;
const MAX_HEADER_BYTES: u64 = 64 * 1024;

fn invalid() -> DesktopDiagnostic {
    DesktopDiagnostic::new("DF632")
}

fn allowed_url(raw: &str) -> Result<tauri::Url, DesktopDiagnostic> {
    let url = tauri::Url::parse(raw).map_err(|_| invalid())?;
    if url.scheme() != "https"
        || !url.username().is_empty()
        || url.password().is_some()
        || url.port_or_known_default() != Some(443)
        || url.fragment().is_some()
        || !match url.host_str() {
            Some("api.github.com") => {
                url.path() == "/repos/rikkurea-boop/DataForge/releases/latest"
            }
            Some("github.com") => url
                .path()
                .starts_with("/rikkurea-boop/DataForge/releases/download/"),
            Some("release-assets.githubusercontent.com" | "objects.githubusercontent.com") => {
                url.path().starts_with("/github-production-release-asset/")
                    || url
                        .path()
                        .starts_with("/github-production-release-asset-2e65be/")
            }
            _ => false,
        }
    {
        return Err(invalid());
    }
    Ok(url)
}

fn curl_path() -> Result<PathBuf, DesktopDiagnostic> {
    #[cfg(windows)]
    {
        Ok(
            PathBuf::from(std::env::var_os("SystemRoot").ok_or_else(invalid)?)
                .join("System32/curl.exe"),
        )
    }
    #[cfg(not(windows))]
    {
        Ok(PathBuf::from("/usr/bin/curl"))
    }
}

fn curl_command(
    url: &tauri::Url,
    headers: &Path,
    remaining: Duration,
) -> Result<Command, DesktopDiagnostic> {
    let mut command = Command::new(curl_path()?);
    command.env_clear();
    #[cfg(windows)]
    for key in ["SystemRoot", "WINDIR"] {
        if let Some(value) = std::env::var_os(key) {
            command.env(key, value);
        }
    }
    command
        .args([
            "-q",
            "--globoff",
            "--proto",
            "=https",
            "--proto-redir",
            "=https",
            "--tlsv1.2",
            "--fail",
            "--silent",
            "--suppress-connect-headers",
            "--max-time",
            &format!("{:.3}", remaining.as_secs_f64().max(0.001)),
            "--header",
            "Accept: application/vnd.github+json",
            "--header",
            "X-GitHub-Api-Version: 2022-11-28",
            "--user-agent",
            concat!("DataForge-Desktop/", env!("CARGO_PKG_VERSION")),
            "--dump-header",
        ])
        .arg(headers)
        .arg("--url")
        .arg(url.as_str())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    Ok(command)
}

fn redirect(headers: &[u8], current: &tauri::Url) -> Result<Option<tauri::Url>, DesktopDiagnostic> {
    let headers = std::str::from_utf8(headers).map_err(|_| invalid())?;
    let mut status = None;
    let mut location = None;
    for line in headers.lines() {
        if line.starts_with("HTTP/") {
            status = line
                .split_whitespace()
                .nth(1)
                .and_then(|s| s.parse::<u16>().ok());
            location = None;
        } else if let Some((key, value)) = line.split_once(':') {
            if key.eq_ignore_ascii_case("location") {
                if location.is_some() {
                    return Err(invalid());
                }
                location = Some(value.trim());
            }
        }
    }
    match status {
        Some(200..=299) => Ok(None),
        Some(301 | 302 | 303 | 307 | 308) => {
            let next = current
                .join(location.ok_or_else(invalid)?)
                .map_err(|_| invalid())?;
            allowed_url(next.as_str()).map(Some)
        }
        _ => Err(invalid()),
    }
}

fn copy_bounded(reader: impl Read, writer: &mut impl Write, max_bytes: u64) -> io::Result<()> {
    if io::copy(&mut reader.take(max_bytes + 1), writer)? > max_bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "update response exceeds size limit",
        ));
    }
    Ok(())
}

pub(super) fn download(
    url: &str,
    destination: &Path,
    max_bytes: u64,
    timeout: Duration,
) -> Result<(), DesktopDiagnostic> {
    let mut url = allowed_url(url)?;
    let scratch = TempUpdateDir::new()?;
    let headers = scratch.0.join("headers");
    drop(crate::discovery::open_private(&headers, true).map_err(|_| invalid())?);
    let mut output = crate::discovery::open_private(destination, true).map_err(|_| invalid())?;
    let deadline = Instant::now() + timeout;
    for _ in 0..=5 {
        let remaining = deadline
            .checked_duration_since(Instant::now())
            .ok_or_else(invalid)?;
        output
            .set_len(0)
            .and_then(|()| output.rewind())
            .map_err(|_| invalid())?;
        let mut child = curl_command(&url, &headers, remaining)?
            .spawn()
            .map_err(|_| invalid())?;
        let copied = copy_bounded(
            child.stdout.take().ok_or_else(invalid)?,
            &mut output,
            max_bytes,
        );
        if copied.is_err() {
            let _ = child.kill();
        }
        let status = child.wait().map_err(|_| invalid())?;
        if copied.is_err() || !status.success() || Instant::now() >= deadline {
            return Err(invalid());
        }
        let mut header_bytes = Vec::new();
        fs::File::open(&headers)
            .map_err(|_| invalid())?
            .take(MAX_HEADER_BYTES + 1)
            .read_to_end(&mut header_bytes)
            .map_err(|_| invalid())?;
        if header_bytes.len() as u64 > MAX_HEADER_BYTES {
            return Err(invalid());
        }
        match redirect(&header_bytes, &url)? {
            Some(next) => url = next,
            None => return output.sync_all().map_err(|_| invalid()),
        }
    }
    Err(invalid())
}

pub(super) fn metadata(url: &str, max_bytes: u64) -> Result<Vec<u8>, DesktopDiagnostic> {
    let scratch = TempUpdateDir::new()?;
    let path = scratch.0.join("metadata");
    download(url, &path, max_bytes, Duration::from_secs(30))?;
    fs::read(path).map_err(|_| invalid())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_fixed_https_release_authorities_are_allowed_at_every_hop() {
        let current = allowed_url(crate::GITHUB_RELEASE_API_URL).unwrap();
        let cdn = "https://release-assets.githubusercontent.com/github-production-release-asset/1/2?signature=test";
        assert!(allowed_url(cdn).is_ok());
        assert!(allowed_url("https://objects.githubusercontent.com/github-production-release-asset-2e65be/1/2?signature=test").is_ok());
        assert_eq!(
            redirect(
                format!("HTTP/2 302\r\nLocation: {cdn}\r\n\r\n").as_bytes(),
                &current
            )
            .unwrap(),
            Some(allowed_url(cdn).unwrap())
        );
        for url in [
            "http://github.com/rikkurea-boop/DataForge/releases/download/v1/file",
            "https://github.com.example.invalid/file",
            "https://127.0.0.1/file",
            "https://github.com:444/rikkurea-boop/DataForge/releases/download/v1/file",
            "https://user:password@github.com/rikkurea-boop/DataForge/releases/download/v1/file",
            "https://github.com/rikkurea-boop/DataForge/releases/download/../../other",
            "https://objects.githubusercontent.com/unrelated/file",
        ] {
            assert!(allowed_url(url).is_err(), "{url}");
            assert!(redirect(
                format!("HTTP/2 302\r\nLocation: {url}\r\n\r\n").as_bytes(),
                &current
            )
            .is_err());
        }
        assert!(redirect(
            b"HTTP/2 302\r\nLocation: /a\r\nLocation: /b\r\n\r\n",
            &current
        )
        .is_err());
        assert!(redirect(b"HTTP/2 302\r\n\r\n", &current).is_err());
        assert!(redirect(b"HTTP/2 404\r\n\r\n", &current).is_err());
        assert!(
            redirect(b"HTTP/1.1 100 Continue\r\n\r\nHTTP/2 200\r\n\r\n", &current)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn transport_ignores_ambient_config_and_limits_even_unknown_length_bodies() {
        let command = curl_command(
            &allowed_url(crate::GITHUB_RELEASE_API_URL).unwrap(),
            Path::new("headers"),
            Duration::from_secs(1),
        )
        .unwrap();
        let args: Vec<_> = command.get_args().map(|a| a.to_str().unwrap()).collect();
        assert_eq!(args[0], "-q");
        assert!(!args.contains(&"-L"));
        assert!(args.windows(2).any(|p| p == ["--proto", "=https"]));
        assert!(args.windows(2).any(|p| p == ["--proto-redir", "=https"]));
        let mut output = Vec::new();
        copy_bounded(&b"1234"[..], &mut output, 4).unwrap();
        assert_eq!(output, b"1234");
        output.clear();
        assert!(copy_bounded(&b"123456789"[..], &mut output, 4).is_err());
        assert_eq!(output.len(), 5);
    }
}
