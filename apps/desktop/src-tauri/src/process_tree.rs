//! Retain Unix process identities even when descendants start a new session.
use std::{
    collections::BTreeMap,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    thread,
    time::Duration,
};

#[cfg(target_os = "linux")]
use std::fs;

type Identity = (i32, u64);

#[cfg(target_os = "macos")]
fn snapshot() -> Vec<(Identity, i32)> {
    let mut pids = vec![0i32; 1024];
    loop {
        let bytes = unsafe {
            libc::proc_listpids(
                1, /* PROC_ALL_PIDS */
                0,
                pids.as_mut_ptr().cast(),
                (pids.len() * 4) as i32,
            )
        };
        if bytes <= 0 {
            return Vec::new();
        }
        if (bytes as usize) < pids.len() * 4 {
            pids.truncate(bytes as usize / 4);
            break;
        }
        pids.resize(pids.len() * 2, 0);
    }
    pids.into_iter()
        .filter(|pid| *pid > 0)
        .filter_map(|pid| {
            let mut info: libc::proc_bsdinfo = unsafe { std::mem::zeroed() };
            let size = std::mem::size_of_val(&info) as i32;
            if unsafe {
                libc::proc_pidinfo(
                    pid,
                    libc::PROC_PIDTBSDINFO,
                    0,
                    (&mut info as *mut libc::proc_bsdinfo).cast(),
                    size,
                )
            } != size
            {
                return None;
            }
            Some((
                (
                    pid,
                    info.pbi_start_tvsec * 1_000_000 + info.pbi_start_tvusec,
                ),
                info.pbi_ppid as i32,
            ))
        })
        .collect()
}

#[cfg(target_os = "linux")]
fn snapshot() -> Vec<(Identity, i32)> {
    let Ok(entries) = fs::read_dir("/proc") else {
        return Vec::new();
    };
    entries
        .flatten()
        .filter_map(|entry| {
            let pid = entry.file_name().to_str()?.parse::<i32>().ok()?;
            let stat = fs::read_to_string(entry.path().join("stat")).ok()?;
            let fields: Vec<_> = stat
                .get(stat.rfind(')')? + 2..)?
                .split_whitespace()
                .collect();
            Some((
                (pid, fields.get(19)?.parse().ok()?),
                fields.get(1)?.parse().ok()?,
            ))
        })
        .collect()
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn snapshot() -> Vec<(Identity, i32)> {
    Vec::new()
}

fn collect(known: &mut BTreeMap<i32, u64>, processes: &[(Identity, i32)]) {
    loop {
        let mut added = false;
        for &((pid, birth), parent) in processes {
            if known.get(&pid) != Some(&birth)
                && processes
                    .iter()
                    .any(|((p, b), _)| *p == parent && known.get(p) == Some(b))
            {
                known.insert(pid, birth);
                added = true;
            }
        }
        if !added {
            break;
        }
    }
}

pub(super) struct ProcessTree {
    root: i32,
    known: Arc<Mutex<BTreeMap<i32, u64>>>,
    stop: Arc<AtomicBool>,
    monitor: Option<thread::JoinHandle<()>>,
}

impl ProcessTree {
    pub(super) fn new(pid: u32) -> std::io::Result<Self> {
        let processes = snapshot();
        let mut known = BTreeMap::new();
        if let Some(&((pid, birth), _)) = processes.iter().find(|((p, _), _)| *p == pid as i32) {
            known.insert(pid, birth);
        }
        collect(&mut known, &processes);
        let known = Arc::new(Mutex::new(known));
        let stop = Arc::new(AtomicBool::new(false));
        let retained = Arc::clone(&known);
        let stopping = Arc::clone(&stop);
        let monitor = thread::Builder::new()
            .name("dataforge-process-tree".into())
            .spawn(move || {
                while !stopping.load(Ordering::SeqCst) {
                    collect(
                        &mut retained.lock().unwrap_or_else(|e| e.into_inner()),
                        &snapshot(),
                    );
                    thread::sleep(Duration::from_millis(10));
                }
            })?;
        Ok(Self {
            root: pid as i32,
            known,
            stop,
            monitor: Some(monitor),
        })
    }

    pub(super) fn terminate(&mut self) {
        self.stop_monitor();
        let mut known = self.known.lock().unwrap_or_else(|e| e.into_inner());
        // Freeze all retained live identities before killing parents, preserving ancestry
        // while collecting children that were spawned since the last sample.
        let mut frozen = false;
        loop {
            let processes = snapshot();
            let previous = known.len();
            collect(&mut known, &processes);
            for &((pid, birth), _) in &processes {
                if known.get(&pid) == Some(&birth) {
                    unsafe {
                        libc::kill(pid, libc::SIGSTOP);
                    }
                }
            }
            if frozen && previous == known.len() {
                break;
            }
            frozen = true;
        }
        for ((pid, birth), _) in snapshot() {
            if known.get(&pid) == Some(&birth) {
                unsafe {
                    libc::kill(pid, libc::SIGKILL);
                    // Non-child descendants are reaped by their OS parent; never wait
                    // on unrelated children or block the desktop shutdown deadline.
                    if pid != self.root {
                        libc::waitpid(pid, std::ptr::null_mut(), libc::WNOHANG);
                    }
                }
            }
        }
    }

    fn stop_monitor(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(monitor) = self.monitor.take() {
            let _ = monitor.join();
        }
    }
}

impl Drop for ProcessTree {
    fn drop(&mut self) {
        self.stop_monitor();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collects_nested_sessions_and_does_not_follow_reused_parent_pid() {
        let mut known = BTreeMap::from([(10, 100)]);
        collect(
            &mut known,
            &[((10, 100), 1), ((20, 200), 10), ((30, 300), 20)],
        );
        assert_eq!(known, BTreeMap::from([(10, 100), (20, 200), (30, 300)]));
        // Retain a detached orphan without adopting an unrelated reused parent PID.
        collect(
            &mut known,
            &[((10, 999), 1), ((40, 400), 10), ((30, 300), 1)],
        );
        assert_eq!(known.get(&30), Some(&300));
        assert!(!known.contains_key(&40));
    }
}
