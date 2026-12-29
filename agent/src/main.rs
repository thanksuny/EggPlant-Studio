use serde::{Deserialize, Serialize};
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::thread::sleep;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

#[cfg(windows)]
use std::os::windows::process::CommandExt;

const DETACHED_PROCESS: u32 = 0x00000008;
const CREATE_NEW_PROCESS_GROUP: u32 = 0x00000200;
const CREATE_NO_WINDOW: u32 = 0x08000000;
const STILL_ACTIVE: u32 = 259;

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Job {
    project: PathBuf,
    python: PathBuf,
    work: PathBuf,
    #[serde(default)]
    pretrain: Option<PathBuf>,
    #[serde(default)]
    sft: Option<PathBuf>,
    #[serde(default)]
    documents: Option<PathBuf>,
    #[serde(default)]
    threads: u32,
    #[serde(default = "default_resource_level")]
    resource_level: u32,
    #[serde(default = "default_device")]
    device: String,
    #[serde(default)]
    batch_size: Option<u32>,
    #[serde(default)]
    qat: bool,
}

fn default_resource_level() -> u32 { 50 }
fn default_device() -> String { "auto".into() }

#[derive(Serialize, Deserialize)]
struct Status {
    state: String,
    agent_pid: u32,
    pipeline_pid: Option<u32>,
    updated_at: u64,
    message: String,
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs()
}

fn atomic_json<T: Serialize>(path: &Path, value: &T) -> Result<(), String> {
    let temporary = path.with_extension("tmp");
    {
        let mut file = File::create(&temporary).map_err(|e| e.to_string())?;
        serde_json::to_writer_pretty(&mut file, value).map_err(|e| e.to_string())?;
        file.flush().map_err(|e| e.to_string())?;
        file.sync_all().map_err(|e| e.to_string())?;
    }
    if path.exists() {
        fs::remove_file(path).map_err(|e| e.to_string())?;
    }
    fs::rename(temporary, path).map_err(|e| e.to_string())
}

fn write_status(work: &Path, state: &str, pipeline_pid: Option<u32>, message: &str) {
    let status = Status {
        state: state.to_string(),
        agent_pid: std::process::id(),
        pipeline_pid,
        updated_at: now(),
        message: message.to_string(),
    };
    let _ = atomic_json(&work.join("status.json"), &status);
}

fn log(work: &Path, message: &str) {
    if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(work.join("agent.log")) {
        let _ = writeln!(file, "{} {}", now(), message);
    }
}

fn pipeline_complete(work: &Path) -> bool {
    fs::read_to_string(work.join("pipeline.json"))
        .ok()
        .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok())
        .and_then(|value| value.get("status").and_then(|v| v.as_str()).map(|s| s == "complete"))
        .unwrap_or(false)
}

#[cfg(windows)]
fn pid_alive(pid: u32) -> bool {
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Threading::{GetExitCodeProcess, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION};
    unsafe {
        let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if handle.is_null() {
            return false;
        }
        let mut code = 0u32;
        let result = GetExitCodeProcess(handle, &mut code);
        CloseHandle(handle);
        result != 0 && code == STILL_ACTIVE
    }
}

#[cfg(not(windows))]
fn pid_alive(_pid: u32) -> bool {
    false
}

fn remembered_pipeline(work: &Path) -> Option<u32> {
    let text = fs::read_to_string(work.join("pipeline.pid")).ok()?;
    let pid = text.trim().parse().ok()?;
    pid_alive(pid).then_some(pid)
}

fn spawn_pipeline(job: &Job) -> Result<Child, String> {
    let log = OpenOptions::new().create(true).append(true).open(job.work.join("pipeline.log")).map_err(|e| e.to_string())?;
    let error = log.try_clone().map_err(|e| e.to_string())?;
    let mut command = Command::new(&job.python);
    command
        .arg("-m").arg("runtime.pipeline")
        .arg("--work_dir").arg(&job.work)
        .arg("--epochs").arg("1")
        .arg("--resource_level").arg(job.resource_level.to_string())
        .arg("--device").arg(&job.device)
        .arg("--stop_file").arg(job.work.join("training.stop"))
        .env("PYTHONUTF8", "1")
        .env("PYTHONUNBUFFERED", "1")
        .current_dir(&job.project)
        .stdout(Stdio::from(log))
        .stderr(Stdio::from(error));
    if let Some(batch_size) = job.batch_size {
        command.arg("--batch_size").arg(batch_size.to_string());
    }
    if job.threads > 0 {
        command.arg("--num_threads").arg(job.threads.to_string());
    }
    if let Some(path) = &job.pretrain {
        command.arg("--pretrain_jsonl").arg(path);
    }
    if let Some(path) = &job.sft {
        command.arg("--sft_jsonl").arg(path);
    }
    if let Some(path) = &job.documents {
        command.arg("--documents").arg(path);
    }
    if job.qat {
        command.arg("--qat");
    }
    #[cfg(windows)]
    command.creation_flags(CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW);
    let child = command.spawn().map_err(|e| e.to_string())?;
    fs::write(job.work.join("pipeline.pid"), child.id().to_string()).map_err(|e| e.to_string())?;
    Ok(child)
}

fn run(job: Job) -> Result<(), String> {
    fs::create_dir_all(&job.work).map_err(|e| e.to_string())?;
    let stop = job.work.join("agent.stop");
    let training_stop = job.work.join("training.stop");
    if stop.exists() {
        let _ = fs::remove_file(&stop);
    }
    if training_stop.exists() {
        let _ = fs::remove_file(&training_stop);
    }
    write_status(&job.work, "running", None, "Agent started");
    let mut child: Option<Child> = None;
    let mut external_pid = remembered_pipeline(&job.work);
    loop {
        if stop.exists() {
            if !training_stop.exists() {
                let _ = fs::write(&training_stop, "stop");
            }
            if let Some(mut process) = child.take() {
                let _ = process.wait();
            } else if let Some(pid) = external_pid {
                let deadline = std::time::Instant::now() + Duration::from_secs(120);
                while pid_alive(pid) && std::time::Instant::now() < deadline {
                    sleep(Duration::from_millis(500));
                }
            }
            write_status(&job.work, "stopped", external_pid, "Stopped with a committed checkpoint");
            let _ = fs::remove_file(&stop);
            return Ok(());
        }
        if pipeline_complete(&job.work) {
            write_status(&job.work, "complete", None, "Model is ready");
            return Ok(());
        }
        if child.is_none() && external_pid.is_none() {
            match spawn_pipeline(&job) {
                Ok(process) => {
                    let pid = process.id();
                    log(&job.work, &format!("Pipeline started: {pid}"));
                    child = Some(process);
                    write_status(&job.work, "running", Some(pid), "Training is running");
                }
                Err(error) => {
                    log(&job.work, &format!("Pipeline start failed: {error}"));
                    write_status(&job.work, "error", None, &error);
                    sleep(Duration::from_secs(5));
                }
            }
        }
        if let Some(process) = child.as_mut() {
            match process.try_wait() {
                Ok(Some(status)) => {
                    let pid = process.id();
                    log(&job.work, &format!("Pipeline exited: {pid}, {status}"));
                    child = None;
                    if !pipeline_complete(&job.work) && !stop.exists() {
                        write_status(&job.work, "recovering", None, "Restarting from the latest checkpoint");
                        sleep(Duration::from_secs(3));
                    }
                }
                Ok(None) => write_status(&job.work, "running", Some(process.id()), "Training is running"),
                Err(error) => {
                    child = None;
                    log(&job.work, &format!("Pipeline wait failed: {error}"));
                }
            }
        } else if let Some(pid) = external_pid {
            if pid_alive(pid) {
                write_status(&job.work, "running", Some(pid), "Monitoring the existing pipeline");
            } else {
                external_pid = None;
            }
        }
        sleep(Duration::from_secs(2));
    }
}

fn read_job(path: &Path) -> Result<Job, String> {
    serde_json::from_str(&fs::read_to_string(path).map_err(|e| e.to_string())?).map_err(|e| e.to_string())
}

fn start(job_path: &Path) -> Result<(), String> {
    let job = read_job(job_path)?;
    fs::create_dir_all(&job.work).map_err(|e| e.to_string())?;
    if let Ok(text) = fs::read_to_string(job.work.join("status.json")) {
        if let Ok(status) = serde_json::from_str::<Status>(&text) {
            if (status.state == "running" || status.state == "recovering") && now().saturating_sub(status.updated_at) < 30 && pid_alive(status.agent_pid) {
                println!("Agent already running: {}", status.agent_pid);
                return Ok(());
            }
        }
    }
    let current = std::env::current_exe().map_err(|e| e.to_string())?;
    let output = OpenOptions::new().create(true).append(true).open(job.work.join("service.log")).map_err(|e| e.to_string())?;
    let error = output.try_clone().map_err(|e| e.to_string())?;
    let mut command = Command::new(current);
    command.arg("run").arg("--job").arg(job_path).stdout(Stdio::from(output)).stderr(Stdio::from(error));
    #[cfg(windows)]
    command.creation_flags(DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW);
    let child = command.spawn().map_err(|e| e.to_string())?;
    println!("Agent started: {}", child.id());
    Ok(())
}

fn value(args: &[String], name: &str) -> Option<String> {
    args.windows(2).find(|pair| pair[0] == name).map(|pair| pair[1].clone())
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("recover-all") => {
            let root = PathBuf::from(value(&args, "--root").ok_or("--root is required")?);
            if let Ok(entries) = fs::read_dir(root) {
                for entry in entries.flatten() {
                    let job = entry.path().join("job.json");
                    if job.exists() && !pipeline_complete(&entry.path()) {
                        let state = fs::read_to_string(entry.path().join("status.json")).unwrap_or_default();
                        if !state.contains("\"stopped\"") {
                            let _ = start(&job);
                        }
                    }
                }
            }
            Ok(())
        }
        Some("run") => {
            let job = value(&args, "--job").ok_or("--job is required")?;
            run(read_job(Path::new(&job))?)
        }
        Some("start") => {
            let job = value(&args, "--job").ok_or("--job is required")?;
            start(Path::new(&job))
        }
        Some("status") => {
            let work = value(&args, "--work").ok_or("--work is required")?;
            let text = fs::read_to_string(Path::new(&work).join("status.json")).unwrap_or_else(|_| "{}".into());
            println!("{text}");
            Ok(())
        }
        Some("stop") => {
            let work = PathBuf::from(value(&args, "--work").ok_or("--work is required")?);
            fs::write(work.join("agent.stop"), "stop").map_err(|e| e.to_string())?;
            println!("Stop requested");
            Ok(())
        }
        _ => Err("Usage: eggplant-agent start|run --job job.json | status|stop --work directory | recover-all --root projects".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_job_uses_automatic_resources() {
        let job: Job = serde_json::from_str(r#"{
            "project": "project",
            "python": "python",
            "work": "work",
            "threads": 0
        }"#).unwrap();
        assert_eq!(job.resource_level, 50);
        assert_eq!(job.device, "auto");
        assert_eq!(job.threads, 0);
        assert!(job.batch_size.is_none());
    }
}
