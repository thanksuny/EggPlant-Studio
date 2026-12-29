#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use serde::Deserialize;
use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Deserialize)]
struct StartRequest {
    project: PathBuf,
    python: PathBuf,
    agent: PathBuf,
    work: PathBuf,
    shared: PathBuf,
    pretrain: Option<PathBuf>,
    sft: Option<PathBuf>,
    #[serde(default)]
    documents: Vec<PathBuf>,
    #[serde(default)]
    threads: u32,
    #[serde(default = "default_resource_level", rename = "resourceLevel")]
    resource_level: u32,
    #[serde(default = "default_device")]
    device: String,
    qat: bool,
}

fn default_resource_level() -> u32 { 50 }
fn default_device() -> String { "auto".into() }

#[derive(Deserialize)]
struct ChatRequest {
    project: PathBuf,
    python: PathBuf,
    work: PathBuf,
    prompt: String,
}

#[tauri::command]
fn defaults() -> Value {
    let base = std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir)
        .join("EggPlant");
    let work = base.join("projects").join("default");
    let shared = base.join("shared");
    let install = std::env::current_exe().ok().and_then(|path| path.parent().map(Path::to_path_buf)).unwrap_or_default();
    let project = std::env::var("EGGPLANT_PROJECT").unwrap_or_else(|_| install.to_string_lossy().to_string());
    let agent = std::env::var("EGGPLANT_AGENT").unwrap_or_else(|_| install.join("eggplant-agent.exe").to_string_lossy().to_string());
    let python = std::env::var("EGGPLANT_PYTHON").unwrap_or_else(|_| shared.join("venv").join("Scripts").join("python.exe").to_string_lossy().to_string());
    json!({
        "project": project,
        "python": python,
        "agent": agent,
        "work": work,
        "shared": shared,
        "resource_level": 50,
        "device": "auto",
    })
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct PlanRequest {
    project: PathBuf,
    python: PathBuf,
    #[serde(default = "default_resource_level")]
    resource_level: u32,
    #[serde(default)]
    qat: bool,
    #[serde(default = "default_pipeline")]
    pipeline: String,
    #[serde(default = "default_device")]
    device: String,
    #[serde(default)]
    threads: u32,
}

fn default_pipeline() -> String { "standard".into() }

#[tauri::command]
fn training_plan(request: PlanRequest) -> Result<Value, String> {
    let mut command = Command::new(request.python);
    command
        .arg("-m").arg("runtime.hardware")
        .arg("--resource_level").arg(request.resource_level.to_string())
        .arg("--pipeline").arg(request.pipeline)
        .arg("--device").arg(request.device)
        .env("PYTHONUTF8", "1")
        .current_dir(request.project);
    if request.threads > 0 {
        command.arg("--num_threads").arg(request.threads.to_string());
    }
    if request.qat {
        command.arg("--qat");
    }
    let output = command.output().map_err(|e| e.to_string())?;
    if output.status.success() {
        serde_json::from_str(&String::from_utf8_lossy(&output.stdout)).map_err(|e| e.to_string())
    } else {
        Err(String::from_utf8_lossy(&output.stderr).to_string())
    }
}

#[tauri::command]
fn classify_corpus(path: PathBuf) -> Result<String, String> {
    if path.is_dir() {
        return Ok("document".into());
    }
    if let Some(extension) = path.extension().and_then(|value| value.to_str()) {
        if matches!(extension.to_ascii_lowercase().as_str(), "txt" | "md" | "csv" | "docx" | "pdf") {
            return Ok("document".into());
        }
    }
    let file = fs::File::open(path).map_err(|e| e.to_string())?;
    for line in BufReader::new(file).lines() {
        let line = line.map_err(|e| e.to_string())?;
        if line.trim().is_empty() {
            continue;
        }
        let value: Value = serde_json::from_str(&line).map_err(|e| e.to_string())?;
        if value.get("conversations").is_some() {
            return Ok("sft".into());
        }
        if value.get("text").is_some() {
            return Ok("pretrain".into());
        }
        return Err("The first record needs a text or conversations field".into());
    }
    Err("The corpus is empty".into())
}

#[tauri::command]
fn start_training(request: StartRequest) -> Result<String, String> {
    fs::create_dir_all(&request.work).map_err(|e| e.to_string())?;
    let python = if request.python.exists() {
        request.python.clone()
    } else {
        let script = request.project.join("runtime").join("bootstrap.ps1");
        let output = Command::new("powershell.exe")
            .arg("-NoProfile").arg("-ExecutionPolicy").arg("Bypass")
            .arg("-File").arg(script)
            .arg("-Root").arg(&request.project)
            .arg("-Shared").arg(&request.shared)
            .output().map_err(|e| e.to_string())?;
        if !output.status.success() {
            return Err(String::from_utf8_lossy(&output.stderr).to_string());
        }
        request.shared.join("venv").join("Scripts").join("python.exe")
    };
    let documents = if request.documents.is_empty() {
        None
    } else if request.documents.len() == 1 && request.documents[0].is_dir() {
        Some(request.documents[0].clone())
    } else {
        let uploads = request.work.join("uploads");
        fs::create_dir_all(&uploads).map_err(|e| e.to_string())?;
        for (index, source) in request.documents.iter().enumerate() {
            let name = source.file_name().ok_or("Invalid document path")?;
            let destination = uploads.join(format!("{index}-{}", name.to_string_lossy()));
            if !destination.exists() && fs::hard_link(source, &destination).is_err() {
                fs::copy(source, &destination).map_err(|e| e.to_string())?;
            }
        }
        Some(uploads)
    };
    let job = json!({
        "project": request.project,
        "python": python,
        "work": request.work,
        "pretrain": request.pretrain,
        "sft": request.sft,
        "documents": documents,
        "threads": request.threads,
        "resource_level": request.resource_level,
        "device": request.device,
        "qat": request.qat,
    });
    let job_path = request.work.join("job.json");
    fs::write(&job_path, serde_json::to_vec_pretty(&job).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let output = Command::new(&request.agent).arg("start").arg("--job").arg(job_path).output().map_err(|e| e.to_string())?;
    if output.status.success() {
        if let Some(projects) = request.work.parent() {
            let recovery = format!("\"{}\" recover-all --root \"{}\"", request.agent.display(), projects.display());
            let _ = Command::new("reg.exe")
                .arg("ADD").arg(r"HKCU\Software\Microsoft\Windows\CurrentVersion\Run")
                .arg("/V").arg("EggPlantStudioRecovery")
                .arg("/T").arg("REG_SZ").arg("/D").arg(recovery).arg("/F")
                .output();
        }
        Ok(String::from_utf8_lossy(&output.stdout).to_string())
    } else {
        Err(String::from_utf8_lossy(&output.stderr).to_string())
    }
}

#[tauri::command]
fn training_status(work: PathBuf) -> Result<String, String> {
    let mut status = fs::read_to_string(work.join("status.json"))
        .ok()
        .and_then(|text| serde_json::from_str::<Value>(&text).ok())
        .unwrap_or_else(|| json!({"state": "idle", "message": "Waiting to start"}));
    if let Ok(text) = fs::read_to_string(work.join("progress.json")) {
        if let Ok(progress) = serde_json::from_str::<Value>(&text) {
            status["progress"] = progress;
        }
    }
    if let Ok(text) = fs::read_to_string(work.join("resource_plan.json")) {
        if let Ok(plan) = serde_json::from_str::<Value>(&text) {
            status["resource_plan"] = plan;
        }
    }
    Ok(status.to_string())
}

#[tauri::command]
fn stop_training(agent: PathBuf, work: PathBuf) -> Result<String, String> {
    let output = Command::new(agent).arg("stop").arg("--work").arg(work).output().map_err(|e| e.to_string())?;
    if output.status.success() {
        Ok("Stop requested".into())
    } else {
        Err(String::from_utf8_lossy(&output.stderr).to_string())
    }
}

fn run_chat(request: ChatRequest) -> Result<String, String> {
    let state: Value = serde_json::from_str(&fs::read_to_string(request.work.join("pipeline.json")).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let (module, artifact) = if let Some(path) = state.get("packed_artifact").and_then(Value::as_str) {
        ("runtime.inference_packed", path)
    } else {
        ("runtime.inference", state.get("artifact").and_then(Value::as_str).ok_or("Model is not ready")?)
    };
    let output = Command::new(request.python)
        .arg("-m").arg(module)
        .arg("--model").arg(artifact)
        .arg("--prompt").arg(request.prompt)
        .arg("--max_new_tokens").arg("64")
        .env("PYTHONUTF8", "1")
        .current_dir(request.project)
        .output()
        .map_err(|e| e.to_string())?;
    if output.status.success() {
        Ok(String::from_utf8_lossy(&output.stdout).trim().to_string())
    } else {
        Err(String::from_utf8_lossy(&output.stderr).to_string())
    }
}

#[tauri::command]
async fn chat(request: ChatRequest) -> Result<String, String> {
    tauri::async_runtime::spawn_blocking(|| run_chat(request)).await.map_err(|e| e.to_string())?
}

fn main() {
    tauri::Builder::default()
        .invoke_handler(tauri::generate_handler![defaults, training_plan, classify_corpus, start_training, training_status, stop_training, chat])
        .run(tauri::generate_context!())
        .expect("error while running EggPlant");
}
