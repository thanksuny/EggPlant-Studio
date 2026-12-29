const { invoke } = window.__TAURI__.core;
const { getCurrentWindow } = window.__TAURI__.window;
const corpus = { pretrain: null, sft: null, documents: [] };
const settings = {};
let modelReady = false;

function formatMib(value) {
  return value >= 1024 ? `${(value / 1024).toFixed(1)} GiB` : `${value} MiB`;
}

async function refreshTrainingPlan() {
  const level = Number(document.querySelector('#resource-level').value);
  document.querySelector('#resource-value').value = `${level}%`;
  try {
    const report = await invoke('training_plan', { request: {
      project: settings.project,
      python: settings.python,
      resourceLevel: level,
      qat: true,
      pipeline: 'standard',
      device: document.querySelector('#device').value,
      threads: Number(document.querySelector('#threads').value),
    }});
    const hardware = report.hardware;
    const plan = report.plan;
    document.querySelector('#hardware-summary').textContent = hardware.cuda_available
      ? `${hardware.cpu} · ${hardware.logical_threads} 线程 · ${formatMib(hardware.ram_mib)} 内存\n${hardware.gpu} · ${formatMib(hardware.vram_mib)} 显存`
      : `${hardware.cpu} · ${hardware.logical_threads} 线程 · ${formatMib(hardware.ram_mib)} 内存\n${hardware.gpu ? `${hardware.gpu} · CUDA 训练运行时不可用，训练使用 CPU` : '未检测到可用 CUDA GPU，训练将使用 CPU'}`;
    document.querySelector('#plan-summary').textContent = `${plan.device === 'cuda' ? 'CUDA GPU' : 'CPU'} · 微批次 ${plan.batch_size} · 梯度累积 ${plan.accumulation_steps} · ${plan.num_threads} 线程\n估算峰值 ${formatMib(plan.estimated_peak_mib)} / 预算 ${formatMib(plan.budget_mib)}`;
  } catch (error) {
    document.querySelector('#hardware-summary').textContent = String(error);
    document.querySelector('#plan-summary').textContent = '';
  }
}
document.querySelector('#resource-level').onchange = refreshTrainingPlan;
document.querySelector('#threads').onchange = refreshTrainingPlan;
document.querySelector('#device').onchange = refreshTrainingPlan;

function showPage(id) {
  document.querySelectorAll('.page').forEach(page => page.classList.toggle('hidden', page.id !== id));
  document.querySelectorAll('.nav').forEach(button => button.classList.toggle('active', button.dataset.page === id));
}
document.querySelectorAll('.nav').forEach(button => button.onclick = () => showPage(button.dataset.page));

function updateFiles() {
  const rows = [];
  if (corpus.pretrain) rows.push(`文本语料：${corpus.pretrain}`);
  if (corpus.sft) rows.push(`对话语料：${corpus.sft}`);
  if (corpus.documents.length) rows.push(`普通文档：${corpus.documents.length} 个`);
  document.querySelector('#files').textContent = rows.length ? rows.join('\n') : '尚未添加文件';
  document.querySelector('#start').disabled = !(corpus.documents.length || corpus.pretrain);
}

async function addPaths(paths) {
  for (const path of paths) {
    try {
      const kind = await invoke('classify_corpus', { path });
      if (kind === 'document') corpus.documents.push(path);
      else corpus[kind] = path;
    } catch (error) {
      document.querySelector('#files').textContent = String(error);
    }
  }
  updateFiles();
}

getCurrentWindow().onDragDropEvent(event => {
  if (event.payload.type === 'drop') addPaths(event.payload.paths);
});

document.querySelector('#start').onclick = async () => {
  try {
    await invoke('start_training', { request: {
      project: settings.project,
      python: settings.python,
      agent: settings.agent,
      work: settings.work,
      shared: settings.shared,
      pretrain: corpus.pretrain,
      sft: corpus.sft,
      documents: corpus.documents,
      threads: Number(document.querySelector('#threads').value),
      resourceLevel: Number(document.querySelector('#resource-level').value),
      device: document.querySelector('#device').value,
      qat: true,
    }});
    showPage('tasks');
  } catch (error) {
    document.querySelector('#files').textContent = String(error);
  }
};

async function refreshStatus() {
  if (!settings.work) return;
  try {
    const status = JSON.parse(await invoke('training_status', { work: settings.work }));
    const names = { idle: '尚未开始', running: '正在训练', recovering: '正在恢复', stopped: '已保存并停止', complete: '模型已就绪', error: '需要检查任务' };
    const progress = status.progress;
    const stageNames = { pretrain: '正在学习文本', sft: '正在练习问答', qat: '正在制作轻量模型', pack: '正在打包模型', complete: '模型已就绪' };
    if (progress && typeof progress.overall_percent === 'number') {
      const percent = Math.max(0, Math.min(100, progress.overall_percent));
      document.querySelector('#task-state').textContent = `${stageNames[progress.stage] || names[status.state]} ${percent.toFixed(1)}%`;
      document.querySelector('#task-message').textContent = progress.step
        ? `第 ${progress.step} / ${progress.steps_per_epoch} 步 · Loss ${Number(progress.loss).toFixed(4)}`
        : (status.message || '');
      document.querySelector('#task-progress').style.width = `${percent}%`;
    } else {
      document.querySelector('#task-state').textContent = names[status.state] || status.state;
      document.querySelector('#task-message').textContent = status.message || '';
      document.querySelector('#task-progress').style.width = status.state === 'complete' ? '100%' : '35%';
    }
    modelReady = status.state === 'complete';
    document.querySelector('#send').disabled = !modelReady;
  } catch (_) {}
}
setInterval(refreshStatus, 3000);

document.querySelector('#stop').onclick = () => invoke('stop_training', { agent: settings.agent, work: settings.work });
document.querySelector('#background').onclick = () => getCurrentWindow().hide();

document.querySelector('#chat-form').onsubmit = async event => {
  event.preventDefault();
  const input = document.querySelector('#prompt');
  const prompt = input.value.trim();
  if (!prompt || !modelReady) return;
  const messages = document.querySelector('#messages');
  const user = document.createElement('div');
  user.className = 'user';
  user.textContent = prompt;
  messages.appendChild(user);
  input.value = '';
  const answer = document.createElement('div');
  answer.className = 'assistant';
  answer.textContent = '正在思考…';
  messages.appendChild(answer);
  try {
    answer.textContent = await invoke('chat', { request: {
      project: settings.project, python: settings.python, work: settings.work, prompt,
    }});
  } catch (error) {
    answer.textContent = String(error);
  }
  messages.scrollTop = messages.scrollHeight;
};

async function initialize() {
  Object.assign(settings, await invoke('defaults'));
  document.querySelector('#device').value = settings.device || 'auto';
  document.querySelector('#resource-level').value = settings.resource_level || 50;
  for (const id of ['project', 'python', 'agent', 'work']) {
    const element = document.querySelector(`#${id}`);
    element.value = settings[id] || '';
    element.onchange = () => settings[id] = element.value;
  }
  await refreshStatus();
  await refreshTrainingPlan();
  if (!modelReady) showPage('data');
}
initialize();
