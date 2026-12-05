// @vitest-environment jsdom
// @vitest-environment-options {"url":"http://localhost:3000"}
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import App from './App';
import { ACTIVE_ML_JOB_STORAGE_KEY, type ActiveMlJob } from './mlJobStorage';
import type { MlJobStatus } from './api';

Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });

type PollReply = MlJobStatus | Error | { statusCode: number; body: unknown } |
  Promise<MlJobStatus | Error | { statusCode: number; body: unknown }>;

const roots: Root[] = [];

function memoryStorage(): Storage {
  const entries = new Map<string, string>();
  return {
    get length() { return entries.size; },
    clear: () => entries.clear(),
    getItem: key => entries.get(key) ?? null,
    key: index => [...entries.keys()][index] ?? null,
    removeItem: key => entries.delete(key),
    setItem: (key, value) => entries.set(key, String(value)),
  };
}

function jsonResponse(body: unknown, statusCode = 200): Response {
  return {
    ok: statusCode >= 200 && statusCode < 300,
    status: statusCode,
    statusText: statusCode === 404 ? 'Not Found' : 'OK',
    headers: { get: (name: string) => name.toLowerCase() === 'content-type' ? 'application/json' : null },
    json: async () => body,
    text: async () => JSON.stringify(body),
  } as Response;
}

function job(
  status: MlJobStatus['status'],
  stage: MlJobStatus['stage'],
  progress: number,
  message = stage.replace(/_/g, ' '),
  result: MlJobStatus['result'] = null,
  error: MlJobStatus['error'] = null,
): MlJobStatus {
  return { job_id: 'job-1', status, stage, progress, message, result, error };
}

function completedResult(): NonNullable<MlJobStatus['result']> {
  return {
    request_id: 'request-1',
    method: 'musicgen_ml',
    audio_url: '/download/generated.mp3',
    conditioning_midi_url: '/download/conditioning.mid',
    conditioning_audio_url: '/download/conditioning.mp3',
    metadata_url: '/download/metadata.json',
    metadata: {
      input_filename: 'song.mid',
      mode: 'ml',
      style: 'nds',
      checkpoint: 'best_model_nds.pt',
      checkpoint_loaded: true,
    },
  };
}

function installApi(replies: PollReply[]) {
  let pollCount = 0;
  let postCount = 0;
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (url.endsWith('/health')) {
      return jsonResponse({
        ml_available: true,
        ml_available_styles: ['snes', 'gba', 'nds', 'wii'],
        max_upload_bytes: 50 * 1024 * 1024,
      });
    }
    if (url.endsWith('/api/remaster_ml/jobs') && init?.method === 'POST') {
      postCount += 1;
      return jsonResponse({ job_id: 'job-1' }, 202);
    }
    if (url.includes('/api/remaster_ml/jobs/')) {
      const currentIndex = pollCount++;
      const reply = await replies[Math.min(currentIndex, replies.length - 1)];
      if (reply instanceof Error) throw reply;
      if ('statusCode' in reply) return jsonResponse(reply.body, reply.statusCode);
      return jsonResponse(reply);
    }
    throw new Error(`Unexpected request: ${url}`);
  });
  vi.stubGlobal('fetch', fetchMock);
  return {
    fetchMock,
    get pollCount() { return pollCount; },
    get postCount() { return postCount; },
  };
}

async function renderApp() {
  const container = document.createElement('div');
  document.body.append(container);
  const root = createRoot(container);
  roots.push(root);
  await act(async () => {
    root.render(<App />);
    await Promise.resolve();
    await Promise.resolve();
  });
  return { container, root };
}

async function flush() {
  await act(async () => {
    await Promise.resolve();
    await Promise.resolve();
    await Promise.resolve();
  });
}

async function clickButton(container: HTMLElement, label: string) {
  const button = [...container.querySelectorAll('button')]
    .find(candidate => candidate.textContent?.trim() === label);
  if (!button) throw new Error(`Button not found: ${label}`);
  await act(async () => {
    button.click();
    await Promise.resolve();
  });
  await flush();
}

async function selectMidi(container: HTMLElement) {
  const input = container.querySelector<HTMLInputElement>('input[type="file"]');
  if (!input) throw new Error('MIDI file input not found');
  Object.defineProperty(input, 'files', {
    configurable: true,
    value: [new File(['midi'], 'song.mid', { type: 'audio/midi' })],
  });
  await act(async () => {
    input.dispatchEvent(new Event('change', { bubbles: true }));
  });
}

async function startMlJob(container: HTMLElement) {
  await clickButton(container, 'ML (MusicGen)');
  await selectMidi(container);
  await clickButton(container, 'Remaster');
}

async function tickPoll() {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(1000);
  });
}

function progressValue(container: HTMLElement): number | undefined {
  const progress = container.querySelector<HTMLProgressElement>('progress[aria-label="ML job progress"]');
  return progress?.value;
}

function storeActiveJob(lastStatus?: MlJobStatus) {
  const activeJob: ActiveMlJob = {
    job_id: 'job-1',
    submitted_at: '2026-12-04T10:00:00.000Z',
    soundfont: 'nds',
    filename: 'song.mid',
    last_status: lastStatus,
  };
  window.sessionStorage.setItem(ACTIVE_ML_JOB_STORAGE_KEY, JSON.stringify(activeJob));
}

afterEach(async () => {
  for (const root of roots.splice(0)) {
    await act(async () => root.unmount());
  }
  vi.useRealTimers();
  vi.unstubAllGlobals();
  window.sessionStorage.clear();
  window.localStorage.clear();
  document.body.innerHTML = '';
});

beforeEach(() => {
  Object.defineProperty(window, 'sessionStorage', { configurable: true, value: memoryStorage() });
  Object.defineProperty(window, 'localStorage', { configurable: true, value: memoryStorage() });
});

describe('ML job status synchronization', () => {
  it('updates the visible label and progress for every backend ML stage', async () => {
    vi.useFakeTimers();
    const api = installApi([
      job('queued', 'queued', 0, 'Queued for generation'),
      job('running', 'remapping', 10, 'Remapping MIDI'),
      job('running', 'rendering_conditioning', 20, 'Rendering remapped audio'),
      job('running', 'decoding_conditioning', 22, 'Decoding remapped MP3'),
      {
        ...job('running', 'waiting_for_generation_lock', 25, 'Waiting for another ML job'),
        queue_position: 2,
        generation_lock_wait_seconds: 4.5,
        active_generation_job_id: 'older-job',
      },
      job('running', 'loading_model', 30, 'Loading MusicGen Melody'),
      job('running', 'conditioning', 40, 'Decoding remapped audio'),
      job('running', 'generating', 50, 'Generating full-length audio'),
      job('running', 'encoding', 85, 'Creating final MP3'),
      job('complete', 'complete', 100, 'Generation complete', completedResult()),
    ]);
    const { container } = await renderApp();
    await startMlJob(container);

    expect(progressValue(container)).toBe(0);
    expect(container.textContent).toContain('Queued for generation');
    expect(container.textContent).toContain('Last polled');
    const savedJob = JSON.parse(window.sessionStorage.getItem(ACTIVE_ML_JOB_STORAGE_KEY) ?? '{}') as ActiveMlJob;
    expect(savedJob).toMatchObject({
      job_id: 'job-1',
      soundfont: 'snes',
      filename: 'song.mid',
    });
    expect(savedJob.submitted_at).toBeTruthy();

    const stages = [
      [10, 'Remapping MIDI'],
      [20, 'Rendering remapped audio'],
      [22, 'Decoding remapped MP3'],
      [25, 'Waiting for another ML job'],
      [30, 'Loading MusicGen Melody'],
      [40, 'Decoding remapped audio'],
      [50, 'Generating full-length audio'],
      [85, 'Creating final MP3'],
    ] as const;
    for (const [progress, stage] of stages) {
      await tickPoll();
      expect(progressValue(container)).toBe(progress);
      expect(container.querySelector('.ml-job-status strong')?.textContent).toBe(stage);
      if (stage === 'Waiting for another ML job') {
        expect(container.textContent).toContain('Queue position: 2');
        expect(container.textContent).toContain('Lock wait: 4.5 seconds');
        expect(container.textContent).toContain('Active job: older-job');
      }
    }
    await tickPoll();

    expect(api.pollCount).toBe(10);
    expect(progressValue(container)).toBe(100);
    expect(container.querySelector('.panel--result .panel-status')?.textContent).toBe('Complete');
    expect(container.querySelector('audio')?.getAttribute('src')).toBe('http://localhost:8001/download/generated.mp3');
    expect(container.textContent).toContain('Download conditioning MIDI');
    expect(container.textContent).toContain('Download conditioning MP3');
    await clickButton(container, '▶ Provenance');
    expect(container.querySelector('a[download="metadata.json"]')).not.toBeNull();
    expect(container.querySelector<HTMLButtonElement>('.primary')?.disabled).toBe(false);
  });

  it('renders a completion returned by the first status request immediately', async () => {
    const api = installApi([job('complete', 'complete', 100, 'Generation complete', completedResult())]);
    const { container } = await renderApp();
    await startMlJob(container);

    expect(api.pollCount).toBe(1);
    expect(container.querySelector('audio')).not.toBeNull();
    expect(container.textContent).toContain('Checkpoint');
    expect(container.querySelector('.panel--result .panel-status')?.textContent).toBe('Complete');
    expect(container.querySelector<HTMLButtonElement>('.primary')?.disabled).toBe(false);
    expect(window.sessionStorage.getItem(ACTIVE_ML_JOB_STORAGE_KEY)).toBeNull();
  });

  it('keeps waiting through a long generation period and applies its eventual result', async () => {
    vi.useFakeTimers();
    const replies = [
      ...Array.from({ length: 12 }, (_, index) => job('running', 'generating', 50, `Generating pass ${index + 1}`)),
      job('complete', 'complete', 100, 'Generation complete', completedResult()),
    ];
    const api = installApi(replies);
    const { container } = await renderApp();
    await startMlJob(container);
    expect(progressValue(container)).toBe(50);

    await act(async () => {
      await vi.advanceTimersByTimeAsync(12000);
    });
    expect(api.pollCount).toBe(13);
    expect(container.querySelector('audio')).not.toBeNull();
    expect(progressValue(container)).toBe(100);
  });

  it('shows a long lock wait and retains its duration in provenance and logs after completion', async () => {
    vi.useFakeTimers();
    const result = completedResult();
    result.metadata = {
      ...result.metadata,
      generation_lock_wait_seconds: 180.25,
      timings_seconds: { generation_lock_wait: 180.25 },
    };
    result.logs = [{
      ts: '2026-12-04T10:00:00.000Z',
      level: 'info',
      step: 'queue',
      message: 'Generation lock acquired after 180.25 seconds',
    }];
    const api = installApi([
      {
        ...job('running', 'waiting_for_generation_lock', 25, 'Waiting for another ML job'),
        queue_position: 2,
        generation_lock_wait_seconds: 180,
        active_generation_job_id: 'older-job',
      },
      job('running', 'loading_model', 30, 'Loading MusicGen Melody'),
      job('complete', 'complete', 100, 'Generation complete', result),
    ]);
    const { container } = await renderApp();
    await startMlJob(container);

    expect(container.textContent).toContain('Lock wait: 180.0 seconds');
    expect(container.textContent).toContain('Active job: older-job');
    await tickPoll();
    expect(container.querySelector('.ml-job-status strong')?.textContent).toBe('Loading MusicGen Melody');
    await tickPoll();

    expect(api.pollCount).toBe(3);
    expect(container.querySelector('audio')).not.toBeNull();
    expect(container.textContent).toContain('Generation lock wait: 180.3 seconds');
    expect(container.textContent).toContain('Generation lock acquired after 180.25 seconds');
    await clickButton(container, '▶ Provenance');
    expect(container.querySelector('.provenance__meta')?.textContent).toContain('180.3 seconds');
  });

  it('retries temporary polling errors without resubmitting or resetting progress', async () => {
    vi.useFakeTimers();
    const api = installApi([
      job('running', 'loading_model', 30, 'Loading MusicGen model'),
      new TypeError('Failed to fetch'),
      job('running', 'generating', 50, 'Generating audio'),
      job('complete', 'complete', 100, 'Generation complete', completedResult()),
    ]);
    const { container } = await renderApp();
    await startMlJob(container);
    expect(progressValue(container)).toBe(30);

    await tickPoll();
    expect(progressValue(container)).toBe(30);
    expect(container.textContent).toContain('Status check failed; retrying');
    expect(container.querySelector('.ml-job-status strong')?.textContent).toBe('Loading MusicGen Melody');
    await tickPoll();
    expect(progressValue(container)).toBe(50);
    await tickPoll();

    expect(api.postCount).toBe(1);
    expect(container.querySelector('audio')).not.toBeNull();
  });

  it('preserves failed status and displays backend detail and debug information', async () => {
    installApi([job('failed', 'generating', 50, 'Generation failed', null, {
      detail: 'CUDA allocation failed',
      debug: 'out of memory on device 0',
    })]);
    const { container } = await renderApp();
    await startMlJob(container);

    expect(container.querySelector('.ml-job-status strong')?.textContent).toBe('Failed · Generating full-length audio');
    expect(container.textContent).toContain('CUDA allocation failed');
    expect(container.textContent).toContain('out of memory on device 0');
    expect(container.textContent).toContain('ML job failed: CUDA allocation failed');
    expect(container.querySelector<HTMLButtonElement>('.primary')?.disabled).toBe(false);
    expect(window.sessionStorage.getItem(ACTIVE_ML_JOB_STORAGE_KEY)).toBeNull();
  });

  it('clears an expired job and reports that its status record is no longer available', async () => {
    installApi([{ statusCode: 404, body: { detail: { detail: 'ML job not found or expired.' } } }]);
    const { container } = await renderApp();
    await startMlJob(container);

    expect(container.querySelector('.ml-job-status strong')?.textContent).toBe('Expired · Queued');
    expect(container.textContent).toContain('expired before the result was retrieved');
    expect(window.sessionStorage.getItem(ACTIVE_ML_JOB_STORAGE_KEY)).toBeNull();
  });

  it('recovers a stored job after reload and does not submit a duplicate', async () => {
    storeActiveJob(job('running', 'loading_model', 30, 'Loading MusicGen model'));
    const api = installApi([job('complete', 'complete', 100, 'Generation complete', completedResult())]);
    const { container } = await renderApp();

    await flush();
    expect(api.postCount).toBe(0);
    expect(api.pollCount).toBe(1);
    expect(container.textContent).toContain('File: song.mid');
    expect(container.querySelector('audio')).not.toBeNull();
    expect(window.sessionStorage.getItem(ACTIVE_ML_JOB_STORAGE_KEY)).toBeNull();
  });

  it('recovers after navigation aborts polling and prevents duplicate submission', async () => {
    vi.useFakeTimers();
    const api = installApi([
      job('running', 'loading_model', 30, 'Loading MusicGen model'),
      job('complete', 'complete', 100, 'Generation complete', completedResult()),
    ]);
    const first = await renderApp();
    await startMlJob(first.container);
    expect(window.sessionStorage.getItem(ACTIVE_ML_JOB_STORAGE_KEY)).not.toBeNull();

    await act(async () => first.root.unmount());
    roots.splice(roots.indexOf(first.root), 1);
    await flush();

    const recovered = await renderApp();
    await flush();
    expect(api.postCount).toBe(1);
    expect(api.pollCount).toBe(2);
    expect(recovered.container.querySelector('audio')).not.toBeNull();
    expect(window.sessionStorage.getItem(ACTIVE_ML_JOB_STORAGE_KEY)).toBeNull();
  });

  it('lets a manual refresh bypass the polling delay', async () => {
    vi.useFakeTimers();
    let resolveRefresh!: (value: MlJobStatus) => void;
    const pendingRefresh = new Promise<MlJobStatus>(resolve => { resolveRefresh = resolve; });
    const api = installApi([
      job('queued', 'validating', 0, 'Queued for generation'),
      pendingRefresh,
      job('complete', 'complete', 100, 'Generation complete', completedResult()),
    ]);
    const { container } = await renderApp();
    await startMlJob(container);
    expect(api.pollCount).toBe(1);

    await clickButton(container, 'Refresh status');
    expect(api.pollCount).toBe(2);
    expect(container.textContent).toContain('Refreshing job status...');
    resolveRefresh(job('running', 'loading_model', 30, 'Loading MusicGen model'));
    await flush();
    expect(progressValue(container)).toBe(30);
    await clickButton(container, 'Refresh status');
    expect(api.pollCount).toBe(3);
    expect(container.querySelector('audio')).not.toBeNull();
  });
});