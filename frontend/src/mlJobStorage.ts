import type { MlJobStatus } from './api';

export const ACTIVE_ML_JOB_STORAGE_KEY = 'midi-remaster-active-ml-job';

export interface ActiveMlJob {
  job_id: string;
  submitted_at: string;
  soundfont: string;
  filename: string;
  last_status?: MlJobStatus;
}

export function readActiveMlJob(): ActiveMlJob | null {
  try {
    const raw = window.sessionStorage.getItem(ACTIVE_ML_JOB_STORAGE_KEY);
    if (!raw) return null;
    const value = JSON.parse(raw) as Partial<ActiveMlJob>;
    if (
      typeof value.job_id !== 'string' ||
      typeof value.submitted_at !== 'string' ||
      typeof value.soundfont !== 'string' ||
      typeof value.filename !== 'string'
    ) return null;
    if (value.last_status?.job_id !== value.job_id) delete value.last_status;
    return value as ActiveMlJob;
  } catch {
    return null;
  }
}

export function saveActiveMlJob(job: ActiveMlJob): void {
  try {
    window.sessionStorage.setItem(ACTIVE_ML_JOB_STORAGE_KEY, JSON.stringify(job));
  } catch {
    // Session storage can be unavailable in restricted browser contexts.
  }
}

export function clearActiveMlJob(jobId: string): void {
  try {
    const active = readActiveMlJob();
    if (active?.job_id === jobId) {
      window.sessionStorage.removeItem(ACTIVE_ML_JOB_STORAGE_KEY);
    }
  } catch {
    // Session storage can be unavailable in restricted browser contexts.
  }
}