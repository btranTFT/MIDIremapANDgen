import React, { useEffect, useMemo, useState } from 'react';

import { head, type MlJobStatus } from './api';
import type { VisualizationPayload } from './SoundfontVisualizerPanel';
import type { SoundfontId } from './UploadPanel';

export interface ProvenanceMetadata {
  input_filename?: string;
  mode?: string;
  style?: string;
  source_style?: string | null;
  preserve_compatible_programs?: boolean;
  source_request_id?: string | null;
  applied_overrides?: Record<string, unknown>;
  timestamp?: string;
  tool_versions?: Record<string, string>;
  checkpoint?: string | null;
  fallback_to_base?: boolean;
  model_name?: string;
  checkpoint_loaded?: boolean;
  checkpoint_warning?: string | null;
  conditioning_duration_seconds?: number;
  generated_duration_seconds?: number;
  generation_strategy?: string;
  extend_stride?: number;
  generation_lock_wait_seconds?: number;
  timings_seconds?: Record<string, number>;
  edit_version?: number;
}

export interface RemasterResult {
  request_id: string;
  midi_url?: string;
  audio_url?: string;
  audio_url_alt?: string;
  audio_error?: string;
  soundfont?: string;
  prompt_soundfont?: string;
  conditioning_midi_url?: string;
  conditioning_audio_url?: string;
  method?: string;
  prompt_mode?: 'audio';
  conditioning_duration_seconds?: number;
  metadata_url?: string;
  metadata?: ProvenanceMetadata;
  visualization?: VisualizationPayload | null;
  visualization_error?: string | null;
  classifications?: {
    [channel: string]: {
      program: number;
      name: string;
    };
  };
}

export interface ResultPanelProps {
  error: import('./api').ErrorDisplay | null;
  result: RemasterResult | null;
  selectedSoundfont: SoundfontId;
  loading?: boolean;
  mlJob?: MlJobStatus | null;
  mlRefreshing?: boolean;
  mlRetrying?: boolean;
  activeMlFilename?: string;
  onRefreshStatus?: () => void;
  resolveUrl: (url?: string | null) => string | undefined;
  onPlaybackTimeChange?: (seconds: number) => void;
}

const ML_JOB_STAGE_LABELS: Record<MlJobStatus['stage'], string> = {
  validating: 'Validating upload',
  queued: 'Queued',
  remapping: 'Remapping MIDI',
  waiting_for_generation_lock: 'Waiting for another ML job',
  rendering_conditioning: 'Rendering remapped audio',
  decoding_conditioning: 'Decoding remapped MP3',
  loading_model: 'Loading MusicGen Melody',
  conditioning: 'Decoding remapped audio',
  generating: 'Generating full-length audio',
  encoding: 'Creating final MP3',
  complete: 'Complete',
};

function formatDuration(seconds: number): string {
  return `${seconds.toFixed(1)} seconds`;
}

const ClassificationsList = React.memo<{
  classifications: RemasterResult['classifications'];
}>(({ classifications }) => {
  const entries = useMemo(
    () => Object.entries(classifications || {}),
    [classifications],
  );
  return (
    <div className="result-section result-section--mapping">
      <div className="section-header">
        <h3>Channel mapping</h3>
      </div>
      <ul className="classifications">
        {entries.map(([ch, info]) => (
          <li key={ch}>
            <strong>Channel {ch}:</strong> {info.name} (Program{' '}
            {info.program})
          </li>
        ))}
      </ul>
    </div>
  );
});

ClassificationsList.displayName = 'ClassificationsList';

export function ResultPanel({
  error,
  result,
  selectedSoundfont,
  loading = false,
  mlJob,
  mlRefreshing = false,
  mlRetrying = false,
  activeMlFilename,
  onRefreshStatus,
  resolveUrl,
  onPlaybackTimeChange,
}: ResultPanelProps) {
  const [audioSourceIndex, setAudioSourceIndex] = useState<0 | 1>(0);
  const [audioUnavailable, setAudioUnavailable] = useState(false);
  const [midiUnavailable, setMidiUnavailable] = useState(false);
  const [provenanceOpen, setProvenanceOpen] = useState(false);

  const audioUrls = [
    result?.audio_url,
    result?.audio_url_alt,
  ].filter(Boolean) as string[];
  const hasAB = audioUrls.length >= 2;
  const activeAudioUrl = hasAB ? audioUrls[audioSourceIndex] : audioUrls[0];
  const resolvedAudio = activeAudioUrl ? resolveUrl(activeAudioUrl) : undefined;
  const resolvedMidi = result?.midi_url ? resolveUrl(result.midi_url) : undefined;
  const resultSoundfont = result?.soundfont ?? result?.prompt_soundfont ?? result?.metadata?.style;
  const isStale = Boolean(resultSoundfont && resultSoundfont.toLowerCase() !== selectedSoundfont);
  const isMlResult = result?.method === 'musicgen_ml' || result?.metadata?.mode === 'ml';
  const generationLockWait = result?.metadata?.generation_lock_wait_seconds ??
    result?.metadata?.timings_seconds?.generation_lock_wait;

  // Reset unavailable state when result changes
  useEffect(() => {
    if (!result) return;
    setAudioUnavailable(false);
    setMidiUnavailable(false);
  }, [result?.request_id, resolvedMidi]);

  // HEAD check for MIDI when we have a URL (detect expired/deleted)
  useEffect(() => {
    if (!resolvedMidi) return;
    let cancelled = false;
    const controller = new AbortController();
    head(resolvedMidi, { signal: controller.signal })
      .then(ok => {
        if (!cancelled && !ok) setMidiUnavailable(true);
      })
      .catch(() => {
        if (!cancelled) setMidiUnavailable(true);
      });
    return () => {
      cancelled = true;
      controller.abort();
    };
  }, [resolvedMidi]);

  // When switching A/B or new result, reset audio error state
  useEffect(() => {
    setAudioUnavailable(false);
  }, [resolvedAudio]);

  const handleAudioError = () => setAudioUnavailable(true);

  const canPlayAudio = Boolean(
    result?.audio_url && !result?.audio_error && resolvedAudio && !audioUnavailable,
  );
  const canDownloadMidi = Boolean(resolvedMidi && !midiUnavailable);
  const canDownloadAudio = canPlayAudio;

  const status = error
    ? 'error'
    : result
      ? 'complete'
      : loading
        ? 'processing'
        : 'idle';

  return (
    <section className="panel panel--result">
      <div className="panel-heading-row">
        <h2>Result</h2>
        <span
          className={`panel-status panel-status--${status}`}
          aria-live="polite"
        >
          {status === 'error'
            ? 'Error'
            : status === 'complete'
              ? 'Complete'
              : status === 'processing'
                ? 'Processing…'
                : 'Idle'}
        </span>
      </div>
      {mlJob && (
        <div className="result-section ml-job-status" role="status" aria-live="polite">
          <div className="ml-job-status__progress">
            <strong>
              {mlJob.status === 'queued'
                ? 'Queued'
                : mlJob.status === 'failed'
                  ? `Failed · ${ML_JOB_STAGE_LABELS[mlJob.current_stage ?? mlJob.stage]}`
                  : mlJob.status === 'expired'
                    ? `Expired · ${ML_JOB_STAGE_LABELS[mlJob.current_stage ?? mlJob.stage]}`
                    : ML_JOB_STAGE_LABELS[mlJob.current_stage ?? mlJob.stage]}
            </strong>
            <p>{mlJob.current_message ?? mlJob.message} ({Math.round(mlJob.progress)}%)</p>
            <progress value={mlJob.progress} max={100} aria-label="ML job progress" />
          </div>
          {mlJob.stage === 'waiting_for_generation_lock' && (
            <div className="ml-job-status__queue">
              {mlJob.queue_position != null && <span>Queue position: {mlJob.queue_position}</span>}
              {mlJob.generation_lock_wait_seconds != null && (
                <span>Lock wait: {formatDuration(mlJob.generation_lock_wait_seconds)}</span>
              )}
              <span>
                {mlJob.active_generation_job_id
                  ? `Active job: ${mlJob.active_generation_job_id}`
                  : 'Another ML generation is active'}
              </span>
            </div>
          )}
          {activeMlFilename && <p className="hint">File: {activeMlFilename}</p>}
          {mlJob.last_polled_at && (
            <time className="hint" dateTime={mlJob.last_polled_at}>
              Last polled {new Date(mlJob.last_polled_at).toLocaleTimeString()}
            </time>
          )}
          {(mlJob.status === 'queued' || mlJob.status === 'running') && (
            <div className="ml-job-status__actions">
              <span className="hint" aria-live="polite">
                {mlRetrying
                  ? 'Status check failed; retrying...'
                  : mlRefreshing
                    ? 'Refreshing job status...'
                    : 'Waiting for the next status check'}
              </span>
              <button type="button" onClick={onRefreshStatus}>
                Refresh status
              </button>
            </div>
          )}
        </div>
      )}
      {error && (
        <div className="error-block">
          <p className="error-block__headline">{error.headline}</p>
          <p className="error-block__next">{error.nextStep}</p>
          {mlJob && <p className="error-block__detail">{error.detail}</p>}
          <details className="error-block__details">
            <summary>Details</summary>
            <div className="error-block__body">
              <p className="error-block__detail">{error.detail}</p>
              {error.debug != null && error.debug !== '' && (
                <pre className="error-block__debug">{error.debug}</pre>
              )}
            </div>
          </details>
        </div>
      )}
      {result && (
        <>
          <div className="result-section result-section--play">
            <div className="section-header">
              <h3>Play & download</h3>
            </div>
            <p className="hint hint--downloads">
              {result.method === 'musicgen_ml' || result.metadata?.mode === 'ml'
                ? 'Generated audio'
                : 'Preview and save the remastered MIDI and rendered audio.'}
            </p>
            {result.audio_url && !result.audio_error && (
              <div className="result-audio-block">
                {hasAB && (
                  <div className="a-b-toggle" role="tablist" aria-label="Audio source">
                    <button
                      type="button"
                      role="tab"
                      aria-selected={audioSourceIndex === 0}
                      className={'a-b-toggle__btn' + (audioSourceIndex === 0 ? ' a-b-toggle__btn--active' : '')}
                      onClick={() => setAudioSourceIndex(0)}
                    >
                      A
                    </button>
                    <button
                      type="button"
                      role="tab"
                      aria-selected={audioSourceIndex === 1}
                      className={'a-b-toggle__btn' + (audioSourceIndex === 1 ? ' a-b-toggle__btn--active' : '')}
                      onClick={() => setAudioSourceIndex(1)}
                    >
                      B
                    </button>
                  </div>
                )}
                {audioUnavailable ? (
                  <p className="hint warning">Audio file expired or unavailable.</p>
                ) : (
                  <audio
                    className="result-audio"
                    controls
                    src={resolvedAudio}
                    onError={handleAudioError}
                    onTimeUpdate={event => onPlaybackTimeChange?.(event.currentTarget.currentTime)}
                    onEnded={() => onPlaybackTimeChange?.(0)}
                  >
                    Your browser does not support the audio element.
                  </audio>
                )}
              </div>
            )}
            <div className="downloads">
              {result.midi_url && (
                <>
                  {midiUnavailable ? (
                    <span className="button secondary secondary--disabled">
                      Download MIDI (unavailable)
                    </span>
                  ) : (
                    <a
                      href={resolvedMidi}
                      className="button secondary"
                      download
                      aria-disabled={!canDownloadMidi}
                      title="Save the remapped MIDI file (same notes, new instrument assignments)."
                    >
                      Download MIDI
                    </a>
                  )}
                </>
              )}
              {result.audio_url && !result.audio_error && (
                <>
                  {!canDownloadAudio ? (
                    <span className="button secondary secondary--disabled">
                      Download MP3 {audioUnavailable ? '(unavailable)' : ''}
                    </span>
                  ) : (
                    <a
                      href={resolvedAudio}
                      className="button secondary"
                      download
                      title="Save the rendered audio (MP3) of this remaster."
                    >
                      Download MP3
                    </a>
                  )}
                </>
              )}
            </div>
            {result.audio_error && (
              <p className="warning">
                Audio not available: {result.audio_error}
              </p>
            )}
          </div>

          <div className="result-section result-section--details">
            <div className="section-header">
              <h3>Details</h3>
            </div>
            {result.metadata?.edit_version != null && <p><strong>Edited version {result.metadata.edit_version}</strong></p>}
            {result.method && (
              <p>
                Method: <strong>{result.method.toUpperCase()}</strong>
              </p>
            )}
            {isMlResult && (
              <>
                <p><strong>Full-length generation</strong> with MusicGen Melody</p>
                {result.metadata?.conditioning_duration_seconds != null && (
                  <p>Conditioning length: <strong>{result.metadata.conditioning_duration_seconds.toFixed(2)} seconds</strong></p>
                )}
                {result.metadata?.checkpoint_loaded != null && (
                  <p>Model weights: <strong>{result.metadata.checkpoint_loaded ? 'Fine-tuned checkpoint' : 'Base model'}</strong></p>
                )}
                {result.metadata?.checkpoint_warning && (
                  <p className="warning" role="status">{result.metadata.checkpoint_warning}</p>
                )}
                {generationLockWait != null && (
                  <p>Generation lock wait: <strong>{formatDuration(generationLockWait)}</strong></p>
                )}
              </>
            )}
            <p>Selected soundfont for the next operation: <strong>{selectedSoundfont.toUpperCase()}</strong></p>
            <p>Soundfont used by this result: <strong>{resultSoundfont?.toUpperCase() ?? 'Unknown'}</strong></p>
            {isMlResult && result.conditioning_midi_url && (
              <p><a href={resolveUrl(result.conditioning_midi_url)} download>Download conditioning MIDI</a></p>
            )}
            {isMlResult && result.conditioning_audio_url && (
              <p><a href={resolveUrl(result.conditioning_audio_url)} download>Download conditioning MP3</a></p>
            )}
            {isStale && <p className="warning" role="status">Previous result: {isMlResult ? 'generated' : 'rendered'} using {resultSoundfont?.toUpperCase()}. {isMlResult ? `Generate again using ${selectedSoundfont.toUpperCase()}.` : `Select it again to edit, or remaster using ${selectedSoundfont.toUpperCase()}.`}</p>}
          </div>

          {(result.metadata_url ?? result.metadata) && (
            <div className="result-section result-section--provenance">
              <div className="provenance">
              <button
                type="button"
                className="provenance__toggle"
                onClick={() => setProvenanceOpen(prev => !prev)}
                aria-expanded={provenanceOpen}
              >
                {provenanceOpen ? '▼' : '▶'} Provenance
              </button>
              {provenanceOpen && (
                <div className="provenance__body">
                  {result.metadata && (
                    <dl className="provenance__meta">
                      {result.metadata.input_filename != null && (
                        <>
                          <dt>Input</dt>
                          <dd>{result.metadata.input_filename}</dd>
                        </>
                      )}
                      {result.metadata.mode != null && (
                        <>
                          <dt>Mode</dt>
                          <dd>{result.metadata.mode}</dd>
                        </>
                      )}
                      {result.metadata.style != null && (
                        <>
                          <dt>Style</dt>
                          <dd>{result.metadata.style}</dd>
                        </>
                      )}
                      {result.metadata.timestamp != null && (
                        <>
                          <dt>Timestamp</dt>
                          <dd>{result.metadata.timestamp}</dd>
                        </>
                      )}
                      {result.metadata.tool_versions && Object.keys(result.metadata.tool_versions).length > 0 && (
                        <>
                          <dt>Tool versions</dt>
                          <dd>
                            <ul className="provenance__tools">
                              {Object.entries(result.metadata.tool_versions).map(([k, v]) => (
                                <li key={k}>{k}: {String(v ?? '')}</li>
                              ))}
                            </ul>
                          </dd>
                        </>
                      )}
                      {result.metadata.checkpoint != null && (
                        <>
                          <dt>Checkpoint</dt>
                          <dd>{result.metadata.checkpoint}</dd>
                        </>
                      )}
                      {generationLockWait != null && (
                        <>
                          <dt>Generation lock wait</dt>
                          <dd>{formatDuration(generationLockWait)}</dd>
                        </>
                      )}
                      {result.metadata.model_name != null && (
                        <>
                          <dt>Model</dt>
                          <dd>{result.metadata.model_name}</dd>
                        </>
                      )}
                      {result.metadata.checkpoint_loaded != null && (
                        <>
                          <dt>Checkpoint loaded</dt>
                          <dd>{result.metadata.checkpoint_loaded ? 'Yes' : 'No'}</dd>
                        </>
                      )}
                      {result.metadata.fallback_to_base != null && (
                        <>
                          <dt>Fallback to base</dt>
                          <dd>{String(result.metadata.fallback_to_base)}</dd>
                        </>
                      )}
                    </dl>
                  )}
                  {result.metadata_url && (
                    <a
                      href={resolveUrl(result.metadata_url)}
                      className="button secondary provenance__download"
                      download="metadata.json"
                      title="Save run metadata (input, mode, style, tool versions) for reproducibility."
                    >
                      Download metadata.json
                    </a>
                  )}
                </div>
              )}
              </div>
            </div>
          )}
          {result.classifications && (
            <ClassificationsList classifications={result.classifications} />
          )}
        </>
      )}
      {!error && !result && !loading && (
        <div className="result-empty">
          <div className="result-empty__orb" aria-hidden="true">
            <span />
            <span />
            <span />
          </div>
          <div>
            <strong>Your remaster will land here</strong>
            <p className="hint result-idle">
              Pick a soundfont, drop in a MIDI, and hit Remaster to hear the transformation.
            </p>
          </div>
        </div>
      )}
      {!error && !result && loading && (
        <p className="hint result-idle">
          Remastering… Your result will appear here when complete.
        </p>
      )}
    </section>
  );
}
