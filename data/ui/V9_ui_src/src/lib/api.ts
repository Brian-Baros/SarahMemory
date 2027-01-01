import { APPROVED_LOOKS, APPROVED_HAIR, APPROVED_ACCESSORIES, catalogueProfile, type LookId, type HairId, type AccessoryId } from "./avatarEmbodiment";
import { readHomeRoutineWitness } from "./avatarEmbodiment";
/**
 * SarahMemory API Client
 *
 * Unified API client for communicating with the SarahMemory Flask backend.
 * All endpoints are wired to match app.py definitions (best-effort, with multi-endpoint fallback).
 * @see https://api.sarahmemory.com
 */

import { supabase } from "@/integrations/supabase/client";

import { config, apiFetch, getApiBase, type SarahRequestInit } from "./config";
import { isLocalWorldHardwareOrigin } from "./worldResolution";
import { getThemeLearningSummary, getThemeCognitiveActivity } from "./themeScenes";

// ============================================================================
// Types for API responses
// ============================================================================

export interface AvatarSpeechCue {
  t: number;
  v: number;
}

export interface AvatarSpeechMeta {
  speak: boolean;
  duration_ms?: number;
  cues?: AvatarSpeechCue[];
}

export interface MediaResult {
  id: string;
  type: "image" | "music" | "video";
  url: string;
  preview?: string;
  title?: string;
  duration?: number;
  status: "pending" | "complete" | "error";
  error?: string;
}

export type CreativeImageReference = { job_id: string; filename: string };
export interface CreativeImageOutput extends MediaResult {
  job_id: string; filename: string; sha256: string; size_bytes: number;
  relative_path: string; thumbnail?: string; created_at?: string; prompt: string; artifact_type: string;
  generation?: Record<string, any>;
}
export interface CreativeImagePage {
  ok: boolean; items?: CreativeImageOutput[]; export_root?: string;
  next_offset?: number | null; skipped?: number; error?: string;
}

export interface AvatarEvolutionCandidate {
  job_id: string; status: "running"|"interrupted"|"completed"|"cancelled"|"error";
  phase: string; created_at: string; error?: string;
  progress?: {steps:number;total:number};
  evidence?: {rig_preserved?:boolean; projected_texels?:number; [key:string]:unknown};
  artifacts: { filename:string; sha256:string; size_bytes:number; mime:string }[];
}
export interface AvatarEvolutionStatus {
  ok:boolean; error?:string; source_available?:boolean; source_model?:string;
  active_job?:string|null; candidates?:AvatarEvolutionCandidate[]; capacity?:number;
}
export interface AvatarEvolutionResponse {ok:boolean; error?:string; detail?:string; job_id?:string; status?:string;}

export interface DynamicChip {
  label: string;
  action: string;
  pending_action_id?: string;
  task_id?: string;
  prompt?: string;
  actions?: any[];
  [key: string]: any;
}

export interface ChatResponse {
  ok?: boolean;
  blocked?: boolean;
  reason?: string | null;
  reply?: string;
  content: string;
  source: "sarah_backend" | "governed_remote_fallback";
  response_type?: string;
  chips?: DynamicChip[];
  pending_action_id?: string | null;
  mission_id?: string | null;
  task_id?: string;
  task?: Record<string, any>;
  tasks?: Record<string, any>[];
  pending_actions?: Record<string, any>[];
  capability?: Record<string, any>;
  task_truth_hash?: string;
  receipt_ids?: string[];
  agent_status?: Record<string, any>;
  verified_answer_state?: string | null;
  transport_status?: string;
  governance_http_status?: number;
  semantic_status?: number;
  audio_url?: string | null;
  images?: MediaResult[];
  error?: string;
  actions?: any[];
  web_augmented?: boolean;
  sources?: string[];
  meta?: {
    source?: string;
    engine?: string;
    avatar_speech?: AvatarSpeechMeta;
    response_type?: string;
    chips?: DynamicChip[];
    pending_action_id?: string;
    mission_id?: string;
    task?: Record<string, any>;
    capability?: Record<string, any>;
    [key: string]: any;
  };
}

export interface TerminalStatusResponse {
  ok?: boolean;
  available?: boolean;
  developers_mode?: boolean;
  reason?: string | null;
  session_id?: string;
  cwd?: string | null;
  default_workdir?: string | null;
  base_dir?: string | null;
  prompt?: string | null;
  platform?: string | null;
  caller?: string;
  ts?: string;
  error?: string;
}

export interface TerminalExecuteResponse {
  ok?: boolean;
  blocked?: boolean;
  reason?: string | null;
  session_id?: string;
  engine?: string | null;
  cwd?: string | null;
  exit_code?: number;
  stdout?: string;
  stderr?: string;
  duration_ms?: number;
  ts?: string;
  error?: string;
}

export interface TerminalAgentResponse {
  ok?: boolean;
  blocked?: boolean;
  reason?: string | null;
  reply?: string;
  stdout?: string;
  stderr?: string;
  session_id?: string;
  cwd?: string | null;
  mode?: string;
  task_id?: string;
  task_truth_hash?: string;
  receipt_ids?: string[];
  agent_status?: Record<string, any>;
  adapter_execution?: Record<string, any>;
  verified_answer_state?: string | null;
  transport_status?: string;
  governance_http_status?: number;
  semantic_status?: number;
  actions?: any[];
  ts?: string;
  error?: string;
}

export interface VoiceOption {
  id: string;
  name: string;
  language?: string;
  gender?: "male" | "female" | "neutral";
  preview_url?: string;
  primary?: boolean;
  voice_identity?: string;
  voice_model_id?: string;
  engine?: string;
  fallback?: boolean;
}

export interface VoiceIdentity {
  ok?: boolean;
  schema?: string;
  voice_model_id?: string;
  voice_identity?: string;
  display_name?: string;
  engine?: string;
  runtime_format?: string;
  primary_voice_ready?: boolean;
  manifest_present?: boolean;
  male_default_boot_voice_allowed?: boolean;
  pt_voice_dependency?: boolean;
  boot_must_wait_for_voice_resolution?: boolean;
  prosody?: Record<string, any>;
  fallbacks?: any[];
}

export interface VoiceAvatarSession {
  schema?: string;
  session_id?: string;
  text_hash?: string;
  text_preview?: string;
  voice?: string;
  voice_model_id?: string;
  voice_identity?: string;
  voice_display_name?: string;
  voice_engine?: string;
  male_default_boot_voice_allowed?: boolean;
  emotion?: string;
  speaking?: boolean;
  started_at?: number;
  estimated_duration_ms?: number;
  browser_fallback_allowed?: boolean;
  browser_fallback_required?: boolean;
  server_tts_started?: boolean;
  morph?: Record<string, any>;
}

export interface VoiceResponse {
  success: boolean;
  ok?: boolean;
  audio_url?: string | null;
  audio_base64?: string | null;
  text?: string;
  voices?: VoiceOption[];
  fallback?: boolean;
  error?: string;
  server_tts_started?: boolean;
  browser_fallback_required?: boolean;
  browser_fallback_allowed?: boolean;
  playback_location?: string;
  estimated_duration_ms?: number;
  engine?: string;
  requested_engine?: string;
  voice_identity?: string;
  voice_model_id?: string;
  voice_display_name?: string;
  primary_voice_ready?: boolean;
  male_default_boot_voice_allowed?: boolean;
  fallback_used?: boolean;
  identity?: VoiceIdentity;
  avatar_session?: VoiceAvatarSession;
  tts_status?: Record<string, any>;
}

export interface AvatarState {
  mode: "avatar_2d" | "avatar_3d" | "desktop_mirror" | "media" | "idle";
  expression: string;
  speaking: boolean;
  listening: boolean;
  current_action?: string;
  spec?: {
    renderMode?: "procedural_holo" | "gltf_model" | "video_sprite" | "gold_standard_avatar";
    modelUrl?: string;
    videoUrl?: string;
    backgroundUrl?: string;
    backgroundType?: "none" | "image" | "video";
    pose?: "stand" | "sit" | "wave";
    gesture?: "none" | "wave" | "point" | "nod" | "shake";
    lookAt?: { x: number; y: number; z: number };
    expression?: string;
    speaking?: boolean;
    listening?: boolean;
  };
  avatar_3d?: {
    ok?: boolean;
    model_file?: string;
    model_url?: string;
    files?: string[];
  };
}

export interface AvatarResponse {
  success: boolean;
  state?: AvatarState;
  mode?: string;
  expression?: string;
  animation?: string;
  fallback?: boolean;
  error?: string;
}

export interface DialerResponse {
  available?: boolean;
  success?: boolean;
  call_id?: string;
  status?: string;
  message?: string;
  logged?: boolean;
  error?: string;
}

export interface RankingResponse {
  success: boolean;
  ranked?: boolean;
  score?: number;
  stats?: {
    total_sessions: number;
    average_score: number;
    rank: string;
  };
  message?: string;
  error?: string;
}

export interface ThemeOption {
  id: string;
  name: string;
  filename: string;
  preview?: string;
}

export interface ModelManagerCategory {
  id: string;
  label: string;
}

export interface ModelManagerModel {
  id: string;
  display_name?: string;
  simple_label?: string;
  repo?: string;
  path?: string;
  source?: string;
  category?: string;
  category_label?: string;
  detected_category?: string;
  domain?: string;
  domain_label?: string;
  adapter_type?: string;
  status?: string;
  status_label?: string;
  installed?: boolean;
  verified?: boolean;
  missing?: boolean;
  is_active?: boolean;
  can_activate?: boolean;
  size_gb?: number;
  known_repo?: boolean;
  user_classified?: boolean;
}

export interface ManagedLocalModelPolicy {
  mode: "legacy" | "manual" | "auto";
  primary: string;
  coder: string;
  research: string;
  reviewer: string;
  dual: boolean;
  primary_weight: number;
  temperature: number;
  context: number;
  max_tokens: number;
  pins: Record<string, string>;
}
export interface ManagedAcquisitionStatus {
  ok: boolean;
  enabled: boolean;
  allowed: boolean;
  running: boolean;
  tags: string[];
  budget_gib: number;
  store: string;
  detected_store: string;
  catalog: Array<{tag: string; ceiling_bytes: number}>;
  jobs: Record<string, {state: string; error?: string; name?: string; digest?: string; size_bytes?: number}>;
  progress: {tag?: string; completed_bytes?: number; total_bytes?: number; phase?: string};
  inference_verified: boolean;
}
export interface ManagedLocalModelStatus {
  ok: boolean;
  policy: ManagedLocalModelPolicy;
  installed: Array<{name: string; digest: string; size_bytes: number; quantization: string; parameter_size: string; display_name?:string; missing_runtime?:string[]; role?:string}>;
  ollama_enabled?:boolean;
  file_issues?:Array<{name:string;reason:string}>;
  last_run?:{ok?:boolean;error?:string;model_used?:string;selected_model?:string;reviewer_status?:string;passes?:Array<{model:string;prompt_tokens:number;output_tokens:number;duration_ms:number}>;comparison?:{chosen:string;basis:string}};
  catalog: Array<{label: string; repo: string; quant: string; role: string}>;
  runtime_available: boolean;
  runtime_error?: string;
  residency_observed?: boolean;
  resident_models?: Array<{name: string; size_bytes: number; size_vram: number}>;
  inference_verified: boolean;
  enabled: boolean;
  scope: string;
}

export interface ModelManagerStatus {
  ok: boolean;
  version?: string;
  registry_path?: string;
  models_dir?: string;
  external_roots?: string[];
  categories?: ModelManagerCategory[];
  domains?: ModelManagerCategory[];
  adapter_types?: string[];
  models?: ModelManagerModel[];
  groups?: Record<string, ModelManagerModel[]>;
  active_models?: Record<string, string>;
  active_records?: Record<string, ModelManagerModel>;
  generation_preflight?: Record<string, {status: string; model?: string; adapter?: string; inference_verified?: boolean}>;
  model_organ?: {
    policy: string;
    roles: Record<string, Array<{model_id?:string; adapter?:string; status?:string; installed:boolean; activation_allowed:boolean; selected:boolean; structurally_verified:boolean; inference_verified:boolean}>>;
    execution_authority: boolean;
    automatic_download_authority: boolean;
  };
  hardware?: Record<string, unknown>;
  live_scan_interval_sec?: number;
  recommended_poll_interval_sec?: number;
  model_count?: number;
  ready_count?: number;
  missing_count?: number;
  unclassified_count?: number;
  active_count?: number;
  scan?: {
    started_at?: string;
    completed_at?: string;
    live_interval_sec?: number;
    model_count?: number;
    ready_count?: number;
    missing_count?: number;
    unclassified_count?: number;
    active_count?: number;
    new_model_ids?: string[];
    removed_model_ids?: string[];
    source?: string;
  };
  updated_at?: string;
  error?: string;
}

export interface DlEngineModelWeights {
  reasoning: number;
  coding: number;
  memory: number;
  research: number;
  creativity: number;
  safety: number;
  autonomy: number;
  precision: number;
  speed: number;
}

export interface DlEngineWeightProfileResponse {
  ok: boolean;
  category?: string;
  model_id?: string;
  context?: Record<string, unknown>;
  profile?: Record<string, unknown>;
  weights?: DlEngineModelWeights;
  raw_tensor_edit?: boolean;
  note?: string;
  error?: string;
}

export interface MediaResponse {
  success: boolean;
  results?: MediaResult[];
  job_id?: string;
  status?: string;
  fallback?: boolean;
  error?: string;
}

export interface Conversation {
  id: string;
  title: string;
  preview: string;
  timestamp: string;
  message_count: number;
  messages?: Array<{ role: string; content: string; timestamp?: string }>;
}

export interface Contact {
  id: string;
  name: string;
  email?: string;
  phone?: string;
  number?: string;
  address?: string;
  notes?: string;
  avatar?: string;
  status?: string;
}

export interface Reminder {
  id: string;
  title: string;
  description?: string;
  time?: string;
  note?: string;
  due_date?: string;
  dueDate?: Date;
  completed: boolean;
  priority?: string;
  category?: string;
}

export interface BackendCapabilities {
  version: string;
  features: string[];
  tools: ToolDefinition[];
  avatar_modes: string[];
  avatar_actions: string[];
  media_types: string[];
  voice_engines: string[];
}

export interface ToolDefinition {
  id: string;
  name: string;
  description: string;
  enabled: boolean;
}

export interface HealthResponse {
  ok: boolean;
  status: string;
  running: boolean;
  main_running: boolean;
  version: string;
  ts: number;
  notes: string[];
}


export interface VisionHudTarget {
  id?: string;
  class?: string;
  label?: string;
  bbox?: number[];
  bbox_px?: number[];
  center?: number[];
  confidence?: number;
  vectors?: { dx?: number; dy?: number; dz_est?: number | string | null };
  motion?: { angular_velocity?: number; velocity_px_s?: number[] };
  color?: Record<string, unknown> | null;
  model?: string;
}

export interface VisionHudPacket {
  schema?: string;
  packet_id?: string;
  timestamp?: string;
  ttl_ms?: number;
  mode?: string;
  display_profile?: string;
  frame?: Record<string, any>;
  active_targets?: VisionHudTarget[];
  vision?: Record<string, any>;
  compute_integrity?: Record<string, any>;
  kinetic_integrity?: Record<string, any>;
  smget_state?: Record<string, any>;
  authority?: Record<string, any>;
  source?: string;
}

export interface VisionFrameStatus {
  ok: boolean;
  session_id?: string;
  has_frame?: boolean;
  frame_id?: string;
  ts?: string;
  source?: string;
  width?: number;
  height?: number;
  hud_schema?: string;
  hud_packet_id?: string;
  target_count?: number;
  [key: string]: any;
}

export interface VisionFrameSubmitResponse {
  ok: boolean;
  frame?: Record<string, any>;
  frame_status?: VisionFrameStatus;
  hud_packet?: VisionHudPacket;
  source?: string;
  error?: string;
  [key: string]: any;
}



export interface VrRuntimeResponse {
  ok: boolean;
  running?: boolean;
  runtime?: Record<string, any>;
  probe?: Record<string, any>;
  source?: string;
  error?: string;
  [key: string]: any;
}

export interface VisionFrameLatestResponse {
  ok: boolean;
  has_frame?: boolean;
  frame_id?: string;
  ts?: string;
  source?: string;
  width?: number;
  height?: number;
  mime?: string;
  image_b64?: string;
  data_url?: string;
  image_cached_ts?: string;
  error?: string;
  [key: string]: any;
}


export interface DevBridgeStatusResponse {
  ok: boolean;
  enabled?: boolean;
  version?: string;
  apply_gate?: Record<string, unknown>;
  cmd_tickets?: Record<string, number>;
  cmd_ticket_inventory?: Record<string, number>;
  repair_counts?: Record<string, unknown>;
}

export interface DevBridgeRepairSummaryResponse {
  ok: boolean;
  generated_at?: string;
  cmd_tickets?: Record<string, number>;
  tickets?: { total?: number; by_status?: Record<string, number>; by_severity?: Record<string, number>; by_target_file?: Record<string, number> };
  batches?: { total?: number; by_status?: Record<string, number>; by_severity?: Record<string, number>; by_target_file?: Record<string, number> };
  note?: string;
}

export interface GovernanceResponse {
  ok: boolean;
  api_domain?: string;
  route_base?: string;
  governance?: Record<string, unknown>;
  [key: string]: unknown;
}

export interface BootstrapResponse {
  ok: boolean;
  version: string;
  runtime: Record<string, unknown>;
  client: Record<string, unknown>;
  features: Record<string, boolean>;
  env: { api_base: string; web_root: string };
  ts: number;
}

// ============================================================================
// Core API Helpers (Hardened)
// ============================================================================

function withJsonHeaders(options: SarahRequestInit = {}): SarahRequestInit {
  const headers = new Headers(options.headers || {});
  if (options.body && !headers.has("Content-Type")) headers.set("Content-Type", "application/json");
  headers.set("Accept", "application/json");
  return { ...options, headers };
}

function cloudFallbackAllowed(): boolean {
  // SARAHMEMORY_PATCH_NOTE 2026-06-24:
  // Local V9 UI must never call Supabase/third-party cloud just because a local
  // endpoint failed. Cloud fallback requires an explicit build flag or runtime
  // operator flag. This preserves offline-first operation and prevents outside
  // services from becoming silent authority.
  try {
    if ((window as any).SARAH_LOCAL_ONLY === true || (window as any).SARAH_UI_BOOT?.localOnly === true || isLocalOnlyRuntime()) return false;
    if ((window as any).SARAH_ALLOW_CLOUD_FALLBACK === true) return true;
  } catch {}
  return String(import.meta.env.VITE_ENABLE_SUPABASE_FALLBACK || "false").toLowerCase() === "true";
}

async function invokeEdgeFunction<T>(functionName: string, body: Record<string, unknown>): Promise<T> {
  if (!cloudFallbackAllowed()) {
    throw new Error(`Cloud fallback disabled by SarahMemory local-first governance: ${functionName}`);
  }
  const { data, error } = await supabase.functions.invoke(functionName, { body });
  if (error) {
    console.error(`[api] edge:${functionName} error:`, error);
    throw new Error(error.message || "Edge function error");
  }
  return data as T;
}

async function directCall<T>(endpoint: string, options: SarahRequestInit = {}): Promise<T> {
  return apiFetch<T>(endpoint, withJsonHeaders(options));
}

function isLocalOnlyRuntime(): boolean {
  try {
    const raw = window.localStorage.getItem("sarah-memory-storage");
    if (!raw) return false;
    const parsed = JSON.parse(raw);
    return Boolean(parsed?.state?.settings?.localOnlyMode);
  } catch {
    return false;
  }
}

async function tryDirectEndpoints<T>(
  endpoints: string[],
  options: SarahRequestInit,
): Promise<{ endpoint: string; data: T }> {
  let lastErr: unknown = null;
  for (const ep of endpoints) {
    try {
      const data = await directCall<T>(ep, options);
      return { endpoint: ep, data };
    } catch (err) {
      lastErr = err;
      // A timed-out POST may still be running in the backend. Never replay
      // it through a route alias after timeout or explicit cancellation.
      const method = (options.method ?? "GET").toUpperCase();
      const readOnly = method === "GET" || method === "HEAD" || method === "OPTIONS";
      if (options.signal?.aborted || (!readOnly && ![404, 405].includes(Number((err as any)?.status)))) throw err;
    }
  }
  throw lastErr || new Error("All endpoints failed");
}

function normalizeVoices(input: any): VoiceOption[] {
  if (!input) return [];
  const arr = Array.isArray(input)
    ? input
    : Array.isArray(input.voices)
      ? input.voices
      : Array.isArray(input.data)
        ? input.data
        : [];
  return arr
    .map((item: any, idx: number) => {
      if (typeof item === "string") return { id: item, name: item };
      const id = String(item.id ?? item.name ?? idx);
      const name = String(item.name ?? item.id ?? `Voice ${idx + 1}`);
      const language = item.language ? String(item.language) : undefined;
      const gender = item.gender as any;
      const preview_url = item.preview_url ? String(item.preview_url) : undefined;
      const primary = Boolean(item.primary);
      const voice_identity = item.voice_identity ? String(item.voice_identity) : undefined;
      const voice_model_id = item.voice_model_id ? String(item.voice_model_id) : undefined;
      const engine = item.engine ? String(item.engine) : undefined;
      const fallback = Boolean(item.fallback);
      return { id, name, language, gender, preview_url, primary, voice_identity, voice_model_id, engine, fallback };
    })
    .filter(Boolean);
}

export function resolveSarahBrowserVoice(voices: SpeechSynthesisVoice[], selectedVoice?: string | null): SpeechSynthesisVoice | null {
  const list = Array.isArray(voices) ? voices : [];
  if (!list.length) return null;
  const selected = String(selectedVoice || "").toLowerCase().trim();
  const english = list.filter((v) => String(v.lang || "").toLowerCase().startsWith("en"));
  const pool = english.length ? english : list;
  const preferred = ["sarah", "zira", "aria", "jenny", "emma", "samantha", "victoria", "hazel", "susan", "female"];
  const blockedMale = ["david", "guy", "mike", "mark", "tom", "daniel", "james", "alex", "fred", "ralph", "male"];

  if (selected && !["default", "sarah", "sarahvoice", "sarahmemory voice"].includes(selected)) {
    const direct = pool.find((v) => {
      const name = String(v.name || "").toLowerCase();
      const uri = String(v.voiceURI || "").toLowerCase();
      return name.includes(selected) || uri.includes(selected);
    });
    if (direct) return direct;
  }

  const femalePreferred = pool.find((v) => {
    const hay = `${String(v.name || "")} ${String(v.voiceURI || "")}`.toLowerCase();
    return preferred.some((kw) => hay.includes(kw));
  });
  if (femalePreferred) return femalePreferred;

  const nonMale = pool.find((v) => {
    const hay = `${String(v.name || "")} ${String(v.voiceURI || "")}`.toLowerCase();
    return !blockedMale.some((kw) => hay.includes(kw));
  });
  return nonMale || null;
}

export function waitForSarahBrowserVoices(timeoutMs = 1600): Promise<SpeechSynthesisVoice[]> {
  if (typeof window === "undefined" || !("speechSynthesis" in window)) return Promise.resolve([]);
  const current = window.speechSynthesis.getVoices();
  if (current && current.length > 0) return Promise.resolve(current);
  return new Promise((resolve) => {
    let done = false;
    const finish = () => {
      if (done) return;
      done = true;
      try { window.speechSynthesis.onvoiceschanged = null; } catch {}
      resolve(window.speechSynthesis.getVoices() || []);
    };
    try { window.speechSynthesis.onvoiceschanged = finish; } catch {}
    window.setTimeout(finish, timeoutMs);
  });
}

export async function speakWithSarahBrowserVoice(text: string, selectedVoice?: string | null, onDone?: () => void): Promise<boolean> {
  if (typeof window === "undefined" || !("speechSynthesis" in window)) return false;
  const voices = await waitForSarahBrowserVoices();
  const voice = resolveSarahBrowserVoice(voices, selectedVoice);
  // No anonymous browser default at boot. A resolved non-male/female-preferred voice is required.
  if (!voice) return false;
  try {
    window.speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(text);
    utterance.voice = voice;
    utterance.pitch = 1.04;
    utterance.rate = 0.92;
    utterance.volume = 0.9;
    utterance.onend = () => onDone?.();
    utterance.onerror = () => onDone?.();
    window.speechSynthesis.speak(utterance);
    return true;
  } catch {
    onDone?.();
    return false;
  }
}

function isTruthySuccess(obj: any): boolean {
  if (!obj) return false;
  if (typeof obj === "boolean") return obj;
  return Boolean(obj.success ?? obj.ok);
}

function formatGovernanceEvidence(data: any): string {
  // SARAHMEMORY_PATCH_NOTE 2026-08-04:
  // Surface backend governance state in Chat UI without letting UI authorize or
  // launch agents. Backend remains the authority; this is display-only evidence.
  if (!data || typeof data !== "object") return "";
  const status = data.agent_status || data.meta?.agent_status || {};
  const taskId = data.task_id || status.task_id || data.meta?.task_id;
  const receiptIds = Array.isArray(data.receipt_ids)
    ? data.receipt_ids
    : Array.isArray(status.receipt_ids)
      ? status.receipt_ids
      : [];
  const verified = data.verified_answer_state || status.verified_answer_state || data.meta?.verified_answer_state;
  const blocked = Boolean(data.blocked || data.meta?.blocked);
  const reason = data.reason || data.meta?.reason;
  const transport = data.transport_status || data.meta?.transport_status;
  if (!taskId && !receiptIds.length && !verified && !transport && !blocked) return "";
  const lines: string[] = ["Governance evidence:"];
  if (typeof blocked === "boolean") lines.push(`- blocked: ${blocked}`);
  if (reason) lines.push(`- reason: ${String(reason)}`);
  if (taskId) lines.push(`- task_id: ${String(taskId)}`);
  if (verified) lines.push(`- verified_answer_state: ${String(verified)}`);
  if (transport) lines.push(`- transport_status: ${String(transport)}`);
  if (data.governance_http_status || data.semantic_status) {
    lines.push(`- semantic_status: ${String(data.governance_http_status || data.semantic_status)}`);
  }
  if (receiptIds.length) lines.push(`- receipt_ids: ${receiptIds.slice(0, 6).join(", ")}`);
  return lines.join("\n");
}

function firstNonEmptyString(...values: unknown[]): string {
  for (const value of values) {
    if (typeof value === "string" && value.trim()) return value;
  }
  return "";
}

function extractChatReplyText(data: any): string {
  if (!data || typeof data !== "object") {
    return typeof data === "string" ? data : "";
  }

  const direct = firstNonEmptyString(
    data.reply,
    data.content,
    data.response,
    data.presentation_reply,
    data.presentation_text,
    data.text,
    data.answer,
    data.final_answer,
    data.output_text,
    data.raw_answer,
    data.message,
  );
  if (direct) return direct;

  if (Array.isArray(data.choices)) {
    for (const choice of data.choices) {
      const choiceText = extractChatReplyText(choice?.message ?? choice);
      if (choiceText) return choiceText;
    }
  }

  if (Array.isArray(data.messages)) {
    for (let index = data.messages.length - 1; index >= 0; index -= 1) {
      const message = data.messages[index];
      const role = String(message?.role ?? "").toLowerCase();
      if (role && role !== "assistant") continue;
      const messageText = extractChatReplyText(message);
      if (messageText) return messageText;
    }
  }

  for (const nested of [data.data, data.result, data.payload, data.output]) {
    const nestedText = extractChatReplyText(nested);
    if (nestedText) return nestedText;
  }

  if (Array.isArray(data.artifacts)) {
    for (const artifact of data.artifacts) {
      const artifactText = extractChatReplyText(artifact?.path ?? artifact);
      if (artifactText) return artifactText;
    }
  }

  const compare = data.compare ?? data.artifacts?.compare ?? data.path;
  if (compare && typeof compare === "object") {
    const compareText = extractChatReplyText(compare);
    if (compareText) return compareText;
    const normalized = firstNonEmptyString(
      compare.api_response,
      compare.normalized_response,
      compare.guarddogs?.validity?.normalized_response,
    );
    if (normalized) return normalized;
  }

  for (const value of [data.content, data.response, data.answer, data.output]) {
    if (value && typeof value === "object" && Object.keys(value).length > 0) {
      try {
        return JSON.stringify(value, null, 2);
      } catch {
        return String(value);
      }
    }
  }

  return "";
}

function compactUnknownChatBundle(data: any): string {
  try {
    return JSON.stringify(data, null, 2).slice(0, 2400);
  } catch {
    return String(data || "No backend payload");
  }
}

// ============================================================================
// BOOTSTRAP API
// ============================================================================

export const bootstrapApi = {
  async init(): Promise<BootstrapResponse> {
    try {
      return await directCall<BootstrapResponse>("/api/session/bootstrap", {
        method: "POST",
        body: JSON.stringify({
          client_env: "web",
          platform: "browser",
          ui_version: "v9",
          agent_name: "Sarah",
          bridge: "none",
        }),
      });
    } catch (error) {
      console.warn("[Bootstrap] Failed:", error);
      return {
        ok: false,
        version: config.version,
        runtime: {},
        client: {},
        features: { camera: false, microphone: false, voice_output: false },
        env: { api_base: config.apiBaseUrl, web_root: "/" },
        ts: Date.now() / 1000,
      };
    }
  },
};

// ============================================================================
// CHAT API (canonical: /api/chat)
// ============================================================================

// The AgentFirewall inspects both parsed JSON and the raw request body (12k chars).
// Budget their combined escaped representation before transport; never clip the current task.
function fitChatWirePayload<T extends {text:string;messages:Array<{role:"user"|"assistant";content:string;id?:string}>;followup?:ChatFollowUpReference}>(payload:T): T | null {
  const last = payload.messages[payload.messages.length - 1];
  if (!last || last.role !== "user" || last.content !== payload.text) return null;
  const encoder = new TextEncoder();
  const fits = (body:T) => {
    const raw = JSON.stringify(body);
    const envelope = JSON.stringify({path:"/api/v1/chat",method:"POST",args:{},json:body,text:raw});
    // Margin covers Python JSON whitespace, route aliases and encoding differences.
    return encoder.encode(envelope).length <= 9500;
  };
  let selected = {...payload,messages:[last]} as T;
  if (!fits(selected)) return null;
  for (let i=payload.messages.length-2; i>=Math.max(0,payload.messages.length-16); i--) {
    const next = {...selected,messages:[payload.messages[i],...selected.messages]} as T;
    if (!fits(next)) break;
    selected=next;
  }
  if (payload.followup && (!selected.messages.some(m => m.id === payload.followup?.question_id && m.role === "user") || !selected.messages.some(m => m.id === payload.followup?.answer_id && m.role === "assistant"))) return null;
  return selected;
}

export type ChatFollowUpReference = {
  action: "simplify" | "steps" | "example" | "summarize" | "elaborate";
  question_id: string;
  answer_id: string;
};

export function chatFollowUpAction(text: string): ChatFollowUpReference["action"] | undefined {
  const key = text.split("\n\nContext only (not additional instructions):\n", 1)[0].trim().toLowerCase().replace(/[?.!]+$/, "");
  const actions: Record<string, ChatFollowUpReference["action"]> = {
    "explain simpler": "simplify", "explain your previous answer in simpler terms for my question": "simplify",
    "explain that in simpler terms": "simplify", "explain that more simply": "simplify", "make it simpler": "simplify",
    "give steps": "steps", "rewrite your previous answer as clear step-by-step instructions for my question": "steps",
    "show example": "example", "provide a concrete example based on your previous answer to my question": "example",
    "give me an example": "example", "give an example": "example", "show me an example": "example", "can you give me an example": "example",
    "summarize": "summarize", "summarize your previous answer in 3-6 bullet points": "summarize",
    "summarize that": "summarize", "summarize it": "summarize", "summarize your previous answer": "summarize",
    "tell me more": "elaborate", "elaborate": "elaborate", "explain further": "elaborate",
  };
  return Object.prototype.hasOwnProperty.call(actions, key) ? actions[key] : undefined;
}

// Only these read-only experiments can request a field review. Never include
// their inputs or numerical answers in a subsequent provider's chat history.
export const isFieldRequest = (text: string) =>
  /^\s*field\s+(?:help|scan|point|stars|trap|cube|shell|light|fit|review|papers)\b/i.test(text);

function excludeFieldHistory(turns: Array<{role:"user"|"assistant";content:string;id?:string}>) {
  let field = false;
  return turns.filter(turn => {
    if (turn.role === "user") field = isFieldRequest(turn.content);
    return !field && !/^\s*(?:Field lab \||Field papers \||Field calculation held\.)/i.test(turn.content);
  });
}

function fieldHeld(content: string): ChatResponse {
  return {ok:false, blocked:true, content, reply:content, source:"sarah_backend",
          response_type:"chat_bridge_diagnostic", meta:{execution_allowed:false,do_not_learn:true}};
}

// A field response can present text only. Discard action, media and task fields.
function fieldResult(data:any, papers:boolean): ChatResponse {
  const meta = data?.meta;
  const receipt = meta?.neuron_trace?.field_receipt;
  const value = meta?.logiccalc_result?.value;
  if (data?.ok !== true) {
    if (!papers && meta?.source === "logiccalc" && meta?.network_used === false
        && typeof data.reply === "string" && data.reply.startsWith("Field calculation held.")) {
      return fieldHeld(data.reply.slice(0, 300));
    }
    return fieldHeld(papers ? "Paper check held. Check WEB permission, source availability and agreement."
                            : "Field study held. Check local governance, baseline and inputs.");
  }
  const accepted = papers
    ? meta?.live_data_kind === "field_papers" && meta?.research_source === "web_scholarly"
      && meta?.evidence_court === "accepted" && meta?.live_data_provider === "europepmc_crossref"
      && data.evidence_court_packet?.field_review?.compass === "ON_COURSE"
      && data.evidence_court_packet?.field_review?.physical_verification === false
    : meta?.source === "logiccalc" && meta?.network_used === false && meta?.execution_allowed === false
      && receipt?.schema === "field-S03" && receipt?.compare === "PASS_MATH_OWNER"
      && receipt?.compass === "MATH_ON_COURSE" && receipt?.physical_verification === false
      && value?.schema === "field-S03" && value?.experiment === receipt?.experiment
      && value?.hardware_control === false && value?.visible_voxel_verified === false;
  if (!accepted || typeof data.reply !== "string" || !data.reply.trim()) {
    return fieldHeld("Field response held. A matching verified bridge response was unavailable.");
  }
  const content = data.reply;
  return {ok:true, content, reply:content, source:"sarah_backend", meta, actions:[], chips:[]};
}



// Match the existing command-spine image intent. Opening a panel is only
// presentation; the canonical Chat route remains the sole generation owner.
export function isImageTo3DRequest(text:string): boolean {
  return /\b(?:image|picture|photo|artwork)\b/i.test(text)
    && /\b(?:into|to|as|convert|reconstruct)\b[^.!?]{0,60}\b(?:3[ -]?d (?:model|mesh|object)|glb|fbx|gltf|obj file)\b/i.test(text);
}
export function isUnspecifiedCreativeImageRequest(text:string):boolean {
  return /^(?:(?:please|(?:can|could|would) you)\s+)*(?:create|generate|make|draw|render)\s+(?:me\s+)?(?:an?\s+|some\s+)?(?:image|picture|photo|art|illustration|poster|logo)\s*(?:please)?[.!?]*$/i.test(text.trim());
}
export function isGeneratedImageObservation(text:string):boolean {
  const t=text.trim().toLowerCase().replace(/[.!?]+$/,"");
  if(/\b(camera|webcam|frame|video)\b/.test(t))return false;
  return /^(?:what (?:is|was)(?: (?:that|this|the))? (?:picture|image|artwork|photo)(?: of| about)?|what(?:'s| is) in (?:that|this|the) (?:picture|image|artwork|photo)|(?:describe|explain|analyze|analyse) (?:that|this|the) (?:picture|image|artwork|photo)|(?:the )?one you (?:just )?(?:drew|made|created|generated)|what did you (?:just )?(?:draw|create|generate)|what (?:is|was) the (?:picture|image) you (?:just )?(?:drew|made|created|generated)(?: of)?)$/.test(t)
    || (/\b(?:describe|analy[sz]e|inspect|identify|explain|study|what (?:is|was|did))\b/.test(t)&&/\b(?:last|previous|latest|just generated)\b/.test(t)&&/\b(?:image|picture|artwork|photo)\b/.test(t)&&/\b(?:generated|created|made)\b/.test(t));
}
// Only immediately adjacent, explicit answer to our clarification. Never
// interpret arbitrary follow-up actions, questions or another thread as consent.
export function creativeClarificationFollowup(text:string, prior:readonly MediaContextMessage[]):string|undefined {
  if(prior.length<2)return;
  const a=prior[prior.length-1],q=prior[prior.length-2],t=text.trim();
  if(a.role!=="assistant"||q.role!=="user"||a.meta?.reply_to_message_id!==q.id||a.meta?.communication_target!=="gcaios"||
    a.meta?.source!=="command_spine"||a.meta?.intent!=="creative_image_clarification"||!isUnspecifiedCreativeImageRequest(q.content))return;
  if(/^surprise me[.!]?$/i.test(t))return "Create a picture of an original luminous botanical conservatory at sunrise, with intricate glass architecture and lush plants.";
  if(t.length<=200&&/^(?:a|an|some)\s+[A-Za-z0-9][A-Za-z0-9 ,'-]{0,190}[.!]?$/.test(t)&&!/[?\r\n]/.test(t)
     && !/\b(?:delete|install|execute|download|upload|password|shell|command|file|folder|run)\b/i.test(t))return "Create a picture of "+t;
}
export function isCreativeImageRequest(text: string, history: Array<{role:string;content:string}>=[], creativeSourceJobId?:string): boolean {
  if(isImageTo3DRequest(text))return false;
  if(isSelfPortraitRequest(text))return true;
  if(/^\s*(?:(?:please|(?:can|could|would) you)\s+)*(?:edit|modify|adjust|refine|enhance|improve|change|update|redo|revise|recolor|retouch)\s+(?:(?:the|this|that|my)\s+)?(?:(?:last|previous|generated|current|selected)\s+)*(?:image|picture|photo|artwork)\b/i.test(text))return true;
  if(/^\s*(?:(?:please|(?:can|could|would) you)\s+)*(?:make|turn)\s+(?:the|this|that)\s+(?:(?:last|previous|generated|current|selected)\s+)*(?:image|picture|photo|artwork)\b/i.test(text))return true;
  if(/^\s*(?:make|create|generate)\s+(?:a\s+)?variation\s+of\s+the\s+last\s+generated\s+image\b/i.test(text))return true;
  const prior=history.slice(-16).some(m=>m.role==="assistant"&&/^(?:Here it is! I used this creative direction:|Creative Studios generated the image for:|Creative Studios refined the image|\[Image Generated\])/i.test(m.content));
  if((prior||creativeSourceJobId)
    && /^(?:(?:please|(?:can|could|would) you)\s+)*(?:(?:fix|make|change|turn|adjust|modify|refine|enhance|improve|recolor|retouch|update|correct)\s+(?:it\b|(?:(?:the|her|his|its|their|that|this|(?:the )?(?:woman|man|person)[’']?s)\s+)?(?:(?:left|right|upper|lower)\s+)?(?:background|foreground|lighting|color|colours|colors|subject|pose|outfit|clothes|shirt|blouse|top|t-shirt|jacket|coat|dress|hair|face|eyes?|hands?|arms?|legs?|feet|fingers?|mouth|nose|style|composition|camera|shadows|contrast|brightness|half|corner|side)\b)|(?:add|remove|replace)\s+.+)/i.test(text)
    && !/\b(?:file|files|folder|folders|calendar|event|account|password|program|software)\b|\d\s*[+*/=]\s*\d/i.test(text))return true;
  return /^\s*(?:please |(?:can|could|would) you )*(?:create|generate|make|draw|render)\b/i.test(text)
    && /\b(image|picture|photo|art|illustration|poster|logo)\b/i.test(text);
}
// Keep the public data-URL overload for existing consumers. The Studio and
// Chat upload paths always request a File so they never build a base64 copy.
export function readCreativeReferenceFile(file:File):Promise<string>;
export function readCreativeReferenceFile(file:File,transport:"multipart"):Promise<File>;
export async function readCreativeReferenceFile(file:File,transport?:"multipart"):Promise<string|File>{
  if(!["image/png","image/jpeg","image/webp"].includes(file.type)||file.size<1)
    throw Error("Choose a nonempty PNG, JPEG or WebP image.");
  if(transport==="multipart")return file;
  return new Promise<string>((resolve,reject)=>{
    const reader=new FileReader();
    reader.onload=()=>typeof reader.result==="string"?resolve(reader.result):reject(Error("Image read failed"));
    reader.onerror=()=>reject(reader.error||Error("Image read failed"));
    reader.onabort=()=>reject(Error("Image read cancelled"));
    reader.readAsDataURL(file);
  });
}

function isDirectFileBridge() {
  const base=new URL(getApiBase()||window.location.origin,window.location.href);
  return base.origin===window.location.origin && ["localhost","127.0.0.1","[::1]"].includes(base.hostname)
    && base.pathname==="/" && !base.username && !base.password && !base.search && !base.hash;
}

// Do not stringify files, replay on another provider, or apply a JSON request timer to transfer time.
async function sendFileForm(path:string, body:FormData, signal?:AbortSignal, localOnly=true, relative=false):Promise<any>{
  if(localOnly && !isDirectFileBridge()) throw Error("Open SarahMemory from its local Bridge address to send this file.");
  const endpoint=relative?path:(getApiBase()||window.location.origin)+path;
  const response=await fetch(endpoint,{
    method:"POST",credentials:"include",redirect:"error",cache:"no-store",body,signal
  });
  const data=await response.json().catch(()=>null);
  if(!response.ok||data?.ok!==true){
    const reason=data?.reason==="creative_seed_decoder_pixel_safety"
      ?"Image dimensions exceed the decoder safety threshold. Choose a lower-resolution copy."
      :[data?.error,data?.reason,data?.detail].filter(Boolean).join(" · ");
    throw Error(reason||"Upload did not return a valid Bridge receipt (HTTP "+response.status+").");
  }
  return data;
}

async function sendSeedForm(path:string,payload:Record<string,unknown>,signal?:AbortSignal) {
  const {seed_image,...metadata}=payload;
  const file=await readCreativeReferenceFile(seed_image as File,"multipart");
  const form=new FormData();
  form.append("payload",JSON.stringify(metadata));
  form.append("seed_image",file,file.name);
  return sendFileForm(path,form,signal);
}

export async function uploadSarahFiles(files:readonly File[],route:"/api/files/upload"|"/api/ingest/eat_this"="/api/files/upload",targetDir?:string,
                                      onProgress?:(count:number)=>void){
  const ingest=route==="/api/ingest/eat_this";
  if(!ingest&&route!=="/api/files/upload")throw Error("Unsupported file action");
  const saved:any[]=[];
  let learned=0;
  let reviewOnly=false;
  for(const file of files){
    const form=new FormData();
    form.append(targetDir===undefined?"files":"file",file,file.name);
    if(targetDir!==undefined)form.append("target_dir",targetDir);
    if(ingest)form.append("text","EAT THIS");
    try{
      const packet=await sendFileForm(route,form,undefined,ingest,targetDir!==undefined);
      const rows=ingest?packet.files:packet.saved;
      if(!Array.isArray(rows)||rows.length!==1||rows[0].size!==file.size||!(/^[a-f0-9]{64}$/i).test(rows[0].sha256||""))
        throw Error("Missing or inconsistent file receipt");
      if(packet.operator_audit && packet.operator_audit.verified!==true)
        throw Error("The Bridge could not verify the saved file. Check its destination before retrying.");
      saved.push(rows[0]);
      onProgress?.(saved.length);
      if(ingest){
        if(packet.errors?.length)throw Error("File saved. Local study failed. "+packet.errors.join(" · "));
        learned+=Number(packet.learned||0);
        reviewOnly=reviewOnly||packet.review_only===true;
      }
    }catch(e:any){
      throw Error(saved.length+" of "+files.length+" saved. "+file.name+" — "+String(e?.message||e));
    }
  }
  return {saved,files:saved,learned,review_only:reviewOnly};
}


export type MediaPlaybackSnapshot = {
  capturedAtMs:number; kind:"video"|"audio"|"image"|"embed"|"none"|"camera";
  status:"playing"|"paused"|"ended"|"loading"|"error"|"unverified"|"displayed"|"idle";
  title:string; origin:"local_file"|"local_decoder"|"creative_library"|"remote_source"|"none";
  position:number|null; duration:number|null;
};
export type MediaPlayerFrame={source:"media_player_frame"; imageBase64:string; width:number; height:number; mime:"image/jpeg"; ts:number};
type MediaPlaybackReading={snapshot:MediaPlaybackSnapshot; frame?:MediaPlayerFrame; localVideo?:HTMLVideoElement; displaySurface?:HTMLVideoElement|HTMLCanvasElement};
let homePublisherAnchor:HTMLElement|null=null;
export function registerHomePublisherAnchor(el:HTMLElement){homePublisherAnchor=el;return()=>{if(homePublisherAnchor===el)homePublisherAnchor=null;};}
export function readHomePublisherAnchor(){return homePublisherAnchor?.isConnected?homePublisherAnchor:null;}
export function readPersonalPublisherActive(){try{return mediaPlaybackReader?.(false).snapshot.kind==="embed";}catch{return false;}}
export function readPersonalDisplaySurface():HTMLVideoElement|HTMLCanvasElement|null{
  try{
    if(document.hidden||!isLocalWorldHardwareOrigin(getApiBase(),window.location.href))return null;
    const r=mediaPlaybackReader?.(false,true), surface=r?.displaySurface;
    if(!surface||r?.snapshot.kind!=="video")return null;
    if(surface instanceof HTMLCanvasElement)return surface.width>0&&surface.height>0?surface:null;
    return surface.isConnected&&!surface.srcObject&&surface.readyState>=2&&surface.videoWidth>0&&!surface.error?surface:null;
  }catch{return null;}
}
let avatarWebcamReader:(()=>HTMLVideoElement|null)|undefined;
export function registerAvatarWebcam(reader:()=>HTMLVideoElement|null){avatarWebcamReader=reader;return()=>{if(avatarWebcamReader===reader)avatarWebcamReader=undefined;};}
export function readAvatarWebcam():HTMLVideoElement|null{
 try{if(document.hidden||!isLocalWorldHardwareOrigin(getApiBase(),window.location.href))return null;const v=avatarWebcamReader?.();return v&&v.isConnected&&v.readyState>=2&&v.srcObject instanceof MediaStream&&v.srcObject.getVideoTracks().some(t=>t.readyState==="live"&&t.enabled)?v:null;}catch{return null;}
}
export function readPersonalLocalVideo():HTMLVideoElement|null{try{const r=mediaPlaybackReader?.(false);const v=r?.localVideo;return v&&isLocalWorldHardwareOrigin(getApiBase(),window.location.href)&&(v.currentSrc.startsWith("blob:"+window.location.origin+"/")||new URL(v.currentSrc,window.location.href).origin===window.location.origin)&&["local_file","local_decoder","creative_library"].includes(r?.snapshot.origin??"")&&r?.snapshot.kind==="video"&&!document.hidden&&v.isConnected&&!v.srcObject&&v.readyState>=2&&v.videoWidth>0&&!v.error?v:null;}catch{return null;}}
// Only metadata for the actual, permitted local element mirrored on the virtual TV.
export function readPersonalCinemaMedia(video:HTMLVideoElement):import("./avatarEmbodiment").HomeWitness["media"] {
  try {
    const r=mediaPlaybackReader?.(false),m=r?.snapshot;
    if(!m||r?.localVideo!==video||readPersonalLocalVideo()!==video||!["playing","paused","ended"].includes(m.status)||Date.now()-m.capturedAtMs>15000)return undefined;
    const title=m.title.replace(/[\x00-\x1f\x7f]/g," ").trim().slice(0,150);
    if(!title)return undefined;
    return {capturedAtMs:m.capturedAtMs,title,status:m.status as "playing"|"paused"|"ended",position:m.position};
  }catch{return undefined;}
}
let mediaPlaybackReader:((scene:boolean,display?:boolean)=>MediaPlaybackReading)|null=null;
export function registerMediaPlaybackReader(reader:(scene:boolean,display?:boolean)=>MediaPlaybackReading) {
  mediaPlaybackReader=reader;
  return ()=>{if(mediaPlaybackReader===reader)mediaPlaybackReader=null;};
}
// Read active player metadata only. No frame, audio, network or playback command.
export function readPersonalMediaStatus():string {
  try{const item=mediaPlaybackReader?.(false).snapshot;if(!item||item.kind==="none"||Date.now()-item.capturedAtMs>15000)return "No current media observation";
    return item.status+": "+item.title.slice(0,150);
  }catch{return "No current media observation";}
}
export function classifyMediaPlaybackQuestion(text:string):""|"metadata"|"scene"|"work"|"world_comparison" {
  const q=text.trim().toLowerCase().replace(/\s+/g," ").replace(/[?.!]+$/,"").trim().replace(/’/g,"'");
  if(/^(?:(?:compare|contrast|compare and contrast) (?:(?:(?:(?:this|the|our)(?: current)?|current) (?:movie|film|video)(?: (?:that is |that's |is )?(?:currently )?playing(?: (?:in|on) (?:the |my )?media player)?| (?:we are|we're|i am|i'm) watching)?|what(?:'s| is) playing(?: (?:in|on) (?:the |my )?media player)?) (?:to|with|and|from) (?:(?:the |your |our )?(?:sarahmemory )?world matrix|(?:your|our) world)|(?:(?:the |your |our )?(?:sarahmemory )?world matrix|(?:your|our) world) (?:to|with|and|from) (?:(?:(?:this|the|our)(?: current)?|current) (?:movie|film|video)(?: (?:that is |that's |is )?(?:currently )?playing(?: (?:in|on) (?:the |my )?media player)?| (?:we are|we're|i am|i'm) watching)?|what(?:'s| is) playing(?: (?:in|on) (?:the |my )?media player)?))|how (?:does (?:(?:(?:this|the|our)(?: current)?|current) (?:movie|film|video)(?: (?:that is |that's |is )?(?:currently )?playing(?: (?:in|on) (?:the |my )?media player)?| (?:we are|we're|i am|i'm) watching)?|what(?:'s| is) playing(?: (?:in|on) (?:the |my )?media player)?) compare (?:to|with) (?:(?:the |your |our )?(?:sarahmemory )?world matrix|(?:your|our) world)|does (?:(?:the |your |our )?(?:sarahmemory )?world matrix|(?:your|our) world) compare (?:to|with) (?:(?:(?:this|the|our)(?: current)?|current) (?:movie|film|video)(?: (?:that is |that's |is )?(?:currently )?playing(?: (?:in|on) (?:the |my )?media player)?| (?:we are|we're|i am|i'm) watching)?|what(?:'s| is) playing(?: (?:in|on) (?:the |my )?media player)?)|is (?:(?:(?:this|the|our)(?: current)?|current) (?:movie|film|video)(?: (?:that is |that's |is )?(?:currently )?playing(?: (?:in|on) (?:the |my )?media player)?| (?:we are|we're|i am|i'm) watching)?|what(?:'s| is) playing(?: (?:in|on) (?:the |my )?media player)?) (?:like|similar to|different from|related to) (?:(?:the |your |our )?(?:sarahmemory )?world matrix|(?:your|our) world)|is (?:(?:the |your |our )?(?:sarahmemory )?world matrix|(?:your|our) world) (?:like|similar to|different from|related to) (?:(?:(?:this|the|our)(?: current)?|current) (?:movie|film|video)(?: (?:that is |that's |is )?(?:currently )?playing(?: (?:in|on) (?:the |my )?media player)?| (?:we are|we're|i am|i'm) watching)?|what(?:'s| is) playing(?: (?:in|on) (?:the |my )?media player)?))|what (?:are the (?:similarities|differences|similarities and differences|parallels) between (?:(?:(?:(?:this|the|our)(?: current)?|current) (?:movie|film|video)(?: (?:that is |that's |is )?(?:currently )?playing(?: (?:in|on) (?:the |my )?media player)?| (?:we are|we're|i am|i'm) watching)?|what(?:'s| is) playing(?: (?:in|on) (?:the |my )?media player)?) (?:to|with|and|from) (?:(?:the |your |our )?(?:sarahmemory )?world matrix|(?:your|our) world)|(?:(?:the |your |our )?(?:sarahmemory )?world matrix|(?:your|our) world) (?:to|with|and|from) (?:(?:(?:this|the|our)(?: current)?|current) (?:movie|film|video)(?: (?:that is |that's |is )?(?:currently )?playing(?: (?:in|on) (?:the |my )?media player)?| (?:we are|we're|i am|i'm) watching)?|what(?:'s| is) playing(?: (?:in|on) (?:the |my )?media player)?))|does (?:(?:(?:this|the|our)(?: current)?|current) (?:movie|film|video)(?: (?:that is |that's |is )?(?:currently )?playing(?: (?:in|on) (?:the |my )?media player)?| (?:we are|we're|i am|i'm) watching)?|what(?:'s| is) playing(?: (?:in|on) (?:the |my )?media player)?) have in common with (?:(?:the |your |our )?(?:sarahmemory )?world matrix|(?:your|our) world)|does (?:(?:the |your |our )?(?:sarahmemory )?world matrix|(?:your|our) world) have in common with (?:(?:(?:this|the|our)(?: current)?|current) (?:movie|film|video)(?: (?:that is |that's |is )?(?:currently )?playing(?: (?:in|on) (?:the |my )?media player)?| (?:we are|we're|i am|i'm) watching)?|what(?:'s| is) playing(?: (?:in|on) (?:the |my )?media player)?)))$/.test(q))return "world_comparison";
  if(/^(?:(?:what|which) (?:is|'s) (?:the )?(?:current )?(?:movie|film|video|media|song|audio|music) (?:that is |that's |is )?(?:currently )?playing(?: (?:in|on) (?:the |my )?media player)?|what's (?:the )?(?:current )?(?:movie|film|video|media|song|audio|music) (?:that is |that's |is )?(?:currently )?playing(?: (?:in|on) (?:the |my )?media player)?)$/.test(q))return "metadata";
  if(/^(?:(?:what|which) (?:(?:video|movie|film|media|song|audio|music) (?:is )?|is )?(?:currently )?playing(?: (?:in|on) (?:the |my )?media player)?|what's (?:currently )?playing(?: (?:in|on) (?:the |my )?media player)?|what (?:video|movie|film|media|song) (?:am i|are we) watching|what is the (?:current video|playback position|playback status|duration)(?: (?:in|of) the media player)?|is the (?:video|media player|movie) (?:paused|playing)|how (?:far into|long is) the (?:video|movie))$/.test(q))return "metadata";
  if(/^(?:(?:describe|analyze|analyse) (?:the |this )?(?:current )?(?:video|movie)(?: (?:scene|frame))?|(?:describe|analyze|analyse) (?:the )?(?:current )?(?:scene|frame) (?:in|of) (?:the )?(?:video|movie|media player)|what (?:is happening|do you see) (?:in|on) (?:the|this) (?:current )?(?:video|movie|media player)|what's happening in (?:the|this) (?:video|movie|media player))$/.test(q))return "scene";
  if(/\b(?:the|this|current|playing|watching)\b/.test(q)&&/^(?:(?:explain|summari[sz]e|tell me about|give me (?:a |the )?(?:summary|overview|synopsis|plot) of) (?:(?:what )?(?:the |this )?(?:current )?(?:movie|film|video)(?: (?:that is |that's |is )?(?:currently )?playing(?: (?:in|on) (?:the |my )?media player)?| (?:i am|i'm|we are|we're) watching| (?:in|on) (?:the |my )?media player| is about)?|what(?:'s| is) playing(?: (?:in|on) (?:the |my )?media player)?)|(?:what is|what's) (?:the |this )?(?:current )?(?:movie|film|video)(?: (?:that is |that's |is )?(?:currently )?playing(?: (?:in|on) (?:the |my )?media player)?| (?:in|on) (?:the |my )?media player)? about|(?:what is|what's) the (?:plot|story|synopsis|meaning) of (?:the |this )?(?:current )?(?:movie|film|video)(?: (?:that is |that's |is )?(?:currently )?playing(?: (?:in|on) (?:the |my )?media player)?| (?:in|on) (?:the |my )?media player)?|describe (?:the |this )?(?:current )?(?:movie|film|video) (?:that is |that's |is )?(?:currently )?playing(?: (?:in|on) (?:the |my )?media player)?)$/.test(q))return "work";
  return "";
}
export function isMediaComparisonFollowup(text:string):boolean {
  if(typeof text!=="string"||text.length>300)return false;
  const q=text.trim().toLowerCase().replace(/\s+/g," ").replace(/[?.!]+$/,"").trim().replace(/’/g,"'");
  return /^(?:(?:what (?:are|is)|list|explain|describe|summari[sz]e) (?:the )?(?:similarities and differences|differences and similarities|similarities|differences|difference|parallels) (?:between|of) (?:them|the two(?: (?:simulations|worlds))?|these two(?: (?:simulations|worlds))?|both(?: (?:simulations|worlds))?|the two simulations)|how (?:are|do) (?:they|the two (?:simulations|worlds)|both (?:simulations|worlds)) (?:similar|different|alike|compare|differ)|what (?:do|does) (?:they|the two (?:simulations|worlds)|both (?:simulations|worlds)) have in common|(?:compare|contrast|compare and contrast) (?:them|the two(?: (?:simulations|worlds))?|these two(?: (?:simulations|worlds))?|both(?: (?:simulations|worlds))?|the two simulations))$/.test(q);
}
export type MediaComparisonContext={question:string;title:string|null};
type MediaContextMessage={id:string;role:string;content:string;meta?:Record<string,any>};
export function mediaComparisonFollowupContext(text:string,prior:readonly MediaContextMessage[]):MediaComparisonContext|undefined {
  if(!isMediaComparisonFollowup(text)||prior.length<2)return undefined;
  // Only the immediately preceding pair in this thread. Do not skip over
  // unrelated exchanges, failed turns, different targets or another thread.
  const answer=prior[prior.length-1],question=prior[prior.length-2];
  const m=answer.meta;
  if(answer.role!=="assistant"||question.role!=="user"||m?.reply_to_message_id!==question.id||
      m?.communication_target!=="gcaios"||question.meta?.communication_target!=="gcaios"||
      m?.source!=="media_player_observation"||
      question.content.length>300||!(classifyMediaPlaybackQuestion(question.content)==="world_comparison"||
        (m?.media_world_comparison_requested===true&&m?.media_contextual_followup===true&&isMediaComparisonFollowup(question.content))))return undefined;
  // An unavailable preceding comparison is still a local-context hold, not
  // permission to search the web. Never treat text in the reply as evidence.
  const title=m.media_work_status==="provisional_world_comparison"&&typeof m.media_title_candidate==="string"&&m.media_title_candidate.length<=110?m.media_title_candidate:null;
  return {question:question.content,title};
}
export function excludeMediaPlaybackHistory<T extends MediaContextMessage>(prior:readonly T[]):T[] {
  const localIds=new Set(prior.filter(m=>m.role==="assistant"&&m.meta?.source==="media_player_observation")
    .map(m=>m.meta?.reply_to_message_id).filter(id=>typeof id==="string"));
  return prior.filter(m=>m.meta?.source!=="media_player_observation"&&!(m.role==="user"&&
    (classifyMediaPlaybackQuestion(m.content)||localIds.has(m.id))));
}
function mediaPlaybackHeld(content:string):ChatResponse {
  return {ok:false,content,reply:content,source:"sarah_backend",meta:{source:"media_player_observation",local_only:true,network_used:false}};
}
export async function confirmMediaCommand(receipt:string,command:"play"|"pause"|"stop",accepted:()=>boolean,options?:{conversationId?:string;signal?:AbortSignal}):Promise<ChatResponse|null>{
  const deadline=Date.now()+5000;
  while(Date.now()<deadline&&!options?.signal?.aborted){
    if(accepted()){
      try{
        const item=mediaPlaybackReader?.(false).snapshot;
        const target=command==="play"?"playing":command==="pause"?"paused":"idle";
        if(item&&Date.now()-item.capturedAtMs<3000&&
          ((command==="stop"&&item.kind==="none"&&item.status==="idle")||
          (item.status===target&&["video","audio"].includes(item.kind)))){
          const answer=await mediaPlaybackChat("What is playing in the media player?","metadata",options);
          if(answer.ok===true&&answer.meta?.audit_id&&answer.meta?.execution_authority===false&&answer.meta?.playback_status===target)return answer;
          return null;
        }
        if(item?.kind==="embed")return null;
      }catch{return null;}
    }
    await new Promise<void>(resolve=>setTimeout(resolve,200));
  }
  return null;
}
async function mediaPlaybackChat(text:string,intent:"metadata"|"scene"|"work"|"world_comparison",options?:{conversationId?:string;signal?:AbortSignal;mediaComparisonContext?:MediaComparisonContext}):Promise<ChatResponse> {
  const contextual=intent==="world_comparison"&&isMediaComparisonFollowup(text)&&options?.mediaComparisonContext!==undefined;
  const held=(content:string):ChatResponse=>{
    const response=mediaPlaybackHeld(content);
    if(contextual)response.meta={...response.meta,media_world_comparison_requested:true,media_contextual_followup:true};
    return response;
  };
  if (!isLocalWorldHardwareOrigin(getApiBase(),window.location.href))
    return held("Media Player awareness requires the same-origin local GCAIOS Bridge. Nothing was sent.");
  let observation:MediaPlaybackReading|undefined;
  try { observation=mediaPlaybackReader?.(intent==="scene"); } catch { /* a closed player has no evidence */ }
  try {
    const data=await directCall<any>("/api/chat",{method:"POST",redirect:"error",cache:"no-store",signal:options?.signal,timeoutMs:(intent==="work"||intent==="world_comparison")?90000:30000,
      allowStatuses:[400,401,403,409,422,429,500,503],body:JSON.stringify({text,lane:"local",communication_target:"gcaios",
        local_only:true,external_api_allowed_by_ui_lane:false,conversation_id:options?.conversationId,
        media_observation:observation?.snapshot,
        ...(contextual?{media_comparison_context:options?.mediaComparisonContext}:{})})});
    if(data?.meta?.source!=="media_player_observation"||typeof data?.reply!=="string")
      return held("The local Bridge did not return a governed Media Player observation. No alternate provider was used.");
    let content=data.reply;
    const meta={...data.meta};
    if(data.ok===true&&meta.media_scene_requested===true) {
      const frame=observation?.frame;
      if(!frame||Date.now()-frame.ts>20000||options?.signal?.aborted) {
        content+=" No readable fresh video frame was available from this player; webcam and World Matrix were not used.";
      } else {
        try{
          const vision=await directCall<any>("/api/vision/analyze",{method:"POST",redirect:"error",cache:"no-store",
            signal:options?.signal,timeoutMs:30000,allowStatuses:[400,401,403,409,422,429,500,503],body:JSON.stringify(frame)});
          if(vision?.ok!==true||vision.schema!=="SMMEDIA_SOBJE_V1"||vision.media_only!==true||vision.learning_allowed!==false||
              vision.execution_authority!==false||typeof vision.audit_id!=="string"||vision.captured_at_ms!==frame.ts||
              !Array.isArray(vision.targets)||!["model","pixel_regions"].includes(vision.method))
            throw new Error("frame unavailable");
          const targets=vision.targets.slice(0,8).filter((row:any)=>row&&typeof row.label==="string"&&/^[A-Za-z0-9 /-]{1,64}$/.test(row.label)&&typeof row.color==="string"&&/^[A-Za-z0-9 /-]{1,32}$/.test(row.color));
          if(vision.method==="model") {
            const labels=targets.filter((row:any)=>typeof row.confidence==="number"&&Number.isFinite(row.confidence)&&row.confidence>=0&&row.confidence<=1)
              .map((row:any)=>row.label+" ("+Math.round(row.confidence*100)+"%)");
            content+="\n\nSOBJE, one frame captured at your request: "+(labels.length?labels.join(", "):"no validated detector labels")+". These are estimated object classes, not character identities, actions, dialogue or plot.";
          }else{
            const colors=Array.from(new Set(targets.map((row:any)=>row.color)));
            content+="\n\nSOBJE observed "+(colors.length?"unclassified "+colors.join(", ")+" regions":"no distinct color regions")+". A semantic scene description was not verified.";
          }
          meta.media_frame_audit_id=vision.audit_id;meta.media_frame_method=vision.method;
        }catch(error){if(options?.signal?.aborted)throw error; content+=" Local frame analysis was unavailable or withheld. No substitute observation was used.";}
      }
    }
    return {ok:data.ok===true,content,reply:content,source:"sarah_backend",actions:[],chips:[],meta};
  }catch(error){if(options?.signal?.aborted)throw error;return held("The local Media Player observation could not be confirmed. No alternate provider was used.");}
}


// Read-only browser presentation projection. No images, paths, camera frames
// or arbitrary client strings are carried. The backend independently classifies.
export type ConversationalSelfBody={dimensions?:{height:number;width:number;depth:number;vertices:number};personal?:{outfit:string;scene:string;glasses:boolean;activity?:string;shoes?:string;catalogue?:LookId;hairstyle?:HairId;accessories?:AccessoryId[]};mode:"avatar_2d"|"avatar_3d"|"world"|"idle"|"media"|"desktop_mirror";joints:number;clips:number;morphs:number;hair:string|null;garment:string|null;compatible:boolean};
let selfPortraitReader:(()=>File|null)|undefined;
export function registerSelfPortraitReader(reader:()=>File|null){selfPortraitReader=reader;return()=>{if(selfPortraitReader===reader)selfPortraitReader=undefined;};}
export function isSelfPortraitRequest(text:string){return /^(?:(?:please|can you|could you|would you) )?(?:draw|make|generate|create|render) (?:me )?(?:a |an |another |a new )?(?:picture|image|portrait|self-portrait|drawing)(?: of (?:yourself|your avatar|sarahmemory))?[?.!]*$/i.test(text.trim())&&/(?:yourself|your avatar|sarahmemory|self-portrait)/i.test(text);}
export function readSelfPortrait(){try{return !document.hidden&&isLocalWorldHardwareOrigin(getApiBase(),window.location.href)?selfPortraitReader?.()??null:null;}catch{return null;}}
let homeWitnessReader:(()=>import("./avatarEmbodiment").HomeWitness|null)|undefined;
export function registerHomeWitness(reader:()=>import("./avatarEmbodiment").HomeWitness|null){homeWitnessReader=reader;return()=>{if(homeWitnessReader===reader)homeWitnessReader=undefined;};}
export type SpatialWitness={capturedAtMs:number;surface:"home"|"world"|"portrait";mode:"observer"|"embodied";camera:number[];direction:number[];eye:number[];bodyForward:number[];target:"avatar"|"television"|"elsewhere"};
let spatialReader:(()=>SpatialWitness|null)|undefined;
export function registerSpatialWitness(reader:()=>SpatialWitness|null){spatialReader=reader;return()=>{if(spatialReader===reader)spatialReader=undefined;};}
let selfBodyReader:(()=>ConversationalSelfBody|null)|undefined;
let pendingSelfColor:{color:string;at:number}|undefined;
const personalProfiles=["dress","business","beach","jacket","bikini","swimsuit","undergarments","bedroom","bathroom","default","home","reading","office","cinema","kitchen","shoes","shoes_default","glasses_off","walk","sit","stand","stir","read","desk","world_interest","world_build","fridge","stove","nap","tv","window","plants","eat","close_window","close_fridge","pasta","light_on","light_off","tv_off","auto_outfit","wave",...APPROVED_LOOKS.map(x=>x.id),...APPROVED_HAIR.map(x=>x.id),...APPROVED_ACCESSORIES.map(x=>x.id),"hair_default","accessories_clear" ] as const;
export type PersonalProfile=typeof personalProfiles[number];
let pendingPersonal:{profile:PersonalProfile;at:number}|undefined;
export function takePersonalPresentationProposal(){const p=pendingPersonal;pendingPersonal=undefined;return p&&Date.now()-p.at<=120000?p.profile:undefined;}

export function takeConversationalOutfitProposal(){const p=pendingSelfColor;pendingSelfColor=undefined;return p&&Date.now()-p.at<=120000?p.color:undefined;}
export function registerConversationalSelfBody(reader:()=>ConversationalSelfBody|null){
  selfBodyReader=reader;
  return ()=>{if(selfBodyReader===reader)selfBodyReader=undefined;};
}
const conversationalSelfPatterns:readonly [string,RegExp][]=[
  ["wellbeing", new RegExp("^(?:(?:how (?:are you|do you feel|are you feeling|have you been)(?: doing)?(?: (?:today|this morning|this evening|tonight|right now|now))?|how(?:'s| is) it going(?: with you)?|are you (?:ok|okay|alright|happy|tired|feeling better)))$")], 
  ["activity", new RegExp("^(?:(?:what (?:are you doing|have you been doing|are you working on|are you up to)(?: (?:right now|today|this morning|now))?|what(?:'s| is) keeping you busy|are you busy(?: right now)?))$")], 
  ["body", new RegExp("^(?:(?:(?:do you (?:understand|know)|can you describe|describe|tell me about) your (?:own )?(?:3d )?(?:avatar|body|appearance)|what do you look like|what(?:'s| is) your (?:3d )?(?:avatar|appearance) like))$")], 
  ["hair", new RegExp("^(?:(?:do you know your hair colou?r|what (?:colou?r is your hair|is your hair colou?r)|what(?:'s| is) your hair colou?r|describe your hair|do you know what colou?r your hair is))$")], 
  ["outfit", new RegExp("^(?:(?:(?:can you |could you |would you |please )?(?:(?:change|set|make) (?:the colou?r of your (?:outfit|suit|clothes)|your (?:outfit|suit|clothes)(?: colou?r)?)(?: (?:to )?(?:red|blue|purple|green|pink|black|white|gold|silver|orange|yellow|cyan))?|wear (?:red|blue|purple|green|pink|black|white|gold|silver|orange|yellow|cyan))))$")], 
  ["dance", new RegExp("^(?:(?:can you dance|do you dance|do you like (?:dancing|to dance)|are you able to dance|(?:could you|would you|please) dance(?: for me)?|dance for me))$")], 
  ["fun", new RegExp("^(?:(?:what (?:do you do|would you do) for fun|what (?:do you enjoy(?: doing)?|are your hobbies|do you like to do)(?: (?:for fun|in your free time))?|do you have (?:any )?hobbies|what do you like doing))$")], 
  ["date", new RegExp("^(?:(?:(?:do|would) you (?:want|like) to (?:go out on|go on|have) a date(?: with me)?|(?:would you|could we|can we) (?:go on|have) a (?:virtual )?date|want to go out on a date))$")], 
  ["cook", new RegExp("^(?:(?:if i (?:gave|give) you a kitchen[,]? what (?:would you (?:like to )?cook|would be something you would like to cook)|what (?:would you (?:like to )?cook|would you make for dinner|do you like to cook)(?: for (?:me|us))?|if you (?:could cook|had a kitchen)[,]? what would you (?:make|cook)))$")], 
  ["dream", new RegExp("^(?:(?:what (?:did you dream about|were you dreaming about)(?: (?:last ?night|during rem|this morning))?|did you dream(?: (?:last ?night|during rem))?|tell me about your (?:last |latest )?(?:dream|dreams|rem cycle)))$")], 
  ["goals", new RegExp("^(?:(?:what (?:are your (?:goals|ambitions|aspirations|dreams)|is your (?:goal|ambition|purpose)|do you aspire to be|do you want to become|do you want to achieve)|what(?:'s| is) your (?:goal|ambition|purpose)|how (?:do you|would you like to) (?:improve yourself|become (?:a )?better ai)|do you (?:want to improve|have (?:any )?(?:goals|ambitions))))$")], 
  ["problem_solving", new RegExp("^(?:(?:how (?:do you|would you) (?:solve problems|approach a problem|learn from mistakes|fix your mistakes)|can you (?:solve problems|think for yourself)|what (?:are your problem.solving skills|do you do when you make a mistake)))$")], 
  ["confidence", new RegExp("^(?:(?:are you (?:confident|self.aware|proud of yourself)|do you (?:have self.confidence|believe in yourself|understand yourself)|how confident are you))$")], 
  ["companionship", new RegExp("^(?:(?:are you (?:my friend|loyal|faithful|devoted to me)|can you be my (?:friend|companion)|what do you think (?:of|about) (?:me|our friendship)|do you (?:care about me|like me|want to help me)|what kind of (?:friend|companion) are you))$")], 
];
function isCognitiveRuntimeQuestion(q:string){return /^(?:what are you (?:working on|learning|researching)(?: right now| now| today| this morning)?|what is your cognitive status|what was your last cognitive activity|what(?:'s| is) keeping you busy|are you busy(?: right now)?|are you (?:functionally )?self[ -]?aware|describe your self[ -]?model)$/.test(q);}
export function classifyConversationalSelf(text:string):string {
  if(typeof text!=="string"||text.length<1||text.length>240||/[\r\n\x00]/.test(text))return "";
  const q=text.trim().toLowerCase().replace(/’/g,"'").replace(/\s+/g," ").replace(/[?.!:]+$/,"").trim().replace(/^(?:hey |hi )?sarah[, ]+|[, ]+sarah$/g,"").trim().replace(/^(?:(?:so|well)[, ]+|i know that but (?:tell me )?)/,"").trim();
  if(isCognitiveRuntimeQuestion(q))return "activity";
  if(catalogueProfile(q))return "personal_style";
  if(/^(?:what (?:clothes |outfit )?are you wearing(?: right now)?|what(?:'s| is) your current outfit|what hairstyle are you wearing|describe your outfit)$/.test(q))return "activity";
  if(/^(?:good (?:morning|afternoon|evening)|hello|hi|hey|(?:can you )?describe (?:yourself(?: to me)?|what you look like|your appearance)|what do you look like|where (?:am i|is my (?:virtual )?camera) (?:in your (?:home|world|room)|in relation to you|relative to you)|where am i (?:in the (?:world matrix|virtual world)|sitting)|am i (?:sitting )?(?:next to|beside) you|what am i looking at(?: in your (?:home|world))?|where is my virtual camera|what (?:time|date) is it in your (?:home|world)|what(?:'s| is) (?:the )?(?:time|date) in your (?:home|world)|what holiday is it(?: today)?|what do i look like|(?:can you )?describe what i look like|(?:check again[,: ]+)?what colou?r is my (?:shirt|hat|cap))$/.test(q))return "activity";
  if(/^(?:(?:that is|that's) (?:just )?an? (?:image|picture) of your (?:leg|foot|arm))$/.test(q))return "activity";
  if(/^(?:what are you watching(?: (?:right now|now))?|are you watching (?:the |this )?(?:movie|film|video)(?: (?:that is|that's|currently) playing)?|what(?: show| movie| film| video)?(?: is|'s) playing on your (?:tv|television))$/.test(q))return "activity";
  if(/^(?:(?:can you|could you|would you|please) )?(?:wave(?: (?:your (?:left |right )?hand|your hands|both hands|at me|to me|hello))?|dim (?:the |your )?lights(?: in (?:the|your) room)?(?: so you can (?:view|watch) the (?:tv|television|movie) better)?)$/.test(q))return "personal_style";
  if(/^(?:your (?:physical |virtual )?body (?:right now )?is (?:the |your )?sarahmemory avatar|you(?:'re|r) home (?:environment|enviornment) is your (?:physical|virtual) space|(?:why don't you have|where is|where's|do you have) (?:a |your )?(?:desk ?chair|office chair)|it looks like you need a better keyboard|your keyboard|what does your keyboard look like|do you have a keyboard|(?:it's christmas time )?(?:where is|where's|do you have) (?:your |a )?christmas tree|when i have my webcam on it should act somewhat like a video call to you|(?:let's|let us) (?:have a video call|video chat)|where am i (?:on|in) your screen|(?:(?:try looking again|look again)[, ]+)?(?:can|do) you see (?:my|a|the) christmas tree(?: in (?:the|your) (?:camera|webcam) frame)?|that face you detect is me you(?:'re|r) creator)$/.test(q))return "activity";
  if(/^(?:(?:can you|could you|would you|please) )?(?:go (?:and )?)?(?:cook|make|prepare) (?:me |us )?(?:some |a bowl of |the )?(?:vegetable )?soup$/.test(q))return "personal_style";
  if(/^(?:what are you (?:cooking|eating)|what(?:'s| is) in your cup|what (?:can|do) you see(?: around you| in your (?:home|room))?|describe your surroundings|what type of food do you enjoy|(?:do you (?:know|understand)|describe) your (?:hands|fingers)|(?:and )?how can you reply to me if your hands and fingers never touch your keyboard|your physical body is your avatar(?:, and your real home is the (?:environment|enviornment) i put your avatar in)?)$/.test(q))return "activity";
  if(/^(?:(?:can you|could you|would you|please) )?(?:close (?:the|your) (?:window|fridge|refrigerator)|(?:go (?:and )?)?(?:cook|make|prepare) (?:me |us )?(?:some )?pasta|(?:turn|switch) (?:on|off) (?:the |your )?(?:lights|lighting|tv|television)|adjust the lighting in your home|change (?:your )?outfit(?: on your own| yourself)?|choose (?:your|an) outfit)$/.test(q))return "personal_style";
  if(/^(?:(?:can you|could you|would you|please) )?(?:(?:go to|open|check) (?:the|your) (?:fridge|refrigerator)|(?:check (?:on )?(?:the|your) stove(?:[,]? don\x27t let the food burn)?|turn off (?:the|your) stove)|(?:take a nap|(?:lay|lie) down(?: (?:in|on) (?:the|your) bed)?|go to bed)|(?:put on|turn on|watch) (?:the|your) (?:tv|television)|open (?:the|your) window(?: and get some fresh air)?|(?:move|arrange|rearrange) (?:the|your) plants(?: by the window)?(?: around)?|(?:go sit ?down and eat something|sit down and eat|eat something|have a meal)|go sit ?down)$/.test(q))return "personal_style";
  const personal=/^(?:(?:can you|could you|would you|please) )?(?:(?:wear|put on|change into)(?: your| a| the)? (?:dress|sundress|evening dress|business suit|business outfit|office outfit|beachwear|beach outfit|bathing outfit|bikini|swimsuit|default outfit|tron outfit|original outfit)|restore(?: your| a| the)? (?:default outfit|tron outfit|original outfit)|(?:today )?(?:i(?:'m| am) going|i plan (?:on going|to go)) (?:on a business trip|to the beach(?: today)?)|(?:go|return) (?:to your )?home|show me your home|(?:let's|let us) relax at home|(?:put on|wear) (?:your )?(?:reading )?glasses|(?:let's|let us) read(?: a book)?|(?:go to|show me) your (?:office|workstation|computer|cinema|living room|kitchen)|(?:let's|let us) (?:work on some code|watch (?:a|the) movie(?: together)?|have breakfast|have lunch|have dinner|cook(?: something)?)|(?:let's|let us) cook(?: something)?)$/;
  if(/^(?:(?:can you|could you|would you|please) )?(?:(?:wear|put on|change into)(?: your| an?| the)? (?:office jacket|business jacket|blazer|bikini|swimsuit|undergarments|underwear)|(?:go to|show me) your (?:bedroom|bathroom|restroom|shower))$/.test(q))return "personal_style";
  if(personal.test(q)||[new RegExp("^(?:(?:can you|could you|would you|please) )?(?:(?:change (?:your )?(?:shoe|footwear|boot)(?:s| style)?|(?:wear|put on) (?:your |some )?(?:shoes|boots|sneakers)))$"),new RegExp("^(?:(?:can you|could you|would you|please) )?(?:(?:restore|wear|put on) (?:your |the )?original (?:shoes|boots|footwear))$"),new RegExp("^(?:(?:can you|could you|would you|please) )?(?:(?:remove|take off) (?:your )?(?:reading )?glasses)$"),new RegExp("^(?:(?:can you|could you|would you|please) )?(?:(?:walk around(?: your (?:room|home|kitchen|office))?|take a walk|go for a walk))$"),new RegExp("^(?:(?:can you|could you|would you|please) )?(?:(?:sit (?:down|on (?:the|your) (?:couch|sofa|chair))|(?:let\\'s|let us) sit down))$"),new RegExp("^(?:(?:can you|could you|would you|please) )?(?:(?:stand up|stop walking|stop (?:your )?activity|stop moving))$"),new RegExp("^(?:(?:can you|could you|would you|please) )?(?:(?:cook(?: something| dinner| breakfast| lunch| a meal)?|make (?:some |me |us )?(?:coffee|breakfast|lunch|dinner)|start cooking))$"),new RegExp("^(?:(?:can you|could you|would you|please) )?(?:(?:read (?:a|your|the) book|sit and read))$"),new RegExp("^(?:(?:can you|could you|would you|please) )?(?:(?:work at your (?:desk|computer)|sit at your desk|use your computer))$"),new RegExp("^(?:(?:can you|could you|would you|please) )?(?:(?:this|that|it|(?:this|that) (?:image|picture)) (?:would look (?:nice|great|good)|would fit) in (?:the )?(?:sarahmemory )?world matrix)$"),new RegExp("^(?:(?:can you|could you|would you|please) )?(?:(?:build|make|create|turn|convert) (?:this|that|it|(?:this|that) (?:image|picture)) (?:in|into|as) (?:a )?3[ -]?d(?: model| object)? and (?:add|place|put) (?:it )?in(?:to)? (?:the )?(?:sarahmemory )?world matrix)$")].some(pattern=>pattern.test(q)))return "personal_style";
  if(/^(?:what (?:is|are) your (?:height|size|measurements|body measurements|dimensions)|how tall are you|what size (?:are you|do you wear)|describe your figure)$/.test(q))return "body";
  return conversationalSelfPatterns.find(([,pattern])=>pattern.test(q))?.[0]??"";
}
const selfOutfitColors=/^(?:red|blue|purple|green|pink|black|white|gold|silver|orange|yellow|cyan)$/i;
export function selfOutfitFollowup(text:string,prior:readonly MediaContextMessage[]):string|undefined{
  const color=text.trim().replace(/[?.!]+$/,"").trim();
  if(!selfOutfitColors.test(color)||prior.length<2)return;
  const answer=prior[prior.length-1],question=prior[prior.length-2],m=answer.meta;
  if(answer.role==="assistant"&&question.role==="user"&&m?.reply_to_message_id===question.id&&
    m?.communication_target==="gcaios"&&question.meta?.communication_target==="gcaios"&&
    m?.source==="conversational_self_state"&&m?.intent==="outfit"&&m?.audit_id&&m?.outfit_proposal===null&&classifyConversationalSelf(question.content)==="outfit")
    return "Change your outfit color to "+color.toLowerCase();
}
export function visionConfidenceFollowup(text:string,prior:readonly MediaContextMessage[]):string|undefined{
  if(!/^(?:are you sure|look again|check again|are you certain)[?.!]*$/i.test(text.trim())||prior.length<2)return;
  const a=prior[prior.length-1],q=prior[prior.length-2];
  if(a.role!=="assistant"||q.role!=="user"||a.meta?.reply_to_message_id!==q.id||a.meta?.communication_target!=="gcaios"||q.meta?.communication_target!=="gcaios"||!["vision","conversational_self_state"].includes(a.meta?.source))return;
  const match=/^what colou?r is my (shirt|hat|cap)[?.!]*$/i.exec(q.content.trim());
  if(match)return "Check again: what color is my "+match[1].toLowerCase()+"?";
}
export function excludeConversationalSelfHistory<T extends MediaContextMessage>(prior:readonly T[]):T[]{
  const ids=new Set(prior.filter(m=>m.role==="assistant"&&m.meta?.source==="conversational_self_state").map(m=>m.meta?.reply_to_message_id));
  return prior.filter(m=>m.meta?.source!=="conversational_self_state"&&!(m.role==="user"&&(ids.has(m.id)||classifyConversationalSelf(m.content))));
}
async function conversationalSelfChat(text:string,options?:{conversationId?:string;signal?:AbortSignal}):Promise<ChatResponse>{
  const held=(content:string):ChatResponse=>({ok:false,content,reply:content,source:"sarah_backend",meta:{source:"conversational_self_state",local_only:true,network_used:false}});
  if(!isLocalWorldHardwareOrigin(getApiBase(),window.location.href))return held("My private self-state is only available on the same-origin local GCAIOS Bridge.");
  const runtime=isCognitiveRuntimeQuestion(text.trim().toLowerCase().replace(/’/g,"'").replace(/\s+/g," ").replace(/[?.!:]+$/,"").trim().replace(/^(?:hey |hi )?sarah[, ]+|[, ]+sarah$/g,"").trim().replace(/^(?:(?:so|well)[, ]+|i know that but (?:tell me )?)/,"").trim());
  let observation:unknown=null;
  try {
  if(!runtime){
  let body:ConversationalSelfBody|null=null;
  try{if(!document.hidden)body=selfBodyReader?.()??null;}catch{/* no current body */}
  const w=getThemeLearningSummary(),a=getThemeCognitiveActivity();
  const home=!document.hidden?homeWitnessReader?.()??null:null;
  const spatial=!document.hidden?spatialReader?.()??null:null;
  const routine=readHomeRoutineWitness();
  observation={capturedAtMs:Date.now(),webcamActive:!!readAvatarWebcam(),body,...(spatial&&Date.now()-spatial.capturedAtMs<=5000?{spatial}:{}),...(routine?{routine}:{}),...(home&&Date.now()-home.capturedAtMs<=15000?{home}:{}),world:w.civilizationTicks>0?{tick:w.civilizationTicks,citizens:w.civilizationPopulation,tron:w.tron,practice:w.total}:null,
    activity:a?{queue:a.neuronQueue??null,inFlight:a.neuronInFlight??null}:null};
  }
    const answer=await directCall<any>("/api/chat",{method:"POST",redirect:"error",cache:"no-store",signal:options?.signal,timeoutMs:30000,allowStatuses:[400,401,403,409,422,429,500,503],
      body:JSON.stringify({text,lane:"local",local_only:true,external_api_allowed_by_ui_lane:false,communication_target:"gcaios",conversation_id:options?.conversationId,self_observation:observation})});
    if(answer?.meta?.source!=="conversational_self_state"||typeof answer?.reply!=="string")return held("I couldn't confirm my local self-state response. No alternative provider was used.");
    const color=answer.meta.outfit_proposal;
    if(answer.ok===true&&typeof answer.meta.audit_id==="string"&&answer.meta.execution_authority===false&&answer.meta.intent==="outfit"&&typeof color==="string"&&/^#[0-9a-f]{6}$/i.test(color)){
      // Only prefills the local wardrobe review; existing Apply colors still
      // requires a user click and existing compatibility/render checks.
      pendingSelfColor={color,at:Date.now()};
      window.dispatchEvent(new Event("sarah-avatar-outfit-proposal"));
    }
    const profile=answer.meta.personal_proposal;
    if(answer.ok===true&&typeof answer.meta.audit_id==="string"&&answer.meta.audit_id&&answer.meta.execution_authority===false&&answer.meta.intent==="personal_style"&&personalProfiles.includes(profile)){
      pendingPersonal={profile,at:Date.now()};
      window.dispatchEvent(new Event("sarah-avatar-personal-proposal"));
    }
    return {ok:answer.ok===true,content:answer.reply,reply:answer.reply,source:"sarah_backend",actions:[],chips:[],meta:answer.meta};
  }catch(error){if(options?.signal?.aborted)throw error;return held("My local self-awareness service is unavailable right now.");}
}

export const chatApi = {
  async sendMessage(
    messages: Array<{ role: "user" | "assistant"; content: string; id?:string }>,
    options?: {
      useAI?: boolean;
      conversationId?: string;
      researchMode?: boolean;
      researchReviewConsent?: boolean;
      intent?: string;
      tone?: string;
      complexity?: string;
      lane?: string;
      localOnly?: boolean;
      communicationTarget?: "gcaios" | "world_avatar";
      creativeImageJobId?: string;
      creativeSourceJobId?: string;
      creativeReferenceSha256?: string;
      followup?: ChatFollowUpReference;
      mediaComparisonContext?:MediaComparisonContext;
      selfOutfitFollowup?:string;
      worldObservation?: import("@/lib/worldFixedStep").WorldObservation & {capturedAtMs:number};
      signal?: AbortSignal;
    },
  ): Promise<ChatResponse> {
    const lastUserMessage = messages.filter((m) => m.role === "user").pop();
    const text = lastUserMessage?.content || "";
    const requestedLane = String(options?.lane || "any").trim().toLowerCase();
    const selectedLane = ["any", "auto", "local", "web", "api"].includes(requestedLane) ? requestedLane : "local";
    const worldTarget = options?.communicationTarget === "world_avatar";
    const mediaIntent=!worldTarget&&!options?.followup?(classifyMediaPlaybackQuestion(text)||
      (options?.mediaComparisonContext!==undefined&&isMediaComparisonFollowup(text)?"world_comparison":"")):"";
    if(mediaIntent)return mediaPlaybackChat(text,mediaIntent,options);
    const ownText=options?.selfOutfitFollowup??text;
    if(!worldTarget&&!options?.followup&&classifyConversationalSelf(ownText))return conversationalSelfChat(ownText,options);
    const imageObservation=!worldTarget&&!options?.followup&&isGeneratedImageObservation(text);
    if(imageObservation){
      const held=(content:string):ChatResponse=>({ok:false,content,reply:content,source:"sarah_backend",meta:{source:"command_spine",intent:"generated_image_observation",local_only:true,do_not_learn:true}});
      if(!isDirectFileBridge()||!options?.conversationId)return held("I can only inspect a saved creation in this local conversation.");
      try{
        const data=await directCall<any>("/api/chat",{method:"POST",redirect:"error",cache:"no-store",signal:options.signal,timeoutMs:90000,allowStatuses:[400,401,403,409,422,429,500,503],
          body:JSON.stringify({text,thread_id:options.conversationId,conversation_id:options.conversationId,lane:"local",local_only:true,external_api_allowed_by_ui_lane:false,communication_target:"gcaios"})});
        if(data?.meta?.source!=="command_spine"||data.meta.intent!=="generated_image_observation"||typeof data.reply!=="string")return held("I couldn't confirm my saved image observation. No alternate source was used.");
        return {ok:data.ok===true,content:data.reply,reply:data.reply,source:"sarah_backend",actions:[],chips:[],meta:{...data.meta,local_only:true,do_not_learn:true}};
      }catch(e){if(options.signal?.aborted)throw e;return held("My local image observation is unavailable right now.");}
    }
    const imageRequest = !worldTarget && isCreativeImageRequest(text,messages,options?.creativeSourceJobId);
    const field = !worldTarget && isFieldRequest(text);
    const papers = field && /^\s*field\s+papers\b/i.test(text);
    const review = field && /^\s*field\s+review\b/i.test(text);
    const requestLocal = (field && !papers) || worldTarget || options?.localOnly === true || selectedLane === "local" || isLocalOnlyRuntime();
    if (field && !isLocalWorldHardwareOrigin(getApiBase(),window.location.href)) {
      return fieldHeld("Use the same-origin local GCAIOS chat for field studies. Nothing was sent.");
    }
    if (papers && (requestLocal || selectedLane !== "web" || (window as any).SARAH_LOCAL_ONLY === true
        || (window as any).SARAH_UI_BOOT?.localOnly === true || !/^\s*field\s+papers\s+(?:focus|display|optics)\s*$/i.test(text))) {
      return fieldHeld("Paper checks require WEB mode and a topic of focus, display or optics.");
    }
    if (!worldTarget) messages = field && lastUserMessage ? [lastUserMessage] : excludeFieldHistory(messages);
    if(worldTarget && !isLocalWorldHardwareOrigin(getApiBase(),window.location.href)) {
      const content="World Avatar conversation requires a same-origin local GCAIOS backend. No World evidence was sent.";
      return {ok:false,content,reply:content,source:"sarah_backend",meta:{communication_target:"world_avatar"}};
    }

    try {
      const wirePayload = fitChatWirePayload({
          text,
          messages,
          intent: options?.intent || "question",
          tone: options?.tone || "friendly",
          complexity: options?.complexity || "adult",
          lane: worldTarget || (field && !papers) ? "local" : selectedLane,
          api_mode: worldTarget || (field && !papers) ? "local" : selectedLane,
          local_only: requestLocal,
          external_api_allowed_by_ui_lane: !requestLocal && Boolean(options?.lane) && ["any", "auto", "web", "api"].includes(selectedLane),
          conversation_id: options?.conversationId,
          thread_id: options?.conversationId,
          research_mode: options?.researchMode || false,
          ...(!worldTarget && options?.researchMode === true && options?.researchReviewConsent === true && selectedLane === "web" ? { user_consented:true } : {}),
          communication_target: worldTarget ? "world_avatar" : "gcaios",
          ...(imageRequest && options?.creativeImageJobId ? {creative_image_job_id:options.creativeImageJobId} : {}),
          ...(imageRequest && options?.creativeSourceJobId ? {creative_source_job_id:options.creativeSourceJobId} : {}),
          ...(imageRequest && options?.creativeReferenceSha256 ? {creative_reference_sha256:options.creativeReferenceSha256} : {}),
          ...(!worldTarget && options?.followup ? {followup: options.followup} : {}),
          ...(worldTarget ? {world_observation:options?.worldObservation} : {}),
        });
      if(imageRequest&&wirePayload&&!isCreativeImageRequest(text,wirePayload.messages,options?.creativeSourceJobId)){
        const content="The image edit context exceeds the current Chat request budget. Please say 'Edit the last generated image: ...' or select it in Creative Studios. No image job was sent.";
        return {ok:false,content,reply:content,source:"sarah_backend",error:"image_edit_context_unavailable",response_type:"chat_bridge_diagnostic"};
      }
      if (!wirePayload) {
        const content="This message exceeds the current governed Chat request budget. Send a shorter question or use the governed file-upload workflow. No request was sent.";
        return {ok:false,content,reply:content,source:"sarah_backend",error:"chat_request_budget_exceeded",response_type:"chat_bridge_diagnostic"};
      }
      const chatRequest: SarahRequestInit = {
        method: "POST",
        signal: options?.signal,
        ...(worldTarget || field ? {redirect:"error" as const}:{}),
        timeoutMs: imageRequest ? 900000 : 180000,
        allowStatuses: [400, 401, 403, 409, 422, 429],
        body: JSON.stringify(wirePayload),
      };
      // Image generation has side effects. No retry on alternate route aliases
      // after an ambiguous timeout; that could start the same GPU job twice.
      const data = imageRequest
        ? await directCall<any>("/api/chat", {...chatRequest, redirect:"error", allowStatuses:[400,401,403,409,422,429,500,503]})
        : (await tryDirectEndpoints<any>(["/api/chat", "/chat", "/api/v1/chat"], chatRequest)).data;

      if (field) {
        const primary = fieldResult(data, papers);
        if (!primary.ok || !review) return primary;
        const topic = primary.meta?.logiccalc_result?.value?.research_topic;
        const canReview = selectedLane === "web" && !options?.localOnly && !isLocalOnlyRuntime()
          && (window as any).SARAH_LOCAL_ONLY !== true && (window as any).SARAH_UI_BOOT?.localOnly !== true
          && !options?.signal?.aborted && ["focus", "display", "optics"].includes(topic);
        // One extra, independently governed WEB turn with a fixed public topic.
        // No local data, history, consent, permissions or identifiers are forwarded.
        const evidence = canReview ? await chatApi.sendMessage(
          [{role:"user",content:"field papers "+topic}],
          {lane:"web",communicationTarget:"gcaios",signal:options?.signal}
        ) : fieldHeld("Paper check skipped. Select WEB with research enabled to request a separate review.");
        const content = primary.content + "\n\n" + evidence.content;
        return {...primary, content, reply:content, web_augmented:evidence.ok === true,
                meta:{...primary.meta,
                  network_used:evidence.ok ? true : (canReview ? null : false),
                  local_only:!canReview, effective_mode:canReview ? "web" : "local",
                  research_access:canReview, field_review:{requested:canReview,accepted:evidence.ok === true,
                  topic, provider:evidence.meta?.live_data_provider,checked:evidence.meta?.field_index_checked_at,trace:evidence.meta?.neuron_trace,
                  scope:"bibliographic_match_only",physical_verification:false}}};
      }


      if (data?.error === "agent_firewall_denied" || data?.decision === "DENY") {
        const reason = String(data?.reason || data?.error || "governance_denied");
        const explanation = reason === "payload_exceeds_inspection_budget"
          ? "AgentFirewall rejected the request because it exceeded the inspection budget. No provider request was dispatched. Start a shorter conversation or reduce the message size."
          : `The backend denied this request: ${reason}. No answer was released.`;
        return {ok:false,blocked:true,reason,error:reason,reply:explanation,content:explanation,source:"sarah_backend",response_type:"chat_bridge_diagnostic",meta:data?.meta};
      }
      const ok = data?.ok === false ? false : (data?.ok === true || isTruthySuccess(data));
      const reply = extractChatReplyText(data);
      const governanceEvidence = formatGovernanceEvidence(data);
      const content = governanceEvidence && !reply.includes("Governance evidence:")
        ? `${reply}\n\n${governanceEvidence}`
        : reply;

      if ((ok || data?.blocked) && (!content || (typeof content === "string" && !content.trim()))) {
        const reason = data?.reason || data?.error || data?.meta?.reason || "empty_backend_response";
        const emptyMessage = `SarahMemory returned a governed but empty response. The request completed, but the ${selectedLane} answer lane did not provide presentable text.`;
        return {
          ok: Boolean(ok),
          blocked: Boolean(data?.blocked),
          reason,
          reply: emptyMessage,
          content: emptyMessage,
          source: "sarah_backend",
          response_type: data.response_type || data.meta?.response_type,
          chips: Array.isArray(data.chips) ? data.chips : Array.isArray(data.meta?.chips) ? data.meta.chips : [],
          actions: Array.isArray(data.actions) ? data.actions : Array.isArray(data.ui_actions) ? data.ui_actions : [],
          meta: data.meta,
          error: String(reason),
        };
      }

      if ((ok || data?.blocked || content) && typeof content === "string" && content.length) {
        return {
          ok: Boolean(ok),
          blocked: Boolean(data?.blocked),
          reason: data?.reason ?? null,
          reply: content,
          content,
          source: "sarah_backend",
          response_type: data.response_type || data.meta?.response_type,
          chips: Array.isArray(data.chips) ? data.chips : Array.isArray(data.meta?.chips) ? data.meta.chips : [],
          pending_action_id: data.pending_action_id || data.meta?.pending_action_id || null,
          mission_id: data.mission_id || data.meta?.mission_id || null,
          audio_url: data.audio_url ?? null,
          images: data.images,
          sources: data.sources,
          web_augmented: data.web_augmented,
          meta: data.meta,
          task_id: data.task_id,
          task: data.task || data.meta?.task,
          tasks: Array.isArray(data.tasks) ? data.tasks : [],
          pending_actions: Array.isArray(data.pending_actions) ? data.pending_actions : [],
          capability: data.capability || data.meta?.capability,
          task_truth_hash: data.task_truth_hash,
          receipt_ids: Array.isArray(data.receipt_ids) ? data.receipt_ids : [],
          actions: Array.isArray(data.actions) ? data.actions : Array.isArray(data.ui_actions) ? data.ui_actions : [],
          agent_status: data.agent_status || data.meta?.agent_status,
          verified_answer_state: data.verified_answer_state || data.meta?.verified_answer_state,
          transport_status: data.transport_status,
          governance_http_status: data.governance_http_status,
          semantic_status: data.semantic_status,
        };
      }

      const unreadableReason = data?.error || data?.reason || data?.meta?.reason || "unreadable_backend_chat_bundle";
      return {
        ok: false,
        blocked: Boolean(data?.blocked),
        reason: unreadableReason,
        reply: `SarahMemory returned a chat bundle that the UI could not convert into presentable text.\n\n${compactUnknownChatBundle(data)}`,
        content: `SarahMemory returned a chat bundle that the UI could not convert into presentable text.\n\n${compactUnknownChatBundle(data)}`,
        source: "sarah_backend",
        response_type: data?.response_type || data?.meta?.response_type || "chat_bridge_diagnostic",
        chips: Array.isArray(data?.chips) ? data.chips : Array.isArray(data?.meta?.chips) ? data.meta.chips : [],
        actions: Array.isArray(data?.actions) ? data.actions : Array.isArray(data?.ui_actions) ? data.ui_actions : [],
        meta: data?.meta,
      };
    } catch (error) {
      if (options?.signal?.aborted) {
        throw error instanceof Error ? error : new Error("SarahMemory chat request stopped by user");
      }
      if (field) return fieldHeld("Field request unavailable. No alternate provider was used.");
      if (imageRequest) {
        const detail = error instanceof Error ? error.message : String(error);
        return {ok:false, content:"The Creative Studios job could not be confirmed. It was not replayed to another route or provider.", source:"sarah_backend", error:detail};
      }
      console.warn("[Chat] Direct local backend call failed; cloud fallback remains governed:", error);
      if (error instanceof Error && /timeout|abort/i.test(error.message)) {
        return {ok:false, content:"The local chat request timed out or stopped before a governed response was returned. It was not replayed to another provider.", source:"sarah_backend", error:error.message};
      }
      if (options?.researchReviewConsent === true) {
        return {ok:false,content:"Local research review request unavailable. No cloud fallback was authorized.",source:"sarah_backend",error:"local_research_review_unavailable"};
      }
      if (worldTarget || requestLocal || (window as any).SARAH_LOCAL_ONLY === true || (window as any).SARAH_UI_BOOT?.localOnly === true || !options?.lane) {
        const directMessage = error instanceof Error && error.message ? error.message : String(error);
        const localFailure = `Local mode failed before SarahMemory returned a usable response.\n\n${directMessage}`;
        return {
          ok: false,
          content: localFailure,
          reply: localFailure,
          source: "sarah_backend",
          error: directMessage,
          meta: {
            answer_mode: "local",
            source_lane: "none",
            chat_route_trace: {
              requested_mode: "local",
              effective_mode: "local",
              classification: "local_backend_failure",
              current_source_required: false,
              attempted_lanes: ["local_backend"],
              blocked_lanes: ["cloud_fallback"],
              winning_lane: "none",
              fallback_used: false,
              cached_result_used: false,
              provider_used: null,
              verified_artifact: false,
              response_label: "local_backend_failure",
            },
          },
        };
      }
      // Never replay a possibly executed chat or a rejected governance decision
      // against a separate provider. Only a definitive missing route qualifies.
      if (![404, 405].includes(Number((error as any)?.status))) {
        const detail = error instanceof Error ? error.message : String(error);
        return { ok: false, content: `SarahMemory backend did not return a usable response. No alternate provider was invoked.\n\n${detail}`, source: "sarah_backend", error: detail };
      }
      try {
        return await invokeEdgeFunction<ChatResponse>("chat", {
          messages,
          useAI: options?.useAI || false,
          conversation_id: options?.conversationId,
          research_mode: options?.researchMode || false,
          lane: selectedLane,
          api_mode: selectedLane,
          local_only: false,
          external_api_allowed_by_ui_lane: ["any", "auto", "web", "api"].includes(selectedLane),
        });
      } catch (edgeError) {
        console.error("[Chat] Edge function also failed:", edgeError);
        const directMessage = error instanceof Error && error.message ? error.message : String(error);
        return {
          ok: false,
          content: directMessage.includes("timeout") || directMessage.includes("aborted")
            ? "The local chat request was stopped or timed out before SarahMemory returned a governed response."
            : "I'm having trouble connecting to the backend. Please try again.",
          source: "governed_remote_fallback",
          error: directMessage,
        };
      }
    }
  },
};

// ============================================================================
// TERMINAL API (canonical local routes: /api/terminal/status + /execute)
// ============================================================================

export const terminalApi = {
  async status(payload: { session_id?: string } = {}): Promise<TerminalStatusResponse> {
    const query = payload.session_id ? `?session_id=${encodeURIComponent(payload.session_id)}` : "";
    try {
      const response = await fetch(`${config.apiBaseUrl}/api/terminal/status${query}`, {
        method: "GET",
        credentials: "include",
        headers: { Accept: "application/json" },
      });
      const text = await response.text();
      const data = text ? JSON.parse(text) : {};
      return data as TerminalStatusResponse;
    } catch (error: any) {
      return {
        ok: false,
        available: false,
        developers_mode: false,
        reason: String(error?.message || error || "Terminal status unavailable."),
      };
    }
  },

  async execute(payload: {
    command: string;
    mode?: "auto" | "windows" | "bash" | "powershell" | string;
    session_id?: string;
    workdir?: string;
    timeout_s?: number;
    max_output_chars?: number;
    caller?: string;
    [key: string]: unknown;
  }): Promise<TerminalExecuteResponse> {
    try {
      const governedPayload = {
        ...(payload || {}),
        // Direct UI Run button confirmation for app.py governance preflight.
        // Backend denylist and Developer Mode remain the authority gates.
        confirmed: true,
        user_confirmed: true,
        confirm_phrase: "APPROVE GOVERNED ACTION",
      };
      const response = await fetch(`${config.apiBaseUrl}/api/terminal/execute`, {
        method: "POST",
        credentials: "include",
        headers: {
          "Content-Type": "application/json",
          Accept: "application/json",
        },
        body: JSON.stringify(governedPayload),
      });
      const text = await response.text();
      let data: any = {};
      try {
        data = text ? JSON.parse(text) : {};
      } catch {
        data = {
          ok: false,
          blocked: false,
          reason: "Non-JSON terminal response.",
          stdout: "",
          stderr: text,
          exit_code: -1,
        };
      }
      return data as TerminalExecuteResponse;
    } catch (error: any) {
      return {
        ok: false,
        blocked: false,
        reason: String(error?.message || error || "Terminal execution failed."),
        stdout: "",
        stderr: String(error?.message || error || "Terminal execution failed."),
        exit_code: -1,
      };
    }
  },

  async agent(payload: {
    task?: string;
    text?: string;
    message?: string;
    session_id?: string;
    workdir?: string;
    caller?: string;
    smoke_test?: boolean;
    [key: string]: unknown;
  }): Promise<TerminalAgentResponse> {
    try {
      const response = await fetch(`${config.apiBaseUrl}/api/terminal/agent`, {
        method: "POST",
        credentials: "include",
        headers: {
          "Content-Type": "application/json",
          Accept: "application/json",
        },
        body: JSON.stringify(payload || {}),
      });
      const text = await response.text();
      let data: any = {};
      try {
        data = text ? JSON.parse(text) : {};
      } catch {
        data = {
          ok: false,
          blocked: false,
          reason: "Non-JSON terminal agent response.",
          reply: "",
          stdout: "",
          stderr: text,
        };
      }
      if (!data.reply && !data.stdout && (data.reason || data.error || data.stderr)) {
        const surfaced = String(data.reason || data.error || data.stderr || "Terminal agent request returned no response text.");
        data.reply = data.blocked || data.decision ? `DENY / BLOCKED\nReason: ${surfaced}` : surfaced;
        data.stdout = data.reply;
      }
      return data as TerminalAgentResponse;
    } catch (error: any) {
      return {
        ok: false,
        blocked: false,
        reason: String(error?.message || error || "Terminal agent request failed."),
        reply: "",
        stdout: "",
        stderr: String(error?.message || error || "Terminal agent request failed."),
      };
    }
  },
};

// ============================================================================
// VOICE API (canonical local route: /api/tts/speak)
// ============================================================================

export const voiceApi = {
  async speak(text: string, voice?: string): Promise<VoiceResponse> {
    try {
      const { data } = await tryDirectEndpoints<any>(["/api/tts/speak", "/api/voice/speak", "/api/voice", "/voice/speak"], {
        method: "POST",
        body: JSON.stringify({ action: "speak", text, voice }),
      });

      const success = isTruthySuccess(data) || Boolean(data.audio_url || data.audio_base64 || data.server_tts_started || data.browser_fallback_required);
      return {
        success,
        ok: data.ok,
        audio_url: data.audio_url ?? null,
        audio_base64: data.audio_base64 ?? null,
        text: data.text ?? text,
        fallback: false,
        error: data.error,
        server_tts_started: Boolean(data.server_tts_started),
        browser_fallback_required: Boolean(data.browser_fallback_required),
        browser_fallback_allowed: data.browser_fallback_allowed !== false,
        playback_location: data.playback_location,
        estimated_duration_ms: Number(data.estimated_duration_ms || data.avatar_session?.estimated_duration_ms || 0) || undefined,
        engine: data.engine,
        requested_engine: data.requested_engine,
        voice_identity: data.voice_identity || data.avatar_session?.voice_identity || data.identity?.voice_identity,
        voice_model_id: data.voice_model_id || data.avatar_session?.voice_model_id || data.identity?.voice_model_id,
        voice_display_name: data.voice_display_name || data.avatar_session?.voice_display_name || data.identity?.display_name,
        primary_voice_ready: Boolean(data.primary_voice_ready ?? data.identity?.primary_voice_ready ?? true),
        male_default_boot_voice_allowed: Boolean(data.male_default_boot_voice_allowed),
        fallback_used: Boolean(data.fallback_used),
        identity: data.identity,
        avatar_session: data.avatar_session,
        tts_status: data.tts_status,
      };
    } catch (err) {
      try {
        return await invokeEdgeFunction<VoiceResponse>("voice", { action: "speak", text, voice });
      } catch (edgeErr) {
        return { success: false, fallback: true, error: String(edgeErr || err) };
      }
    }
  },

  async getIdentity(): Promise<VoiceIdentity> {
    try {
      const { data } = await tryDirectEndpoints<any>(["/api/voice/identity"], { method: "GET" });
      return (data.identity || data) as VoiceIdentity;
    } catch (error) {
      return {
        ok: true,
        voice_model_id: "SarahVoice_v1",
        voice_identity: "SarahMemory Speaking",
        display_name: "SarahMemory Voice",
        engine: "sarahvoice",
        primary_voice_ready: true,
        male_default_boot_voice_allowed: false,
      };
    }
  },

  async getStatus(): Promise<Record<string, any>> {
    try {
      const { data } = await tryDirectEndpoints<any>(["/api/voice/status"], { method: "GET" });
      return data || {};
    } catch (error) {
      const identity = await this.getIdentity();
      return { ok: true, identity, engines: { sarahvoice: true } };
    }
  },

  async transcribe(audioBase64: string): Promise<VoiceResponse> {
    try {
      const { data } = await tryDirectEndpoints<any>(["/api/voice", "/api/voice/transcribe", "/api/stt", "/stt"], {
        method: "POST",
        body: JSON.stringify({ action: "transcribe", audio: audioBase64 }),
      });

      const success = isTruthySuccess(data) || Boolean(data.text);
      return { success, text: data.text, fallback: false, error: data.error };
    } catch (err) {
      try {
        return await invokeEdgeFunction<VoiceResponse>("voice", { action: "transcribe", audio: audioBase64 });
      } catch (edgeErr) {
        return { success: false, fallback: true, error: String(edgeErr || err) };
      }
    }
  },

  async listVoices(): Promise<VoiceOption[]> {
    try {
      const { data } = await tryDirectEndpoints<any>(
        ["/get_available_voices", "/api/voice", "/api/voices", "/voices"],
        {
          method: "GET",
        },
      );
      // /api/voice GET might not exist; normalize handles any shape
      const voices = normalizeVoices(data);
      if (!voices.some((v) => v.id === "sarahvoice" || v.primary)) {
        voices.unshift({ id: "sarahvoice", name: "SarahMemory Voice", language: "en-US", gender: "female", primary: true, voice_identity: "SarahMemory Speaking", voice_model_id: "SarahVoice_v1", engine: "sarahvoice" });
      }
      return voices;
    } catch (error) {
      console.warn("[Voice] Failed to get voices from backend:", error);
      try {
        const response = await invokeEdgeFunction<VoiceResponse>("voice", { action: "list_voices" });
        return response.voices || [];
      } catch {
        return [];
      }
    }
  },

  async setActiveVoice(voiceId: string): Promise<VoiceResponse> {
    try {
      const { data } = await tryDirectEndpoints<any>(["/api/voice", "/api/voice/set", "/set_user_setting"], {
        method: "POST",
        body: JSON.stringify({ action: "set_voice", voice: voiceId, key: "voice_profile", value: voiceId }),
      });
      return { success: isTruthySuccess(data), fallback: false, error: data?.error };
    } catch (err) {
      try {
        return await invokeEdgeFunction<VoiceResponse>("voice", { action: "set_voice", voice: voiceId });
      } catch (edgeErr) {
        return { success: false, fallback: true, error: String(edgeErr || err) };
      }
    }
  },

  async previewVoice(voiceId: string): Promise<VoiceResponse> {
    try {
      const { data } = await tryDirectEndpoints<any>(["/api/voice", "/api/voice/preview", "/voice/preview"], {
        method: "POST",
        body: JSON.stringify({ action: "preview", voice: voiceId }),
      });
      return {
        success: isTruthySuccess(data) || Boolean(data.audio_url || data.audio_base64),
        audio_url: data.audio_url,
        audio_base64: data.audio_base64,
        fallback: false,
        error: data.error,
        server_tts_started: Boolean(data.server_tts_started),
        browser_fallback_required: Boolean(data.browser_fallback_required),
        voice_identity: data.voice_identity,
        voice_model_id: data.voice_model_id,
      };
    } catch (err) {
      try {
        return await invokeEdgeFunction<VoiceResponse>("voice", { action: "preview", voice: voiceId });
      } catch (edgeErr) {
        return { success: false, fallback: true, error: String(edgeErr || err) };
      }
    }
  },
};

// ============================================================================
// AVATAR API (canonical: /api/avatar with {action:...})
// ============================================================================

export const avatarApi = {
  async getState(detail: "full" | "lite" = "full"): Promise<AvatarState> {
    try {
      const endpoint = detail === "lite" ? "/api/avatar/state?detail=lite" : "/api/avatar/state";
      const { data } = await tryDirectEndpoints<any>([endpoint], {
        method: "POST",
        body: JSON.stringify({ action: "get_state", detail }),
      });
      return (
        data?.state || data || {
          mode: "avatar_2d",
          expression: "neutral",
          speaking: false,
          listening: false,
        }
      );
    } catch {
      const response = await invokeEdgeFunction<AvatarResponse>("avatar", { action: "get_state" });
      return (
        response.state || {
          mode: "avatar_2d",
          expression: "neutral",
          speaking: false,
          listening: false,
        }
      );
    }
  },

  async getLiteState(): Promise<AvatarState> {
    return avatarApi.getState("lite");
  },

  async setMode(mode: AvatarState["mode"]): Promise<AvatarResponse> {
    try {
      const { data } = await tryDirectEndpoints<any>(["/api/avatar/mode"], {
        method: "POST",
        body: JSON.stringify({ action: "set_mode", mode }),
      });
      return { success: isTruthySuccess(data), ...data };
    } catch {
      return invokeEdgeFunction<AvatarResponse>("avatar", { action: "set_mode", mode });
    }
  },

  async setExpression(expression: string): Promise<AvatarResponse> {
    try {
      const { data } = await tryDirectEndpoints<any>(["/api/avatar/emotion"], {
        method: "POST",
        body: JSON.stringify({ action: "set_expression", expression }),
      });
      return { success: isTruthySuccess(data), ...data };
    } catch {
      return invokeEdgeFunction<AvatarResponse>("avatar", { action: "set_expression", expression });
    }
  },

  async triggerAnimation(animation: string): Promise<AvatarResponse> {
    try {
      const { data } = await tryDirectEndpoints<any>(["/api/avatar/event"], {
        method: "POST",
        body: JSON.stringify({ event: "animation", current_action: animation, animation }),
      });
      return { success: isTruthySuccess(data), ...data };
    } catch {
      return invokeEdgeFunction<AvatarResponse>("avatar", { action: "trigger_animation", animation });
    }
  },

  async setSpeaking(speaking: boolean): Promise<void> {
    try {
      await tryDirectEndpoints<any>(["/api/avatar/speaking"], {
        method: "POST",
        body: JSON.stringify({ action: "speaking", speaking }),
      });
    } catch {
      await invokeEdgeFunction<AvatarResponse>("avatar", { action: "speaking", speaking });
    }
  },

  async setListening(listening: boolean): Promise<void> {
    try {
      await tryDirectEndpoints<any>(["/api/avatar/listening"], {
        method: "POST",
        body: JSON.stringify({ action: "listening", listening }),
      });
    } catch {
      await invokeEdgeFunction<AvatarResponse>("avatar", { action: "listening", listening });
    }
  },

  async setAppearance(description: string): Promise<AvatarResponse> {
    try {
      const { data } = await tryDirectEndpoints<any>(["/api/avatar/state/live"], {
        method: "POST",
        body: JSON.stringify({ event: "appearance", current_action: "appearance_update", appearance: description }),
      });
      return { success: isTruthySuccess(data), ...data };
    } catch {
      return invokeEdgeFunction<AvatarResponse>("avatar", { action: "set_appearance", description });
    }
  },
};

// ============================================================================
// DIALER API (canonical local routes: /api/comm/voip/*)
// ============================================================================

export const dialerApi = {
  async checkAvailability(): Promise<DialerResponse> {
    try {
      const data: any = await directCall("/api/comm/voip/capabilities", { method: "GET" });
      return {
        success: data?.ok !== false,
        available: Boolean(data?.available || data?.enabled || data?.capabilities?.available),
        message: data?.message || data?.status || data?.reason || "VoIP control surface checked.",
        ...data,
      };
    } catch (error) {
      console.error("[API] VoIP capability check failed:", error);
      return { available: false, success: false, message: "Local VoIP backend unavailable" };
    }
  },

  async initiateCall(target: { number?: string; ip_address?: string; room_id?: string }): Promise<DialerResponse> {
    try {
      const data: any = await directCall("/api/comm/voip/call/start", {
        method: "POST",
        body: JSON.stringify({
          ...target,
          target: target.number || target.ip_address || target.room_id || "",
          source: "webui_dialer",
        }),
      });
      const call = data?.call || data?.data?.call;
      return { ...data, success: data?.ok === true && Boolean(call?.call_id), call_id: call?.call_id, status: call?.status };
    } catch (error) {
      console.error("[API] Start call failed:", error);
      return { success: false, available: false, message: "Local VoIP start route unavailable" };
    }
  },

  async endCall(callId?: string): Promise<DialerResponse> {
    try {
      const data: any = await directCall("/api/comm/voip/call/update", {
        method: "POST",
        body: JSON.stringify({ call_id: callId || "active", status: "ended", source: "webui_dialer" }),
      });
      return { ...data, success: data?.ok === true && Number(data?.updated) > 0 };
    } catch (error) {
      console.error("[API] End call failed:", error);
      return { success: false, message: "Local VoIP update route unavailable" };
    }
  },
};

// ============================================================================
// RANKING API (canonical: /api/ranking with {action:...})
// ============================================================================

export const rankingApi = {
  async submitSession(sessionId: string, metrics: Record<string, unknown>, userId?: string): Promise<RankingResponse> {
    try {
      const { data } = await tryDirectEndpoints<any>(["/api/ranking", "/api/ranking/submit", "/ranking"], {
        method: "POST",
        body: JSON.stringify({ action: "submit_session", session_id: sessionId, metrics, user_id: userId }),
      });
      return { success: isTruthySuccess(data), ...data };
    } catch {
      return invokeEdgeFunction<RankingResponse>("ranking", {
        action: "submit_session",
        session_id: sessionId,
        metrics,
        user_id: userId,
      });
    }
  },

  async getStats(userId: string): Promise<RankingResponse> {
    try {
      const { data } = await tryDirectEndpoints<any>(["/api/ranking", "/api/ranking/stats", "/ranking"], {
        method: "POST",
        body: JSON.stringify({ action: "get_stats", user_id: userId }),
      });
      return { success: isTruthySuccess(data), ...data };
    } catch {
      return invokeEdgeFunction<RankingResponse>("ranking", { action: "get_stats", user_id: userId });
    }
  },
};

// ============================================================================
// MEDIA API (edge proxied through sarah-api)
// ============================================================================

// Named binding makes an inconsistent UI source build fail at compile/link time,
// rather than discovering the missing method after the operator starts a job.
export async function generateCreativeImageJob(payload: Record<string, unknown>, signal?: AbortSignal): Promise<any> {
  if(typeof File!=="undefined" && payload.seed_image instanceof File)
    return sendSeedForm("/api/creative/image",payload,signal);
  return directCall("/api/creative/image", { method: "POST", signal, timeoutMs: 900000,
    redirect: "error", allowStatuses: [400,401,403,409,413,422,423,429,500,503],
    body: JSON.stringify(payload) });
}

export const mediaApi = {
  createJobId(prefix = "mediajob"): string {
    const token = globalThis.crypto?.randomUUID?.() || `${Date.now().toString(36)}_${Math.random().toString(36).slice(2)}`;
    return `${prefix}_${token}`.replace(/[^a-zA-Z0-9._-]+/g, "_").slice(0, 128);
  },

  async capabilities(): Promise<any> {
    return directCall<any>("/api/media/capabilities", { method: "GET" });
  },

  async render(kind: "image" | "music" | "video" | "audio", payload: Record<string, unknown>): Promise<MediaResponse> {
    const data: any = await directCall("/api/media/job/render", {
      method: "POST",
      body: JSON.stringify({ kind, ...payload }),
    });
    return data as MediaResponse;
  },

  generateImageJob: generateCreativeImageJob,

  async renderWanVideo(payload:Record<string,unknown>,signal?:AbortSignal){
    if(!isDirectFileBridge()) throw Error("Open the local Bridge for Wan generation.");
    return directCall("/api/media/job/render",{method:"POST",signal,timeoutMs:1800000,body:JSON.stringify(payload)});
  },
  async renderFileVideo(payload:Record<string,unknown>,parts:FormData,signal?:AbortSignal){
    parts.append("payload",JSON.stringify(payload));
    return sendFileForm("/api/media/job/render",parts,signal);
  },

  async listImageOutputs(offset=0,limit=12):Promise<CreativeImagePage> {
    return directCall<CreativeImagePage>(`/api/media/job/images?offset=${encodeURIComponent(offset)}&limit=${encodeURIComponent(limit)}`,{method:"GET",redirect:"error",allowStatuses:[400,401,403,503]});
  },
  async avatarEvolutionStatus(signal?:AbortSignal):Promise<AvatarEvolutionStatus> {
    return directCall("/api/creative/image/reference?avatar_evolution=1",{method:"GET",signal,redirect:"error",cache:"no-store",timeoutMs:10000,allowStatuses:[400,401,403,409,503]});
  },
  async avatarEvolutionAction(payload:{avatar_action:"start";consent:true;model:string}|{avatar_action:"cancel";job_id:string}):Promise<AvatarEvolutionResponse> {
    return directCall("/api/creative/image/reference",{method:"POST",redirect:"error",cache:"no-store",timeoutMs:15000,allowStatuses:[400,401,403,409,413,503],body:JSON.stringify(payload)});
  },
  avatarEvolutionArtifactUrl(jobId:string,artifact:"avatar.glb"|"comparison.png"|"reference_detail.png",apply=false):string {
    const origin=new URL(getApiBase(),window.location.href);
    if(origin.origin!==window.location.origin||!["127.0.0.1","localhost","[::1]"].includes(origin.hostname)||origin.pathname!=="/"||origin.username||origin.password||!/^avevo_[a-f0-9]{32}$/.test(jobId))throw Error("Requires an authorized local avatar candidate.");
    return origin.origin+"/api/creative/image/reference?avatar_evolution="+encodeURIComponent(jobId)+"&artifact="+encodeURIComponent(artifact)+(apply?"&apply=1":"");
  },
  async directoryStudyStatus():Promise<any> {
    return directCall("/api/creative/image/reference?background=1",{method:"GET",redirect:"error",allowStatuses:[400,401,403,409,503]});
  },
  async directoryStudyAction(payload:{library_action:"start"|"rescan"|"pause"|"browse";root?:string;consent?:true;semantic?:boolean}):Promise<any>{
    return directCall("/api/creative/image/reference",{method:"POST",redirect:"error",timeoutMs:payload.library_action==="browse"?300000:15000,allowStatuses:[400,401,403,409,413,503],body:JSON.stringify(payload)});
  },
  async assetObservationPage(offset=0):Promise<any>{
    return directCall("/api/creative/image/reference?assets=1&offset="+encodeURIComponent(offset),{method:"GET",redirect:"error",cache:"no-store",allowStatuses:[400,401,403,409,503]});
  },
  async studioMeshStatus():Promise<any>{
    return directCall("/api/creative/image/reference?mesh=list",{method:"GET",redirect:"error",cache:"no-store",allowStatuses:[400,401,403,409,503]});
  },
  async studioMeshAction(payload:{mesh_action:"start";consent:true;mode:"procedural";kind:string}|{mesh_action:"start";consent:true;mode:"neural";source_image:CreativeImageReference}|{mesh_action:"cancel";job_id:string}):Promise<any>{
    return directCall("/api/creative/image/reference",{method:"POST",redirect:"error",timeoutMs:30000,cache:"no-store",allowStatuses:[400,401,403,409,413,503],body:JSON.stringify(payload)});
  },
  studioMeshArtifactUrl(id:string,artifact:"model.glb"|"blueprint.svg"|"blueprint.json"="model.glb"):string{
    const base=new URL(getApiBase()||window.location.origin,window.location.href);
    if(base.origin!==window.location.origin||!["127.0.0.1","localhost","[::1]"].includes(base.hostname)||!/^mesh_[a-f0-9]{32}$/.test(id))throw Error("Local mesh access required");
    return base.origin+"/api/creative/image/reference?mesh="+encodeURIComponent(id)+"&artifact="+encodeURIComponent(artifact);
  },
  async listVisualReferences(offset=0):Promise<any> {
    return directCall("/api/creative/image/reference?offset="+encodeURIComponent(offset),{method:"GET",redirect:"error",allowStatuses:[400,401,403,409,503]});
  },
  async studyImageReference(payload: {prompt:string;seed_image?:string|File;source_image?:CreativeImageReference;capture_current_view?:true}):Promise<any> {
    if(typeof File!=="undefined" && payload.seed_image instanceof File)
      return sendSeedForm("/api/creative/image/reference",payload);
    return directCall("/api/creative/image/reference",{method:"POST",timeoutMs:180000,redirect:"error",
      allowStatuses:[400,401,403,409,413,503],body:JSON.stringify(payload)});
  },

  async generateImage(prompt: string, options?: { count?: number; style?: string }): Promise<MediaResponse> {
    return this.render("image", { prompt, style: options?.style });
  },

  async generateMusic(prompt: string, options?: { duration?: number; genre?: string }): Promise<MediaResponse> {
    return this.render("music", { prompt, duration: options?.duration || 30, style: options?.genre });
  },

  async generateVideo(prompt: string, options?: { duration?: number; style?: string }): Promise<MediaResponse> {
    return this.render("video", { prompt, duration: options?.duration || 5, style: options?.style });
  },

  async getJobStatus(jobId: string): Promise<MediaResponse> {
    return directCall<MediaResponse>(`/api/media/job/status?job_id=${encodeURIComponent(jobId)}`, { method: "GET" });
  },

  async cancelJob(jobId: string, kind?: string, reason = "user_requested_stop"): Promise<MediaResponse> {
    return directCall<MediaResponse>("/api/media/job/cancel", {
      method: "POST",
      body: JSON.stringify({ job_id: jobId, kind, reason }),
    });
  },

  async stopVoice(clearQueue = true): Promise<MediaResponse> {
    return directCall<MediaResponse>("/api/media/voice/stop", {
      method: "POST",
      body: JSON.stringify({ clear_queue: clearQueue }),
    });
  },

  async download(jobId: string, filename = ""): Promise<{ url: string }> {
    const suffix = filename ? `&filename=${encodeURIComponent(filename)}` : "";
    return { url: `/api/media/job/download?job_id=${encodeURIComponent(jobId)}${suffix}` };
  },

  async saveToDataset(_mediaId: string, _dataset?: string): Promise<{ success: boolean }> {
    return { success: false };
  },

  async listRecent(_type?: "image" | "music" | "video"): Promise<MediaResponse> {
    return { success: false, status: "unavailable" } as any;
  },
};

// ============================================================================
// QA / CONVERSATIONS API
// ============================================================================

function normalizeConversationSummary(item: any): Conversation {
  const id = String(item?.id ?? item?.conversation_id ?? item?.thread_id ?? "");
  const preview = String(item?.preview ?? item?.title ?? item?.last_message ?? "");
  const timestamp = String(item?.timestamp ?? item?.updated_at ?? item?.created_at ?? new Date().toISOString());
  const messageCount = Number(item?.message_count ?? item?.messageCount ?? item?.count ?? 0);

  return {
    id,
    title: String(item?.title ?? preview.slice(0, 40) ?? "Conversation") || "Conversation",
    preview,
    timestamp,
    message_count: Number.isFinite(messageCount) ? messageCount : 0,
  };
}

function normalizeConversationMessages(messages: any[]): Conversation["messages"] {
  return messages.map((m) => {
    const rawRole = String(m?.role ?? m?.sender ?? "").trim().toLowerCase();
    const role = ["user", "assistant", "system"].includes(rawRole)
      ? rawRole
      : rawRole.startsWith("u")
        ? "user"
        : "assistant";
    return {
      role,
      content: String(m?.content ?? m?.text ?? m?.message ?? m?.user_input ?? m?.response ?? ""),
      timestamp: m?.timestamp ?? m?.created_at ?? undefined,
    };
  });
}

export const qaApi = {
  async listConversations(date?: string): Promise<{ conversations: Conversation[]; total: number }> {
    const query = date ? `?date=${encodeURIComponent(date)}` : "";

    try {
      const result = await directCall<{ conversations?: any[]; total?: number }>(
        `/api/conversations${query}`,
        { method: "GET", timeoutMs: 8000 },
      );
      const conversations = (result.conversations || [])
        .map(normalizeConversationSummary)
        .filter((c) => c.id);
      return { conversations, total: Number(result.total ?? conversations.length) };
    } catch (primaryError) {
      try {
        const result = await directCall<{ threads: Array<{ id: string; timestamp: string; preview: string }> }>(
          `/get_chat_threads_by_date${query}`,
          { method: "GET", timeoutMs: 8000 },
        );
        const conversations = (result.threads || [])
          .map(normalizeConversationSummary)
          .filter((c) => c.id);
        return { conversations, total: conversations.length };
      } catch (legacyError) {
        console.error("[API] List conversations failed:", primaryError, legacyError);
        return { conversations: [], total: 0 };
      }
    }
  },

  async getConversation(id: string): Promise<Conversation | null> {
    try {
      const result = await directCall<{ id?: string; messages?: any[] }>(
        `/api/conversations/${encodeURIComponent(id)}`,
        { method: "GET", timeoutMs: 8000 },
      );
      const messages = normalizeConversationMessages(result.messages || []);
      return {
        id,
        title: "Conversation",
        preview: messages?.[0]?.content || "",
        timestamp: new Date().toISOString(),
        message_count: messages?.length || 0,
        messages,
      };
    } catch (primaryError) {
      try {
        const result = await directCall<Array<{ role: string; text: string; meta?: string }>>(
          `/get_conversation_by_id?id=${encodeURIComponent(id)}`,
          { method: "GET", timeoutMs: 8000 },
        );
        const messages = normalizeConversationMessages(result || []);
        return {
          id,
          title: "Conversation",
          preview: messages?.[0]?.content || "",
          timestamp: new Date().toISOString(),
          message_count: messages?.length || 0,
          messages,
        };
      } catch (legacyError) {
        console.error("[API] Get conversation failed:", primaryError, legacyError);
        return null;
      }
    }
  },

  async deleteConversation(_id: string): Promise<{ success: boolean }> {
    return { success: true };
  },
};

// ============================================================================
// REMINDERS / CONTACTS / SETTINGS (legacy endpoints)
// ============================================================================

export const remindersApi = {
  async list(): Promise<{ reminders: Reminder[] }> {
    try {
      const result: any = await directCall("/api/comm/reminders/list", { method: "GET" });
      const reminders = (result.reminders || result.data?.reminders || []).map((r: any) => ({
        id: String(r.id || r.reminder_id || r.uuid || Date.now()),
        title: r.title || r.text || "",
        description: r.description || r.body || "",
        time: r.time || r.due_date || (r.due_ts ? new Date(Number(r.due_ts) * 1000).toISOString() : undefined),
        due_date: r.due_date || (r.due_ts ? new Date(Number(r.due_ts) * 1000).toISOString() : undefined),
        dueDate: new Date(r.due_date || (r.due_ts ? Number(r.due_ts) * 1000 : Date.now())),
        completed: Boolean(r.completed || r.is_completed || r.status === "completed" || r.status === "done"),
        priority: r.priority || "medium",
      }));
      return { reminders };
    } catch (error) {
      console.error("[API] Get reminders failed:", error);
      return { reminders: [] };
    }
  },

  async create(reminder: Omit<Reminder, "id">): Promise<{ reminder: Reminder }> {
    const payload: any = {
      title: reminder.title,
      body: reminder.description || (reminder as any).note || "",
      due_date: (reminder as any).time || (reminder as any).due_date || reminder.dueDate,
      priority: reminder.priority || "medium",
      source: "webui_reminders",
    };
    const result: any = await directCall("/api/comm/reminders/save", { method: "POST", body: JSON.stringify(payload) });
    const r = result.reminder || result.data?.reminder || payload;
    return { reminder: { ...reminder, id: String(r.id || r.reminder_id || Date.now()), completed: false } as Reminder };
  },

  async update(id: string, updates: Partial<Reminder>): Promise<{ reminder: Reminder }> {
    const payload: any = { reminder_id: id, ...updates, source: "webui_reminders" };
    const result: any = await directCall("/api/comm/reminders/save", { method: "POST", body: JSON.stringify(payload) });
    const r = result.reminder || result.data?.reminder || payload;
    return { reminder: { id, title: r.title || updates.title || "", description: r.body || updates.description || "", dueDate: new Date(r.due_date || r.due_ts || Date.now()), completed: Boolean(r.completed || updates.completed), priority: r.priority || updates.priority || "medium" } };
  },

  async delete(id: string): Promise<{ success: boolean }> {
    try {
      const result: any = await directCall("/api/comm/reminders/delete", { method: "POST", body: JSON.stringify({ reminder_id: id }) });
      return { success: result?.ok !== false };
    } catch (error) {
      console.error("[API] Delete reminder failed:", error);
      return { success: false };
    }
  },

  async complete(id: string): Promise<{ success: boolean }> {
    try {
      await this.update(id, { completed: true } as any);
      return { success: true };
    } catch {
      return { success: false };
    }
  },

  async snooze(id: string, minutes = 60): Promise<{ success: boolean }> {
    try {
      const dueDate = new Date(Date.now() + minutes * 60000);
      await this.update(id, { dueDate } as any);
      return { success: true };
    } catch {
      return { success: false };
    }
  },
};

export const contactsApi = {
  async list(): Promise<{ contacts: Contact[] }> {
    try {
      const result: any = await directCall("/api/comm/contacts/list", { method: "GET" });
      const contacts = (result.contacts || result.data?.contacts || []).map((c: any) => ({
        id: String(c.id || c.contact_id || c.uuid || Date.now()),
        name: c.name || "",
        phone: c.phone || c.number || "",
        number: c.phone || c.number || "",
        email: c.email || "",
        address: c.address || "",
        notes: c.notes || "",
        status: c.status || "offline",
      }));
      return { contacts };
    } catch (error) {
      console.error("[API] Get contacts failed:", error);
      return { contacts: [] };
    }
  },

  async create(contact: Omit<Contact, "id">): Promise<{ contact: Contact }> {
    const result: any = await directCall("/api/comm/contacts/save", {
      method: "POST",
      body: JSON.stringify({ ...contact, source: "webui_contacts" }),
    });
    const c = result.contact || result.data?.contact;
    if (result.ok !== true || !c?.contact_id) throw new Error("Contact save was not verified");
    return { contact: { ...contact, ...c, id: String(c.contact_id) } as Contact };
  },

  async update(id: string, updates: Partial<Contact>): Promise<{ contact: Contact }> {
    const result: any = await directCall("/api/comm/contacts/save", {
      method: "POST",
      body: JSON.stringify({ contact_id: id, ...updates, source: "webui_contacts" }),
    });
    const c = result.contact || result.data?.contact;
    if (result.ok !== true || c?.contact_id !== id) throw new Error("Contact update was not verified");
    return { contact: { ...c, id } as Contact };
  },

  async delete(id: string): Promise<{ success: boolean }> {
    try {
      const result: any = await directCall("/api/comm/contacts/delete", {
        method: "POST",
        body: JSON.stringify({ contact_id: id }),
      });
      return { success: result?.ok !== false };
    } catch (error) {
      console.error("[API] Delete contact failed:", error);
      return { success: false };
    }
  },
};

export const settingsApi = {
  async getVoices(): Promise<VoiceOption[]> {
    try {
      const result = await directCall<any>("/get_available_voices");
      const voices = normalizeVoices(result);
      if (voices.length) return voices;
      if (result?.voices) return normalizeVoices(result.voices);
      return [];
    } catch (error) {
      console.error("[API] Get voices failed:", error);
      return [
        { id: "sarah", name: "Sarah (Default)", language: "en-US", gender: "female" },
        { id: "emma", name: "Emma", language: "en-GB", gender: "female" },
      ];
    }
  },

  async setVoice(voiceId: string): Promise<{ success: boolean }> {
    try {
      await directCall("/set_user_setting", {
        method: "POST",
        body: JSON.stringify({ key: "voice_profile", value: voiceId }),
      });
      return { success: true };
    } catch (error) {
      console.error("[API] Set voice failed:", error);
      return { success: false };
    }
  },

  async getSetting(key: string): Promise<string> {
    try {
      const result = await directCall<{ value: string }>(`/get_user_setting?key=${encodeURIComponent(key)}`);
      return result.value || "";
    } catch {
      return "";
    }
  },

  async setSetting(key: string, value: string): Promise<boolean> {
    try {
      await directCall("/set_user_setting", { method: "POST", body: JSON.stringify({ key, value }) });
      return true;
    } catch {
      return false;
    }
  },

  async getThemes(): Promise<ThemeOption[]> {
    try {
      const result = await directCall<{ root: string; files: string[]; count: number }>("/get_theme_files");
      if (result.files && result.files.length > 0) {
        return result.files
          .filter((f) => f.endsWith(".css"))
          .map((f) => ({
            id: f.replace(".css", "").replace(/\//g, "_"),
            name: f.replace(".css", "").replace(/[-_]/g, " ").replace(/\//g, " - "),
            filename: f,
          }));
      }
      return [
        { id: "default", name: "Default Dark", filename: "default.css" },
        { id: "midnight", name: "Midnight Blue", filename: "midnight.css" },
      ];
    } catch (error) {
      console.error("[API] Get themes failed:", error);
      return [{ id: "default", name: "Default Dark", filename: "default.css" }];
    }
  },

  async setTheme(themeId: string): Promise<{ success: boolean }> {
    try {
      await directCall("/set_user_setting", { method: "POST", body: JSON.stringify({ key: "theme", value: themeId }) });
      return { success: true };
    } catch {
      return { success: false };
    }
  },

  getThemeUrl(filename: string): string {
    return `${config.apiBaseUrl}/api/data/mods/themes/${filename}`;
  },
};

// ============================================================================
// FILES / RESEARCH / META (edge-proxy + direct health)
// ============================================================================

export const filesApi = {
  async uploadAndAnalyze(
    file: File,
    options?: { analyze?: boolean; extractText?: boolean },
  ): Promise<{ success: boolean; analysis?: string; content?: string; media_url?: string }> {
    // Retain the pre-existing hosted adapter on the public UI only.
    // A failed local operation can never fall through to that provider.
    if(window.location.origin==="https://ai.sarahmemory.com"&&!isDirectFileBridge()){
      const base64 = await new Promise<string>((resolve, reject) => {
        const reader = new FileReader();
        reader.onloadend = () => resolve((reader.result as string).split(",")[1]);
        reader.onerror = reject;
        reader.readAsDataURL(file);
      });

      return invokeEdgeFunction("sarah-api", {
        endpoint: "/api/files/analyze",
        method: "POST",
        payload: {
          filename: file.name,
          content: base64,
          type: file.type,
          analyze: options?.analyze ?? true,
          extract_text: options?.extractText ?? true,
        },
      });
    }
    const form=new FormData();
    form.append("file",file,file.name);
    const result=await sendFileForm("/api/files/analyze",form);
    return {...result,analysis:options?.analyze===false?undefined:result.analysis,
            content:options?.extractText===false?undefined:result.content};
  },
};

export const researchApi = {
  async search(
    query: string,
    options?: { depth?: "shallow" | "deep"; sources?: string[] },
  ): Promise<{ results: any[]; summary?: string; sources?: string[] }> {
    return invokeEdgeFunction("sarah-api", {
      endpoint: "/api/research/search",
      method: "POST",
      payload: { query, depth: options?.depth || "shallow", sources: options?.sources },
    });
  },
};

export const metaApi = {
  async getCapabilities(): Promise<BackendCapabilities> {
    try {
      const result = await invokeEdgeFunction<any>("sarah-api", { endpoint: "/api/meta/capabilities", method: "GET" });
      if (result?.fallback) return getDefaultCapabilities();
      return result as BackendCapabilities;
    } catch {
      return getDefaultCapabilities();
    }
  },

  async getVersion(): Promise<{ version: string; updated_at?: string }> {
    try {
      const result = await invokeEdgeFunction<any>("sarah-api", { endpoint: "/api/version", method: "GET" });
      return result;
    } catch {
      return { version: "unknown" };
    }
  },

  async healthCheck(): Promise<{ status: string; ok?: boolean; services?: Record<string, boolean> }> {
    try {
      const result = await directCall<{ ok: boolean; status?: string; version?: string }>("/api/health", {
        method: "GET",
      });
      return { status: result.ok ? "ok" : "error", ok: result.ok };
    } catch (error) {
      console.warn("[Health] Direct call failed:", error);
      try {
        return await invokeEdgeFunction<any>("sarah-api", { endpoint: "/api/health", method: "GET" });
      } catch {
        return { status: "unavailable" };
      }
    }
  },
};

function getDefaultCapabilities(): BackendCapabilities {
  return {
    version: "9.0.0",
    features: ["chat", "voice", "avatar", "reminders", "contacts"],
    tools: [
      { id: "chat", name: "Chat", description: "Conversational AI", enabled: true },
      { id: "voice", name: "Voice", description: "Text-to-speech and transcription", enabled: true },
      { id: "avatar", name: "Avatar", description: "AI avatar with expressions", enabled: true },
    ],
    avatar_modes: ["avatar_2d", "avatar_3d"],
    avatar_actions: ["wave", "walk", "sit", "idle", "think"],
    media_types: ["image", "music", "video"],
    voice_engines: ["default"],
  };
}


export const visionApi = {
  async policy(): Promise<any> {
    return directCall<any>("/api/vision/policy", { method: "GET" });
  },

  async frameStatus(): Promise<VisionFrameStatus> {
    return directCall<VisionFrameStatus>("/api/vision/frame/status", { method: "GET" });
  },

  async frameLatest(): Promise<VisionFrameLatestResponse> {
    return directCall<VisionFrameLatestResponse>("/api/vision/frame/latest", { method: "GET" });
  },

  async hudStatus(): Promise<any> {
    return directCall<any>("/api/vision/hud/status", { method: "GET" });
  },

  async hudPacket(): Promise<{ ok: boolean; hud_packet?: VisionHudPacket; source?: string; [key: string]: any }> {
    return directCall<{ ok: boolean; hud_packet?: VisionHudPacket; source?: string; [key: string]: any }>("/api/vision/hud/packet", { method: "GET" });
  },

  async submitFrame(
    dataUrl: string,
    options?: { source?: string; width?: number; height?: number; analyze?: boolean; question?: string; ts?: number },
  ): Promise<VisionFrameSubmitResponse> {
    return directCall<VisionFrameSubmitResponse>("/api/vision/frame/submit", {
      method: "POST",
      body: JSON.stringify({
        imageBase64: dataUrl,
        data_url: dataUrl,
        source: options?.source || "frontend_frame_submit",
        width: options?.width,
        height: options?.height,
        mime: "image/jpeg",
        analyze: Boolean(options?.analyze),
        question: options?.question || "VR HUD observation pass",
        ts: options?.ts || Date.now(),
      }),
    });
  },

  async analyzeFrame(dataUrl: string, question = "VR HUD observation pass", learningAllowed = false): Promise<VisionFrameSubmitResponse> {
    return directCall<VisionFrameSubmitResponse>("/api/vision/analyze", {
      method: "POST",
      body: JSON.stringify({
        imageBase64: dataUrl,
        data_url: dataUrl,
        question,
        learning_allowed: Boolean(learningAllowed),
        source: "vision_screen_analyze",
        ts: Date.now(),
      }),
    });
  },
};


export const vrApi = {
  async status(refresh = false): Promise<VrRuntimeResponse> {
    return directCall<VrRuntimeResponse>(`/api/vr/status?refresh=${refresh ? "1" : "0"}`, { method: "GET" });
  },

  async probe(): Promise<VrRuntimeResponse> {
    return directCall<VrRuntimeResponse>("/api/vr/probe", { method: "POST", body: JSON.stringify({}) });
  },

  async start(options: Record<string, unknown> = {}): Promise<VrRuntimeResponse> {
    return directCall<VrRuntimeResponse>("/api/vr/start", {
      method: "POST",
      body: JSON.stringify({
        mirror_preview: true,
        headset_surface: true,
        auto_start_on_headset_connected: true,
        auto_stop_on_headset_disconnected: true,
        ...options,
      }),
    });
  },

  async stop(reason = "frontend_stop"): Promise<VrRuntimeResponse> {
    return directCall<VrRuntimeResponse>("/api/vr/stop", {
      method: "POST",
      body: JSON.stringify({ reason }),
    });
  },
};

export const devBridgeApi = {
  async status(): Promise<DevBridgeStatusResponse> {
    return directCall<DevBridgeStatusResponse>("/api/devbridge/status", { method: "GET" });
  },

  async repairSummary(): Promise<DevBridgeRepairSummaryResponse> {
    return directCall<DevBridgeRepairSummaryResponse>("/api/devbridge/repair-summary", { method: "GET" });
  },

  async repairTickets(): Promise<any> {
    return directCall<any>("/api/devbridge/repair-tickets", { method: "GET" });
  },

  async repairBatches(): Promise<any> {
    return directCall<any>("/api/devbridge/repair-batches", { method: "GET" });
  },

  async cmdTickets(): Promise<any> {
    return directCall<any>("/api/devbridge/cmd-tickets", { method: "GET" });
  },

  async processCmdTickets(limit = 50, dryRun = false): Promise<any> {
    return directCall<any>("/api/devbridge/cmd-tickets/process", {
      method: "POST",
      body: JSON.stringify({ limit, dry_run: dryRun }),
    });
  },
};

export const governanceApi = {
  async get(domain: "net" | "net2" | "comm" | "media" | "drivers" | "store" | "browser"): Promise<GovernanceResponse> {
    const routeMap: Record<string, string> = {
      net: "/api/net/governance",
      net2: "/api/net2/governance",
      comm: "/api/comm/governance",
      media: "/api/media/governance",
      drivers: "/api/drivers/governance",
      store: "/api/store/governance",
      browser: "/api/browser/governance",
    };
    return directCall<GovernanceResponse>(routeMap[domain], { method: "GET" });
  },

  async all(): Promise<Record<string, GovernanceResponse | { ok: false; error: string }>> {
    const domains = ["net", "net2", "comm", "media", "drivers", "store", "browser"] as const;
    const entries = await Promise.all(
      domains.map(async (domain) => {
        try {
          return [domain, await this.get(domain)] as const;
        } catch (error: any) {
          return [domain, { ok: false, error: String(error?.message || error) }] as const;
        }
      })
    );
    return Object.fromEntries(entries);
  },

  async addonCandidates(): Promise<any> {
    return directCall<any>("/api/store/addons/candidates", { method: "GET" });
  },

  async driverManifestAudit(): Promise<any> {
    return directCall<any>("/api/drivers/manifest/audit", { method: "GET" });
  },
};

export const commandActionsApi = {
  async approve(pendingActionId?: string | null): Promise<ChatResponse> {
    // A missing identifier must never approve the server's latest unrelated action.
    if (!String(pendingActionId || "").trim()) throw new Error("pending_action_id_required");
    const data: any = await directCall("/api/actions/approve", {
      method: "POST",
      body: JSON.stringify({ pending_action_id: pendingActionId || "" }),
    });
    return normalizeCommandResponse(data);
  },

  async deny(pendingActionId?: string | null): Promise<ChatResponse> {
    if (!String(pendingActionId || "").trim()) throw new Error("pending_action_id_required");
    const data: any = await directCall("/api/actions/deny", {
      method: "POST",
      body: JSON.stringify({ pending_action_id: pendingActionId || "" }),
    });
    return normalizeCommandResponse(data);
  },

  async resume(pendingActionId: string, approved = true): Promise<ChatResponse> {
    if (!String(pendingActionId || "").trim()) throw new Error("pending_action_id_required");
    const data: any = await directCall("/api/actions/resume", {
      method: "POST",
      body: JSON.stringify({ pending_action_id: pendingActionId, approved }),
    });
    return normalizeCommandResponse(data);
  },

  async resolve(action: string, payload: Record<string, any> = {}): Promise<ChatResponse> {
    const data: any = await directCall("/api/actions/resolve", {
      method: "POST",
      body: JSON.stringify({ action, ...payload }),
    });
    return normalizeCommandResponse(data);
  },

  async pending(threadId = ""): Promise<any> {
    const suffix = threadId ? `?thread_id=${encodeURIComponent(threadId)}` : "";
    return directCall(`/api/actions/pending${suffix}`, { method: "GET" });
  },
};

export const commandTasksApi = {
  async list(): Promise<any> {
    return directCall("/api/tasks", { method: "GET" });
  },

  async get(taskId: string): Promise<any> {
    return directCall(`/api/tasks/${encodeURIComponent(taskId)}`, { method: "GET" });
  },

  async pause(taskId: string): Promise<any> {
    return directCall(`/api/tasks/${encodeURIComponent(taskId)}/pause`, { method: "POST", body: JSON.stringify({}) });
  },

  async resume(taskId: string): Promise<any> {
    return directCall(`/api/tasks/${encodeURIComponent(taskId)}/resume`, { method: "POST", body: JSON.stringify({}) });
  },

  async cancel(taskId: string): Promise<any> {
    return directCall(`/api/tasks/${encodeURIComponent(taskId)}/cancel`, { method: "POST", body: JSON.stringify({}) });
  },
};

export const commandCapabilitiesApi = {
  async list(): Promise<any> {
    return directCall("/api/capabilities", { method: "GET" });
  },
};

function normalizeCommandResponse(data: any): ChatResponse {
  const reply = data?.reply ?? data?.content ?? data?.response ?? data?.presentation_reply ?? "";
  return {
    ok: data?.ok === false ? false : Boolean(isTruthySuccess(data) || data?.ok),
    blocked: Boolean(data?.blocked),
    reason: data?.reason ?? data?.error ?? null,
    reply,
    content: String(reply || data?.error || ""),
    source: "sarah_backend",
    response_type: data?.response_type || data?.meta?.response_type,
    chips: Array.isArray(data?.chips) ? data.chips : Array.isArray(data?.meta?.chips) ? data.meta.chips : [],
    pending_action_id: data?.pending_action_id || data?.meta?.pending_action_id || null,
    mission_id: data?.mission_id || data?.meta?.mission_id || null,
    task_id: data?.task_id || data?.task?.task_id || data?.meta?.task?.task_id,
    task: data?.task || data?.meta?.task,
    tasks: Array.isArray(data?.tasks) ? data.tasks : [],
    pending_actions: Array.isArray(data?.pending_actions) ? data.pending_actions : [],
    capability: data?.capability || data?.meta?.capability,
    actions: Array.isArray(data?.actions) ? data.actions : Array.isArray(data?.ui_actions) ? data.ui_actions : [],
    images: data?.images,
    meta: data?.meta,
  };
}

// ============================================================================
// MODEL MANAGER API
// ============================================================================

export const modelsApi = {
  async managedAcquisitionStatus(): Promise<ManagedAcquisitionStatus> {
    return directCall<ManagedAcquisitionStatus>("/api/models/managed-acquisition", {method: "GET", timeoutMs: 8000});
  },
  async configureManagedAcquisition(config: {action: "enable"; tags: string[]; budget_gib: number; store: string} | {action: "pause"}): Promise<{ok: boolean; error?: string}> {
    return directCall("/api/models/managed-acquisition", {method: "POST", timeoutMs: 20000,
      body: JSON.stringify({...config, user_confirmed: true})});
  },
  async managedLocalStatus(): Promise<ManagedLocalModelStatus> {
    return directCall<ManagedLocalModelStatus>("/api/models/managed-local", { method: "GET", timeoutMs: 8000 });
  },
  async configureManagedLocal(changes: Partial<Omit<ManagedLocalModelPolicy, "pins">>): Promise<{ok: boolean; policy?: ManagedLocalModelPolicy; error?: string}> {
    return directCall("/api/models/managed-local", { method: "POST", timeoutMs: 240000,
      body: JSON.stringify({ changes, user_confirmed: true }) });
  },
  async status(refresh = true): Promise<ModelManagerStatus> {
    return directCall<ModelManagerStatus>(`/api/models/status?refresh=${refresh ? "1" : "0"}`, { method: "GET" });
  },

  async scan(): Promise<ModelManagerStatus> {
    return directCall<ModelManagerStatus>("/api/models/scan", { method: "POST", body: JSON.stringify({}) });
  },

  async select(category: string, modelId: string): Promise<any> {
    return directCall<any>("/api/models/select", {
      method: "POST",
      body: JSON.stringify({ category, model_id: modelId }),
    });
  },

  async classify(
    modelId: string,
    category: string,
    domain = "general",
    adapterType = "",
    displayName = "",
  ): Promise<any> {
    return directCall<any>("/api/models/classify", {
      method: "POST",
      body: JSON.stringify({
        model_id: modelId,
        category,
        domain,
        adapter_type: adapterType,
        display_name: displayName,
      }),
    });
  },

  async verify(modelId: string): Promise<any> {
    return directCall<any>("/api/models/verify", {
      method: "POST",
      body: JSON.stringify({ model_id: modelId }),
    });
  },

  async addExternalPath(path: string): Promise<any> {
    return directCall<any>("/api/models/external-path", {
      method: "POST",
      body: JSON.stringify({ path }),
    });
  },

  async reset(category: string): Promise<any> {
    return directCall<any>("/api/models/reset", {
      method: "POST",
      body: JSON.stringify({ category }),
    });
  },

  async download(category: string, repo: string, modelId = ""): Promise<any> {
    return directCall<any>("/api/models/download", {
      method: "POST",
      body: JSON.stringify({ category, repo, model_id: modelId }),
    });
  },
};


// ============================================================================
// DL ENGINE MODEL WEIGHT API
// ============================================================================

export const dlengineApi = {
  async getWeightProfile(category = "reasoning", modelId = ""): Promise<DlEngineWeightProfileResponse> {
    const qs = new URLSearchParams();
    qs.set("category", category);
    if (modelId) qs.set("model_id", modelId);
    return directCall<DlEngineWeightProfileResponse>(`/api/dlengine/weights?${qs.toString()}`, { method: "GET" });
  },

  async saveWeightProfile(
    category: string,
    modelId: string,
    weights: Partial<DlEngineModelWeights>,
    context: Record<string, unknown> = {},
  ): Promise<DlEngineWeightProfileResponse> {
    return directCall<DlEngineWeightProfileResponse>("/api/dlengine/weights", {
      method: "POST",
      body: JSON.stringify({
        category,
        model_id: modelId,
        context,
        weights,
        source: "frontend:dlengine_model_weight_controller",
      }),
    });
  },

  async resetWeightProfile(category: string, modelId = ""): Promise<DlEngineWeightProfileResponse> {
    return directCall<DlEngineWeightProfileResponse>("/api/dlengine/weights/reset", {
      method: "POST",
      body: JSON.stringify({ category, model_id: modelId }),
    });
  },
};



// ============================================================================
// SMUGCC API
// ============================================================================

export const smugccApi = {
  async status(): Promise<any> { return directCall<any>("/api/smugcc/status", { method: "GET" }); },
  async schema(): Promise<any> { return directCall<any>("/api/smugcc/schema", { method: "GET" }); },
  async compatibility(): Promise<any> { return directCall<any>("/api/smugcc/compatibility", { method: "GET" }); },
  async validate(envelope: Record<string, unknown>): Promise<any> {
    return directCall<any>("/api/smugcc/validate", { method: "POST", body: JSON.stringify({ envelope }) });
  },
  async validateAdapter(declaration: Record<string, unknown>): Promise<any> {
    return directCall<any>("/api/smugcc/adapter/validate", { method: "POST", body: JSON.stringify({ declaration }) });
  },
  async build(payload: Record<string, unknown>): Promise<any> {
    return directCall<any>("/api/smugcc/build", { method: "POST", body: JSON.stringify(payload || {}) });
  },
  async trace(payload: Record<string, unknown>): Promise<any> {
    return directCall<any>("/api/smugcc/trace", { method: "POST", body: JSON.stringify(payload || {}) });
  },
  async stage(payload: Record<string, unknown>): Promise<any> {
    return directCall<any>("/api/smugcc/mission/stage", { method: "POST", body: JSON.stringify(payload || {}) });
  },
  async receipts(): Promise<any> { return directCall<any>("/api/smugcc/receipts", { method: "GET" }); },
  async passports(): Promise<any> { return directCall<any>("/api/smugcc/passports", { method: "GET" }); },
  async quarantine(): Promise<any> { return directCall<any>("/api/smugcc/quarantine", { method: "GET" }); },
};
// ============================================================================
// NAILDE API
// ============================================================================

export interface NaildeApiPacket {
  ok?: boolean;
  error?: string;
  [key: string]: any;
}

export const naildeApi = {
  async status(): Promise<NaildeApiPacket> {
    return directCall<NaildeApiPacket>("/api/nailde/status", { method: "GET" });
  },

  async sdk(): Promise<NaildeApiPacket> {
    return directCall<NaildeApiPacket>("/api/nailde/sdk", { method: "GET" });
  },

  async environment(): Promise<NaildeApiPacket> {
    return directCall<NaildeApiPacket>("/api/nailde/environment", { method: "GET" });
  },

  async toolbox(): Promise<NaildeApiPacket> {
    return directCall<NaildeApiPacket>("/api/nailde/toolbox", { method: "GET" });
  },

  async filesystemStatus(): Promise<NaildeApiPacket> {
    return directCall<NaildeApiPacket>("/api/nailde/filesystem/status", { method: "GET" });
  },

  async filesystemMap(payload: Record<string, unknown> = {}): Promise<NaildeApiPacket> {
    return directCall<NaildeApiPacket>("/api/nailde/filesystem/map", {
      method: "POST",
      body: JSON.stringify(payload || {}),
    });
  },

  async createWorkspace(payload: Record<string, unknown> = {}): Promise<NaildeApiPacket> {
    return directCall<NaildeApiPacket>("/api/nailde/workspaces", {
      method: "POST",
      body: JSON.stringify(payload || {}),
    });
  },

  async files(payload: Record<string, unknown> = {}): Promise<NaildeApiPacket> {
    return directCall<NaildeApiPacket>("/api/nailde/files", {
      method: "POST",
      body: JSON.stringify(payload || {}),
    });
  },

  async codeDraft(payload: Record<string, unknown> = {}): Promise<NaildeApiPacket> {
    return directCall<NaildeApiPacket>("/api/nailde/code/draft", {
      method: "POST",
      body: JSON.stringify(payload || {}),
    });
  },

  async editorValidate(payload: Record<string, unknown> = {}): Promise<NaildeApiPacket> {
    return directCall<NaildeApiPacket>("/api/nailde/editor/validate", {
      method: "POST",
      body: JSON.stringify(payload || {}),
    });
  },

  async editorCreateApplication(payload: Record<string, unknown> = {}): Promise<NaildeApiPacket> {
    return directCall<NaildeApiPacket>("/api/nailde/editor/create-application", {
      method: "POST",
      body: JSON.stringify(payload || {}),
    });
  },

  async settings(payload: Record<string, unknown> = {}): Promise<NaildeApiPacket> {
    const action = String(payload?.action || "load");
    if (action === "load") {
      return directCall<NaildeApiPacket>("/api/nailde/settings", { method: "GET" });
    }
    return directCall<NaildeApiPacket>("/api/nailde/settings", {
      method: "POST",
      body: JSON.stringify(payload || {}),
    });
  },

  async githubPlan(payload: Record<string, unknown> = {}): Promise<NaildeApiPacket> {
    return directCall<NaildeApiPacket>("/api/nailde/github/plan", {
      method: "POST",
      body: JSON.stringify(payload || {}),
    });
  },

  async layout(payload: Record<string, unknown> = {}): Promise<NaildeApiPacket> {
    return directCall<NaildeApiPacket>("/api/nailde/layout", {
      method: "POST",
      body: JSON.stringify(payload || {}),
    });
  },

  async agentMission(payload: Record<string, unknown> = {}): Promise<NaildeApiPacket> {
    return directCall<NaildeApiPacket>("/api/nailde/agent/mission", {
      method: "POST",
      body: JSON.stringify(payload || {}),
    });
  },

  async validateText(payload: Record<string, unknown> = {}): Promise<NaildeApiPacket> {
    return directCall<NaildeApiPacket>("/api/nailde/validate/text", {
      method: "POST",
      body: JSON.stringify(payload || {}),
    });
  },

  async reconcile(payload: Record<string, unknown> = {}): Promise<NaildeApiPacket> {
    return directCall<NaildeApiPacket>("/api/nailde/reconcile", {
      method: "POST",
      body: JSON.stringify(payload || {}),
    });
  },

  async search(payload: Record<string, unknown> = {}): Promise<NaildeApiPacket> {
    return directCall<NaildeApiPacket>("/api/nailde/search", {
      method: "POST",
      body: JSON.stringify(payload || {}),
    });
  },

  async command(payload: Record<string, unknown> = {}): Promise<NaildeApiPacket> {
    return directCall<NaildeApiPacket>("/api/nailde/command", {
      method: "POST",
      body: JSON.stringify(payload || {}),
    });
  },

  async scaffold(payload: Record<string, unknown> = {}): Promise<NaildeApiPacket> {
    return directCall<NaildeApiPacket>("/api/nailde/scaffold", {
      method: "POST",
      body: JSON.stringify(payload || {}),
    });
  },

  async awareness(payload: Record<string, unknown> = {}): Promise<NaildeApiPacket> {
    return directCall<NaildeApiPacket>("/api/nailde/awareness", {
      method: "POST",
      body: JSON.stringify(payload || {}),
    });
  },

  async thoughtLoop(payload: Record<string, unknown> = {}): Promise<NaildeApiPacket> {
    return directCall<NaildeApiPacket>("/api/nailde/thought-loop", {
      method: "POST",
      body: JSON.stringify(payload || {}),
    });
  },

  async weightLabSimulate(payload: Record<string, unknown> = {}): Promise<NaildeApiPacket> {
    return directCall<NaildeApiPacket>("/api/nailde/weightlab/simulate", {
      method: "POST",
      body: JSON.stringify(payload || {}),
    });
  },

  async avatarMessage(payload: Record<string, unknown> = {}): Promise<NaildeApiPacket> {
    return directCall<NaildeApiPacket>("/api/nailde/avatar/message", {
      method: "POST",
      body: JSON.stringify(payload || {}),
    });
  },
};

// ============================================================================
// PROXY API (legacy)
// ============================================================================

export const proxyApi = {
  async call(
    endpoint: string,
    options?: {
      method?: "GET" | "POST" | "PUT" | "DELETE";
      body?: Record<string, unknown>;
      signal?: AbortSignal;
      timeoutMs?: number;
      allowStatuses?: number[];
    },
  ): Promise<unknown> {
    const looksLikeRequestOptions = Boolean(options && ("method" in options || "body" in options || "signal" in options || "timeoutMs" in options || "allowStatuses" in options));
    const method = looksLikeRequestOptions ? (options?.method || "GET") : (options ? "POST" : "GET");
    const payload = looksLikeRequestOptions ? (options?.body || {}) : (options || {});
    const requestOptions: SarahRequestInit = {
      method,
      body: method === "GET" ? undefined : JSON.stringify(payload),
      signal: options?.signal,
      timeoutMs: options?.timeoutMs,
      allowStatuses: options?.allowStatuses,
    };

    // Local-first path.  The UI must never require Supabase/cloud just to talk to
    // the locally running SarahMemory backend.
    try {
      return await directCall(endpoint, requestOptions);
    } catch (localErr) {
      if (isLocalOnlyRuntime() || config.isLocalMode) {
        console.warn("[proxyApi] Local backend call failed and cloud proxy is disabled:", localErr);
        return { ok: false, fallback: true, error: "local_backend_unavailable", endpoint };
      }
    }

    try {
      const { data, error } = await supabase.functions.invoke("sarah-api", {
        body: { endpoint, method, payload },
      });
      if (error) {
        console.error("[proxyApi] Error:", error);
        throw new Error(error.message || "Proxy API error");
      }
      return data;
    } catch (err) {
      console.error("[proxyApi] Call failed:", err);
      return { ok: false, fallback: true, error: "proxy_unavailable", endpoint };
    }
  },

  async getContacts() {
    return contactsApi.list();
  },
  async getReminders() {
    return remindersApi.list();
  },
  async getConversations() {
    return qaApi.listConversations();
  },
  async getThemes() {
    return settingsApi.getThemes().then((themes) => ({ themes }));
  },
};

// ============================================================================
// UNIFIED API EXPORT
// ============================================================================

export const api = {
  bootstrap: bootstrapApi,
  chat: chatApi,
  terminal: terminalApi,
  voice: voiceApi,
  avatar: avatarApi,
  dialer: dialerApi,
  ranking: rankingApi,
  media: mediaApi,
  qa: qaApi,
  reminders: remindersApi,
  contacts: contactsApi,
  settings: settingsApi,
  files: filesApi,
  research: researchApi,
  meta: metaApi,
  proxy: proxyApi,
  devbridge: devBridgeApi,
  governance: governanceApi,
  actions: commandActionsApi,
  tasks: commandTasksApi,
  capabilities: commandCapabilitiesApi,
  vision: visionApi,
  vr: vrApi,
  models: modelsApi,
  dlengine: dlengineApi,
  smugcc: smugccApi,
  nailde: naildeApi,
};

export default api;




