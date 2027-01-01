import { useMemo, useState } from "react";
import {
  User,
  Download,
  X,
  Copy,
  RefreshCw,
  ThumbsUp,
  ThumbsDown,
  CornerDownRight,
} from "lucide-react";
import sarahIcon from "@/assets/sarah-icon.ico";
import { cn } from "@/lib/utils";
import { Button } from "@/components/ui/button";
import type { Message } from "@/types/sarah";
import { toast } from "sonner";
import { useSarahStore } from "@/stores/useSarahStore";
import { useWindowStore } from "@/stores/useWindowStore";
import { useNavigationStore } from "@/stores/useNavigationStore";
import { api, chatFollowUpAction, type ChatResponse, type DynamicChip, type ChatFollowUpReference } from "@/lib/api";
import { getApiBase } from "@/lib/config";

type Props = {
  message: Message;
  onSendFollowUp?: (text: string, files?: File[], options?: { followup?: ChatFollowUpReference }) => void;
};

// ------------------------------
// Helpers
// ------------------------------
function parseFollowUpSuggestions(content: string): { text: string; suggestions: string[] } {
  // Only treat a trailing, dedicated bracket line as controls. Never strip
  // citations, arrays, identifiers, fenced code or arbitrary inline prose.
  const lines = content.split(/\r?\n/);
  let end = lines.length;
  while (end > 0 && !lines[end - 1].trim()) end--;
  let start = end;
  const allowed = /^(?:Explain simpler|Give steps|Show example|Summarize|Accept fix|Approve fix|Reject fix|Yes satisfied|No - rollback|No rollback|Rollback fix|Yes|No)$/i;
  const informational = /^(?:explain|compare|describe|show|summarize|give|what|why|how)\b[ A-Za-z0-9,?.'()-]{0,90}$/i;
  const suggestions: string[] = [];
  while (start > 0) {
    const line = lines[start - 1].trim();
    if (!/^(?:\[[^\]\n]+\]\s*)+$/.test(line)) break;
    const labels = Array.from(line.matchAll(/\[([^\]\n]+)\]/g), match => match[1].trim());
    if (!labels.length || labels.some(label => !allowed.test(label) && !informational.test(label))) break;
    suggestions.unshift(...labels);
    start--;
  }
  const before = lines.slice(0, start).join("\n");
  if (start === end || (before.match(/^\s*```/gm) || []).length % 2 !== 0 || (before.match(/^\s*~~~/gm) || []).length % 2 !== 0) return { text: content, suggestions: [] };
  return { text: before.trimEnd(), suggestions: Array.from(new Set(suggestions)).slice(0, 6) };
}

function parseMedia(content: string, message?: Pick<Message,"images"|"task"|"actions"|"meta"|"response_type"|"role">): { text: string; images: string[]; videos: string[] } {
  const images: string[] = [];
  const videos: string[] = [];
  const imageKeys = new Set<string>();
  const base = getApiBase() || window.location.origin;
  const mediaUrl = (value: string): URL | null => {
    try {
      if (!/^https?:\/\//i.test(value) && !value.startsWith("/api/media/job/download?")) return null;
      const url = new URL(value, base);
      return ["http:", "https:"].includes(url.protocol) ? url : null;
    } catch { return null; }
  };
  const jobKey = (url: URL): string | null => {
    if (url.origin !== new URL(base, window.location.origin).origin || url.pathname !== "/api/media/job/download") return null;
    const job = url.searchParams.get("job_id"), file = url.searchParams.get("filename");
    return job && file ? JSON.stringify([url.origin,url.pathname,job,file]) : null;
  };
  const addImage = (value: string) => {
    const url = mediaUrl(value);
    if (!url) {
      // Preserve existing non-HTTP markdown image handling, e.g. data URLs.
      if (!value || imageKeys.has(value)) return;
      imageKeys.add(value);images.push(value);return;
    }
    const key = jobKey(url) || url.href;
    if (imageKeys.has(key)) return;
    imageKeys.add(key);
    if (jobKey(url)) {
      url.searchParams.set("inline","1");
      images.push(url.href);
    } else images.push(value);
  };
  // Structured artifacts survive the governed text formatter, which may strip
  // Markdown links. Use only published image descriptors, not an action or
  // an arbitrary filesystem path. Exact job identity merges both channels.
  if (message?.role !== "user" && !message?.meta?.blocked && message?.response_type !== "command_error_card") {
    const localCreative = message?.response_type === "creative_result_card" || message?.task?.capability === "creative_studios.generate_image";
    for (const item of Array.isArray(message?.images) ? message.images : []) {
      if (!item || item.type !== "image" || item.status !== "complete") continue;
      const url = mediaUrl(String(item.preview || item.url || ""));
      if (url && (!localCreative || (jobKey(url) && (!item.id || String(item.id)===url.searchParams.get("job_id"))))) addImage(url.href);
    }
    const task = message?.task;
    const result = task?.result;
    if (localCreative && task?.status === "completed" && result?.ok === true &&
        ["generated_unverified","verified_generated_image"].includes(result.artifact_type) &&
        result.artifact?.role === "image" && /^[a-f0-9]{64}$/i.test(result.artifact?.sha256 || "")) {
      const url = mediaUrl(String(result.preview || result.url || ""));
      if (url && jobKey(url) && url.searchParams.get("job_id") === result.job_id &&
          url.searchParams.get("filename") === result.artifact.filename) addImage(url.href);
    }
  }
  // Consume markdown tokens FIRST. Raw URL extraction must not inspect their
  // links a second time or truncate a job download query at filename=.png.
  const mdImageRegex = /!\[[^\]]*?\]\(([^)]+)\)/gi;
  let text = content.replace(mdImageRegex, (_, value: string) => {
    addImage(value.trim()); return "";
  });
  const rawUrlRegex = /https?:\/\/[^\s<>()]+/gi;
  text = text.replace(rawUrlRegex, value => {
    const url = mediaUrl(value);
    if (!url) return value;
    const filename = jobKey(url) ? url.searchParams.get("filename") || "" : url.pathname;
    if (/\.(?:jpg|jpeg|png|gif|webp)$/i.test(filename)) {
      addImage(value);return "";
    }
    if (/\.(?:mp4|webm|mov|avi)$/i.test(filename)) {
      if (!videos.includes(value)) videos.push(value);
      return "";
    }
    return value;
  });
  text = text.replace(/\n{3,}/g, "\n\n").replace(/[ \t]{2,}/g, " ").trim();
  return { text, images, videos };
}




const CONTROLLED_REPAIR_FOLLOWUPS = new Set([
  "accept fix",
  "approve fix",
  "reject fix",
  "yes satisfied",
  "no rollback",
  "no - rollback",
  "rollback fix",
]);

function normalizeControlledRepairFollowUp(action: string): string {
  const normalized = (action || "")
    .trim()
    .replace(/^\[|\]$/g, "")
    .replace(/\s+/g, " ")
    .toLowerCase();

  switch (normalized) {
    case "approve fix":
    case "accept fix":
      return "ACCEPT FIX";
    case "reject fix":
      return "REJECT FIX";
    case "yes satisfied":
      return "YES SATISFIED";
    case "no rollback":
    case "no - rollback":
    case "rollback fix":
      return "NO - ROLLBACK";
    default:
      return action.trim();
  }
}

function isControlledRepairFollowUp(action: string): boolean {
  const normalized = (action || "")
    .trim()
    .replace(/^\[|\]$/g, "")
    .replace(/\s+/g, " ")
    .toLowerCase();

  return CONTROLLED_REPAIR_FOLLOWUPS.has(normalized);
}

function followUpButtonClassName(action: string): string {
  const normalized = normalizeControlledRepairFollowUp(action).toLowerCase();

  if (normalized === "accept fix" || normalized === "yes satisfied") {
    return "h-8 bg-emerald-800 border border-emerald-700 text-white hover:bg-emerald-700";
  }

  if (normalized === "reject fix" || normalized === "no - rollback") {
    return "h-8 bg-red-800 border border-red-700 text-white hover:bg-red-700";
  }

  return "h-8 bg-secondary border border-border text-secondary-foreground hover:bg-accent hover:text-accent-foreground";
}


// ------------------------------
// Component
// ------------------------------
export function ChatMessage({ message, onSendFollowUp }: Props) {
  const isUser = message.role === "user";
  const worldTurn=message.meta?.communication_target==="world_avatar";
  const [selectedImage, setSelectedImage] = useState<string | null>(null);

  // We need store messages so Regenerate + followups can locate the prompt/answer context
  const { messages, addMessage, enqueueUiActions } = useSarahStore();
  const isLatestTurn = messages[messages.length - 1]?.id === message.id;

  const formatTime = (ts: any) => {
    const date = ts instanceof Date ? ts : new Date(ts ?? Date.now());
    if (Number.isNaN(date.getTime())) return "";
    return date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  };

  const { finalText, bracketSuggestions, images, videos } = useMemo(() => {
    const raw = message.content || "";
    const { text: withoutSuggestions, suggestions } = isUser ? { text: raw, suggestions: [] as string[] } : parseFollowUpSuggestions(raw);
    const { text: finalText, images, videos } = parseMedia(withoutSuggestions, message);
    return { finalText, bracketSuggestions: suggestions, images, videos };
  }, [message, isUser]);

  const operationalChips: DynamicChip[] = !isUser && Array.isArray((message as any).chips)
    ? ((message as any).chips as DynamicChip[]).filter((chip) => chip && chip.label && chip.action)
    : [];
  const localOnly = useSarahStore(s => Boolean(s.settings.localOnlyMode));
  const originalIndex = messages.findIndex(m => m.id === message.id);
  const originalQuestion = message.meta?.reply_to_message_id ? messages.find(m=>m.id===message.meta?.reply_to_message_id && m.role==="user") : originalIndex > 0 ? messages[originalIndex - 1] : undefined;
  const mediaTrace = message.meta?.source_execution_trace;
  const mediaTopic = !isUser && message.meta?.source!=="media_player_observation" && !worldTurn && !localOnly && operationalChips.length === 0 &&
    message.meta?.media_runtime?.related_video_search_registered === true &&
    ["any", "web"].includes(String(mediaTrace?.requested_source || "")) && !mediaTrace?.preflight_denial &&
    originalQuestion?.role === "user" && !originalQuestion.attachments?.length &&
    /^(?:what|who|where|when|why|how|explain|describe|tell me|show me|compare|latest|current)\b/i.test(originalQuestion.content.trim()) &&
    !/https?:|[\r\n]|(?:my|our)\s+(?:password|account|address|files?|medical|private|personal)/i.test(originalQuestion.content) && originalQuestion.content.length <= 240
    ? originalQuestion.content.trim() : "";
  const openRelatedMedia = () => {
    if (!mediaTopic || useSarahStore.getState().settings.localOnlyMode) return;
    useSarahStore.setState({mediaRelatedTopic:mediaTopic});
    useWindowStore.getState().openWindow("media");
    useNavigationStore.getState().setCurrentScreen("media");
  };
  const responseType = String((message as any).response_type || (message as any).meta?.response_type || "");
  const task = (message as any).task && typeof (message as any).task === "object" ? (message as any).task : null;
  const pendingActionId = String((message as any).pending_action_id || (message as any).meta?.pending_action_id || "");

  // Requested static follow ups remain available for normal informational answers.
  const followUps = !isUser && operationalChips.length === 0 && message.meta?.source_execution_trace?.status !== "not_answered" ? ["Explain simpler", "Give steps", "Show example", "Summarize"] : [];

  // Prefer bracket suggestions if present, otherwise fall back to static followUps
  const suggestionsToShow = worldTurn || message.meta?.source==="media_player_observation" || !onSendFollowUp || isUser || operationalChips.length > 0 ? [] :
    (bracketSuggestions.length > 0 ? bracketSuggestions : followUps).filter(label => (!isControlledRepairFollowUp(label) && !/^(yes|no)$/i.test(label)) || isLatestTurn);

  const dispatchReturnedActions = (actions: any[]) => {
    if (!Array.isArray(actions) || actions.length === 0) return;
    try {
      enqueueUiActions(actions, "chat_action_chip");
    } catch (error) {
      console.warn("[ChatMessage] Failed to enqueue returned actions:", error);
    }
  };

  const appendCommandResponse = (response: ChatResponse) => {
    const content = response.content || response.reply || response.reason || "Command completed.";
    addMessage({
      role: "assistant",
      content,
      response_type: response.response_type,
      chips: response.chips,
      actions: response.actions,
      pending_action_id: response.pending_action_id,
      mission_id: response.mission_id,
      task_id: response.task_id,
      task: response.task,
      tasks: response.tasks,
      pending_actions: response.pending_actions,
      capability: response.capability,
      images: response.images,
      meta: response.meta,
    });
    dispatchReturnedActions(response.actions || []);
  };

  const handleOperationalChip = async (chip: DynamicChip) => {
    if (isUser) return;
    const label = String(chip.label || "Action");
    const action = String(chip.action || "");
    const chipPendingId = String(chip.pending_action_id || pendingActionId || "");

    try {
      if (action === "send_prompt" && chip.prompt && onSendFollowUp) {
        onSendFollowUp(String(chip.prompt));
        return;
      }
      if (action === "open_panel") {
        const actions = Array.isArray(chip.actions) ? chip.actions : Array.isArray((chip as any).payload?.actions) ? (chip as any).payload.actions : [];
        dispatchReturnedActions(actions);
        toast.success(label);
        return;
      }
      if (action === "approve_pending_action") {
        addMessage({ role: "user", content: label });
        appendCommandResponse(await api.actions.approve(chipPendingId));
        return;
      }
      if (action === "deny_pending_action") {
        addMessage({ role: "user", content: label });
        appendCommandResponse(await api.actions.deny(chipPendingId));
        return;
      }
      if (action === "show_pending_actions") {
        appendCommandResponse(await api.actions.resolve("show_pending_actions", { pending_action_id: chipPendingId }));
        return;
      }
      if (action === "show_task" && chip.task_id) {
        const result = await api.tasks.get(String(chip.task_id));
        const t = result?.task || {};
        const content = result?.ok
          ? `Task ${t.task_id || chip.task_id}\nStatus: ${t.status || "unknown"}\nCapability: ${t.capability || "unknown"}\nStep: ${t.current_step || "unknown"}`
          : `Task lookup failed: ${result?.error || "task_not_found"}`;
        addMessage({
          role: "assistant",
          content,
          response_type: result?.ok ? "task_registry_card" : "command_error_card",
          task: t,
          task_id: t.task_id || chip.task_id,
        });
        return;
      }
      if (onSendFollowUp) {
        onSendFollowUp(label);
      }
    } catch (error: any) {
      const msg = String(error?.message || error || "Action failed");
      toast.error(msg);
      addMessage({ role: "assistant", content: `Action failed: ${msg}`, response_type: "command_error_card" });
    }
  };

  const cardTitle = (() => {
    switch (responseType) {
      case "permission_card": return "Approval Required";
      case "creative_result_card": return "Creative Studios Result";
      case "mission_card": return "Mission";
      case "task_registry_card": return "Task Registry";
      case "pending_action_banner": return "Pending Approvals";
      case "clarification_card": return "Clarification Needed";
      case "command_error_card": return "Command Issue";
      case "command_result_card": return "Command Result";
      default: return "";
    }
  })();

  const locateContext = () => {
    const idx = messages.findIndex((m: any) => m?.id === (message as any)?.id);

    // Exact correlation for new replies; legacy history uses the nearest user
    // turn in the same communication lane, never World-to-GCAIOS leakage.
    const lane = message.meta?.communication_target === "world_avatar" ? "world_avatar" : "gcaios";
    const matches = (m: Message) => m.role === "user" && (m.meta?.communication_target === "world_avatar" ? "world_avatar" : "gcaios") === lane && Boolean(m.content?.trim());
    const anchorId = message.meta?.context_anchor_question_id || message.meta?.reply_to_message_id;
    let priorUser: string | null = null;
    let priorUserId: string | null = null;
    if (idx >= 0 && typeof anchorId === "string") {
      const anchor = messages.slice(0, idx).find(m => m.id === anchorId && matches(m) && !chatFollowUpAction(m.content));
      priorUser = anchor?.content.trim() || null;
      priorUserId = anchor?.id || null;
    }
    if (!priorUser && idx >= 0) {
      for (let i = idx - 1; i >= 0; i--) {
        if (matches(messages[i]) && !chatFollowUpAction(messages[i].content)) { priorUser = messages[i].content.trim(); priorUserId = messages[i].id; break; }
      }
    }

    // Prior assistant answer = this message content (assistant)
    const priorAssistant = !isUser ? (message.content || "").trim() : null;

    return { priorUser, priorUserId, priorAssistant, idx };
  };

  const handleFollowUp = (action: string) => {
    if (isUser) return;
    if (!onSendFollowUp) return;

    const { priorUser, priorUserId } = locateContext();
    if ((isControlledRepairFollowUp(action) || /^(yes|no)$/i.test(action)) && !isLatestTurn) { toast.error("This reply is no longer the active turn."); return; }
    if (!priorUser && !isControlledRepairFollowUp(action)) { toast.error("Original question unavailable; enter a new question to continue."); return; }
    const kind = chatFollowUpAction(action);
    if (kind) {
      if (!priorUserId) { toast.error("Original question unavailable; select an earlier answer."); return; }
      onSendFollowUp(action.trim(), undefined, { followup: { action: kind, question_id: priorUserId, answer_id: message.id } });
      return;
    }
    const prompt = isControlledRepairFollowUp(action) ? normalizeControlledRepairFollowUp(action) : action.trim();
    if (prompt) onSendFollowUp(prompt);
  };

  const copyToClipboard = async () => {
    try {
      await navigator.clipboard.writeText(message.content || "");
      toast.success("Copied");
    } catch {
      toast.error("Copy failed");
    }
  };

  // Regenerate = re-send the user prompt immediately before this assistant message
  const handleRegenerate = () => {
    if (isUser) return;
    if (!onSendFollowUp) {
      toast.error("Regenerate not available");
      return;
    }

    const context = message.meta?.contextual_followup;
    const original = messages.find(m => m.role === "user" && m.id === message.meta?.reply_to_message_id);
    if (context?.question_id && context?.answer_id && original && chatFollowUpAction(original.content) === context.action) {
      onSendFollowUp(original.content, undefined, { followup: {action: context.action, question_id: context.question_id, answer_id: context.answer_id} });
      return;
    }
    const { priorUser } = locateContext();

    if (priorUser && priorUser.trim()) {
      toast.message("Regenerating…");
      onSendFollowUp(priorUser.trim());
      return;
    }

    toast.error("No prior user prompt found");
  };

  const handleFeedback = (kind: "like" | "dislike") => {
    // Kept for learning wiring
    if (kind === "like") toast.message("Liked");
    else toast.message("Disliked");
  };

  const handleDownload = async (url: string, filename?: string) => {
    try {
      const response = await fetch(url, { mode: "cors" });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const blob = await response.blob();
      const blobUrl = URL.createObjectURL(blob);

      const a = document.createElement("a");
      a.href = blobUrl;
      a.download = filename || "download";
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);

      URL.revokeObjectURL(blobUrl);
    } catch (error) {
      console.error("Download failed:", error);
      toast.error("Download failed");
    }
  };

  return (
    <div className={cn("flex gap-3 animate-fade-in", isUser ? "justify-end" : "justify-start")}>
      {/* Assistant Avatar */}
      {!isUser && (
        <div className="w-8 h-8 rounded-full overflow-hidden shrink-0 mt-1 ring-2 ring-primary/40 shadow-[0_0_10px_rgba(var(--primary-rgb),0.3)]">
          <img src={sarahIcon} alt="Sarah AI" className="w-full h-full object-cover" />
        </div>
      )}

      <div className={cn("max-w-[85%] sm:max-w-[75%] space-y-2", isUser && "items-end")}>
        {/* Message Bubble */}
        <div className={cn("px-4 py-2.5 whitespace-pre-wrap", isUser ? "bubble-user" : "bubble-assistant")}>
          {worldTurn&&<p className="mb-1 text-xs font-medium text-muted-foreground">World Avatar · local simulation</p>}
          {finalText && <p className="text-sm leading-relaxed break-words">{finalText}</p>}
        {/* Images */}
        {images.length > 0 && (
          <div
            className={cn(
              "mt-3 grid gap-2",
              images.length === 1
                ? "grid-cols-1"
                : images.length === 2
                  ? "grid-cols-2"
                  : images.length <= 4
                    ? "grid-cols-2"
                    : "grid-cols-3"
            )}
          >
            {images.slice(0, 12).map((img, idx) => (
              <div
                key={`${img}-${idx}`}
                className="relative group rounded-lg overflow-hidden cursor-pointer bg-secondary"
                onClick={() => setSelectedImage(img)}
              >
                <img
                  src={img}
                  alt={`Generated image ${idx + 1}`}
                  className="w-full h-auto max-h-[420px] object-contain"
                  loading="lazy"
                  onError={(e) => { e.currentTarget.alt = "Image unavailable — use Download or reopen Studio output"; }}
                />
                <div className="absolute inset-0 bg-black/50 opacity-0 group-hover:opacity-100 transition-opacity flex items-center justify-center gap-2">
                  <Button
                    size="icon"
                    variant="ghost"
                    className="h-8 w-8 text-white hover:bg-white/20"
                    onClick={(e) => {
                      e.stopPropagation();
                      handleDownload(img, `image-${idx + 1}.png`);
                    }}
                  >
                    <Download className="h-4 w-4" />
                  </Button>
                </div>
              </div>
            ))}
          </div>
        )}


          {!isUser && message.meta?.source_execution_trace?.schema === "SM_CHAT_SOURCE_EXECUTION_V1" && (()=>{
            const t=message.meta.source_execution_trace;
            return <details className="mt-2 rounded border border-border px-2 py-1 text-xs text-muted-foreground">
              <summary className="cursor-pointer">Source: {String(t.requested_source||"unknown").toUpperCase()} → {Array.isArray(t.returned_sources)&&t.returned_sources.length?t.returned_sources.join(", "):"no answer released"}</summary>
              <div className="mt-1 space-y-1 break-words">
                {t.request_id&&<div>Request: {t.request_id}</div>}
                {t.preflight_denial&&<div>Preflight denied: {t.preflight_denial}</div>}
                {t.research_cache_hit===true&&<div>Research cache hit; no fresh provider attempt recorded.</div>}
                {Array.isArray(t.planned_stages)&&<div>Plan: {t.planned_stages.join(" → ")||"none recorded"}</div>}
                {t.web_api_overlap===true&&<div>WEB/API acquisition: concurrent</div>}
                {t.contextual_followup===true&&<div>Conversation anchor: {t.context_bearing||"not released"}</div>}
                {Array.isArray(t.stages)&&t.stages.map((row:any,i:number)=><div key={i}>
                  <div>{row.stage}: {row.outcome}{typeof row.duration_ms==="number"?` (${row.duration_ms} ms)`:""}</div>
                  {Array.isArray(row.web_attempts)&&row.web_attempts.map((a:any,j:number)=><div className="pl-2" key={`web-${j}`}>Web {a.host}: {a.outcome}{typeof a.http_status==="number"?` · HTTP ${a.http_status}`:""}</div>)}
                  {Array.isArray(row.model_attempts)&&row.model_attempts.map((a:any,j:number)=><div className="pl-2" key={`model-${j}`}>{a.provider}: {a.reason}{a.model?` · attempted ${a.model}`:a.selected_model?` · selected ${a.selected_model}`:""}{a.stage?` · ${a.stage}`:""}{a.fallback_safe===false?" · recovery not authorized by runtime check":""}</div>)}
                  {Array.isArray(row.model_passes)&&row.model_passes.map((a:any,j:number)=><div className="pl-2" key={`pass-${j}`}>Model pass: {a.model}{a.role?` · ${a.role}`:""}{typeof a.prompt_tokens==="number"&&typeof a.output_tokens==="number"?` · ${a.prompt_tokens} input / ${a.output_tokens} output tokens`:""}</div>)}
                </div>)}
                {Array.isArray(t.provider_attempts)&&t.provider_attempts.map((row:any,i:number)=><div key={`api-${i}`}>Provider {row.provider}: {row.outcome}{row.model?` · ${row.model}`:""}</div>)}
                {Array.isArray(t.network_restrictions)&&t.network_restrictions.length>0&&<div>Restricted: {t.network_restrictions.join(", ")}</div>}
                {typeof t.duration_ms==="number"&&<div>Total: {t.duration_ms} ms</div>}
              </div>
            </details>;
          })()}

          {!isUser && (cardTitle || task || operationalChips.length > 0) && (
            <div className="mt-3 rounded-md border border-border bg-background p-3 text-xs text-foreground">
              {cardTitle && (
                <div className="mb-2 flex flex-wrap items-center gap-2">
                  <span className="font-semibold text-foreground">{cardTitle}</span>
                  {pendingActionId && (
                    <span className="rounded bg-amber-800 px-2 py-0.5 text-white">
                      {pendingActionId}
                    </span>
                  )}
                </div>
              )}
              {task && (
                <div className="mb-2 grid gap-1 sm:grid-cols-2">
                  <div>Status: <span className="text-foreground">{String(task.status || "unknown")}</span></div>
                  <div>Capability: <span className="text-foreground">{String(task.capability || "unknown")}</span></div>
                  <div>Target: <span className="text-foreground">{String(task.target || "unknown")}</span></div>
                  <div>Step: <span className="text-foreground">{String(task.current_step || "unknown")}</span></div>
                </div>
              )}
              {operationalChips.length > 0 && (
                <div className="flex flex-wrap gap-2">
                  {operationalChips.slice(0, 8).map((chip, idx) => (
                    <Button
                      key={`${chip.action}-${chip.label}-${idx}`}
                      variant="secondary"
                      size="sm"
                      className={cn(
                        "h-8 border text-xs",
                        chip.action === "approve_pending_action"
                          ? "border-emerald-700 bg-emerald-800 text-white hover:bg-emerald-700"
                          : chip.action === "deny_pending_action"
                            ? "border-red-700 bg-red-800 text-white hover:bg-red-700"
                            : "border-border bg-secondary text-secondary-foreground hover:bg-accent hover:text-accent-foreground"
                      )}
                      onClick={() => handleOperationalChip(chip)}
                      title={String(chip.action || chip.label)}
                    >
                      <CornerDownRight className="mr-2 h-3.5 w-3.5 opacity-70" />
                      {chip.label}
                    </Button>
                  ))}
                </div>
              )}
            </div>
          )}

          {/* Assistant Toolbar + Follow-ups */}
          {!isUser && (
            <div className="mt-3 flex flex-wrap items-center gap-2">
              <Button
                variant="ghost"
                size="icon"
                className="h-8 w-8 text-muted-foreground hover:text-accent-foreground hover:bg-accent"
                onClick={copyToClipboard}
                title="Copy"
              >
                <Copy className="h-4 w-4" />
              </Button>

              <Button
                variant="ghost"
                size="icon"
                className="h-8 w-8 text-muted-foreground hover:text-accent-foreground hover:bg-accent"
                onClick={handleRegenerate}
                disabled={worldTurn||!onSendFollowUp}
                title="Regenerate"
              >
                <RefreshCw className="h-4 w-4" />
              </Button>

              <Button
                variant="ghost"
                size="icon"
                className="h-8 w-8 text-muted-foreground hover:text-accent-foreground hover:bg-accent"
                onClick={() => handleFeedback("like")}
                title="Like"
              >
                <ThumbsUp className="h-4 w-4" />
              </Button>

              <Button
                variant="ghost"
                size="icon"
                className="h-8 w-8 text-muted-foreground hover:text-accent-foreground hover:bg-accent"
                onClick={() => handleFeedback("dislike")}
                title="Dislike"
              >
                <ThumbsDown className="h-4 w-4" />
              </Button>

              {mediaTopic && <Button variant="secondary" size="sm" onClick={openRelatedMedia} title="Send this question to public web search for related video links">Find related video</Button>}
              {/* Follow-ups */}
              {suggestionsToShow.length > 0 && (
                <div className="flex flex-wrap gap-2 ml-auto">
                  {suggestionsToShow.slice(0, 6).map((t) => {
                    const label = isControlledRepairFollowUp(t) ? normalizeControlledRepairFollowUp(t) : t;

                    return (
                      <Button
                        key={t}
                        variant="secondary"
                        size="sm"
                        className={followUpButtonClassName(t)}
                        onClick={() => handleFollowUp(label)}
                        title={`Follow-up: ${label}`}
                      >
                        <CornerDownRight className="h-3.5 w-3.5 mr-2 opacity-70" />
                        {label}
                      </Button>
                    );
                  })}
                </div>
              )}
            </div>
          )}
        </div>

        {/* Videos */}
        {videos.length > 0 && (
          <div className="space-y-2">
            {videos.map((vid, idx) => (
              <div key={`${vid}-${idx}`} className="relative rounded-lg overflow-hidden bg-secondary">
                <video src={vid} className="w-full max-h-64" controls playsInline />
                <div className="absolute top-2 right-2 flex gap-1">
                  <Button
                    size="icon"
                    variant="ghost"
                    className="h-7 w-7 bg-background/80 hover:bg-background"
                    onClick={() => handleDownload(vid, `video-${idx + 1}.mp4`)}
                  >
                    <Download className="h-3 w-3" />
                  </Button>
                </div>
              </div>
            ))}
          </div>
        )}

        {/* Timestamp */}
        <div className={cn("text-xs text-muted-foreground px-1", isUser ? "text-right" : "text-left")}>
          {formatTime((message as any).timestamp)}
        </div>
      </div>

      {/* User Avatar */}
      {isUser && (
        <div className="w-8 h-8 rounded-full bg-secondary flex items-center justify-center shrink-0 mt-1">
          <User className="w-4 h-4 text-secondary-foreground" />
        </div>
      )}

      {/* Image Lightbox */}
      {selectedImage && (
        <div
          className="fixed inset-0 z-50 bg-black/80 flex items-center justify-center p-4"
          onClick={() => setSelectedImage(null)}
        >
          <div className="relative max-w-4xl max-h-[90vh]" onClick={(e) => e.stopPropagation()}>
            <img
              src={selectedImage}
              alt="Full size"
              className="max-w-full max-h-[90vh] object-contain rounded-lg"
            />
            <div className="absolute top-2 right-2 flex gap-2">
              <Button
                size="icon"
                variant="ghost"
                className="h-8 w-8 bg-background/80 hover:bg-background text-foreground"
                onClick={() => handleDownload(selectedImage, "image.png")}
              >
                <Download className="h-4 w-4" />
              </Button>
              <Button
                size="icon"
                variant="ghost"
                className="h-8 w-8 bg-background/80 hover:bg-background text-foreground"
                onClick={() => setSelectedImage(null)}
              >
                <X className="h-4 w-4" />
              </Button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
