import { useRef, useEffect, useLayoutEffect, useCallback, useState } from "react";
import { useSarahStore } from "@/stores/useSarahStore";
import { ChatMessage } from "./ChatMessage";
import { ChatComposer } from "./ChatComposer";
import { TypingIndicator } from "./TypingIndicator";
import { api, confirmMediaCommand, chatFollowUpAction, mediaComparisonFollowupContext, excludeMediaPlaybackHistory, excludeConversationalSelfHistory, visionConfidenceFollowup, selfOutfitFollowup, isFieldRequest, isCreativeImageRequest, isUnspecifiedCreativeImageRequest, creativeClarificationFollowup, isImageTo3DRequest, readCreativeReferenceFile, isSelfPortraitRequest, readSelfPortrait, uploadSarahFiles, speakWithSarahBrowserVoice, type ChatResponse, type ChatFollowUpReference } from "@/lib/api";
import { apiFetch, getApiBase } from "@/lib/config";
import { isLocalWorldHardwareOrigin } from "@/lib/worldResolution";
import { toast } from "sonner";
import { useIsMobile } from "@/hooks/use-mobile";
import { useNavigationStore } from "@/stores/useNavigationStore";
import { useCreativeCacheStore } from "@/stores/useCreativeCacheStore";
import { worldObservationChannel, parseWorldEnvironmentRequest, parseWorldCitizenRequest, type WorldObservation } from "@/lib/worldFixedStep";


type RepairApprovalCommand = "accept_fix" | "reject_fix" | "satisfied_yes" | "rollback_no";

function normalizeRepairApprovalCommand(text: string): RepairApprovalCommand | null {
  const raw = (text || "").trim();
  const normalized = raw
    .replace(/^\[|\]$/g, "")
    .replace(/\s+/g, " ")
    .trim()
    .toLowerCase();

  if (["accept fix", "approve fix", "approve patch", "apply approved patch"].includes(normalized)) {
    return "accept_fix";
  }

  if (["reject fix", "hold fix", "cancel fix"].includes(normalized)) {
    return "reject_fix";
  }

  if (["yes satisfied", "keep fix"].includes(normalized)) {
    return "satisfied_yes";
  }

  if (["no rollback", "no - rollback", "rollback fix", "undo fix"].includes(normalized)) {
    return "rollback_no";
  }

  return null;
}

function readDevBridgeStageId(payload: any): string {
  const candidates = [
    payload?.latest_stage?.stage_id,
    payload?.latest?.stage_id,
    payload?.latest_response?.stage_id,
    payload?.latest_response?.stage_manifest?.stage_id,
    payload?.latest?.stage_manifest?.stage_id,
  ];

  for (const value of candidates) {
    const text = String(value || "").trim();
    if (text) return text;
  }

  return "";
}

function devBridgeErrorText(error: unknown): string {
  if (error instanceof Error && error.message) return error.message;
  try {
    return String(error || "unknown error");
  } catch {
    return "unknown error";
  }
}

function repairAppliedSummary(stageId: string, applyResult: any): string {
  const applied = Array.isArray(applyResult?.applied) ? applyResult.applied : [];
  const errors = Array.isArray(applyResult?.errors) ? applyResult.errors : [];
  const files = applied
    .map((item: any) => `- ${String(item?.target_path || "unknown target")}`)
    .join("\n");

  return [
    "Repair Applied",
    "",
    `Stage: ${stageId}`,
    `Applied files: ${applied.length}`,
    errors.length > 0 ? `Errors: ${errors.length}` : "Errors: 0",
    files ? `\nFiles:\n${files}` : "",
    "",
    "Are you satisfied with this adjustment?",
    "",
    "[YES SATISFIED] [NO - ROLLBACK]",
  ]
    .filter(Boolean)
    .join("\n");
}

function repairRollbackSummary(stageId: string, rollbackResult: any): string {
  const restored = Array.isArray(rollbackResult?.restored) ? rollbackResult.restored : [];
  const deleted = Array.isArray(rollbackResult?.deleted) ? rollbackResult.deleted : [];
  const errors = Array.isArray(rollbackResult?.errors) ? rollbackResult.errors : [];

  return [
    "Rollback Complete",
    "",
    `Stage: ${stageId}`,
    `Restored files: ${restored.length}`,
    `Deleted created files: ${deleted.length}`,
    errors.length > 0 ? `Errors: ${errors.length}` : "Errors: 0",
    "",
    errors.length > 0
      ? "Rollback completed with warnings. Review DevBridge details before continuing."
      : "Previous file state restored from the exact DevBridge pre-apply backup.",
  ].join("\n");
}


// V10/V9D Frontend Authority Doctrine:
// ChatPanel is a presentation/submission surface only.
// It must not classify Identity/SelfAware/hardware queries or call /api/self/fact-check
// directly from the chat lane. All chat text goes through /api/chat so the backend
// owns classification, Evidence Court routing, security/governance, memory policy,
// and final presentation packaging.



/** Local observation only; never appended to messages or routed to an AI provider. */
function ChatWorldObservation({onAsk,disabled=false}:{onAsk?:(question:string)=>void;disabled?:boolean}) {
  const [observation,setObservation]=useState<WorldObservation|undefined>(()=>worldObservationChannel.read());
  useEffect(()=>{
    const refresh=()=>setObservation(document.hidden?undefined:worldObservationChannel.read());
    refresh();
    const timer=window.setInterval(refresh,1000);
    document.addEventListener("visibilitychange",refresh);
    return()=>{window.clearInterval(timer);document.removeEventListener("visibilitychange",refresh);};
  },[]);
  if(!observation)return null;
  return <details className="shrink-0 border-b border-border px-3 py-2 text-xs">
    <summary className="cursor-pointer font-medium">Local World observation · tick {observation.tick} · {observation.worldPaused?"paused":"scene active"}</summary>
    <div className="mt-1 space-y-1 text-muted-foreground">
      <p>Simulation citizens: {observation.citizens} · observed actors: {observation.observed} · moving: {observation.moving} · traveling: {observation.traveling} · waiting: {observation.waiting}</p>
      <p>AgentX motion: {observation.worldPaused||observation.avatarPaused?"paused":"permitted"} · scene active seconds: {observation.activeSeconds} · local meetings: {observation.meetings}</p>
      {observation.avatarPosition&&<p>Virtual position: X {observation.avatarPosition.x.toFixed(2)} · Y {observation.avatarPosition.y.toFixed(2)} · Z {observation.avatarPosition.z.toFixed(2)}</p>}
      {observation.avatarActivity&&<p>Reported activity: {observation.avatarActivity} · Destination site: {observation.destinationSite??"Not reported"}</p>}
      {observation.cameraMode&&<p>View: {observation.cameraMode==="first_person"?"Virtual first-person":"Orbit"} · Zone {observation.avatarZone??"Not reported"}</p>}
      {worldObservationChannel.selectedCitizen()&&<p>Selected citizen: {worldObservationChannel.selectedCitizen()?.name}</p>}
      {observation.questsCompleted!==undefined&&<p>Completed World quests: {observation.questsCompleted} · Occupied elected offices: {observation.electedOffices??"Not observed"}</p>}
      {observation.remoteCitizens!==undefined&&<p>Outside town: {observation.remoteCitizens} · Regional visits: {observation.regionalVisits??"Not observed"} · Occupational tasks: {observation.occupationalTasks??"Not observed"} · Research jobs: {observation.researchJobs??"Not observed"} · Simulated weather: {observation.weather??"Not observed"}</p>}
      {onAsk&&<div className="flex flex-wrap gap-1.5 pt-1" aria-label="World observation questions">{[["Location","Where are you?"],["Activity","What are you doing?"],["Destination","Where are you going?"],["Population","How many citizens are there?"],["Weather","What is the weather?"],["Meetings","How many meetings have occurred?"],["Vision","What can you see?"],["Selected citizen","What is the selected citizen doing?"],["Citizen rank","What is the selected citizen's rank?"]].map(([label,question])=><button type="button" key={label} disabled={disabled} onClick={()=>onAsk(question)} className="min-h-8 rounded border border-border px-2 text-foreground disabled:opacity-50">{label}</button>)}</div>}
      <p>Read-only browser observation, not a CORE assertion or AI answer. World Avatar questions and explicit citizen queries use the local observation handler, never general chat providers. Expires if the scene stops publishing.</p>
    </div>
  </details>;
}

export function ChatPanel() {
  const {
    messages,
    isTyping,
    addMessage,
    setTyping,
    mediaState,
    settings,
    updateSettings,
    setSpeechCues,
    setAvatarSpeaking,
    setSpeechStartTime,
    enqueueUiActions,
  } = useSarahStore();

  const isMobile = useIsMobile();
  const [communicationTarget,setCommunicationTarget]=useState<"gcaios"|"world_avatar">("gcaios");
  const [backendPolicy,setBackendPolicy]=useState<{local_only?:boolean;source_policy_observed?:boolean;safe_mode?:boolean;force_offline?:boolean;web_research_enabled?:boolean;api_research_enabled?:boolean;cognitive_online_enabled?:boolean;openai_key_present?:boolean;openai_provider_enabled?:boolean;source_policy_inputs?:Record<string,{process_environment:boolean|null;saved_setting:boolean|null;effective:boolean|null}>;source_policy_process_id?:number}|null>(null);
  const refreshSourcePolicy=useCallback(async()=>{
    try {
      const data=await apiFetch<{ok?:boolean;settings?:NonNullable<typeof backendPolicy>}>("/api/settings",{cache:"no-store",timeoutMs:5000});
      const policy=data.settings;
      setBackendPolicy(policy?.source_policy_observed===true?policy:null);
    } catch {setBackendPolicy(null);}
  },[]);
  useEffect(()=>{void refreshSourcePolicy();},[refreshSourcePolicy]);
  const requestedSource=String(settings.mode||"any").toLowerCase();
  const sourceHolds=backendPolicy?[
    ...(backendPolicy.local_only?["LOCAL_ONLY_MODE"]:[]),
    ...(backendPolicy.safe_mode?["SAFE_MODE"]:[]),
    ...(backendPolicy.force_offline?["SARAH_FORCE_OFFLINE"]:[]),
    ...(backendPolicy.cognitive_online_enabled!==true?["COGNITIVE_ONLINE_ENABLED"]:[]),
    ...((requestedSource==="web"&&!backendPolicy.web_research_enabled)||(requestedSource==="api"&&!backendPolicy.api_research_enabled)||(["any","auto"].includes(requestedSource)&&!backendPolicy.web_research_enabled&&!backendPolicy.api_research_enabled)?["requested source disabled"]:[]),
  ]:[];
  const backendLock=backendPolicy===null?null:sourceHolds.length>0;

  const scrollContainerRef = useRef<HTMLDivElement>(null);
  const bottomRef = useRef<HTMLDivElement>(null);
  const speakingTimeoutRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const activeAudioRef = useRef<HTMLAudioElement | null>(null);
  const activeChatAbortRef = useRef<AbortController | null>(null);

  // Track whether user is near bottom, so we don't fight manual scrolling
  const shouldAutoScrollRef = useRef(true);

  const computeNearBottom = useCallback(() => {
    const el = scrollContainerRef.current;
    if (!el) return true;
    const threshold = 160; // px
    const distance = el.scrollHeight - el.scrollTop - el.clientHeight;
    return distance < threshold;
  }, []);

  const scrollToBottom = useCallback((behavior: ScrollBehavior = "auto") => {
    // Prefer sentinel for better reliability with dynamic heights (images, fonts, etc.)
    if (bottomRef.current) {
      bottomRef.current.scrollIntoView({ behavior, block: "end" });
      return;
    }
    const el = scrollContainerRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, []);

  // Update auto-scroll intent on user scroll
  useEffect(() => {
    const el = scrollContainerRef.current;
    if (!el) return;

    const onScroll = () => {
      shouldAutoScrollRef.current = computeNearBottom();
    };

    el.addEventListener("scroll", onScroll, { passive: true });
    return () => el.removeEventListener("scroll", onScroll as any);
  }, [computeNearBottom]);

  // Auto-scroll when messages / typing changes IF user is near bottom
  useLayoutEffect(() => {
    if (!shouldAutoScrollRef.current) return;

    // Two RAFs helps when layout changes (especially mobile + fixed composer + new text)
    requestAnimationFrame(() => {
      requestAnimationFrame(() => {
        scrollToBottom("auto");
      });
    });
  }, [messages, isTyping, scrollToBottom]);

  // Cleanup speaking timeout on unmount
  useEffect(() => {
    return () => {
      if (speakingTimeoutRef.current) clearTimeout(speakingTimeoutRef.current);
      if (activeAudioRef.current) {
        try {
          activeAudioRef.current.pause();
          activeAudioRef.current.src = "";
        } catch {}
        activeAudioRef.current = null;
      }
      if ("speechSynthesis" in window) {
        try {
          window.speechSynthesis.cancel();
        } catch {}
      }
    };
  }, []);

  const estimateSpeakingDuration = (text: string): number => {
    const wordCount = text.split(/\s+/).filter(Boolean).length;

    // Keep the 2D avatar mouth frames active for the full spoken response.
    // The previous 12s ceiling made the avatar stop while slower backend/OS TTS
    // was still talking. This is a fallback watchdog only; real audio/TTS
    // onended/onerror handlers still stop the animation precisely when available.
    const wordsPerSecond = 1.45;
    const estimatedMs = (wordCount / wordsPerSecond) * 1000;
    return Math.max(1600, Math.min(180000, estimatedMs + 4000));
  };

  const postAvatarEvent = async (event: string) => {
    try {
      await apiFetch("/api/avatar/event", {
        method: "POST",
        body: JSON.stringify({ event }),
      });
    } catch {
      // Avatar event sync is non-critical.
    }
  };

  const stopAvatarSpeaking = (requestBackendStop = false) => {
    if (speakingTimeoutRef.current) {
      clearTimeout(speakingTimeoutRef.current);
      speakingTimeoutRef.current = null;
    }
    if (activeAudioRef.current) {
      try {
        activeAudioRef.current.pause();
        activeAudioRef.current.src = "";
      } catch {}
      activeAudioRef.current = null;
    }
    if ("speechSynthesis" in window) {
      try {
        window.speechSynthesis.cancel();
      } catch {}
    }
    setAvatarSpeaking(false);
    setSpeechStartTime(null);
    setSpeechCues([]);
    api.avatar.setSpeaking(false).catch(() => {});
    if (requestBackendStop) {
      api.media.stopVoice(true).catch(() => {});
    }
    postAvatarEvent("success").catch(() => {});
  };

  const startAvatarSpeaking = (response: ChatResponse) => {
    if (speakingTimeoutRef.current) clearTimeout(speakingTimeoutRef.current);

    const avatarSpeech = (response as any)?.meta?.avatar_speech;

    if (avatarSpeech?.cues && Array.isArray(avatarSpeech.cues) && avatarSpeech.cues.length > 0) {
      setSpeechCues(avatarSpeech.cues);
    } else {
      setSpeechCues([]);
    }

    const backendDurationMs = Number(avatarSpeech?.duration_ms || 0);
    const durationMs = Math.max(backendDurationMs, estimateSpeakingDuration(response.content));

    setAvatarSpeaking(true);
    setSpeechStartTime(Date.now());
    api.avatar.setSpeaking(true).catch(() => {});

    // Fallback watchdog only. Browser/audio TTS end events below are authoritative.
    speakingTimeoutRef.current = setTimeout(() => {
      stopAvatarSpeaking();
    }, durationMs);
  };

  const playBrowserTTS = async (text: string) => {
    if (speakingTimeoutRef.current) {
      clearTimeout(speakingTimeoutRef.current);
      speakingTimeoutRef.current = null;
    }
    setAvatarSpeaking(true);
    setSpeechStartTime(Date.now());
    api.avatar.setSpeaking(true).catch(() => {});
    const ok = await speakWithSarahBrowserVoice(text, settings.selectedVoice || "sarahvoice", stopAvatarSpeaking);
    if (!ok) stopAvatarSpeaking();
    speakingTimeoutRef.current = setTimeout(() => {
      stopAvatarSpeaking();
    }, estimateSpeakingDuration(text) + 15000);
  };


  const speakResponse = async (text: string) => {
    try {
      const resp = await api.voice.speak(text, settings.selectedVoice || "sarahvoice");
      const sessionDuration = Number(resp?.estimated_duration_ms || resp?.avatar_session?.estimated_duration_ms || 0);
      const durationMs = Math.max(sessionDuration, estimateSpeakingDuration(text));

      if (resp?.success && (resp.audio_url || resp.audio_base64)) {
        const audioSrc =
          resp.audio_url || (resp.audio_base64 ? `data:audio/mp3;base64,${resp.audio_base64}` : null);

        if (audioSrc) {
          const audio = new Audio(audioSrc);
          activeAudioRef.current = audio;
          if (speakingTimeoutRef.current) {
            clearTimeout(speakingTimeoutRef.current);
            speakingTimeoutRef.current = null;
          }
          setAvatarSpeaking(true);
          setSpeechStartTime(Date.now());
          api.avatar.setSpeaking(true).catch(() => {});
          audio.onended = () => {
            if (activeAudioRef.current === audio) activeAudioRef.current = null;
            stopAvatarSpeaking();
          };
          audio.onerror = () => {
            if (activeAudioRef.current === audio) activeAudioRef.current = null;
            if (resp?.browser_fallback_allowed !== false) void playBrowserTTS(text);
            else stopAvatarSpeaking();
          };
          speakingTimeoutRef.current = setTimeout(() => {
            stopAvatarSpeaking();
          }, durationMs + 15000);
          await audio.play();
          return;
        }
      }

      if (resp?.server_tts_started) {
        if (speakingTimeoutRef.current) clearTimeout(speakingTimeoutRef.current);
        setAvatarSpeaking(true);
        setSpeechStartTime(Date.now());
        api.avatar.setSpeaking(true).catch(() => {});
        speakingTimeoutRef.current = setTimeout(() => {
          stopAvatarSpeaking();
        }, durationMs + 1000);
        return;
      }

      if (resp?.browser_fallback_required || resp?.fallback || !resp?.success) {
        await playBrowserTTS(text);
      }
    } catch (e) {
      console.warn("[ChatPanel] TTS failed, using browser fallback:", e);
      await playBrowserTTS(text);
    }
  };

  const dispatchAssistantActions = (response: ChatResponse) => {
    const actions = Array.isArray((response as any)?.actions) ? (response as any).actions : [];
    if (actions.length === 0) return;

    try {
      enqueueUiActions(actions, "chat_response");
    } catch (e) {
      console.warn("[ChatPanel] Failed to enqueue UI actions:", e);
    }
  };

  const getLatestDevBridgeStageId = useCallback(async (): Promise<string> => {
    const latest = await apiFetch<any>("/api/devbridge/latest", { method: "GET" });
    return readDevBridgeStageId(latest);
  }, []);

  const handleRepairApprovalCommand = useCallback(
    async (command: RepairApprovalCommand, threadId: string | null, anchorId: string) => {
      const addRepairReply = (message: Parameters<typeof addMessage>[0]) => addMessage({ ...message, meta: { ...message.meta, communication_target: "gcaios", reply_to_message_id: anchorId } }, threadId);
      try {
        if (command === "reject_fix") {
          setTyping(false);
          addRepairReply({
            role: "assistant",
            content:
              "Repair Rejected\n\nNo patch was applied. The repair ticket remains available for manual review or a revised proposal.",
          });
          return true;
        }

        if (command === "satisfied_yes") {
          setTyping(false);
          addRepairReply({
            role: "assistant",
            content:
              "Repair Closed\n\nUser satisfaction confirmed. The applied fix remains in place and the repair batch can be marked as accepted.",
          });
          return true;
        }

        const stageId = await getLatestDevBridgeStageId();

        if (!stageId) {
          setTyping(false);
          addRepairReply({
            role: "assistant",
            content:
              "DevBridge repair action blocked.\n\nNo latest staged patch was found. Stage a DevBridge patch first, then use the repair approval buttons.",
          });
          return true;
        }

        // Ordinary acknowledgements never enter this path. Confirm the exact
        // stage ID even for explicit repair commands; do not derive consent from model text.
        if ((command === "accept_fix" || command === "rollback_no") &&
            (useSarahStore.getState().activeThreadId !== threadId ||
             !window.confirm(`${command === "accept_fix" ? "Apply" : "Roll back"} the DevBridge stage ${stageId}?`))) {
          setTyping(false);
          addRepairReply({ role: "assistant", content: "Repair action canceled. No apply or rollback request was submitted." });
          return true;
        }
        if (command === "accept_fix") {
          addRepairReply({
            role: "assistant",
            content: `Repair approval received.\n\nValidating latest staged patch:\n${stageId}`,
          });

          const validation = await apiFetch<any>("/api/devbridge/validate", {
            method: "POST",
            body: JSON.stringify({ stage_id: stageId }),
          });

          if (validation?.ok !== true) {
            setTyping(false);
            addRepairReply({ role: "assistant", content: "Stage validation did not return an OK result. No apply request was submitted." });
            return true;
          }
          const applyResult = await apiFetch<any>("/api/devbridge/apply-approved", {
            method: "POST",
            body: JSON.stringify({
              stage_id: stageId,
              confirm: "APPLY APPROVED PATCH",
            }),
          });

          setTyping(false);
          addRepairReply({
            role: "assistant",
            content: repairAppliedSummary(stageId, applyResult),
          });
          return true;
        }

        if (command === "rollback_no") {
          addRepairReply({
            role: "assistant",
            content: `Rollback requested.\n\nRestoring from DevBridge surgical backup for stage:\n${stageId}`,
          });

          const rollbackResult = await apiFetch<any>("/api/devbridge/rollback", {
            method: "POST",
            body: JSON.stringify({
              stage_id: stageId,
              confirm: "ROLLBACK APPROVED PATCH",
            }),
          });

          setTyping(false);
          addRepairReply({
            role: "assistant",
            content: repairRollbackSummary(stageId, rollbackResult),
          });
          return true;
        }

        setTyping(false);
        return false;
      } catch (error) {
        console.error("[ChatPanel] DevBridge repair command failed:", error);
        postAvatarEvent("error").catch(() => {});
        setTyping(false);
        const msg = devBridgeErrorText(error);
        toast.error(msg);
        addRepairReply({
          role: "assistant",
          content: `DevBridge repair command failed.\n\n${msg}\n\nNo additional action was applied by ChatPanel.`,
        });
        return true;
      }
    },
    [addMessage, getLatestDevBridgeStageId, setTyping]
  );

  const handleComposerMicState = useCallback(
    (listening: boolean, reason: string) => {
      try {
        window.dispatchEvent(
          new CustomEvent("sarah:ui", {
            detail: {
              source: "chat_composer",
              ts: Date.now(),
              actions: [
                {
                  type: "chat_mic_state",
                  payload: { listening, reason },
                },
              ],
            },
          })
        );
      } catch {
        // non-critical UI bridge
      }

      api.avatar.setListening(listening).catch(() => {});
      postAvatarEvent(listening ? "busy" : "success").catch(() => {});
    },
    []
  );

  const stopChatRequest = useCallback(() => {
    const imageView = useCreativeCacheStore.getState().chatImageRequest;
    if (imageView && (imageView.status === "running" || imageView.status === "cancel_requested") && activeChatAbortRef.current) {
      if (imageView.status === "cancel_requested") return;
      useCreativeCacheStore.getState().updateChatImage(imageView.id,{status:"cancel_requested"});
      // Do not abort the HTTP response: wait for actual engine cancellation.
      void api.media.cancelJob(imageView.id,"image","chat_stop_requested")
        .catch(() => {
          const current=useCreativeCacheStore.getState().chatImageRequest;
          if(current?.id===imageView.id && current.status==="cancel_requested") {
            useCreativeCacheStore.getState().updateChatImage(imageView.id,{status:"running"});
            toast.error("Stop request not confirmed; awaiting the image job.");
          }
        });
      return;
    }
    const controller = activeChatAbortRef.current;
    if (!controller || controller.signal.aborted) {
      setTyping(false);
      stopAvatarSpeaking(true);
      return;
    }

    controller.abort(new Error("SarahMemory chat request stopped by user"));
    activeChatAbortRef.current = null;
    setTyping(false);
    stopAvatarSpeaking(true);
    addMessage({ role: "assistant", content: "Stopped." });

    try {
      api.avatar.setListening(false).catch(() => {});
      postAvatarEvent("success").catch(() => {});
    } catch {
      // non-critical avatar sync
    }
  }, [addMessage, setTyping]);

  // Unified send (used by composer + follow-ups + regenerate)
  const sendText = async (text: string, files?: File[], options?: { ingest?: boolean; followup?: ChatFollowUpReference }) => {
    const clean = (text || "").trim();
    let cleanForBackend = clean;
    if (!clean) return;
    const requestTarget = !files?.length&&!options?.followup&&(parseWorldCitizenRequest(clean)?.explicit||parseWorldEnvironmentRequest(clean)) ? "world_avatar" : communicationTarget;
    if (isTyping || useSarahStore.getState().isTyping) return;
    const field = isFieldRequest(clean);
    if (field && (requestTarget !== "gcaios" || files?.length || options?.followup)) {
      toast.error("Use GCAIOS chat with a standalone field command and no attachments.");
      return;
    }
    if(requestTarget==="world_avatar" && !isLocalWorldHardwareOrigin(getApiBase(),window.location.href)){toast.error("World Avatar chat requires the local same-origin bridge.");return;}
    if(requestTarget==="world_avatar" && files?.length){toast.error("Switch to GCAIOS for attachments and file operations.");return;}
    // Explicit /forge handoff opens an editable NAILDE draft. Chat never
    // submits an agent launch, approval, or shell command on this route.
    if (requestTarget==="gcaios" && !files?.length && /^\/forge(?:\s+|$)/i.test(clean)) {
      const objective = clean.replace(/^\/forge\s*/i, "").trim().slice(0, 1200);
      addMessage({ role: "user", content: clean });
      if (!objective) {
        addMessage({ role: "assistant", content: "Usage: /forge <mission objective>. No agent was launched." });
        return;
      }
      try { window.sessionStorage.setItem("sarah:forge:pending-objective", objective); } catch { /* optional */ }
      useNavigationStore.getState().setCurrentScreen("nailde");
      window.dispatchEvent(new CustomEvent("sarah:forge-open", { detail: { objective } }));
      addMessage({ role: "assistant", content: "Opened SMAgent Forge in NAILDE with a mission draft. A sandbox workspace and governed seal are required before evaluation; no execution occurred." });
      return;
    }

    // If user is near bottom, keep it pinned there as new content comes in
    shouldAutoScrollRef.current = true;

    const priorMessages = [...useSarahStore.getState().messages];
    const originatingMessageId = addMessage({ role: "user", content: clean, meta:{communication_target:requestTarget}, attachments: (files||[]).map((f:any, i:number)=>({ id: `${Date.now()}_${i}`, name: f.name, type: f.type || "application/octet-stream", size: f.size })) });
    const originatingThreadId = useSarahStore.getState().activeThreadId;
    setTyping(true);

// -------------------------------------------------------------------
// Local-only manual ingestion: "EAT THIS" + attachments
// - Will NOT send content to remote APIs.
// - Uses appsys.py endpoint: POST /api/ingest/eat_this
// -------------------------------------------------------------------
const cmd = (clean || "").trim().toLowerCase();
const hasFiles = Array.isArray(files) && files.length > 0;
let creativeReferenceSha256:string|undefined;
const priorUserTurns=priorMessages.filter(m=>m.role==="user").slice(-2);
const portraitRetry=/^try again[?.!]*$/i.test(clean.trim())&&priorUserTurns.length===2&&isSelfPortraitRequest(priorUserTurns[0].content)&&/^(?:that is|that's) (?:just )?an? (?:image|picture) of your (?:leg|foot|arm)[?.!]*$/i.test(priorUserTurns[1].content.trim());
const selfPortrait=requestTarget==="gcaios"&&!hasFiles&&!options?.followup&&(isSelfPortraitRequest(clean)||portraitRetry);
if(selfPortrait&&portraitRetry)cleanForBackend="Create another image of yourself";
const repairApprovalCommand = normalizeRepairApprovalCommand(clean);

if (repairApprovalCommand && requestTarget==="gcaios") {
  await handleRepairApprovalCommand(repairApprovalCommand, originatingThreadId, originatingMessageId);
  return;
}

if (hasFiles && (cmd === "eat this" || options?.ingest)) {
  try {
    const data=await uploadSarahFiles(files||[],"/api/ingest/eat_this");
    setTyping(false);
    const learned = Number(data?.learned || 0);
    const count = Number(data?.files?.length || (files || []).length);
    addMessage({
      role: "assistant",
      content: data?.review_only === true ? `✅ Ingest complete. Retained ${learned} local review record(s) from ${count} uploaded file(s). These are unverified knowledge candidates, not verified facts or model training.` : `✅ Ingest complete. Learned ${learned} item(s) from ${count} file(s).`,
      meta:{communication_target:requestTarget,reply_to_message_id:originatingMessageId},
    }, originatingThreadId);

    // optional UI toast action via bus
    try {
      window.dispatchEvent(
        new CustomEvent("sarah:ui", {
          detail: {
            source: "chat",
            ts: Date.now(),
            actions: [{ type: "toast", payload: { kind: "success", message: `Ingested ${count} file(s)` } }],
          },
        })
      );
    } catch {}

    return;
  } catch (e: any) {
    setTyping(false);
    const msg = e?.message ? String(e.message) : "Ingest failed";
    toast.error(msg);
    addMessage({ role: "assistant", content: `❌ ${msg}`, meta:{communication_target:requestTarget,reply_to_message_id:originatingMessageId} }, originatingThreadId);
    return;
  }
}

if (hasFiles && requestTarget==="gcaios" && !options?.ingest && isImageTo3DRequest(clean) &&
    files!.every(f=>["image/png","image/jpeg","image/webp"].includes(f.type))) {
  setTyping(false);
  addMessage({role:"assistant",content:"Image-to-3D reconstruction is not a verified local Creative Studios capability yet. No image upload or 2D substitution was performed. Use Creative Studios References to study the selected image; 3D reconstruction requires a separate verified geometry pipeline.",meta:{communication_target:requestTarget,reply_to_message_id:originatingMessageId}},originatingThreadId);
  return;
}
if(selfPortrait&&!options?.ingest){
  try{
    const reference=readSelfPortrait();
    if(!reference)throw Error("Open my compatible High 3D avatar first so I can use my own rendered appearance.");
    const rec=await api.media.studyImageReference({prompt:"Study the explicitly requested isolated SarahMemory GLB self-portrait reference",seed_image:reference});
    if(!rec?.ok||!/^([a-f0-9]{64})$/.test(rec.reference?.source_sha256||""))throw Error("My avatar reference was not confirmed by Creative Studios.");
    creativeReferenceSha256=rec.reference.source_sha256;
    // Distinguish the exact captured avatar from the model's artistic interpretation.
    // The approved local reference route returns the saved, hash-addressed PNG.
    const preview=new URL("/api/creative/image/reference?sha256="+creativeReferenceSha256,window.location.origin).href;
    addMessage({role:"assistant",content:"Here is my isolated 3D avatar reference. I'll use it for the illustration; the artistic result may differ.",images:[{type:"image",status:"complete",preview}],meta:{source:"creative_progress",communication_target:requestTarget,reply_to_message_id:originatingMessageId,do_not_learn:true}},originatingThreadId);
  }catch(e:any){
    setTyping(false);addMessage({role:"assistant",content:"I couldn't prepare a grounded self-portrait. "+String(e?.message||e),meta:{communication_target:requestTarget,reply_to_message_id:originatingMessageId}},originatingThreadId);return;
  }
}
const creativeSourceJobId = [...priorMessages].reverse().find(m=>m.role==="assistant"&&m.response_type==="creative_result_card"&&m.task?.result?.ok===true&&m.task?.result?.status==="completed"&&typeof m.task?.result?.job_id==="string"&&/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(m.task.result.job_id))?.task?.result?.job_id as string|undefined;
if (hasFiles && requestTarget==="gcaios" && !options?.ingest && isCreativeImageRequest(clean,priorMessages,creativeSourceJobId) &&
    files!.every(f=>["image/png","image/jpeg","image/webp"].includes(f.type))) {
  try {
    if(files!.length!==1)throw Error("Select one image for this edit, or use Creative Studios References to study a batch.");
    const seed=await readCreativeReferenceFile(files![0],"multipart");
    const rec=await api.media.studyImageReference({prompt:"Study user-selected image for local reference edit",seed_image:seed});
    if(!rec?.ok||!/^([a-f0-9]{64})$/.test(rec.reference?.source_sha256||""))throw Error(rec?.reason||rec?.error||"Reference study was not confirmed");
    creativeReferenceSha256=rec.reference.source_sha256;
  }catch(e:any){
    setTyping(false);
    addMessage({role:"assistant",content:"Image reference was not accepted: "+String(e?.message||e),meta:{communication_target:requestTarget,reply_to_message_id:originatingMessageId}},originatingThreadId);
    return;
  }
}
if (hasFiles && !creativeReferenceSha256) {
  try {
    const {saved}=await uploadSarahFiles(files||[],"/api/files/upload");
    const receipts = saved.map((item: any) => `- ${item.name || "file"} | ${item.path || "path unavailable"} | SHA-256 ${item.sha256 || "unavailable"}`).join("\n");
    addMessage({
      role: "assistant",
      content: `Uploaded ${saved.length || files?.length || 0} file(s) to the governed local file store.${receipts ? `\n\n${receipts}` : ""}`,
    }, originatingThreadId);
    const context=receipts.length<=5000?receipts:saved.length+" files saved. Showing the first complete receipts that fit the chat context.\n"+receipts.slice(0,5000).split("\n").slice(0,-1).join("\n");
    cleanForBackend = clean+"\n\nVerified uploaded-file context:\n"+context;
  } catch (error: any) {
    setTyping(false);
    const message = String(error?.message || error || "File upload failed");
    toast.error(message);
    addMessage({ role: "assistant", content: `File upload failed: ${message}`, meta:{communication_target:requestTarget,reply_to_message_id:originatingMessageId} }, originatingThreadId);
    return;
  }
}



    try {
      if(!field && requestTarget==="gcaios") await api.avatar.setListening(true);
      if(!field && requestTarget==="gcaios") postAvatarEvent("busy").catch(() => {});
    } catch {}

    let requestController: AbortController | null = null;
    let chatImageJobId: string | undefined;

    try {
      // Never feed World observation turns into a general provider's history.
      const visionRetry=requestTarget==="gcaios"&&!hasFiles&&!options?.followup?visionConfidenceFollowup(cleanForBackend,priorMessages):undefined;
      if(visionRetry)cleanForBackend=visionRetry;
      const mediaComparisonContext = requestTarget==="gcaios" && !hasFiles && !options?.followup
        ? mediaComparisonFollowupContext(cleanForBackend,priorMessages) : undefined;
      const eligible = requestTarget === "world_avatar" ? [] : excludeConversationalSelfHistory(excludeMediaPlaybackHistory(priorMessages)).filter(m=>m.meta?.communication_target!=="world_avatar" && m.response_type!=="chat_bridge_diagnostic" && m.response_type!=="command_error_card" && m.meta?.source!=="creative_progress" && m.meta?.intent!=="generated_image_observation" && m.meta?.source_execution_trace?.status!=="not_answered");
      const clarification = requestTarget==="gcaios"&&!hasFiles&&!options?.followup?creativeClarificationFollowup(cleanForBackend,priorMessages):undefined;
      if(clarification)cleanForBackend=clarification;
      let history = eligible.filter(m=>m.meta?.source!=="creative_progress"&&m.meta?.intent!=="generated_image_observation").slice(-15);
      let followup = requestTarget === "gcaios" ? options?.followup : undefined;
      const typedAction = requestTarget === "gcaios" && !files?.length ? chatFollowUpAction(clean) : undefined;
      if (!followup && typedAction) {
        for (let ai = eligible.length - 1; ai >= 0; ai--) {
          const candidate = eligible[ai];
          if (candidate.role !== "assistant") continue;
          const ref = candidate.meta?.context_anchor_question_id || candidate.meta?.reply_to_message_id;
          const earlier = eligible.slice(0, ai);
          const root = earlier.find(m => m.role === "user" && m.id === ref && !chatFollowUpAction(m.content)) || [...earlier].reverse().find(m => m.role === "user" && !chatFollowUpAction(m.content));
          if (!root) break;
          // A known legacy identity misroute is not a usable informational anchor.
          if (candidate.meta?.source === "api_chat_session_speaker_context" && !/^(?:i am|i'm|my name is|i created|i designed)\b/i.test(root.content.trim())) continue;
          followup = { action: typedAction, question_id: root.id, answer_id: candidate.id };
          break;
        }
      }
      if (followup) {
        const qi = eligible.findIndex(m => m.id === followup.question_id && m.role === "user");
        const ai = eligible.findIndex(m => m.id === followup.answer_id && m.role === "assistant");
        if (qi < 0 || ai <= qi) throw new Error("Referenced conversation answer is unavailable.");
        // Prioritize the selected pair within the existing wire budget, even for an older reply.
        history = [eligible[qi], eligible[ai]];
      }
      const messageHistory = history.map(m => ({ role: m.role, content: followup ? m.content.slice(0, m.role === "user" ? 360 : 1400) : m.content, id:m.id }));
      messageHistory.push({ role: "user" as const, content: cleanForBackend, id:originatingMessageId });

      requestController = new AbortController();
      activeChatAbortRef.current = requestController;

      if (requestTarget==="gcaios" && (!hasFiles || creativeReferenceSha256) && !followup && isCreativeImageRequest(cleanForBackend,messageHistory,creativeSourceJobId) && (!isUnspecifiedCreativeImageRequest(cleanForBackend)||!!creativeReferenceSha256)) {
        addMessage({role:"assistant",content:"Absolutely — I'll work on that image now. It may take a few minutes. I'll inspect the saved result when it's ready.",meta:{source:"creative_progress",communication_target:requestTarget,reply_to_message_id:originatingMessageId,do_not_learn:true}},originatingThreadId);
        chatImageJobId = api.media.createJobId("chatimg");
        const creative = useCreativeCacheStore.getState();
        creative.beginChatImage({id:chatImageJobId,prompt:cleanForBackend,status:"running"});
        // Respect the existing UI automation permission. This opens Art before
        // inference finishes; it does not launch a second generation request.
        enqueueUiActions([
          {type:"navigate",payload:{screen:"studios",app:"studio",reason:"chat_image_requested"}},
          {type:"desktop.set_app",payload:{app:"studio",reason:"chat_image_requested"}},
          {type:"window.open",payload:{id:"studio",reason:"chat_image_requested"}},
        ],"chat_image_request");
      }

      const response = await api.chat.sendMessage(messageHistory, {
        conversationId: originatingThreadId || undefined,
        lane: requestTarget==="world_avatar"||selfPortrait?"local":String((settings as any)?.mode || "any"),
        localOnly: requestTarget==="world_avatar"||selfPortrait||Boolean((settings as any)?.localOnlyMode || (settings as any)?.mode === "local"),
        communicationTarget:requestTarget,
        creativeImageJobId:chatImageJobId,
        creativeSourceJobId,
        creativeReferenceSha256,
        followup,
        mediaComparisonContext,
        selfOutfitFollowup:requestTarget==="gcaios"&&!hasFiles&&!followup?selfOutfitFollowup(cleanForBackend,priorMessages):undefined,
        worldObservation: requestTarget==="world_avatar"&&!document.hidden?worldObservationChannel.readForChat(cleanForBackend):undefined,
        signal: requestController.signal,
      });

      if (chatImageJobId) {
        const completed = response?.ok===true && response?.response_type==="creative_result_card"
          && response.task?.result?.job_id===chatImageJobId;
        const reported = response?.task?.result?.job_id===chatImageJobId || response?.blocked;
        useCreativeCacheStore.getState().updateChatImage(chatImageJobId,{
          status:completed?"complete":reported?"error":"unconfirmed",
          detail:completed?undefined:response.content || response.error || "Image result not confirmed.",
        });
      }
      setTyping(false);
      if (activeChatAbortRef.current === requestController) {
        activeChatAbortRef.current = null;
      }

      if (response?.error) {
        toast.error(response.error);
        if(requestTarget==="gcaios") postAvatarEvent("error").catch(() => {});
        // Preserve task and approval metadata even if execution was blocked.
        addMessage({
          role: "assistant",
          content: response.content || response.reply || response.error || "SarahMemory returned an error without a presentable diagnostic.",
          response_type: response.response_type || "command_error_card",
          chips: response.chips,
          actions: response.actions,
          pending_action_id: response.pending_action_id,
          mission_id: response.mission_id,
          task_id: response.task_id,
          task: response.task,
          tasks: response.tasks,
          pending_actions: response.pending_actions,
          capability: response.capability,
          meta: {...response.meta,communication_target:requestTarget,reply_to_message_id:originatingMessageId},
        }, originatingThreadId);
        return;
      }

      addMessage({
        role: "assistant",
        content: response.content,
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
        meta: {...response.meta,communication_target:requestTarget,reply_to_message_id:originatingMessageId},
      }, originatingThreadId);
      // Playback observations stay in the local chat view, not subsequent model history or synthesis.
      if (field || response.meta?.source==="media_player_observation" || useSarahStore.getState().activeThreadId !== originatingThreadId) return;
      // A denied or failed task must not trigger success-state avatar actions.
      if (response.blocked || response.ok === false) {
        if(requestTarget==="gcaios") postAvatarEvent("error").catch(() => {});
        return;
      }
      if(requestTarget==="gcaios"){
        dispatchAssistantActions(response);
        if(response.meta?.source==="media_control"){
          const action=(response.actions??[]).find((a:any)=>a?.type==="media.command") as any;
          const command=action?.payload?.command,receipt=action?.payload?.receipt_id;
          if(typeof receipt==="string"&&["play","pause","stop"].includes(command)&&receipt===response.meta?.audit_id){
            void confirmMediaCommand(receipt,command,()=>useSarahStore.getState().mediaCommandAccepted?.receipt===receipt,
              {conversationId:originatingThreadId??undefined}).then(observed=>{
              if(useSarahStore.getState().activeThreadId!==originatingThreadId)return;
              addMessage({role:"assistant",content:observed?.content??"I could not verify the requested playback state. Check the Media Player or use the publisher controls if required.",
                meta:{...observed?.meta,source:"media_player_observation",communication_target:requestTarget,reply_to_message_id:originatingMessageId}},originatingThreadId);
            }).catch(()=>{/* the original receipt remains a request only */});
          }
        }
        startAvatarSpeaking(response);
      }

      // IMPORTANT: this is now hit for *normal sends* and *follow-ups/regenerate*
      if (requestTarget==="gcaios" && mediaState.voiceEnabled && settings.autoSpeak) {
        await speakResponse(response.content);
      }
    } catch (error) {
      if(chatImageJobId) useCreativeCacheStore.getState().updateChatImage(chatImageJobId,{
        status:"unconfirmed",detail:"The Bridge did not return a confirmed image result. Check the task before retrying.",
      });
      if (requestController?.signal.aborted || (error instanceof Error && error.message.includes("stopped by user"))) {
        return;
      }
      console.error("Chat send error:", error);
      if(requestTarget==="gcaios") postAvatarEvent("error").catch(() => {});
      setTyping(false);
      toast.error("Failed to send message");
      addMessage({
        role: "assistant",
        content: "I'm having trouble connecting right now. Please try again in a moment.",
        meta:{communication_target:requestTarget,reply_to_message_id:originatingMessageId},
      }, originatingThreadId);
    } finally {
      if (requestController && activeChatAbortRef.current === requestController) {
        activeChatAbortRef.current = null;
      }
      try {
        if(!field && requestTarget==="gcaios") await api.avatar.setListening(false);
      } catch {}
    }
  };

  // Dynamic padding so bottom never hides behind composer/dock
  const messagesPaddingBottom = isMobile
    ? "12px"
    : "calc(var(--composer-h,72px) + 12px)";

  return (
    <div className="h-full w-full flex flex-col min-h-0 overflow-hidden">
      <div className="shrink-0 flex flex-wrap items-center gap-2 border-b border-border px-3 py-2 text-xs">
        <label className="flex min-w-0 items-center gap-2">Talk to
          <select aria-label="Communication target" disabled={isTyping} value={communicationTarget} onChange={e=>setCommunicationTarget(e.target.value==="world_avatar"?"world_avatar":"gcaios")} className="min-h-9 min-w-0 rounded border border-border bg-background px-2 text-foreground">
            <option value="gcaios">GCAIOS</option><option value="world_avatar">World Avatar</option>
          </select>
        </label>
        <label className="flex min-w-0 items-center gap-2">Source
          <select aria-label="Chat source mode" disabled={isTyping||communicationTarget==="world_avatar"} value={communicationTarget==="world_avatar"?"local":settings.localOnlyMode?"local":String(settings.mode||"any").toLowerCase()} onChange={e=>updateSettings({mode:e.target.value,localOnlyMode:e.target.value==="local"})} className="min-h-9 rounded border border-border bg-background px-2 text-foreground">
            <option value="any">ANY</option><option value="auto">AUTO</option><option value="local">LOCAL</option><option value="web">WEB</option><option value="api">API</option>
          </select>
        </label>
        <span role="status">{communicationTarget==="world_avatar"?"Local simulation only · read only":`Requested: ${String(settings.mode||"any").toUpperCase()} · ${settings.localOnlyMode||settings.mode==="local"?"request offline":backendLock===true?"backend sources restricted":backendLock===false?"backend network eligible; governance applies":"backend policy unknown"}`}</span>
        <button type="button" onClick={()=>void refreshSourcePolicy()} className="min-h-9 rounded border border-border px-2">Refresh policy</button>
        {communicationTarget==="gcaios"&&requestedSource!=="local"&&backendLock===true&&<p className="w-full text-muted-foreground">Backend restrictions: {sourceHolds.join(", ")}. Source selection does not override owner-controlled permissions.</p>}
        {communicationTarget==="gcaios"&&backendLock===true&&backendPolicy?.source_policy_inputs&&<details className="w-full text-muted-foreground"><summary>Owner policy diagnostics (API PID {backendPolicy.source_policy_process_id??"unknown"})</summary>{Object.entries(backendPolicy.source_policy_inputs).map(([key,row])=><div key={key}>{key}: process env {String(row.process_environment??"unset")} · saved {String(row.saved_setting??"unset")} · effective {String(row.effective??"unknown")}</div>)}</details>}
        {communicationTarget==="gcaios"&&requestedSource==="api"&&backendPolicy&&<p className="w-full text-muted-foreground">OpenAI: {backendPolicy.openai_provider_enabled?"enabled":"disabled"} · environment key {backendPolicy.openai_key_present===true?"present":backendPolicy.openai_key_present===false?"not detected":"not reported"}. This does not confirm provider connectivity or billing.</p>}
      </div>
      <ChatWorldObservation onAsk={communicationTarget==="world_avatar"?question=>void sendText(question):undefined} disabled={isTyping} />
      {/* Messages Area - ONLY scrollable element */}
      <div
        ref={scrollContainerRef}
        className="flex-1 min-h-0 overflow-y-auto px-3 sm:px-4 py-2 sm:py-4"
        style={{ paddingBottom: messagesPaddingBottom }}
      >
        <div className="max-w-3xl mx-auto space-y-3 sm:space-y-4">
          {messages.map((message) => (
            <ChatMessage key={(message as any).id} message={message} onSendFollowUp={communicationTarget==="gcaios"&&message.meta?.communication_target!=="world_avatar"?sendText:undefined} />
          ))}
          {isTyping && <TypingIndicator />}

          {/* Sentinel for reliable scroll-to-bottom */}
          <div ref={bottomRef} />
        </div>
      </div>

      {/* Composer */}
      <ChatComposer
        onSendText={sendText}
        isSending={isTyping}
        onStopSending={stopChatRequest}
        onMicStateChange={handleComposerMicState}
      />
    </div>
  );
}
