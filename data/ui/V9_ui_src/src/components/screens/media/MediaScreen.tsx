import { createPortal } from "react-dom";
import { useState, useEffect, useMemo, useRef, useCallback, useLayoutEffect } from "react";
import {
  Play,
  Pause,
  SkipBack,
  SkipForward,
  Volume2,
  VolumeX,
  Loader2,
  Music,
  Video,
  Image,
  Camera, FolderOpen, Square, Settings2, Film,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { ScrollArea } from "@/components/ui/scroll-area";
import { Slider } from "@/components/ui/slider";
import { useCreativeCacheStore, type CachedItem } from "@/stores/useCreativeCacheStore";
import { cn } from "@/lib/utils";
import { useNavigationStore } from "@/stores/useNavigationStore";
import { useSarahStore, setMediaMusicRhythm } from "@/stores/useSarahStore";
import { useWindowStore } from "@/stores/useWindowStore";
import { apiFetch, getApiBase } from "@/lib/config";
import { registerMediaPlaybackReader, readHomePublisherAnchor, type MediaPlaybackSnapshot } from "@/lib/api";
import { publishHomeMediaCatalog } from "@/lib/avatarEmbodiment";
import { WebcamOverlay } from "@/components/avatar/WebcamOverlay";
import hlsEngineUrl from "hls.js/dist/hls.min.js?url";

type ResolvedMediaKind = "audio" | "video" | "image" | "unknown";

const SEEK_STEP_SECONDS = 10;

type PublicSource = {
  Category: string; Source: string; Coverage: string; "Web page": string;
  "Feed format": string; "Feed URL": string; "Timing or access notes": string;
  "Publisher reference": string; "Checked on": string;
};
type DirectMediaKind = "audio" | "video" | "image";
type StudyKnowledgeState = {ok?:boolean;eligible?:boolean;promoted?:boolean;missing?:boolean;record?:{proof?:{equation?:string;rectangle_ratio?:string[]|null}}};
type StudySceneTrial = {agent:string;scale:number;area:number;design:{style:string;floors:number;width:number;depth:number;floorHeight:number;parts:number;era:number}};
type StudySceneExperiment = {ok?:boolean;scope?:string;trials?:StudySceneTrial[];selected?:StudySceneTrial;objective?:string;artifact?:{ok:boolean;format:string;content:string;sha256:string};artifact_measurement?:{ok:boolean;vertices:number;faces:number}};
type StudyReview = {ok?:boolean;observations?:number;duplicate_excerpts?:number;relationship_keys?:number;conflicts?:{first_index:number;second_index:number;subject:string;predicate:string;object:string}[];arithmetic?:{verified:number;contradicted:number}};
type StudyEvidenceCard = { sha256:string; kind:"caption"|"teaching"; category:string; source_sha256:string; input_sha256:string; start_s:number|null; end_s:number|null; keywords:string[]; equation:string; note:string; verification:string; verified:boolean; authenticity:string; created_at:string };

type VlcAudioTrack = { key: string; label: string };
type VlcDetails = { session_id?: string; audio_tracks?: unknown; audio_choice?: string; decode_mode?: string; hardware_verified?: boolean; output_ready?: boolean; avi_video_state?: string; status?: string; diagnostic_code?: string; exit_code?: number | null };
function vlcAudioTracks(value: unknown): VlcAudioTrack[] {
  if (!Array.isArray(value) || value.length > 32) return [];
  const seen = new Set<string>();
  const result: VlcAudioTrack[] = [];
  for (const row of value) {
    if (!row || typeof row.key !== "string" || !/^(?:id:[0-9]{1,10}|lang:[a-z]{2,3})$/.test(row.key) || typeof row.label !== "string" || seen.has(row.key)) continue;
    seen.add(row.key); result.push({key:row.key,label:row.label.slice(0,320)});
  }
  return result;
}
type AuxiliaryMedia = { kind: DirectMediaKind | "embed"; src: string; title: string; remote: boolean; format?: "hls"; discovered?: boolean; vlc?: boolean; music?: boolean; corsFallback?: boolean };
type MediaCandidate = { url: string; kind: DirectMediaKind | "embed" | "hls"; title: string; discovery: string };
type IPTVChannel = { index: number; name: string; group: string; tvg_id: string; url: string; kind: "hls" | "video" | "audio" };
const HLS_FRAME_PATH = "/api/media/hls/player";
const IPTV_MASTER = "https://iptv-org.github.io/iptv/index.m3u";
const IPTV_MAX_CHANNELS = 30000;
const IPTV_VISIBLE_LIMIT = 300;

const MEDIA_CATALOG_SHA256 = "73734d7c0314919ea2b9446cf7a829b9b4f2ef4173928c11365b4bd56fd1d83b";

function publicDiscoveredUrl(raw: string): string | null {
  const url = publicHttpsUrl(raw);
  if (!url) return null;
  const u = new URL(url);
  if (u.port || !/^[a-z0-9](?:[a-z0-9.-]*[a-z0-9])?\.[a-z][a-z0-9-]*$/i.test(u.hostname) ||
    /\.(local|localhost|internal|test|invalid|onion)$/i.test(u.hostname) || raw.includes("\\")) return null;
  return url;
}

function normalizeMediaInput(raw: string): string | null {
  const trimmed = raw.trim();
  const candidate = /^(?:www\.youtube\.com|youtube\.com|m\.youtube\.com|youtu\.be|www\.youtube-nocookie\.com|player\.vimeo\.com)\//i.test(trimmed) ? `https://${trimmed}` : trimmed;
  return publicDiscoveredUrl(candidate);
}

function youtubeStart(value: string | null): number | null {
  if (!value) return null;
  if (/^\d{1,6}s?$/.test(value)) return Number.parseInt(value, 10);
  const parts = /^(?:(\d{1,3})h)?(?:(\d{1,3})m)?(?:(\d{1,3})s)?$/i.exec(value);
  if (!parts || !parts.slice(1).some(Boolean)) return null;
  const seconds = Number(parts[1] || 0) * 3600 + Number(parts[2] || 0) * 60 + Number(parts[3] || 0);
  return seconds <= 999999 ? seconds : null;
}

function publisherEmbedUrl(raw: string): string | null {
  const url = normalizeMediaInput(raw);
  if (!url) return null;
  const u = new URL(url);
  const youtube = ["www.youtube.com", "youtube.com", "m.youtube.com", "www.youtube-nocookie.com", "youtu.be"].includes(u.hostname);
  if (youtube) {
    let id: string | null = null;
    if (u.hostname === "youtu.be") id = /^\/([A-Za-z0-9_-]{11})\/?$/.exec(u.pathname)?.[1] ?? null;
    else if (u.hostname !== "www.youtube-nocookie.com" && u.pathname === "/watch" && u.searchParams.getAll("v").length === 1) id = u.searchParams.get("v");
    else if (u.hostname === "www.youtube-nocookie.com") id = /^\/embed\/([A-Za-z0-9_-]{11})\/?$/.exec(u.pathname)?.[1] ?? null;
    else id = /^\/(?:embed|shorts|live)\/([A-Za-z0-9_-]{11})\/?$/.exec(u.pathname)?.[1] ?? null;
    const list = u.searchParams.getAll("list").length === 1 ? u.searchParams.get("list") : null;
    const validList = list && /^[A-Za-z0-9_-]{10,100}$/.test(list) ? list : null;
    const playlistPage = ["/playlist", "/embed", "/embed/videoseries"].includes(u.pathname.replace(/\/$/, ""));
    if (id && !/^[A-Za-z0-9_-]{11}$/.test(id)) return null;
    if (!id && (!playlistPage || !validList || u.hostname === "youtu.be")) return null;
    // Only official player paths, video and playlist identifiers; never forward
    // tracking, credentials, arbitrary embed parameters or third-party redirects.
    const player = new URL(id ? `https://www.youtube-nocookie.com/embed/${id}` : "https://www.youtube-nocookie.com/embed");
    player.searchParams.set("autoplay", "1");
    player.searchParams.set("mute", "1");
    player.searchParams.set("playsinline", "1");
    if (validList) { player.searchParams.set("listType", "playlist"); player.searchParams.set("list", validList); }
    const start = youtubeStart(u.searchParams.get("start") ?? u.searchParams.get("t"));
    if (start !== null) player.searchParams.set("start", String(start));
    return player.href;
  }
  if (u.hostname !== "player.vimeo.com" || !/^\/video\/[0-9]{1,20}$/.test(u.pathname)) return null;
  u.searchParams.set("autoplay", "1");
  u.searchParams.set("muted", "1");
  return u.href;
}

function publisherPageUrl(raw: string): string | null {
  const canonical = publisherEmbedUrl(raw);
  if (!canonical) return null;
  const u = new URL(canonical);
  if (u.hostname !== "www.youtube-nocookie.com") return canonical;
  const id = /^\/embed\/([A-Za-z0-9_-]{11})$/.exec(u.pathname)?.[1];
  const list = u.searchParams.get("list");
  const page = new URL(id ? "https://www.youtube.com/watch" : "https://www.youtube.com/playlist");
  if (id) page.searchParams.set("v", id);
  if (list) page.searchParams.set("list", list);
  if (u.searchParams.has("start")) page.searchParams.set("t", u.searchParams.get("start")!);
  return page.href;
}

function sameOriginMediaBackend(): boolean {
  try { return new URL(getApiBase(), window.location.href).origin === window.location.origin; }
  catch { return false; }
}

function localVlcBackend(): boolean {
  try { return sameOriginMediaBackend() && ["localhost", "127.0.0.1", "[::1]"].includes(new URL(getApiBase(), window.location.href).hostname); }
  catch { return false; }
}

function safeMediaCandidates(value: unknown): MediaCandidate[] {
  if (!Array.isArray(value)) return [];
  const out: MediaCandidate[] = [];
  for (const row of value.slice(0, 8)) {
    if (!row || typeof row.url !== "string" || !["audio", "video", "image", "embed", "hls"].includes(row.kind)) continue;
    const url = publicDiscoveredUrl(row.url);
    if (!url || (row.kind === "embed" && !publisherEmbedUrl(url)) || out.some(c => c.url === url)) continue;
    out.push({url, kind: row.kind, title: typeof row.title === "string" ? row.title.slice(0, 160) : "", discovery: row.discovery === "catalog_direct" ? "catalog_direct" : "publisher_metadata"});
  }
  return out;
}

function safeIptvChannels(value: unknown): IPTVChannel[] {
  if (!Array.isArray(value) || value.length > IPTV_MAX_CHANNELS) return [];
  const out: IPTVChannel[] = [];
  const seen = new Set<string>();
  for (const [index, row] of value.entries()) {
    if (!row || typeof row.url !== "string" || typeof row.name !== "string" || !["hls", "video", "audio"].includes(row.kind)) continue;
    const url = publicDiscoveredUrl(row.url);
    if (!url || seen.has(url) || /\.(m3u|html?|xml|json)$/i.test(new URL(url).pathname)) continue;
    const name = row.name.replace(/[\x00-\x1f\x7f]/g, " ").trim().slice(0, 180);
    if (!name) continue;
    seen.add(url);
    out.push({index, name, url, kind: row.kind, group: typeof row.group === "string" ? row.group.slice(0, 160) : "Uncategorized", tvg_id: typeof row.tvg_id === "string" ? row.tvg_id.slice(0, 180) : ""});
  }
  return out;
}

function filterIptvChannels(rows: IPTVChannel[], group: string, query: string): IPTVChannel[] {
  const terms = query.trim().toLowerCase().split(/\s+/).filter(Boolean).slice(0, 12);
  return rows.filter(row => (group === "All" || row.group === group) && terms.every(term => `${row.name} ${row.group} ${row.tvg_id}`.toLowerCase().includes(term)));
}

function isRadioCandidate(row: IPTVChannel): boolean {
  // Metadata only: audio containers or explicitly radio-labelled station names/groups.
  // Music TV channels are not automatically classified as terrestrial radio.
  return row.kind === "audio" || /\bradio\b|\b(?:am|fm)\s*\d{2,4}(?:\.\d+)?\b|\b\d{2,4}(?:\.\d+)?\s*(?:am|fm)\b/i.test(`${row.name} ${row.group}`);
}

function localMusicFiles(files: ArrayLike<File>): File[] {
  const result: File[] = [];
  // Keep only explicitly selected audio files; no directory scan or file reads.
  for (let i = 0; i < Math.min(files.length, 500); i++) {
    const file = files[i];
    if (file && mediaKindForFile(file) === "audio") result.push(file);
  }
  return result;
}

function nextMusicIndex(index: number, count: number, direction: number, repeat: boolean): number {
  if (!Number.isInteger(index) || !Number.isInteger(count) || count < 1 || index < 0 || index >= count || ![-1, 1].includes(direction)) return -1;
  const next = index + direction;
  return next >= 0 && next < count ? next : repeat ? (next + count) % count : -1;
}

function isMediaCatalogCandidate(record: PublicSource): boolean {
  return ["", "RSS", "ATOM", "JPEG", "GIF", "PNG", "WEBP", "MP4", "MP3", "HLS", "M3U8"].includes(String(record["Feed format"] || "").trim().toUpperCase());
}

function preferredMediaIndex(rows: MediaCandidate[], nativeHls: boolean): number {
  const i = rows.findIndex(r => r.kind === "video" || r.kind === "audio" || r.kind === "embed" || (r.kind === "hls" && nativeHls));
  return i >= 0 ? i : 0;
}

function discoveryMessage(status: string): string {
  if (status === "data_source_not_media") return "This is a structured data source, not playable media. Use Research in chat.";
  if (status === "no_advertised_media") return "No public playable URL was advertised in the retrieved metadata. Try the publisher page; the stream may require its own player.";
  if (status.startsWith("publisher_http_")) return `Publisher returned HTTP ${status.slice(15)}; no stream was loaded.`;
  if (status === "provider_cooldown") return "Publisher is temporarily cooling down; try again later.";
  if (status.includes("policy")) return "External source access is unavailable or revoked.";
  return `Discovery did not return playable media (${status}).`;
}

function publicHttpsUrl(raw: string): string | null {
  // Never treat source notes, browser schemes, local file paths, or VLC options as URLs.
  if (!raw || raw.length > 2048 || /[\x00-\x20\x7f]/.test(raw)) return null;
  try {
    const u = new URL(raw);
    if (u.protocol !== "https:" || !u.hostname || u.username || u.password) return null;
    return u.href;
  } catch { return null; }
}

function mediaKindForFile(file: File): "audio" | "video" | "image" | null {
  if (file.type.startsWith("audio/") || /\.(mp3|wav|ogg|m4a|aac|flac|opus)$/i.test(file.name)) return "audio";
  if (file.type.startsWith("video/") || /\.(mp4|webm|mov|mkv|avi|m4v|ogv)$/i.test(file.name)) return "video";
  if (/^image\/(jpeg|png|gif|webp|bmp|avif)$/.test(file.type) || /\.(jpe?g|png|gif|webp|bmp|avif)$/i.test(file.name)) return "image";
  return null;
}

function browserNetworkAllowed(localOnly: boolean): boolean {
  return !localOnly && (window as any).SARAH_LOCAL_ONLY !== true && (window as any).SARAH_UI_BOOT?.localOnly !== true;
}

async function mediaNetworkPolicy(localOnly: boolean, signal?: AbortSignal): Promise<boolean> {
  if (!browserNetworkAllowed(localOnly)) return false;
  try {
    const result = await apiFetch<{ok?: boolean; settings?: Record<string, unknown>}>("/api/settings", { method: "GET", cache: "no-store", redirect: "error", timeoutMs: 4000, signal });
    const p = result.settings;
    return result.ok === true && p?.source_policy_observed === true && p.local_only === false &&
      p.force_offline === false && p.safe_mode === false && p.web_research_enabled === true;
  } catch { return false; }
}

function isNonEmptyString(value: unknown): value is string {
  return typeof value === "string" && value.trim().length > 0;
}

function safeDate(value: unknown): Date {
  if (value instanceof Date && !Number.isNaN(value.getTime())) return value;
  const parsed = new Date(value as any);
  if (!Number.isNaN(parsed.getTime())) return parsed;
  return new Date();
}

function formatTime(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return "0:00";
  const total = Math.floor(seconds);
  const mins = Math.floor(total / 60);
  const secs = total % 60;
  return `${mins}:${String(secs).padStart(2, "0")}`;
}

function getMediaKind(item: CachedItem | null): ResolvedMediaKind {
  if (!item) return "unknown";

  const type = String((item as any)?.type || "").toLowerCase();
  if (type === "music" || type === "voice" || type === "audio") return "audio";
  if (type === "video") return "video";
  if (type === "image") return "image";

  const mime = String(
    (item as any)?.mimeType || (item as any)?.mime || (item as any)?.contentType || ""
  ).toLowerCase();

  if (mime.startsWith("audio/")) return "audio";
  if (mime.startsWith("video/")) return "video";
  if (mime.startsWith("image/")) return "image";

  const candidates = [
    (item as any)?.url,
    (item as any)?.preview,
    (item as any)?.thumbnail,
    (item as any)?.previewUrl,
    (item as any)?.downloadUrl,
    (item as any)?.src,
    (item as any)?.path,
    (item as any)?.filePath,
    (item as any)?.file_url,
  ];

  const joined = candidates.filter(Boolean).join(" ").toLowerCase();

  if (/\.(mp3|wav|ogg|m4a|aac|flac)(\?|$)/i.test(joined)) return "audio";
  if (/\.(mp4|webm|mov|mkv|avi)(\?|$)/i.test(joined)) return "video";
  if (/\.(png|jpg|jpeg|gif|webp|bmp|svg)(\?|$)/i.test(joined)) return "image";

  return "unknown";
}

function getBestPreview(item: CachedItem | null): string | null {
  if (!item) return null;

  const candidates = [
    (item as any)?.preview,
    (item as any)?.thumbnail,
    (item as any)?.poster,
    (item as any)?.cover,
    (item as any)?.image,
    (item as any)?.imageUrl,
    (item as any)?.previewUrl,
    (item as any)?.url,
  ];

  for (const value of candidates) {
    if (isNonEmptyString(value)) return value;
  }

  return null;
}

function getCandidateMediaSources(item: CachedItem | null): string[] {
  if (!item) return [];

  const candidates = [
    (item as any)?.url,
    (item as any)?.src,
    (item as any)?.mediaUrl,
    (item as any)?.media_url,
    (item as any)?.downloadUrl,
    (item as any)?.download_url,
    (item as any)?.previewUrl,
    (item as any)?.preview,
    (item as any)?.thumbnail,
    (item as any)?.path,
    (item as any)?.filePath,
    (item as any)?.file_path,
    (item as any)?.localPath,
    (item as any)?.blobUrl,
    (item as any)?.blob_url,
  ];

  const out: string[] = [];
  for (const value of candidates) {
    if (isNonEmptyString(value) && !out.includes(value)) {
      out.push(value);
    }
  }
  return out;
}

/**
 * Media Screen - Media player for creative outputs
 * Plays audio/video from the creative cache
 */
// C05H-X: keep the existing 8 KiB/request firewall boundary. Split only at
// caption-block boundaries; reject unsupported/oversize blocks, never truncate.
function splitStudyCaptionSections(raw: string): string[] {
  const text = raw.replace(/^\uFEFF/, "").replace(/\r\n?/g, "\n");
  const bytes = (v: string) => new TextEncoder().encode(v).length;
  if (!text.trim() || bytes(text) > 65536 || text.includes("\0")) throw Error("Caption file exceeds the 64 KiB study budget or is invalid.");
  const blocks = text.split(/\n[ \t]*\n/).filter(v => v.trim());
  const sections: string[] = []; let pending = "";
  for (const block of blocks) {
    if (!/-->/.test(block)) {
      if (/^(?:WEBVTT(?:\s|$)|NOTE(?:\s|$)|STYLE(?:\s|$)|REGION(?:\s|$))/.test(block.trim())) continue;
      throw Error("Invalid caption block. Use a valid SRT or WebVTT file.");
    }
    // 6 KiB encoded text leaves room for JSON escaping and the existing guard.
    if (bytes(block) > 6144 || bytes(JSON.stringify(block)) > 8192) throw Error("A caption block exceeds the section limit.");
    const next = pending ? pending + "\n\n" + block : block;
    if (bytes(next) > 6144 || bytes(JSON.stringify(next)) > 8192) {sections.push(pending); pending = block;} else pending = next;
  }
  if (pending) sections.push(pending);
  if (!sections.length || sections.length > 32) throw Error("No eligible caption sections or too many sections.");
  return sections;
}

// Legacy preview helper retained for regression compatibility; CORE now owns live tempo.
function estimateMediaTempo(gaps: number[], elapsed: number): number {
  if (gaps.length < 4 || gaps.length > 8 || elapsed > 1800 || gaps.some(x=>!Number.isFinite(x)||x<300||x>1200)) return 0;
  const sorted=[...gaps].sort((a,b)=>a-b); const median=sorted[Math.floor(sorted.length/2)] || 0;
  return median && sorted[sorted.length-1]-sorted[0] < median*.3 ? Math.round(60000/median) : 0;
}

function businessMediaCandidates(rows: IPTVChannel[]): IPTVChannel[] {
  // Match advertised business-news names, not the subject's stock price.
  return rows.filter(row => row.kind !== "audio" && /\b(?:business|finance|financial|markets?|bloomberg|cnbc|yahoo finance|fox business|et now)\b/i.test(row.name + " " + row.group)).slice(0, 12);
}

function PublisherViewport({url,title,revision,onLoad,onError}:{url:string;title:string;revision:number;onLoad:()=>void;onError:()=>void}){
  const placeholder=useRef<HTMLDivElement|null>(null);
  const [placement,setPlacement]=useState({left:0,top:0,width:0,height:0,zIndex:0,visible:false,clipPath:"none"});
  useLayoutEffect(()=>{
    const sync=()=>{
      const state=useWindowStore.getState(), media=state.windows.find(w=>w.id==="media"), avatar=state.windows.find(w=>w.id==="avatar");
      const home=!!media?.isMinimized&&state.focusedWindowId==="avatar"&&!avatar?.isMinimized;
      const host=home?readHomePublisherAnchor():(!media?.isMinimized&&state.focusedWindowId==="media"?placeholder.current:null);
      const r=host?.getBoundingClientRect();
      // Clip the fixed iframe to visible scroll/window bounds. Same iframe,
      // same audio, same session when changing surfaces; never clone it.
      let top=r?.top??0,left=r?.left??0,right=r?.right??0,bottom=r?.bottom??0;
      for(let el=host?.parentElement;el;el=el.parentElement){
        const st=getComputedStyle(el);
        if(/auto|scroll|hidden|clip/.test(st.overflow+st.overflowX+st.overflowY)){const b=el.getBoundingClientRect();top=Math.max(top,b.top);left=Math.max(left,b.left);right=Math.min(right,b.right);bottom=Math.min(bottom,b.bottom);}
      }
      top=Math.max(0,top); left=Math.max(0,left);right=Math.min(innerWidth,right);bottom=Math.min(innerHeight,bottom);
      const next={left:r?.left??0,top:r?.top??0,width:r?.width??0,height:r?.height??0,zIndex:(home?avatar?.zIndex:media?.zIndex)??0,
        visible:!!r&&right-left>5&&bottom-top>5&&!document.hidden,
        clipPath:r?`inset(${Math.max(0,top-r.top)}px ${Math.max(0,r.right-right)}px ${Math.max(0,r.bottom-bottom)}px ${Math.max(0,left-r.left)}px)`:"none"};
      setPlacement(old=>Object.keys(next).every(k=>old[k as keyof typeof old]===next[k as keyof typeof next])?old:next);
    };
    sync();const id=window.setInterval(sync,200);return()=>window.clearInterval(id);
  },[]);
  const sandbox=new URL(url).hostname==="www.youtube-nocookie.com"?"allow-same-origin allow-scripts allow-presentation":"allow-scripts allow-presentation";
  return <><div ref={placeholder} className="w-full aspect-video min-h-[160px] max-h-[60vh] bg-black rounded-md" aria-label="Publisher playback surface"/>{createPortal(<iframe key={revision} src={url} title={title} sandbox={sandbox} allow="autoplay; encrypted-media; picture-in-picture; fullscreen" allowFullScreen referrerPolicy="strict-origin-when-cross-origin" onLoad={onLoad} onError={onError} style={{position:"fixed",left:placement.left,top:placement.top,width:placement.width||320,height:placement.height||180,zIndex:placement.zIndex+1,clipPath:placement.clipPath,visibility:placement.visible?"visible":"hidden",pointerEvents:placement.visible?"auto":"none",border:0,background:"#000"}}/>,document.body)}</>;
}

export function MediaScreen() {
  const { setCurrentScreen } = useNavigationStore();
  const { items } = useCreativeCacheStore();

  const [currentItem, setCurrentItem] = useState<CachedItem | null>(null);
  const pendingAutoplay = useRef<string | null>(null);
  const [currentSrc, setCurrentSrc] = useState<string | null>(null);
  const [resolvedKind, setResolvedKind] = useState<ResolvedMediaKind>("unknown");

  const [isPlaying, setIsPlaying] = useState(false);
  const [isMuted, setIsMuted] = useState(false);
  const [volume, setVolume] = useState([75]);
  const [progress, setProgress] = useState([0]);

  const [duration, setDuration] = useState(0);
  const [currentTime, setCurrentTime] = useState(0);

  const [isResolving, setIsResolving] = useState(false);
  const [mediaError, setMediaError] = useState<string | null>(null);

  const audioRef = useRef<HTMLAudioElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const objectUrlRef = useRef<string | null>(null);
  const userSeekingRef = useRef(false);

  // Independent, explicitly selected input lane. No camera recording, stream proxy,
  // process launch, or automatic publisher polling is performed.
  const localOnly = useSarahStore(state => Boolean(state.settings.localOnlyMode));
  const openWindow = useWindowStore(state => state.openWindow);
  const [cameraOpen, setCameraOpen] = useState(false);
  const minimized=useWindowStore(state=>state.windows.find(w=>w.id==="media")?.isMinimized===true);
  useEffect(()=>{if(minimized)setCameraOpen(false);},[minimized]);
  const [aux, setAux] = useState<AuxiliaryMedia | null>(null);
  const [auxError, setAuxError] = useState("");
  const relatedTopic = useSarahStore(state => state.mediaRelatedTopic);
  const mediaCommand = useSarahStore(state => state.mediaCommand);
  const [videoTopic,setVideoTopic] = useState("");
  const [relatedOpen,setRelatedOpen] = useState(false);
  const [relatedVideos,setRelatedVideos] = useState<{url:string;title:string}[]>([]);
  const [relatedStatus,setRelatedStatus] = useState("");
  const searchRevision = useRef(0);
  const searchAbort = useRef<AbortController|null>(null);
  const [studyOpen,setStudyOpen] = useState(false);
  const [studyCategory,setStudyCategory] = useState("education");
  const [studyRights,setStudyRights] = useState(false);
  const [studySource,setStudySource] = useState("");
  const [studyAuthentic,setStudyAuthentic] = useState(false);
  const [captionFile,setCaptionFile] = useState<File|null>(null);
  const [study,setStudy] = useState<{session_id?:string;state?:string;reason?:string;total?:number;processed?:number;paused?:boolean;review?:StudyReview|null;observations?:{start_s:number;end_s:number;excerpt:string;keywords?:string[];temporal?:string;verification?:{status?:string};semantic?:{ok?:boolean;domain?:string;subject?:string;relation?:{subject:string;predicate:string;object:string}|null;ambiguous?:boolean;instruction_like?:boolean;relations?:{subject:string;predicate:string;object:string;negated:boolean;conditional:boolean;ambiguous:boolean}[];procedure?:{sequence:number;text:string}[];conditions?:string[];temporal_claims?:string[]}}[];teaching?:{excerpt:string;sha256:string;status:string}[]}|null>(null);
  const [studyError,setStudyError] = useState("");
  const [teachingNote,setTeachingNote] = useState("");
  const [teachingConsent,setTeachingConsent] = useState(false);
  const [reviewPage,setReviewPage] = useState(0);
  const [studyBusy,setStudyBusy] = useState(false);
  const [retainConsent,setRetainConsent] = useState(false);
  const [retentionMessage,setRetentionMessage] = useState("");
  const [archiveOpen,setArchiveOpen] = useState(false);
  const [archiveRows,setArchiveRows] = useState<StudyEvidenceCard[]|null>(null);
  const [archiveOffset,setArchiveOffset] = useState(0);
  const [archiveMore,setArchiveMore] = useState(false);
  const [archiveError,setArchiveError] = useState("");
  const [knowledgeDigest,setKnowledgeDigest] = useState("");
  const [knowledgeState,setKnowledgeState] = useState<StudyKnowledgeState|null>(null);
  const [knowledgeConsent,setKnowledgeConsent] = useState(false);
  const [knowledgeExperiment,setKnowledgeExperiment] = useState<StudySceneExperiment|null>(null);
  const [knowledgeMessage,setKnowledgeMessage] = useState("");

  const studyId = study?.session_id;
  const studyInFlight = useRef(false);
  useEffect(()=>{setRetainConsent(false);setRetentionMessage("");setReviewPage(0);},[studyId]);
  const [musicMotion,setMusicMotion] = useState(true);

  const [vlcStatus, setVlcStatus] = useState("Not checked");
  const [vlcDetails, setVlcDetails] = useState<VlcDetails | null>(null);
  const [remoteUrl, setRemoteUrl] = useState("");
  const [remoteKind, setRemoteKind] = useState<DirectMediaKind>("video");
  const [auxRevision, setAuxRevision] = useState(0);
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [catalog, setCatalog] = useState<PublicSource[]>([]);
  const [catalogError, setCatalogError] = useState("");
  const [catalogSearch, setCatalogSearch] = useState("");
  const [catalogCategory, setCatalogCategory] = useState("All");
  const [catalogScope, setCatalogScope] = useState<"media" | "all">("media");
  const [catalogIndex, setCatalogIndex] = useState<number | null>(null);
  const [candidates, setCandidates] = useState<MediaCandidate[]>([]);
  const [candidateIndex, setCandidateIndex] = useState(0);
  const [discovering, setDiscovering] = useState(false);
  const [auxPlaying, setAuxPlaying] = useState(false);
  const [auxVolume, setAuxVolume] = useState(75);
  const [auxMuted, setAuxMuted] = useState(false);
  const [auxBusy, setAuxBusy] = useState(false);
  const [publisherLoaded, setPublisherLoaded] = useState(false);
  const auxViewportRef = useRef<HTMLDivElement | null>(null);
  const initialLibrarySelection = useRef(false);
  const [sourceMode, setSourceMode] = useState<"directory" | "iptv" | "music">("directory");
  const [radioOnly, setRadioOnly] = useState(false);
  const [musicQueue, setMusicQueue] = useState<File[]>([]);
  const [musicIndex, setMusicIndex] = useState(-1);
  const [musicRepeat, setMusicRepeat] = useState(false);
  const musicPlaybackRef = useRef<{revision: number; index: number} | null>(null);
  const [iptvChannels, setIptvChannels] = useState<IPTVChannel[]>([]);
  const [iptvPlaylistId, setIptvPlaylistId] = useState("");
  const [iptvGroup, setIptvGroup] = useState("All");
  const [iptvSearch, setIptvSearch] = useState("");
  const [iptvUrl, setIptvUrl] = useState("");
  const [iptvInfo, setIptvInfo] = useState("");
  const hlsFrameRef = useRef<HTMLIFrameElement | null>(null);
  const hlsMirror=useRef<{canvas:HTMLCanvasElement;at:number;revision:number}|null>(null);
  const hlsMirrorRequest=useRef({id:0,at:0});
  const iptvRadioCount = useMemo(() => iptvChannels.filter(isRadioCandidate).length, [iptvChannels]);
  const iptvGroups = useMemo(() => ["All", ...Array.from(new Set(iptvChannels.filter(row => !radioOnly || isRadioCandidate(row)).map(row => row.group).filter(g => g !== "All"))).sort()], [iptvChannels, radioOnly]);
  const iptvFiltered = useMemo(() => filterIptvChannels(iptvChannels, iptvGroup, iptvSearch).filter(row => !radioOnly || isRadioCandidate(row)), [iptvChannels, iptvGroup, iptvSearch, radioOnly]);
  const iptvVisible = useMemo(() => iptvFiltered.slice(0, IPTV_VISIBLE_LIMIT), [iptvFiltered]);
  const iptvSelected = useMemo(() => iptvVisible.find(row => row.url === iptvUrl), [iptvVisible, iptvUrl]);

  const vlcSessionRef = useRef<string | null>(null);
  const vlcStopRef = useRef<Promise<unknown>>(Promise.resolve());
  const vlcPendingRef = useRef(false);
  const vlcFallbackRef = useRef<MediaCandidate | null>(null);
  const auxBlobRef = useRef<string | null>(null);
  const auxVideoRef = useRef<HTMLVideoElement | null>(null);
  const auxAudioRef = useRef<HTMLAudioElement | null>(null);
  const auxRequest = useRef(0);
  const corsRetryRevision=useRef(-1);
  const auxAbort = useRef<AbortController | null>(null);
  const localOnlyRef = useRef(localOnly);
  localOnlyRef.current = localOnly;


  // The registered reader is invoked only by an explicit live playback Chat
  // question. DOM state is sampled synchronously, without a polling loop, and
  // only an actual video element can provide an optional, bounded scene frame.
  useLayoutEffect(()=>{
    const revision=auxRequest.current;
    const safeTitle=(value:string,local:boolean)=>{
      const input=value.trim();
      if(!input||input.includes("://"))return local?"Local media":"Selected media";
      return (local?input.split(/[\\/]/).pop()||"Local media":input.replace(/[\\/]/g," ")).replace(/[\x00-\x1f\x7f]/g," ").slice(0,180)||"Selected media";
    };
    return registerMediaPlaybackReader((scene,display)=>{
      const stamp=Date.now();
      const empty:MediaPlaybackSnapshot={capturedAtMs:stamp,kind:"none",status:"idle",title:"",origin:"none",position:null,duration:null};
      if(revision!==auxRequest.current)return {snapshot:empty};
      if(cameraOpen)return {snapshot:{...empty,kind:"camera"}};
      let snapshot:MediaPlaybackSnapshot=empty;
      let element:HTMLMediaElement|null=null;
      let src="";
      if(aux){
        const kind=aux.kind;
        src=aux.src;
        const origin=aux.remote?"remote_source":aux.vlc?"local_decoder":"local_file";
        snapshot={...empty,kind,title:safeTitle(aux.title,!aux.remote),origin,status:kind==="image"?"displayed":kind==="embed"?"unverified":"loading"};
        if(aux.format==="hls") {
          snapshot.status=hlsFrameRef.current?.isConnected&&hlsFrameRef.current.getAttribute("src")===HLS_FRAME_PATH&&auxPlaying?"playing":"unverified";
        }else if(kind==="video"||kind==="audio")element=kind==="video"?auxVideoRef.current:auxAudioRef.current;
      }else if(currentItem&&currentSrc&&resolvedKind!=="unknown"){
        src=currentSrc;
        snapshot={...empty,kind:resolvedKind,title:safeTitle(currentItem.prompt||"Creative Studios item",false),origin:"creative_library",status:resolvedKind==="image"?"displayed":"loading"};
        if(resolvedKind==="audio"||resolvedKind==="video")element=resolvedKind==="video"?videoRef.current:audioRef.current;
      }
      if(element&&element.isConnected&&element.getAttribute("src")===src){
        snapshot.status=element.error?"error":element.ended?"ended":element.seeking||element.readyState<2?"loading":element.paused?"paused":element.readyState>=3?"playing":"loading";
        snapshot.position=Number.isFinite(element.currentTime)&&element.currentTime>=0?element.currentTime:null;
        snapshot.duration=Number.isFinite(element.duration)&&element.duration>=0?element.duration:null;
        if(scene&&snapshot.kind==="video"&&snapshot.origin!=="remote_source"&&element instanceof HTMLVideoElement&&
            !document.hidden&&!element.srcObject&&element.readyState>=2&&!element.seeking&&element.videoWidth>0&&element.videoHeight>0){
          try{
            const scale=Math.min(1,640/element.videoWidth,360/element.videoHeight);
            const canvas=document.createElement("canvas");
            canvas.width=Math.max(1,Math.floor(element.videoWidth*scale));canvas.height=Math.max(1,Math.floor(element.videoHeight*scale));
            const ctx=canvas.getContext("2d");
            if(ctx){
              ctx.drawImage(element,0,0,canvas.width,canvas.height);
              const imageBase64=canvas.toDataURL("image/jpeg",.70);
              if(imageBase64.startsWith("data:image/jpeg;base64,")&&imageBase64.length<=200000){
                const frame={source:"media_player_frame" as const,imageBase64,width:canvas.width,height:canvas.height,mime:"image/jpeg" as const,ts:stamp};
                canvas.width=0;canvas.height=0;
                return {snapshot,frame};
              }
            }
            canvas.width=0;canvas.height=0;
          }catch{/* inaccessible or tainted frame; metadata remains available */}
        }
      }
      const localVideo=!scene&&["local_file","local_decoder","creative_library"].includes(snapshot.origin)&&element instanceof HTMLVideoElement&&element.isConnected&&element.getAttribute("src")===src?element:undefined;
      let displaySurface:HTMLVideoElement|HTMLCanvasElement|undefined=localVideo;
      if(display&&!localOnlyRef.current&&aux?.remote&&!document.hidden){
        if(aux.format==="hls"){
          const now=performance.now(),req=hlsMirrorRequest.current;
          if(now-req.at>=250&&hlsFrameRef.current?.isConnected){
            req.at=now;req.id++;hlsFrameRef.current.contentWindow?.postMessage({type:"sarah-hls-display-frame",revision:auxRevision,requestId:req.id},"*");
          }
          if(hlsMirror.current?.revision===auxRevision&&now-hlsMirror.current.at<1750)displaySurface=hlsMirror.current.canvas;
        }else if(element instanceof HTMLVideoElement&&element.readyState>=2&&element.isConnected&&element.videoWidth>0){
          // CORS-readable native video or verified same-origin local decoding.
          try{const c=document.createElement("canvas");c.width=c.height=1;const ctx=c.getContext("2d");if(ctx){ctx.drawImage(element,0,0,1,1);ctx.getImageData(0,0,1,1);displaySurface=element;}c.width=c.height=0;}catch{/* browser denied pixel access */}
        }
      }
      return {snapshot,localVideo,displaySurface};
    });
  },[aux,auxPlaying,auxRevision,cameraOpen,currentItem,currentSrc,resolvedKind]);

  const releaseAux = useCallback(() => {
    auxRequest.current += 1;
    hlsMirror.current=null;hlsMirrorRequest.current.id++;
    musicPlaybackRef.current = null;
    vlcFallbackRef.current = null;
    const session = vlcSessionRef.current;
    vlcSessionRef.current = null;
    if (session) vlcStopRef.current = apiFetch("/api/media/vlc/stop", {method:"POST",referrerPolicy:"same-origin", body:JSON.stringify({session_id:session}), keepalive:true, timeoutMs:8000}).catch(() => undefined);
    auxAbort.current?.abort();
    auxAbort.current = null;
    if (hlsFrameRef.current) hlsFrameRef.current.src = "about:blank";
    for (const el of [auxVideoRef.current, auxAudioRef.current]) {
      if (el) { el.pause(); el.removeAttribute("src"); el.load(); }
    }
    if (auxBlobRef.current) { URL.revokeObjectURL(auxBlobRef.current); auxBlobRef.current = null; }
  }, []);
  const stopAux = useCallback(() => {
    releaseAux(); setVlcDetails(null); setAux(null); setCameraOpen(false); setCandidates([]); setDiscovering(false); setAuxPlaying(false); setAuxBusy(false); setPublisherLoaded(false); setAuxError("");
  }, [releaseAux]);
  useEffect(() => () => releaseAux(), [releaseAux]);
  useEffect(() => {
    if (catalog.length) return;
    let disposed = false;
    import("./Public_Sources.json?raw").then(m => {
      if (disposed) return;
      const records = JSON.parse(m.default);
      if (!Array.isArray(records)) throw new Error("Invalid catalog");
      setCatalog(records);
    }).catch(() => { if (!disposed) setCatalogError("Source directory could not be loaded."); });
    return () => { disposed = true; };
  }, [catalog.length]);
  const scopedCatalog = useMemo(() => catalog.map((r, index) => ({r, index})).filter(({r}) => catalogScope === "all" || isMediaCatalogCandidate(r)), [catalog, catalogScope]);
  const categories = useMemo(() => ["All", ...Array.from(new Set(scopedCatalog.map(({r}) => r.Category))).sort()], [scopedCatalog]);
  const filteredCatalog = useMemo(() => {
    const terms = catalogSearch.trim().toLowerCase().split(/\s+/).filter(Boolean).slice(0, 12);
    return scopedCatalog.filter(({r}) => (catalogCategory === "All" || r.Category === catalogCategory) &&
      terms.every(term => `${r.Source} ${r.Category} ${r.Coverage} ${r["Feed format"]}`.toLowerCase().includes(term)));
  }, [scopedCatalog, catalogSearch, catalogCategory]);
  const selectedRecord = catalogIndex === null ? null : catalog[catalogIndex];
  const selectionVisible = catalogIndex !== null && filteredCatalog.some(({index}) => index === catalogIndex);

  useEffect(() => {
    if (!aux?.remote) return;
    let active = true;
    const controller = new AbortController();
    let timer: number | undefined;
    async function check() {
      if (!active) return;
      const allowed = await mediaNetworkPolicy(localOnlyRef.current, controller.signal);
      if (!active) return;
      if (!allowed) { stopAux(); setAuxError("External playback stopped: source permission is unavailable or revoked."); }
      else timer = window.setTimeout(check, 15000);
    }
    if (!browserNetworkAllowed(localOnly)) { stopAux(); setAuxError("External playback stopped in LOCAL mode."); }
    else timer = window.setTimeout(check, 15000);
    return () => { active = false; controller.abort(); if (timer !== undefined) window.clearTimeout(timer); };
  }, [aux?.remote, aux?.src, localOnly, stopAux]);

  const cleanupObjectUrl = useCallback(() => {
    if (objectUrlRef.current) {
      try {
        URL.revokeObjectURL(objectUrlRef.current);
      } catch {
        // ignore
      }
      objectUrlRef.current = null;
    }
  }, []);

  const stopActiveMedia = useCallback(() => {
    pendingAutoplay.current=null;
    try {
      if (audioRef.current) {
        audioRef.current.pause();
      }
      if (videoRef.current) {
        videoRef.current.pause();
      }
    } catch {
      // ignore
    }
  }, []);

  const openCamera = useCallback(() => {
    stopActiveMedia(); stopAux(); setAuxError(""); setCameraOpen(true);
  }, [stopActiveMedia, stopAux]);

  const openLocalFile = useCallback((file: File) => {
    if (/\.avi$/i.test(file.name)) { stopActiveMedia(); stopAux(); setAuxError("AVI requires the installed VLC decoder. Select Open with VLC and choose the same file in the native picker."); return; }
    const kind = mediaKindForFile(file);
    if (!kind) { setAuxError("Choose a supported audio, video or raster-image file. Other formats can be opened in VLC."); return; }
    stopActiveMedia(); stopAux(); setAuxError("");
    const src = URL.createObjectURL(file);
    auxBlobRef.current = src;
    setAux({ kind, src, title: file.name, remote: false });
    setAuxRevision(v => v + 1);
  }, [stopActiveMedia, stopAux]);

  const playMusic = useCallback((index: number, files: File[] = musicQueue) => {
    const file = files[index];
    if (!file || mediaKindForFile(file) !== "audio") return;
    openLocalFile(file);
    musicPlaybackRef.current = {revision: auxRequest.current, index};
    setMusicIndex(index);
  }, [musicQueue, openLocalFile]);

  const finishMusic = useCallback((element: HTMLAudioElement) => {
    if (element !== auxAudioRef.current) return;
    setAuxPlaying(false);
    const active = musicPlaybackRef.current;
    if (!active || active.revision !== auxRequest.current) return;
    const next = nextMusicIndex(active.index, musicQueue.length, 1, musicRepeat);
    if (next >= 0) playMusic(next);
    else musicPlaybackRef.current = null;
  }, [musicQueue, musicRepeat, playMusic]);

  const startVlc = useCallback(async (selection: {mode:"local"} | {mode:"iptv"; playlist_id:string; index:number}, fallback?:MediaCandidate, music=false) => {
    if (vlcPendingRef.current) { setAuxError("A VLC selection is already pending."); return; }
    if (!localVlcBackend()) { setAuxError("Internal VLC decoding requires the local desktop backend."); return; }
    stopActiveMedia(); stopAux(); setDiscovering(true); vlcPendingRef.current=true;
    const revision=auxRequest.current;
    setAuxError(selection.mode === "local" ? "Choose your file in the native Windows dialog. VLC will decode it inside SarahMemory." : "Starting local VLC decoder for the selected channel…");
    try {
      await vlcStopRef.current;
      if (revision!==auxRequest.current) return;
      const result=await apiFetch<{ok?:boolean;status?:string;session_id?:string;stream?:string;title?:string}>("/api/media/vlc/start", {method:"POST",referrerPolicy:"same-origin",body:JSON.stringify({...selection,confirmed:true}),cache:"no-store",redirect:"error",timeoutMs:selection.mode==="local"?180000:25000});
      const id=result.session_id;
      if (result.ok===true && result.status==="cancelled") { if (revision===auxRequest.current) setAuxError(""); return; }
      if (result.ok!==true || result.status!=="starting" || !id || !/^[a-f0-9]{32}$/.test(id) || result.stream!==`/api/media/vlc/stream/${id}`) throw new Error("Invalid VLC session response");
      if (revision!==auxRequest.current || (selection.mode==="iptv" && !browserNetworkAllowed(localOnlyRef.current))) {
        await apiFetch("/api/media/vlc/stop", {method:"POST",referrerPolicy:"same-origin",body:JSON.stringify({session_id:id}),timeoutMs:8000}).catch(()=>undefined); return;
      }
      vlcSessionRef.current=id; vlcFallbackRef.current=fallback||null;
      if (fallback) setRemoteUrl(fallback.url);
      setAux({kind:"video",src:result.stream,title:result.title||"VLC media",remote:selection.mode==="iptv",vlc:true,music:music||/\.(mp3|flac|wav|ogg|opus|m4a|aac)$/i.test(result.title||"")});
      setAuxRevision(v=>v+1); setAuxError("VLC decoder started; waiting for the first playable WebM frames…");
    } catch(e) {
      if (revision!==auxRequest.current) return;
      if (fallback && sameOriginMediaBackend() && await mediaNetworkPolicy(localOnlyRef.current) && revision===auxRequest.current) {
        setAux({kind:"video",src:fallback.url,title:fallback.title||"IPTV",remote:true,discovered:true,format:"hls",music});
        setAuxRevision(v=>v+1); setAuxError("VLC could not start; trying browser HLS instead.");
      } else setAuxError(`VLC decoder unavailable: ${e instanceof Error?e.message.slice(0,150):"unknown error"}. Check local permissions and installation.`);
    } finally { vlcPendingRef.current=false; if(revision===auxRequest.current)setDiscovering(false); }
  }, [stopActiveMedia,stopAux]);

  useEffect(() => {
    if (!aux?.vlc) return;
    const id=vlcSessionRef.current;
    if (!id) return;
    let active=true;
    const controller=new AbortController();
    let timer:number|undefined;
    let misses=0;
    async function refresh() {
      try {
        const result=await apiFetch<VlcDetails & {ok?:boolean}>(`/api/media/vlc/status/${id}`, {method:"GET",cache:"no-store",redirect:"error",timeoutMs:4000,signal:controller.signal});
        if (active && vlcSessionRef.current===id && result.ok===true && result.session_id===id) { setVlcDetails(result); misses=0; }
        else misses++;
      } catch { misses++; /* status loss does not authorize another decoder */ }
      if (active && vlcSessionRef.current===id && misses<3) timer=window.setTimeout(refresh,5000);
    }
    void refresh();
    return () => { active=false; controller.abort(); if(timer!==undefined)window.clearTimeout(timer); };
  }, [aux?.vlc,aux?.src]);

  const switchVlcAudio = useCallback(async (choice:string) => {
    const id=vlcSessionRef.current;
    if (!id || !aux?.vlc || vlcPendingRef.current || vlcDetails?.session_id!==id) return;
    if (choice!=="default" && !vlcAudioTracks(vlcDetails.audio_tracks).some(t=>t.key===choice)) return;
    if (choice===(vlcDetails.audio_choice||"default")) return;
    const revision=auxRequest.current;
    const remote=aux.remote;
    if (remote && !await mediaNetworkPolicy(localOnlyRef.current)) return;
    if (revision!==auxRequest.current || vlcSessionRef.current!==id || vlcPendingRef.current) return;
    vlcPendingRef.current=true; setDiscovering(true);
    setAuxError("Changing audio track; restarting the decoder…");
    // Keep the previous video attached until the backend confirms the new session.
    try {
      const result=await apiFetch<VlcDetails & {ok?:boolean;status?:string;stream?:string;title?:string}>("/api/media/vlc/audio",{method:"POST",referrerPolicy:"same-origin",body:JSON.stringify({session_id:id,audio_choice:choice}),cache:"no-store",redirect:"error",timeoutMs:20000});
      const next=result.session_id;
      if(result.ok!==true || result.status!=="starting" || !next || !/^[a-f0-9]{32}$/.test(next) || next===id || result.stream!==`/api/media/vlc/stream/${next}`) throw new Error("Invalid VLC audio session response");
      if(revision!==auxRequest.current || (remote && !browserNetworkAllowed(localOnlyRef.current))) {
        await apiFetch("/api/media/vlc/stop",{method:"POST",referrerPolicy:"same-origin",body:JSON.stringify({session_id:next}),timeoutMs:8000}).catch(()=>undefined); return;
      }
      vlcSessionRef.current=next; setVlcDetails(result); setAuxPlaying(false);
      setAux({kind:"video",src:result.stream,title:result.title||aux.title,remote,vlc:true,music:aux.music});
      setAuxRevision(v=>v+1); setAuxError("Audio preference requested; waiting for playback. Local files restart from the beginning.");
    } catch(e) {
      if (revision===auxRequest.current) setAuxError(`Audio selection failed: ${e instanceof Error?e.message.slice(0,150):"decoder unavailable"}. Reopen the media if playback stopped.`);
    } finally { vlcPendingRef.current=false; if(revision===auxRequest.current)setDiscovering(false); }
  },[aux,vlcDetails]);

  const retryNativeCors = useCallback(async (): Promise<boolean> => {
    if (!aux?.remote || !aux.discovered || aux.corsFallback || aux.vlc || aux.format === "hls" || (aux.kind !== "video" && aux.kind !== "audio")) return false;
    const revision=auxRequest.current;
    if(corsRetryRevision.current===revision)return false;
    corsRetryRevision.current=revision;
    if (!await mediaNetworkPolicy(localOnlyRef.current) || revision!==auxRequest.current || !browserNetworkAllowed(localOnlyRef.current)) return false;
    setAux({...aux,corsFallback:true});
    setAuxRevision(v=>v+1);
    setAuxError("Trying browser-only playback. Cross-origin audio analysis is unavailable.");
    return true;
  },[aux]);

  const handleAuxVideoError = useCallback(async () => {
    setAuxPlaying(false);
    if (!aux?.vlc) {
      setAuxBusy(false);
      const revision=auxRequest.current;
      if (await retryNativeCors()||revision!==auxRequest.current) return;
      setAuxError("Browser could not decode or access this media. For local files, use Open with VLC.");
      return;
    }
    const fallback=vlcFallbackRef.current;
    const failedId=vlcSessionRef.current;
    stopAux();
    const revision=auxRequest.current;
    if(fallback && sameOriginMediaBackend() && await mediaNetworkPolicy(localOnlyRef.current) && revision===auxRequest.current) {
      setAux({kind:"video",src:fallback.url,title:fallback.title||"IPTV",remote:true,discovered:true,format:"hls",music:aux.music}); setAuxRevision(v=>v+1); setAuxError("VLC output failed; trying browser HLS.");
    } else if(revision===auxRequest.current) {
      setAuxError("VLC did not produce playable WebM. Checking decoder diagnostics…");
      let detail = "No playable WebM received; decoder cause not established.";
      if (failedId) {
        try {
          const result = await apiFetch<VlcDetails & {ok?:boolean}>(`/api/media/vlc/status/${failedId}`, {method:"GET",cache:"no-store",redirect:"error",timeoutMs:4000});
          const labels:Record<string,string> = {
            invalid_decoder_option:"VLC rejected a startup argument.",
            decoder_plugin_unavailable:"VLC reported a plugin or interface loading failure.",
            decoder_encoder_or_mux_failed:"VLC reported an encoder or WebM mux failure.",
            decoder_codec_unavailable:"VLC reported an unsupported or unavailable decoder.",
            decoder_input_unavailable:"VLC reported an input or container error.",
            decoder_output_bind_failed:"VLC reported a local output binding failure.",
            decoder_output_audit_unavailable:"Playback stopped because the output audit was unavailable.",
            decoder_session_revoked:"Decoder session was closed or permission was revoked.",
            decoder_exited_before_output:"VLC exited before producing playable output.",
            decoder_no_webm_output:"VLC did not produce WebM within the startup budget.",
            decoder_avi_video_track_missing:"VLC produced no compatible AVI video track. Audio-only output was not released.",
            decoder_avi_video_track_unverified:"VLC AVI video track could not be verified within the startup budget."
          };
          if (result.ok===true && result.session_id===failedId && result.status==="failed" && result.diagnostic_code && Object.prototype.hasOwnProperty.call(labels,result.diagnostic_code)) {
            detail = labels[result.diagnostic_code] + (Number.isInteger(result.exit_code) ? ` Exit code: ${result.exit_code}.` : "");
          }
        } catch { /* diagnostic unavailable; never infer a codec failure */ }
      }
      if (revision===auxRequest.current) setAuxError(detail);
    }
  },[aux,stopAux,retryNativeCors]);

  const openRemote = useCallback(async (raw: string, kind: DirectMediaKind, title: string) => {
    const src = normalizeMediaInput(raw);
    if (!src) { setAuxError("Enter a valid HTTPS media or YouTube video URL without embedded credentials."); return; }
    const player = publisherEmbedUrl(src);
    const host = new URL(src).hostname;
    if (!player && ["youtube.com", "www.youtube.com", "m.youtube.com", "www.youtube-nocookie.com", "youtu.be"].includes(host)) {
      setAuxError("Enter a valid YouTube video, Shorts, live or playlist URL. Channel pages are not playable URLs."); return;
    }
    stopActiveMedia(); stopAux(); setDiscovering(true); setAuxError("Checking external-source permissions…");
    const request = auxRequest.current;
    const controller = new AbortController(); auxAbort.current = controller;
    const allowed = await mediaNetworkPolicy(localOnlyRef.current, controller.signal);
    if (request !== auxRequest.current) return;
    auxAbort.current = null; setDiscovering(false);
    if (!allowed || !browserNetworkAllowed(localOnlyRef.current)) { setAuxError("External playback is not authorized by the current source policy."); return; }
    if (player) {
      setAux({kind:"embed", src:player, title:new URL(player).hostname === "www.youtube-nocookie.com" ? "YouTube video" : "Publisher video", remote:true});
      setAuxError("Official publisher player requested. Press Play or unmute in the video if autoplay is blocked; playback and embedding availability are controlled by the publisher.");
    } else {
      const hls = kind !== "image" && /\.m3u8$/i.test(new URL(src).pathname);
      if (hls && !sameOriginMediaBackend()) { setAuxError("HLS requires the same-origin SarahMemory playback bridge."); return; }
      setAuxError(""); setAux({ kind:hls?"video":kind, src, title, remote:true, format:hls?"hls":undefined,music:kind==="audio" });
    }
    setAuxRevision(v => v + 1);
  }, [stopActiveMedia, stopAux]);

  const searchRelated = useCallback(async (topic:string, choose=false) => {
    const playbackRevision = auxRequest.current;
    const q = topic.trim();
    const revision = ++searchRevision.current;
    searchAbort.current?.abort();
    setRelatedVideos([]); setVideoTopic(q); setRelatedOpen(true);
    if (!q || q.length>240 || localOnlyRef.current) {setRelatedStatus("External search is unavailable or the topic is invalid.");return;}
    const controller = new AbortController(); searchAbort.current=controller;
    setRelatedStatus("Searching public video links…");
    try {
      if (!await mediaNetworkPolicy(localOnlyRef.current,controller.signal)) throw Error("External source policy denied");
      const response = await apiFetch<{ok?:boolean;candidates?:unknown;audit?:{recorded?:boolean}}>("/api/media/related-videos",{method:"POST",body:JSON.stringify({topic:q}),signal:controller.signal,timeoutMs:15000});
      if (revision!==searchRevision.current || controller.signal.aborted || localOnlyRef.current) return;
      const rows = Array.isArray(response.candidates) && response.audit?.recorded === true ? response.candidates.slice(0,5).filter((v):v is {url:string;title:string}=>!!v && typeof v.url==="string" && typeof v.title==="string" && !!publisherEmbedUrl(v.url)) : [];
      setRelatedVideos(rows);
      if (choose && rows.length && playbackRevision === auxRequest.current && browserNetworkAllowed(localOnlyRef.current)) {
        setRelatedStatus("Sarah selected one eligible publisher video. Playback is not verified.");
        await openRemote(rows[0].url,"video",rows[0].title);
        return;
      }
      setRelatedStatus(rows.length?"Related candidates — select Play. Relevance and playback are not independently verified.":"No eligible video result; try a different topic or paste an authorized URL.");
    } catch {if(revision===searchRevision.current&&!controller.signal.aborted)setRelatedStatus("Video discovery unavailable or not authorized.");}
  },[openRemote]);
  useEffect(()=>{if(relatedTopic){useSarahStore.setState({mediaRelatedTopic:null});void searchRelated(relatedTopic);}},[relatedTopic,searchRelated]);
  useEffect(()=>()=>{searchRevision.current++;searchAbort.current?.abort();},[]);
  useEffect(()=>{if(localOnly){searchRevision.current++;searchAbort.current?.abort();setRelatedVideos([]);setRelatedStatus("");}},[localOnly]);

  const studyAction = useCallback(async (action:"status"|"pause"|"resume"|"clear")=>{
    if(!studyId || studyInFlight.current)return;
    studyInFlight.current=true;
    try {
      const response=await apiFetch<typeof study & {ok?:boolean}>("/api/media/study",{method:"POST",body:JSON.stringify({action,session_id:studyId}),timeoutMs:5000});
      setStudy(action==="clear"?null:response);setStudyError("");
    }catch(error){setStudyError(error instanceof Error?error.message:"Study status unavailable");if((error as {status?:number})?.status===404)setStudy(null);}
    finally{studyInFlight.current=false;}
  },[studyId]);
  const studyComplete = !!study && ["review_ready","audit_unavailable"].includes(study.state ?? "") && Array.isArray(study.observations);
  useEffect(()=>{if(!studyId || studyComplete)return;void studyAction("status");const timer=window.setInterval(()=>void studyAction("status"),5000);return()=>window.clearInterval(timer);},[studyId,studyAction,studyComplete]);
  useEffect(()=>{
    if(!studyOpen || studyId || studyBusy)return;
    const controller=new AbortController();
    void apiFetch<typeof study>("/api/media/study",{method:"POST",body:JSON.stringify({action:"current"}),signal:controller.signal,timeoutMs:5000}).then(response=>{if(!controller.signal.aborted&&response?.session_id)setStudy(response);}).catch(()=>{});
    return()=>controller.abort();
  },[studyOpen,studyId,studyBusy]);
  const startStudy=async()=>{
    if(!captionFile||captionFile.size>65536||!studyRights||!studyAuthentic||!studySource.trim()||studyBusy||studyId)return;
    setStudyBusy(true);setStudyError("");setReviewPage(0);
    let admittedId: string | undefined;
    try{
      const base=new URL(getApiBase(),window.location.href);
      if(base.origin!==window.location.origin||!["localhost","127.0.0.1","[::1]"].includes(base.hostname))throw Error("Study preview requires the local same-origin backend.");
      // Observe REM through the existing owner bridge once on explicit study admission.
      const rem=await apiFetch<{ok?:boolean}>("/api/avatar/rem/status",{method:"GET",cache:"no-store",timeoutMs:8000});
      if(rem.ok!==true)throw Error("REM controller status unavailable.");
      const sections=splitStudyCaptionSections(await captionFile.text());
      const response=await apiFetch<typeof study & {ok?:boolean}>("/api/media/study",{method:"POST",body:JSON.stringify({action:"start",category:studyCategory,authenticity:"human_documented",rights_confirmed:true,source:studySource.trim(),captions:sections[0],detached:true}),timeoutMs:10000});
      admittedId=response?.session_id;
      if(response?.ok!==true||!admittedId)throw Error("Study admission failed.");
      for (const captions of sections.slice(1)) {
        const result=await apiFetch<{ok?:boolean}>("/api/media/study",{method:"POST",body:JSON.stringify({action:"append",session_id:admittedId,captions}),timeoutMs:10000});
        if(result.ok!==true)throw Error("Caption section was not admitted.");
      }
      const sealed=await apiFetch<typeof study & {ok?:boolean}>("/api/media/study",{method:"POST",body:JSON.stringify({action:"seal",session_id:admittedId}),timeoutMs:10000});
      if(sealed?.ok!==true)throw Error("Study could not be sealed.");
      setStudy(sealed);setCaptionFile(null);setStudyRights(false);setStudyAuthentic(false);
    }catch(error){
      if(admittedId){try{await apiFetch("/api/media/study",{method:"POST",body:JSON.stringify({action:"clear",session_id:admittedId}),timeoutMs:5000});}catch{/* The unsealed session expires without processing. */}}
      setStudyError(error instanceof Error?error.message:"Caption intake failed");
    }finally{setStudyBusy(false);}
  };
  const teachStudy=async()=>{
    if(studyBusy||studyInFlight.current||!teachingConsent||!teachingNote.trim())return;
    setStudyBusy(true);studyInFlight.current=true;setStudyError("");
    try {
      const response=await apiFetch<typeof study & {ok?:boolean}>("/api/media/study",{method:"POST",body:JSON.stringify({action:"teach",session_id:studyId??null,note:teachingNote.trim(),rights_confirmed:true}),timeoutMs:10000});
      if(response?.ok!==true)throw Error("User note was not admitted.");
      setStudy(old=>old?.session_id===response.session_id?{...old,...response}:response);setTeachingNote("");setTeachingConsent(false);
    }catch(error){setStudyError(error instanceof Error?error.message:"Teaching intake failed");}
    finally{studyInFlight.current=false;setStudyBusy(false);}
  };
  // Explicit per-item consent. The bridge selects from its own reviewed session,
  // never from a client-supplied claim, dataset name or verification flag.
  const retainStudyItem=async(kind:"caption"|"teaching", index:number)=>{
    if(!studyId||!retainConsent||studyBusy||studyInFlight.current)return;
    setRetainConsent(false);setStudyBusy(true);studyInFlight.current=true;setRetentionMessage("");setStudyError("");
    try {
      const result=await apiFetch<{ok?:boolean;retained?:boolean;verification?:{claim_verified?:boolean;sha256?:string};audit_id?:string;error?:string;detail?:string;decision?:string}>("/api/media/study",{method:"POST",body:JSON.stringify({action:"retain",session_id:studyId,kind,index,consent:true}),timeoutMs:40000,allowStatuses:[400,403,404,409,503]});
      if(result.ok!==true||result.retained!==true)throw Error([result.error||"Retention not confirmed",result.decision,result.detail].filter(Boolean).join(" · "));
      setRetentionMessage(`${result.verification?.claim_verified===true?"Exact equation verified":"Review evidence only — not a verified fact"}. Retained; audit ${result.audit_id??"unavailable"}.`);
      setArchiveRows(null);setArchiveOffset(0);setArchiveMore(false);
    }catch(error){setStudyError(error instanceof Error?error.message:"Study retention unavailable");}
    finally{studyInFlight.current=false;setStudyBusy(false);}
  };
  const manageStudyKnowledge=async(action:"knowledge_status"|"knowledge_promote"|"knowledge_delete"|"knowledge_experiment"|"knowledge_revoke",digest:string)=>{
    if(studyBusy||studyInFlight.current||!/^[0-9a-f]{64}$/.test(digest)||(action!=="knowledge_status"&&(!knowledgeConsent||knowledgeDigest!==digest)))return;
    setKnowledgeConsent(false);setStudyBusy(true);studyInFlight.current=true;setKnowledgeDigest(digest);setKnowledgeMessage("");setKnowledgeExperiment(null);
    if(action==="knowledge_status")setKnowledgeState(null);
    try{
      const result=await apiFetch<{ok?:boolean;knowledge?:StudyKnowledgeState;experiment?:StudySceneExperiment;audit_id?:string;verification?:{verified?:boolean;action?:string;digest?:string};error?:string;detail?:string;decision?:string}>("/api/media/study",{method:"POST",body:JSON.stringify(action==="knowledge_status"?{action,digest}:{action,digest,consent:true}),timeoutMs:40000,allowStatuses:[400,403,404,409,503]});
      if(result.ok!==true)throw Error([result.error||"Knowledge operation unavailable",result.decision,result.detail].filter(Boolean).join(" · "));
      if(action==="knowledge_experiment"){
        if(result.experiment?.ok!==true||result.experiment.scope!=="isolated_scene_experiment_only"||!result.experiment.selected||!result.audit_id)throw Error("Scene experiment not confirmed");
        setKnowledgeExperiment(result.experiment);setKnowledgeMessage(`Isolated scene experiment; audit ${result.audit_id}. No live World changes.`);
      }else{
        if(result.knowledge?.ok!==true)throw Error("Knowledge state not confirmed");
        if(action!=="knowledge_status"&&(result.verification?.verified!==true||result.verification.digest!==digest||result.verification.action!==action.slice(10)||!result.audit_id))throw Error("Independent operation readback not confirmed");
        if(action==="knowledge_promote"&&result.knowledge.promoted!==true)throw Error("Promotion not confirmed");
        if(action==="knowledge_delete"&&result.knowledge.missing!==true)throw Error("Deletion not confirmed");
        if(action==="knowledge_revoke"&&(result.knowledge.missing===true||result.knowledge.promoted!==false))throw Error("Revocation not confirmed");
        setKnowledgeState(result.knowledge);
        if(action==="knowledge_delete"){
          setArchiveRows(null);setArchiveOffset(0);setArchiveMore(false);setKnowledgeMessage(`Selected evidence and derived knowledge deleted; audit ${result.audit_id}. Prior audit records remain.`);
        }else if(action==="knowledge_revoke")setKnowledgeMessage(`Application knowledge revoked; original evidence preserved. Audit ${result.audit_id}. Explicit promotion is required for reuse.`);
        else if(action==="knowledge_promote")setKnowledgeMessage(`Verified arithmetic application knowledge retained; audit ${result.audit_id}. No model training.`);
      }
    }catch(error){setKnowledgeState(null);setKnowledgeMessage(error instanceof Error?error.message:"Knowledge operation unavailable");}
    finally{studyInFlight.current=false;setStudyBusy(false);}
  };
  const loadStudyArchive=async(offset:number)=>{
    if(studyBusy||studyInFlight.current||!Number.isInteger(offset)||offset<0||offset>=512)return;
    setStudyBusy(true);studyInFlight.current=true;setArchiveError("");setArchiveRows(null);setArchiveMore(false);
    try {
      const result=await apiFetch<{ok?:boolean;records?:StudyEvidenceCard[];more?:boolean}>("/api/media/study",{method:"POST",body:JSON.stringify({action:"archive",offset}),timeoutMs:8000});
      if(result.ok!==true||!Array.isArray(result.records)||result.records.length>20)throw Error("Evidence archive unavailable.");
      setArchiveRows(result.records);setArchiveOffset(offset);setArchiveMore(result.more===true);
    }catch(error){setArchiveError(error instanceof Error?error.message:"Evidence archive unavailable");}
    finally{studyInFlight.current=false;setStudyBusy(false);}
  };
  // C05H-Z: the selected source, not the directory dropdown, owns music intent.
  const foregroundRhythmBusy=useSarahStore(s=>s.isTyping||s.avatarSpeaking||Boolean((s as {avatarListening?:boolean}).avatarListening));
  const [rhythmVisible,setRhythmVisible]=useState(!document.hidden);
  useEffect(()=>{const update=()=>setRhythmVisible(!document.hidden);document.addEventListener("visibilitychange",update);return()=>document.removeEventListener("visibilitychange",update);},[]);
  const musicActive=musicMotion&&Boolean((auxPlaying&&aux&&(aux.kind==="audio"||aux.music))||(isPlaying&&currentItem?.type==="music"));
  const rhythmActive=musicActive&&!foregroundRhythmBusy&&rhythmVisible;
  const [rhythmStatus,setRhythmStatus]=useState("Standby");
  const rhythmObservation=useRef<{gaps_ms:number[];beat_age_ms:number;energy:number;at:number}|null>(null);
  const rhythmActiveRef=useRef(false);rhythmActiveRef.current=rhythmActive;
  useEffect(()=>{useSarahStore.setState({mediaMusicPlaying:Boolean(rhythmActive)});return()=>{useSarahStore.setState({mediaMusicPlaying:false});setMediaMusicRhythm(null);};},[rhythmActive]);
  // One bounded local request every two seconds; never send audio or media URLs.
  useEffect(()=>{
    rhythmObservation.current=null;setMediaMusicRhythm(null);setRhythmStatus(rhythmActive?"Observing playback rhythm…":"Standby");
    if(!rhythmActive)return;
    const base=new URL(getApiBase(),window.location.href);
    if(base.origin!==window.location.origin||!["localhost","127.0.0.1","[::1]"].includes(base.hostname)){setRhythmStatus("Visual movement only — local RhythmCognition unavailable");return;}
    const controller=new AbortController();let busy=false,failures=0,backoffUntil=0;
    const revision=auxRequest.current;
    const timer=window.setInterval(async()=>{
      if(controller.signal.aborted||!rhythmActiveRef.current||document.hidden||useSarahStore.getState().isTyping||revision!==auxRequest.current)return;
      const sample=rhythmObservation.current,now=performance.now();
      if(!sample||now-sample.at>2500){setMediaMusicRhythm(null);setRhythmStatus("Visual movement only — waiting for accessible playback audio");return;}
      if(busy||now<backoffUntil)return;busy=true;
      try{
        const age=Math.min(5000,sample.beat_age_ms+now-sample.at);
        const packet=await apiFetch<{ok?:boolean;schema?:string;owner?:string;bpm?:number;energy?:number;beat_age_ms?:number;confidence?:number;execution_authority?:boolean;presentation_only?:boolean}>("/api/media/rhythm",{method:"POST",body:JSON.stringify({gaps_ms:sample.gaps_ms,beat_age_ms:age,energy:sample.energy}),cache:"no-store",redirect:"error",timeoutMs:1500,signal:controller.signal});
        if(controller.signal.aborted||!rhythmActiveRef.current||revision!==auxRequest.current||!rhythmObservation.current||document.hidden)return;
        const {bpm,energy,beat_age_ms,confidence}=packet;
        if(packet.ok!==true||packet.schema!=="SarahMemory.media.rhythm.v1"||packet.owner!=="SarahMemoryRhythmCognition"||packet.execution_authority!==false||packet.presentation_only!==true||typeof bpm!=="number"||!Number.isFinite(bpm)||(bpm!==0&&(bpm<50||bpm>200))||typeof energy!=="number"||!Number.isFinite(energy)||energy<0||energy>1||typeof beat_age_ms!=="number"||!Number.isFinite(beat_age_ms)||beat_age_ms<0||beat_age_ms>5000||typeof confidence!=="number"||!Number.isFinite(confidence)||confidence<0||confidence>1)throw Error("Invalid rhythm packet");
        failures=0;setMediaMusicRhythm({bpm,energy,beatAt:now-beat_age_ms});
        setRhythmStatus(bpm?`RhythmCognition · ${bpm} BPM estimated · ${Math.round(confidence*100)}% regularity confidence`:(energy>0.015?"RhythmCognition · listening for a regular beat":"RhythmCognition · quiet or inaccessible audio"));
      }catch{if(!controller.signal.aborted){failures++;backoffUntil=performance.now()+Math.min(30000,2000*2**Math.min(failures,4));setMediaMusicRhythm(null);setRhythmStatus("Visual movement only — rhythm bridge unavailable");}}finally{busy=false;}
    },2000);
    return()=>{controller.abort();window.clearInterval(timer);rhythmObservation.current=null;setMediaMusicRhythm(null);};
  },[rhythmActive,aux,auxRevision]);
  useEffect(()=>{
    // Direct playback only: local blob, verified CORS audio, or local VLC relay.
    if(!rhythmActive||document.hidden||aux?.format==="hls"||aux?.kind==="embed")return;
    const element=aux?.kind==="audio"?auxAudioRef.current:aux?.music&&aux.vlc?auxVideoRef.current:null;
    if(!element||aux?.corsFallback||!(element.src.startsWith("blob:")||aux?.discovered||aux?.vlc))return;
    const capture=(element as HTMLAudioElement & {captureStream?:()=>MediaStream}).captureStream;
    if(typeof capture!=="function"||typeof AudioContext==="undefined")return;
    let ctx:AudioContext|undefined,stream:MediaStream|undefined,source:MediaStreamAudioSourceNode|undefined,analyser:AnalyserNode|undefined,sink:GainNode|undefined;
    let timer:number|undefined,disposed=false;
    const onVisibility=()=>{if(document.hidden)cleanup();};
    const cleanup=()=>{if(disposed)return;disposed=true;document.removeEventListener("visibilitychange",onVisibility);if(timer!==undefined)window.clearInterval(timer);source?.disconnect();analyser?.disconnect();sink?.disconnect();stream?.getTracks().forEach(t=>t.stop());if(ctx)void ctx.close().catch(()=>{});rhythmObservation.current=null;setMediaMusicRhythm(null);};
    try {
      stream=capture.call(element);if(!stream.getAudioTracks().length){cleanup();return;}
      ctx=new AudioContext();source=ctx.createMediaStreamSource(stream);analyser=ctx.createAnalyser();analyser.fftSize=1024;analyser.smoothingTimeConstant=.25;
      sink=ctx.createGain();sink.gain.value=0;source.connect(analyser);analyser.connect(sink);sink.connect(ctx.destination);
      const bins=new Uint8Array(analyser.frequencyBinCount);let avg=0,last=0,peak=0;const gaps:number[]=[];
      void ctx.resume().catch(()=>{});
      document.addEventListener("visibilitychange",onVisibility);
      timer=window.setInterval(()=>{
        if(!ctx||!analyser||ctx.state!=="running"||element.paused||element.readyState<2||document.hidden||useSarahStore.getState().isTyping){rhythmObservation.current=null;gaps.length=0;last=0;peak=0;avg=0;return;}
        analyser.getByteFrequencyData(bins);const count=Math.max(1,Math.min(bins.length,Math.ceil(180*analyser.fftSize/ctx.sampleRate)));
        let energy=0;for(let i=0;i<count;i++)energy+=bins[i]/255;energy/=count;
        const now=performance.now();avg=avg*.94+energy*.06;const threshold=Math.max(.10,avg*1.25);
        if(energy>threshold&&peak<=threshold&&now-last>=270){const gap=now-last;if(last&&gap>=300&&gap<=1200){gaps.push(Math.round(gap));if(gaps.length>8)gaps.shift();}else gaps.length=0;last=now;}
        peak=energy;
        rhythmObservation.current={gaps_ms:[...gaps],beat_age_ms:last?Math.min(5000,now-last):5000,energy:avg,at:now};
      },50);
    }catch{cleanup();return;}
    return cleanup;
  },[rhythmActive,aux,auxRevision]);

  // Catalog discovery is passive and request-scoped. The bridge accepts an
  // immutable record index, never a client-supplied publisher URL.
  const attachCandidate = useCallback((candidate: MediaCandidate, title: string, music=false) => {
    if (candidate.kind === "hls" && !sameOriginMediaBackend()) { setAuxError("This deployment does not have a same-origin HLS playback bridge."); return; }
    const kind = candidate.kind === "hls" ? "video" : candidate.kind;
    const src = candidate.kind === "embed" ? publisherEmbedUrl(candidate.url) : publicDiscoveredUrl(candidate.url);
    if (!src) { setAuxError("Publisher media URL was rejected."); return; }
    setRemoteUrl(candidate.url);
    if (kind !== "embed") setRemoteKind(kind);
    setAux({kind, src, title: candidate.title || title, remote: true, discovered: true, format: candidate.kind === "hls" ? "hls" : undefined,music});
    setAuxRevision(v => v + 1);
    setAuxError(candidate.kind === "hls" && !document.createElement("video").canPlayType("application/vnd.apple.mpegurl")
      ? "Preparing HLS playback using the local player engine…"
      : candidate.kind === "embed" ? "Publisher player loaded; actual playback depends on its access and embedding policy." : "");
  }, []);

  const fetchIptvDirectory = useCallback(async (signal:AbortSignal) => {
    if (!await mediaNetworkPolicy(localOnlyRef.current,signal)) throw new Error("External-source access is not authorized.");
    const result=await apiFetch<{ok?:boolean;source_url?:string;playlist_id?:string;status?:string;channels?:unknown;skipped?:number;truncated?:boolean;audit?:{recorded?:boolean}}>("/api/media/iptv/playlist",{
      method:"POST",body:"{}",cache:"no-store",redirect:"error",timeoutMs:32000,signal,
    });
    if(result.ok!==true||result.source_url!==IPTV_MASTER||result.audit?.recorded!==true)throw new Error("Playlist identity or audit could not be verified.");
    const rows=safeIptvChannels(result.channels);
    if(result.status!=="loaded"||!rows.length||typeof result.playlist_id!=="string"||!/^([a-f0-9]{32})$/.test(result.playlist_id))throw new Error(`Channel directory unavailable (${result.status||"no channels"}).`);
    if(!await mediaNetworkPolicy(localOnlyRef.current,signal)||signal.aborted||!browserNetworkAllowed(localOnlyRef.current))throw new Error("External-source permission was revoked.");
    return {rows,id:result.playlist_id,info:`${rows.length.toLocaleString()} listed HTTPS streams; ${Number(result.skipped||0).toLocaleString()} entries skipped.${result.truncated?" Import limit reached.":""} Availability and viewing rights are not verified.`};
  },[]);

  const loadIptv = useCallback(async () => {
    setSourceMode("iptv"); stopActiveMedia(); stopAux(); setDiscovering(true);
    publishHomeMediaCatalog([]); setIptvChannels([]); setIptvPlaylistId(""); setIptvUrl(""); setIptvGroup("All"); setIptvInfo("Loading channel directory…");
    const revision = auxRequest.current;
    const controller = new AbortController(); auxAbort.current = controller;
    try {
      const directory=await fetchIptvDirectory(controller.signal);
      if(revision!==auxRequest.current)return;
      setIptvChannels(directory.rows);setIptvPlaylistId(directory.id);publishHomeMediaCatalog(directory.rows);setIptvInfo(directory.info);
    } catch (error) {
      if (revision === auxRequest.current) setIptvInfo(`Playlist load failed: ${error instanceof Error ? error.message.slice(0, 120) : "bridge unavailable"}`);
    } finally {
      if (revision === auxRequest.current) { auxAbort.current = null; setDiscovering(false); }
    }
  }, [stopActiveMedia, stopAux, fetchIptvDirectory]);

  const playIptv = useCallback(async (row: IPTVChannel) => {
    if (!iptvPlaylistId || !iptvChannels.some(c => c === row)) return;
    stopActiveMedia(); stopAux(); setDiscovering(true); setRemoteUrl(""); setIptvUrl(row.url);
    const revision = auxRequest.current;
    const controller = new AbortController(); auxAbort.current = controller;
    try {
      const allowed = await mediaNetworkPolicy(localOnlyRef.current, controller.signal);
      if (revision !== auxRequest.current) return;
      if (!allowed || !browserNetworkAllowed(localOnlyRef.current)) { setAuxError("External playback is not authorized."); return; }
      setAuxError("Verifying selected channel destination…");
      let playlistId=iptvPlaylistId, selectedRow=row;
      const resolveChannel=()=>apiFetch<{ok?:boolean;playlist_id?:string;index?:number;status?:string;candidates?:unknown;audit?:{recorded?:boolean}}>("/api/media/iptv/channel", {
        method:"POST",body:JSON.stringify({playlist_id:playlistId,index:selectedRow.index}),cache:"no-store",redirect:"error",timeoutMs:15000,signal:controller.signal,
      });
      let result;
      try { result=await resolveChannel(); }
      catch(error) {
        if((error as {status?:number})?.status!==409 || revision!==auxRequest.current)throw error;
        setAuxError("Channel directory expired; refreshing the selected channel once…");
        const directory=await fetchIptvDirectory(controller.signal);
        if(revision!==auxRequest.current)return;
        setIptvChannels(directory.rows);setIptvPlaylistId(directory.id);publishHomeMediaCatalog(directory.rows);setIptvInfo(directory.info);
        const match=directory.rows.find(c=>c.url===row.url&&c.kind===row.kind);
        if(!match)throw new Error("Selected channel is no longer listed; choose another channel.");
        selectedRow=match;playlistId=directory.id;
        result=await resolveChannel();
      }
      if (revision !== auxRequest.current) return;
      const selected = safeMediaCandidates(result.candidates).find(c => c.url === row.url && c.kind === row.kind);
      if (result.ok !== true || result.playlist_id !== playlistId || result.index !== selectedRow.index || result.status !== "discovered" || result.audit?.recorded !== true || !selected) { setAuxError("This channel could not be verified. Select another channel or refresh the directory."); return; }
      if (!await mediaNetworkPolicy(localOnlyRef.current, controller.signal) || revision !== auxRequest.current || !browserNetworkAllowed(localOnlyRef.current)) {
        if (revision === auxRequest.current) setAuxError("External source permission was revoked."); return;
      }
      setRemoteUrl(selected.url);
      if (selected.kind === "hls" && localVlcBackend() && !vlcPendingRef.current) {
        // User pressed Play on a verified playlist record; decoder owns only this record.
        await startVlc({mode:"iptv",playlist_id:playlistId,index:selectedRow.index},selected,radioOnly||isRadioCandidate(row)||/^music$/i.test(row.group));
      } else attachCandidate(selected, row.name,radioOnly||isRadioCandidate(row)||/^music$/i.test(row.group));
    } catch (error) {
      if (revision === auxRequest.current) setAuxError(`Channel unavailable: ${error instanceof Error ? error.message.slice(0, 120) : "bridge unavailable"}. Refresh channels if the directory expired.`);
    } finally {
      if (revision === auxRequest.current) { auxAbort.current = null; setDiscovering(false); }
    }
  }, [iptvPlaylistId, iptvChannels, stopActiveMedia, stopAux, attachCandidate, startVlc,radioOnly,fetchIptvDirectory]);

  const resolveSource = useCallback(async (index: number) => {
    const record = catalog[index];
    if (!record) return;
    setCatalogIndex(index); stopActiveMedia(); stopAux(); setDiscovering(true);
    setRemoteUrl(""); setAuxError("Discovering advertised media…");
    const revision = auxRequest.current;
    const controller = new AbortController(); auxAbort.current = controller;
    try {
      if (!await mediaNetworkPolicy(localOnlyRef.current, controller.signal)) {
        if (revision === auxRequest.current) setAuxError("External source discovery is not authorized.");
        return;
      }
      if (revision !== auxRequest.current) return;
      const result = await apiFetch<{ok?: boolean; catalog_index?: number; catalog_sha256?: string; status?: string; candidates?: unknown; audit?: {recorded?: boolean}}>("/api/media/source/resolve", {
        method: "POST", cache: "no-store", redirect: "error", timeoutMs: 15000, signal: controller.signal,
        body: JSON.stringify({catalog_index: index, catalog_sha256: MEDIA_CATALOG_SHA256}),
      });
      if (revision !== auxRequest.current) return;
      if (result.ok !== true || result.catalog_index !== index || result.catalog_sha256 !== MEDIA_CATALOG_SHA256) {
        setAuxError("Source discovery response did not match the selected catalog record."); return;
      }
      const rows = safeMediaCandidates(result.candidates);
      if (!rows.length) { setAuxError(discoveryMessage(result.status || "unavailable")); return; }
      if (result.audit?.recorded !== true) { setAuxError("Discovery audit was unavailable; no automatic playback was started."); return; }
      const allowed = await mediaNetworkPolicy(localOnlyRef.current, controller.signal);
      if (revision !== auxRequest.current) return;
      if (!allowed || !browserNetworkAllowed(localOnlyRef.current)) { setAuxError("External source permission was revoked before playback."); return; }
      const selected = preferredMediaIndex(rows, !!document.createElement("video").canPlayType("application/vnd.apple.mpegurl") || typeof MediaSource !== "undefined");
      setCandidates(rows); setCandidateIndex(selected); attachCandidate(rows[selected], record.Source);
    } catch (error) {
      if (revision === auxRequest.current) setAuxError(`Source discovery failed: ${error instanceof Error ? error.message.slice(0, 160) : "bridge unavailable"}`);
    } finally {
      if (revision === auxRequest.current) { auxAbort.current = null; setDiscovering(false); }
    }
  }, [catalog, stopActiveMedia, stopAux, attachCandidate]);

  const chooseCandidate = useCallback(async (index: number) => {
    const row = candidates[index];
    if (!row) return;
    stopActiveMedia(); releaseAux(); setAux(null); setCameraOpen(false); setAuxPlaying(false); setCandidateIndex(index); setDiscovering(true);
    const revision = auxRequest.current;
    const controller = new AbortController(); auxAbort.current = controller;
    setAuxError("Checking external-source permissions…");
    try {
      const allowed = await mediaNetworkPolicy(localOnlyRef.current, controller.signal);
      if (revision !== auxRequest.current) return;
      if (!allowed || !browserNetworkAllowed(localOnlyRef.current)) { setAuxError("External source permission is unavailable."); return; }
      attachCandidate(row, selectedRecord?.Source || "Publisher media");
    } finally {
      if (revision === auxRequest.current) { auxAbort.current = null; setDiscovering(false); }
    }
  }, [candidates, selectedRecord, releaseAux, stopActiveMedia, attachCandidate]);

  useEffect(() => {
    if (!aux || (aux.kind !== "video" && aux.kind !== "audio") || aux.format === "hls") return;
    const el = aux.kind === "video" ? auxVideoRef.current : auxAudioRef.current;
    if (!el) return;
    let active = true;
    const request = auxRequest.current;
    el.volume=0.75;
    el.muted=aux.remote&&aux.kind==="video";
    setAuxVolume(75);setAuxMuted(el.muted);setAuxBusy(true);
    void el.play().catch(() => {
      if (active && request === auxRequest.current) {setAuxBusy(false);setAuxError(prev => prev || "Automatic playback was blocked or unavailable. Press Play or choose another advertised source.");}
    });
    return () => { active = false; };
  }, [aux, auxRevision]);

  const startHlsFrame = useCallback(async (frame: HTMLIFrameElement) => {
    if (!aux || aux.format !== "hls" || frame.getAttribute("src") !== HLS_FRAME_PATH || frame !== hlsFrameRef.current) return;
    const revision = auxRequest.current;
    const src = publicDiscoveredUrl(aux.src);
    if (!src || !await mediaNetworkPolicy(localOnlyRef.current) || revision !== auxRequest.current || frame !== hlsFrameRef.current || !browserNetworkAllowed(localOnlyRef.current)) {
      if (revision === auxRequest.current) setAuxError("HLS playback is not authorized or the URL was rejected."); return;
    }
    // Target is intentionally opaque due to sandbox; messages are correlated by
    // exact WindowProxy, revision and frame origin on the return path.
    frame.contentWindow?.postMessage({type: "sarah-hls-play", revision: auxRevision, url: src, engine: hlsEngineUrl}, "*");
  }, [aux, auxRevision]);

  useEffect(() => {
    if (!aux || aux.format !== "hls") return;
    const frame = hlsFrameRef.current;
    const revision = auxRequest.current;
    let timer:number|undefined;
    const clearWatchdog=()=>{if(timer!==undefined){window.clearTimeout(timer);timer=undefined;}};
    const watchBuffer=()=>{if(timer===undefined)timer=window.setTimeout(()=>{timer=undefined;if(revision===auxRequest.current){setAuxBusy(false);setAuxError("The stream is still buffering or the publisher did not respond. Retry or choose another channel.");}},25000);};
    watchBuffer();
    const onMessage = (event: MessageEvent) => {
      if (!frame || event.source !== frame.contentWindow || event.origin !== "null" || revision !== auxRequest.current || frame !== hlsFrameRef.current) return;
      const msg = event.data;
      if (!msg || msg.revision !== auxRevision) return;
      if(msg.type==="sarah-hls-display-frame"){
        const req=hlsMirrorRequest.current, now=performance.now();
        if(msg.requestId!==req.id||now-req.at>1250||localOnlyRef.current||document.hidden||!Number.isInteger(msg.width)||!Number.isInteger(msg.height)||msg.width<1||msg.width>384||msg.height<1||msg.height>216||!(msg.pixels instanceof ArrayBuffer)||msg.pixels.byteLength!==msg.width*msg.height*4)return;
        const prior=hlsMirror.current,canvas=prior?.revision===auxRevision?prior.canvas:document.createElement("canvas");
        if(canvas.width!==msg.width)canvas.width=msg.width;
        if(canvas.height!==msg.height)canvas.height=msg.height;
        const ctx=canvas.getContext("2d");if(!ctx)return;
        ctx.putImageData(new ImageData(new Uint8ClampedArray(msg.pixels),msg.width,msg.height),0,0);
        hlsMirror.current={canvas,at:now,revision:auxRevision};return;
      }
      if(msg.type==="sarah-hls-display-unavailable"&&msg.requestId===hlsMirrorRequest.current.id){hlsMirror.current=null;return;}
      if(msg.type==="sarah-hls-rhythm"){
        if(!rhythmActiveRef.current||!Array.isArray(msg.gaps_ms)||msg.gaps_ms.length>8||msg.gaps_ms.some((x:unknown)=>typeof x!=="number"||!Number.isFinite(x)||x<300||x>1200)||typeof msg.beat_age_ms!=="number"||!Number.isFinite(msg.beat_age_ms)||msg.beat_age_ms<0||msg.beat_age_ms>5000||typeof msg.energy!=="number"||!Number.isFinite(msg.energy)||msg.energy<0||msg.energy>1)return;
        rhythmObservation.current={gaps_ms:[...msg.gaps_ms],beat_age_ms:msg.beat_age_ms,energy:msg.energy,at:performance.now()};return;
      }
      if(msg.type!=="sarah-hls-status")return;
      if(msg.status==="rhythm_unavailable"){rhythmObservation.current=null;return;}
      if(typeof msg.volume==="number"&&Number.isFinite(msg.volume)&&msg.volume>=0&&msg.volume<=1)setAuxVolume(Math.round(msg.volume*100));
      if(typeof msg.muted==="boolean")setAuxMuted(msg.muted);
      if(msg.status==="volume_changed")return;
      if(msg.status==="buffering"){setAuxBusy(true);setAuxPlaying(false);watchBuffer();return;}
      clearWatchdog();setAuxBusy(false);
      if (msg.status === "playing") { setAuxPlaying(true); setAuxError(""); }
      else if (msg.status === "paused") setAuxPlaying(false);
      else if (msg.status === "autoplay_blocked") { setAuxPlaying(false); setAuxError("Press Play in the video viewport to start playback."); }
      else if (["playback_error", "engine_unavailable", "unsupported"].includes(msg.status)) { setAuxPlaying(false); setAuxError(`HLS playback unavailable (${typeof msg.detail === "string" && /^[a-zA-Z0-9_-]{1,80}$/.test(msg.detail) ? msg.detail : msg.status}). Try another channel or export the selected stream to VLC.`); }
    };
    window.addEventListener("message", onMessage);
    return () => { clearWatchdog(); window.removeEventListener("message", onMessage); };
  }, [aux, auxRevision]);

  useEffect(()=>{
    if(aux?.format!=="hls")return;
    const frame=hlsFrameRef.current;
    frame?.contentWindow?.postMessage({type:"sarah-hls-rhythm-control",revision:auxRevision,enabled:rhythmActive},"*");
    return()=>{frame?.contentWindow?.postMessage({type:"sarah-hls-rhythm-control",revision:auxRevision,enabled:false},"*");};
  },[rhythmActive,aux,auxRevision]);

  const controlAux = useCallback((action:"play"|"pause"|"volume"|"mute", value?:number|boolean) => {
    if(!aux || (action==="play"&&aux.remote&&!browserNetworkAllowed(localOnlyRef.current)))return;
    if(aux.format==="hls") {
      hlsFrameRef.current?.contentWindow?.postMessage({type:"sarah-hls-control",revision:auxRevision,action,value},"*");
      return;
    }
    const el=aux.kind==="video"?auxVideoRef.current:aux.kind==="audio"?auxAudioRef.current:null;
    if(!el)return;
    if(action==="play")void el.play().catch(()=>{setAuxBusy(false);setAuxError("Playback could not start. Use the player controls or retry.");});
    else if(action==="pause")el.pause();
    else if(action==="volume"&&typeof value==="number")el.volume=Math.min(1,Math.max(0,value));
    else if(action==="mute"&&typeof value==="boolean")el.muted=value;
  },[aux,auxRevision]);
  const stopPlayback=useCallback(()=>{
    searchRevision.current++; searchAbort.current?.abort();
    pendingAutoplay.current=null;
    stopActiveMedia();stopAux();setIsPlaying(false);
    const el=videoRef.current||audioRef.current;
    if(el&&Number.isFinite(el.duration)){try{el.currentTime=0;}catch{/* non-seekable source */}}
  },[stopActiveMedia,stopAux]);
  const retryAux=useCallback(async()=>{
    if(!aux)return;
    if(aux.vlc){
      const row=iptvChannels.find(c=>c.url===iptvUrl);
      if(aux.remote){if(row)await playIptv(row);else setAuxError("Choose the IPTV channel again to restart playback.");return;}
      await startVlc({mode:"local"});return;
    }
    const revision=auxRequest.current;
    if(aux.remote&&(!await mediaNetworkPolicy(localOnlyRef.current)||revision!==auxRequest.current||!browserNetworkAllowed(localOnlyRef.current))){if(revision===auxRequest.current)setAuxError("External playback is not authorized.");return;}
    if(revision!==auxRequest.current)return;
    setAuxPlaying(false);setAuxBusy(aux.kind==="audio"||aux.kind==="video");setPublisherLoaded(false);setAuxError("");
    setAuxRevision(v=>v+1);
  },[aux,iptvChannels,iptvUrl,playIptv,startVlc]);
  const activeIptvIndex=aux?.remote?iptvFiltered.findIndex(c=>c.url===aux.src||(aux.vlc&&c.url===vlcFallbackRef.current?.url)):-1;
  const activeMusicIndex=musicPlaybackRef.current?.revision===auxRequest.current?musicPlaybackRef.current.index:-1;
  const activePrevious=activeMusicIndex>=0?nextMusicIndex(activeMusicIndex,musicQueue.length,-1,musicRepeat):activeIptvIndex>0?activeIptvIndex-1:-1;
  const activeNext=activeMusicIndex>=0?nextMusicIndex(activeMusicIndex,musicQueue.length,1,musicRepeat):activeIptvIndex>=0&&activeIptvIndex+1<iptvFiltered.length?activeIptvIndex+1:-1;
  const playAdjacent=(index:number)=>{if(index<0)return;if(activeMusicIndex>=0)playMusic(index);else if(activeIptvIndex>=0&&iptvFiltered[index])void playIptv(iptvFiltered[index]);};
  const fullscreenAux=useCallback(async()=>{
    try{if(document.fullscreenElement)await document.exitFullscreen();else if(auxViewportRef.current?.requestFullscreen)await auxViewportRef.current.requestFullscreen();else setAuxError("Fullscreen is unavailable; use the player controls.");}
    catch{setAuxError("Fullscreen is unavailable; use the player controls.");}
  },[]);

  const stageChat = useCallback((draft: string) => {
    // User reviews/sends the draft using the existing governed chat command path.
    try { window.sessionStorage.setItem("sarah:chat-pending-draft", draft); } catch { /* optional */ }
    window.dispatchEvent(new CustomEvent("sarah:chat-draft", { detail: { draft } }));
    setCurrentScreen("chat"); openWindow("chat");
  }, [setCurrentScreen, openWindow]);

  const exportVlcPlaylist = useCallback(async () => {
    // Standard M3U, no VLC command-line options, credentials, or auto-launch.
    const url = publicHttpsUrl(remoteUrl.trim());
    if (!url) { setAuxError("Enter a valid direct HTTPS media URL first."); return; }
    if (!aux?.remote || aux.kind === "embed" || aux.kind === "image" || (aux.src !== url && !(aux.vlc&&vlcSessionRef.current&&vlcFallbackRef.current?.url===url)) || !browserNetworkAllowed(localOnlyRef.current)) {
      setAuxError("Load this URL under the current source policy before exporting it to VLC."); return;
    }
    const request = auxRequest.current;
    if (!await mediaNetworkPolicy(localOnlyRef.current) || request !== auxRequest.current || !browserNetworkAllowed(localOnlyRef.current)) {
      setAuxError("VLC playlist export stopped: external-source permission could not be revalidated."); return;
    }
    const blob = new Blob(["#EXTM3U\n#EXTINF:-1,SarahMemory media source\n", url, "\n"], {type: "audio/x-mpegurl"});
    const objectUrl = URL.createObjectURL(blob);
    const a = document.createElement("a"); a.href = objectUrl; a.download = "SarahMemory-stream.m3u";
    a.click(); window.setTimeout(() => URL.revokeObjectURL(objectUrl), 1000);
    setAuxError("Playlist exported for manual opening in VLC; no external program was launched.");
  }, [remoteUrl, aux]);

  const detectVlc = useCallback(async () => {
    try {
      const base = new URL(getApiBase(), window.location.href);
      if (base.origin !== window.location.origin || !["localhost", "127.0.0.1", "[::1]"].includes(base.hostname)) {
        setVlcStatus("VLC detection is available only on the same-origin local backend."); return;
      }
      setVlcStatus("Checking local installation…");
      const result = await apiFetch<{ok?:boolean; playback?: {vlc?: {available?:boolean|null; source?:string}}}>("/api/media/capabilities", {method:"GET", cache:"no-store", redirect:"error", timeoutMs:10000});
      const probe = result.playback?.vlc;
      setVlcStatus(result.ok !== true || probe?.available == null ? "VLC probe unavailable." : probe.available ? "VLC installation detected; no program launched." : "VLC not found in PATH or conventional install folders; custom installs may still exist.");
    } catch { setVlcStatus("VLC probe unavailable."); }
  }, []);

  const applyElementVolume = useCallback(
    (muted: boolean, nextVolume: number) => {
      const normalized = Math.max(0, Math.min(1, nextVolume / 100));
      const elements = [audioRef.current, videoRef.current];

      for (const el of elements) {
        if (!el) continue;
        el.muted = muted;
        el.volume = normalized;
      }
    },
    []
  );

  const allMedia = useMemo(() => {
    const list = [...items.music, ...items.voice, ...items.video, ...items.image];
    return list
      .slice()
      .sort((a, b) => safeDate((b as any)?.createdAt).getTime() - safeDate((a as any)?.createdAt).getTime());
  }, [items]);

  const currentIndex = useMemo(() => {
    if (!currentItem) return -1;
    return allMedia.findIndex((item) => item.id === currentItem.id);
  }, [allMedia, currentItem]);

  const getMediaIcon = (type: CachedItem["type"]) => {
    switch (type) {
      case "music":
      case "voice":
        return Music;
      case "video":
        return Video;
      case "image":
        return Image;
      default:
        return Music;
    }
  };

  const syncPlaybackStateFromElement = useCallback(() => {
    const mediaEl = resolvedKind === "video" ? videoRef.current : audioRef.current;
    if (!mediaEl) return;

    if (!userSeekingRef.current) {
      const d = Number.isFinite(mediaEl.duration) ? mediaEl.duration : 0;
      const t = Number.isFinite(mediaEl.currentTime) ? mediaEl.currentTime : 0;

      setDuration(d);
      setCurrentTime(t);

      if (d > 0) {
        setProgress([Math.min(100, Math.max(0, (t / d) * 100))]);
      } else {
        setProgress([0]);
      }
    }
  }, [resolvedKind]);

  const playCurrent = useCallback(async () => {
    const mediaEl = resolvedKind === "video" ? videoRef.current : audioRef.current;
    if (!mediaEl) {
      if (resolvedKind === "image") {
        setIsPlaying(false);
      }
      return;
    }

    try {
      await mediaEl.play();
      setIsPlaying(true);
      setMediaError(null);
    } catch (error) {
      console.error("[MediaScreen] play failed:", error);
      setIsPlaying(false);
      setMediaError("Playback could not start.");
    }
  }, [resolvedKind]);

  const pauseCurrent = useCallback(() => {
    try {
      audioRef.current?.pause();
      videoRef.current?.pause();
    } catch {
      // ignore
    }
    setIsPlaying(false);
  }, []);

  useEffect(()=>{
    if (!mediaCommand || useSarahStore.getState().mediaCommand !== mediaCommand) return;
    useSarahStore.setState({mediaCommand:null});
    if (!useSarahStore.getState().uiAutomationEnabled || Date.now()-mediaCommand.createdAt > 20000) return;
    const {command,topic}=mediaCommand;
    useSarahStore.setState({mediaCommandAccepted:{receipt:mediaCommand.receipt,at:Date.now()}});
    if(command==="search"||command==="choose") {void searchRelated(topic,command==="choose");return;}
    if(command==="stop") {stopPlayback();return;}
    if(aux?.kind==="embed") {setAuxError("Use the official publisher controls to play or pause this video.");return;}
    if(aux) controlAux(command);
    else if(command==="play")void playCurrent();
    else pauseCurrent();
  },[mediaCommand,aux,searchRelated,stopPlayback,controlAux,playCurrent,pauseCurrent]);

  const togglePlayback = useCallback(async () => {
    if (!currentItem) return;

    if (resolvedKind === "image") {
      setIsPlaying(false);
      return;
    }

    if (isPlaying) {
      pauseCurrent();
    } else {
      await playCurrent();
    }
  }, [currentItem, isPlaying, pauseCurrent, playCurrent, resolvedKind]);

  const seekToPercent = useCallback(
    (nextPercent: number) => {
      const mediaEl = resolvedKind === "video" ? videoRef.current : audioRef.current;
      if (!mediaEl || duration <= 0) return;

      const clampedPercent = Math.max(0, Math.min(100, nextPercent));
      const targetTime = (clampedPercent / 100) * duration;

      mediaEl.currentTime = targetTime;
      setCurrentTime(targetTime);
      setProgress([clampedPercent]);
    },
    [duration, resolvedKind]
  );

  const skipRelative = useCallback(
    (deltaSeconds: number) => {
      const mediaEl = resolvedKind === "video" ? videoRef.current : audioRef.current;
      if (!mediaEl) return;

      const d = Number.isFinite(mediaEl.duration) ? mediaEl.duration : 0;
      const next = Math.max(0, Math.min(d || Number.MAX_SAFE_INTEGER, mediaEl.currentTime + deltaSeconds));
      mediaEl.currentTime = next;
      setCurrentTime(next);

      if (d > 0) {
        setProgress([Math.min(100, Math.max(0, (next / d) * 100))]);
      }
    },
    [resolvedKind]
  );

  const selectItemByIndex = useCallback(
    async (index: number, autoPlay = true) => {
      if (index < 0 || index >= allMedia.length) return;
      const item = allMedia[index];
      if (!item) return;

      stopActiveMedia();
      stopAux();
      cleanupObjectUrl();
      pendingAutoplay.current = null;

      setCurrentItem(item);
      setResolvedKind(getMediaKind(item));
      setCurrentSrc(null);
      setCurrentTime(0);
      setDuration(0);
      setProgress([0]);
      setMediaError(null);
      setIsPlaying(false);
      setIsResolving(true);

      try {
        const directSources = getCandidateMediaSources(item);
        let resolvedSrc: string | null = directSources[0] || null;

        if (!resolvedSrc && item.blob instanceof Blob) {
          const objectUrl = URL.createObjectURL(item.blob);
          objectUrlRef.current = objectUrl;
          resolvedSrc = objectUrl;
        }

        if (!resolvedSrc && getMediaKind(item) === "image") {
          resolvedSrc = getBestPreview(item);
        }

        if (!resolvedSrc) {
          setMediaError("No playable source was found for this media item.");
          setCurrentSrc(null);
          return;
        }

        setCurrentSrc(resolvedSrc);
        setResolvedKind(getMediaKind(item));

        if (autoPlay && getMediaKind(item) !== "image") pendingAutoplay.current = resolvedSrc;
      } finally {
        setIsResolving(false);
      }
    },
    [allMedia, cleanupObjectUrl, stopActiveMedia, stopAux]
  );

  const playNext = useCallback(async () => {
    if (allMedia.length === 0) return;
    const nextIndex = currentIndex >= 0 ? (currentIndex + 1) % allMedia.length : 0;
    await selectItemByIndex(nextIndex, true);
  }, [allMedia.length, currentIndex, selectItemByIndex]);

  const playPrevious = useCallback(async () => {
    if (allMedia.length === 0) return;
    const prevIndex = currentIndex >= 0 ? (currentIndex - 1 + allMedia.length) % allMedia.length : 0;
    await selectItemByIndex(prevIndex, true);
  }, [allMedia.length, currentIndex, selectItemByIndex]);

  const handlePlayItem = useCallback(
    async (item: CachedItem) => {
      const index = allMedia.findIndex((x) => x.id === item.id);
      if (index >= 0) {
        await selectItemByIndex(index, true);
      }
    },
    [allMedia, selectItemByIndex]
  );

  useEffect(() => {
    applyElementVolume(isMuted, volume[0] ?? 75);
  }, [applyElementVolume, isMuted, volume, aux, cameraOpen, currentSrc]);
  useEffect(() => {
    if (!currentSrc || pendingAutoplay.current !== currentSrc || aux || cameraOpen || discovering) return;
    pendingAutoplay.current = null;
    void playCurrent();
  }, [currentSrc, aux, cameraOpen, discovering, playCurrent]);

  useEffect(() => {
    if (!initialLibrarySelection.current && allMedia.length > 0 && !currentItem && !aux && !cameraOpen && !discovering && !auxError) {
      initialLibrarySelection.current=true;
      void selectItemByIndex(0, false);
    }
  }, [allMedia, currentItem, selectItemByIndex, aux, cameraOpen, discovering, auxError]);

  useEffect(() => {
    const audio = audioRef.current;
    const video = videoRef.current;
    const mediaEl = resolvedKind === "video" ? video : audio;

    if (!mediaEl) return;

    const onLoadedMetadata = () => {
      const d = Number.isFinite(mediaEl.duration) ? mediaEl.duration : 0;
      setDuration(d);
      setCurrentTime(Number.isFinite(mediaEl.currentTime) ? mediaEl.currentTime : 0);
      setMediaError(null);
    };

    const onTimeUpdate = () => {
      syncPlaybackStateFromElement();
    };

    const onPlay = () => setIsPlaying(true);
    const onPause = () => setIsPlaying(false);
    const onEnded = () => {
      setIsPlaying(false);
      void playNext();
    };

    const onError = () => {
      setIsPlaying(false);
      setMediaError("Playback failed for this media item.");
    };

    mediaEl.addEventListener("loadedmetadata", onLoadedMetadata);
    mediaEl.addEventListener("timeupdate", onTimeUpdate);
    mediaEl.addEventListener("play", onPlay);
    mediaEl.addEventListener("pause", onPause);
    mediaEl.addEventListener("ended", onEnded);
    mediaEl.addEventListener("error", onError);

    return () => {
      mediaEl.removeEventListener("loadedmetadata", onLoadedMetadata);
      mediaEl.removeEventListener("timeupdate", onTimeUpdate);
      mediaEl.removeEventListener("play", onPlay);
      mediaEl.removeEventListener("pause", onPause);
      mediaEl.removeEventListener("ended", onEnded);
      mediaEl.removeEventListener("error", onError);
    };
  }, [playNext, resolvedKind, syncPlaybackStateFromElement, currentSrc, aux, cameraOpen]);

  useEffect(() => {
    return () => {
      stopActiveMedia();
      cleanupObjectUrl();
    };
  }, [cleanupObjectUrl, stopActiveMedia]);

  // ---------------------------------------------------------------------------
  // SarahMemory UI Control Bus listener (Chat-driven automation)
  // ---------------------------------------------------------------------------
  useEffect(() => {
    const handler = (ev: any) => {
      const actions = ev?.detail?.actions || [];
      if (!Array.isArray(actions) || actions.length === 0) return;

      for (const a of actions) {
        if (!a || !a.type) continue;

        try {
          const auxiliaryElement = auxVideoRef.current || auxAudioRef.current;
          if(aux&&(activeMusicIndex>=0||activeIptvIndex>=0)&&(a.type==="media_next"||a.type==="media_previous")){playAdjacent(a.type==="media_next"?activeNext:activePrevious);continue;}
          if(aux && (aux.format==="hls"||aux.kind==="embed") && ["media_play","media_pause","media_toggle","media_seek","media_set_volume","media_mute"].includes(a.type)&&!(a.type==="media_play"&&a.payload?.id)){
            if(aux.kind==="embed"){setAuxError("Use the controls inside the publisher player.");continue;}
            if(a.type==="media_play"||a.type==="media_pause"||a.type==="media_toggle")controlAux(a.type==="media_pause"||(a.type==="media_toggle"&&auxPlaying)?"pause":"play");
            else if(a.type==="media_set_volume"&&Number.isFinite(Number(a.payload?.value)))controlAux("volume",Math.min(1,Math.max(0,Number(a.payload.value)/100)));
            else if(a.type==="media_mute")controlAux("mute",Boolean(a.payload?.value??true));
            continue;
          }
          if (aux && auxiliaryElement && ["media_play", "media_pause", "media_toggle", "media_seek", "media_set_volume", "media_mute"].includes(a.type) && !(a.type === "media_play" && a.payload?.id)) {
            if (a.type === "media_play" || (a.type === "media_toggle" && auxiliaryElement.paused)) void auxiliaryElement.play().catch(() => setAuxError("Playback could not start."));
            else if (a.type === "media_pause" || a.type === "media_toggle") auxiliaryElement.pause();
            else if (a.type === "media_seek" && Number.isFinite(auxiliaryElement.duration)) {
              const seconds = Number(a.payload?.seconds), percent = Number(a.payload?.percent);
              const target = Number.isFinite(percent) ? auxiliaryElement.duration * percent / 100 : seconds;
              if (Number.isFinite(target)) auxiliaryElement.currentTime = Math.min(auxiliaryElement.duration, Math.max(0, target));
            } else if (a.type === "media_set_volume" && Number.isFinite(Number(a.payload?.value))) auxiliaryElement.volume = Math.min(1, Math.max(0, Number(a.payload.value) / 100));
            else if (a.type === "media_mute") auxiliaryElement.muted = Boolean(a.payload?.value ?? true);
            continue;
          }
          if (a.type === "navigate" || a.type === "set_screen") {
            const screen = a.payload?.screen || a.payload?.route;
            if (typeof screen === "string" && screen) {
              const s = screen.replace(/^\//, "");
              if (s) setCurrentScreen(s as any);
            }
          }

          if (a.type === "media_play") {
            if (a.payload?.id) {
              const target = allMedia.find((m) => m.id === a.payload.id);
              if (target) {
                void handlePlayItem(target);
              } else {
                void playCurrent();
              }
            } else {
              void playCurrent();
            }
          }

          if (a.type === "media_pause") {
            pauseCurrent();
          }

          if (a.type === "media_toggle") {
            void togglePlayback();
          }

          if (a.type === "media_next") {
            void playNext();
          }

          if (a.type === "media_previous") {
            void playPrevious();
          }

          if (a.type === "media_seek") {
            const percent = Number(a.payload?.percent);
            const seconds = Number(a.payload?.seconds);

            if (Number.isFinite(percent)) {
              seekToPercent(percent);
            } else if (Number.isFinite(seconds)) {
              const mediaEl = resolvedKind === "video" ? videoRef.current : audioRef.current;
              if (mediaEl) {
                mediaEl.currentTime = Math.max(0, seconds);
              }
            }
          }

          if (a.type === "media_set_volume") {
            const nextVolume = Number(a.payload?.value);
            if (Number.isFinite(nextVolume)) {
              const clamped = Math.max(0, Math.min(100, nextVolume));
              setVolume([clamped]);
              if (clamped > 0 && isMuted) setIsMuted(false);
            }
          }

          if (a.type === "media_mute") {
            setIsMuted(Boolean(a.payload?.value ?? true));
          }

          if (a.type === "media_open" && a.payload?.id) {
            const target = allMedia.find((m) => m.id === a.payload.id);
            if (target) {
              void handlePlayItem(target);
            }
          }
        } catch (e) {
          console.warn("[MediaScreen] UI action failed:", a, e);
        }
      }
    };

    window.addEventListener("sarah:ui", handler as any);
    return () => window.removeEventListener("sarah:ui", handler as any);
  }, [
    allMedia,
    aux,
    handlePlayItem,
    isMuted,
    pauseCurrent,
    playCurrent,
    playNext,
    playPrevious,
    resolvedKind,
    seekToPercent,
    setCurrentScreen,
    togglePlayback,
    controlAux, auxPlaying, activeMusicIndex, activeIptvIndex, activeNext, activePrevious, playAdjacent,
  ]);

  const renderNowPlayingVisual = () => {
    if (!currentItem) return null;

    const preview = getBestPreview(currentItem);

    if (isResolving) {
      return (
        <div className="aspect-video max-h-56 rounded-lg bg-muted flex items-center justify-center mb-4">
          <Loader2 className="h-8 w-8 animate-spin text-muted-foreground" />
        </div>
      );
    }

    if (resolvedKind === "video" && currentSrc) {
      return (
        <div className="aspect-video max-h-56 rounded-lg bg-black overflow-hidden mb-4">
          <video
            ref={videoRef}
            src={currentSrc}
            className="w-full h-full object-contain bg-black"
            playsInline
            preload="metadata"
            poster={preview || undefined}
          />
        </div>
      );
    }

    if (resolvedKind === "image" && (currentSrc || preview)) {
      return (
        <div className="aspect-video max-h-56 rounded-lg bg-muted overflow-hidden mb-4">
          <img
            src={(currentSrc || preview) as string}
            alt={(currentItem as any)?.prompt || "Media preview"}
            className="w-full h-full object-contain"
          />
        </div>
      );
    }

    if ((resolvedKind === "audio" || resolvedKind === "unknown") && currentSrc) {
      return (
        <div className="aspect-video max-h-56 rounded-lg bg-muted flex items-center justify-center mb-4 overflow-hidden">
          {preview ? (
            <img
              src={preview}
              alt={(currentItem as any)?.prompt || "Media artwork"}
              className="w-full h-full object-cover"
            />
          ) : (
            <div className="text-center">
              <Music className="h-12 w-12 text-muted-foreground/50 mx-auto" />
              <p className="text-xs text-muted-foreground mt-2 px-4 truncate max-w-full">
                {(currentItem as any)?.prompt || "Audio"}
              </p>
            </div>
          )}
          <audio ref={audioRef} src={currentSrc} preload="metadata" hidden />
        </div>
      );
    }

    return (
      <div className="aspect-video max-h-56 rounded-lg bg-muted flex items-center justify-center mb-4">
        <div className="text-center">
          {(() => {
            const Icon = getMediaIcon(currentItem.type);
            return <Icon className="h-12 w-12 text-muted-foreground/50 mx-auto" />;
          })()}
          <p className="text-xs text-muted-foreground mt-2 px-4 truncate max-w-full">
            {(currentItem as any)?.prompt || "Media item"}
          </p>
        </div>
      </div>
    );
  };

  const currentPrompt =
    (currentItem as any)?.prompt ||
    (currentItem as any)?.title ||
    (currentItem as any)?.name ||
    "Untitled media";

  return (
    <div className="flex flex-col h-full bg-background">
      {/* Header */}
      <div className="shrink-0 px-3 py-2 border-b border-border bg-card/50">
        <div className="flex items-center gap-2">
          <Play className="h-5 w-5 text-primary" />
          <h1 className="text-lg font-semibold">Media Player</h1>
        </div>
      </div>

      {/* Now Playing */}
      {currentItem && !aux && !cameraOpen && (
        <div className="p-4 border-b border-border bg-card/30">
          {renderNowPlayingVisual()}

          <div className="mb-3">
            <div className="text-sm font-medium truncate">{currentPrompt}</div>
            <div className="text-xs text-muted-foreground capitalize mt-1">
              {currentItem.type} • {safeDate((currentItem as any)?.createdAt).toLocaleString()}
            </div>
            {mediaError && <div className="text-xs text-destructive mt-2">{mediaError}</div>}
          </div>

          {/* Progress */}
          <div className="mb-2">
            <Slider
              value={progress}
              onValueChange={(value) => {
                userSeekingRef.current = true;
                setProgress(value);
              }}
              onValueCommit={(value) => {
                userSeekingRef.current = false;
                seekToPercent(value[0] ?? 0);
              }}
              max={100}
              step={0.1}
              className="mb-2"
              disabled={resolvedKind === "image" || duration <= 0}
            />
            <div className="flex items-center justify-between text-[11px] text-muted-foreground">
              <span>{formatTime(currentTime)}</span>
              <span>{formatTime(duration)}</span>
            </div>
          </div>

          {/* Controls */}
          <div className="flex items-center justify-center gap-2 mt-4">
            <Button
              variant="ghost"
              size="icon"
              className="h-10 w-10"
              onClick={() => {
                if (resolvedKind === "image") {
                  void playPrevious();
                } else {
                  skipRelative(-SEEK_STEP_SECONDS);
                }
              }}
              disabled={allMedia.length === 0}
            >
              <SkipBack className="h-5 w-5" />
            </Button>

            <Button
              variant="default"
              size="icon"
              className="h-12 w-12"
              onClick={() => void togglePlayback()}
              disabled={resolvedKind === "image" || !currentSrc || isResolving}
            >
              {isResolving ? (
                <Loader2 className="h-6 w-6 animate-spin" />
              ) : isPlaying ? (
                <Pause className="h-6 w-6" />
              ) : (
                <Play className="h-6 w-6" />
              )}
            </Button>

            <Button
              variant="ghost"
              size="icon"
              className="h-10 w-10"
              onClick={() => {
                if (resolvedKind === "image") {
                  void playNext();
                } else {
                  skipRelative(SEEK_STEP_SECONDS);
                }
              }}
              disabled={allMedia.length === 0}
            >
              <SkipForward className="h-5 w-5" />
            </Button>
          </div>

          {/* Playlist Nav */}
          <div className="flex items-center justify-center gap-2 mt-3">
            <Button variant="outline" size="sm" onClick={() => void playPrevious()} disabled={allMedia.length === 0}>
              Previous
            </Button>
            <Button variant="outline" size="sm" onClick={() => void playNext()} disabled={allMedia.length === 0}>
              Next
            </Button>
          </div>

          {/* Volume */}
          <div className="flex items-center gap-2 mt-4">
            <Button
              variant="ghost"
              size="icon"
              className="h-8 w-8"
              onClick={() => setIsMuted((prev) => !prev)}
              disabled={resolvedKind === "image"}
            >
              {isMuted || (volume[0] ?? 0) === 0 ? (
                <VolumeX className="h-4 w-4" />
              ) : (
                <Volume2 className="h-4 w-4" />
              )}
            </Button>
            <Slider
              value={isMuted ? [0] : volume}
              onValueChange={(value) => {
                setVolume(value);
                if ((value[0] ?? 0) > 0 && isMuted) setIsMuted(false);
                if ((value[0] ?? 0) === 0 && !isMuted) setIsMuted(true);
              }}
              max={100}
              step={1}
              className="flex-1"
              disabled={resolvedKind === "image"}
            />
          </div>
        </div>
      )}

      {/* Media Library */}
      <ScrollArea className="flex-1">
        <div className="p-2 space-y-2 min-w-0">
          <section className="rounded-lg border border-border p-2 space-y-2 min-w-0" aria-label="Live and local media">
            <div className="flex flex-wrap items-center gap-1" role="toolbar" aria-label="Media playback tools">
              <Button size="sm" variant="outline" className="h-7 px-2 gap-1 text-xs" onClick={openCamera} disabled={cameraOpen} title="Live camera"><Camera className="h-3.5 w-3.5" aria-hidden="true"/><span className="hidden sm:inline">Camera</span><span className="sr-only sm:hidden">Camera</span></Button>
              <label title="Open browser-compatible local media" className="inline-flex h-7 cursor-pointer items-center justify-center gap-1 rounded-md border border-border px-2 text-xs focus-within:ring-2 focus-within:ring-ring">
                <FolderOpen className="h-3.5 w-3.5" aria-hidden="true"/><span>Open file</span>
                <input type="file" accept="audio/*,video/*,image/jpeg,image/png,image/gif,image/webp,image/bmp,image/avif,.mkv,.avi,.flac" className="sr-only" onChange={e => { const f = e.target.files?.[0]; if (f) openLocalFile(f); e.target.value = ""; }} />
              </label>
              <Button size="sm" variant="outline" className="h-7 px-2 gap-1 text-xs" onClick={() => void startVlc({mode:"local"})} disabled={discovering} title="Open AVI, MKV or other media with the installed VLC decoder"><Film className="h-3.5 w-3.5" aria-hidden="true"/>Open with VLC</Button>
              <Button size="sm" variant="outline" className="h-7 w-7 p-0" aria-label="Stop playback" title="Stop playback" onClick={stopPlayback}><Square className="h-3.5 w-3.5" aria-hidden="true"/></Button>
              <Button size="sm" variant="outline" className="h-7 w-7 p-0" aria-label={advancedOpen ? "Hide tools" : "More tools"} title={advancedOpen ? "Hide tools" : "More tools"} aria-expanded={advancedOpen} onClick={() => setAdvancedOpen(v => !v)}><Settings2 className="h-3.5 w-3.5" aria-hidden="true"/></Button>
              <select aria-label="Media source mode" title="Media source mode" value={sourceMode === "iptv" ? (radioOnly ? "radio" : "iptv") : sourceMode} onChange={e => {
                const mode=e.target.value;
                if (mode === "directory" || mode === "music") { setSourceMode(mode); return; }
                if (localOnly || (mode !== "radio" && mode !== "iptv")) return;
                setRadioOnly(mode === "radio"); setIptvGroup("All"); setIptvUrl(""); setIptvSearch(""); setSourceMode("iptv");
                if (!iptvChannels.length && !discovering) void loadIptv();
              }} className="h-7 min-w-[7rem] flex-1 rounded-md border border-border bg-background px-2 text-xs">
                <option value="directory">Public sources</option><option value="iptv" disabled={localOnly}>Live TV / IPTV</option><option value="radio" disabled={localOnly}>AM/FM Radio</option><option value="music">Music</option>
              </select>
            </div>
            {sourceMode === "iptv" && <div className="rounded-md border border-border p-2 space-y-1.5 min-w-0" aria-label="IPTV channel directory">
              <div className="flex items-center justify-between gap-1"><h2 className="text-xs font-semibold">{radioOnly ? "Internet radio candidates" : "IPTV-org channel library"}</h2><Button size="sm" variant="ghost" disabled={localOnly || discovering} onClick={() => void loadIptv()}>{discovering ? "Loading…" : "Refresh channels"}</Button></div>
              <div className="flex flex-wrap gap-1.5">
                <select aria-label="IPTV category" value={iptvGroup} onChange={e => { setIptvGroup(e.target.value); setIptvUrl(""); }} className="min-w-0 max-w-full rounded-md border border-border bg-background p-1.5 text-xs">{iptvGroups.map(g => <option key={g}>{g}</option>)}</select>
                <input aria-label="Search IPTV channels" value={iptvSearch} onChange={e => { setIptvSearch(e.target.value); setIptvUrl(""); }} placeholder="Search channel, country code, topic…" className="min-w-[7rem] flex-1 rounded-md border border-border bg-background p-1.5 text-xs"/>
              </div>
              <div className="flex gap-1.5 items-center min-w-0">
                <select aria-label="Select IPTV channel" value={iptvSelected ? iptvUrl : ""} onChange={e => setIptvUrl(e.target.value)} className="min-w-0 flex-1 rounded-md border border-border bg-background p-2 text-xs" disabled={!iptvChannels.length || discovering}>
                  <option value="">{iptvChannels.length ? "Choose a channel…" : "No channels loaded"}</option>
                  {iptvVisible.map(c => <option key={c.url} value={c.url}>{c.name} · {c.group}</option>)}
                </select>
                <Button size="sm" disabled={!iptvSelected || localOnly || discovering} onClick={() => { if (iptvSelected) void playIptv(iptvSelected); }}>Play</Button>
              </div>
              <p className="text-[11px] text-muted-foreground">{iptvFiltered.length.toLocaleString()} matching / {iptvChannels.length.toLocaleString()} loaded{iptvFiltered.length > IPTV_VISIBLE_LIMIT ? ` · first ${IPTV_VISIBLE_LIMIT} shown; search to narrow` : ""}.</p>
              {radioOnly && <p className="text-[11px] text-muted-foreground">{iptvRadioCount} audio or radio-labelled candidates from the loaded playlist. Internet simulcasts only; not a physical AM/FM tuner. Station format and playback availability are not verified.</p>}
              <p role="status" className="text-[11px] text-muted-foreground break-words">{iptvInfo || "Load the public playlist to view its channel directory."}</p>
              <p className="text-[11px] text-muted-foreground">Source: IPTV-org community playlist. Use only streams you are authorized to view; no subscription or geographic restrictions are bypassed.</p>
            </div>}
            {sourceMode === "music" && <div className="rounded-md border border-border p-2 space-y-1.5 min-w-0" aria-label="Local music queue">
              <div className="flex flex-wrap items-center justify-between gap-1"><h2 className="text-xs font-semibold">Local music · {musicQueue.length} tracks</h2>
                <label className="inline-flex cursor-pointer items-center rounded-md border border-border px-2 py-1.5 text-xs">Choose music files<input type="file" multiple accept="audio/*,.mp3,.wav,.ogg,.m4a,.aac,.flac,.opus" className="sr-only" onChange={e => { const files = localMusicFiles(e.target.files || []); e.target.value = ""; if (!files.length) { setAuxError("No supported audio files selected."); return; } stopAux(); setMusicQueue(files); setMusicIndex(0); }} /></label>
              </div>
              <select aria-label="Music track" value={musicIndex} onChange={e => setMusicIndex(Number(e.target.value))} disabled={!musicQueue.length} className="w-full min-w-0 rounded-md border border-border bg-background p-1.5 text-xs"><option value={-1}>Choose a track…</option>{musicQueue.map((file, i) => <option key={i} value={i}>{i + 1}. {file.name}</option>)}</select>
              <div className="flex flex-wrap items-center gap-1">
                <Button size="sm" variant="outline" disabled={nextMusicIndex(musicIndex, musicQueue.length, -1, musicRepeat) < 0} onClick={() => playMusic(nextMusicIndex(musicIndex, musicQueue.length, -1, musicRepeat))}>Previous</Button>
                <Button size="sm" disabled={!musicQueue[musicIndex]} onClick={() => playMusic(musicIndex)}>Play</Button>
                <Button size="sm" variant="outline" disabled={nextMusicIndex(musicIndex, musicQueue.length, 1, musicRepeat) < 0} onClick={() => playMusic(nextMusicIndex(musicIndex, musicQueue.length, 1, musicRepeat))}>Next</Button>
                <label className="flex items-center gap-1 text-xs"><input type="checkbox" checked={musicRepeat} onChange={e => setMusicRepeat(e.target.checked)}/>Repeat queue</label>
                <Button size="sm" variant="ghost" disabled={!musicQueue.length} onClick={() => { if (musicPlaybackRef.current) stopAux(); setMusicQueue([]); setMusicIndex(-1); }}>Clear</Button>
              </div>
              <p className="text-[11px] text-muted-foreground">Up to 500 selected files, session-only. Plays the next track automatically. For unsupported codecs use Open with VLC. Internet music streams can also be entered in the URL field using Audio.</p>
            </div>}
            {sourceMode === "directory" && <div className="rounded-md border border-border p-2 space-y-1.5 min-w-0" aria-label="Public source directory">
              <div className="flex items-center justify-between gap-1"><h2 className="text-xs font-semibold">Public media & sources</h2><span className="text-[11px] text-muted-foreground">{filteredCatalog.length.toLocaleString()} / {catalog.length.toLocaleString()}</span></div>
              <div className="flex flex-wrap gap-1.5">
                <select aria-label="Source type" value={catalogScope} onChange={e => { setCatalogScope(e.target.value === "all" ? "all" : "media"); setCatalogCategory("All"); }} className="min-w-0 max-w-full rounded-md border border-border bg-background p-1.5 text-xs"><option value="media">Media candidates</option><option value="all">All sources</option></select>
                <select aria-label="Source category" value={catalogCategory} onChange={e => setCatalogCategory(e.target.value)} className="min-w-0 max-w-full rounded-md border border-border bg-background p-1.5 text-xs">{categories.map(c => <option key={c}>{c}</option>)}</select>
                <input aria-label="Search public sources" value={catalogSearch} onChange={e => setCatalogSearch(e.target.value)} placeholder="Search KTRE, NASA, camera…" className="min-w-[7rem] flex-1 rounded-md border border-border bg-background p-1.5 text-xs"/>
              </div>
              <div className="flex gap-1.5 items-center min-w-0">
                <select aria-label="Select public media source" value={selectionVisible ? String(catalogIndex) : ""} onChange={e => { setCatalogIndex(e.target.value===""?null:Number(e.target.value)); setCandidates([]); }} className="min-w-0 flex-1 rounded-md border border-border bg-background p-2 text-xs" disabled={!catalog.length || discovering}>
                  <option value="">{catalog.length ? "Choose a source to play…" : "Loading source catalog…"}</option>
                  {filteredCatalog.map(({r,index}) => <option key={index} value={index}>{r.Source} · {r.Category}</option>)}
                </select>
                <Button size="sm" variant="outline" disabled={catalogIndex === null || !selectionVisible || localOnly || discovering} onClick={() => { if (catalogIndex !== null) void resolveSource(catalogIndex); }}>{discovering ? "Finding…" : "Play"}</Button>
              </div>
              {catalogError && <p className="text-xs text-destructive">{catalogError}</p>}
              {selectedRecord && <div className="space-y-1 min-w-0">
                <p className="text-xs font-medium truncate" title={selectedRecord.Source}>{selectedRecord.Source}</p>
                <p className="text-[11px] text-muted-foreground break-words">{selectedRecord["Timing or access notes"] || selectedRecord.Coverage}</p>
                <div className="flex flex-wrap gap-1">
                  {publicHttpsUrl(selectedRecord["Web page"] || selectedRecord["Feed URL"]) && <Button size="sm" variant="ghost" onClick={() => stageChat(`Open ${publicHttpsUrl(selectedRecord["Web page"] || selectedRecord["Feed URL"])}`)}>Publisher</Button>}
                  <Button size="sm" variant="ghost" onClick={() => stageChat(["RSS", "Atom"].includes(selectedRecord["Feed format"]) ? `Latest news from ${selectedRecord.Source}` : `Research ${selectedRecord.Source} (${selectedRecord.Category}). Use relevant authoritative sources, distinguish observations and publication dates, and cite evidence.`)}>Research</Button>
                  {publicHttpsUrl(selectedRecord["Publisher reference"]) && <Button size="sm" variant="ghost" onClick={() => stageChat(`Open ${publicHttpsUrl(selectedRecord["Publisher reference"])}`)}>Access details</Button>}
                </div>
              </div>}
              {candidates.length > 1 && <select aria-label="Advertised media options" value={candidateIndex} disabled={discovering || localOnly} onChange={e => void chooseCandidate(Number(e.target.value))} className="w-full min-w-0 rounded-md border border-border bg-background p-1.5 text-xs">{candidates.map((c,i) => <option key={c.url} value={i}>{c.title || `${c.kind.toUpperCase()} option ${i+1}`} ({c.kind})</option>)}</select>}
            </div>}
            {cameraOpen && <div className="space-y-1">
              <div className="aspect-video max-h-[60vh] bg-black overflow-hidden rounded-md"><WebcamOverlay enabled visible onToggleVisible={stopAux} streamToBackend={false} layout="inline" /></div>
              <p className="text-[11px] text-muted-foreground">Local preview only. No recording or upload.</p>
            </div>}
            {!cameraOpen && !aux && <div className="aspect-video max-h-48 rounded-md bg-black/80 flex flex-col items-center justify-center text-xs text-white/70 gap-1"><Video className="h-7 w-7"/><span>{discovering ? "Discovering source…" : "Choose a source or local media"}</span></div>}
            {aux && <div className="space-y-1 min-w-0" ref={auxViewportRef}>
              <div className="text-xs break-words">{aux.title} · {aux.kind === "embed" ? "Publisher player (playback not verified)" : aux.vlc ? "VLC decoder · WebM" : aux.format === "hls" ? "HLS" : aux.remote ? "Remote media" : "Local file"}{auxPlaying && (aux.kind === "audio" || aux.kind === "video") ? " · Playing" : auxBusy ? " · Buffering" : ""}</div>
              {aux.format === "hls" && <iframe key={auxRevision} ref={hlsFrameRef} src={HLS_FRAME_PATH} title={`HLS player: ${aux.title}`} sandbox="allow-scripts" allow="autoplay; fullscreen; picture-in-picture" allowFullScreen referrerPolicy="no-referrer" className="w-full aspect-video max-h-[60vh] bg-black rounded-md" onLoad={e => void startHlsFrame(e.currentTarget)}/>}
              {aux.kind === "video" && aux.format !== "hls" && <video key={auxRevision} ref={auxVideoRef} src={aux.src} crossOrigin={aux.discovered && !aux.corsFallback ? "anonymous" : undefined} controls playsInline autoPlay muted={aux.remote} preload="metadata" className="w-full aspect-video max-h-[60vh] bg-black rounded-md" onPlaying={e => { if (e.currentTarget !== auxVideoRef.current || e.currentTarget.getAttribute("src") !== aux.src) return; if (aux.vlc && !aux.remote && /\.avi$/i.test(aux.title) && (!e.currentTarget.videoWidth || !e.currentTarget.videoHeight)) { setAuxPlaying(false); setAuxError("AVI audio is playing, but video dimensions are not available yet."); return; } setAuxBusy(false); setAuxPlaying(true); setAuxError(""); }} onResize={e => { if (e.currentTarget === auxVideoRef.current && e.currentTarget.getAttribute("src") === aux.src && aux.vlc && !aux.remote && /\.avi$/i.test(aux.title) && !e.currentTarget.paused && e.currentTarget.videoWidth > 0 && e.currentTarget.videoHeight > 0) { setAuxPlaying(true); setAuxError(""); } }} onWaiting={()=>{setAuxBusy(true);setAuxPlaying(false);}} onVolumeChange={e=>{setAuxVolume(Math.round(e.currentTarget.volume*100));setAuxMuted(e.currentTarget.muted);}} onPause={() => {setAuxPlaying(false);setAuxBusy(false);}} onEnded={() => {setAuxPlaying(false);setAuxBusy(false);}} onError={e => { if(e.currentTarget.getAttribute("src")===aux.src && !vlcPendingRef.current && (!aux.vlc || aux.src===`/api/media/vlc/stream/${vlcSessionRef.current}`)) void handleAuxVideoError(); }} />}
              {aux.vlc && <div className="flex flex-wrap items-center gap-2 rounded border border-border p-1.5 text-xs">
                <span className="text-muted-foreground">{vlcDetails?.session_id===vlcSessionRef.current && vlcDetails?.decode_mode==="software_retry" ? "Software decode retry" : "Automatic GPU decode preference"} · GPU use not measured</span>
                {vlcDetails?.session_id===vlcSessionRef.current && vlcDetails?.avi_video_state==="declared" && <span className="text-muted-foreground">AVI video track declared; rendering not verified by bridge.</span>}
                {vlcDetails?.session_id===vlcSessionRef.current && <label className="flex min-w-0 flex-1 items-center gap-1"><span>Audio</span><select aria-label="VLC audio track" className="min-w-0 flex-1 rounded border border-border bg-background px-1 py-1" value={vlcDetails?.audio_choice||"default"} disabled={discovering || vlcAudioTracks(vlcDetails?.audio_tracks).length===0} onChange={e=>void switchVlcAudio(e.target.value)}><option value="default">Automatic / default</option>{vlcAudioTracks(vlcDetails?.audio_tracks).map(track=><option key={track.key} value={track.key}>{track.label}</option>)}</select></label>}
                {vlcDetails?.session_id===vlcSessionRef.current && vlcAudioTracks(vlcDetails?.audio_tracks).length===0 && <span className="text-muted-foreground">Alternate tracks not discovered.</span>}
                <span className="w-full text-[10px] text-muted-foreground">Switching restarts playback; IPTV language is a preference. WebM output remains stereo.</span>
              </div>}
              {aux.kind === "audio" && <audio key={auxRevision} ref={auxAudioRef} src={aux.src} crossOrigin={aux.discovered && !aux.corsFallback ? "anonymous" : undefined} controls autoPlay preload="metadata" className="w-full" onPlaying={() => { setAuxBusy(false);setAuxPlaying(true); setAuxError(""); }} onWaiting={()=>{setAuxBusy(true);setAuxPlaying(false);}} onVolumeChange={e=>{setAuxVolume(Math.round(e.currentTarget.volume*100));setAuxMuted(e.currentTarget.muted);}} onPause={() => {setAuxPlaying(false);setAuxBusy(false);}} onEnded={e => finishMusic(e.currentTarget)} onError={e => { if (e.currentTarget !== auxAudioRef.current || e.currentTarget.getAttribute("src") !== aux.src) return; setAuxPlaying(false);setAuxBusy(false);if(aux.discovered&&!aux.corsFallback){const element=e.currentTarget;void retryNativeCors().then(retried=>{if(!retried&&element===auxAudioRef.current)setAuxError("Audio playback failed; codec or provider access may be unsupported.");});return;} musicPlaybackRef.current = null; setAuxError("Audio playback failed; codec or provider access may be unsupported. For local files, use Open with VLC."); }} />}
              {aux.kind==="embed"&&publisherEmbedUrl(aux.src)&&<PublisherViewport url={publisherEmbedUrl(aux.src)!} title={aux.title} revision={auxRevision} onLoad={()=>setPublisherLoaded(true)} onError={()=>{setPublisherLoaded(false);setAuxError("Publisher frame could not load. Retry or open the publisher.");}}/>}
              {(aux.kind==="audio"||aux.kind==="video")&&<div className="flex flex-wrap items-center gap-2 rounded-md border border-border bg-card p-2" role="toolbar" aria-label="Active media controls">
                {(activeMusicIndex>=0||activeIptvIndex>=0)&&<Button size="icon" variant="ghost" aria-label="Previous track or channel" disabled={activePrevious<0||discovering} onClick={()=>playAdjacent(activePrevious)}><SkipBack className="h-4 w-4"/></Button>}
                <Button size="icon" variant="outline" aria-label={auxPlaying?"Pause playback":"Play media"} title={auxPlaying?"Pause":"Play"} onClick={()=>controlAux(auxPlaying?"pause":"play")}>{auxPlaying?<Pause className="h-4 w-4"/>:<Play className="h-4 w-4"/>}</Button>
                {(activeMusicIndex>=0||activeIptvIndex>=0)&&<Button size="icon" variant="ghost" aria-label="Next track or channel" disabled={activeNext<0||discovering} onClick={()=>playAdjacent(activeNext)}><SkipForward className="h-4 w-4"/></Button>}
                <Button size="icon" variant="outline" aria-label="Stop active media" title="Stop" onClick={stopPlayback}><Square className="h-4 w-4"/></Button>
                <Button size="icon" variant="ghost" aria-label={auxMuted?"Unmute media":"Mute media"} onClick={()=>controlAux("mute",!auxMuted)}>{auxMuted?<VolumeX className="h-4 w-4"/>:<Volume2 className="h-4 w-4"/>}</Button>
                <Slider aria-label="Active media volume" value={[auxMuted?0:auxVolume]} max={100} step={1} onValueChange={v=>{controlAux("volume",(v[0]??0)/100);controlAux("mute",(v[0]??0)===0);}} className="min-w-[4rem] flex-1"/>
                <Button size="sm" variant="outline" onClick={()=>void retryAux()} disabled={discovering}>Retry</Button>
                {aux.kind==="video"&&<Button size="sm" variant="outline" onClick={()=>void fullscreenAux()}>Fullscreen</Button>}
              </div>}
              {aux.kind==="embed"&&<div className="flex flex-wrap items-center gap-2 text-xs">
                <p className="w-full text-muted-foreground">{publisherLoaded?"Publisher frame loaded. Playback itself is not verified; use the controls inside the official player.":"Loading publisher frame…"} If the publisher blocks embedding, open its page instead.</p>
                <Button size="sm" variant="outline" onClick={()=>void retryAux()}>Reload player</Button>
                <Button size="sm" variant="outline" onClick={stopPlayback}>Stop</Button>
                {publisherPageUrl(aux.src)&&<Button size="sm" variant="outline" onClick={()=>{const url=publisherPageUrl(aux.src);if(url&&browserNetworkAllowed(localOnlyRef.current))stageChat(`Open ${url}`);}}>Open publisher</Button>}
              </div>}
              {aux.kind === "image" && <><img key={auxRevision} src={aux.src} alt={aux.title} referrerPolicy="no-referrer" className="w-full max-h-[60vh] object-contain bg-black rounded-md" onError={() => setAuxError("Image source could not be loaded.")} />{aux.remote && <Button variant="ghost" size="sm" onClick={() => { if (selectedRecord && catalogIndex !== null && candidates.length) void resolveSource(catalogIndex); else void openRemote(aux.src, "image", aux.title); }}>Reload image</Button>}<p className="text-[11px] text-muted-foreground">Still image or animation; not verified live video.</p></>}
            </div>}
            {auxError && <p role="status" className="text-xs text-muted-foreground break-words">{auxError}</p>}
            <div className="rounded-md border border-border p-2 space-y-1.5">
              <label className="text-xs font-medium" htmlFor="sm-media-url">YouTube / HTTPS media URL</label>
              <input id="sm-media-url" type="url" value={remoteUrl} onChange={e => setRemoteUrl(e.target.value)} placeholder="Paste YouTube or media URL" onKeyDown={e => { if (e.key === "Enter" && !localOnly && !discovering && remoteUrl.trim()) { e.preventDefault(); if (remoteUrl.trim() === IPTV_MASTER) { setRadioOnly(false); void loadIptv(); } else void openRemote(remoteUrl, remoteKind, "Direct media source"); } }} maxLength={2048} className="block w-full rounded-md border border-border bg-background p-2 text-xs" />
              <div className="flex flex-wrap items-center gap-1.5">
                <select aria-label="Media format" value={remoteKind} onChange={e => setRemoteKind(e.target.value as DirectMediaKind)} className="rounded-md border border-border bg-background p-1.5 text-xs"><option value="video">Video / HLS / YouTube</option><option value="audio">Audio</option><option value="image">Image / radar</option></select>
                <Button size="sm" onClick={() => { if (remoteUrl.trim() === IPTV_MASTER) { setRadioOnly(false); void loadIptv(); } else void openRemote(remoteUrl, remoteKind, "Direct media source"); }} disabled={localOnly || !remoteUrl.trim() || discovering}>Play URL</Button>
              </div>
            </div>
            <details className="rounded-md border border-border p-2 space-y-1" open={relatedOpen} onToggle={e=>setRelatedOpen(e.currentTarget.open)}>
              <summary className="text-xs font-medium cursor-pointer">Related educational videos</summary>
              <div className="flex gap-1"><input aria-label="Video topic" value={videoTopic} onChange={e=>setVideoTopic(e.target.value)} maxLength={240} className="min-w-0 flex-1 rounded border border-border bg-background p-1 text-xs" placeholder="Public subject or company"/><Button size="sm" disabled={localOnly||!videoTopic.trim()} onClick={()=>void searchRelated(videoTopic)}>Find</Button><Button size="sm" variant="outline" disabled={localOnly||!videoTopic.trim()} onClick={()=>void searchRelated(videoTopic,true)}>Let Sarah choose</Button></div>
              <p className="text-[11px] text-muted-foreground">{relatedStatus} Search is a separate user-requested web operation. Do not submit private material.</p>
              {relatedVideos.map(v=><div key={v.url} className="flex gap-1 items-center"><span className="min-w-0 flex-1 text-xs break-words">{v.title}</span><Button size="sm" disabled={localOnly} onClick={()=>{setRemoteUrl(v.url);void openRemote(v.url,"video",v.title);}}>Play</Button></div>)}
              {/\b(?:stocks?|shares?|market|finance|financial|business|nasdaq|nyse|bitcoin|crypto|msft|nvda)\b/i.test(videoTopic)&&<div className="border-t border-border pt-1 space-y-1"><p className="text-xs text-muted-foreground">Business TV candidates are commentary, not verified stock quotations or confirmed live coverage.</p><Button size="sm" variant="outline" disabled={localOnly||discovering} onClick={()=>{setRadioOnly(false);void loadIptv();}}>Load business-news channels</Button>{businessMediaCandidates(iptvChannels).map(row=><div key={row.index} className="flex items-center gap-1"><span className="flex-1 min-w-0 text-xs break-words">{row.name}</span><Button size="sm" disabled={localOnly||discovering} onClick={()=>void playIptv(row)}>Play</Button></div>)}</div>}
            </details>
            <div className="rounded-md border border-border p-2 space-y-1">
              <button type="button" className="text-xs font-medium" aria-expanded={studyOpen} onClick={()=>setStudyOpen(v=>!v)}>Cognitive study {study?.state?` · ${study.state}`:" · preview"}</button>
              {studyOpen&&<div className="space-y-1 text-xs">
                <p>Authorized SRT/WebVTT up to 64 KiB, submitted in bounded sections. Study continues if this panel closes (maximum 30 minutes). Selected evidence may be saved explicitly; no automatic factual memory, training or World changes.</p>
                <input aria-label="Source title or URL" placeholder="Source title or authorized video URL" value={studySource} maxLength={240} onChange={e=>setStudySource(e.target.value)} className="w-full rounded border border-border bg-background p-1"/>
                <select aria-label="Study category" value={studyCategory} onChange={e=>setStudyCategory(e.target.value)} className="w-full rounded border border-border bg-background p-1">{["education","documentary","science","engineering","history","art","music_theory","business","nature","news"].map(c=><option key={c}>{c}</option>)}</select>
                <label className="flex gap-1"><input type="checkbox" checked={studyRights} onChange={e=>setStudyRights(e.target.checked)}/>I have permission to process these captions.</label>
                <label className="flex gap-1"><input type="checkbox" checked={studyAuthentic} onChange={e=>setStudyAuthentic(e.target.checked)}/>I reviewed the source: human-made real-world education; no fiction, ads or AI-generated material.</label>
                <input aria-label="Caption file" type="file" accept=".srt,.vtt" className="w-full text-xs" onChange={e=>{const f=e.target.files?.[0];setCaptionFile(f&&/\.(srt|vtt)$/i.test(f.name)&&f.size<=65536?f:null);setStudyError(f&&(!/\.(srt|vtt)$/i.test(f.name)||f.size>65536)?"Select an authorized SRT/VTT file no larger than 64 KiB.":"");e.target.value="";}}/>
                <div>{captionFile?.name}</div>
                <div className="flex flex-wrap gap-1"><Button size="sm" disabled={!captionFile||!studyRights||!studyAuthentic||!studySource.trim()||studyBusy||!!studyId} onClick={()=>void startStudy()}>Study</Button>{studyId&&<><Button size="sm" variant="outline" disabled={studyBusy} onClick={()=>void studyAction(study?.paused?"resume":"pause")}>{study?.paused?"Resume":"Pause"}</Button><Button size="sm" variant="outline" disabled={studyBusy} onClick={()=>{setRetainConsent(false);void studyAction("clear");}}>Clear session</Button></>}</div>
                <div role="status">{study?.state} {study?.processed??0}/{study?.total??0} cues {study?.reason||""} {studyError}</div>
                {studyId&&<label className="flex gap-1 items-start"><input type="checkbox" checked={retainConsent} onChange={e=>setRetainConsent(e.target.checked)}/>I authorize saving one selected evidence card in the local Synapes archive and its governance audit. Captions: keywords, provenance, exact equations only. Teaching: up to 512 UTF-8 bytes of my note. Do not include private information.</label>}
                {retentionMessage&&<div role="status" className="break-words">{retentionMessage}</div>}

                <div className="space-y-1 border-t border-border pt-1"><label className="font-medium" htmlFor="sm-study-teaching">Teach Sarah — explicit user note</label><textarea id="sm-study-teaching" value={teachingNote} onChange={e=>setTeachingNote(e.target.value)} maxLength={2048} rows={3} placeholder="Enter a correction, explanation or concept for review" className="w-full rounded border border-border bg-background p-1"/><label className="flex gap-1"><input type="checkbox" checked={teachingConsent} onChange={e=>setTeachingConsent(e.target.checked)}/>I authorize review of this note; it is not a verified fact.</label><Button size="sm" disabled={studyBusy||!teachingConsent||!teachingNote.trim()} onClick={()=>void teachStudy()}>Teach / pause background</Button>{study?.teaching?.map((t,i)=><div key={t.sha256} className="break-words text-muted-foreground">User assertion (unverified): {t.excerpt}<div><Button size="sm" variant="outline" disabled={!retainConsent||studyBusy||new TextEncoder().encode(t.excerpt).length>512} onClick={()=>void retainStudyItem("teaching",i)}>Retain selected note</Button></div></div>)}</div>
                {study?.review?.ok&&<div className="rounded border border-border p-2 break-words"><div className="font-medium">Cross-caption review (not independent source verification)</div><div>Relationships: {study.review.relationship_keys??0} · repeated excerpts: {study.review.duplicate_excerpts??0} · exact equations: {study.review.arithmetic?.verified??0} verified, {study.review.arithmetic?.contradicted??0} contradicted</div>{study.review.conflicts?.map((c,i)=><div key={i}>Potential contradiction in observations {c.first_index+1} and {c.second_index+1}: {c.subject} {c.predicate} {c.object}</div>)}<div className="text-muted-foreground">Source authenticity and factual authority remain unverified.</div></div>}
                {!!study?.observations?.length&&<div className="flex gap-1 items-center"><Button size="sm" variant="outline" disabled={reviewPage===0} onClick={()=>setReviewPage(p=>Math.max(0,p-1))}>Previous</Button><span>{reviewPage+1}/{Math.ceil(study.observations.length/12)} review pages</span><Button size="sm" variant="outline" disabled={(reviewPage+1)*12>=study.observations.length} onClick={()=>setReviewPage(p=>p+1)}>Next</Button></div>}
                {study?.observations?.slice(reviewPage*12,reviewPage*12+12).map((o,i)=><div key={i} className="border-t border-border pt-1 break-words">{o.start_s}s–{o.end_s}s · {o.excerpt}<div className="text-muted-foreground">{o.verification?.status??"unverified"} · {o.temporal??"undetermined"} · {o.keywords?.join(", ")}</div>{o.semantic?.ok&&<div className="text-muted-foreground">Semantic review only: {o.semantic.domain} · {o.semantic.relation?`${o.semantic.relation.subject} ${o.semantic.relation.predicate} ${o.semantic.relation.object}`:o.semantic.subject}{o.semantic.ambiguous?" · ambiguity detected":""}{o.semantic.instruction_like?" · instruction-like, not executable":""}{o.semantic.relations?.map((r,j)=><div key={j}>{r.subject} {r.predicate} {r.negated?"not ":""}{r.object}{r.conditional?" (conditional)":""}{r.ambiguous?" (ambiguous)":""}</div>)}{o.semantic.procedure?.map(p=><div key={p.sequence}>Described step {p.sequence}: {p.text}</div>)}{!!o.semantic.conditions?.length&&<div>Conditions: {o.semantic.conditions.join("; ")}</div>}{!!o.semantic.temporal_claims?.length&&<div>Time-dependent: {o.semantic.temporal_claims.join("; ")}</div>}</div>}{!!o.keywords?.length&&<Button size="sm" variant="ghost" onClick={()=>stageChat("Research and explain these topic keywords with independent sources; identify unresolved claims: "+o.keywords!.join(", "))}>Review topic in chat</Button>}<Button size="sm" variant="outline" disabled={!retainConsent||studyBusy||study?.state!=="review_ready"} onClick={()=>void retainStudyItem("caption",reviewPage*12+i)}>Retain selected evidence</Button></div>)}
                <div className="border-t border-border pt-1 space-y-1">
                  <button type="button" className="font-medium" aria-expanded={archiveOpen} onClick={()=>setArchiveOpen(v=>!v)}>Retained study evidence</button>
                  {archiveOpen&&<div className="space-y-1"><p className="text-muted-foreground">Local evidence archive, maximum 512 records. Only exact isolated equations may be verified; source authenticity and all other claims remain unverified. Clearing a study session does not erase retained records.</p>
                    <div className="flex flex-wrap gap-1 items-center"><Button size="sm" variant="outline" disabled={studyBusy} onClick={()=>void loadStudyArchive(0)}>Load archive</Button>{archiveRows!==null&&<><Button size="sm" variant="outline" disabled={studyBusy||archiveOffset===0} onClick={()=>void loadStudyArchive(Math.max(0,archiveOffset-20))}>Previous</Button><Button size="sm" variant="outline" disabled={studyBusy||!archiveMore} onClick={()=>void loadStudyArchive(archiveOffset+20)}>Next</Button><span>Page {Math.floor(archiveOffset/20)+1}</span></>}</div>
                    {archiveError&&<div role="alert">{archiveError}</div>}{archiveRows?.length===0&&<div>No retained evidence on this page.</div>}
                    {archiveRows?.map(row=><div key={row.sha256} className="border-t border-border pt-1 break-words"><span className="font-medium">{row.verified?"Exact arithmetic verified":"Review only"}</span> · {row.category} · {row.verification}<div>{row.equation||row.note||row.keywords.join(", ")}</div><div className="text-muted-foreground">Source {row.source_sha256.slice(0,12)}… · {row.kind==="caption"?`${row.start_s}s–${row.end_s}s` : "User note"} · {row.created_at}</div><div className="text-muted-foreground">Evidence {row.sha256.slice(0,12)}…</div><Button size="sm" variant="outline" disabled={studyBusy} onClick={()=>void manageStudyKnowledge("knowledge_status",row.sha256)}>Manage knowledge</Button></div>)}
                    {knowledgeDigest&&<div className="border-t border-border pt-2 space-y-1"><div className="font-medium">Selected knowledge {knowledgeDigest.slice(0,12)}…</div>
                    {knowledgeState?.ok&&!knowledgeState.missing&&<><div>{knowledgeState.promoted?"Promoted for exact arithmetic application":knowledgeState.eligible?"Eligible for narrow arithmetic promotion":"Review evidence only; no verified promotion"}</div><label className="flex items-start gap-1"><input type="checkbox" checked={knowledgeConsent} onChange={e=>setKnowledgeConsent(e.target.checked)}/>Authorize one selected operation. Revoke and Delete require separate local Windows confirmation. Revoke withdraws application knowledge but preserves evidence; Delete removes both. Prior audit receipts and backups remain.</label><div className="flex flex-wrap gap-1"><Button size="sm" variant="outline" disabled={studyBusy||!knowledgeConsent||!knowledgeState.eligible||knowledgeState.promoted} onClick={()=>void manageStudyKnowledge("knowledge_promote",knowledgeDigest)}>Promote verified arithmetic</Button><Button size="sm" variant="outline" disabled={studyBusy||!knowledgeConsent||!knowledgeState.promoted||!knowledgeState.record?.proof?.rectangle_ratio} onClick={()=>void manageStudyKnowledge("knowledge_experiment",knowledgeDigest)}>Run World scene experiment</Button><Button size="sm" variant="outline" disabled={studyBusy||!knowledgeConsent||!knowledgeState.promoted} onClick={()=>void manageStudyKnowledge("knowledge_revoke",knowledgeDigest)}>Revoke application knowledge</Button><Button size="sm" variant="outline" disabled={studyBusy||!knowledgeConsent} onClick={()=>void manageStudyKnowledge("knowledge_delete",knowledgeDigest)}>Delete selected evidence</Button></div></>}
                    {knowledgeMessage&&<p role="status" className="break-words">{knowledgeMessage}</p>}
                    {knowledgeExperiment?.selected&&<div className="rounded border border-border p-2 space-y-1"><div className="font-medium">Creative Studios / World construction preview</div><div className="text-muted-foreground">Simulation only; not physical construction, live World placement or real-world evidence.</div><svg viewBox="0 0 200 160" className="w-full max-h-44" role="img" aria-label="Proportional virtual plot and selected design"><rect x="20" y="10" width="160" height="140" fill="none" stroke="currentColor" opacity=".4" strokeDasharray="4 3"/><rect x={100-knowledgeExperiment.selected.design.width*55} y={80-knowledgeExperiment.selected.design.depth*55} width={knowledgeExperiment.selected.design.width*110} height={knowledgeExperiment.selected.design.depth*110} fill="#258bbd" opacity=".65" stroke="currentColor"/><text x="100" y="85" textAnchor="middle" fill="currentColor" fontSize="11">Virtual footprint</text></svg>{knowledgeExperiment.trials?.map(t=><div key={t.agent}>{t.agent} · scale {t.scale} · virtual area {t.area.toFixed(3)}</div>)}<div>Selected: {knowledgeExperiment.selected.agent}</div>{knowledgeExperiment.artifact?.ok&&knowledgeExperiment.artifact.format==="obj"&&knowledgeExperiment.artifact_measurement?.ok&&<div><div>Verified virtual mesh: {knowledgeExperiment.artifact_measurement.vertices} vertices, {knowledgeExperiment.artifact_measurement.faces} faces</div><a className="underline" download="SarahMemory-virtual-scene.obj" href={"data:text/plain;charset=utf-8,"+encodeURIComponent(knowledgeExperiment.artifact.content)}>Download original OBJ mesh</a></div>}</div>}
                    </div>}
                  </div>}
                </div>
              </div>}
              <label className="flex gap-1 text-xs"><input type="checkbox" checked={musicMotion} onChange={e=>setMusicMotion(e.target.checked)}/>Avatar music motion (measured tempo when playback audio is accessible)</label>
              {musicMotion&&<p role="status" className="text-[11px] text-muted-foreground">{rhythmStatus}</p>}
            </div>


            {advancedOpen && <div className="rounded-md border border-border p-2 space-y-2">
              <div className="flex flex-wrap gap-1.5">
                <Button size="sm" variant="outline" onClick={() => void detectVlc()}>Detect VLC</Button>
                <Button size="sm" variant="outline" onClick={() => stageChat("Open VLC media player")}>Request VLC in chat</Button>
                <Button size="sm" variant="outline" onClick={() => void exportVlcPlaylist()} disabled={localOnly || !aux?.remote || aux.kind === "embed" || aux.kind === "image"}>Export VLC playlist</Button>
              </div>
              <p className="text-xs text-muted-foreground" role="status">VLC: {vlcStatus}</p>
              {selectedRecord && publicHttpsUrl(selectedRecord["Feed URL"]) && <Button size="sm" variant="ghost" onClick={async () => { try { await navigator.clipboard.writeText(selectedRecord["Feed URL"]); setAuxError("Source URL copied."); } catch { setAuxError("Clipboard unavailable."); } }}>Copy feed URL</Button>}
              <p className="text-[11px] text-muted-foreground">VLC decodes selected local files and supported clear IPTV HLS inside SarahMemory. Stream-mode playback is forward-only; publisher, codec and access restrictions still apply.</p>
            </div>}
          </section>
          <p className="text-xs text-muted-foreground mb-3">Creative library ({allMedia.length} items)</p>

          {allMedia.length === 0 ? (
            <div className="text-center py-4">
              <Music className="h-12 w-12 mx-auto text-muted-foreground/50 mb-3" />
              <p className="text-sm text-muted-foreground">No media in session</p>
              <p className="text-xs text-muted-foreground/70 mt-1">
                Generate content in Studios to see it here
              </p>
            </div>
          ) : (
            <div className="space-y-2">
              {allMedia.map((item) => {
                const Icon = getMediaIcon(item.type);
                const isActive = currentItem?.id === item.id;

                return (
                  <button
                    key={item.id}
                    onClick={() => void handlePlayItem(item)}
                    className={cn(
                      "w-full text-left p-3 rounded-xl flex items-center gap-3 transition-all",
                      "bg-card border border-border hover:bg-card/80",
                      isActive && "border-primary/50 bg-primary/5"
                    )}
                  >
                    <div
                      className={cn(
                        "w-10 h-10 rounded-lg flex items-center justify-center shrink-0 overflow-hidden",
                        isActive ? "bg-primary/20" : "bg-muted"
                      )}
                    >
                      {getBestPreview(item) && getMediaKind(item) === "image" ? (
                        <img
                          src={getBestPreview(item) as string}
                          alt={(item as any)?.prompt || "Preview"}
                          className="w-full h-full object-cover"
                        />
                      ) : (
                        <Icon
                          className={cn(
                            "h-5 w-5",
                            isActive ? "text-primary" : "text-muted-foreground"
                          )}
                        />
                      )}
                    </div>

                    <div className="flex-1 min-w-0">
                      <p className="text-sm truncate">
                        {(item as any)?.prompt || (item as any)?.title || "Untitled media"}
                      </p>
                      <p className="text-xs text-muted-foreground capitalize">
                        {item.type} • {safeDate((item as any)?.createdAt).toLocaleTimeString()}
                      </p>
                    </div>

                    {isActive && isPlaying && resolvedKind !== "image" && (
                      <div className="flex gap-0.5">
                        <div className="w-0.5 h-3 bg-primary animate-pulse" />
                        <div className="w-0.5 h-4 bg-primary animate-pulse delay-75" />
                        <div className="w-0.5 h-2 bg-primary animate-pulse delay-150" />
                      </div>
                    )}
                  </button>
                );
              })}
            </div>
          )}
        </div>
      </ScrollArea>
    </div>
  );
}