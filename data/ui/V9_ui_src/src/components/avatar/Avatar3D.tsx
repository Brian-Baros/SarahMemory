import React, { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { OrbitControls, Float, Sparkles, Ring, Torus, Sphere, useGLTF, Html, ContactShadows } from "@react-three/drei";
import * as THREE from "three";
import { AvatarWorld, type WorldLiveStats } from "./AvatarWorld";
import {getWorldCurriculumSnapshot,setWorldCurriculumLease,clearWorldCurriculumLease,applyWorldCurriculumDesign,type WorldCurriculumLesson,getPathfinderObservation, assessMaintenanceWitness} from "@/lib/themeScenes";
import { filterWorldInspection, worldInspectionCatalog, worldInspectionKey, WORLD_INSPECTION_SOURCES, type WorldInspection } from "@/lib/avatarEmbodiment";
import { WorldComputer } from "./WorldComputer";
import { publishWorldView, worldAudioCommand } from "@/lib/worldAudio";
import { WorldMusicControls } from "@/components/panels/audio-mixer/AudioMixerPanel";
import { resolveThemeScene } from "@/lib/themeScenes";
import { SOCIETY_RULES, SOCIETY_AUDIT_LABELS, SOCIETY_EVENT_NAMES, societyIdentityName } from "@/lib/worldSociety";
import { WORLD_SOCIAL_TOPICS, WORLD_PRIMARY_SLOT, getThemeCheckpointStatus, WORLD_RETIREMENT_REASON, WORLD_RETIREMENT_LIMIT, CIVILIZATION_ROLES } from "@/lib/themeScenes";
import { worldDpr, ResolutionGovernor, readWorldHardware, isLocalWorldHardwareOrigin, readWorldGraphics, worldSafeResourcePolicy, WorldCapacityMonitor, type WorldCapacityAssessment, type WorldPopulationWitness, type WorldGraphicsInfo, type WorldHardware, type WorldResolutionMode, type WorldClientGraphics, worldStereoGeometry, worldStereoProjectionShift, worldStereoTargetSize, worldStereoPatternIndex, worldStereoLensVerdict, type WorldStereoPattern, type WorldStereoLensChoice } from "@/lib/worldResolution";
import { apiFetch, getApiBase } from "@/lib/config";
import { FrameMetricsWindow, type FrameMetrics } from "@/lib/worldFrameMetrics";
import { resolveWorldPause,worldViewDirection,worldObservationChannel,worldVisionHeading,readWorldVisionScan,type WorldVisionCapture,type WorldVisionScan } from "@/lib/worldFixedStep";
import { useWindowStore } from "@/stores/useWindowStore";
import riderPose from "@/assets/sarah-r35-riding.json";
import {WORLD_ZONES} from "@/lib/avatarEmbodiment";
import {sampleZoneWeather} from "@/lib/worldClimate";
import { WORLD_HUMAN_HEIGHT, avatarPortraitFrame, designTextiles, makeTextilePixels, makeAvatarAppearancePixels, makeWardrobeGlowPixels, compareSelfFrames, visualBlink, BODY_MOTION_CLIPS, REGION_SITES, REGIONAL_FACILITIES, WORLD_WORK_LABELS, type GridCell, type AvatarSelfStudio, type TextileDesign, readWorldDevelopment, localWorldPolicy, } from "@/lib/avatarEmbodiment";
import * as SkeletonUtils from "three/examples/jsm/utils/SkeletonUtils.js";
import { useSarahStore, AvatarPose, getMediaMusicRhythm } from "@/stores/useSarahStore";
import { chatApi, type AvatarSpeechCue } from "@/lib/api";
import sarahGoldIdle from "@/assets/sarah-goldstandard-idle.png";
import sarahGoldFocused from "@/assets/sarah-goldstandard-focused.png";
import sarahGoldListening from "@/assets/sarah-goldstandard-listening.png";
import sarahGoldHappy from "@/assets/sarah-goldstandard-happy.png";

/**
 * AvatarSpec:
 * v9.0.9 production-mesh viewport note:
 * - AvatarPanel now treats the GLB/GLTF lane as the primary 3D runtime whenever a model URL exists.
 * - GoldStandard images remain visual references and emergency fallback cards only.
 * - The panel must display the real skinned/production mesh, with orbit/zoom available for inspection.
 * v9.0.7 shader-bound suit visual note:
 * - Embedded clips drive compatible skinned rigs; bounded CORE offsets supplement the mixer.
 * - T-pose is not the normal idle state.
 * - This is the “contract” the backend can evolve without breaking the UI.
 * - Start simple: modelUrl + backgroundUrl + pose + expression + speaking/listening.
 * - Later: add blendshapes, motion files, rigs, IK targets, etc.
 */
export type AvatarRenderMode = "procedural_holo" | "gltf_model" | "video_sprite" | "gold_standard_avatar";

export type EmbodimentPacket = {
  ok: boolean; schema: string; execution_authority: false;
  parameters: Record<string, number>;
  attention?: {status: string; execution_authority: false; frame_id?: string};
  thermal?: {status: string; temperature_c?: number; visual_cue?: string; source?: string; execution_authority: false};
  mimic?: {status: string; posture?: string; execution_authority: false};
  motion?: {schema: string; id: number; name: string; context: string; elapsed: number; duration: number;
    strength: number; blink_in?: number; clip_hint?: string; joints: Record<string, number[]>; execution_authority: false};
};

export type AvatarSpec = {
  embodiment?: EmbodimentPacket | null;
  // Session-local presentation only. No agent or hardware authority.
  localAtlasUrl?: string;
  guestModelUrl?: string;
  guestLabel?: string;
  settlementWorld?: boolean;
  worldDevelopment?: unknown;
  quarantineProxyCount?: number;
  renderMode?: AvatarRenderMode;

  // 3D / media assets (generated by CanvasStudio / VideoEditorCore)
  modelUrl?: string; // GLB/GLTF file URL
  qualityVariants?: Partial<Record<"low" | "high", {modelFile: string; modelUrl: string}>>;
  videoUrl?: string; // MP4/WebM for sprite mode (or for “hologram footage”)
  backgroundUrl?: string; // image/video background override
  backgroundType?: "none" | "image" | "video";

  // gold-standard AvatarPanel visual surface
  goldStandardUrl?: string;
  goldStandardIdleUrl?: string;
  goldStandardFocusedUrl?: string;
  goldStandardListeningUrl?: string;
  goldStandardHappyUrl?: string;
  goldStandardScale?: number;
  goldStandardYOffset?: number;
  goldStandardPanelBottomPx?: number;
  goldStandardPanelHeightPct?: number;
  meshFallbackUrl?: string;
  runtimeVisualPriority?: "gold_standard" | "gltf_model" | "auto" | string;
  forceMeshRuntime?: boolean;
  goldReferenceOnly?: boolean;
  authoringPolyTarget?: number;
  runtimeLod?: "preview" | "runtime" | "showcase" | "cinematic_2m" | "goldstandard_entity" | string;
  productionAssetContract?: string;
  blueprintConstructReady?: boolean;
  visualEffectsMode?: "off" | "secondary" | "full" | string;

  // behavior
  pose?: AvatarPose;
  gesture?: "none" | "wave" | "point" | "nod" | "shake" | "walk" | "turn_left" | "turn_right";
  lookAt?: { x: number; y: number; z: number }; // optional target in scene space

  currentAction?: string; // existing backend avatar state
  // facial / expression
  expression?: string;
  speaking?: boolean;
  listening?: boolean;
  thinking?: boolean;

  // humanoid visual body profile: software anatomy/rig targets only
  bodyProfile?: {
    profile_name?: string;
    height_m?: number;
    weight_kg_visual_target?: number;
    head_height_ratio?: number;
    shoulder_width_ratio?: number;
    hip_width_ratio?: number;
    leg_length_ratio?: number;
    arm_span_ratio?: number;
    center_of_mass_y_ratio?: number;
    rig_units?: string;
    biological_plausibility?: string;
    robot_mapping_status?: string;
  };
  loaderState?: string;
  quality?: "preview" | "balanced" | "high" | "ultra" | "cinematic_2m" | "goldstandard_entity" | string;
  fpsCap?: number;
  lightingProfile?: "balanced" | "high_end" | string;
  shadowQuality?: "off" | "medium" | "high" | string;
  stageOffsetY?: number;
  avatarOffsetY?: number;
  useRuntimeStage?: boolean;
  worldHeight?: number;
  materialMode?: "balanced" | "high_end" | string;

  // lip sync
  speechCues?: AvatarSpeechCue[];
  speechStartTime?: number | null;
};

interface Avatar3DProps {
  speaking?: boolean;
  listening?: boolean;
  expression?: string;

  /**
   * Optional spec coming from backend:
   * - If omitted, we fall back to procedural hologram.
   */
  spec?: AvatarSpec;
  selfStudio?: AvatarSelfStudio;
  clientGraphics?: WorldClientGraphics;
  onGraphicsLost?: () => void;
  onUse2D?: () => void;
}

/* -----------------------------
   Holographic palette
------------------------------ */
const HOLO_PRIMARY = "#00d4ff";
const HOLO_SECONDARY = "#00ffcc";
const HOLO_DARK = "#0a1520";
const HOLO_MID = "#102030";
const HOLO_ACCENT = "#00b8d4";
const HOLO_GLOW = "#40e0d0";

function isCinematicQuality(value?: string) {
  const q = String(value || "").toLowerCase();
  return q === "cinematic_2m" || q === "goldstandard_entity" || q === "ultra" || q === "production" || q === "goldstandard";
}

function isHighOrBetterQuality(value?: string) {
  const q = String(value || "").toLowerCase();
  return isCinematicQuality(q) || q === "high";
}

function qualityDpr(value?: string): [number, number] {
  if (String(value || "").toLowerCase() === "goldstandard_entity") return [3.0, 4.0];
  if (isCinematicQuality(value)) return [2.5, 4.0];
  if (String(value || "").toLowerCase() === "high") return [2.0, 3.0];
  if (String(value || "").toLowerCase() === "preview") return [1.0, 1.35];
  return [1.2, 1.9];
}

function qualityShadowSize(value?: string) {
  if (String(value || "").toLowerCase() === "goldstandard_entity") return 8192;
  if (isCinematicQuality(value)) return 8192;
  if (String(value || "").toLowerCase() === "high") return 4096;
  return 1536;
}

function qualityToneExposure(value?: string) {
  if (String(value || "").toLowerCase() === "goldstandard_entity") return 1.62;
  if (isCinematicQuality(value)) return 1.56;
  if (String(value || "").toLowerCase() === "high") return 1.36;
  return 1.24;
}

/* -----------------------------
   Small utilities
------------------------------ */
function clamp01(v: number) {
  return Math.max(0, Math.min(1, v));
}

function easeInOut(t: number) {
  return t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2;
}

function isSarahStageObject(name: string) {
  return /stage|grid|floor|microstage/i.test(String(name || ""));
}

function classifySarahMaterial(meshName: string, materialName?: string) {
  const key = `${meshName || ""} ${materialName || ""}`.toLowerCase();
  if (isSarahStageObject(key)) return "stage";
  if (/neon|circuit|trim|glow/.test(key)) return "neon";
  if (/suit|body|boot|glove|pants|shirt/.test(key)) return "suit";
  if (/skin|head|face|lip|brow|lash|tooth|eye|iris/.test(key)) return "organic";
  if (/hair/.test(key)) return "hair";
  return "default";
}

function convertSarahMaterial(mat: any) {
  if (!mat) return mat;
  if (mat.isMeshPhysicalMaterial || mat.isMeshStandardMaterial) return mat;

  const next = new THREE.MeshPhysicalMaterial({
    name: mat.name || "",
    color: mat.color?.clone?.() || new THREE.Color("#ffffff"),
    map: mat.map || null,
    normalMap: mat.normalMap || null,
    roughnessMap: mat.roughnessMap || null,
    metalnessMap: mat.metalnessMap || null,
    emissiveMap: mat.emissiveMap || null,
    alphaMap: mat.alphaMap || null,
    aoMap: mat.aoMap || null,
    envMap: mat.envMap || null,
    transparent: !!mat.transparent,
    opacity: typeof mat.opacity === "number" ? mat.opacity : 1,
    side: mat.side ?? THREE.FrontSide,
    depthWrite: mat.depthWrite ?? true,
    depthTest: mat.depthTest ?? true,
  });

  next.emissive = mat.emissive?.clone?.() || new THREE.Color("#000000");
  next.emissiveIntensity = typeof mat.emissiveIntensity === "number" ? mat.emissiveIntensity : 1;
  next.roughness = typeof mat.roughness === "number" ? mat.roughness : 0.55;
  next.metalness = typeof mat.metalness === "number" ? mat.metalness : 0.0;
  next.alphaTest = typeof mat.alphaTest === "number" ? mat.alphaTest : 0;
  next.polygonOffset = !!mat.polygonOffset;
  next.polygonOffsetFactor = typeof mat.polygonOffsetFactor === "number" ? mat.polygonOffsetFactor : 0;
  next.polygonOffsetUnits = typeof mat.polygonOffsetUnits === "number" ? mat.polygonOffsetUnits : 0;
  (next as any).skinning = !!mat.skinning;
  (next as any).morphTargets = !!mat.morphTargets;
  (next as any).morphNormals = !!mat.morphNormals;
  return next;
}

function enhanceSarahMaterial(mesh: THREE.Mesh, materialMode: "balanced" | "high_end" = "balanced") {
  const material = mesh.material as THREE.Material | THREE.Material[] | undefined;
  const mats = (Array.isArray(material) ? material : material ? [material] : []).map((mat) => convertSarahMaterial(mat.clone() as any));
  if (Array.isArray(material)) {
    mesh.material = mats as THREE.Material[];
  } else if (mats[0]) {
    mesh.material = mats[0] as THREE.Material;
  }

  if (!(mesh.geometry as any)?.attributes?.normal && (mesh.geometry as any)?.computeVertexNormals) {
    (mesh.geometry as any).computeVertexNormals();
    if ((mesh.geometry as any).attributes?.normal) {
      (mesh.geometry as any).attributes.normal.needsUpdate = true;
    }
  }

  mats.forEach((mat: any) => {
    if (!mat) return;
    const role = classifySarahMaterial(mesh.name, mat.name);
    const highEnd = materialMode === "high_end";

    mat.needsUpdate = true;
    // A baked atlas is the authored appearance of the ENTIRE character, not
    // one semantic suit/skin material. Preserve all its UV maps and colors.
    if (mat.map) {
      mat.toneMapped = true;
      // glTF defaults metalness to 1. The low-resolution supplied atlas has
      // no bound metalness texture; without an environment map it can look grey.
      if (!mat.metalnessMap && typeof mat.metalness === "number") mat.metalness = Math.min(mat.metalness, 0.12);
      if (!mat.roughnessMap && typeof mat.roughness === "number") mat.roughness = Math.max(0.42, Math.min(mat.roughness, 0.75));
      return;
    }
    mat.toneMapped = role === "neon" ? false : true;
    mat.shadowSide = THREE.FrontSide;

    if (role === "suit") {
      if (mat.color) mat.color.set("#02050a");
      if (typeof mat.metalness === "number") mat.metalness = Math.max(mat.metalness, highEnd ? 0.52 : 0.34);
      if (typeof mat.roughness === "number") mat.roughness = Math.min(mat.roughness, highEnd ? 0.07 : 0.11);
      if (typeof mat.clearcoat === "number") mat.clearcoat = Math.max(mat.clearcoat, highEnd ? 1.0 : 0.9);
      if (typeof mat.clearcoatRoughness === "number") mat.clearcoatRoughness = Math.min(mat.clearcoatRoughness, highEnd ? 0.018 : 0.032);
      if (typeof mat.reflectivity === "number") mat.reflectivity = Math.max(mat.reflectivity, 0.7);
      if (typeof mat.envMapIntensity === "number") mat.envMapIntensity = Math.max(mat.envMapIntensity, highEnd ? 3.2 : 2.4);
      if (mat.emissive) mat.emissive.set("#02121d");
      if (typeof mat.emissiveIntensity === "number") mat.emissiveIntensity = Math.max(mat.emissiveIntensity, 0.11);
    } else if (role === "neon") {
      if (mat.color) mat.color.set("#d9ffff");
      if (mat.emissive) mat.emissive.set("#5cf4ff");
      if (typeof mat.emissiveIntensity === "number") mat.emissiveIntensity = Math.max(mat.emissiveIntensity, highEnd ? 6.8 : 5.6);
      if (typeof mat.roughness === "number") mat.roughness = Math.min(mat.roughness, 0.15);
      if (typeof mat.metalness === "number") mat.metalness = Math.max(mat.metalness, 0.1);
      mat.depthWrite = true;
      mat.depthTest = true;
      mat.side = THREE.FrontSide;
      // Keep the suit trim visually surface-bound: only a very tiny offset is
      // used so we reduce z-fighting without letting the cyan rails float away.
      mat.polygonOffset = true;
      mat.polygonOffsetFactor = -0.01;
      mat.polygonOffsetUnits = -0.01;
    } else if (role === "hair") {
      if (mat.color && !mat.map) mat.color.set("#201018");
      if (typeof mat.roughness === "number") mat.roughness = Math.min(mat.roughness, highEnd ? 0.18 : 0.28);
      if (typeof mat.metalness === "number") mat.metalness = Math.max(mat.metalness, 0.08);
      if (typeof mat.clearcoat === "number") mat.clearcoat = Math.max(mat.clearcoat, highEnd ? 0.55 : 0.35);
      if (typeof mat.envMapIntensity === "number") mat.envMapIntensity = Math.max(mat.envMapIntensity, highEnd ? 1.8 : 1.15);
      mat.side = THREE.DoubleSide;
    } else if (role === "organic") {
      if (mat.color && !mat.map) mat.color.set("#f0bca8");
      if (typeof mat.roughness === "number") mat.roughness = Math.min(Math.max(mat.roughness, 0.30), highEnd ? 0.42 : 0.5);
      if (typeof mat.metalness === "number") mat.metalness = Math.min(mat.metalness, 0.04);
      if (typeof mat.clearcoat === "number") mat.clearcoat = Math.max(mat.clearcoat, highEnd ? 0.28 : 0.12);
      if (typeof mat.envMapIntensity === "number") mat.envMapIntensity = Math.max(mat.envMapIntensity, highEnd ? 1.18 : 0.92);
      if (mat.color && mesh.name.toLowerCase().includes("head")) {
        mat.color.offsetHSL(0, 0.02, 0.025);
      }
    } else if (role === "stage") {
      if (mat.color) mat.color.set(isSarahStageObject(mesh.name) && /grid/i.test(mesh.name) ? "#5ae8ff" : "#05070d");
      if (typeof mat.metalness === "number") mat.metalness = /grid/i.test(mesh.name) ? 0.28 : 0.48;
      if (typeof mat.roughness === "number") mat.roughness = /grid/i.test(mesh.name) ? 0.24 : 0.74;
      if (mat.emissive) mat.emissive.set(/grid/i.test(mesh.name) ? "#0f718a" : "#000000");
      if (typeof mat.emissiveIntensity === "number") mat.emissiveIntensity = /grid/i.test(mesh.name) ? 0.18 : 0;
    }
  });
}

/* -----------------------------
   Scene background (inside R3F)
   - supports image/video as a plane behind avatar
------------------------------ */
function SceneBackground({ url, type }: { url?: string; type?: "image" | "video" | "none" }) {
  const meshRef = useRef<THREE.Mesh>(null);

  const texture = useMemo(() => {
    if (!url || type === "none") return null;

    if (type === "image") {
      const tex = new THREE.TextureLoader().load(url);
      tex.colorSpace = THREE.SRGBColorSpace;
      return tex;
    }

    if (type === "video") {
      const video = document.createElement("video");
      video.src = url;
      video.muted = true;
      video.loop = true;
      video.playsInline = true;
      video.autoplay = true;
      video.crossOrigin = "anonymous";
      video.play().catch(() => {
        // Autoplay might be blocked until user gesture; it’s okay.
      });
      const tex = new THREE.VideoTexture(video);
      tex.colorSpace = THREE.SRGBColorSpace;
      return tex;
    }

    return null;
  }, [url, type]);

  useFrame(({ camera }) => {
    if (!meshRef.current) return;
    // keep background plane “stuck” behind camera
    const z = -6;
    const dir = new THREE.Vector3();
    camera.getWorldDirection(dir);
    const pos = camera.position.clone().add(dir.multiplyScalar(8));
    meshRef.current.position.copy(pos);
    meshRef.current.quaternion.copy(camera.quaternion);
    meshRef.current.translateZ(z);
  });

  if (!texture) return null;

  return (
    <mesh ref={meshRef}>
      <planeGeometry args={[20, 12]} />
      <meshBasicMaterial map={texture} transparent opacity={0.7} depthWrite={false} />
    </mesh>
  );
}

/* -----------------------------
   Ring FX
------------------------------ */
function HoloRing({ radius, speed, color, yPos = 0 }: { radius: number; speed: number; color: string; yPos?: number }) {
  const ringRef = useRef<THREE.Mesh>(null);

  useFrame((state) => {
    if (ringRef.current) ringRef.current.rotation.z = state.clock.elapsedTime * speed;
  });

  return (
    <Ring ref={ringRef} args={[radius, radius + 0.015, 64]} position={[0, yPos, 0]} rotation={[Math.PI / 2, 0, 0]}>
      <meshBasicMaterial color={color} transparent opacity={0.4} side={THREE.DoubleSide} />
    </Ring>
  );
}

/* -----------------------------
   Procedural Hologram Avatar
   - you can keep your current geometry style
   - but now it’s driven by pose/gesture/spec
------------------------------ */
function ProceduralHoloAvatar({
  expression,
  speaking,
  listening,
  speechCues,
  speechStartTime,
  pose,
  gesture,
  mouseTarget,
}: {
  expression: string;
  speaking: boolean;
  listening: boolean;
  speechCues: AvatarSpeechCue[];
  speechStartTime: number | null;
  pose: AvatarPose;
  gesture?: AvatarSpec["gesture"];
  mouseTarget: { x: number; y: number };
}) {
  const groupRef = useRef<THREE.Group>(null);
  const glowRef = useRef<THREE.Mesh>(null);

  const [mouthOpen, setMouthOpen] = useState(0);
  const [eyeBlink, setEyeBlink] = useState(0);
  const [squint, setSquint] = useState(0);

  // gesture animator (simple front-end placeholder — backend can later send motion clips)
  const gestureRef = useRef<{ t0: number; active: boolean }>({ t0: 0, active: false });

  // expression → color (you can expand)
  const primaryColor = useMemo(() => {
    switch (expression) {
      case "happy":
        return "#00ffcc";
      case "sad":
        return "#00a8ff";
      case "angry":
        return "#00ffaa";
      case "surprised":
        return "#00e8d4";
      default:
        return HOLO_PRIMARY;
    }
  }, [expression]);

  // lip sync
  useEffect(() => {
    if (!speaking) {
      setMouthOpen(0);
      return;
    }

    if (speechCues.length > 0 && speechStartTime) {
      const interval = setInterval(() => {
        const elapsed = Date.now() - speechStartTime;
        let cueValue = 0;

        for (let i = 0; i < speechCues.length; i++) {
          if (speechCues[i].t <= elapsed) {
            cueValue = speechCues[i].v;
          } else {
            if (i > 0) {
              const prev = speechCues[i - 1];
              const next = speechCues[i];
              const t = (elapsed - prev.t) / Math.max(1, next.t - prev.t);
              cueValue = prev.v + (next.v - prev.v) * t;
            }
            break;
          }
        }
        setMouthOpen(clamp01(cueValue));
      }, 33);
      return () => clearInterval(interval);
    }

    // fallback oscillation
    const interval = setInterval(() => {
      const time = Date.now() / 1000;
      const base = Math.sin(time * 8) * 0.25 + 0.3;
      const variation = Math.sin(time * 12) * 0.1;
      setMouthOpen(clamp01(base + variation));
    }, 50);

    return () => clearInterval(interval);
  }, [speaking, speechCues, speechStartTime]);

  // blinking
  useEffect(() => {
    const blink = () => {
      setEyeBlink(1);
      setTimeout(() => setEyeBlink(0), 120 + Math.random() * 60);
    };
    const schedule = () => {
      const delay = 2500 + Math.random() * 3500;
      const timer = setTimeout(() => {
        blink();
        schedule();
      }, delay);
      return timer;
    };
    const timer = schedule();
    return () => clearTimeout(timer);
  }, []);

  // listening squint
  useEffect(() => setSquint(listening ? 0.2 : 0), [listening]);

  // gesture trigger
  useEffect(() => {
    if (gesture === "wave") {
      gestureRef.current = { t0: performance.now(), active: true };
    }
  }, [gesture]);

  useFrame((state) => {
    if (groupRef.current) {
      // float
      groupRef.current.position.y = Math.sin(state.clock.elapsedTime * 0.8) * 0.025;

      // mouse follow
      const targetYaw = mouseTarget.x * 0.3;
      const targetPitch = mouseTarget.y * 0.15;
      groupRef.current.rotation.y = THREE.MathUtils.lerp(groupRef.current.rotation.y, targetYaw, 0.05);

      const basePitch = listening ? 0.06 : 0;
      groupRef.current.rotation.x = THREE.MathUtils.lerp(groupRef.current.rotation.x, basePitch + targetPitch, 0.04);

      // pose offsets (very light placeholders)
      const poseY = pose === "sit" ? -0.15 : 0;
      groupRef.current.position.y += poseY;

      // wave (arm swing placeholder)
      if (gestureRef.current.active) {
        const dt = (performance.now() - gestureRef.current.t0) / 1000;
        const phase = clamp01(dt / 1.2);
        if (phase >= 1) gestureRef.current.active = false;

        // rotate whole avatar slightly as “acknowledgement”
        const a = Math.sin(dt * 10) * 0.04 * (1 - phase);
        groupRef.current.rotation.z = THREE.MathUtils.lerp(groupRef.current.rotation.z, a, 0.2);
      } else {
        groupRef.current.rotation.z = THREE.MathUtils.lerp(groupRef.current.rotation.z, 0, 0.05);
      }
    }

    if (glowRef.current) {
      const material = glowRef.current.material as THREE.MeshBasicMaterial;
      material.opacity = 0.06 + Math.sin(state.clock.elapsedTime * 2) * 0.03;
    }
  });

  return (
    <Float speed={1.2} rotationIntensity={0.08} floatIntensity={0.15}>
      <group ref={groupRef}>
        <Sphere ref={glowRef} args={[1.8, 32, 32]}>
          <meshBasicMaterial color={primaryColor} transparent opacity={0.06} side={THREE.BackSide} />
        </Sphere>

        {/* “Head + body” placeholder: keep your existing procedural mesh if you want.
            This compact block is just a stable base that won’t break when you add GLB mode later. */}
        <group>
          <Sphere args={[0.75, 64, 64]} position={[0, 0.35, 0]}>
            <meshStandardMaterial
              color={HOLO_DARK}
              metalness={0.92}
              roughness={0.1}
              emissive={primaryColor}
              emissiveIntensity={0.03}
            />
          </Sphere>

          {/* Mouth “open” cue (simple) */}
          <Sphere args={[0.12, 16, 16]} position={[0, 0.18 - mouthOpen * 0.03, 0.58]}>
            <meshBasicMaterial color={HOLO_DARK} transparent opacity={0.2 + mouthOpen * 0.5} />
          </Sphere>

          {/* Eye blink glow indicator */}
          <Sphere args={[0.06, 16, 16]} position={[-0.18, 0.43, 0.58]} scale={[1, 1 - eyeBlink * 0.9, 1]}>
            <meshBasicMaterial color={primaryColor} transparent opacity={0.6 * (1 - squint)} />
          </Sphere>
          <Sphere args={[0.06, 16, 16]} position={[0.18, 0.43, 0.58]} scale={[1, 1 - eyeBlink * 0.9, 1]}>
            <meshBasicMaterial color={primaryColor} transparent opacity={0.6 * (1 - squint)} />
          </Sphere>

          {/* Body */}
          <Sphere args={[0.55, 64, 64]} position={[0, -0.55, 0]} scale={[1.05, 1.25, 0.85]}>
            <meshStandardMaterial
              color={HOLO_MID}
              metalness={0.9}
              roughness={0.12}
              emissive={primaryColor}
              emissiveIntensity={0.02}
            />
          </Sphere>
        </group>

        <HoloRing radius={1.05} speed={0.4} color={primaryColor} yPos={0.2} />
        <HoloRing radius={1.2} speed={-0.25} color={HOLO_SECONDARY} yPos={-0.5} />
        <HoloRing radius={0.9} speed={0.55} color={HOLO_ACCENT} yPos={-1.1} />

        <Sparkles count={80} scale={4} size={2} speed={0.4} color={primaryColor} opacity={0.5} />

        {speaking && (
          <Sparkles count={50} scale={2} size={3} speed={2} color={HOLO_GLOW} opacity={0.7} position={[0, -0.2, 0.8]} />
        )}
      </group>
    </Float>
  );
}

/* -----------------------------
   Gold-standard AvatarPanel fallback surface
   - This is no longer the primary runtime when a GLB/GLTF exists.
   - It remains a visual reference and emergency fallback card.
   - Production direction is true 3D mesh first, GoldStandard image second.
------------------------------ */
function GoldStandardAvatar({
  expression = "neutral",
  speaking = false,
  listening = false,
  thinking = false,
  gesture = "none",
  mouseTarget,
  idleUrl,
  focusedUrl,
  listeningUrl,
  happyUrl,
  overrideUrl,
  scale = 1.0,
  yOffset = -0.02,
  speechCues = [],
  speechStartTime = null,
}: {
  expression?: string;
  speaking?: boolean;
  listening?: boolean;
  thinking?: boolean;
  gesture?: AvatarSpec["gesture"];
  mouseTarget: { x: number; y: number };
  idleUrl?: string;
  focusedUrl?: string;
  listeningUrl?: string;
  happyUrl?: string;
  overrideUrl?: string;
  scale?: number;
  yOffset?: number;
  speechCues?: AvatarSpeechCue[];
  speechStartTime?: number | null;
}) {
  const groupRef = useRef<THREE.Group>(null);
  const bodyRef = useRef<THREE.Mesh>(null);
  const poseOverlayRef = useRef<THREE.Mesh>(null);
  const glowRef = useRef<THREE.Mesh>(null);
  const leftEyeBlinkRef = useRef<THREE.Mesh>(null);
  const rightEyeBlinkRef = useRef<THREE.Mesh>(null);
  const mouthRef = useRef<THREE.Mesh>(null);
  const hairLeftRef = useRef<THREE.Mesh>(null);
  const hairRightRef = useRef<THREE.Mesh>(null);
  const stageRef = useRef<THREE.Group>(null);

  const [blinkPhase, setBlinkPhase] = useState(0);

  const imageUrls = useMemo(() => {
    const idle = idleUrl || sarahGoldIdle;
    const focused = focusedUrl || sarahGoldFocused;
    const listen = listeningUrl || sarahGoldListening;
    const happy = happyUrl || sarahGoldHappy;
    const override = overrideUrl || "";
    return { idle, focused, listen, happy, override };
  }, [idleUrl, focusedUrl, listeningUrl, happyUrl, overrideUrl]);

  const textures = useMemo(() => {
    const loader = new THREE.TextureLoader();
    const build = (url: string) => {
      const tex = loader.load(url);
      tex.colorSpace = THREE.SRGBColorSpace;
      tex.anisotropy = 12;
      tex.generateMipmaps = true;
      tex.minFilter = THREE.LinearMipmapLinearFilter;
      tex.magFilter = THREE.LinearFilter;
      return tex;
    };
    return {
      idle: build(imageUrls.override || imageUrls.idle),
      focused: build(imageUrls.focused),
      listen: build(imageUrls.listen),
      happy: build(imageUrls.happy),
    };
  }, [imageUrls]);

  useEffect(() => {
    return () => {
      Object.values(textures).forEach((tex) => tex.dispose());
    };
  }, [textures]);

  const runtimePose = useMemo(() => {
    const e = String(expression || "").toLowerCase();
    if (gesture === "wave") return "wave";
    if (gesture === "walk") return "walk";
    if (speaking || listening) return "listening";
    if (e.includes("happy") || e.includes("joy") || e.includes("excited") || e.includes("success")) return "happy";
    if (thinking || e.includes("think") || e.includes("focus") || e.includes("diagnostic")) return "focused";
    return "idle";
  }, [expression, speaking, listening, thinking, gesture]);

  const baseTexture = useMemo(() => {
    if (runtimePose === "listening" || runtimePose === "wave") return textures.listen;
    if (runtimePose === "happy") return textures.happy;
    if (runtimePose === "focused") return textures.focused;
    return textures.idle;
  }, [runtimePose, textures]);

  const overlayTexture = useMemo(() => {
    if (runtimePose === "wave") return textures.happy;
    if (speaking || listening) return textures.listen;
    if (thinking) return textures.focused;
    return textures.idle;
  }, [runtimePose, speaking, listening, thinking, textures]);

  // Natural blink scheduler.  This is deliberately front-end only: visual life
  // inside the AvatarPanel without any physical robot control path.
  useEffect(() => {
    let closedTimer: number | undefined;
    let loopTimer: number | undefined;
    const schedule = () => {
      loopTimer = window.setTimeout(() => {
        setBlinkPhase(1);
        closedTimer = window.setTimeout(() => setBlinkPhase(0), 95 + Math.random() * 50);
        schedule();
      }, 2200 + Math.random() * 3200);
    };
    schedule();
    return () => {
      if (closedTimer) window.clearTimeout(closedTimer);
      if (loopTimer) window.clearTimeout(loopTimer);
    };
  }, []);

  useFrame(({ clock }) => {
    const t = clock.elapsedTime;
    const walking = runtimePose === "walk";
    const waving = runtimePose === "wave";

    let mouth = 0;
    if (speaking) {
      if (speechCues.length > 0 && speechStartTime) {
        const elapsed = Date.now() - speechStartTime;
        for (let i = 0; i < speechCues.length; i += 1) {
          if (speechCues[i].t <= elapsed) mouth = speechCues[i].v;
          else break;
        }
        mouth = clamp01(mouth);
      } else {
        mouth = 0.18 + Math.abs(Math.sin(t * 8.8)) * 0.62;
      }
    }

    if (groupRef.current) {
      const breathe = Math.sin(t * 1.12) * 0.010;
      const walkBob = walking ? Math.abs(Math.sin(t * 5.4)) * 0.045 : 0;
      const waveBob = waving ? Math.sin(t * 3.4) * 0.018 : 0;
      groupRef.current.position.y = yOffset + breathe + walkBob + waveBob;
      groupRef.current.rotation.y = THREE.MathUtils.lerp(groupRef.current.rotation.y, mouseTarget.x * 0.055 + Math.sin(t * 0.32) * 0.012, 0.06);
      groupRef.current.rotation.x = THREE.MathUtils.lerp(groupRef.current.rotation.x, mouseTarget.y * 0.020, 0.05);
    }

    if (bodyRef.current) {
      const pulse = speaking ? 1.0 + Math.sin(t * 7.2) * 0.007 : 1.0 + Math.sin(t * 1.15) * 0.004;
      const walkLean = walking ? Math.sin(t * 5.4) * 0.018 : 0;
      bodyRef.current.scale.set(scale * pulse * (walking ? 0.985 : 1.0), scale * pulse, scale * pulse);
      bodyRef.current.rotation.z = THREE.MathUtils.lerp(bodyRef.current.rotation.z, walkLean, 0.08);
    }

    if (poseOverlayRef.current) {
      const mat = poseOverlayRef.current.material as THREE.MeshBasicMaterial;
      const poseOpacity = waving ? 0.46 + Math.sin(t * 7.0) * 0.18 : (speaking || listening || thinking ? 0.18 + Math.sin(t * 2.0) * 0.06 : 0.0);
      mat.opacity = THREE.MathUtils.clamp(poseOpacity, 0, 0.62);
      poseOverlayRef.current.position.x = waving ? Math.sin(t * 7.0) * 0.018 : 0;
      poseOverlayRef.current.position.y = 0.085 + (waving ? Math.abs(Math.sin(t * 6.5)) * 0.012 : 0);
    }

    if (glowRef.current) {
      const mat = glowRef.current.material as THREE.MeshBasicMaterial;
      mat.opacity = 0.10 + Math.sin(t * 1.7) * 0.025 + (speaking ? 0.045 : 0) + (listening ? 0.035 : 0);
    }

    const blink = blinkPhase > 0 ? 0.78 : Math.max(0, Math.sin(t * 1.07) > 0.995 ? 0.65 : 0);
    for (const eye of [leftEyeBlinkRef.current, rightEyeBlinkRef.current]) {
      if (!eye) continue;
      const mat = eye.material as THREE.MeshBasicMaterial;
      mat.opacity = blink;
      eye.scale.y = 0.18 + blink * 0.82;
    }

    if (mouthRef.current) {
      mouthRef.current.scale.set(1.0 + mouth * 0.4, 0.25 + mouth * 1.25, 1.0);
      const mat = mouthRef.current.material as THREE.MeshBasicMaterial;
      mat.opacity = speaking ? 0.22 + mouth * 0.42 : 0.02;
    }

    const sway = Math.sin(t * 1.55) * 0.022 + mouseTarget.x * 0.012;
    if (hairLeftRef.current) {
      hairLeftRef.current.position.x = -0.30 + sway;
      hairLeftRef.current.rotation.z = -0.06 + sway * 1.6;
    }
    if (hairRightRef.current) {
      hairRightRef.current.position.x = 0.28 + sway * 0.7;
      hairRightRef.current.rotation.z = 0.04 + sway * 1.1;
    }

    if (stageRef.current) {
      stageRef.current.position.z = walking ? ((t * 0.18) % 0.35) - 0.175 : 0;
    }
  });

  return (
    <group ref={groupRef}>
      {/* Runtime stage: owned by AvatarPanel, lowered so it supports the character instead of cutting through the body. */}
      <group ref={stageRef} position={[0, -1.28, -0.34]} rotation={[0, 0, 0]}>
        <mesh rotation={[-Math.PI / 2, 0, 0]} receiveShadow>
          <planeGeometry args={[2.72, 1.52]} />
          <meshStandardMaterial color="#03070d" metalness={0.42} roughness={0.58} transparent opacity={0.86} />
        </mesh>
        <gridHelper args={[2.72, 8, "#28ddff", "#0b4c65"]} position={[0, 0.006, 0]} />
      </group>

      <mesh ref={glowRef} position={[0, -1.245, -0.12]} rotation={[-Math.PI / 2, 0, 0]}>
        <circleGeometry args={[0.58, 64]} />
        <meshBasicMaterial color="#29eaff" transparent opacity={0.10} depthWrite={false} blending={THREE.AdditiveBlending} />
      </mesh>

      {/* Photoreal local runtime card.  This remains the gold visual target while the GLB mesh matures. */}
      <mesh ref={bodyRef} position={[0, 0.08, 0.02]} renderOrder={20}>
        <planeGeometry args={[2.34, 2.34]} />
        <meshBasicMaterial map={baseTexture} transparent alphaTest={0.015} depthWrite={false} toneMapped={false} />
      </mesh>

      {/* Pose crossfade gives visible state/action changes without a full rigged high-poly model yet. */}
      <mesh ref={poseOverlayRef} position={[0, 0.085, 0.032]} renderOrder={22}>
        <planeGeometry args={[2.34, 2.34]} />
        <meshBasicMaterial map={overlayTexture} transparent opacity={0.0} alphaTest={0.015} depthWrite={false} toneMapped={false} blending={THREE.AdditiveBlending} />
      </mesh>

      {/* Visual life overlays: blinking, mouth motion, and hair sway.  These are AvatarPanel-only visual controls. */}
      <mesh ref={leftEyeBlinkRef} position={[-0.073, 0.775, 0.052]} renderOrder={30}>
        <planeGeometry args={[0.088, 0.018]} />
        <meshBasicMaterial color="#cf8f83" transparent opacity={0} depthWrite={false} toneMapped={false} />
      </mesh>
      <mesh ref={rightEyeBlinkRef} position={[0.071, 0.775, 0.052]} renderOrder={30}>
        <planeGeometry args={[0.088, 0.018]} />
        <meshBasicMaterial color="#cf8f83" transparent opacity={0} depthWrite={false} toneMapped={false} />
      </mesh>
      <mesh ref={mouthRef} position={[0.0, 0.645, 0.054]} renderOrder={31}>
        <circleGeometry args={[0.035, 24]} />
        <meshBasicMaterial color="#1b0710" transparent opacity={0.02} depthWrite={false} toneMapped={false} />
      </mesh>
      <mesh ref={hairLeftRef} position={[-0.30, 0.43, 0.046]} rotation={[0, 0, -0.06]} renderOrder={21}>
        <planeGeometry args={[0.055, 0.92]} />
        <meshBasicMaterial color="#ff3aa8" transparent opacity={0.10} depthWrite={false} toneMapped={false} blending={THREE.AdditiveBlending} />
      </mesh>
      <mesh ref={hairRightRef} position={[0.28, 0.44, 0.046]} rotation={[0, 0, 0.04]} renderOrder={21}>
        <planeGeometry args={[0.045, 0.76]} />
        <meshBasicMaterial color="#ff55bd" transparent opacity={0.08} depthWrite={false} toneMapped={false} blending={THREE.AdditiveBlending} />
      </mesh>

      <Sparkles count={speaking ? 84 : 48} scale={[2.4, 2.6, 0.6]} size={speaking ? 2.5 : 1.6} speed={speaking ? 1.45 : 0.45} color="#62f3ff" opacity={0.42} position={[0, -0.05, -0.15]} />
    </group>
  );
}

/* -----------------------------
   GLTF Avatar (backend-generated)
------------------------------ */
// R18: select only clips actually present in the loaded GLB. No external execution.
export function selectAvatarClip(names: string[], state: {pose?: string; gesture?: string; speaking?: boolean; listening?: boolean; thinking?: boolean; expression?: string; currentAction?: string}): string | undefined {
  const byName = new Map(names.map(name => [name.toLowerCase(), name]));
  const idle = ["R32_Breathe", "Idle_12", "Idle", "Listening_Gesture", "Hand_on_Hip_Gesture"];
  const action = String(state.currentAction || "").toLowerCase();
  let choices: string[] = [];
  if (state.pose === "wave" || state.gesture === "wave" || action === "boot_greeting") choices = ["Wave_One_Hand", "Big_Wave_Hello"];
  else if (state.pose === "walk" || state.gesture === "walk") choices = ["Walking"];
  else if (state.speaking) choices = ["Talk_with_Left_Hand_Raised", "Discuss_While_Moving"];
  else if (state.listening) choices = ["Listening_Gesture"];
  else if (state.thinking || /research|diagnostic|thinking|busy/.test(action)) choices = ["Checkout_Gesture"];
  else if (/uncertain|confused|wonder/.test(String(state.expression || ""))) choices = ["Shrug"];
  else if (action === "success") choices = ["Agree_Gesture"];
  return [...choices, ...idle].map(n => byName.get(n.toLowerCase())).find(Boolean);
}

type RigStatus = { riderSupported: boolean; assetUrl: string; clip: string; clips: number; morphs: number; mapped: number; meshes: number; texturePreview: boolean };

function GltfAvatar({
  url,
  lookAt,
  speaking = false,
  listening = false,
  thinking = false,
  expression = "neutral",
  pose = "stand",
  gesture = "none",
  bodyProfile,
  avatarOffsetY = -0.08,
  stageOffsetY = -0.08,
  useRuntimeStage = true,
  worldHeight,
  riding = false,
  materialMode = "high_end",
  currentAction = "",
  embodiment,
  speechCues = [],
  speechStartTime = null,
  texturePreview = false,
  localAtlasUrl,
  onRigStatus,
  selfStudio,
  mouseTarget = { x: 0, y: 0 },
  mediaDance = false,
}: {
  url: string;
  lookAt?: { x: number; y: number; z: number };
  speaking?: boolean;
  listening?: boolean;
  thinking?: boolean;
  expression?: string;
  pose?: AvatarPose;
  gesture?: AvatarSpec["gesture"];
  bodyProfile?: AvatarSpec["bodyProfile"];
  avatarOffsetY?: number;
  stageOffsetY?: number;
  useRuntimeStage?: boolean;
  worldHeight?: number;
  riding?: boolean;
  materialMode?: "balanced" | "high_end";
  currentAction?: string;
  embodiment?: EmbodimentPacket | null;
  speechCues?: AvatarSpeechCue[];
  speechStartTime?: number | null;
  texturePreview?: boolean;
  localAtlasUrl?: string;
  onRigStatus?: (status: RigStatus) => void;
  selfStudio?: AvatarSelfStudio;
  mouseTarget?: { x: number; y: number };
  mediaDance?: boolean;
}) {
  const groupRef = useRef<THREE.Group>(null);
  const reducedMusicMotion = useRef(true);
  useEffect(()=>{const q=window.matchMedia("(prefers-reduced-motion: reduce)");const update=()=>{reducedMusicMotion.current=q.matches;};update();q.addEventListener("change",update);return()=>q.removeEventListener("change",update);},[]);
  const gltf = useGLTF(url, true);
  const gl = useThree(state => state.gl);

  const prepared = useMemo(() => {
    const cloned = SkeletonUtils.clone(gltf.scene) as THREE.Group;
    const morphMeshes: THREE.Mesh[] = [];
    const bones: Record<string, THREE.Object3D> = {};
    const stageScene = new THREE.Group();
    stageScene.name = "Sarah_RuntimeStage";
    const stageObjects: THREE.Object3D[] = [];
    let mapped = 0, meshes = 0, morphs = 0;
    const semanticObjects = {
      hair: [] as THREE.Object3D[],
      eyes: [] as THREE.Object3D[],
      iris: [] as THREE.Object3D[],
      head: [] as THREE.Object3D[],
      neon: [] as THREE.Object3D[],
    };

    cloned.traverse((obj) => {
      const anyObj = obj as any;
      if (obj.type === "Bone" || /^(root|pelvis|spine|neck|head|jaw|eye|clavicle|upper_arm|forearm|hand|thigh|shin|foot|toe)/i.test(obj.name)) {
        bones[obj.name] = obj;
        bones[obj.name.toLowerCase()] = obj;
      }

      if (anyObj.isMesh || anyObj.isSkinnedMesh) {
        const mesh = obj as THREE.Mesh;
        mesh.castShadow = !isSarahStageObject(mesh.name);
        mesh.receiveShadow = true;
        mesh.frustumCulled = false;
        if ((mesh as any).morphTargetDictionary && (mesh as any).morphTargetInfluences) {
          morphMeshes.push(mesh);
        }
        enhanceSarahMaterial(mesh, materialMode);
        if (!isSarahStageObject(mesh.name)) {
          meshes++;
          morphs += Object.keys(mesh.morphTargetDictionary || {}).length;
          const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
          if (mats.some(m => Boolean((m as THREE.MeshStandardMaterial).map))) mapped++;
          if (texturePreview) {
            const converted = mats.map(m => {
              const source = m as THREE.MeshStandardMaterial;
              if (!source.map) return m;
              // Exact authored atlas, without lighting or tone mapping. Skinning remains supported by Three.
              const basic = new THREE.MeshBasicMaterial({map: source.map, color: source.color, side: source.side,
                transparent: source.transparent, opacity: source.opacity, alphaTest: source.alphaTest,
                alphaMap: source.alphaMap, depthWrite: source.depthWrite, depthTest: source.depthTest, toneMapped: false});
              m.dispose();
              return basic;
            });
            mesh.material = Array.isArray(mesh.material) ? converted : converted[0];
          }
        }
        const meshKey = String(mesh.name || "").toLowerCase();
        if (/hair/.test(meshKey)) semanticObjects.hair.push(mesh);
        if (/eye|sclera/.test(meshKey)) semanticObjects.eyes.push(mesh);
        if (/iris/.test(meshKey)) semanticObjects.iris.push(mesh);
        if (/head|face|lip|brow|lash|mouth|tooth/.test(meshKey)) semanticObjects.head.push(mesh);
        if (/neon|circuit|trim|glow/.test(meshKey)) semanticObjects.neon.push(mesh);
        if (isSarahStageObject(mesh.name)) {
          stageObjects.push(mesh);
        }
      }
    });

    for (const obj of stageObjects) {
      if (obj.parent) {
        obj.parent.remove(obj);
        stageScene.add(obj);
      }
    }

    // The supplied models are single skinned meshes with authored clips.
    // Do not detach or overwrite their animated skeleton transforms.
    const mixer = gltf.animations && gltf.animations.length > 0 ? new THREE.AnimationMixer(cloned) : null;
    const clipsByName = new Map<string, THREE.AnimationClip>();
    (gltf.animations || []).forEach((clip) => clipsByName.set(String(clip.name || "").toLowerCase(), clip));

    // R35 pose is a reversible visual clip authored against the original HIRES rig.
    // Match every local bind translation before using it on a loaded body.
    const findRigJoint=(name:string)=>Object.values(bones).find(b=>b.name.replace(/\./g,"")===name.replace(/\./g,""));
    const riderJoints=riderPose.joints.map(j=>({recipe:j,bone:findRigJoint(j.name)}));
    if(mixer&&riderJoints.every(({recipe,bone})=>bone&&bone.type==="Bone"&&bone.position.distanceTo(new THREE.Vector3(recipe.position[0],recipe.position[1],recipe.position[2]))<.0001)){
      const tracks:THREE.KeyframeTrack[]=[];
      for(const {recipe,bone} of riderJoints){if(!bone)continue;tracks.push(new THREE.QuaternionKeyframeTrack(`${bone.uuid}.quaternion`,[0,1],[...recipe.rotation,...recipe.rotation]));tracks.push(new THREE.VectorKeyframeTrack(`${bone.uuid}.position`,[0,1],[...recipe.position,...recipe.position]));}
      clipsByName.set("r35_ride",new THREE.AnimationClip("R35_Ride",1,tracks));
    }
    return { scene: cloned, stageScene, morphMeshes, bones, mixer, clipsByName, semanticObjects, mapped, meshes, morphs };
  }, [gltf.scene, gltf.animations, materialMode, texturePreview]);

  useEffect(() => () => {
    prepared.mixer?.stopAllAction();
    prepared.mixer?.uncacheRoot(prepared.scene);
    const materials = new Set<THREE.Material>();
    for (const root of [prepared.scene, prepared.stageScene]) root.traverse(obj => {
      if ((obj as THREE.Mesh).isMesh) {
        const m = (obj as THREE.Mesh).material;
        (Array.isArray(m) ? m : [m]).forEach(item => materials.add(item));
      }
    });
    materials.forEach(m => m.dispose());
  }, [prepared]);

  // R32: only the known installed body may generate automatic clothing. Guest rigs and
  // manually imported GLBs do not receive this controller. Source materials remain immutable.
  const selfMaterials = useMemo(() => {
    const maps = new Map<THREE.MeshStandardMaterial, THREE.Texture>();
    let marker: {schema?:string; maskTexture?:number; atlasWidth?:number; atlasHeight?:number; vertices?:number; sourceSha256?:string} | undefined;
    let bodyMesh: THREE.SkinnedMesh | undefined;
    prepared.scene.traverse(obj => {
      const mesh = obj as THREE.SkinnedMesh;
      if (!mesh.isSkinnedMesh || !obj.userData?.sarahR32) return;
      marker = obj.userData.sarahR32;
      bodyMesh = mesh;
      for (const mat of Array.isArray(mesh.material) ? mesh.material : [mesh.material]) {
        const m = mat as THREE.MeshStandardMaterial;
        if (m.map) maps.set(m, m.map);
      }
    });
    return {maps, marker, bodyMesh};
  }, [prepared]);
  const generatedAtlas = useRef<THREE.CanvasTexture | null>(null);
  const generatedGlow = useRef<THREE.CanvasTexture | null>(null);
  const savedEmission = useRef(new Map<THREE.MeshStandardMaterial,{map:THREE.Texture|null;color:THREE.Color;intensity:number}>());
  const generatedDownload = useRef<string|undefined>(undefined);
  // A bounded, per-context session preference. No identity or long-term memory mutation.
  const styleLearning = useRef<Record<string,number>>({});
  const lastReview = useRef({time:0,context:"",request:-1,preference:0});
  // Explicit user appearance is independent of automatic wardrobe aesthetic scoring.
  const appliedAppearance = useRef("");
  const acceptedWardrobe = useRef<TextileDesign|undefined>(undefined);
  const restoreStyle = useCallback(() => {
    if(generatedDownload.current){URL.revokeObjectURL(generatedDownload.current);generatedDownload.current=undefined;}
    appliedAppearance.current="";
    const glow=generatedGlow.current;
    for(const [mat,prior] of savedEmission.current){mat.emissiveMap=prior.map;mat.emissive.copy(prior.color);mat.emissiveIntensity=prior.intensity;mat.needsUpdate=true;}
    savedEmission.current.clear();if(glow){glow.dispose();generatedGlow.current=null;}
    const old = generatedAtlas.current;
    if (!old) return;
    for (const [mat, original] of selfMaterials.maps) if (mat.map === old) {mat.map=original;mat.needsUpdate=true;}
    old.dispose(); generatedAtlas.current=null;
  }, [selfMaterials]);
  useEffect(() => {lastReview.current={time:0,context:"",request:-1,preference:0};acceptedWardrobe.current=undefined;return restoreStyle;}, [restoreStyle]);
  const appearance=selfStudio?.appearance;
  const appearanceKey=JSON.stringify([appearance??{},selfStudio?.enabled===true]);
  const studioEnabled = (selfStudio?.enabled === true || !!appearance?.hair || !!appearance?.skin) && !localAtlasUrl;
  const studioContext = selfStudio?.context;
  const studioRequest = selfStudio?.request ?? -1;
  const studioPreference = selfStudio?.preference ?? 0;
  const studioReport = selfStudio?.onInspection;
  const studioProfile=selfStudio?.wardrobeProfile, studioSaved=selfStudio?.savedRecipe;
  const studioKey=studioContext+":"+(studioProfile||"")+":"+(studioSaved?JSON.stringify(studioSaved):"")+":"+appearanceKey;
  useEffect(() => {
    if (!studioEnabled) {restoreStyle();acceptedWardrobe.current=undefined;lastReview.current={time:0,context:"",request:-1,preference:0};}
  }, [studioEnabled,restoreStyle]);
  useEffect(() => {
    if (!studioReport) return;
    const marker=selfMaterials.marker,mesh=selfMaterials.bodyMesh;
    const original=[...selfMaterials.maps.values()][0];
    // Marker is a compatibility contract, not authentication. Use only the installed primary model.
    if (!mesh || !original || marker?.schema!=="SarahMemory.avatar.body.v1" || marker.vertices!==148419 ||
      marker.atlasWidth!==2048 || marker.atlasHeight!==2048 || marker.sourceSha256!=="bfa25561ba79bb10d809bf8b7952833d520bca70747ef37f5a873a64e7466f18" || marker.maskTexture!==3 ||
      mesh.geometry.attributes.position.count!==148419 || mesh.skeleton.bones.length!==68) {
      studioReport({status:"Compatible R32 body not detected. Install the marked high-detail SarahMemory_AvatarBootstrap.glb; automatic and manual color changes are blocked on incompatible assets."}); return;
    }
    const body={vertices:mesh.geometry.attributes.position.count,joints:mesh.skeleton.bones.length,
      clips:[...prepared.clipsByName.values()].map(c=>c.name),morphs:Object.keys(mesh.morphTargetDictionary||{}),
      height:1.7,parts:mesh.skeleton.bones.map(b=>b.name)};
    if (localAtlasUrl) {studioReport({status:"Manual atlas override active.",body});return;}
    if (!studioEnabled || !studioContext) {studioReport({status:"Automatic wardrobe paused; authored texture restored.",body});return;}
    let cancelled=false;
    let timer:number|undefined;
    const requestChanged=studioRequest!==lastReview.current.request;
    const contextChanged=studioKey!==lastReview.current.context || studioPreference!==lastReview.current.preference;
    if (!requestChanged&&!contextChanged) return;
    // First review is delayed to avoid competing with GLB startup. A stable context
    // must wait through a 90s cooldown; explicit user review is rate-limited to 5s.
    const manual=studioSaved?.id==="custom-2";
    const appearanceOnly=selfStudio?.enabled!==true&&!!(appearance?.hair||appearance?.skin);
    const manualAppearance=!!(appearance?.hair||appearance?.skin);
    const explicitChange=appliedAppearance.current!==appearanceKey&&(manualAppearance||appliedAppearance.current!=="");
    const delay=manual||explicitChange?0:Math.max(lastReview.current.time===0?1200:0,(requestChanged?5000:90000)-(performance.now()-lastReview.current.time));
    const run=async()=>{
      if(cancelled||gl.xr.isPresenting||gl.getContext().isContextLost())return;
      // Do not mark a review complete until a texture is committed or the review finishes.
      const target = new THREE.WebGLRenderTarget(256,384,{depthBuffer:true});
      target.texture.colorSpace=THREE.SRGBColorSpace;
      const scene=new THREE.Scene(); scene.background=new THREE.Color("#252a30");
      const candidates: {id:string;score:number;visibleChange:number}[]=[];
      const inspectionMaterials:THREE.MeshBasicMaterial[]=[];
      let winner: {texture:THREE.CanvasTexture;id:string;score:number;frame:Uint8Array;recipe:TextileDesign} | undefined;
      const created=new Set<THREE.CanvasTexture>();
      const shadowState=gl.shadowMap.enabled;
      try {
        // Both textures are embedded in the GLB; no camera, screenshot, or external network request.
        const maskTex=await gltf.parser.getDependency("texture",marker.maskTexture! ) as THREE.Texture;
        if(cancelled)return;
        const read=(image:CanvasImageSource)=>{const c=document.createElement("canvas");c.width=2048;c.height=2048;const ctx=c.getContext("2d",{willReadFrequently:true});if(!ctx)throw Error("2D canvas unavailable");ctx.drawImage(image,0,0);return ctx.getImageData(0,0,2048,2048).data;};
        const baseImage=original.image as CanvasImageSource, maskImage=maskTex.image as CanvasImageSource;
        const size=(im:CanvasImageSource)=>{const v=im as {width?:number;height?:number};return [v.width,v.height];};
        if([...size(baseImage),...size(maskImage)].some(v=>v!==2048))throw Error("Atlas dimensions do not match the body contract");
        const pixels=read(baseImage), mask=read(maskImage);
        if(cancelled)return;
        // Apply explicit appearance from the immutable atlas before any optional GPU self-view.
        // A rejected wardrobe candidate or a canceled asynchronous PNG export must not suppress user colors.
        if(explicitChange){
          const recipe=selfStudio?.enabled===true?(studioSaved??acceptedWardrobe.current):undefined;
          const textile=recipe?makeTextilePixels(pixels,mask,2048,2048,recipe):pixels;
          const result=manualAppearance?makeAvatarAppearancePixels(pixels,mask,textile,appearance!).pixels:textile;
          const canvas=document.createElement('canvas');canvas.width=2048;canvas.height=2048;
          const ctx=canvas.getContext('2d');if(!ctx)throw Error('Appearance canvas unavailable');
          ctx.putImageData(new ImageData(new Uint8ClampedArray(result),2048,2048),0,0);
          const tex=new THREE.CanvasTexture(canvas);created.add(tex);tex.colorSpace=original.colorSpace;tex.flipY=original.flipY;tex.wrapS=original.wrapS;tex.wrapT=original.wrapT;tex.minFilter=original.minFilter;tex.magFilter=original.magFilter;tex.anisotropy=original.anisotropy;
          let line:THREE.CanvasTexture|undefined;
          if(recipe?.id==='custom-2'){const gc=document.createElement('canvas');gc.width=2048;gc.height=2048;const gx=gc.getContext('2d');if(!gx)throw Error('Glow canvas unavailable');gx.putImageData(new ImageData(makeWardrobeGlowPixels(pixels,mask,2048,2048,recipe),2048,2048),0,0);line=new THREE.CanvasTexture(gc);created.add(line);line.colorSpace=THREE.SRGBColorSpace;line.flipY=original.flipY;line.wrapS=original.wrapS;line.wrapT=original.wrapT;line.minFilter=original.minFilter;line.magFilter=original.magFilter;}
          if(cancelled)return;
          restoreStyle();for(const [mat] of selfMaterials.maps){mat.map=tex;if(line&&mat.isMeshStandardMaterial){savedEmission.current.set(mat,{map:mat.emissiveMap,color:mat.emissive.clone(),intensity:mat.emissiveIntensity});mat.emissiveMap=line;mat.emissive.set('#ffffff');mat.emissiveIntensity=1.8;}mat.needsUpdate=true;}
          generatedAtlas.current=tex;created.delete(tex);if(line){generatedGlow.current=line;created.delete(line);}
          appliedAppearance.current=appearanceKey;
          studioReport({status:manualAppearance?'Saved user appearance applied to the active 3D avatar.':'Original hair and skin restored.',body});
          if(appearanceOnly){lastReview.current={time:performance.now(),context:studioKey,request:studioRequest,preference:studioPreference};return;}
        }
        const clone=SkeletonUtils.clone(prepared.scene) as THREE.Group;clone.position.set(0,0,0);clone.rotation.set(0,0,0);clone.scale.set(1,1,1);
        clone.traverse(obj=>{const m=obj as THREE.Mesh;if(!m.isMesh)return;const mat=new THREE.MeshBasicMaterial({map:original,side:THREE.DoubleSide,toneMapped:false});inspectionMaterials.push(mat);m.material=mat;m.castShadow=false;m.receiveShadow=false;m.frustumCulled=false;});
        scene.add(clone);scene.updateMatrixWorld(true);
        const box=new THREE.Box3().setFromObject(clone,true);const center=box.getCenter(new THREE.Vector3()), extent=box.getSize(new THREE.Vector3());
        if(!Number.isFinite(extent.y)||extent.y<.2||extent.y>4)throw Error("Body bounds invalid");
        const half=Math.max(extent.y*.58,extent.x*.90);const camera=new THREE.OrthographicCamera(-half*2/3,half*2/3,half,-half,.01,20);
        const frame=(angle:number, map:THREE.Texture)=>{
          for(const mat of inspectionMaterials){mat.map=map;mat.needsUpdate=true;}
          camera.position.set(center.x+Math.sin(angle)*4,center.y,center.z+Math.cos(angle)*4);camera.lookAt(center);camera.updateProjectionMatrix();
          const previous=gl.getRenderTarget(),viewport=gl.getViewport(new THREE.Vector4()),scissor=gl.getScissor(new THREE.Vector4()),scissorTest=gl.getScissorTest();
          try{gl.shadowMap.enabled=false;gl.setRenderTarget(target);gl.setViewport(0,0,256,384);gl.setScissorTest(false);gl.clear();gl.render(scene,camera);const out=new Uint8Array(256*384*4);gl.readRenderTargetPixels(target,0,0,256,384,out);return out;}
          finally{gl.setRenderTarget(previous);gl.setViewport(viewport);gl.setScissor(scissor);gl.setScissorTest(scissorTest);gl.shadowMap.enabled=shadowState;}
        };
        const baseFront=frame(0,original),baseBack=frame(Math.PI,original);
        const designs=studioSaved?[studioSaved]:designTextiles(studioContext,Math.max(-1,Math.min(1,studioPreference+(styleLearning.current[studioContext]||0)*.5)),studioProfile);
        for(const design of appearanceOnly?designs.slice(0,1):designs){
          const textile=appearanceOnly?pixels:makeTextilePixels(pixels,mask,2048,2048,design);
          const result=textile;
          const canvas=document.createElement("canvas");canvas.width=2048;canvas.height=2048;const ctx=canvas.getContext("2d");if(!ctx)throw Error("Canvas unavailable");
          ctx.putImageData(new ImageData(new Uint8ClampedArray(result),2048,2048),0,0);
          const texture=new THREE.CanvasTexture(canvas);created.add(texture);texture.colorSpace=THREE.SRGBColorSpace;texture.flipY=original.flipY;texture.wrapS=original.wrapS;texture.wrapT=original.wrapT;texture.minFilter=original.minFilter;texture.magFilter=original.magFilter;texture.anisotropy=original.anisotropy;
          const front=frame(0,texture),back=frame(Math.PI,texture);const a=compareSelfFrames(baseFront,front),b=compareSelfFrames(baseBack,back);
          // Explicit user color choices are not subject to automatic aesthetic scoring;
          // the validated atlas mask is still mandatory and the isolated renders must exist.
          const score=manual||appearanceOnly?(Number.isFinite(a.mean)&&Number.isFinite(b.mean)?100:-1):a.accepted&&b.accepted?(a.score+b.score)/2:-1;
          candidates.push({id:design.id,score:Math.round(score*10)/10,visibleChange:(a.visibleChange+b.visibleChange)/2});
          if(score>=0&&(!winner||score>winner.score)){winner={texture,id:design.id,score,frame:front,recipe:design};}
        }
        if(cancelled)return;
        if(winner&&manualAppearance){
          const canvas=winner.texture.image as HTMLCanvasElement,ctx=canvas.getContext('2d');if(!ctx)throw Error('Appearance canvas unavailable');
          const textile=ctx.getImageData(0,0,2048,2048).data;
          const recolored=makeAvatarAppearancePixels(pixels,mask,textile,appearance!);
          ctx.putImageData(new ImageData(new Uint8ClampedArray(recolored.pixels),2048,2048),0,0);winner.texture.needsUpdate=true;
          winner.frame=frame(0,winner.texture);frame(Math.PI,winner.texture);
        }
        const preview=document.createElement("canvas");preview.width=256;preview.height=384;const ctx=preview.getContext("2d");
        let image:string|undefined;
        if(ctx){const source=winner?.frame||(generatedAtlas.current?frame(0,generatedAtlas.current):baseFront),flipped=new Uint8ClampedArray(source.length);for(let y=0;y<384;y++)flipped.set(source.subarray((383-y)*1024,(384-y)*1024),y*1024);ctx.putImageData(new ImageData(flipped,256,384),0,0);image=preview.toDataURL("image/png");}
        let learnedPreference=styleLearning.current[studioContext]||0;
        if(winner){
          // Material promotion follows both render checks. A PNG export is optional and user-triggered.
          const canvas=winner.texture.image as HTMLCanvasElement;
          const blob=await new Promise<Blob|null>(resolve=>canvas.toBlob(resolve,"image/png"));
          if(cancelled)return;
          // Prepare the line texture before changing any live material; failure leaves authored appearance intact.
          let lineGlow:THREE.CanvasTexture|undefined;
          if(manual&&!appearanceOnly){const gc=document.createElement("canvas");gc.width=2048;gc.height=2048;const gx=gc.getContext("2d");if(!gx)throw Error("Glow canvas unavailable");gx.putImageData(new ImageData(makeWardrobeGlowPixels(pixels,mask,2048,2048,winner.recipe),2048,2048),0,0);lineGlow=new THREE.CanvasTexture(gc);created.add(lineGlow);lineGlow.colorSpace=THREE.SRGBColorSpace;lineGlow.flipY=original.flipY;lineGlow.wrapS=original.wrapS;lineGlow.wrapT=original.wrapT;lineGlow.minFilter=original.minFilter;lineGlow.magFilter=original.magFilter;}
          restoreStyle();for(const [mat] of selfMaterials.maps){mat.map=winner.texture;if(lineGlow&&mat.isMeshStandardMaterial){savedEmission.current.set(mat,{map:mat.emissiveMap,color:mat.emissive.clone(),intensity:mat.emissiveIntensity});mat.emissiveMap=lineGlow;mat.emissive.set("#ffffff");mat.emissiveIntensity=1.8;}mat.needsUpdate=true;}generatedAtlas.current=winner.texture;created.delete(winner.texture);if(lineGlow){generatedGlow.current=lineGlow;created.delete(lineGlow);}
          appliedAppearance.current=appearanceKey;
          if(!appearanceOnly)acceptedWardrobe.current=winner.recipe;
          if(blob)generatedDownload.current=URL.createObjectURL(blob);
          const preference=Number(winner.id.split("-").pop())-2;
          if(!manual&&!appearanceOnly){learnedPreference=Math.max(-1,Math.min(1,.75*learnedPreference+.25*preference));styleLearning.current[studioContext]=learnedPreference;}
        }
        lastReview.current={time:performance.now(),context:studioKey,request:studioRequest,preference:studioPreference};
        studioReport({atlasUrl:generatedDownload.current,learnedPreference,status:winner?(manualAppearance?"User appearance applied with conservative atlas masks.":manual?"User garment and line glow applied.":"Contextual wardrobe self-review passed."):manualAppearance&&appliedAppearance.current===appearanceKey?"User appearance applied; no automatic textile passed review.":"No design passed both self-view checks; current clothing preserved.",body,image,design:winner?.id,recipe:appearanceOnly?undefined:winner?.recipe,reason:winner?`Selected ${studioContext} textile after evaluating front and back renders. Original UVs and mesh remain unchanged; appearance changes are local presentation only.`:"Candidate appearance changes did not meet bounded visual criteria.",candidates});
      } catch (error) {if(!cancelled)studioReport({status:`${manualAppearance&&appliedAppearance.current===appearanceKey?"User appearance applied; optional self-review unavailable":"Self-review unavailable"}: ${error instanceof Error?error.message:"unknown error"}`,body});}
      finally {for(const t of created)t.dispose();for(const m of inspectionMaterials)m.dispose();target.dispose();}
    };
    timer=window.setTimeout(()=>void run(),delay);
    return()=>{cancelled=true;if(timer!==undefined)window.clearTimeout(timer);};
  },[prepared,selfMaterials,gl,gltf.parser,studioEnabled,studioContext,studioRequest,studioPreference,studioReport,localAtlasUrl,restoreStyle,studioProfile,studioSaved,studioKey,appearanceKey,selfStudio?.enabled]);

  // Optional user-selected atlas for compatible UVs. Cloned materials only;
  // original GLB textures and cached shared material objects are never mutated.
  useEffect(() => {
    if (!localAtlasUrl?.startsWith("blob:")) return;
    let disposed=false; let texture:THREE.Texture|undefined;
    const old=new Map<THREE.MeshStandardMaterial,THREE.Texture>();
    new THREE.TextureLoader().load(localAtlasUrl, loaded=>{
      if(disposed){loaded.dispose();return;} texture=loaded;loaded.colorSpace=THREE.SRGBColorSpace;loaded.flipY=false;
      prepared.scene.traverse(obj=>{const mesh=obj as THREE.Mesh;if(!mesh.isMesh)return;for(const material of Array.isArray(mesh.material)?mesh.material:[mesh.material]){
        const mat=material as THREE.MeshStandardMaterial;if(mat.map){old.set(mat,mat.map);mat.map=loaded;mat.needsUpdate=true;}
      }});
    },undefined,()=>{/* Keep authored material if the local atlas cannot load. */});
    return()=>{disposed=true;for(const [mat,map] of old){mat.map=map;mat.needsUpdate=true;}texture?.dispose();};
  },[prepared,localAtlasUrl]);

  // Undo the previous frame's additive rotation before the mixer evaluates again.
  // This also protects bones not keyed in the current clip from accumulating offsets.
  const additive = useMemo(() => new Map<THREE.Object3D, THREE.Quaternion>(), [prepared]);
  const smoothedOffsets = useMemo(() => new Map<string, number[]>(), [prepared]);
  const receivedAt = useRef(0);
  useEffect(() => { receivedAt.current = performance.now(); }, [embodiment]);
  const coreMotion = embodiment?.ok === true && embodiment.execution_authority === false &&
    embodiment.motion?.schema === "SarahMemory.avatar.visual_motion.v1" && embodiment.motion.execution_authority === false;
  const clipNames = (gltf.animations || []).map(clip => clip.name);
  const coreBase = coreMotion && pose === "stand" && gesture === "none";
  const hintedClip = coreBase && typeof embodiment?.motion?.clip_hint === "string"
    ? clipNames.find(name => name.toLowerCase() === embodiment.motion!.clip_hint!.toLowerCase()) : undefined;
  const manualMotion = selfStudio?.motion && gesture !== "walk" && pose !== "walk" && gesture !== "wave" && pose !== "wave" && !speaking &&
    ([...BODY_MOTION_CLIPS,"R32_Breathe","R32_Nod","R32_LookAround","R32_HandFlex","R32_Stretch"] as string[]).includes(selfStudio.motion)
    ? clipNames.find(n=>n===selfStudio.motion) : undefined;
  const rideClip = riding && prepared.clipsByName.has("r35_ride") ? "R35_Ride" : undefined;
  const selectedClip = rideClip || manualMotion || hintedClip || selectAvatarClip(clipNames, coreBase ? {} : {pose, gesture, speaking, listening, thinking, expression, currentAction});
  const activeAction = useRef<THREE.AnimationAction | null>(null);
  const [activeClipName, setActiveClipName] = useState("");
  const hintedPlanId=!manualMotion&&hintedClip?embodiment?.motion?.id:undefined;
  useEffect(() => {
    const mixer = prepared.mixer;
    const clip = selectedClip && prepared.clipsByName.get(selectedClip.toLowerCase());
    if (!mixer || !clip) { setActiveClipName(""); return; }
    const play = (next: THREE.AnimationClip, once: boolean) => {
      const old = activeAction.current;
      const action = mixer.clipAction(next);
      if (old && old !== action) old.fadeOut(0.24);
      action.reset().setEffectiveTimeScale(1).setEffectiveWeight(1);
      action.setLoop(once ? THREE.LoopOnce : THREE.LoopRepeat, once ? 1 : Infinity);
      action.clampWhenFinished = once;
      if (old && old !== action) action.fadeIn(0.24);
      action.play();
      activeAction.current = action;
      setActiveClipName(next.name);
    };
    const once = !rideClip && (Boolean(manualMotion) || /wave|shrug|agree|checkout|bow|cheer|R32_Nod|R32_LookAround|R32_HandFlex|R32_Stretch/i.test(clip.name));
    play(clip, once);
    for (const [joint, base] of additive) joint.quaternion.copy(base);
    additive.clear();
    mixer.update(0); // apply initial authored pose before the next frame
    const finished = (event: {action: THREE.AnimationAction}) => {
      if (event.action !== activeAction.current) return;
      const idle = selectAvatarClip((gltf.animations || []).map(c => c.name), {});
      const next = idle && prepared.clipsByName.get(idle.toLowerCase());
      if (next && next !== clip) play(next, false);
      else if (next && manualMotion) play(next, false);
    };
    mixer.addEventListener("finished", finished);
    return () => { mixer.removeEventListener("finished", finished); };
  }, [prepared, selectedClip, gltf.animations, hintedPlanId, manualMotion, rideClip, selfStudio?.motionRequest]);
  useEffect(() => () => { activeAction.current = null; }, [prepared]);
  useEffect(() => {
    onRigStatus?.({riderSupported:prepared.clipsByName.has("r35_ride"),assetUrl:url,clip: activeClipName, clips: prepared.clipsByName.size, morphs: prepared.morphs,
      mapped: prepared.mapped, meshes: prepared.meshes, texturePreview});
  }, [onRigStatus, activeClipName, prepared, texturePreview, url]);

  const fit = useMemo(() => {
    const box = new THREE.Box3().setFromObject(prepared.scene);
    const size = new THREE.Vector3();
    const center = new THREE.Vector3();
    box.getSize(size);
    box.getCenter(center);

    // Ground the avatar by its lowest exported point, not by vertical center.
    // Centering by Y made the AvatarPanel floor/stage and body read as two
    // separated layers on some builds.  This keeps boots/stage visually locked.
    const height = Math.max(size.y || 1, 0.1);
    const heightTarget = bodyProfile?.height_m && bodyProfile.height_m > 0 ? bodyProfile.height_m : 1.68;
    const baseScale = height > 0 ? Math.min(1.78, 3.05 / height) : 1;
    const humanScaleCorrection = THREE.MathUtils.clamp(1.68 / heightTarget, 0.88, 1.14);
    const bottomY = Number.isFinite(box.min.y) ? box.min.y : 0;

    return { center, bottomY, height, width:size.x, depth:size.z, scale: worldHeight ? worldHeight / height : baseScale * humanScaleCorrection };
  }, [prepared.scene, bodyProfile?.height_m, worldHeight]);

  const portraitCamera=useThree(state=>state.camera);
  const portraitControls=useThree(state=>state.controls) as unknown as ({target:THREE.Vector3;update:()=>void;saveState?:()=>void;addEventListener:(type:"start",listener:()=>void)=>void;removeEventListener:(type:"start",listener:()=>void)=>void})|null;
  const portraitSize=useThree(state=>state.size);
  const portraitManual=useRef(false);
  useLayoutEffect(()=>{portraitManual.current=false;},[url,worldHeight]);
  useEffect(()=>{if(worldHeight||!portraitControls)return;const mark=()=>{portraitManual.current=true;};portraitControls.addEventListener("start",mark);return()=>portraitControls.removeEventListener("start",mark);},[portraitControls,worldHeight]);
  useLayoutEffect(()=>{
    if(worldHeight||portraitManual.current||!(portraitCamera instanceof THREE.PerspectiveCamera)||!portraitControls||!portraitSize.width||!portraitSize.height)return;
    const frame=avatarPortraitFrame(fit.height*fit.scale,fit.width*fit.scale,fit.depth*fit.scale,avatarOffsetY,portraitSize.width/portraitSize.height,portraitCamera.fov);
    portraitCamera.position.set(0,frame.target,frame.distance);portraitControls.target.set(0,frame.target,0);portraitCamera.lookAt(portraitControls.target);portraitCamera.updateProjectionMatrix();portraitControls.update();portraitControls.saveState?.();
  },[url,worldHeight,portraitCamera,portraitControls,portraitSize.width,portraitSize.height,fit,avatarOffsetY]);

  const setMorph = useCallback(
    (name: string, value: number) => {
      const v = THREE.MathUtils.clamp(value, 0, 1);
      const aliases = [name, name.toLowerCase(), name.replace("_", "."), name.replace("_", ""), name.replace(".", "_")];
      for (const mesh of prepared.morphMeshes) {
        const dict = (mesh as any).morphTargetDictionary as Record<string, number> | undefined;
        const influences = (mesh as any).morphTargetInfluences as number[] | undefined;
        if (!dict || !influences) continue;
        let index: number | undefined;
        for (const key of aliases) {
          if (typeof dict[key] === "number") {
            index = dict[key];
            break;
          }
        }
        if (typeof index === "number") {
          influences[index] = /blink|eyesclosed/i.test(name) ? v : THREE.MathUtils.lerp(influences[index] ?? 0, v, 0.38);
        }
      }
    },
    [prepared.morphMeshes]
  );

  const setMorphAny = useCallback(
    (names: string[], value: number) => {
      for (const n of names) setMorph(n, value);
    },
    [setMorph]
  );

  const bone = useCallback((...names: string[]) => {
    for (const name of names) {
      const found = prepared.bones[name] || prepared.bones[name.toLowerCase()];
      if (found) return found;
    }
    return null;
  }, [prepared.bones]);

  useFrame((state, delta) => {
    const t = state.clock.elapsedTime;
    // Embedded skeletal animation owns the joints while a clip is active.
    for (const [joint, base] of additive) joint.quaternion.copy(base);
    additive.clear();
    prepared.mixer?.update(Math.min(Math.max(delta, 0), 0.1));
    const packetAge = Math.max(0, (performance.now() - receivedAt.current) / 1000);
    const live = coreMotion && packetAge < 3 ? embodiment : null;
    const physical = live?.parameters;
    const bounded = (value: unknown, limit: number) => typeof value === "number" && Number.isFinite(value) ? THREE.MathUtils.clamp(value, -limit, limit) : 0;
    const authoredMotion = Boolean(activeAction.current && prepared.mixer);
    const mediaState=useSarahStore.getState();
    const dance=(!live?.motion||live.motion.context==="idle"||live.motion.context==="rest")&&mediaDance&&mediaState.mediaMusicPlaying&&!mediaState.isTyping&&!speaking&&!listening&&!thinking&&!riding&&(pose==="stand"||pose==="idle")&&gesture==="none"&&!manualMotion&&!rideClip&&!document.hidden&&!reducedMusicMotion.current;
    const rhythm=getMediaMusicRhythm();
    const bpm=rhythm&&rhythm.bpm>=50&&rhythm.bpm<=200&&performance.now()-rhythm.beatAt<5000?rhythm.bpm:0;
    const phase=bpm&&rhythm?.beatAt ? (performance.now()-rhythm.beatAt)/1000*bpm/60*Math.PI*2 : t*2.4;
    const danceStrength=dance?(bpm?Math.min(1,.35+(rhythm?.energy||0)):0.45):0;
    const danceOffsets = () => {
      if(!danceStrength)return;
      const pulse=Math.sin(phase*.5)*danceStrength;
      const nod=Math.cos(phase)*danceStrength;
      const entries:[THREE.Object3D|null,number,number][]=[
        [bone("spine.03","spine.003"),nod*.035,pulse*.12], [bone("head","spine.005"),nod*.075,-pulse*.045],
        [bone("upper_arm.L","upper_arm_l"),pulse*.06,pulse*.11], [bone("upper_arm.R","upper_arm_r"),-pulse*.06,pulse*.11],
        [bone("forearm.L","forearm_l"),0,pulse*.06], [bone("forearm.R","forearm_r"),0,pulse*.06]];
      for(const [joint,x,z] of entries){if(!joint||joint.type!=="Bone")continue;if(!additive.has(joint))additive.set(joint,joint.quaternion.clone());joint.quaternion.multiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(x,0,z))).normalize();}
    };

    const walking = pose === "walk" || gesture === "walk";
    const turningLeft = pose === "turn_left" || gesture === "turn_left";
    const turningRight = pose === "turn_right" || gesture === "turn_right";
    const waving = pose === "wave" || gesture === "wave";

    if (groupRef.current) {
      groupRef.current.position.y = avatarOffsetY; // grounded; no whole-body floating/bouncing

      const targetYaw = lookAt ? THREE.MathUtils.clamp(lookAt.x * 0.04, -0.12, 0.12) : 0;
      const idleYaw = Math.sin(t * 0.35) * 0.035;
      const turnYaw = turningLeft ? -0.34 : turningRight ? 0.34 : 0;
      const idleRoll = Math.sin(t * 0.48 + 0.4) * 0.012;
      const idlePitch = Math.sin(t * 0.62 + 1.3) * 0.010;
      groupRef.current.rotation.y = THREE.MathUtils.lerp(groupRef.current.rotation.y, rideClip?0:targetYaw + idleYaw + turnYaw, 0.045);
      groupRef.current.rotation.z = THREE.MathUtils.lerp(groupRef.current.rotation.z, authoredMotion ? 0 : idleRoll, 0.04);
      groupRef.current.rotation.x = THREE.MathUtils.lerp(groupRef.current.rotation.x, authoredMotion ? 0 : idlePitch, 0.04);
    }

    // Face: more natural blink cadence, jaw cadence, subtle asymmetry, and calmer idle life.
    const blinkPulse=visualBlink(t);
    let blinkLeft=blinkPulse, blinkRight=blinkPulse;
    const jawIdle = speaking ? 0.14 : 0.0;
    const jawSpeech = speaking ? (0.08 + Math.abs(Math.sin(t * 8.4)) * 0.36 + Math.abs(Math.sin(t * 4.7 + 0.4)) * 0.14) : 0.0;
    let jaw = THREE.MathUtils.clamp(jawIdle + jawSpeech, 0, 0.72);
    if (speaking && speechStartTime && speechCues.length) {
      const elapsed = Date.now() - speechStartTime;
      let cue = 0;
      // Interpolate the bounded, timestamped amplitude cues; no invented phonemes.
      if (elapsed>=0) for (let i=0;i<Math.min(speechCues.length,10000);i++) {
        const entry=speechCues[i];if(!Number.isFinite(entry.t)||!Number.isFinite(entry.v)||entry.t<0)continue;
        if(entry.t>elapsed)break;
        cue=entry.v;const next=speechCues[i+1];
        if(next&&Number.isFinite(next.t)&&Number.isFinite(next.v)&&next.t>entry.t&&elapsed<next.t){cue=THREE.MathUtils.lerp(entry.v,next.v,(elapsed-entry.t)/(next.t-entry.t));break;}
        if(!next&&elapsed>entry.t+180)cue=0;
      }
      jaw = THREE.MathUtils.clamp(cue, 0, 1);
    }
    if (physical) {
      const blinkAt = live?.motion?.blink_in;
      const blinkAge = typeof blinkAt === "number" ? packetAge - blinkAt : -1;
      const coreBlink = blinkAge >= 0 && blinkAge < 0.24 ? Math.sin(Math.PI * blinkAge / 0.24) ** 2 : 0;
      blinkLeft = Math.max(blinkLeft, coreBlink, bounded(physical.blink_left, 1));
      blinkRight = Math.max(blinkRight, coreBlink, bounded(physical.blink_right, 1));
      if (!speaking || !speechCues.length) jaw = Math.max(jaw, bounded(physical.jaw_open, 1));
    }
    const smile = /happy|joy|success|trust|hello|approval|soft|friendly/i.test(expression) ? 0.72 : speaking ? 0.14 : 0.05;
    const thermalFrown = live?.thermal?.execution_authority === false && live.thermal.visual_cue === "thermal_concern" ? (live.thermal.status === "hot" ? 0.35 : 0.16) : 0;
    const frown = Math.max(thermalFrown, /sad|worried|concerned|frustrated|angry|anger/i.test(expression) ? 0.58 : 0);
    const brows = listening || thinking || /thinking|pondering|wondering|surprise/i.test(expression) ? 0.42 : 0.07;
    setMorphAny(["Blink_L", "blinkLeft", "Blink.Left"], blinkLeft);
    setMorphAny(["Blink_R", "blinkRight", "Blink.Right"], blinkRight);
    setMorphAny(["BlinkBoth", "Blink", "EyesClosed"], Math.min(blinkLeft, blinkRight) * 0.35);
    setMorphAny(["JawOpen", "jawOpen", "MouthOpen"], jaw);
    setMorphAny(["Smile", "MouthSmile"], smile);
    setMorphAny(["Frown", "MouthFrown"], frown);
    setMorphAny(["BrowsUp", "BrowRaise"], Math.max(brows, bounded(physical?.brow_left, 1), bounded(physical?.brow_right, 1)));
    setMorphAny(["Squint_L", "Squint_R"], thinking ? 0.12 : 0.0);
    setMorphAny(["MouthWide"], speaking ? 0.10 + Math.abs(Math.sin(t * 6.2)) * 0.16 : 0.0);

    // CORE-owned additive visual motion over the authored base pose. The original
    // quaternions are restored on the next frame; no accumulating rotation drift.
    if (authoredMotion) {
      const motion = live?.motion;
      if (!rideClip && !manualMotion && motion && pose === "stand" && gesture === "none" && motion.context !== "paused") {
        const elapsed = bounded(motion.elapsed, 30) + packetAge;
        const duration = Math.max(0.5, bounded(motion.duration, 8));
        const phase = THREE.MathUtils.clamp(elapsed / duration, 0, 1);
        const envelope = Math.sin(Math.PI * phase) ** 2 * (elapsed < duration ? 1 : 0);
        const strength = THREE.MathUtils.clamp(bounded(motion.strength, 1), 0, 1);
        const oscillation = /^(wave|nod|shake|hand_flex)$/.test(motion.name) ? 0.55 + 0.45 * Math.sin(phase * Math.PI * 6) : 1;
        const targets: Record<string, number[]> = {};
        const allowed = /^(head|chest|(?:shoulder|upper_arm|forearm|hand)\.[LR]|f_(?:index|middle|ring|pinky)\.01\.[LR])$/;
        // An authored gesture owns its body joints while it is playing.
        // Do not stack an equivalent procedural wave/bow/etc. over the clip.
        const authoredGesture = Boolean(hintedClip && activeAction.current?.getClip().name === hintedClip);
        for (const [name, angles] of Object.entries(motion.joints || {})) {
          if (authoredGesture || !allowed.test(name) || !Array.isArray(angles) || angles.length !== 3) continue;
          targets[name] = angles.map(value => bounded(value, 35) * envelope * strength * oscillation);
        }
        const head = targets.head || (targets.head = [0,0,0]);
        head[0] += bounded(physical?.head_pitch, 12) - bounded(physical?.gaze_y, 1) * 5;
        head[1] += bounded(physical?.head_yaw, 16) + bounded(physical?.gaze_x, 1) * 8;
        head[2] += bounded(physical?.head_roll, 10);
        const chest = targets.chest || (targets.chest = [0,0,0]);
        chest[0] += bounded(physical?.breath, 2) * 2;
        chest[2] += bounded(physical?.idle_sway, 1) * 3;
        for (const side of ["L", "R"]) {
          const key = `shoulder.${side}`;
          const shoulder = targets[key] || (targets[key] = [0,0,0]);
          shoulder[2] += bounded(side === "L" ? physical?.shoulder_left : physical?.shoulder_right, 1) * (side === "L" ? -6 : 6);
        }
        // Ease context changes rather than snapping between two gesture profiles.
        const alpha = 1 - Math.exp(-8 * Math.min(Math.max(delta, 0), 0.1));
        for (const name of new Set([...Object.keys(targets), ...smoothedOffsets.keys()])) {
          const prior = smoothedOffsets.get(name) || [0,0,0];
          const target = targets[name] || [0,0,0];
          const next = prior.map((value, i) => THREE.MathUtils.lerp(value, bounded(target[i], 35), alpha));
          if (!targets[name] && next.every(value => Math.abs(value) < 0.05)) smoothedOffsets.delete(name);
          else smoothedOffsets.set(name, next);
        }
        // Use avatar-space axes and convert through the actual parent world rotation.
        // This accommodates the different bone-local axes on the two supplied rigs.
        const groupQ = groupRef.current?.getWorldQuaternion(new THREE.Quaternion()) || new THREE.Quaternion();
        const jointOrder = (name: string) => name === "chest" ? 0 : name.startsWith("shoulder") ? 1 : name.startsWith("upper_arm") ? 2 : name.startsWith("forearm") ? 3 : name.startsWith("hand.") ? 4 : 5;
        for (const [name, angles] of [...smoothedOffsets.entries()].sort((a,b) => jointOrder(a[0]) - jointOrder(b[0]))) {
          const joint = name === "head" ? bone("head", "spine.005") : name === "chest" ? bone("spine.03", "spine.003") : bone(name);
          if (!joint || joint.type !== "Bone" || !joint.parent) continue;
          additive.set(joint, joint.quaternion.clone());
          const rotation = new THREE.Quaternion().setFromEuler(new THREE.Euler(...angles.map(value => THREE.MathUtils.degToRad(bounded(value,35))) as [number,number,number]));
          const parentQ = joint.parent.getWorldQuaternion(new THREE.Quaternion());
          const local = parentQ.clone().invert().multiply(groupQ).multiply(rotation).multiply(groupQ.clone().invert()).multiply(parentQ);
          joint.quaternion.premultiply(local).normalize();
        }
      } else {
        // Stop applying offsets immediately on an expired packet or explicit pose.
        smoothedOffsets.clear();
      }
      if(!live?.motion || (live.motion.context==="idle"&&!live.motion.clip_hint&&/^(relaxed|look_left|look_right|weight_shift|stretch|hand_flex|head_tilt|idle|breathe)$/.test(live.motion.name)) || (live.motion.context==="rest"&&live.motion.name==="rest"))danceOffsets();
      return;
    }

    // v9.0.12: governed visual motion is enabled for the true GLB runtime.
    // The Blender patch binds neon, facial, and hair detail layers to Sarah_Rig
    // with explicit vertex groups, so small skeletal motion no longer tears the
    // suit lines or hair away from the body.  This remains AvatarPanel visual
    // motion only; it does not authorize MSDC or physical robot movement.
    const head = bone("head", "spine.005");
    const neck = bone("neck", "spine.004");
    const spine01 = bone("spine.01", "spine_01", "spine.001");
    const spine02 = bone("spine.02", "spine_02", "spine.002");
    const spine03 = bone("spine.03", "spine_03", "spine.003");
    const eyeL = bone("eye.L", "eye_l", "eye.left");
    const eyeR = bone("eye.R", "eye_r", "eye.right");
    const hairRoot = bone("hair_root", "hair.root");
    const hair01 = bone("hair.01", "hair_01");
    const hair02 = bone("hair.02", "hair_02");
    const hair03 = bone("hair.03", "hair_03");
    const upperArmL = bone("upper_arm.L", "upper_arm_l");
    const upperArmR = bone("upper_arm.R", "upper_arm_r");
    const forearmL = bone("forearm.L", "forearm_l");
    const forearmR = bone("forearm.R", "forearm_r");
    const thighL = bone("thigh.L", "thigh_l");
    const thighR = bone("thigh.R", "thigh_r");
    const shinL = bone("shin.L", "shin_l");
    const shinR = bone("shin.R", "shin_r");

    const saccadeX = Math.sin(t * 0.83) * 0.008 + Math.sin(t * 2.63 + 1.1) * 0.004;
    const saccadeY = Math.cos(t * 0.67 + 0.3) * 0.006 + Math.sin(t * 1.91 + 0.9) * 0.003;
    const lookX = (lookAt ? THREE.MathUtils.clamp(lookAt.x * 0.08, -0.18, 0.18) : THREE.MathUtils.clamp(mouseTarget.x * 0.12, -0.16, 0.16)) + saccadeX;
    const lookY = (lookAt ? THREE.MathUtils.clamp((lookAt.y - 1.45) * 0.08, -0.10, 0.10) : THREE.MathUtils.clamp(mouseTarget.y * 0.06, -0.08, 0.08)) + saccadeY;
    const focusBoost = listening || thinking ? 0.035 : 0.0;

    if (head) {
      head.rotation.y = THREE.MathUtils.lerp(head.rotation.y, lookX + Math.sin(t * 0.42) * 0.018, 0.08);
      head.rotation.x = THREE.MathUtils.lerp(head.rotation.x, -lookY + focusBoost, 0.08);
    }
    if (neck) {
      neck.rotation.y = THREE.MathUtils.lerp(neck.rotation.y, lookX * 0.36, 0.07);
      neck.rotation.x = THREE.MathUtils.lerp(neck.rotation.x, -lookY * 0.32, 0.07);
    }
    if (spine01) spine01.rotation.x = THREE.MathUtils.lerp(spine01.rotation.x, Math.sin(t * 1.08) * 0.010, 0.06);
    if (spine02) spine02.rotation.z = THREE.MathUtils.lerp(spine02.rotation.z, Math.sin(t * 0.72) * 0.008, 0.06);
    if (spine03) spine03.rotation.y = THREE.MathUtils.lerp(spine03.rotation.y, lookX * 0.18, 0.05);

    for (const eye of [eyeL, eyeR]) {
      if (!eye) continue;
      eye.rotation.y = THREE.MathUtils.lerp(eye.rotation.y, lookX * 1.8, 0.18);
      eye.rotation.x = THREE.MathUtils.lerp(eye.rotation.x, -lookY * 1.4, 0.18);
    }

    const torsoSway = Math.sin(t * 0.58) * 0.022 + Math.sin(t * 1.22 + 0.8) * 0.010;
    const hairSway = Math.sin(t * 1.05) * 0.030 + Math.sin(t * 1.92 + 0.5) * 0.015 + torsoSway * 0.7 + lookX * 0.18;
    const hairLift = Math.sin(t * 0.92 + 0.2) * 0.020 + (walking ? Math.sin(t * 5.2) * 0.010 : 0);
    if (hairRoot) {
      hairRoot.rotation.z = THREE.MathUtils.lerp(hairRoot.rotation.z, hairSway * 0.20, 0.045);
      hairRoot.rotation.x = THREE.MathUtils.lerp(hairRoot.rotation.x, hairLift * 0.12, 0.04);
      hairRoot.rotation.y = THREE.MathUtils.lerp(hairRoot.rotation.y, lookX * 0.08, 0.04);
    }
    if (hair01) {
      hair01.rotation.z = THREE.MathUtils.lerp(hair01.rotation.z, hairSway * 0.40, 0.05);
      hair01.rotation.x = THREE.MathUtils.lerp(hair01.rotation.x, hairLift * 0.18, 0.045);
    }
    if (hair02) {
      hair02.rotation.z = THREE.MathUtils.lerp(hair02.rotation.z, hairSway * 0.68, 0.055);
      hair02.rotation.x = THREE.MathUtils.lerp(hair02.rotation.x, hairLift * 0.24, 0.05);
    }
    if (hair03) {
      hair03.rotation.z = THREE.MathUtils.lerp(hair03.rotation.z, hairSway * 0.96, 0.06);
      hair03.rotation.x = THREE.MathUtils.lerp(hair03.rotation.x, hairLift * 0.30, 0.055);
    }

    prepared.semanticObjects.hair.forEach((obj, idx) => {
      const phase = idx * 0.37;
      obj.rotation.z = THREE.MathUtils.lerp(obj.rotation.z, Math.sin(t * 1.05 + phase) * 0.012 + Math.sin(t * 2.1 + phase) * 0.006 + lookX * 0.014, 0.025);
      obj.rotation.x = THREE.MathUtils.lerp(obj.rotation.x, Math.cos(t * 0.88 + phase) * 0.005 + hairLift * 0.08, 0.02);
    });
    prepared.semanticObjects.iris.forEach((obj) => {
      obj.rotation.y = THREE.MathUtils.lerp(obj.rotation.y, lookX * 0.55, 0.16);
      obj.rotation.x = THREE.MathUtils.lerp(obj.rotation.x, -lookY * 0.42, 0.16);
    });

    if (waving) {
      if (upperArmR) upperArmR.rotation.z = THREE.MathUtils.lerp(upperArmR.rotation.z, -0.82, 0.09);
      if (forearmR) forearmR.rotation.z = THREE.MathUtils.lerp(forearmR.rotation.z, -0.55 + Math.sin(t * 7.0) * 0.24, 0.12);
    } else {
      if (upperArmR) upperArmR.rotation.z = THREE.MathUtils.lerp(upperArmR.rotation.z, Math.sin(t * 0.55) * 0.010 - torsoSway * 0.18, 0.04);
      if (forearmR) forearmR.rotation.z = THREE.MathUtils.lerp(forearmR.rotation.z, 0, 0.05);
    }
    if (upperArmL) upperArmL.rotation.z = THREE.MathUtils.lerp(upperArmL.rotation.z, Math.sin(t * 0.50 + 0.8) * 0.010 + torsoSway * 0.18, 0.04);
    if (forearmL) forearmL.rotation.z = THREE.MathUtils.lerp(forearmL.rotation.z, 0, 0.05);

    if (walking) {
      const walk = Math.sin(t * 5.4);
      if (thighL) thighL.rotation.x = THREE.MathUtils.lerp(thighL.rotation.x, walk * 0.20, 0.10);
      if (thighR) thighR.rotation.x = THREE.MathUtils.lerp(thighR.rotation.x, -walk * 0.20, 0.10);
      if (shinL) shinL.rotation.x = THREE.MathUtils.lerp(shinL.rotation.x, Math.max(0, -walk) * 0.18, 0.10);
      if (shinR) shinR.rotation.x = THREE.MathUtils.lerp(shinR.rotation.x, Math.max(0, walk) * 0.18, 0.10);
    } else {
      for (const legBone of [thighL, thighR, shinL, shinR]) {
        if (legBone) legBone.rotation.x = THREE.MathUtils.lerp(legBone.rotation.x, 0, 0.05);
      }
    }
    danceOffsets();
  });

  return (
    <>
      {useRuntimeStage && prepared.stageScene.children.length > 0 && (
        <group position={[0, stageOffsetY, 0]} scale={fit.scale}>
          <primitive object={prepared.stageScene} position={[-fit.center.x, -fit.bottomY, -fit.center.z]} />
        </group>
      )}
      <group ref={groupRef} position={[0, avatarOffsetY, 0]} scale={fit.scale}>
        <primitive object={prepared.scene} position={[-fit.center.x, -fit.bottomY, -fit.center.z]} />
      </group>
    </>
  );
}

/* -----------------------------
   Video “Hologram Sprite”
   - useful while backend generates real rigs/models
------------------------------ */
function VideoSpriteAvatar({ url }: { url: string }) {
  const meshRef = useRef<THREE.Mesh>(null);

  const texture = useMemo(() => {
    const video = document.createElement("video");
    video.src = url;
    video.muted = true;
    video.loop = true;
    video.playsInline = true;
    video.autoplay = true;
    video.crossOrigin = "anonymous";
    video.play().catch(() => {});
    const tex = new THREE.VideoTexture(video);
    tex.colorSpace = THREE.SRGBColorSpace;
    return tex;
  }, [url]);

  useFrame(({ camera }) => {
    if (!meshRef.current) return;
    // billboard toward camera
    meshRef.current.quaternion.copy(camera.quaternion);
  });

  return (
    <mesh ref={meshRef} position={[0, -0.6, 0]}>
      <planeGeometry args={[2.1, 3.2]} />
      <meshBasicMaterial map={texture} transparent opacity={0.95} />
    </mesh>
  );
}

/* -----------------------------
   Camera Controller
------------------------------ */
function CameraController({world=false}:{world?:boolean}) {
  const { camera } = useThree();
  useEffect(() => {
    if(world){camera.position.set(0,5,8);camera.lookAt(0,0,0);}else{camera.position.set(0,0.3,4.0);camera.lookAt(0,-0.05,0);}
  }, [camera,world]);
  return null;
}

// The wheel belongs to the active WebGL canvas, not the parent panel or a
// previously mounted 2D/3D surface. Keep Drei's orbit and touch gestures, but
// handle wheel dolly locally exactly once (before its native bubble listener).
type ViewportZoomControls = {
  target: THREE.Vector3; enabled: boolean; enableZoom: boolean;
  minDistance: number; maxDistance: number; zoomSpeed: number;
  update: () => void; dispatchEvent: (event: {type: "start" | "end"}) => void;
};
function viewportWheelDistance(distance:number, delta:number, mode:number, speed:number, min:number, max:number):number {
  if(!Number.isFinite(distance)||distance<=0||!Number.isFinite(delta)||!Number.isFinite(speed)||delta===0)return distance;
  // One ordinary 100px wheel notch changes radius by about 4.5%, not 25%.
  const pixels=THREE.MathUtils.clamp(delta*(mode===1?16:mode===2?240:1),-120,120);
  return THREE.MathUtils.clamp(distance*Math.exp(pixels*.00045*Math.max(0,speed)),min,max);
}
function bindViewportWheel(canvas:HTMLCanvasElement,camera:THREE.Camera,controls:ViewportZoomControls,invalidate:()=>void):()=>void {
  const offset=new THREE.Vector3();
  let remaining=0,frame:number|null=null,lastTime:number|null=null,active=false,disposed=false;
  const finish=()=>{
    if(frame!==null)cancelAnimationFrame(frame);
    frame=null;lastTime=null;remaining=0;
    if(active){active=false;controls.dispatchEvent({type:"end"});}
  };
  const animate=(now:number)=>{
    frame=null;
    if(disposed||!controls.enabled||!controls.enableZoom){finish();return;}
    offset.copy(camera.position).sub(controls.target);
    const distance=offset.length();
    if(!Number.isFinite(distance)||distance<=0){finish();return;}
    // Ease in log-distance using elapsed time, independent of refresh rate.
    // Re-read the live target each frame so following a moving citizen is safe.
    const dt=lastTime===null?1000/60:THREE.MathUtils.clamp(now-lastTime,0,50);
    lastTime=now;
    const step=Math.abs(remaining)<.0001?remaining:remaining*(1-Math.exp(-dt/95));
    const next=THREE.MathUtils.clamp(distance*Math.exp(step),controls.minDistance,controls.maxDistance);
    if(next!==distance){
      camera.position.copy(controls.target).addScaledVector(offset,next/distance);
      controls.update();
      invalidate();
    }
    remaining-=step;
    if(Math.abs(remaining)<1e-10||next===controls.minDistance&&remaining<0||next===controls.maxDistance&&remaining>0){finish();return;}
    frame=requestAnimationFrame(animate);
  };
  const wheel=(event:WheelEvent)=>{
    if(disposed||!controls.enabled||!controls.enableZoom||!Number.isFinite(event.deltaY)||event.deltaY===0)return;
    offset.copy(camera.position).sub(controls.target);
    const distance=offset.length();
    if(!Number.isFinite(distance)||distance<=0)return;
    const goal=THREE.MathUtils.clamp(distance*Math.exp(remaining),controls.minDistance,controls.maxDistance);
    const next=viewportWheelDistance(goal,event.deltaY,event.deltaMode,controls.zoomSpeed,controls.minDistance,controls.maxDistance);
    if(!Number.isFinite(next))return;
    event.preventDefault();
    event.stopImmediatePropagation();
    // Limit a burst of wheel events to avoid a large delayed zoom jump.
    remaining=THREE.MathUtils.clamp(Math.log(next/distance),-.18,.18);
    if(Math.abs(remaining)<1e-10){finish();return;}
    // Notify the existing portrait auto-frame owner before any camera movement.
    if(!active){active=true;controls.dispatchEvent({type:"start"});}
    if(frame===null){frame=requestAnimationFrame(animate);invalidate();}
  };
  // Manual drag/pinch takes priority over any queued wheel animation.
  const pointerDown=()=>finish();
  canvas.addEventListener("wheel",wheel,{capture:true,passive:false});
  canvas.addEventListener("pointerdown",pointerDown,true);
  return()=>{
    disposed=true;
    canvas.removeEventListener("wheel",wheel,true);
    canvas.removeEventListener("pointerdown",pointerDown,true);
    finish();
  };
}
function ViewportOrbitControls({world=false,mesh,pan}:{world?:boolean;mesh:boolean;pan:boolean}) {
  const gl=useThree(state=>state.gl),camera=useThree(state=>state.camera),invalidate=useThree(state=>state.invalidate);
  const controls=useThree(state=>state.controls) as unknown as ViewportZoomControls|null;
  const target=useMemo<[number,number,number]|undefined>(()=>world?[0,0,0]:mesh?undefined:[0,-.22,0],[world,mesh]);
  useLayoutEffect(()=>{
    if(!controls)return;
    return bindViewportWheel(gl.domElement,camera,controls,invalidate);
  },[gl,camera,controls,invalidate]);
  return <OrbitControls
    makeDefault
    domElement={gl.domElement}
    enablePan={pan}
    enableZoom={true}
    minDistance={world?2:mesh?1.4:2.45}
    maxDistance={world?350:mesh?40:8}
    enableRotate={mesh}
    maxPolarAngle={world?Math.PI*.48:Math.PI}
    enableDamping={true}
    dampingFactor={0.08}
    target={target}
  />;
}

function WorldResolution({ mode, adaptive, scaleCeiling=1, pixelExact=false }: { mode: WorldResolutionMode; adaptive: boolean;scaleCeiling?:number;pixelExact?:boolean }) {
  const setDpr = useThree(s => s.setDpr);
  const base = Math.max(.5,worldDpr(pixelExact?"native":mode, typeof window === "undefined" ? 1 : window.devicePixelRatio)*(!pixelExact&&adaptive&&mode!=="native"?scaleCeiling:1));
  const governor = useMemo(() => new ResolutionGovernor(base), [base, mode, adaptive,pixelExact]);
  const applied = useRef(base);
  useEffect(() => { applied.current = base; setDpr(base); }, [governor, base, setDpr]);
  useFrame((_, delta) => {
    if (pixelExact || !adaptive || mode === "native") return;
    const next = governor.sample(delta);
    if (next !== applied.current) { applied.current = next; setDpr(next); }
  });
  return null;
}


// REAL-3D is an opt-in presentation pass over the existing World camera.
// It never changes the center camera, simulation, raycasting, SOBJE or API contracts.
type WorldStereoSignal={key:string;pixelAligned:boolean;width:number;height:number};
function prepareWorldStereoEye(center:THREE.PerspectiveCamera,eye:THREE.PerspectiveCamera,offset:number,focus:number,translation:THREE.Matrix4){
 // Parallel optical axes; independently translate the eye and asymmetric frustum.
 eye.copy(center,false);
 translation.makeTranslation(offset,0,0);
 eye.matrixWorld.copy(center.matrixWorld).multiply(translation);
 eye.matrixWorld.decompose(eye.position,eye.quaternion,eye.scale);
 eye.updateMatrix();
 eye.updateMatrixWorld(true);
 eye.projectionMatrix.copy(center.projectionMatrix);
 eye.projectionMatrix.elements[8]+=worldStereoProjectionShift(center.projectionMatrix.elements[0],offset,focus);
 eye.projectionMatrixInverse.copy(eye.projectionMatrix).invert();
}
const WORLD_STEREO_VERTEX=`
 varying vec2 vStereoUV;
 void main(){vStereoUV=uv;gl_Position=vec4(position.xy,0.0,1.0);}
`;
const WORLD_STEREO_FRAGMENT=`
 uniform sampler2D eyeLeft;
 uniform sampler2D eyeRight;
 uniform vec2 outputPixels;
 uniform int pattern;
 uniform bool swapEyes;
 uniform bool calibration;
 varying vec2 vStereoUV;
 void main(){
   // Physical drawing-buffer pixels, top-left origin. No texture interpolation across the eye mask.
   vec2 pixel=floor(vec2(gl_FragCoord.x,outputPixels.y-gl_FragCoord.y));
   float parity=pattern==1?mod(pixel.x,2.0):pattern==2?mod(pixel.x+pixel.y,2.0):mod(pixel.y,2.0);
   bool left=parity<0.5;
   if(swapEyes)left=!left;
   if(calibration){
     // A static, full-brightness rectangle on the left or right, never frame flashing.
     vec2 p=vStereoUV;
     float x=left?0.27:0.73;
     float box=step(abs(p.x-x),0.16)*step(abs(p.y-0.73),0.14);
     gl_FragColor=vec4(vec3(box),1.0);
   }else{
     gl_FragColor=left?texture2D(eyeLeft,vStereoUV):texture2D(eyeRight,vStereoUV);
     #include <tonemapping_fragment>
     #include <colorspace_fragment>
   }
 }
`;
function makeWorldStereoPass(gl:THREE.WebGLRenderer){
 // Output is at native drawing-buffer resolution; eye textures have a separate bounded budget.
 const type=gl.extensions.has("EXT_color_buffer_float")?THREE.HalfFloatType:THREE.UnsignedByteType;
 const makeTarget=()=>new THREE.WebGLRenderTarget(1,1,{type,format:THREE.RGBAFormat,minFilter:THREE.LinearFilter,magFilter:THREE.LinearFilter,depthBuffer:true,stencilBuffer:false,generateMipmaps:false});
 const left=makeTarget(),right=makeTarget();
 const material=new THREE.ShaderMaterial({
   uniforms:{eyeLeft:{value:left.texture},eyeRight:{value:right.texture},outputPixels:{value:new THREE.Vector2(1,1)},pattern:{value:0},swapEyes:{value:false},calibration:{value:false}},
   vertexShader:WORLD_STEREO_VERTEX,fragmentShader:WORLD_STEREO_FRAGMENT,depthTest:false,depthWrite:false,toneMapped:true,
 });
 const geometry=new THREE.PlaneGeometry(2,2),mesh=new THREE.Mesh(geometry,material),scene=new THREE.Scene();
 mesh.frustumCulled=false;scene.add(mesh);
 return {left,right,material,geometry,scene,screen:new THREE.OrthographicCamera(-1,1,1,-1,0,1),eyeL:new THREE.PerspectiveCamera(),eyeR:new THREE.PerspectiveCamera(),translation:new THREE.Matrix4(),
   dispose(){left.dispose();right.dispose();geometry.dispose();material.dispose();}};
}
function worldStereoDisplaySignal(gl:THREE.WebGLRenderer,size:THREE.Vector2):WorldStereoSignal{
 const rect=gl.domElement.getBoundingClientRect(),dpr=window.devicePixelRatio||1;
 const nearInteger=(n:number)=>Math.abs(n-Math.round(n))<.15;
 const pixelAligned=Math.abs(rect.width*dpr-size.x)<.75&&Math.abs(rect.height*dpr-size.y)<.75&&
   nearInteger(rect.left*dpr)&&nearInteger(rect.top*dpr)&&Math.abs((window.visualViewport?.scale??1)-1)<.01;
 // A change in layout, DPR, browser zoom, or window location expires prior user evidence.
 const key=[size.x,size.y,dpr,...[rect.x,rect.y,rect.width,rect.height].map(n=>Math.round(n*100)/100),
   window.screenX,window.screenY,window.screen.width,window.screen.height,window.visualViewport?.scale??1].join(":");
 return {key,pixelAligned,width:size.x,height:size.y};
}
function renderWorldStereoFrame(gl:THREE.WebGLRenderer,scene:THREE.Scene,camera:THREE.PerspectiveCamera,pass:ReturnType<typeof makeWorldStereoPass>,options:{pattern:WorldStereoPattern;swap:boolean;calibration:boolean;firstPerson:boolean;depth:number;convergence:number;focusDistance:number},size:THREE.Vector2,logical:THREE.Vector2,viewport:THREE.Vector4,scissor:THREE.Vector4){
 if(gl.getRenderTarget()!==null)throw new Error("Another render target owns this frame");
 const priorAutoClear=gl.autoClear,priorInfoReset=gl.info.autoReset,priorScissorTest=gl.getScissorTest();
 gl.getViewport(viewport);gl.getScissor(scissor);gl.getSize(logical);
 try{
   gl.autoClear=true;gl.info.autoReset=false;gl.info.reset();
   const u=pass.material.uniforms;
   u.outputPixels.value.copy(size);u.pattern.value=worldStereoPatternIndex(options.pattern);u.swapEyes.value=options.swap;u.calibration.value=options.calibration;
   if(!options.calibration){
     const target=worldStereoTargetSize(size.x,size.y,gl.capabilities.maxTextureSize);
     if(pass.left.width!==target.width||pass.left.height!==target.height){pass.left.setSize(target.width,target.height);pass.right.setSize(target.width,target.height);}
     camera.updateWorldMatrix(true,false);
     const {focus,separation}=worldStereoGeometry({near:camera.near,projectionX:camera.projectionMatrix.elements[0],humanHeight:WORLD_HUMAN_HEIGHT,focusDistance:options.focusDistance,referenceNear:options.firstPerson ? .35 : 1,depthStrength:options.depth,focusScale:options.convergence});
     prepareWorldStereoEye(camera,pass.eyeL,-separation/2,focus,pass.translation);
     prepareWorldStereoEye(camera,pass.eyeR,separation/2,focus,pass.translation);
     gl.setRenderTarget(pass.left);gl.render(scene,pass.eyeL);
     gl.setRenderTarget(pass.right);gl.render(scene,pass.eyeR);
   }
   gl.setRenderTarget(null);gl.setViewport(0,0,logical.x,logical.y);gl.setScissorTest(false);
   gl.render(pass.scene,pass.screen);
 }finally{
   // Restore the mono/scan owner's renderer settings even if the stereo path fails.
   gl.setRenderTarget(null);gl.setViewport(viewport);gl.setScissor(scissor);gl.setScissorTest(priorScissorTest);
   gl.autoClear=priorAutoClear;gl.info.autoReset=priorInfoReset;
 }
}
function WorldStereoCompositor({pattern,swap,calibration,firstPerson,depth,convergence,report,failed}:{
 pattern:WorldStereoPattern;swap:boolean;calibration:boolean;firstPerson:boolean;depth:number;convergence:number;
 report:(value:WorldStereoSignal)=>void;failed:(reason:string)=>void;
}){
 const renderer=useThree(s=>s.gl);
 const pass=useMemo(()=>makeWorldStereoPass(renderer),[renderer]);
 const scratch=useMemo(()=>({size:new THREE.Vector2(),logical:new THREE.Vector2(),viewport:new THREE.Vector4(),scissor:new THREE.Vector4()}),[]);
 const probe=useRef({time:-Infinity,key:""}),fault=useRef(false);
 useEffect(()=>()=>pass.dispose(),[pass]);
 // Positive render priority runs after camera motion and the single center-camera SOBJE scan.
 // R3F therefore skips its automatic render only while this component is mounted.
 useFrame(({gl,scene,camera,controls})=>{
   if(document.hidden||gl.getContext().isContextLost())return;
   if(gl.xr.isPresenting||!(camera instanceof THREE.PerspectiveCamera)||fault.current){gl.render(scene,camera);return;}
   try{
     gl.getDrawingBufferSize(scratch.size);
     if(scratch.size.x<1||scratch.size.y<1)return;
     const now=performance.now();
     if(now-probe.current.time>=250){
       probe.current.time=now;const signal=worldStereoDisplaySignal(gl,scratch.size);
       const key=signal.key+":"+signal.pixelAligned;
       if(key!==probe.current.key){probe.current.key=key;report(signal);}
     }
     const orbit=(controls as unknown as {target?:THREE.Vector3}|null)?.target;
     const focusDistance=firstPerson?1.5:orbit?camera.position.distanceTo(orbit):camera.position.length();
     renderWorldStereoFrame(gl,scene,camera,pass,{pattern,swap,calibration,firstPerson,depth,convergence,focusDistance},scratch.size,scratch.logical,scratch.viewport,scratch.scissor);
   }catch{
     if(!fault.current){fault.current=true;failed("REAL-3D render unavailable; restored normal view.");}
     if(gl.getRenderTarget()===null&&!gl.getContext().isContextLost())gl.render(scene,camera);
   }
 },1);
 return null;
}

function WorldGraphicsMonitor({report,onLost}:{report?:(value:WorldGraphicsInfo)=>void;onLost?:()=>void}){
 const gl=useThree(s=>s.gl);
 useEffect(()=>{if(!report)return;try{const ctx=gl.getContext();report(readWorldGraphics(ctx,typeof WebGL2RenderingContext!=="undefined"&&ctx instanceof WebGL2RenderingContext,typeof navigator!=="undefined"&&"gpu" in navigator));}catch{/* Existing renderer remains active if details cannot be read. */}},[gl,report]);
 useEffect(()=>{const canvas=gl.domElement;const lost=()=>onLost?.();canvas.addEventListener("webglcontextlost",lost);return()=>canvas.removeEventListener("webglcontextlost",lost);},[gl,onLost]);
 return null;
}

function WorldFrameMonitor({ report, interrupted }: { report: (value: FrameMetrics) => void; interrupted:()=>void }) {
  const sampler = useMemo(() => new FrameMetricsWindow(), []), gap=useRef(false);
  useEffect(() => {
    const reset = () => sampler.reset();
    document.addEventListener("visibilitychange", reset);
    return () => document.removeEventListener("visibilitychange", reset);
  }, [sampler]);
  useFrame(({ gl }, delta) => {
    if (document.hidden || !Number.isFinite(delta) || delta<=0 || delta>.25) { sampler.reset(); if(!gap.current){gap.current=true;interrupted();}return; }
    gap.current=false;
    const value = sampler.sample(delta, () => ({
      calls: gl.info.render.calls, triangles: gl.info.render.triangles,
      geometries: gl.info.memory.geometries, textures: gl.info.memory.textures,
      width: gl.domElement.width, height: gl.domElement.height,
    }));
    if (value) report(value);
  });
  return null;
}

type CurriculumCatalog={entries:{digest:string;category:string;equation:string;verification:string;status:string;lesson:WorldCurriculumLesson|null}[];more:boolean;research_review:{digest:string;query:string;status:string}[]};
type CurriculumResponse={ok?:boolean;error?:string;catalog?:CurriculumCatalog;lessons?:WorldCurriculumLesson[];lease_seconds?:number;audit_id?:string;experiment?:any;feedback?:{correct:boolean}};
const WORLD_RESEARCH_TOPICS=[
 ['Geothermal power','How does geothermal power generation work, and what are the limitations? Compare published scientific and engineering sources.'],
 ['Water and agriculture','How do soil moisture, irrigation efficiency and water storage affect crop production? Compare published agricultural research sources.'],
 ['Industrial cooling','What are the principles and trade-offs of industrial cooling and heat exchange? Compare published engineering sources.'],
 ['Transportation','How do public transport capacity, scheduling and passenger demand interact? Compare published transportation research sources.'],
 ['Minerals','What geological processes produce mineral deposits and rare-earth-bearing ores? Compare published geological sources.'],
 ['Ecology','How do ecosystem diversity and resource limits affect resilience? Compare published ecology research sources.'],
 ['History','What evidence do archaeologists use to reconstruct ancient settlements and trade networks? Compare published historical and archaeological sources.'],
 ['Space industry','What physical principles constrain rocket payload, energy and launch infrastructure? Compare published science and engineering sources.']
] as const;
function WorldCurriculumPanel({visible,paused}:{visible:boolean;paused:boolean}){
 const [snapshot,setSnapshot]=useState(getWorldCurriculumSnapshot),[catalog,setCatalog]=useState<CurriculumCatalog|null>(null),[offset,setOffset]=useState(0),[selected,setSelected]=useState<string[]>([]),[active,setActive]=useState<string[]>([]),[status,setStatus]=useState('Load the local Synapes catalog when ready.'),[busy,setBusy]=useState(false);
 const [researchTopic,setResearchTopic]=useState(0),[researchAnswer,setResearchAnswer]=useState('');
 const owner=useRef(0),serial=useRef(0),pending=useRef<AbortController|null>(null);
 const call=async(data:Record<string,unknown>,signal?:AbortSignal)=>apiFetch<CurriculumResponse>('/api/media/study',{method:'POST',body:JSON.stringify(data),signal,timeoutMs:30000,allowStatuses:[400,403,404,409,503]});
 const stop=()=>{serial.current++;pending.current?.abort();pending.current=null;clearWorldCurriculumLease(owner.current);owner.current=0;setActive([]);setBusy(false);setSnapshot(getWorldCurriculumSnapshot());};
 useEffect(()=>()=>{serial.current++;pending.current?.abort();clearWorldCurriculumLease(owner.current);},[]);
 useEffect(()=>{const timer=window.setInterval(()=>{const snap=getWorldCurriculumSnapshot();setSnapshot(snap);if(owner.current&&owner.current!==snap.context){stop();setStatus('World session changed; reselect lessons.');}},2000);return()=>window.clearInterval(timer);},[]);
 // Visibility/pausing suspends the release immediately; require explicit restart
 // after the World closes, the document is hidden, or context is replaced.
 useEffect(()=>{const suspend=()=>{if(document.hidden){stop();setStatus('Learning paused while this document is hidden.');}};document.addEventListener('visibilitychange',suspend);return()=>document.removeEventListener('visibilitychange',suspend);},[]);
 useEffect(()=>{if(paused){stop();setStatus('World paused; resume and activate lessons again.');}},[paused]);
 useEffect(()=>{
  if(!active.length||paused)return;
  let stopped=false;const renew=async()=>{
   if(stopped||document.hidden||pending.current)return;
   const epoch=serial.current,ctx=owner.current,controller=new AbortController();pending.current=controller;
   try{const r=await call({action:'world_curriculum_refresh',digests:active,consent:true},controller.signal);
    if(stopped||epoch!==serial.current)return;
    if(r?.ok!==true||!setWorldCurriculumLease(ctx,r.lessons,r.lease_seconds??0)){stop();setStatus('Lesson release unavailable; study paused.');return;}
    setSnapshot(getWorldCurriculumSnapshot());if(!r.lessons?.length){stop();setStatus('All selected lessons withdrawn or unavailable.');return;}if((r.lessons?.length??0)!==active.length)setStatus('Some lessons were withdrawn or unavailable; their study and work bonus are suspended.');
   }catch{if(!stopped&&epoch===serial.current){stop();setStatus('Bridge unavailable; study paused.');}}
   finally{if(pending.current===controller)pending.current=null;}
  };
  // Bounded periodic verification, never a fresh research request. Lease
  // expires independently if the bridge cannot respond in time.
  const timer=window.setInterval(()=>void renew(),45000);
  return()=>{stopped=true;window.clearInterval(timer);};
 },[active,paused]);
 const run=async(action:string,extra:Record<string,unknown>)=>{
  if(busy)return;
  pending.current?.abort();pending.current=null;
  const epoch=++serial.current,ctx=getWorldCurriculumSnapshot().context,controller=new AbortController();pending.current=controller;setBusy(true);
  try{
   const r=await call({action,...extra},controller.signal);
   if(epoch!==serial.current)return;
   if(r?.ok!==true){setStatus(r?.error??'Bridge rejected this request.');return;}
   if(action==='world_curriculum_catalog'){setCatalog(r.catalog??null);setOffset(Number(extra.offset));setStatus('Catalog loaded. Research cards remain quarantined; promoted supported equations may be selected.');}
   else if(action==='world_curriculum_activate'){
    if(paused||document.hidden||!r.audit_id||!setWorldCurriculumLease(ctx,r.lessons,r.lease_seconds??0)){setStatus('No active World or valid audited lesson release.');return;}
    owner.current=ctx;setActive(selected.slice());setStatus(r.lessons?.length?'Regional study active. Source permission and promotion will be rechecked.':'No selected lesson is currently eligible.');setSnapshot(getWorldCurriculumSnapshot());
   }else if(action==='world_curriculum_feedback'){setStatus(r.feedback?.correct?'Ledger recorded: exact answer independently checked; simulation identity remains client-reported.':'Ledger recorded a simulated observation.');}
   else if(action==='knowledge_experiment'){
    const built=!paused&&!document.hidden&&applyWorldCurriculumDesign(ctx,String(extra.digest),r.experiment,r.audit_id??'');
    setSnapshot(getWorldCurriculumSnapshot());setStatus(built?'Measured Creative Studios design constructed on a paid regional workshop plot.':'Experiment returned, but construction held: active mastery outside central city, free plot, materials, and fresh authorization required.');
   }
  }catch{if(epoch===serial.current)setStatus('World curriculum request unavailable.');}
  finally{if(pending.current===controller)pending.current=null;if(epoch===serial.current)setBusy(false);}
 };
 const research=async()=>{
  if(busy||paused||document.hidden)return;
  if(!isLocalWorldHardwareOrigin(getApiBase(),window.location.href)){setStatus('Research from World requires the existing same-origin local Bridge.');return;}
  pending.current?.abort();const controller=new AbortController(),epoch=++serial.current;pending.current=controller;setBusy(true);setResearchAnswer('');setStatus('Requesting public research through the existing governed GCAIOS dialogue lane…');
  try{
   const response=await chatApi.sendMessage([{role:'user',content:WORLD_RESEARCH_TOPICS[researchTopic][1]}],{lane:'web',researchMode:true,researchReviewConsent:true,communicationTarget:'gcaios',intent:'question',signal:controller.signal});
   if(epoch!==serial.current)return;
   const answer=response.reply??response.content??'';
   if(typeof answer==='string')setResearchAnswer(answer.slice(0,4000));
   setStatus(response.ok&&!response.blocked?'Research response received. Reload the catalog to inspect any retained quarantine card; no claim has been imported as a fact.':'Research denied or unavailable under existing source policy.');
  }catch{if(epoch===serial.current)setStatus('Research request unavailable or cancelled.');}
  finally{if(pending.current===controller)pending.current=null;if(epoch===serial.current)setBusy(false);}
 };
 const last=snapshot.results.slice().reverse().find(x=>snapshot.lessons.some(l=>l.digest===x.digest));
 const design=snapshot.lessons.find(l=>l.design&&!snapshot.projects.some(p=>p.digest===l.digest));
 const btn='rounded border border-cyan-500/40 px-2 py-2 disabled:opacity-40';
 return <section hidden={!visible} className="mt-2 space-y-2 rounded border border-cyan-600/60 p-2 text-xs">
  <h4 className="font-semibold text-cyan-200">Real-world knowledge exchange</h4>
  <p>Research in Search &amp; research, or retain authorized learning material in Media Study. Promote independently checked application knowledge there before importing. Only supported exact arithmetic is presently released; source authenticity is not established.</p>
  <div className="space-y-1 rounded border border-slate-700 p-2">
   <label className="block">Regional public research <select className="w-full rounded border border-slate-600 bg-slate-900 p-1" value={researchTopic} disabled={busy} onChange={e=>setResearchTopic(Number(e.target.value))}>{WORLD_RESEARCH_TOPICS.map(([name],i)=><option key={name} value={i}>{name}</option>)}</select></label>
   <button type="button" className={btn} disabled={busy||paused} onClick={()=>void research()}>Authorize research for review</button>
   <p className="text-slate-400">One user-directed question through the existing WEB lane; respects offline and source policy. Review retention requires the existing opt-in setting. No automatic external research or factual promotion.</p>
   {researchAnswer&&<details><summary>Research response (not established fact)</summary><p className="whitespace-pre-wrap break-words">{researchAnswer}</p></details>}
  </div>
  <div className="flex flex-wrap gap-1"><button type="button" className={btn} disabled={busy} onClick={()=>void run('world_curriculum_catalog',{offset:0})}>Load Synapes catalog</button>
   <button type="button" className={btn} disabled={busy||paused||!selected.length||active.length>0} onClick={()=>void run('world_curriculum_activate',{digests:selected,consent:true})}>Authorize selected lessons ({selected.length}/8)</button>
   <button type="button" className={btn} disabled={!active.length&&!busy} onClick={()=>{stop();setStatus('Study suspended by user.');}}>Suspend</button></div>
  {catalog&&<><div className="space-y-1 max-h-48 overflow-y-auto">{catalog.entries.map(e=><label key={e.digest} className="flex items-start gap-2 rounded border border-slate-700 p-1"><input type="checkbox" checked={selected.includes(e.digest)} disabled={e.status!=='available'||active.length>0||busy||(!selected.includes(e.digest)&&selected.length>=8)} onChange={event=>setSelected(a=>event.target.checked?[...a,e.digest]:a.filter(x=>x!==e.digest))}/><span className="min-w-0 break-words">{e.category} · {e.equation||'source review'} · {e.status}</span></label>)}
   {!catalog.entries.length&&<p>No retained media evidence on this page.</p>}</div>
   <div className="flex gap-2"><button type="button" className={btn} disabled={busy||offset===0} onClick={()=>void run('world_curriculum_catalog',{offset:Math.max(0,offset-20)})}>Previous</button><button type="button" className={btn} disabled={busy||!catalog.more||offset>=480} onClick={()=>void run('world_curriculum_catalog',{offset:offset+20})}>Next</button></div>
   <details><summary className="cursor-pointer">Research quarantine ({catalog.research_review.length} recent cards)</summary>{catalog.research_review.map(r=><p key={r.digest} className="break-words text-amber-200">{r.query} — review only</p>)}<p>No unverified assertions enter citizen lessons or factual memory.</p></details></>}
  <div className="grid grid-cols-2 gap-1 sm:grid-cols-4">{[['Active lessons',snapshot.lessons.length],['Mastered records',snapshot.mastered],['Exercise results',snapshot.courses.reduce((n,c)=>n+c.correct,0)],['Built projects',snapshot.projects.length]].map(([name,value])=><div className="rounded border border-slate-700 p-1" key={name}><span className="block text-slate-400">{name}</span><strong>{value}</strong></div>)}</div>
  {snapshot.courses.map(c=><div key={c.digest} className="break-words rounded border border-slate-800 p-1">{snapshot.lessons.find(l=>l.digest===c.digest)?.equation??c.digest.slice(0,12)+'… (inactive)'} · {c.correct}/{c.attempts} · Delivered: {c.zones.map(z=>WORLD_ZONES[z-1]?.name??z).join(', ')}</div>)}
  {last&&<p>Latest practice: citizen {last.citizen+1}, zone {last.zone}, {last.teacher>=0?'peer tutor '+(last.teacher+1):'regional study'} · answer {last.answer}. Deterministic virtual exercise.</p>}
  {snapshot.projects.map(p=><p key={p.artifact}>Workshop zone {p.zone}: {p.width.toFixed(2)} × {p.depth.toFixed(2)} virtual units · {snapshot.lessons.some(l=>l.digest===p.digest)?'source active':'historical construction; source inactive'}</p>)}
  <div className="flex flex-wrap gap-1"><button type="button" className={btn} disabled={busy||!last||paused} onClick={()=>{if(last){const {digest,citizen,generation,tick,variant,answer}=last;void run('world_curriculum_feedback',{digest,citizen,generation,tick,variant,answer,consent:true});}}}>Send latest feedback to Ledger</button><button type="button" className={btn} disabled={busy||!design||paused||!snapshot.mastered} onClick={()=>{if(design)void run('knowledge_experiment',{digest:design.digest,consent:true});}}>Experiment &amp; build workshop</button></div>
  <p role="status" className="break-words text-cyan-100">{status}</p>
 </section>;
}

type CockpitScan={status:string;capture?:WorldVisionCapture;result?:WorldVisionScan};
function WorldVisionCockpit({stats,selection,inspectTerrain,onMode,onClear,onAsk,onQuestion,onTravel,onTrial,scan,onScan,onDismiss,busy,localScan}:{
 stats:WorldLiveStats|null;selection:WorldInspection|null;inspectTerrain:boolean;onMode:()=>void;onClear:()=>void;onAsk:(name:string)=>void;onQuestion:(q:string)=>void;onTravel:(id:string)=>void;onTrial:()=>void;scan:CockpitScan;onScan:()=>void;onDismiss:()=>void;busy:boolean;localScan:boolean;
}){
 const obs=worldObservationChannel.read(),vision=stats?.vision,env=obs?.environmentEvidence;
 const zone=obs?.avatarZone?WORLD_ZONES[obs.avatarZone-1]:undefined;
 const plot=selection&&obs&&vision?.plot&&vision.plot.key===worldInspectionKey(selection)?vision.plot:undefined;
 const citizen=selection?.kind==="citizen"?worldObservationChannel.readCitizen(selection.id,selection.generation):undefined;
 const person=selection?.kind==="citizen"?stats?.civicLife?.people.find(p=>p.id===selection.id&&p.generation===selection.generation):undefined;
 const social=selection?.kind==="citizen"?stats?.society.profiles.find(p=>p.id===selection.id&&p.generation===selection.generation):undefined;
 const district=plot?stats?.civicLife?.districts.find(d=>d.id===plot.zone):undefined;
 const site=selection?.kind==="site"?REGION_SITES.find(s=>s.id===selection.id):undefined;
 const facility=site?REGIONAL_FACILITIES.find(f=>f.id===site.id):undefined;
 const activity=site?stats?.siteActivity.sites.find(a=>a.id===site.id):undefined;
 const zoneProfile=plot?WORLD_ZONES[plot.zone-1]:undefined;
 const selectedWeather=plot&&obs?sampleZoneWeather(obs.tick,plot.zone):undefined;
 const [showSystem,setShowSystem]=useState(false);
 const metric=(label:string,value:React.ReactNode)=><div className="min-w-0 break-words"><span className="text-cyan-100/65">{label}</span><div className="font-medium text-cyan-50">{value}</div></div>;
 return <div className="pointer-events-none absolute inset-0 z-20 overflow-hidden text-[11px] leading-snug text-cyan-100">
  <div className="pointer-events-none absolute left-1/2 top-1/2 h-6 w-6 -translate-x-1/2 -translate-y-1/2 rounded-full border border-cyan-300/60"><span className="absolute left-1/2 top-1/2 h-1 w-1 -translate-x-1/2 -translate-y-1/2 rounded-full bg-cyan-200"/></div>
  <div className="absolute left-2 top-2 max-w-[min(22rem,90%)] rounded-md border border-cyan-400/40 bg-slate-950/90 px-2 py-1.5 shadow-lg">
   <div className="font-semibold tracking-wide text-cyan-200">SARAH · WORLD VISION</div>
   <p>{zone?`Zone ${zone.id} · ${zone.name}`:"Awaiting world position"} · {obs?.avatarActivity??"Not observed"} · {obs?.weather??"Weather unavailable"}</p>
   <p className="tabular-nums">{vision?worldVisionHeading(vision.yaw)+" · X "+vision.eye.x.toFixed(1)+" / Y "+vision.eye.y.toFixed(1)+" / Z "+vision.eye.z.toFixed(1):"Waiting for eye telemetry"} · Tick {obs?.tick??"—"}</p>
   <div className="pointer-events-auto mt-1 flex max-w-full gap-1 overflow-x-auto">
    <button type="button" className="min-h-11 shrink-0 rounded border border-cyan-500/50 px-2" aria-pressed={inspectTerrain} onClick={onMode}>{inspectTerrain?"Inspect terrain":"Travel on terrain"}</button>
    <button type="button" className="min-h-11 shrink-0 rounded border border-cyan-500/50 px-2 disabled:opacity-50" disabled={busy||!localScan} onClick={onScan}>{busy?"Scanning…":"SOBJE scan"}</button>
    <button type="button" className="min-h-11 shrink-0 rounded border border-cyan-500/50 px-2" aria-expanded={showSystem} onClick={()=>setShowSystem(v=>!v)}>World telemetry</button>
   </div>
   {showSystem&&<div className="grid grid-cols-2 gap-x-3 gap-y-1 pt-1">
    {metric("Census / scene",`${obs?.citizens??"—"} / ${obs?.observed??"—"}`)}{metric("Travel / wait",`${obs?.traveling??"—"} / ${obs?.waiting??"—"}`)}
    {metric("Food / ore",`${obs?.ecosystem?.food??"—"} / ${obs?.ecosystem?.ore??"—"}`)}{metric("World status",obs?(obs.worldPaused?"Paused":"Scene active"):"Not observed")}
    {metric("Live goal",stats?.primaryGoal??"Not observed")}{metric("Weather",obs?.weather??"Not observed")}
    <div className="col-span-2 space-y-1 border-t border-cyan-500/30 pt-1">
     {env&&<><p>District {WORLD_ZONES[env.zone-1]?.name} · food {env.food} · unmet rations {env.shortages}</p>
      <p>Road traffic: {env.traffic.moving}/{env.traffic.drivers} moving · {env.traffic.longWait} prolonged waits · {env.traffic.reroutes} detours</p>
      <p>Leviathan: zone {env.patrol.zone} → {env.patrol.target||"next"} · {env.patrol.visited.length}/25 reached · {env.patrol.rounds} circuits</p></>}
     <div className="flex flex-wrap gap-1">
      <button type="button" className="min-h-10 rounded border border-cyan-500/50 px-2" onClick={()=>onQuestion("Describe the selected environment")}>Ask Sarah about environment</button>
      <button type="button" disabled={!env||obs?.worldPaused||obs?.avatarPaused} className="min-h-10 rounded border border-cyan-500/50 px-2 disabled:opacity-50" onClick={()=>env&&onTravel("investigate:"+env.zone)}>Investigate district</button>
      <button type="button" className="min-h-10 rounded border border-cyan-500/50 px-2" onClick={()=>onQuestion("What is the traffic situation?")}>Traffic analysis</button>
      <button type="button" className="min-h-10 rounded border border-cyan-500/50 px-2" disabled={!scan.result} onClick={()=>onQuestion("What did the SOBJE scan find?")}>Interpret SOBJE scan</button>
      <button type="button" disabled={!env||obs?.worldPaused||obs?.avatarPaused||env.trial?.status==="running"} className="min-h-10 rounded border border-cyan-500/50 px-2 disabled:opacity-50" onClick={onTrial}>Test alternate signals</button>
     </div>
     {env?.field&&<p>Field {env.field.kind}: {env.field.status} · zone {env.field.zone}{env.field.status==="completed"&&env.field.kind==="interview"?` · ${env.field.profession??"Civilian"} · purpose: ${env.field.purpose??"not reported"} · hunger ${env.field.hunger}%`:""} <button type="button" className="underline text-cyan-200" onClick={()=>onQuestion("What did the field inquiry find?")}>Review report</button></p>}
     {env?.trial&&<p>Traffic trial: {env.trial.status} <button type="button" className="underline text-cyan-200" onClick={()=>onQuestion("What did the traffic trial find?")}>Review measurements</button></p>}
    </div>
   </div>}
   {!localScan&&<p className="text-amber-200">Pixel scan requires a same-origin local Bridge. World metadata remains available.</p>}
  </div>
  {(selection||scan.status)&&<aside aria-label="World vision target and pixel results" className="pointer-events-auto absolute right-2 top-[min(8.5rem,34%)] w-[min(23rem,calc(100%-1rem))] max-h-[calc(100%-min(8.5rem,34%)-5.5rem)] overflow-auto rounded-md border border-cyan-400/50 bg-slate-950/95 p-2 shadow-xl sm:w-[min(23rem,48%)]">
   {selection&&<section>
    <div className="flex items-center justify-between gap-2 border-b border-cyan-500/30 pb-1"><strong className="text-cyan-200">TARGET · {selection.kind.toUpperCase()}</strong><button type="button" aria-label="Clear target" onClick={onClear} className="min-h-10 rounded border border-cyan-600/50 px-2">Close</button></div>
    {selection.kind==="citizen"?(citizen?<div className="space-y-2 pt-2">
     <strong className="block text-sm">{citizen.name}</strong>
     <p>C{citizen.id+1} · G{citizen.generation} · Academy rank {citizen.rank} · {citizen.xp} XP</p>
     <div className="grid grid-cols-2 gap-2">
      {metric("Career",citizen.profession)}{metric("Life stage / age",`${citizen.phase} · ${citizen.age}`)}
      {metric("Faction",citizen.faction+1)}{metric("Council",citizen.council?"Elected member":"No elected office")}
      {metric("Residence",WORLD_ZONES[citizen.residence-1]?.name??"Unknown")}{metric("Role / skill",`${WORLD_WORK_LABELS[citizen.role]} · ${citizen.skill}%`)}
      {metric("Health / hunger",`${citizen.health}% / ${citizen.hunger}%`)}{metric("Illness / injury",`${citizen.illness}% / ${citizen.injury}%`)}
      {metric("Education / motivation",`${citizen.education}% / ${citizen.motivation}%`)}{metric("Experience",citizen.experience)}
      {metric("Wallet",`${citizen.wallet} credits`)}{metric("Quests / contacts / visits",`${citizen.quests} / ${citizen.contacts} / ${citizen.visits}`)}
     </div>
     <p><span className="text-cyan-300">Purpose:</span> {citizen.purpose}</p>
     {citizen.scene?<div className="rounded border border-cyan-500/30 p-1"><p>Scene: {citizen.scene.motion} · {citizen.scene.kind}</p><p>Zone {citizen.scene.zone} · X {citizen.scene.cellX}, Z {citizen.scene.cellZ}</p><p>{citizen.scene.destinationZone!==undefined?`Destination zone ${citizen.scene.destinationZone}`:"No observed destination"}{citizen.scene.destinationSite?` · ${REGION_SITES.find(s=>s.id===citizen.scene?.destinationSite)?.name??citizen.scene.destinationSite}`:""}</p></div>:<p className="text-amber-200">Model record only; current motion not observed.</p>}
     {person&&<div className="grid grid-cols-2 gap-2">
      {metric("Lifetime income / tax",`${person.income} / ${person.tax}`)}{metric("Loan balance",person.loan)}
      {metric("Employer",person.employer<0?"None":`Business ${person.employer+1}`)}{metric("Partner",person.partner<0?"None":`Citizen ${person.partner+1}`)}
     </div>}
     {social&&<p>Qualified work {social.work} · research {social.research} · quest level {1+Math.floor(Math.sqrt(social.completed))}</p>}
     <button type="button" className="min-h-10 w-full rounded border border-cyan-500/60 bg-cyan-950/30" onClick={()=>onAsk(citizen.name)}>Ask Sarah about {citizen.name}</button>
     <button type="button" disabled={citizen.scene?.motion!=="stationary"||obs?.worldPaused||obs?.avatarPaused} className="min-h-10 w-full rounded border border-cyan-500/60 disabled:opacity-50" onClick={()=>onTravel("interview:"+citizen.id+":"+citizen.generation)}>Meet and interview {citizen.name}</button>
     <p className="text-cyan-100/60">Generation-bound simulated record · tick {obs?.tick??"—"}</p>
    </div>:<p className="pt-2 text-amber-200">Waiting for a current generation-matched citizen. No identity inferred from pixels.</p>):plot?<div className="space-y-2 pt-2">
     <strong className="block text-sm">{site?.name??plot.kind}</strong>
     <p>{plot.source} · grid {plot.cell.x}, {plot.cell.z}</p>
     <div className="grid grid-cols-2 gap-2">
      {metric("Zone",zoneProfile?.name??plot.zone)}{metric("Biome",zoneProfile?.biome??"Unknown")}
      {plot.faction!==undefined&&metric("Faction",plot.faction+1)}{plot.style&&metric("Design",plot.style)}
      {plot.roof&&metric("Roof",plot.roof)}{plot.floors!==undefined&&metric("Floors",plot.floors)}
      {plot.width!==undefined&&metric("Footprint",`${plot.width.toFixed(2)} × ${plot.depth?.toFixed(2)} world units`)}
      {plot.wallHeight!==undefined&&metric("Wall / project height",`${plot.wallHeight.toFixed(2)} world units`)}
      {plot.wall&&metric("Wall color",plot.wall)}{plot.window&&metric("Window color",plot.window)}{plot.trim&&metric("Trim color",plot.trim)}
      {plot.elevation!==undefined&&metric("Terrain elevation",plot.elevation.toFixed(2)+" world units")}
      {selectedWeather&&metric("Zone weather",selectedWeather.name+" · "+selectedWeather.temperature.toFixed(1)+"°C")}
      {plot.artifact&&metric("Project artifact",plot.artifact)}
     </div>
     {zoneProfile&&<p>Regional resources: {zoneProfile.resources.join(", ")}</p>}
     {facility&&<p>Facility activity: {facility.activity} · {facility.roles.map(r=>WORLD_WORK_LABELS[r]).join(", ")}</p>}
     {activity&&<p>Site visits {activity.visits} · Qualified tasks {activity.work}</p>}
     {district&&<div className="grid grid-cols-2 gap-2 border-t border-cyan-500/30 pt-1">
      {metric("Zone residents / homes",`${district.residents} / ${district.homes}`)}{metric("Zone community",district.community)}
      {metric("Zone food / goods",`${district.food} / ${district.goods}`)}{metric("Zone tax rate",`${district.taxRate}%`)}
      {metric("Zone treasury",district.treasury)}{metric("Zone businesses",district.businesses)}
      {metric("Food price",district.foodPrice)}{metric("Public service",`${district.service}%`)}
      {metric("Shortages",district.shortages)}{metric("Crime / cases",`${district.crimes} / ${district.cases}`)}
     </div>}
     <div className="flex flex-wrap gap-1"><button type="button" className="min-h-10 rounded border border-cyan-500/50 px-2" onClick={()=>onQuestion("Describe the selected environment")}>Ask Sarah about district</button><button type="button" disabled={obs?.worldPaused||obs?.avatarPaused} className="min-h-10 rounded border border-cyan-500/50 px-2 disabled:opacity-50" onClick={()=>onTravel("investigate:"+plot.zone)}>Investigate district</button></div>
     <p className="text-cyan-100/60">Simulation plot and zone totals. Individual ownership, occupancy and structural safety are not measured.</p>
    </div>:<p className="pt-2 text-amber-200">Waiting for matching scene evidence, or target no longer exists.</p>}
   </section>}
   {scan.status&&<section className={selection?"mt-3 border-t border-cyan-500/30 pt-2":""}>
    <div className="flex justify-between gap-2"><strong className="text-cyan-200">SOBJE · SYNTHETIC PIXELS</strong><button type="button" className="min-h-10 rounded border border-cyan-600/50 px-2" onClick={onDismiss} aria-label="Dismiss pixel scan">Close</button></div>
    <p role="status">{scan.status}</p>
    {scan.capture&&scan.result&&<><p>Captured tick {scan.capture.tick} · {scan.result.method==="model"?"Model classifications":"Color regions; not object identities"}</p>
     <div className="relative my-1 w-full overflow-hidden border border-cyan-500/40">
      <img src={scan.capture.dataUrl} alt="Captured synthetic first-person view" className="block h-auto w-full"/>
      {scan.result.targets.map(t=><div key={t.id} className="pointer-events-none absolute border border-cyan-300 text-[9px] text-white" style={{left:`${t.bbox[0]*100}%`,top:`${t.bbox[1]*100}%`,width:`${(t.bbox[2]-t.bbox[0])*100}%`,height:`${(t.bbox[3]-t.bbox[1])*100}%`}}><span className="bg-slate-950/90 px-0.5">{t.id}</span></div>)}
     </div>
     {scan.result.targets.length?scan.result.targets.map(t=><p key={t.id}>{t.id} · {t.label} · {t.color}{t.confidence!==null?` · ${Math.round(t.confidence*100)}%`:""}</p>):<p>No qualifying regions found in this frame.</p>}
     <p className="break-all text-cyan-100/60">Ledger {scan.result.audit_id} · no learning or physical authority.</p>
    </>}
   </section>}
  </aside>}
 </div>;
}

export function Avatar3D({ speaking = false, listening = false, expression = "neutral", spec, selfStudio, clientGraphics, onGraphicsLost, onUse2D }: Avatar3DProps) {
  const { avatarSpeaking, speechCues, speechStartTime, avatarPose, setAvatarPose, triggerWave } = useSarahStore();
  const [worldResolution,setWorldResolution]=useState<WorldResolutionMode>(()=>clientGraphics?.resolution??"quality");
  const [worldAdaptive,setWorldAdaptive]=useState(true);
  const [worldProfiling,setWorldProfiling]=useState(false);
  const [worldMetrics,setWorldMetrics]=useState<FrameMetrics|null>(null);
  const [worldRiding,setWorldRiding]=useState(false);
  const [worldMenu,setWorldMenu]=useState(false),[worldLabels,setWorldLabels]=useState(false);
  const [worldTransferTarget,setWorldTransferTarget]=useState("");
  const [randomTronDrills,setRandomTronDrills]=useState(false);
  const [worldTab,setWorldTab]=useState<"controls"|"travel"|"graphics"|"population"|"stats"|"economy"|"utilities"|"learning"|"social"|"computer"|"audio"|"quests"|"government"|"architecture"|"retirement"|"inspect"|"help">("controls");
  const [worldCutaway,setWorldCutaway]=useState("");
  const [worldFirstPerson,setWorldFirstPerson]=useState(false),worldVisionYaw=useRef(0);
  // Session-local, explicitly selected display experimentation. No persistence or authority.
  const [worldStereoEnabled,setWorldStereoEnabled]=useState(false),[worldStereoPattern,setWorldStereoPattern]=useState<WorldStereoPattern>("rows");
  const [worldStereoSwap,setWorldStereoSwap]=useState(false),[worldStereoDepth,setWorldStereoDepth]=useState(1),[worldStereoConvergence,setWorldStereoConvergence]=useState(1);
  const [worldStereoTest,setWorldStereoTest]=useState(false),[worldStereoSignal,setWorldStereoSignal]=useState<WorldStereoSignal|null>(null);
  const [leftLens,setLeftLens]=useState<WorldStereoLensChoice>(""),[rightLens,setRightLens]=useState<WorldStereoLensChoice>("");
  const [worldStereoEvidence,setWorldStereoEvidence]=useState<{key:string;pattern:WorldStereoPattern;swap:boolean;verdict:ReturnType<typeof worldStereoLensVerdict>}|null>(null);
  const [worldStereoError,setWorldStereoError]=useState("");
  const reportWorldStereo=useCallback((value:WorldStereoSignal)=>setWorldStereoSignal(value),[]);
  const failWorldStereo=useCallback((reason:string)=>{setWorldStereoError(reason);setWorldStereoEnabled(false);setWorldStereoTest(false);setWorldStereoSignal(null);setWorldStereoEvidence(null);},[]);
  useEffect(()=>{setLeftLens("");setRightLens("");setWorldStereoEvidence(null);},[worldStereoSignal?.key,worldStereoPattern,worldStereoSwap]);
  const lensVerdict=worldStereoEvidence&&worldStereoSignal&&worldStereoEvidence.key===worldStereoSignal.key&&worldStereoEvidence.pattern===worldStereoPattern&&worldStereoEvidence.swap===worldStereoSwap?worldStereoEvidence.verdict:"pending";
  const worldStereoStatus=worldStereoError||(!worldStereoSignal?"Display check pending":lensVerdict==="pass"?"Lens separation reported by you — not instrument measured":lensVerdict==="reversed"?"Lenses reversed — swap eyes and test again":lensVerdict==="fail"?"Lens separation not observed — experimental output only":"Lens separation unverified — run lens test");

  const [worldInspection,setWorldInspection]=useState<WorldInspection|null>(null);
  const [visionInspectTerrain,setVisionInspectTerrain]=useState(true);
  const [visionScanRequest,setVisionScanRequest]=useState(0),[visionScan,setVisionScan]=useState<CockpitScan>({status:""}),[visionBusy,setVisionBusy]=useState(false);
  const visionCounter=useRef(0),visionPending=useRef(0),visionAbort=useRef<AbortController|null>(null),visionTimer=useRef<number|undefined>(undefined);
  const cancelVisionScan=useCallback(()=>{
    worldObservationChannel.clearVisionReceipt();visionPending.current=0;visionAbort.current?.abort();visionAbort.current=null;
    if(visionTimer.current!==undefined)window.clearTimeout(visionTimer.current);
    visionTimer.current=undefined;setVisionBusy(false);setVisionScan({status:""});
  },[]);
  let localVisionScan=false;try{localVisionScan=typeof window!=="undefined"&&isLocalWorldHardwareOrigin(getApiBase(),window.location.href);}catch{/* no local authorization inferred */}
  const requestVisionScan=()=>{
    if(!localVisionScan||visionPending.current||document.hidden)return;
    const id=++visionCounter.current;visionPending.current=id;setVisionBusy(true);setVisionScan({status:"Capturing synthetic viewpoint…"});
    visionTimer.current=window.setTimeout(()=>{if(visionPending.current===id){cancelVisionScan();setVisionScan({status:"Scan timed out; no result released."});}},22000);
    setVisionScanRequest(id);
  };
  const receiveVisionCapture=useCallback(async(id:number,capture:WorldVisionCapture|null)=>{
    if(visionPending.current!==id||document.hidden)return;
    if(!capture){cancelVisionScan();setVisionScan({status:"Synthetic viewport capture unavailable."});return;}
    const controller=new AbortController();visionAbort.current=controller;
    setVisionScan({status:"Local SOBJE analysis in progress…"});
    try{
      if(!isLocalWorldHardwareOrigin(getApiBase(),window.location.href))throw new Error("Local Bridge required");
      const raw=await apiFetch<unknown>("/api/vision/analyze",{method:"POST",body:JSON.stringify({source:"world_virtual_view",imageBase64:capture.dataUrl,width:capture.width,height:capture.height,mime:"image/jpeg",ts:capture.capturedAtMs}),signal:controller.signal,timeoutMs:20000,cache:"no-store",redirect:"error",allowStatuses:[400,401,403,409,429,503]});
      if(visionPending.current!==id||controller.signal.aborted)return;
      const result=readWorldVisionScan(raw,capture);
      if(!result){const err=raw&&typeof raw==="object"?(raw as Record<string,unknown>).error:undefined;throw new Error(typeof err==="string"&&/^[a-z0-9_]{1,100}$/.test(err)?err:"Unverified scan response");}
      worldObservationChannel.offerVisionReceipt(result.audit_id,capture);
      setVisionScan({status:"Observation recorded",capture,result});
    }catch(e){if(visionPending.current===id&&!controller.signal.aborted)setVisionScan({status:e instanceof Error?e.message:"Scan unavailable"});}
    finally{if(visionPending.current===id){visionPending.current=0;visionAbort.current=null;if(visionTimer.current!==undefined)window.clearTimeout(visionTimer.current);visionTimer.current=undefined;setVisionBusy(false);}}
  },[cancelVisionScan]);
  useEffect(()=>{const hidden=()=>{if(document.hidden)cancelVisionScan();};document.addEventListener("visibilitychange",hidden);return()=>{document.removeEventListener("visibilitychange",hidden);visionAbort.current?.abort();visionPending.current=0;if(visionTimer.current!==undefined)window.clearTimeout(visionTimer.current);};},[cancelVisionScan]);
  const [worldInspectionQuery,setWorldInspectionQuery]=useState("");
  const [followCitizen,setFollowCitizen]=useState<{id:number;generation:number}|null>(null);
  const inspectionOnly=worldMenu&&worldTab==="inspect";
  const inspectWorld=useCallback((value:WorldInspection)=>{
    setWorldInspection(value);
    if(worldFirstPerson&&!worldMenu){setWorldCutaway("");return;}
    setWorldMenu(true);
    if(value.kind==="building"&&!inspectionOnly){
      setWorldTab("architecture");
      setWorldCutaway(value.key);
    }else{
      setWorldTab("inspect");
    }
  },[inspectionOnly,worldFirstPerson,worldMenu]);
  const worldProfile=useMemo(()=>readWorldDevelopment(spec?.worldDevelopment),[spec?.worldDevelopment]);
  const [worldHardware,setWorldHardware]=useState<WorldHardware|null>(null),[worldGraphics,setWorldGraphics]=useState<WorldGraphicsInfo|null>(null),[hardwareStatus,setHardwareStatus]=useState("Waiting for local CORE evidence"),[hardwareRefresh,setHardwareRefresh]=useState(0);
  const worldResources=worldHardware?.resource_policy??worldSafeResourcePolicy;
  const worldPolicy=useMemo(()=>{const base=worldProfile?.autonomy??localWorldPolicy;return worldAdaptive?{...base,minimum_think_seconds:Math.max(base.minimum_think_seconds,worldResources.minimum_think_seconds)}:base;},[worldProfile?.autonomy,worldAdaptive,worldResources.minimum_think_seconds]);
  const [worldStats,setWorldStats]=useState<WorldLiveStats|null>(null);
  const [worldTrafficPolicy,setWorldTrafficPolicy]=useState(1);
  const capacityMonitor=useRef<WorldCapacityMonitor|null>(null),hardwareObservedAt=useRef(-Infinity);
  if(!capacityMonitor.current)capacityMonitor.current=new WorldCapacityMonitor();
  const [capacityAssessment,setCapacityAssessment]=useState<WorldCapacityAssessment|null>(null),[populationWitness,setPopulationWitness]=useState<WorldPopulationWitness|null>(null);
  const observePopulation=useCallback((next:WorldPopulationWitness)=>setPopulationWitness(current=>current?.roster===next.roster&&current.observed===next.observed?current:next),[]);
  const worldRemember=useSarahStore(s=>(resolveThemeScene(s.settings.selectedTheme)==="light"||s.settings.themeSceneLearning===true)&&s.settings.themeSceneRememberLearning!==false);
  const [worldMoving,setWorldMoving]=useState(false),[worldStatus,setWorldStatus]=useState("Select terrain or a destination.");
  const [worldGreeting,setWorldGreeting]=useState(false),greetTimer=useRef<number|undefined>(undefined);
  const greetWorld=useCallback(()=>{if(greetTimer.current!==undefined)window.clearTimeout(greetTimer.current);setWorldGreeting(true);greetTimer.current=window.setTimeout(()=>setWorldGreeting(false),2500);},[]);
  useEffect(()=>()=>{if(greetTimer.current!==undefined)window.clearTimeout(greetTimer.current);},[]);
  const [worldPaused,setWorldPaused]=useState(false),[worldLocate,setWorldLocate]=useState(0),[citizenActivity,setCitizenActivity]=useState("Waiting for citizen positions"),[worldAuto,setWorldAuto]=useState(true),[worldFollow,setWorldFollow]=useState(true),[worldDestination,setWorldDestination]=useState("home");
  const worldObjectCatalog=useMemo(()=>worldInspectionCatalog(worldStats?.society.profiles,worldStats?.buildings),[worldStats?.society.profiles,worldStats?.buildings]);
  const matchingWorldObjects=useMemo(()=>filterWorldInspection(worldObjectCatalog,worldInspectionQuery),[worldObjectCatalog,worldInspectionQuery]);
  const selectedObjectKey=worldInspection?worldInspectionKey(worldInspection):"";
  const selectedObject=worldObjectCatalog.find(row=>row.id===selectedObjectKey);
  const matchingObjectList=selectedObject&&!matchingWorldObjects.some(row=>row.id===selectedObject.id)?[selectedObject,...matchingWorldObjects]:matchingWorldObjects;
  const [worldTravel,setWorldTravel]=useState<{id:string;seq:number}|null>(null),worldManual=useRef<GridCell|null>(null),worldKey=useRef(""),worldSprint=useRef(false);
  const travelTo=(id:string)=>setWorldTravel(v=>({id,seq:(v?.seq??0)+1}));
  const clearWorldKeys=()=>{worldKey.current="";worldManual.current=null;worldSprint.current=false;};
  useEffect(()=>{const clear=()=>{worldKey.current="";worldManual.current=null;worldSprint.current=false;};window.addEventListener("blur",clear);document.addEventListener("visibilitychange",clear);return()=>{window.removeEventListener("blur",clear);document.removeEventListener("visibilitychange",clear);};},[]);

  const [mouseTarget, setMouseTarget] = useState({ x: 0, y: 0 });
  const [meshInspectMode, setMeshInspectMode] = useState(false);
  const [texturePreview, setTexturePreview] = useState(false);
  const [rigStatus, setRigStatus] = useState<RigStatus | null>(null);
  const containerRef = useRef<HTMLDivElement>(null);

  // Unified “effective” state (props < store < spec)
  const effective = useMemo(() => {
    const effSpeaking = spec?.speaking ?? (avatarSpeaking || speaking);
    const effListening = spec?.listening ?? listening;
    const effExpression = spec?.expression ?? expression;

    return {
      renderMode: spec?.renderMode ?? ((spec?.modelUrl || spec?.meshFallbackUrl) ? "gltf_model" : "gold_standard_avatar"),
      modelUrl: spec?.modelUrl,
      videoUrl: spec?.videoUrl,
      backgroundUrl: spec?.backgroundUrl,
      backgroundType: spec?.backgroundType ?? "none",
      goldStandardUrl: spec?.goldStandardUrl,
      goldStandardIdleUrl: spec?.goldStandardIdleUrl,
      goldStandardFocusedUrl: spec?.goldStandardFocusedUrl,
      goldStandardListeningUrl: spec?.goldStandardListeningUrl,
      goldStandardHappyUrl: spec?.goldStandardHappyUrl,
      goldStandardScale: spec?.goldStandardScale ?? 1.0,
      goldStandardYOffset: spec?.goldStandardYOffset ?? -0.02,
      meshFallbackUrl: spec?.meshFallbackUrl,
      runtimeVisualPriority: spec?.runtimeVisualPriority ?? ((spec?.modelUrl || spec?.meshFallbackUrl) ? "gltf_model" : "gold_standard"),
      forceMeshRuntime: spec?.forceMeshRuntime ?? Boolean(spec?.modelUrl || spec?.meshFallbackUrl),
      goldReferenceOnly: spec?.goldReferenceOnly ?? Boolean(spec?.modelUrl || spec?.meshFallbackUrl),
      authoringPolyTarget: spec?.authoringPolyTarget ?? 12000000,
      runtimeLod: spec?.runtimeLod ?? "goldstandard_entity",
      productionAssetContract: spec?.productionAssetContract ?? "SARAHMEMORY_TRUE_3D_PRODUCTION_ASSET_V1",
      blueprintConstructReady: spec?.blueprintConstructReady ?? true,
      visualEffectsMode: spec?.visualEffectsMode ?? "secondary",
      pose: avatarPose !== "stand" ? avatarPose : spec?.pose ?? avatarPose,
      currentAction: spec?.currentAction ?? "",
      embodiment: spec?.embodiment,
      localAtlasUrl:spec?.localAtlasUrl, guestModelUrl:spec?.guestModelUrl, guestLabel:spec?.guestLabel, settlementWorld:spec?.settlementWorld===true, quarantineProxyCount:spec?.quarantineProxyCount??0,
      gesture: spec?.gesture ?? "none",
      lookAt: spec?.lookAt,
      speaking: effSpeaking,
      listening: effListening,
      thinking: spec?.thinking ?? false,
      expression: effExpression,
      bodyProfile: spec?.bodyProfile,
      loaderState: spec?.loaderState,
      quality: spec?.quality ?? "goldstandard_entity",
      fpsCap: spec?.fpsCap ?? 60,
      lightingProfile: spec?.lightingProfile ?? "high_end",
      shadowQuality: spec?.shadowQuality ?? "high",
      stageOffsetY: spec?.stageOffsetY ?? -0.08,
      avatarOffsetY: spec?.avatarOffsetY ?? -0.08,
      useRuntimeStage: spec?.useRuntimeStage ?? true,
      materialMode: spec?.materialMode ?? "high_end",
      speechCues: spec?.speechCues ?? speechCues,
      speechStartTime: spec?.speechStartTime ?? speechStartTime,
    };
  }, [spec, avatarSpeaking, speaking, listening, expression, speechCues, speechStartTime, avatarPose]);

  // Mouse-follow
  const handleMouseMove = useCallback((e: React.MouseEvent<HTMLDivElement>) => {
    if (!containerRef.current) return;
    const rect = containerRef.current.getBoundingClientRect();
    const x = ((e.clientX - rect.left) / rect.width - 0.5) * 2;
    const y = ((e.clientY - rect.top) / rect.height - 0.5) * -2;
    setMouseTarget({ x, y });
  }, []);

  const handleMouseLeave = useCallback(() => setMouseTarget({ x: 0, y: 0 }), []);

  // Keyboard shortcuts (keep your existing)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (spec?.settlementWorld || !containerRef.current?.contains(document.activeElement) || e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement || e.target instanceof HTMLSelectElement || (e.target instanceof HTMLElement && e.target.isContentEditable)) return;
      switch (e.key.toLowerCase()) {
        case "w":
          triggerWave();
          break;
        case "s":
          setAvatarPose("sit");
          break;
        case "d":
          setAvatarPose("stand");
          break;
        case "m":
          setMeshInspectMode((v) => !v);
          break;
        case "g":
          setMeshInspectMode(false);
          break;
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [setAvatarPose, triggerWave, spec?.settlementWorld]);

  const activeModelUrl = effective.modelUrl || effective.meshFallbackUrl || "";

  // Production rule: if a GLB/GLTF exists, render the true mesh first.
  // GoldStandard images are visual references/fallback only and must not mask a
  // weak 3D build.  This keeps defects visible so the asset forge can improve.
  const safeRenderMode: AvatarRenderMode = useMemo(() => {
    if (activeModelUrl && (effective.settlementWorld || effective.forceMeshRuntime || effective.runtimeVisualPriority === "gltf_model" || effective.renderMode === "gltf_model" || meshInspectMode)) return "gltf_model";
    if (effective.renderMode === "gltf_model" && !activeModelUrl) return "gold_standard_avatar";
    if (effective.renderMode === "video_sprite" && !effective.videoUrl) return "procedural_holo";
    return effective.renderMode;
  }, [meshInspectMode, effective.settlementWorld, effective.forceMeshRuntime, effective.runtimeVisualPriority, effective.renderMode, effective.videoUrl, activeModelUrl]);

  const toggleMeshInspect = useCallback(() => {
    if (!activeModelUrl) return;
    setMeshInspectMode((v) => !v);
  }, [activeModelUrl]);

  const worldMode=effective.settlementWorld&&safeRenderMode==="gltf_model";
  useEffect(()=>{if(!worldMode||!worldFirstPerson||worldMenu)cancelVisionScan();},[worldMode,worldFirstPerson,worldMenu,cancelVisionScan]);
  useEffect(()=>{if(!worldMode){setWorldCutaway("");setWorldStereoEnabled(false);setWorldStereoTest(false);setWorldStereoSignal(null);setWorldStereoEvidence(null);setWorldStereoError("");}},[worldMode]);
  const lightSelected=useSarahStore(s=>resolveThemeScene(s.settings.selectedTheme)==="light");
  const lightRunning=useSarahStore(s=>s.settings.lightWorldRunning!==false);
  const sharedPaused=worldPaused||(lightSelected&&!lightRunning);
  const worldPause=resolveWorldPause(sharedPaused,effective.currentAction,effective.embodiment?.motion?.context);
  
  const liveDiagnostics=useSarahStore(s=>s.settings.themeSceneLiveActivity===true);
  const musicVolume=useSarahStore(s=>s.settings.worldMusicVolume??65),effectsVolume=useSarahStore(s=>s.settings.worldEffectsVolume??45),desktopEffects=useSarahStore(s=>s.settings.themeSceneVolume??35),updateAudioSettings=useSarahStore(s=>s.updateSettings);
  const audioViewOwner=useRef(Symbol('World viewport'));
  useEffect(()=>{const id=audioViewOwner.current;return()=>publishWorldView(id,undefined);},[]);
  useEffect(()=>{publishWorldView(audioViewOwner.current,{active:worldMode,paused:worldPause.worldPaused,moving:worldMoving&&!worldRiding&&!worldPause.avatarPaused});},[worldMode,worldPause.worldPaused,worldMoving,worldRiding,worldPause.avatarPaused]);
  useEffect(()=>{if(!worldMode||!worldMoving||worldRiding||worldPause.worldPaused||worldPause.avatarPaused)return;const id=window.setInterval(()=>worldAudioCommand('step'),420);return()=>window.clearInterval(id);},[worldMode,worldMoving,worldRiding,worldPause.worldPaused,worldPause.avatarPaused]);

  useEffect(()=>{worldManual.current=null;worldKey.current="";worldSprint.current=false;setWorldStats(null);if(!worldMode)setPopulationWitness(null);if(worldMode){setWorldAuto(true);setWorldPaused(false);}else{setWorldTravel(null);setWorldGreeting(false);setWorldRiding(false);setWorldMenu(false);setWorldFirstPerson(false);setWorldInspection(null);setFollowCitizen(null);}},[worldMode]);
  useEffect(()=>{
    setWorldHardware(null);hardwareObservedAt.current=-Infinity;
    if(!worldMode){setWorldGraphics(null);return;}
    let local=false;try{local=isLocalWorldHardwareOrigin(getApiBase(),window.location.href);}catch{/* no host inference */}
    if(!local){setHardwareStatus("Remote or unknown backend; graphics are rendered by this browser. CORE host inventory is not required for 3D.");return;}
    let disposed=false,busy=false;const controller=new AbortController();
    const refresh=async()=>{if(disposed||busy||document.hidden)return;busy=true;try{
      const raw=await apiFetch<unknown>("/api/self/body?view=world_compute",{method:"GET",cache:"no-store",redirect:"error",timeoutMs:8000,signal:controller.signal});
      if(disposed)return;const data=readWorldHardware(raw);hardwareObservedAt.current=data?performance.now():-Infinity;setWorldHardware(data);setHardwareStatus(data?.inventory_available?"CORE same-boot inventory · Adaptive compute policy":"CORE inventory unavailable; conservative tuning");
    }catch{if(!disposed){hardwareObservedAt.current=-Infinity;setWorldHardware(null);setHardwareStatus("CORE hardware observation unavailable; conservative tuning");}}finally{busy=false;}};
    void refresh();const timer=window.setInterval(()=>void refresh(),30000);
    return()=>{disposed=true;controller.abort();window.clearInterval(timer);};
  },[worldMode,hardwareRefresh]);
  const capacityInputs=useRef({hardware:worldHardware,population:populationWitness?.observed??0,roster:populationWitness?.roster??0,limit:worldPolicy.active_population_ceiling,paused:sharedPaused});
  capacityInputs.current={hardware:worldHardware,population:populationWitness?.observed??0,roster:populationWitness?.roster??0,limit:worldPolicy.active_population_ceiling,paused:sharedPaused};
  const interruptWorldFrame=useCallback(()=>{capacityMonitor.current?.reset();setCapacityAssessment(null);setWorldMetrics(null);},[]);
  const reportWorldFrame=useCallback((value:FrameMetrics)=>{setWorldMetrics(value);const input=capacityInputs.current;if(document.hidden||input.paused){capacityMonitor.current?.reset();setCapacityAssessment(null);return;}const sample=capacityMonitor.current?.observe({population:input.population,rosterPopulation:input.roster,fps:value.fps,p95:value.p95,p99:value.p99,width:value.width,height:value.height,sampledAt:performance.now(),sampledWallAt:Date.now(),hardwareAt:hardwareObservedAt.current,hardware:input.hardware},input.limit);if(sample)setCapacityAssessment(sample);},[]);
  useEffect(()=>{const reset=()=>{capacityMonitor.current?.reset();setCapacityAssessment(null);};reset();document.addEventListener("visibilitychange",reset);return()=>document.removeEventListener("visibilitychange",reset);},[worldMode,sharedPaused,worldAdaptive,worldResolution,populationWitness,worldStereoEnabled]);
  const worldDirection=(key:string):GridCell|undefined=>worldFirstPerson?worldViewDirection(worldVisionYaw.current,key):({w:{x:0,z:-1},arrowup:{x:0,z:-1},s:{x:0,z:1},arrowdown:{x:0,z:1},a:{x:-1,z:0},arrowleft:{x:-1,z:0},d:{x:1,z:0},arrowright:{x:1,z:0}}[key]);
  const toggleWorldVision=()=>{clearWorldKeys();cancelVisionScan();setWorldCutaway("");setWorldInspection(null);setFollowCitizen(null);setWorldFollow(true);setWorldFirstPerson(v=>!v);setWorldMenu(false);containerRef.current?.focus({preventScroll:true});};
  const toggleWorldStereo=()=>{clearWorldKeys();setWorldStereoError("");setWorldStereoTest(false);setWorldStereoSignal(null);setWorldStereoEvidence(null);setWorldStereoEnabled(!worldStereoEnabled);};
  const startWorldStereoTest=()=>{clearWorldKeys();cancelVisionScan();setLeftLens("");setRightLens("");setWorldStereoEvidence(null);setWorldMenu(false);setWorldStereoTest(true);};
  const saveWorldStereoTest=()=>{const verdict=worldStereoLensVerdict(leftLens,rightLens);if(!worldStereoSignal||verdict==="pending")return;setWorldStereoEvidence({key:worldStereoSignal.key,pattern:worldStereoPattern,swap:worldStereoSwap,verdict});setWorldStereoTest(false);};

  const askWorldQuestion=(draft:string)=>{try{window.sessionStorage.setItem("sarah:chat-pending-draft",draft);}catch{}window.dispatchEvent(new CustomEvent("sarah:chat-draft",{detail:{draft}}));useWindowStore.getState().openWindow("chat");};
  const askCitizen=(name:string)=>askWorldQuestion(`What is civilian "${name}" doing?`);
  const runTrafficTrial=()=>{const t=worldObservationChannel.read()?.environmentEvidence?.traffic;if(!t||worldPause.worldPaused||worldPause.avatarPaused)return;setWorldTrafficPolicy(p=>{const preferred=t.longWait>0?1:2;return p===preferred?(preferred===1?2:1):preferred;});travelTo("traffic-trial");};
  const cinematicViewport = isCinematicQuality(effective.quality);
  const highViewport = isHighOrBetterQuality(effective.quality);
  const shadowMapSize = qualityShadowSize(effective.quality);
  // Camera props are configuration, not per-render position commands.
  const viewportCamera=useMemo(()=>({position:[0,0.72,2.65] as [number,number,number],fov:worldMode?45:safeRenderMode==="gltf_model"?(cinematicViewport?22:28):34}),[worldMode,safeRenderMode,cinematicViewport]);

  const primaryMesh = activeModelUrl ? (
            <GltfAvatar
              url={activeModelUrl}
              mediaDance={!worldMode}
              lookAt={effective.lookAt}
              speaking={effective.speaking}
              listening={effective.listening}
              thinking={effective.thinking}
              expression={worldMode&&worldGreeting&&!worldMoving?"friendly":effective.expression}
              pose={worldMode?worldMoving&&!worldRiding?"walk":worldGreeting&&!worldRiding?"wave":"stand":effective.pose}
              riding={Boolean(worldMode&&worldRiding)}
              gesture={worldMode?worldMoving&&!worldRiding?"walk":worldGreeting&&!worldRiding?"wave":"none":effective.gesture}
              bodyProfile={effective.bodyProfile}
              avatarOffsetY={worldMode?0:effective.avatarOffsetY}
              worldHeight={worldMode?WORLD_HUMAN_HEIGHT:undefined}
              stageOffsetY={effective.stageOffsetY}
              useRuntimeStage={!worldMode&&effective.useRuntimeStage}
              materialMode={effective.materialMode === "balanced" ? "balanced" : "high_end"}
              mouseTarget={mouseTarget}
              currentAction={effective.currentAction}
              embodiment={effective.embodiment}
              speechCues={effective.speechCues}
              speechStartTime={effective.speechStartTime}
              texturePreview={texturePreview}
              localAtlasUrl={effective.localAtlasUrl}
              onRigStatus={setRigStatus}
              selfStudio={worldMode&&worldRiding&&selfStudio?.automaticProfile?{...selfStudio,context:"exploration",wardrobeProfile:"frontier"}:selfStudio}
            />
  ) : null;
  return (
    <div
      ref={containerRef}
      className="relative flex h-full min-h-0 w-full min-w-0 flex-col overflow-hidden outline-none"
      tabIndex={0}
      aria-label={worldMode?"SarahMemory world viewport":"Avatar viewport"}
      onPointerDown={e=>{if(e.target instanceof HTMLCanvasElement)containerRef.current?.focus({preventScroll:true});}}
      onKeyDown={e=>{if(!worldMode||e.altKey||e.ctrlKey||e.metaKey)return;const k=e.key.toLowerCase();if(worldStereoTest&&k==='escape'){e.preventDefault();e.stopPropagation();setWorldStereoTest(false);return;}if(k==='escape'&&(e.target===e.currentTarget||worldMenu)){e.preventDefault();e.stopPropagation();clearWorldKeys();setWorldMenu(v=>!v);containerRef.current?.focus({preventScroll:true});return;}if(e.target!==e.currentTarget||worldMenu||sharedPaused||worldStereoTest)return;if(k==='shift'){worldSprint.current=true;return;}const d=worldDirection(k);if(d){worldSprint.current=e.shiftKey;e.preventDefault();e.stopPropagation();if(worldAuto)setWorldAuto(false);worldKey.current=k;worldManual.current=d;}}}
      onKeyUp={e=>{if(e.key.toLowerCase()==='shift')worldSprint.current=false;if(worldMode&&e.key.toLowerCase()===worldKey.current){e.preventDefault();clearWorldKeys();}}}
      onBlur={clearWorldKeys}
      onMouseMove={handleMouseMove}
      onMouseLeave={handleMouseLeave}
      onDoubleClick={worldMode?undefined:toggleMeshInspect}
      onContextMenu={(e) => {
        e.preventDefault();
        if(!worldMode)toggleMeshInspect();
      }}
      title={effective.settlementWorld?"SarahMemory World":"SarahMemory 3D avatar runtime"}
    >
      {worldMode&&<nav aria-label="SarahMemory World menu" className="z-30 shrink-0 border-b border-cyan-500/25 bg-slate-950 text-xs text-cyan-100" onPointerDown={e=>e.stopPropagation()}>
        <div className="flex h-9 min-w-0 items-center gap-2 overflow-x-auto whitespace-nowrap px-2">
          <button type="button" aria-expanded={worldMenu} aria-controls="world-menu-controls" className="shrink-0 rounded border border-cyan-500/40 px-2 py-1 font-medium" onClick={()=>{clearWorldKeys();setWorldMenu(v=>!v);if(worldMenu)containerRef.current?.focus({preventScroll:true});}}>{worldMenu?"Close menu":"Menu (Esc)"}</button>
          <span className="min-w-0 flex-1 truncate font-semibold tracking-wide">SarahMemory World</span>
          <button type="button" aria-pressed={worldFirstPerson} title="First-person virtual world vision" className="shrink-0 rounded border border-cyan-500/40 px-2 py-1" onClick={toggleWorldVision}>{worldFirstPerson?"Exit VR Vision":"VR Vision"}</button>
          <button type="button" aria-pressed={worldStereoEnabled} title="Experimental REAL-3D stereo output; lens compatibility requires calibration" className={`shrink-0 rounded border px-2 py-1 ${worldStereoEnabled?"border-cyan-300 bg-cyan-900 text-white":"border-cyan-500/40"}`} onClick={toggleWorldStereo}>REAL-3D</button>
          <button type="button" className="shrink-0 rounded border border-cyan-500/40 px-2 py-1" onClick={()=>{setWorldMenu(true);setWorldTab('audio');}}>Audio</button>
          <span className={`shrink-0 rounded px-2 py-1 text-[10px] font-medium ${sharedPaused?'bg-amber-950 text-amber-200':worldAuto?'bg-emerald-950 text-emerald-200':'bg-slate-800 text-slate-200'}`}>{sharedPaused?"Paused":worldAuto?"Autonomous":"Manual"}</span>
        </div>
        {worldStereoEnabled&&<div className="flex h-8 min-w-0 items-center gap-2 overflow-x-auto whitespace-nowrap border-t border-cyan-500/25 px-2 text-[10px]">
          <button type="button" className="shrink-0 rounded border border-cyan-500/40 px-2 py-1" disabled={worldStereoTest} onClick={startWorldStereoTest}>Lens test</button>
          <button type="button" aria-pressed={worldStereoSwap} className="shrink-0 rounded border border-cyan-500/40 px-2 py-1" onClick={()=>setWorldStereoSwap(v=>!v)}>Swap eyes</button>
          <span role="status" title={worldStereoStatus} className="shrink-0">{worldStereoStatus}{worldStereoSignal&&!worldStereoSignal.pixelAligned?" · Pixel mapping uncertain":""}</span>
        </div>}
        {!worldStereoEnabled&&worldStereoError&&<p role="status" className="px-2 py-1 text-[10px] text-amber-200">{worldStereoError}</p>}
        <div id="world-menu-controls" hidden={!worldMenu} className="border-t border-slate-800">
          <div className="flex max-w-full gap-1 overflow-x-auto whitespace-nowrap px-2 py-1" role="group" aria-label="World menu categories">
            {([['controls','Control'],['travel','Travel'],['graphics','Graphics'],['audio','Audio'],['population','Population'],['stats','World stats'],['economy','Economy'],['utilities','Utilities'],['learning','Learning'],['social','Society'],['quests','Quests'],['government','Government'],['architecture','Buildings'],['retirement','TRON Retirement'],['inspect','Inspect'],['computer','Computer'],['help','Help']] as const).map(([id,label])=><button key={id} type="button" aria-pressed={worldTab===id} className={`shrink-0 rounded px-2 py-1 ${worldTab===id?'bg-cyan-900 text-white':'hover:bg-slate-800'}`} onClick={()=>setWorldTab(id)}>{label}</button>)}
          </div>
          <div className="overflow-auto border-t border-slate-800 px-2 py-2" style={{maxHeight:'min(30vh, 230px)'}}>
            {worldMenu&&<>
            {worldTab==='controls'&&<div className="space-y-1">        <div className="flex flex-wrap items-center gap-2">
          <button type="button" className="rounded border border-cyan-500/40 px-2 py-1" aria-pressed={worldAuto} onClick={()=>{clearWorldKeys();setWorldAuto(v=>!v);}}>{worldAuto?"Autonomous: on":"Manual control"}</button>
          <button type="button" className="rounded border border-cyan-500/40 px-2 py-1" disabled={worldFirstPerson} aria-pressed={worldFollow||!!followCitizen} onClick={()=>{if(followCitizen){setFollowCitizen(null);setWorldFollow(false);}else setWorldFollow(v=>!v);}}>{followCitizen?`Following C${followCitizen.id+1} G${followCitizen.generation} · release`:worldFollow?"Follow Sarah":"Free camera"}</button>
          <button type="button" className="rounded border border-cyan-500/40 px-2 py-1" onClick={()=>{setWorldFirstPerson(false);setFollowCitizen(null);setWorldFollow(true);setWorldLocate(v=>v+1);}}>Find Sarah</button>
          <button type="button" className="rounded border border-cyan-500/40 px-2 py-1" aria-pressed={sharedPaused} onClick={()=>{clearWorldKeys();if(lightSelected){setWorldPaused(false);updateAudioSettings({lightWorldRunning:sharedPaused});}else setWorldPaused(v=>!v);}}>{sharedPaused?"Resume world":"Pause world"}</button>
          <button type="button" className="rounded border border-cyan-500/40 px-2 py-1" onClick={()=>{clearWorldKeys();setWorldAuto(false);travelTo("stop");}}>Stop</button>
        </div>
<span role="status" className="text-[11px] text-slate-300">{worldPause.reason} · {citizenActivity} · Click citizen to follow; Shift-click to request meeting.</span></div>}
            {worldTab==='travel'&&<div className="flex flex-wrap items-center gap-2">
          <select aria-label="World destination" className="max-w-[12rem] rounded bg-slate-900 p-1 text-cyan-100" value={worldDestination} onChange={e=>setWorldDestination(e.target.value)}>{REGION_SITES.map(s=><option key={s.id} value={s.id}>{s.name}</option>)}</select>
          <button type="button" className="rounded border border-cyan-500/40 px-2 py-1" onClick={()=>travelTo(worldDestination)}>Travel</button>
          <button type="button" className="rounded border border-cyan-500/40 px-2 py-1" onClick={()=>travelTo("dragon-call")}>Call dragon</button>
          <button type="button" className="rounded border border-cyan-500/40 px-2 py-1" onClick={()=>travelTo("dragon-mount")}>Mount / dismount</button>
          <button type="button" className="rounded border border-cyan-500/40 px-2 py-1" onClick={()=>travelTo("dragon-home")}>Return dragon home</button>
        </div>}
            {worldTab==='travel'&&<section className="rounded border border-slate-700 p-2 space-y-2" aria-label="Twenty-five-zone World map"><h4 className="font-medium">World Matrix · north at top</h4><p className="text-[11px] text-slate-400">Select a region to request travel. Select any of the 25 contiguous regions. Resource types and discoveries are synthetic; measured reserve counts appear under Stats.</p><div className="grid grid-cols-5 gap-1">{[...WORLD_ZONES].sort((a,b)=>a.cell.z-b.cell.z||a.cell.x-b.cell.x).map(zone=><button key={zone.id} type="button" className="min-h-12 min-w-0 rounded border border-slate-500 px-1 py-2 text-xs break-words text-white bg-slate-800" onClick={()=>{const id=zone.id===5?'home':`zone-${zone.key}`;setWorldDestination(id);travelTo(id);}} title={`${zone.resources.join(', ')}; ${zone.discoveries.join(', ')}`}><span className="block font-semibold">{zone.id} · {zone.name}</span><span className="block text-[10px] text-slate-300">{zone.resources[0]}</span>{worldStats&&(()=>{const w=sampleZoneWeather(worldStats.tick,zone.id);return <span className="block text-[10px] text-cyan-200">{w.snow?"snow":w.name} · {w.temperature}°C</span>;})()}</button>)}</div><details><summary>Regional resource and discovery catalogue</summary>{WORLD_ZONES.map(z=><p className="mt-1 text-xs" key={z.id}><strong>{z.name}:</strong> {z.resources.join(', ')} · {z.discoveries.join(', ')}</p>)}</details></section>}
            {worldTab==='travel'&&<section className="space-y-2 rounded border border-slate-700 p-2" aria-label="Simulated traffic controls"><h4 className="font-medium">Road traffic &amp; Pathfinder flight</h4><p>Bounded simulated vehicles and flight path. No real vehicle control. Dedicated road drivers are separate from the existing passenger shuttle.</p><div className="flex flex-wrap items-center gap-2"><label>Traffic signal policy <select className="min-h-10 rounded border border-border bg-background text-foreground" value={worldTrafficPolicy} onChange={e=>setWorldTrafficPolicy(Number(e.target.value))}><option value={0}>Round robin</option><option value={1}>Longest queue / wait</option><option value={2}>Weighted queue</option></select></label></div><p role="status">{worldStats?.traffic?`${worldStats.traffic.drivers} drivers · ${worldStats.traffic.moving} moving · ${worldStats.traffic.waiting} waiting · ${worldStats.traffic.signals} signals · ${worldStats.traffic.pedestrianStops} pedestrian yields · ${worldStats.traffic.cellTransitions} road cells traversed · ${worldStats.traffic.longWait} prolonged waits · ${worldStats.traffic.reroutes} detours · ${worldStats.traffic.observedZones.length} zones traversed` : "Waiting for live road observations…"}</p><div className="flex flex-wrap gap-1"><button type="button" className="rounded border border-cyan-500/50 px-2 py-2" onClick={()=>askWorldQuestion("What is the traffic situation?")}>Analyze traffic</button><button type="button" className="rounded border border-cyan-500/50 px-2 py-2" disabled={worldPause.worldPaused||worldPause.avatarPaused||worldStats?.environmentEvidence?.trial?.status==="running"} onClick={runTrafficTrial}>Test alternate signals</button><button type="button" className="rounded border border-cyan-500/50 px-2 py-2" onClick={()=>askWorldQuestion("What did the traffic trial find?")}>Review trial</button><button type="button" className="rounded border border-cyan-500/50 px-2 py-2" onClick={()=>askWorldQuestion("Where is the dinosaur?")}>Locate Leviathan</button></div></section>}
            {worldTab==='travel'&&worldStats&&<details className="rounded border border-slate-700 p-2"><summary>Regional facility activity</summary><div className="grid grid-cols-2 gap-1 text-[11px]">{worldStats.siteActivity.sites.filter(s=>s.visits>0).map(s=><div key={s.id}>{s.name}: {s.visits} visits · {s.work} occupational tasks</div>)}</div><div className="text-[10px] text-slate-400">Observed completed local activity this World session, not additional production or real transactions.</div>{worldStats.siteActivity.recent.slice(-4).reverse().map((receipt,i)=><div key={i} className="text-[11px]">Citizen {receipt.citizen+1} · {receipt.activity} · tick {receipt.tick}</div>)}</details>}
            {worldTab==='graphics'&&<div className="space-y-2"><div className="flex flex-wrap items-center gap-x-4 gap-y-2">
          <select aria-label="World resolution" disabled={worldStereoEnabled} value={worldResolution} onChange={e=>{setWorldMetrics(null);setWorldResolution(e.target.value as WorldResolutionMode);}} className="rounded bg-slate-900 p-1">{(["native","quality","balanced","performance"] as const).map(m=><option key={m} value={m}>{m}</option>)}</select>
          <label><input type="checkbox" checked={worldAdaptive} disabled={worldStereoEnabled||worldResolution==="native"} onChange={e=>{setWorldMetrics(null);setWorldAdaptive(e.target.checked);}} /> Adaptive resolution</label>
          <label className="flex items-center gap-2"><input type="checkbox" checked={worldLabels} onChange={e=>setWorldLabels(e.target.checked)}/> Show location labels</label>
          <label><input type="checkbox" checked={worldProfiling} onChange={e=>{setWorldMetrics(null);setWorldProfiling(e.target.checked);}} /> Frame diagnostics</label>
          {worldProfiling && worldMetrics && <span className="block text-[11px] leading-relaxed break-words" title="Frame intervals; renderer counters from previous render, not GPU timings">{worldMetrics.fps.toFixed(1)} FPS · p50/p95/p99 {worldMetrics.p50.toFixed(1)}/{worldMetrics.p95.toFixed(1)}/{worldMetrics.p99.toFixed(1)} ms · {worldMetrics.width}×{worldMetrics.height} · {worldMetrics.calls} draws · {worldMetrics.triangles} tris · {worldMetrics.geometries} geometries · {worldMetrics.textures} textures</span>}
        </div><section aria-label="REAL-3D stereo display" className="space-y-2 rounded border border-cyan-500/40 p-2">
          <div className="flex flex-wrap items-center justify-between gap-2"><strong>REAL-3D experimental output</strong><button type="button" aria-pressed={worldStereoEnabled} className="rounded border border-cyan-500/40 px-2 py-1" onClick={toggleWorldStereo}>{worldStereoEnabled?"Disable REAL-3D":"Enable REAL-3D"}</button></div>
          <p className="text-[11px] text-slate-300">Separate off-axis views in both Orbit and VR Vision. Cinema glasses require the viewing display to separate polarization; use the lens test. No extra hardware or browser permission is requested.</p>
          <label className="flex flex-wrap items-center gap-2">Pixel multiplexing <select aria-label="REAL-3D pixel multiplexing" value={worldStereoPattern} onChange={e=>setWorldStereoPattern(e.target.value as WorldStereoPattern)} className="rounded bg-slate-900 p-1"><option value="rows">Horizontal rows (passive 3D)</option><option value="columns">Vertical columns (experimental)</option><option value="checker">Checkerboard (experimental)</option></select></label>
          <label className="flex flex-wrap items-center gap-2">Depth strength <input aria-label="REAL-3D depth strength" type="range" className="w-32 accent-cyan-400" min={0} max={150} step={5} value={Math.round(worldStereoDepth*100)} onChange={e=>setWorldStereoDepth(Number(e.target.value)/100)}/><span>{Math.round(worldStereoDepth*100)}%</span></label>
          <label className="flex flex-wrap items-center gap-2">Convergence distance <input aria-label="REAL-3D convergence distance" type="range" className="w-32 accent-cyan-400" min={50} max={200} step={5} value={Math.round(worldStereoConvergence*100)} onChange={e=>setWorldStereoConvergence(Number(e.target.value)/100)}/><span>{Math.round(worldStereoConvergence*100)}%</span></label>
          <p className="text-[10px] text-slate-400">Stereo locks output to browser native pixel ratio where possible; each eye is rendered at a bounded resolution. Normal resolution/adaptive settings resume when disabled. Re-test after moving or resizing the window. If both lenses show both patches, disable the effect; software has not demonstrated polarization separation.</p>
        </section><details className="rounded border border-slate-700 p-2"><summary className="cursor-pointer">Hardware and graphics evidence · {worldResources.level}</summary>
          <div className="mt-2 flex flex-wrap items-center gap-2"><span>{hardwareStatus}</span><button type="button" className="rounded border border-cyan-500/40 px-2 py-1" onClick={()=>setHardwareRefresh(v=>v+1)}>Refresh CORE evidence</button></div>
          <p className="mt-1 text-[11px]">Viewing device: {clientGraphics?.reason??"Preflight not observed"} · Threads {clientGraphics?.threads??"not disclosed"} · RAM hint {clientGraphics?.memoryGB??"not disclosed"} GiB · Initial profile {clientGraphics?.resolution??"default"}. CORE host observations below are separate.</p>
          <div className="mt-1 grid grid-cols-1 gap-1 sm:grid-cols-2 text-[11px]">{[
            ['CPU',worldHardware?.cpu.name],['CPU threads',worldHardware?.cpu.threads],['Motherboard',worldHardware?.motherboard],['RAM total (MiB)',worldHardware?.ram.total_mb??(worldHardware?.ram.inventory_gb!=null?worldHardware.ram.inventory_gb*1024:null)],['RAM available (MiB)',worldHardware?.ram.available_mb],['CPU load (%)',worldHardware?.cpu.load_percent],['RAM load (%)',worldHardware?.ram.load_percent],['GPU',worldHardware?.gpu.name],['GPU driver',worldHardware?.gpu.driver],['VRAM total (MiB, inventory)',worldHardware?.gpu.vram_total_mb],['GPU load at inventory (%)',worldHardware?.gpu.load_percent_at_inventory],['Machine class',worldHardware?.machine_class],['Adaptive mode',worldHardware?.adaptive_mode],['Active browser API',worldGraphics?.api],['Renderer',worldGraphics?.renderer],['Reported native backend',worldGraphics?.backend],['Maximum texture size',worldGraphics?.maxTextureSize],['WebGPU interface',worldGraphics?.webGPUExposed?'Exposed, adapter not tested':'Not observed'],['Guest slice ceiling (ms)',worldResources.vm_slice_ms],['Decision interval floor (s)',worldPolicy.minimum_think_seconds]
          ].map(([name,value])=><div key={String(name)} className="break-words"><span className="text-slate-400">{name}: </span>{value??'Not observed'}</div>)}</div>
          <p className="mt-1 text-[10px] text-slate-400">Inventory: {worldHardware?.inventory_timestamp??'unavailable'}. Compute: {worldHardware?.compute_timestamp??'unavailable'}. Native Vulkan/OpenGL selection belongs to the browser or future native renderer; this view does not change drivers or clocks.</p></details><button type="button" className="rounded border border-cyan-500/40 px-2 py-1" onClick={()=>setTexturePreview(v=>!v)}>{texturePreview?"Use lit materials":"Preview authored texture"}</button><div className="text-[10px] text-slate-300">{worldStatus} · {rigStatus?.clip||'Rig loading'} · {rigStatus?.clips??0} clips · {rigStatus?.morphs??0} morphs</div></div>}
            {worldTab==='audio'&&<section className="space-y-2" aria-label="World audio mixer"><WorldMusicControls surface="world"/>{([['World music','worldMusicVolume',musicVolume],['World effects','worldEffectsVolume',effectsVolume],['Desktop theme effects','themeSceneVolume',desktopEffects]] as const).map(([name,key,value])=><label key={key} className="flex flex-wrap items-center gap-2"><span className="min-w-24">{name}</span><input className="w-32 sm:w-44 max-w-[42vw] h-6 accent-cyan-400" type="range" min={0} max={100} value={value} onChange={e=>updateAudioSettings({[key]:Number(e.target.value)})}/><span className="w-9 text-right tabular-nums">{value}%</span></label>)}<p className="text-[10px] text-slate-400">One player follows the Light desktop and World. Master and output levels apply. No microphone, remote CORE render or cloud.</p></section>}
            {worldTab==='population'&&<div className="space-y-2">
              <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
                <div className="rounded border border-slate-700 p-2"><span className="block text-[10px] text-slate-400">Existing citizens</span><strong className="text-lg">{worldStats?.citizenCount??'—'}</strong></div>
                <div className="rounded border border-slate-700 p-2"><span className="block text-[10px] text-slate-400">Rendered citizens</span><strong className="text-lg">{worldStats?.population??'—'}</strong></div>
                <div className="rounded border border-slate-700 p-2"><span className="block text-[10px] text-slate-400">AgentX</span><strong className="text-sm">Separate avatar</strong></div>
              </div><p className="text-slate-300">Citizens have independent simulated identities; births depend on available resources and checkpoint headroom. The primary avatar is separate from the census.</p>
              <section className="rounded border border-slate-700 p-2" aria-label="Population capacity assessment"><h4 className="font-medium text-cyan-100">Live population headroom</h4><p className="mt-1 text-xs">{capacityAssessment?.reason??'Waiting for live frame and local CORE evidence.'}</p><div className="mt-1 grid grid-cols-2 gap-1 text-xs"><span>Current-generation scene evidence: {populationWitness?`${populationWitness.observed}/${populationWitness.roster}`:"Waiting for scene activity"}</span><span>Observed stable population: {capacityAssessment?.observedPopulation??'Not established'}</span><span>Population ceiling: {worldPolicy.active_population_ceiling??"None configured"}</span><span>Stable windows: {capacityAssessment?.stableWindows??0}/5</span><span>Next test candidate: {capacityAssessment?.nextCandidate??'Hold'}</span></div><p className="mt-1 text-[10px] text-slate-400">No maximum hardware population has been measured. Live GPU/VRAM headroom is not verified. Rendering and checkpoint budgets are independent of the census. This assessment is advisory, not a birth authorization. No crash probing or automatic deletion.</p></section>
              {worldStats?.civicLife&&<section className="rounded border border-slate-700 p-2 space-y-1"><h4 className="font-medium text-cyan-100">Individual lifecycles</h4><p>{worldStats.civicLife.deathCount} deaths · {worldStats.civicLife.people.filter(p=>p.phase==='Childhood'||p.phase==='Education').length} children and students · {worldStats.civicLife.people.filter(p=>p.illness>0||p.injury>0).length} ill or injured · {worldStats.civicLife.people.filter(p=>p.phase==='Retired').length} retired</p><p>{worldStats.civicLife.professionCount} occupational specializations across 12 functional work families. Simulated aging, health and careers; no real medical model.</p><details><summary>Recent historical identities</summary>{worldStats.civicLife.deaths.slice().reverse().map(d=><p key={d.id}>{societyIdentityName(d.id,d.generation)} · age {d.age} · {d.causeName} · {WORLD_ZONES[d.zone-1].name} · estate {d.estate}</p>)}</details></section>}
              {worldProfile&&<details><summary className="cursor-pointer text-slate-400">Initial population objective · {worldProfile.population_target.toLocaleString()} agents (not a permanent cap)</summary><div className="mt-1 grid grid-cols-2 gap-1 sm:grid-cols-3">{worldProfile.embodiments.map(row=><div key={row.id} className="rounded border border-slate-800 p-1"><span className="block text-[10px] text-slate-400">{row.id} · {row.classification}</span>{row.count.toLocaleString()}</div>)}</div></details>}
            </div>}
            {worldTab==='stats'&&<div className="space-y-2">
              {worldStats?.ecosystem&&<section className="rounded border border-slate-700 p-2 text-xs space-y-2"><h4 className="font-medium text-cyan-100">Civilization resource ledger</h4><p>{worldStats.ecosystem.growthHold}</p><p>Resource-qualified births: {worldStats.ecosystem.births} · construction projects: {worldStats.ecosystem.building} · research units: {worldStats.ecosystem.research} · retained family lineages: {worldStats.ecosystem.families.length}</p><p>Recent utility trials: {worldStats.ecosystem.experiments.length} · adopted: {worldStats.ecosystem.experiments.filter(e=>e.adopted).length}</p>{worldStats.ecosystem.experiments.slice(-3).map(e=><p key={`${e.tick}:${e.faction}:${e.kind}`}>Faction {e.faction+1} · {e.kind}: {e.baseline} → {e.candidate} · {e.adopted?'implemented':e.balanced?'not adopted':'rejected: imbalance'}</p>)}<div className="grid gap-1 grid-cols-1 sm:grid-cols-3">{worldStats.ecosystem.zones.map(z=><div key={z.id} className="rounded border border-slate-700 p-1">{WORLD_ZONES[z.id-1]?.name??`Zone ${z.id}`} · food {z.food} · timber {z.wood} · ore {z.ore}</div>)}</div><p className="text-slate-400">Synthetic reserve units; no real-world evidence or execution authority.</p></section>}
              {!worldStats?<div className="text-slate-400">Waiting for the live World projection…</div>:<>
              <div className="flex flex-wrap items-center gap-2 text-slate-300"><span className="font-semibold text-cyan-100">{worldStats.era}</span><span>Simulation tick {worldStats.tick.toLocaleString()}</span><span>· {worldStats.policySource}</span><span className="capitalize">· {(["spring","summer","autumn","winter"] as const)[worldStats.environment.season]} · daylight {Math.round(worldStats.environment.daylight*100)}%</span><span>· {"zone" in worldStats.environment.weather&&"temperature" in worldStats.environment.weather?`Zone ${worldStats.environment.weather.zone} · ${worldStats.environment.weather.temperature}°C · `:""}{"snow" in worldStats.environment.weather&&worldStats.environment.weather.snow?"snow":worldStats.environment.weather.name} · synthetic cloud {Math.round(worldStats.environment.weather.cover*100)}%</span></div>
              <div className="grid grid-cols-2 gap-1.5 sm:grid-cols-4 lg:grid-cols-6">{[
                ['Citizens',worldStats.citizenCount],['Outside central town',worldStats.remoteCitizens],['Research guest jobs',worldStats.researchComputer.completed],['Regional visits',worldStats.siteActivity.sites.reduce((n,s)=>n+s.visits,0)],['Regional occupational tasks',worldStats.siteActivity.sites.reduce((n,s)=>n+s.work,0)],['Moving',worldStats.moving],['Traveling',worldStats.traveling],['Avoiding / waiting',worldStats.blocked],['Encounters',worldStats.meetings],['Central homes',worldStats.homes],['Food stock',worldStats.food],['Goods stock',worldStats.goods],['Treasury credits',worldStats.wealth],['Knowledge stock',worldStats.knowledge],['Trade events',worldStats.trade],['Disputes',worldStats.disputes],['Choices',worldStats.decisionCount],['Goals completed',worldStats.completedGoals],['Goals failed',worldStats.failedGoals],['Exploration choices',worldStats.explorationChoices],['Avoidance steps',worldStats.avoidanceSteps],['Reroutes',worldStats.reroutes]
              ].map(([name,value])=><div key={String(name)} className="rounded border border-slate-700/80 bg-slate-900/50 px-2 py-1"><span className="block text-[10px] text-slate-400">{name}</span><strong className="text-sm tabular-nums">{Number(value).toLocaleString()}</strong></div>)}</div>
              <div className="flex flex-wrap gap-x-3 gap-y-1 text-[11px] text-slate-300">{Object.entries(worldStats.goalCounts).map(([k,v])=><span key={k}>{k}: {v}</span>)}</div>
              <p className="text-[10px] text-slate-400">Local simulated economy and observed session activity. Not real financial, physical or GPU metrics.</p></>}
            </div>}
            {worldTab==='economy'&&<div className="space-y-2">
              {worldStats?.civicLife&&<section className="space-y-2 rounded border border-slate-700 p-2"><h4 className="font-medium text-cyan-100">25 regional accounts</h4><p>Tax and retail settlements: {worldStats.civicLife.checks} checked · {worldStats.civicLife.failures} residual failures · Recorded thefts {worldStats.civicLife.crimeCount}</p><div className="grid grid-cols-1 gap-1 sm:grid-cols-2 lg:grid-cols-3">{worldStats.civicLife.districts.map(d=><article key={d.id} className="rounded border border-slate-700 p-2"><strong>{WORLD_ZONES[d.id-1].name} · {d.community}</strong><p>{d.residents} residents · {d.homes} homes · {d.businesses} businesses</p><p>Food {d.food} · estimated unit price {d.foodPrice} · unmet rations {d.shortages}</p><p>Treasury {d.treasury} cr · wage tax {d.taxRate}% · collected {d.taxes} · spent {d.spending}</p><p>Health service {d.service}% · thefts {d.crimes} · restitutions {d.cases}</p></article>)}</div><details><summary>Commercial enterprises ({worldStats.civicLife.businesses.filter(b=>!b.closed).length} operating)</summary><div className="max-h-48 overflow-y-auto">{worldStats.civicLife.businesses.slice(-80).reverse().map(b=><p key={b.id} className="border-b border-slate-800 p-1">{b.name} #{b.id+1} · {WORLD_ZONES[b.zone-1].name} · Citizen {b.owner+1} · capital {b.capital} · stock {b.stock} · sales {b.sales} · {b.closed?'Closed':'Operating'}</p>)}</div></details><details><summary>Regional transportation services ({worldStats.civicLife.routes.length})</summary><div className="max-h-48 overflow-y-auto">{worldStats.civicLife.routes.map(r=><p key={r.from+':'+r.to+':'+r.mode}>{r.name} · {WORLD_ZONES[r.from-1].name} → {WORLD_ZONES[r.to-1].name} · {r.trips} service trips · {r.cargo} cargo units · level {r.level}</p>)}</div><p>Economic transit accounts are synthetic service settlements, not observed vehicle or passenger journeys.</p></details></section>}
              {worldStats&&<details><summary>Production, payroll and transaction accounting</summary><p>Balanced transfer checks: {worldStats.society.checks.toLocaleString()} · Residual failures: {worldStats.society.failures}</p><div className="overflow-x-auto"><table className="w-full text-left text-xs"><thead><tr><th>Actual cumulative activity</th>{[1,2,3].map(n=><th key={n}>Faction {n}</th>)}</tr></thead><tbody>{SOCIETY_AUDIT_LABELS.map((label,i)=><tr key={label} className="border-t border-slate-800"><td>{label}</td>{worldStats.society.audit.map((r,f)=><td key={f}>{r[i].toLocaleString()}</td>)}</tr>)}</tbody></table></div><p className="text-[10px] text-slate-400">Recorded by the existing economic owner at the actual stock or credit mutation. Work input/output records are normalized simulated units; not a complete double-entry general ledger or physical resource model.</p></details>}
              {!worldStats?.infrastructure?<div className="text-slate-400">Waiting for the existing civilization economy…</div>:<>
                <div className="flex flex-wrap gap-x-4 gap-y-1"><strong>Regional exchange</strong><span>Traded units: {worldStats.infrastructure.volume.toLocaleString()}</span><span>Settled credits: {worldStats.infrastructure.credits.toLocaleString()}</span></div>
                <div className="overflow-x-auto"><table className="w-full text-left text-xs"><thead className="text-slate-400"><tr><th className="p-1">Region</th>{['food','wood','ore','tools','goods'].map(g=><th key={g} className="p-1 capitalize">{g}</th>)}<th className="p-1">Treasury</th></tr></thead><tbody>{worldStats.infrastructure.regions.map(r=><tr key={r.id} className="border-t border-slate-800"><th className="p-1 font-medium">Faction {r.id+1} · {r.population}</th>{Object.entries(r.prices).map(([g,v])=><td key={g} className="p-1 tabular-nums">{v} cr <span className="text-slate-400">/ {r.stocks[g as keyof typeof r.stocks]} stock</span></td>)}<td className="p-1 tabular-nums">{r.treasury}</td></tr>)}</tbody></table></div>
                <details><summary className="cursor-pointer text-cyan-200">Recent settled trades ({worldStats.infrastructure.recent.length})</summary><div className="max-h-32 overflow-y-auto">{worldStats.infrastructure.recent.length===0?<p className="text-slate-400">No qualifying trades recorded yet.</p>:worldStats.infrastructure.recent.slice().reverse().map((r,i)=><div key={`${r.tick}:${r.good}:${i}`} className="border-b border-slate-800 p-1 text-xs">Tick {r.tick} · Faction {r.from+1} → {r.to+1} · {r.quantity} {r.good} · {r.credits} credits</div>)}</div></details>
                <p className="text-[10px] text-slate-400">Local fictional credits. Quotes reflect stock scarcity; actual fills require surplus, demand and available treasury. No real-money settlement.</p>
              </>}
            </div>}
            {worldTab==='utilities'&&<div className="space-y-2">
              <section className="rounded border border-emerald-700/60 p-2 space-y-1" aria-label="Maintenance Leviathan diagnostic observations"><h4 className="font-semibold text-emerald-200">Maintenance Leviathan · diagnostic triage</h4>{(()=>{const m=assessMaintenanceWitness(worldStats?.coreActivity);return <><p>{m.status}</p><p>Ticket inventory: {m.tickets} · QA cache: {m.poison} · MCP: {m.mcp} · Audit: {m.audit}</p><p>Patrol priority: {m.priority??'routine'} · Cached observations only; no ticket closure, repair, quarantine or deletion.</p></>;})()}<label className="flex items-center gap-2"><input type="checkbox" checked={liveDiagnostics} onChange={e=>updateAudioSettings({themeSceneLiveActivity:e.target.checked})}/> Enable authorized local CORE activity observation</label><p className="text-[10px] text-slate-400">Daily ticket and QA witnesses expire after 24 hours; stale or missing evidence is not a healthy result. MCP diagnostic results come from existing explicit runs.</p></section>
              {!worldStats?.infrastructure?<div className="text-slate-400">Waiting for regional utility observations…</div>:<>
                <div className="grid gap-2 sm:grid-cols-3">{worldStats.infrastructure.regions.map(r=><section key={r.id} className="rounded border border-slate-700 p-2"><h4 className="font-medium text-cyan-100">Faction {r.id+1} · {r.population} citizens</h4><div className="mt-1 flex justify-between"><span>Power served</span><strong>{r.utility.served}/{r.utility.demand}</strong></div><div className="h-1 rounded bg-slate-700"><div className="h-1 rounded bg-cyan-500" style={{width:`${r.utility.demand?100*r.utility.served/r.utility.demand:0}%`}}/></div><div className="mt-1 flex justify-between"><span>Water served</span><strong>{r.utility.waterServed}/{r.utility.waterDemand}</strong></div><div className="h-1 rounded bg-slate-700"><div className="h-1 rounded bg-blue-500" style={{width:`${r.utility.waterDemand?100*r.utility.waterServed/r.utility.waterDemand:0}%`}}/></div><dl className="mt-2 grid grid-cols-2 gap-x-2 gap-y-1 text-xs">{[['Solar',r.utility.solar],['Wind',r.utility.wind],['Hydro',r.utility.hydro],['Battery',r.utility.battery],['Clean water',r.utility.clean],['Raw water',r.utility.raw],['Wastewater',r.utility.waste],['Air pollution',r.utility.pollution],['Treatment',r.utility.treated],['Catchment input',r.utility.rain],['Shortage ticks',r.utility.shortageTicks],['Water capacity level',r.utility.waterLevel],['Grid capacity level',r.utility.gridLevel],['Investment credits',r.utility.investmentCredits]].map(([k,v])=><React.Fragment key={String(k)}><dt className="text-slate-400">{k}</dt><dd className="text-right tabular-nums">{v}</dd></React.Fragment>)}</dl></section>)}</div>
                <p className="text-[10px] text-slate-400">Normalized simulation units per economic tick; not real electrical ratings, water safety or air-quality measurements. Regional stocks persist with the existing learning checkpoint. Catchment input is the existing normalized regional water source, not local visual precipitation.</p>
              </>}
            </div>}
            </>}
            <WorldCurriculumPanel visible={worldMenu&&worldTab==='learning'} paused={sharedPaused||!worldMode}/>
            {worldMenu&&<>
            {worldTab==='learning'&&<div className="space-y-2">
              {!worldStats?<div className="text-slate-400">Waiting for local learning evidence…</div>:<>
              <div className="rounded border border-cyan-900 bg-slate-900/60 p-2"><div className="flex items-center justify-between gap-2"><strong>AgentX decision</strong><span className="text-slate-400">{worldStats.primaryGoal??'Considering surroundings'}</span></div><p className="mt-1 text-slate-300">{worldStats.primaryReason}</p><div className="mt-2 grid grid-cols-2 gap-1 sm:grid-cols-5">{Object.entries(worldStats.primaryNeeds).map(([k,v])=><div key={k}><span className="text-[10px] text-slate-400">{k} · {Math.round(v*100)}%</span><div className="h-1 rounded bg-slate-700"><div className="h-1 rounded bg-cyan-500" style={{width:`${Math.round(v*100)}%`}}/></div></div>)}</div></div>
              <div className="grid grid-cols-2 gap-1.5 sm:grid-cols-4">{[
                ['Academy rounds',worldStats.courseRounds],['Citizen XP',worldStats.xp],['Maze evidence',worldStats.mazeEvidence],['World navigation trials',worldStats.trials],['Navigation successes',worldStats.successes],['Wait steps',worldStats.waitSteps],['Abandoned routes',worldStats.abandoned],['Local decisions',worldStats.decisionCount]
              ].map(([name,value])=><div key={String(name)} className="rounded border border-slate-700 p-1.5"><span className="block text-[10px] text-slate-400">{name}</span><strong className="tabular-nums">{Number(value).toLocaleString()}</strong></div>)}</div>
              <details><summary className="cursor-pointer text-cyan-200">Theme knowledge and evidence</summary><div className="mt-2 space-y-1">{[
                ['Matrix',worldStats.learning.ocrTrials,'Synthetic glyph trials; no real face recognition'],['Hack the Planet',worldStats.htp.summary.solved,'Closed cryptology lessons; not proof of cryptanalytic discovery'],['TRON',worldStats.learning.tron,'Practice observations; not verified navigation'],['Voyager / Dark',worldStats.learning.voyager,'Flight / spatial practice; transfer unverified'],['Light',worldStats.learning.light,'Weather observations; shared civilization'],['SKYNET',null,'No separate World metric'],['HAL2000',null,'No separate World metric'],['Vibrant',worldStats.learning.vibrant,'Creative observations'],['WarGames',worldStats.learning.warGames,'Game practice; maze trials seed steering']
              ].map(([name,value,note])=><div key={String(name)} className="flex flex-wrap items-baseline justify-between gap-1 rounded border border-slate-800 p-1"><strong>{name}</strong><span>{value===null?'Unmeasured':Number(value).toLocaleString()}</span><span className="w-full text-[10px] text-slate-400">{note}</span></div>)}</div></details>
              <details className="rounded border border-slate-700 p-2"><summary className="cursor-pointer text-cyan-200">Existing CORE activity witnesses</summary>
                {worldStats.coreActivity?<div className="mt-2 space-y-1"><div className="flex flex-wrap gap-2">{Object.entries(worldStats.coreActivity.organs).map(([name,loaded])=><span key={name} className="rounded border border-slate-700 px-1 py-0.5">{name}: {loaded?'loaded':'not observed'}</span>)}</div><div className="text-slate-300">Neuron queue: {worldStats.coreActivity.neuronQueue??'unavailable'} · active: {worldStats.coreActivity.neuronInFlight??'unavailable'}</div><p className="text-[10px] text-slate-400">Reuses the authorized ThemeActivityBridge snapshot; no additional poll, import or model call. Loaded organs are not proof of agent skill or a completed World integration.</p></div>:<p className="mt-1 text-slate-400">No fresh authorized CORE activity snapshot. Enable existing theme live activity if available. World continues without inventing telemetry.</p>}
              </details>
              <details className="rounded border border-slate-700 p-2"><summary className="cursor-pointer text-cyan-200">Pathfinder / Maintenance observations</summary>{(()=>{const f=getPathfinderObservation(),m=worldStats.coreActivity?.maintenance,d=worldStats.coreActivity?.diagnostics?.mcp;return <div className="space-y-1 text-[11px]"><p>{f?`${f.mission} → ${f.destination} · ${f.completed} arrivals · ${f.reroutes} clearance replans · ${f.distance.toFixed(1)} world units · ${f.seconds.toFixed(1)} seconds`:'No current Pathfinder witness.'}</p>{f&&<p>ALT {f.y.toFixed(1)} · airspeed {f.airspeed.toFixed(1)} · lift {f.lift.toFixed(1)} · drag {f.drag.toFixed(1)} · thrust {f.thrust.toFixed(1)} · wind {f.wind.toFixed(1)} · yaw {f.yaw.toFixed(2)} · pitch {f.pitch.toFixed(2)} · roll {f.roll.toFixed(2)} · policy trials {f.trials.join(' / ')}</p>}<p>{m?.tickets?`Ticket-file inventory: ${m.tickets.scanned} scanned, ${m.tickets.archived} archived, ${m.tickets.errors} errors${m.tickets.limited?' (bounded sample)':''} · ${new Date(m.tickets.completedAt).toLocaleString()}`:'Ticket-file inventory: not observed.'}</p><p>{m?.poison?`QA cache: ${m.poison.checked} checked, ${m.poison.suspects} suspects (not confirmed poisoning), ${m.poison.errors} errors · ${new Date(m.poison.completedAt).toLocaleString()}`:'QA poison scan: not observed.'}</p><p>{m?.audit?`Audit: ${m.audit.attempts} attempts, ${m.audit.failures} failures`:'Audit write witness: not observed.'}</p><p>{d?`Last explicit MCP diagnostic: ${d.ok?'passed':'failed'} · ${d.steps} steps · ${d.errors} errors · ${new Date(d.completedAt<1e12?d.completedAt*1000:d.completedAt).toLocaleString()}`:'MCP diagnostics: not observed.'}</p><p>{assessMaintenanceWitness(worldStats.coreActivity).nextAction}</p><p className="text-slate-400">World flight costs are simulated; no network policy, ticket closure, cleanup, quarantine, or CORE learning authority. Diagnostics are observations from existing authorized runs only.</p></div>;})()}</details>
              <p className="text-[10px] text-slate-400">Decision reasons are computed factors, not hidden thoughts. Local outcomes update bounded preferences. Goal-level outcomes use the existing academy retention setting; active routes and site strings are not saved. No automatic CORE weight promotion.</p></>}
            </div>}
            {worldTab==='social'&&<div className="space-y-2">
              {!worldStats?<div className="text-slate-400">Waiting for actual local encounters…</div>:<>
                <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">{[['Individual memory records',worldStats.memory.records],['Relationship records',worldStats.memory.relationships.length],['Compact evidence bytes',worldStats.memory.bytes],['Local retention',worldRemember?'Enabled':'Session only']].map(([k,v])=><div key={String(k)} className="rounded border border-slate-700 p-2"><span className="block text-[10px] text-slate-400">{k}</span><strong>{v}</strong></div>)}</div>
                <div className="overflow-x-auto"><table className="w-full text-left text-xs"><thead className="text-slate-400"><tr><th className="p-1">Participants</th><th className="p-1">Observed contacts</th><th className="p-1">Familiarity</th><th className="p-1">Shared concern</th><th className="p-1">Tick</th></tr></thead><tbody>{worldStats.memory.relationships.slice().reverse().map(r=><tr key={`${r.a}:${r.ag}:${r.b}:${r.bg}`} className="border-t border-slate-800"><td className="p-1">{r.a===WORLD_PRIMARY_SLOT?'AgentX':`Citizen ${r.a+1} G${r.ag}`} ↔ {r.b===WORLD_PRIMARY_SLOT?'AgentX':`Citizen ${r.b+1} G${r.bg}`}</td><td className="p-1 tabular-nums">{r.count}</td><td className="p-1 tabular-nums">{r.affinity}%</td><td className="p-1 capitalize">{WORLD_SOCIAL_TOPICS[r.topic]}</td><td className="p-1 tabular-nums">{r.tick}</td></tr>)}</tbody></table>{worldStats.memory.relationships.length===0&&<p className="p-1 text-slate-400">No qualifying contacts recorded yet.</p>}</div>
                <p className="text-[10px] text-slate-400">Evidence is local simulated proximity and observable shared concerns, not transcripts, subjective emotion, or CORE knowledge. Familiarity can bias future social goals. Retention uses existing theme learning settings and the existing erase control.</p>
              </>}
            </div>}
            {worldTab==='inspect'&&<section className="min-w-0 space-y-2" aria-label="World object inspector">
              <p className="text-slate-300">Read only. Select a scene object or use the searchable list. While Inspect is open, scene selections do not start travel, interactions or building cutaways. Existing autonomous simulation may continue.</p>
              <label className="block rounded border border-slate-700 p-2">
                <span className="block text-slate-200">Search World objects</span>
                <input type="search" className="min-h-11 w-full min-w-0 rounded border border-slate-700 bg-slate-900 px-2" value={worldInspectionQuery} onChange={e=>setWorldInspectionQuery(e.target.value)} maxLength={100} placeholder="Name, kind, source symbol or ID" />
              </label>
              <label className="block rounded border border-slate-700 p-2">
                <span className="block text-slate-200">Select an object</span>
                <select className="min-h-11 w-full min-w-0 rounded border border-slate-700 bg-slate-900 px-2" value={selectedObject?.id??""} onChange={e=>setWorldInspection(worldObjectCatalog.find(row=>row.id===e.target.value)?.value??null)}>
                  <option value="">Choose an object</option>
                  {matchingObjectList.map(row=><option key={row.id} value={row.id}>{row.title} · {row.description}</option>)}
                </select>
                <span className="block text-slate-400" role="status">{matchingWorldObjects.length} matches{!worldStats?" · Waiting for simulated citizen and building evidence":""}</span>
              </label>
              {selectedObject&&<p className="break-words text-slate-400">World ID: <code>{selectedObject.id}</code> · {selectedObject.description}</p>}
              {worldInspection?.kind==='citizen'&&(()=>{const a=worldStats?.society.profiles.find(p=>p.id===worldInspection.id&&p.generation===worldInspection.generation);const profile=a?worldObservationChannel.readCitizen(a.id,a.generation):undefined;return a?<article className="rounded border border-slate-700 p-2"><strong>{a.name}</strong><div className="flex flex-wrap gap-2 py-1"><button type="button" className="rounded border border-cyan-500/40 px-2 py-1" onClick={()=>askCitizen(a.name)}>Ask Sarah in Chat</button></div>{profile?<div className="space-y-1 border-y border-slate-700 py-1"><p>Academy rank {profile.rank} · {profile.xp} XP · {profile.council?"Elected faction council member":"No elected council office"}</p>{profile.scene?<><p>Observed: {profile.scene.motion} · {profile.scene.kind} · {WORLD_ZONES[profile.scene.zone-1].name}</p><p>Grid X {profile.scene.cellX} / Z {profile.scene.cellZ}{profile.scene.destinationZone!==undefined?` · Destination zone ${profile.scene.destinationZone}`:""}{profile.scene.destinationSite?` · ${REGION_SITES.find(site=>site.id===profile.scene?.destinationSite)?.name??"Named site"}`:""}</p></>:<p>Off-screen: current model profile available; live scene activity is not observed.</p>}</div>:<p className="text-amber-200">Waiting for a fresh generation-matched profile.</p>}<p>Faction {a.faction+1} · {WORLD_WORK_LABELS[a.occupation]} · Skill {a.skill??0} · {a.wallet??0} local credits</p>{(()=>{const p=worldStats?.civicLife?.people.find(p=>p.id===a.id&&p.generation===a.generation);return p?<div className="space-y-1 border-y border-slate-700 py-1"><p>{p.phase} · age {p.ageYears} · {p.profession}</p><p>Purpose: {p.aspiration} · motivation {p.motivation}%</p><p>Residence: {WORLD_ZONES[p.zone-1].name} · education {p.education}% · career experience {p.experience}</p><p>Health {p.health}% · hunger {p.hunger}% · illness {p.illness}% · injury {p.injury}%</p><p>Lifetime wage income {p.income} cr · tax {p.tax} · business employer {p.employer<0?'None':p.employer+1} · outstanding regional loan {p.loan} · partner {p.partner<0?'None':`Citizen ${p.partner+1}`}</p></div>:null;})()}<p className="text-cyan-200">Personal quest level {1+Math.floor(Math.sqrt(a.completed))} · {a.completed} completed chains</p><p>Next: {['Discover a different regional site','Complete qualifying work or guest research','Meet another citizen'][a.phase]}</p><p>Observed visits {a.visits} · Qualified work {a.work} · Research {a.research} · Contacts {a.contacts}</p>{a.metric!==255&&<p>Last retained guest result: {['food','water','power'][a.metric]} = {a.result} simulated units</p>}<p className="text-[10px] text-slate-400">Generation-bound local evidence; quest level is separate from existing academy XP and money.</p></article>:<p>Current identity is no longer available. Select again.</p>;})()}
              {worldInspection?.kind==='site'&&(()=>{const site=REGION_SITES.find(s=>s.id===worldInspection.id),facility=REGIONAL_FACILITIES.find(f=>f.id===worldInspection.id),activity=worldStats?.siteActivity.sites.find(s=>s.id===worldInspection.id);return site?<article className="rounded border border-slate-700 p-2">
                <strong>{site.name}</strong>
                {facility&&<p>{facility.activity} · Eligible roles: {facility.roles.map(r=>WORLD_WORK_LABELS[r]).join(', ')}</p>}
                {activity?<p>Simulated session, observed at World tick {worldStats?.tick}: {activity.visits} visits · {activity.work} qualified tasks</p>:<p>Simulated session activity not yet observed.</p>}
              </article>:<p>Site unavailable.</p>;})()}
              {worldInspection?.kind==='building'&&(()=>{const building=worldStats?.buildings.find(b=>b.key===worldInspection.key);return building?<article className="rounded border border-slate-700 p-2">
                <strong>{building.kind} · grid {building.key}</strong><p>Simulated settlement layout at World tick {worldStats?.tick} · faction {building.faction+1}. No structural or physical assessment.</p>
              </article>:<p>Building evidence unavailable for the current snapshot.</p>;})()}
              {worldInspection?.kind==='source'&&(()=>{const source=WORLD_INSPECTION_SOURCES.find(row=>row.id===worldInspection.id);return source?<article className="break-words rounded border border-slate-700 p-2">
                <strong>{source.title}</strong><p><code>{source.path} · {source.symbol}</code></p><p>{source.summary}</p><p>Source definition only. No live evidence or execution authority.</p>
              </article>:null;})()}
            </section>}
            {worldTab==='quests'&&<section className="space-y-2" aria-label="Quest journal">{!worldStats?<p>Waiting for World evidence…</p>:<>
              <div className="flex flex-wrap gap-3 text-cyan-200"><strong>Quest journal</strong><span>{worldStats.journal.completed} completed</span><span>{worldStats.journal.xp} journal XP</span><span>Chapter {worldStats.journal.chapter}</span></div>
              {worldStats.journal.quests.map(q=><article key={q.id} className="rounded border border-slate-700 p-2"><div className="flex justify-between gap-2"><strong>{q.title} · {q.chapter}</strong><span>{q.done?'Complete':`${q.progress}/${q.target}`}</span></div><p className="text-[11px] text-slate-300">{q.description}</p><div className="my-1 h-1 rounded bg-slate-700"><div className="h-1 rounded bg-cyan-500" style={{width:`${100*q.progress/Math.max(1,q.target)}%`}}/></div><div className="flex flex-wrap gap-2 text-[11px]">{q.nextSite&&<button type="button" className="rounded border border-cyan-500/50 px-2 py-1" onClick={()=>travelTo(q.nextSite!)}>Travel to {REGION_SITES.find(s=>s.id===q.nextSite)?.name??q.nextSite}</button>}<span>{q.xp} XP · {q.contributors} contributors</span></div></article>)}
              <details><summary>World chronicle ({worldStats.journal.history.length})</summary>{worldStats.journal.history.slice().reverse().map(h=><div key={h.sequence} className="border-b border-slate-800 p-1 text-xs">{h.second}s · {h.text}</div>)}</details>
              <details><summary>Individual persistent quest chains ({worldStats.society.profiles.reduce((n,a)=>n+a.completed,0)} completed)</summary><div className="grid gap-1 sm:grid-cols-2">{worldStats.society.profiles.map(a=><button type="button" key={`${a.id}:${a.generation}`} onClick={()=>inspectWorld({kind:"citizen",id:a.id,generation:a.generation})} className="rounded border border-slate-700 p-1 text-left"><strong>{a.name}</strong><div>Level {1+Math.floor(Math.sqrt(a.completed))} · {a.completed} chains · {['Discovery','Work / research','Community'][a.phase]}</div></button>)}</div></details>
              <details><summary>Retained civilization events ({worldStats.society.history.length})</summary>{worldStats.society.history.slice().reverse().map((h,i)=><div key={`${h.tick}:${h.kind}:${i}`} className="border-b border-slate-800 p-1 text-xs">Tick {h.tick} · {SOCIETY_EVENT_NAMES[h.kind]} · {h.kind>=5?'Civilization':`Citizen ${h.actor+1} G${h.generation}`} · {h.kind===2?['food','water','power'][h.detail]??'research':`detail ${h.detail}`} · {h.value}</div>)}</details>
              <p className="text-[10px] text-slate-400">Group journal remains session-local. Individual chains and recent civilization events use the existing opt-in checkpoint; no scripted completion. Retention {worldRemember?'enabled':'disabled'} · last save {getThemeCheckpointStatus().replace(/_/g,' ')}.</p></>}</section>}
            {worldTab==='government'&&<section className="space-y-2" aria-label="Simulated regional government">{!worldStats?<p>Waiting for council evidence…</p>:<>
              <div className="grid gap-2 sm:grid-cols-3">{worldStats.council.offices.map(o=><article key={o.faction} className="rounded border border-slate-700 p-2"><strong>Faction {o.faction+1} council</strong><p className="text-cyan-200">{o.holder===null?'Vacant':`Citizen ${o.holder+1} G${o.generation}`}</p><p>Term {o.term} · {o.votes}/{o.eligible} ballots</p><p>Ends at council time {o.until}s · {o.candidateCount} candidates</p><p className="capitalize">Advisory priority: {o.priority}</p></article>)}</div>
              <details><summary>Advisory departments and local evidence charter</summary><div className="grid gap-2 sm:grid-cols-3">{worldStats.society.departments.map((departments,f)=><div key={f} className="rounded border border-slate-700 p-1"><strong>Faction {f+1}</strong>{departments.map(d=><p key={d.name}>{d.name}: {d.holder?worldStats.society.profiles.find(a=>a.id===d.holder!.id&&a.generation===d.holder!.generation)?.name??'Current delegate':'Vacant'}</p>)}</div>)}</div>{SOCIETY_RULES.map(r=><p key={r.id} className="text-xs p-1">{r.text}</p>)}<p className="text-[10px] text-slate-400">Department delegates are selected by current occupational competency; not additional elected offices or execution privileges.</p></details><details><summary>Election history</summary>{worldStats.council.history.slice().reverse().map((r,i)=><div key={`${r.faction}:${r.term}:${i}`} className="p-1 text-xs">{r.second}s · Faction {r.faction+1} · term {r.term} · {r.holder===null?'Vacant':`Citizen ${r.holder+1}`} · {r.votes}/{r.eligible} · {r.reason}</div>)}</details><p className="text-[10px] text-slate-400">Fictional local elections: 60 active-second terms, maximum two elected terms per current identity. Current tenure and twelve recent election receipts retained when the existing checkpoint is enabled. Advisory only; no authority over CORE, funds or real systems.</p></>}</section>}
            {worldTab==='architecture'&&<section className="space-y-2" aria-label="Building inspection"><label className="flex flex-wrap items-center gap-2">Inspect a furnished ground-floor cutaway<select className="max-w-[18rem] rounded bg-slate-900 p-1" value={worldCutaway} onChange={e=>setWorldCutaway(e.target.value)}><option value="">Exterior view</option>{worldStats?.buildings.map(b=><option key={b.key} value={b.key}>{b.kind} · {b.key} · faction {b.faction+1}</option>)}</select></label><button type="button" className="rounded border border-cyan-500/40 px-2 py-1" onClick={()=>setWorldCutaway("")}>Restore exterior</button><p className="text-[11px] text-slate-400">The selected building is shown as a furnished cutaway in the scene. Collision footprint stays intact; not yet a walkable interior. Use the free camera to inspect the plot.</p></section>}
            {worldTab==='retirement'&&<section className="space-y-2" aria-label="TRON retirement ledger">
              <h4 className="font-semibold text-cyan-100">Volcano / TRON transfer</h4>
              <label className="flex items-center gap-2"><input type="checkbox" checked={randomTronDrills} onChange={e=>setRandomTronDrills(e.target.checked)}/> Random virtual TRON drills (session only)</label>
              <p className="text-[11px] text-slate-300">Autonomous World mode: AgentX gets first chance near a sampled simulated citizen; otherwise the idle dragon may collect it. A missed drop lands at the animated flytrap perimeter and uses the same TRON queue. Random drills are simulations, not verified misconduct. Uncheck to cancel an uncommitted random drill.</p>
              <p className="text-[11px] text-slate-300">Explicit virtual-citizen scenario. Ordinary mistakes and dissent are not rogue-agent evidence. Choose a current identity to test a portal route; the existing arena owns final lifecycle results. Enable theme learning to run the arena; queued transfers wait if practice is paused.</p>
              <label className="flex flex-wrap gap-2 items-center">Citizen <select className="rounded bg-slate-900 p-1 max-w-full" value={worldTransferTarget} onChange={e=>setWorldTransferTarget(e.target.value)}><option value="">Select a simulated citizen</option>{worldStats?.society.profiles.map(a=><option key={`${a.id}:${a.generation}`} value={`${a.id}:${a.generation}`}>{a.name}</option>)}</select></label>
              <div className="flex flex-wrap gap-1">{(['avatar','dragon','plants','leviathan'] as const).map(method=><button key={method} type="button" disabled={!worldTransferTarget||sharedPaused||!worldStats?.society.profiles.some(a=>`${a.id}:${a.generation}`===worldTransferTarget)} className="rounded border border-purple-400/60 px-2 py-1 disabled:opacity-40" onClick={()=>travelTo(`tron-transfer:${method}:${worldTransferTarget}`)}>{method==='avatar'?'Sarah portal':method==='dragon'?'Dragon volcano drop':method==='leviathan'?'Leviathan nearby transfer':'Flytrap fallback test'}</button>)}<button type="button" className="rounded border border-cyan-500/40 px-2 py-1" onClick={()=>travelTo('volcano')}>Visit lookout</button></div>
              {worldStats?.portal.slice().reverse().slice(0,8).map(r=><p key={r.sequence} className="text-xs">Transfer #{r.sequence} · C{r.id+1} G{r.generation} · {r.method} · {r.state} · tick {r.tick}</p>)}
              <h4 className="font-semibold text-cyan-100">TRON retirement ledger</h4>
              {!worldStats?<p>Waiting for World evidence…</p>:<><p role="status">{worldStats.retirements.toLocaleString()} total retirements · {worldStats.retirementLedger.length} retained receipts · {Math.max(0,worldStats.retirements-worldStats.retirementLedger.length)} historical or expired records without retained details.</p>
              <p className="text-[11px] text-slate-400">Latest {WORLD_RETIREMENT_LIMIT} actual simulated retirement receipts. Older checkpoints did not retain individual reasons. TRON practice alone does not retire a citizen; this ledger records completed virtual identity replacement, not CORE quarantine or real AI agent termination.</p>
              {worldStats.retirementLedger.length===0?<p>No individual retirement receipts recorded yet.</p>:<div className="space-y-2" role="list">{worldStats.retirementLedger.slice().reverse().map(a=><article key={a.sequence} role="listitem" className="min-w-0 rounded border border-slate-700 p-2 break-words"><strong>{societyIdentityName(a.id,a.generation)}</strong><div>Receipt #{a.sequence} · tick {a.tick} · faction {a.faction+1} · {CIVILIZATION_ROLES[a.work]}</div><p>{WORLD_RETIREMENT_REASON}</p><div>Final score {a.score}/100 · arena fitness {a.fitness}/100 · {a.wins}/{a.rounds} wins</div><div>Replacement: Citizen {a.id+1} · generation {a.generation+1} · lineage Citizen {a.parent+1}, generation {a.parentGeneration}</div></article>)}</div>}</>}
            </section>}
            {worldTab==='learning'&&worldStats&&<section className="mt-2 rounded border border-emerald-500/50 p-2"><h4 className="font-semibold text-emerald-200">Matrix · Pattern and Glyph Observatory</h4><p>{worldStats.learning.ocrCorrect}/{worldStats.learning.ocrTrials} local synthetic glyph classifications correct. Retention and verified reader controls are in Matrix Theme settings.</p><button type="button" className="rounded border border-emerald-500/50 px-2 py-1" onClick={()=>travelTo('observatory')}>Visit observatory</button><p className="text-[10px] text-slate-400">Procedural emergence is a visualization; the existing shared curriculum owns the measured practice.</p></section>}
            {worldTab==='learning'&&worldStats&&<section className="mt-2 rounded border border-purple-500/50 p-2"><h4 className="font-semibold text-purple-200">Hack the Planet · Cryptology Research Lab</h4><p>{worldStats.htp.summary.solved} verified lessons · {worldStats.htp.summary.attempts} attempts · {worldStats.htp.summary.blocked} retained/blocked · {worldStats.htp.summary.enabled?'research enabled':'research not enabled'}</p><button type="button" className="rounded border border-purple-500/50 px-2 py-1" onClick={()=>travelTo('cryptology')}>Visit lab</button><div className="grid grid-cols-3 gap-1 mt-1">{worldStats.htp.slots.map(q=><div key={q.station} className="min-w-0 rounded border border-slate-700 p-1 break-words text-[10px]"><strong>{q.name}</strong><p>Round {q.round+1} · {q.solved} verified</p>{q.staff&&<p>Assigned C{q.staff.id+1} G{q.staff.generation}</p>}</div>)}</div><p className="text-[10px] text-slate-400">Rotating closed research exercises. Local checkpoint; eligible integrity evidence can be independently retained through Theme settings. No credential recovery or production security promotion.</p></section>}
            {worldTab==='computer'  &&<><div className="text-xs text-slate-300">Citizen research-station guest jobs: {worldStats?.researchComputer.completed??0} · Deferred by shared budget: {worldStats?.researchComputer.deferred??0}{worldStats?.researchComputer.last&&<span> · Last: citizen {worldStats.researchComputer.last.citizen+1}, {worldStats.researchComputer.last.bits}-bit, tick {worldStats.researchComputer.last.tick}, {worldStats.researchComputer.last.metric} sum {worldStats.researchComputer.last.result}</span>}</div><WorldComputer frameMs={worldMetrics?.p95??16.67} paused={sharedPaused} sliceMs={worldResources.vm_slice_ms} worldReport={worldStats?.infrastructure?{tick:worldStats.tick,food:worldStats.infrastructure.regions.map(r=>r.stocks.food),water:worldStats.infrastructure.regions.map(r=>r.utility.waterServed),power:worldStats.infrastructure.regions.map(r=>r.utility.served)}:undefined}/></>}
            {worldTab==='help'&&<p className="text-slate-300">Click terrain or citizen · WASD / arrows after focusing viewport · hold Shift to sprint · drag orbit · scroll zoom · Esc closes or opens menu.</p>}
            </>}
          </div>
        </div>
      </nav>}
      <div className="relative min-h-0 min-w-0 flex-1 overflow-hidden">
      {effective.settlementWorld&&!worldMode ? <div role="alert" className="flex h-full items-center justify-center p-4 text-center text-cyan-100">World unavailable: a compatible 3D avatar asset is required. Select an installed 3D model, or return to Avatar and reopen World.</div> : <Canvas
        shadows={!worldMode&&effective.shadowQuality !== "off"}
        camera={viewportCamera}
        dpr={worldMode?Math.max(.5,worldDpr(worldStereoEnabled?"native":worldResolution, typeof window === "undefined" ? 1 : window.devicePixelRatio)*(!worldStereoEnabled&&worldAdaptive&&worldResolution!=="native"?worldResources.resolution_scale_ceiling:1)):qualityDpr(effective.quality)}
        gl={{ antialias: effective.quality !== "preview" && !(worldMode&&clientGraphics?.resolution==="performance"), alpha: true, powerPreference: "high-performance", precision: "highp" }}
        onCreated={({ gl }) => {
          gl.outputColorSpace = THREE.SRGBColorSpace;
          gl.toneMapping = THREE.ACESFilmicToneMapping;
          gl.toneMappingExposure = qualityToneExposure(effective.quality);
          gl.shadowMap.enabled = !worldMode&&effective.shadowQuality !== "off";
          gl.shadowMap.type = THREE.PCFSoftShadowMap;
          if (!worldMode) gl.setPixelRatio(Math.min(window.devicePixelRatio || 1, worldMode?1.5:effective.quality === "preview" ? 1.35 : isCinematicQuality(effective.quality) ? 3.5 : isHighOrBetterQuality(effective.quality) ? 2.75 : 2.0));
        }}
        performance={{ min: cinematicViewport ? 0.75 : 0.5 }}
        style={{ background: "transparent" }}
        fallback={<div role="alert" className="flex h-full flex-col items-center justify-center gap-2 p-4 text-center text-cyan-100">WebGL is unavailable in this browser. Check browser hardware acceleration and reopen the avatar viewport.{worldMode&&<button type="button" className="rounded border border-cyan-500/40 px-2 py-2" onClick={onUse2D}>Use 2D World overview</button>}</div>}
      >
        {worldMode && <WorldResolution mode={worldResolution} adaptive={worldAdaptive} scaleCeiling={worldResources.resolution_scale_ceiling} pixelExact={worldStereoEnabled} />}
        <WorldGraphicsMonitor report={worldMode?setWorldGraphics:undefined} onLost={onGraphicsLost}/>
        {worldMode && <WorldFrameMonitor key={`${worldResolution}:${worldAdaptive}:${worldStereoEnabled}`} report={reportWorldFrame} interrupted={interruptWorldFrame} />}
        {(worldMode||safeRenderMode!=="gltf_model")&&<CameraController world={worldMode} />}

        {/* Background plane (optional) */}
        {!worldMode&&<SceneBackground url={effective.backgroundUrl} type={effective.backgroundType} />}

        {/* High-end local production lighting rig.  Body/skin/suit readability takes priority over VFX glow. */}
        {!worldMode&&<><hemisphereLight args={["#f7fcff", "#04060a", cinematicViewport ? 1.58 : highViewport ? 1.42 : 1.18]} />
        <ambientLight intensity={cinematicViewport ? 1.06 : highViewport ? 0.96 : 0.72} color="#dffbff" />
        <directionalLight
          castShadow
          position={[1.15, 3.6, 4.8]}
          intensity={cinematicViewport ? 3.65 : highViewport ? 3.1 : 2.3}
          color="#ffffff"
          shadow-mapSize-width={shadowMapSize}
          shadow-mapSize-height={shadowMapSize}
          shadow-camera-near={0.5}
          shadow-camera-far={12}
          shadow-camera-left={-3.5}
          shadow-camera-right={3.5}
          shadow-camera-top={3.5}
          shadow-camera-bottom={-3.5}
          shadow-bias={-0.00012}
        />
        <pointLight position={[2.8, 2.2, 2.6]} intensity={safeRenderMode === "gltf_model" ? (cinematicViewport ? 1.32 : 1.05) : 1.45} color="#63f3ff" />
        <pointLight position={[-2.6, 1.8, 1.5]} intensity={safeRenderMode === "gltf_model" ? (cinematicViewport ? 0.72 : 0.58) : 0.9} color="#2dd0ff" />
        <pointLight position={[0, 0.55, 2.55]} intensity={safeRenderMode === "gltf_model" ? (cinematicViewport ? 1.15 : 0.92) : 0.65} color="#ffffff" />
        </>}

        {/* Avatar */}
        {safeRenderMode === "gold_standard_avatar" ? (
          <GoldStandardAvatar
            expression={effective.expression}
            speaking={effective.speaking}
            listening={effective.listening}
            thinking={effective.thinking}
            gesture={effective.gesture}
            mouseTarget={mouseTarget}
            idleUrl={effective.goldStandardIdleUrl}
            focusedUrl={effective.goldStandardFocusedUrl}
            listeningUrl={effective.goldStandardListeningUrl}
            happyUrl={effective.goldStandardHappyUrl}
            overrideUrl={effective.goldStandardUrl}
            scale={effective.goldStandardScale}
            yOffset={effective.goldStandardYOffset}
            speechCues={effective.speechCues}
            speechStartTime={effective.speechStartTime}
          />
        ) : safeRenderMode === "gltf_model" && activeModelUrl ? (
          <React.Suspense
            fallback={
              <Html center>
                <div className="text-xs text-muted-foreground">Loading SarahMemory 3D Avatar Organ…</div>
              </Html>
            }
          >
            {worldMode ? <AvatarWorld firstPerson={worldFirstPerson} visionYaw={worldVisionYaw} visionSelection={worldInspection} visionInspectTerrain={visionInspectTerrain&&!worldMenu} visionScanRequest={visionScanRequest} onVisionCapture={receiveVisionCapture} inspectedCitizen={worldInspection?.kind==="citizen"?worldInspection:undefined} followCitizen={followCitizen} onFollowCitizen={setFollowCitizen} randomTronDrills={randomTronDrills} trafficPolicy={worldTrafficPolicy} inspectionOnly={inspectionOnly} onInspect={inspectWorld} sprint={worldSprint} cutaway={worldCutaway||undefined} showLabels={worldLabels&&!worldStereoTest} environment={worldProfile?.environment??undefined} construction={worldProfile?.construction??undefined} policy={worldPolicy} policySource={worldProfile?.autonomy?"CORE policy":"local policy"} onStats={worldMenu||worldFirstPerson?setWorldStats:undefined} onPopulation={observePopulation} riderSupported={Boolean(rigStatus?.riderSupported && rigStatus.assetUrl===activeModelUrl)} proxyCount={effective.quarantineProxyCount} paused={worldPause.worldPaused} avatarPaused={worldPause.avatarPaused} onMount={setWorldRiding} locate={worldLocate} onActivity={setCitizenActivity} autonomous={worldAuto} follow={worldFollow} manual={worldManual} travel={worldTravel} onMoving={setWorldMoving} onStatus={setWorldStatus} onEncounter={greetWorld}
              guest={effective.guestModelUrl ? <React.Suspense fallback={null}><GltfAvatar url={effective.guestModelUrl} expression="neutral" pose="stand" useRuntimeStage={false} avatarOffsetY={0} worldHeight={WORLD_HUMAN_HEIGHT} materialMode="balanced"/></React.Suspense>:undefined}>
              <React.Suspense fallback={<Html center><span className="whitespace-nowrap rounded bg-slate-950/90 px-2 py-1 text-xs text-cyan-100">Loading AgentX mesh…</span></Html>}>{primaryMesh}</React.Suspense>
            </AvatarWorld> : primaryMesh}
          </React.Suspense>
        ) : safeRenderMode === "video_sprite" && effective.videoUrl ? (
          <VideoSpriteAvatar url={effective.videoUrl} />
        ) : (
          <ProceduralHoloAvatar
            expression={effective.expression}
            speaking={effective.speaking}
            listening={effective.listening}
            speechCues={effective.speechCues}
            speechStartTime={effective.speechStartTime}
            pose={effective.pose}
            gesture={effective.gesture}
            mouseTarget={mouseTarget}
          />
        )}

        {!worldMode && effective.shadowQuality !== "off" && (
          <ContactShadows
            position={[0, (effective.avatarOffsetY ?? -1.16) + 0.02, 0]}
            opacity={cinematicViewport ? 0.66 : highViewport ? 0.56 : 0.38}
            scale={3.6}
            blur={2.2}
            far={3.8}
            resolution={cinematicViewport ? 4096 : highViewport ? 2048 : 512}
            color="#0b1018"
          />
        )}

        {/* True orbit/zoom is active in mesh-inspect mode.  Gold mode keeps subtle parallax so it does not expose a flat card when dragged. */}
        {(!worldMode||!worldFirstPerson)&&<ViewportOrbitControls world={worldMode} mesh={safeRenderMode==="gltf_model"} pan={safeRenderMode==="gltf_model"&&(!worldMode||(!worldFollow&&!followCitizen))} />}
        {worldMode&&worldStereoEnabled&&<WorldStereoCompositor pattern={worldStereoPattern} swap={worldStereoSwap} calibration={worldStereoTest} firstPerson={worldFirstPerson} depth={worldStereoDepth} convergence={worldStereoConvergence} report={reportWorldStereo} failed={failWorldStereo}/>}
      </Canvas>}
      {worldMode&&worldStereoEnabled&&worldStereoTest&&<div className="absolute inset-0 z-40 flex items-end pointer-events-auto" onPointerDown={e=>e.stopPropagation()} role="group" aria-label="REAL-3D lens calibration">
        <div className="max-h-[55%] w-full overflow-auto border-t border-cyan-500/40 bg-slate-950/95 p-2 text-xs text-cyan-100">
          <p className="mb-1">Wear the glasses normally. Close your right eye, then your left. Select the patch visible with each open eye; select Both if either eye sees both patches.</p>
          <div className="flex flex-wrap items-end gap-2">
            <label className="flex flex-col gap-1">Left eye<select aria-label="Calibration left eye" value={leftLens} onChange={e=>setLeftLens(e.target.value as WorldStereoLensChoice)} className="rounded bg-slate-900 p-1"><option value="">Select</option><option value="left">Left only</option><option value="right">Right only</option><option value="both">Both</option><option value="neither">Neither</option></select></label>
            <label className="flex flex-col gap-1">Right eye<select aria-label="Calibration right eye" value={rightLens} onChange={e=>setRightLens(e.target.value as WorldStereoLensChoice)} className="rounded bg-slate-900 p-1"><option value="">Select</option><option value="left">Left only</option><option value="right">Right only</option><option value="both">Both</option><option value="neither">Neither</option></select></label>
            <button type="button" className="rounded border border-cyan-300 bg-cyan-900 px-2 py-1 disabled:opacity-50" disabled={!worldStereoSignal||worldStereoLensVerdict(leftLens,rightLens)==="pending"} onClick={saveWorldStereoTest}>Record observation</button>
            <button type="button" className="rounded border border-cyan-500/40 px-2 py-1" onClick={()=>setWorldStereoTest(false)}>Cancel</button>
          </div>
          {worldStereoSignal&&!worldStereoSignal.pixelAligned&&<p className="mt-1 text-[10px] text-amber-200">Native pixel alignment is uncertain. Try native browser zoom and an unscaled viewport.</p>}
        </div>
      </div>}
      {worldMode&&worldFirstPerson&&!worldMenu&&!worldStereoTest&&<WorldVisionCockpit stats={worldStats} selection={worldInspection} inspectTerrain={visionInspectTerrain} onMode={()=>setVisionInspectTerrain(v=>!v)} onClear={()=>setWorldInspection(null)} onAsk={askCitizen} onQuestion={askWorldQuestion} onTravel={travelTo} onTrial={runTrafficTrial} scan={visionScan} onScan={requestVisionScan} onDismiss={cancelVisionScan} busy={visionBusy} localScan={localVisionScan}/>}
      {worldMode&&worldFirstPerson&&!worldMenu&&!worldStereoTest&&<div className="pointer-events-none absolute inset-x-0 bottom-0 z-20 flex flex-wrap items-end justify-between gap-2 p-2 text-xs text-cyan-100">
        <div className="rounded bg-slate-950/85 px-2 py-1">Virtual eye view · Drag to look · WASD / arrows · {visionInspectTerrain?"Tap target to inspect":"Tap terrain to travel"}</div>
        <div className="pointer-events-auto grid grid-cols-3 gap-1 rounded bg-slate-950/85 p-1" role="group" aria-label="First-person movement">
          {(["","w","","a","s","d"] as const).map((key,i)=>key?<button type="button" key={i} aria-label={key==="w"?"Walk forward":key==="s"?"Walk backward":key==="a"?"Walk left":"Walk right"} disabled={sharedPaused} className="min-h-10 min-w-10 touch-none rounded border border-cyan-500/40 text-base disabled:opacity-50" onPointerDown={e=>{e.preventDefault();e.stopPropagation();e.currentTarget.setPointerCapture(e.pointerId);clearWorldKeys();setWorldAuto(false);worldManual.current=worldDirection(key)??null;}} onPointerUp={clearWorldKeys} onPointerCancel={clearWorldKeys} onLostPointerCapture={clearWorldKeys} onKeyDown={e=>{if(e.key===" "||e.key==="Enter"){e.preventDefault();setWorldAuto(false);worldManual.current=worldDirection(key)??null;}}} onKeyUp={clearWorldKeys}>{key==="w"?"↑":key==="s"?"↓":key==="a"?"←":"→"}</button>:<span key={i}/>)}
        </div>
      </div>}
      {safeRenderMode === "gltf_model" && !worldMode && <div className="absolute bottom-12 left-2 z-20 max-w-[95%] rounded bg-slate-950/85 p-1 text-[10px] text-cyan-100">
        <button type="button" className="mr-2 rounded border border-cyan-500/40 px-1" onClick={() => setTexturePreview(v => !v)}>{texturePreview ? "Use lit materials" : "Preview authored texture"}</button>
        {effective.embodiment?.motion && <span>CORE plan: {effective.embodiment.motion.name} · </span>}
        {effective.embodiment?.thermal && <span title="Observed hardware status, not an emotion reading">GPU thermal: {effective.embodiment.thermal.status}{typeof effective.embodiment.thermal.temperature_c === "number" ? ` ${effective.embodiment.thermal.temperature_c}°C` : ""} · </span>}
        {effective.embodiment?.attention && <span>Attention: {effective.embodiment.attention.status} · </span>}
        {effective.embodiment?.mimic && <span>Pose response: {effective.embodiment.mimic.status} · </span>}
        {rigStatus?.morphs===0&&<span>No facial rig · </span>}
        {worldMode&&<div>{followCitizen?`Tracking citizen ${followCitizen.id+1} G${followCitizen.generation} · `:""}{worldStatus}{worldMoving&&rigStatus?.clip!=="Walking"?" (walking clip unavailable; translation preview)":""}{effective.guestLabel?" · Guest: "+effective.guestLabel:""}</div>}
        {rigStatus ? <span>{rigStatus.clip || "No supported clip"} · {rigStatus.clips} clips · {rigStatus.morphs} morphs · {rigStatus.mapped}/{rigStatus.meshes} textured meshes{!rigStatus.mapped ? " · Texture unavailable" : ""}</span> : <span>Loading rig…</span>}
      </div>}

      {!effective.settlementWorld&&<div className="pointer-events-none absolute right-3 bottom-3 z-20 rounded-md border border-cyan-500/25 bg-slate-950/70 px-2 py-1 text-[10px] uppercase tracking-[0.18em] text-cyan-100/75 shadow-[0_0_18px_rgba(0,212,255,0.18)] backdrop-blur-sm">
        {safeRenderMode === "gltf_model" ? cinematicViewport ? "GoldStandard Embodied GLB · Gold Ref Only" : "True 3D Mesh · Gold Ref Only" : "Gold Fallback · No GLB Loaded"}
      </div>}
      </div>
    </div>
  );
}

// GLB preloading is intentionally data-driven by /api/avatar/3d/spec. The
// 20260903 package does not include SarahMemoryAvatar_RigBootstrap.glb, so a
// module-level preload would create avoidable 404s before fallback can engage.
