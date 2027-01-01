import { catalogueWardrobePixels, getLook, getHair, getAccessory, type CatalogueLook, type HairId, type AccessoryId } from "@/lib/avatarEmbodiment";
import {virtualSupportStep,virtualGrip,homeRestTransform,worldVisitorWindow} from '@/lib/avatarEmbodiment';
import { readHomeMediaStudy, restorePersonal, PERSONAL_KEY } from "@/lib/avatarEmbodiment";
import React, { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { OrbitControls, Float, Sparkles, Ring, Torus, Sphere, useGLTF, Html, ContactShadows, RoundedBox } from "@react-three/drei";
import * as THREE from "three";
import { AvatarWorld, EmbodiedAvatar, resolveAvatarEye, SharedInteriorFixtures, useWorldRealism, type WorldLiveStats } from "./AvatarWorld";
import {getCitizenCognitionSnapshot,decodeCitizenPacket,getWorldCurriculumSnapshot,setWorldCurriculumLease,clearWorldCurriculumLease,applyWorldCurriculumDesign,type WorldCurriculumLesson,getPathfinderObservation, assessMaintenanceWitness} from "@/lib/themeScenes";
import { filterWorldInspection, worldInspectionCatalog, worldInspectionKey, WORLD_INSPECTION_SOURCES, type WorldInspection } from "@/lib/avatarEmbodiment";
import { measurePersonalBody, personalSkirtRings, HOME_ROOMS, HOME_CENTERS, HOME_FRONT, HOME_WORLD_CELL, homeRoom, homeRoomAt, homeRoute, homeNavigationRoute, homeRoutine, readHomeRoutineWitness, homeWalkable, HOME_RECIPE, HOME_FIXTURE_LABELS, type HomeWitness, isNanoStyle, nanoSuitPixels, getRegionalPresence, publishRegionalPresence, type HomeRoom, type PersonalOutfit, type PersonalScene, type PersonalActivity, type PersonalObserved } from "@/lib/avatarEmbodiment";
import { WorldComputer } from "./WorldComputer";
import { publishWorldView, worldAudioCommand } from "@/lib/worldAudio";
import { WorldMusicControls } from "@/components/panels/audio-mixer/AudioMixerPanel";
import { SOCIETY_RULES, SOCIETY_AUDIT_LABELS, SOCIETY_EVENT_NAMES, societyIdentityName } from "@/lib/worldSociety";
import { WORLD_SOCIAL_TOPICS, WORLD_PRIMARY_SLOT, getThemeCheckpointStatus, WORLD_RETIREMENT_REASON, WORLD_RETIREMENT_LIMIT, CIVILIZATION_ROLES } from "@/lib/themeScenes";
import { chooseWorldRenderBudget,worldDpr, ResolutionGovernor, readWorldHardware, isLocalWorldHardwareOrigin, readWorldGraphics, worldSafeResourcePolicy, WorldCapacityMonitor, type WorldCapacityAssessment, type WorldPopulationWitness, type WorldGraphicsInfo, type WorldHardware, type WorldResolutionMode, type WorldClientGraphics, worldStereoGeometry, worldStereoProjectionShift, worldStereoTargetSize, worldStereoPatternIndex, worldStereoLensVerdict, type WorldStereoPattern, type WorldStereoLensChoice } from "@/lib/worldResolution";
import { apiFetch, getApiBase } from "@/lib/config";
import { FrameMetricsWindow, type FrameMetrics } from "@/lib/worldFrameMetrics";
import { resolveWorldPause,WorldSurveyTracker,EMBODIED_VISION,embodiedLook,constrainEmbodiedYaw,WORLD_EYE_HEIGHT_RATIO,worldViewDirection,worldObservationChannel,worldVisionHeading,readWorldVisionScan,sceneHintsForRegion,type WorldVisionCapture,type WorldVisionScan } from "@/lib/worldFixedStep";
import { useWindowStore } from "@/stores/useWindowStore";
import riderPose from "@/assets/sarah-r35-riding.json";
import {WORLD_ZONES} from "@/lib/avatarEmbodiment";
import {sampleZoneWeather} from "@/lib/worldClimate";
import { WORLD_HUMAN_HEIGHT, avatarPortraitFrame, designTextiles, makeTextilePixels, makeAvatarAppearancePixels, makeWardrobeGlowPixels, compareSelfFrames, visualBlink, BODY_MOTION_CLIPS, REGION_SITES, REGIONAL_FACILITIES, WORLD_WORK_LABELS, type GridCell, type AvatarSelfStudio, type TextileDesign, readWorldDevelopment, localWorldPolicy, } from "@/lib/avatarEmbodiment";
import * as SkeletonUtils from "three/examples/jsm/utils/SkeletonUtils.js";
import { useSarahStore, AvatarPose, getMediaMusicRhythm } from "@/stores/useSarahStore";
import { chatApi, type AvatarSpeechCue, readPersonalMediaStatus, readPersonalLocalVideo, readPersonalDisplaySurface, registerHomePublisherAnchor, readPersonalPublisherActive, readPersonalCinemaMedia, readAvatarWebcam, registerHomeWitness, registerSelfPortraitReader, registerSpatialWitness, type SpatialWitness } from "@/lib/api";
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
  onHomeExit?:()=>void;
  onHomeEnter?:()=>void;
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

// Personal presentation is a reversible layer on the installed rig, never a body rewrite.
function personalSkin(body:THREE.SkinnedMesh,geo:THREE.BufferGeometry,color:string,name:string){
  const material=new THREE.MeshStandardMaterial({color,roughness:.88,metalness:.02,side:THREE.DoubleSide});
  const part=new THREE.SkinnedMesh(geo,material);part.name="Sarah_Personal_"+name;
  part.position.copy(body.position);part.quaternion.copy(body.quaternion);part.scale.copy(body.scale);
  part.bindMode=body.bindMode;part.bind(body.skeleton,body.bindMatrix);part.frustumCulled=false;
  part.castShadow=true;body.parent!.add(part);return part;
}
function personalSkirtGeometry(body:THREE.SkinnedMesh,outfit:PersonalOutfit,look?:CatalogueLook){
  const rings=personalSkirtRings(body.geometry.attributes.position,outfit,look),n=64;
  const joint=(name:string)=>{const i=body.skeleton.bones.findIndex(b=>b.name.toLowerCase().replace(/[._-]/g,"")===name.toLowerCase().replace(/[._-]/g,""));if(i<0)throw Error("Missing garment joint");return i;};
  const waist=joint("spine"),left=joint("thigh.L"),right=joint("thigh.R");
  const p:number[]=[],j:number[]=[],w:number[]=[],idx:number[]=[],vc:number[]=[];
  rings.forEach((r,row)=>{for(let i=0;i<=n;i++){
    const a=i/n*Math.PI*2,u=row/(rings.length-1),fold=1+.035*Math.sin(a*16)*u;
    const x=Math.cos(a)*r.rx*fold,z=r.zc+Math.sin(a)*r.rz*fold;
    p.push(x,r.y,z);
    if(look){const c=new THREE.Color(look.cut==="skirt"?look.secondary:look.primary);
      const shade=look.pattern==="pleat"?.93+.09*Math.cos(a*16):look.pattern==="satin"?.92+.10*Math.sin(a*3+u*3):look.pattern==="floral"?.88+.14*Math.sin(a*18)*Math.cos(u*20):1;c.multiplyScalar(shade);vc.push(c.r,c.g,c.b);}
    const blend=Math.min(.82,u*1.3),l=THREE.MathUtils.clamp(.5+x/.20,0,1);
    j.push(waist,left,right,0);w.push(1-blend,blend*l,blend*(1-l),0);
    if(row>0&&i>0){const b=row*(n+1)+i;idx.push(b-n-2,b-n-1,b,b-n-2,b,b-1);}
  }});
  const geo=new THREE.BufferGeometry();geo.setAttribute("position",new THREE.Float32BufferAttribute(p,3));geo.setAttribute("skinIndex",new THREE.Uint16BufferAttribute(j,4));geo.setAttribute("skinWeight",new THREE.Float32BufferAttribute(w,4));geo.setIndex(idx);if(look)geo.setAttribute("color",new THREE.Float32BufferAttribute(vc,3));geo.computeVertexNormals();return geo;
}
function personalUpperGeometry(body:THREE.SkinnedMesh,mask:Uint8ClampedArray,style:PersonalOutfit,flipY:boolean,strict=false){
 const g=body.geometry,p=g.attributes.position,n=g.attributes.normal,uv=g.attributes.uv,si=g.attributes.skinIndex,sw=g.attributes.skinWeight;
 if(!n||!uv||!si||!sw)throw Error("Body garment attributes missing");
 const eligible=new Uint8Array(p.count);
 for(let i=0;i<p.count;i++){
   const x=p.getX(i),y=p.getY(i),z=p.getZ(i);
   if(y<1.075||y>1.43||Math.abs(x)>(style==="business"?.47:.24))continue;
   if(style==="business"&&z>0&&Math.abs(x)<.045&&y>1.18)continue;
   const u=THREE.MathUtils.clamp(Math.floor(uv.getX(i)*2048),0,2047),v=THREE.MathUtils.clamp(Math.floor((flipY?1-uv.getY(i):uv.getY(i))*2048),0,2047);
   const headWeighted=[0,1,2,3].reduce((sum,k)=>{const indices=[si.getX(i),si.getY(i),si.getZ(i),si.getW(i)];const weights=[sw.getX(i),sw.getY(i),sw.getZ(i),sw.getW(i)];const name=body.skeleton.bones[indices[k]]?.name??"";return sum+(/head|spine[._]?00[56]/i.test(name)?weights[k]:0);},0);
   if(headWeighted<.5&&(mask[(v*2048+u)*4]>100||!strict&&Math.abs(x)<.24))eligible[i]=1;
 }
 const ps:number[]=[],ns:number[]=[],js:number[]=[],ws:number[]=[],ids:number[]=[],remap=new Map<number,number>();
 const vertex=(i:number)=>{const old=remap.get(i);if(old!==undefined)return old;const k=ps.length/3;remap.set(i,k);
   const nx=n.getX(i),ny=n.getY(i),nz=n.getZ(i),offset=.020;
   ps.push(p.getX(i)+nx*offset,p.getY(i)+ny*offset,p.getZ(i)+nz*offset);ns.push(nx,ny,nz);
   js.push(si.getX(i),si.getY(i),si.getZ(i),si.getW(i));ws.push(sw.getX(i),sw.getY(i),sw.getZ(i),sw.getW(i));return k;};
 const index=g.index,count=index?.count??p.count;
 for(let k=0;k+2<count;k+=3){const a=index?index.getX(k):k,b=index?index.getX(k+1):k+1,c=index?index.getX(k+2):k+2;if(eligible[a]&&eligible[b]&&eligible[c])ids.push(vertex(a),vertex(b),vertex(c));}
 if(ids.length<300)throw Error("Garment mask has insufficient coverage");
 const geo=new THREE.BufferGeometry();geo.setAttribute("position",new THREE.Float32BufferAttribute(ps,3));geo.setAttribute("normal",new THREE.Float32BufferAttribute(ns,3));geo.setAttribute("skinIndex",new THREE.Uint16BufferAttribute(js,4));geo.setAttribute("skinWeight",new THREE.Float32BufferAttribute(ws,4));geo.setIndex(ids);return geo;
}
function personalEyewear(body:THREE.SkinnedMesh){
 const joint=body.skeleton.bones.findIndex(b=>b.name==="headfront");if(joint<0)throw Error("Head joint unavailable");
 // Measure the front surface in each eye region. This is a fit preview, not an optical prescription.
 const p=body.geometry.attributes.position;let z=-Infinity;
 for(let i=0;i<p.count;i++)if(p.getY(i)>1.54&&p.getY(i)<1.60&&Math.abs(p.getX(i))>.018&&Math.abs(p.getX(i))<.065)z=Math.max(z,p.getZ(i));
 if(!Number.isFinite(z)||z<.03||z>.20)throw Error("Eye region not compatible");
 const result:THREE.BufferGeometry[]=[];
 for(const x of [-.038,.038]){const g=new THREE.TorusGeometry(.033,.0028,8,36);g.scale(1,.73,1);g.translate(x,1.585,z+.010);result.push(g);}
 for(const x of [-.071,.071]){const arm=new THREE.BoxGeometry(.004,.004,.085);arm.translate(x,1.59,z-.031);result.push(arm);}
 const bridge=new THREE.BoxGeometry(.016,.004,.004);bridge.translate(0,1.593,z+.010);result.push(bridge);
 for(const g of result){const n=g.attributes.position.count,idx=new Uint16Array(n*4),w=new Float32Array(n*4);for(let i=0;i<n;i++){idx[i*4]=joint;w[i*4]=1;}g.setAttribute("skinIndex",new THREE.BufferAttribute(idx,4));g.setAttribute("skinWeight",new THREE.BufferAttribute(w,4));}
 return result;
}
function personalFootwear(body:THREE.SkinnedMesh){
 const g=body.geometry,p=g.attributes.position,n=g.attributes.normal,si=g.attributes.skinIndex,sw=g.attributes.skinWeight;
 const ps:number[]=[],ns:number[]=[],js:number[]=[],ws:number[]=[],ids:number[]=[],colors:number[]=[],remap=new Map<number,number>();
 const vertex=(i:number)=>{const prev=remap.get(i);if(prev!==undefined)return prev;const k=ps.length/3;remap.set(i,k);
   const nx=n.getX(i),ny=n.getY(i),nz=n.getZ(i),y=p.getY(i);
   ps.push(p.getX(i)+nx*.008,y+ny*.008,p.getZ(i)+nz*.008);ns.push(nx,ny,nz);js.push(si.getX(i),si.getY(i),si.getZ(i),si.getW(i));ws.push(sw.getX(i),sw.getY(i),sw.getZ(i),sw.getW(i));
   const c=new THREE.Color(y<.045||y>.236?"#d2a876":"#303f51");colors.push(c.r,c.g,c.b);return k;};
 const eligible=(i:number)=>p.getY(i)<.256&&p.getY(i)>-.015;
 const ix=g.index;for(let k=0;k+2<(ix?.count??p.count);k+=3){const a=ix?ix.getX(k):k,b=ix?ix.getX(k+1):k+1,c=ix?ix.getX(k+2):k+2;if(eligible(a)&&eligible(b)&&eligible(c))ids.push(vertex(a),vertex(b),vertex(c));}
 if(ids.length<300)throw Error("Footwear fit unavailable");
 const geo=new THREE.BufferGeometry();geo.setAttribute("position",new THREE.Float32BufferAttribute(ps,3));geo.setAttribute("normal",new THREE.Float32BufferAttribute(ns,3));geo.setAttribute("skinIndex",new THREE.Uint16BufferAttribute(js,4));geo.setAttribute("skinWeight",new THREE.Float32BufferAttribute(ws,4));geo.setAttribute("color",new THREE.Float32BufferAttribute(colors,3));geo.setIndex(ids);return geo;
}
// Approved hair references guide reversible silhouette changes on the existing high mesh.
// Restrict to authored hair pigment and bind-space head/rear hair; face, skin and rig are untouched.
function catalogueHairGeometry(body:THREE.SkinnedMesh,base:Uint8ClampedArray,mask:Uint8ClampedArray,style:HairId,flipY:boolean){
 const id=Number(style.slice(-2)),source=body.geometry,geo=source.clone(),p=geo.attributes.position,uv=source.attributes.uv;
 const coeff:Record<number,[number,number,number,number]>={1:[.64,.38,.05,.08],2:[.29,.58,.02,.13],3:[.23,.75,-.04,.06],4:[.27,.50,-.04,.04],5:[.93,.56,.07,.00],6:[.21,.62,0,.09],7:[.62,1.08,0,0],8:[.92,.85,0,0],9:[.40,.83,0,0],10:[.65,1.16,0,0],11:[.16,.73,0,.02],12:[.94,1.05,0,.02]};
 const [length,width,side,lift]=coeff[id];let count=0;
 for(let i=0;i<p.count;i++){
  const x=p.getX(i),y=p.getY(i),z=p.getZ(i);if(y<1.09||y>1.7||Math.abs(x)>.235||z>.04)continue;
  const u=THREE.MathUtils.clamp(Math.floor(uv.getX(i)*2048),0,2047),v=THREE.MathUtils.clamp(Math.floor((flipY?1-uv.getY(i):uv.getY(i))*2048),0,2047),idx=(v*2048+u)*4;
  const r=base[idx],g=base[idx+1],b=base[idx+2];if(mask[idx]!==0||base[idx+3]<250||r<38||r-g<23||b-g<6||r-b<8||r>=190||g>=100)continue;
  const t=THREE.MathUtils.clamp((1.57-y)/.37,0,1),rear=THREE.MathUtils.clamp((.04-z)/.065,0,1),f=t*rear;
  if(f<=0)continue;
  const gather=id===2||id===8?Math.sign(x)*Math.abs(x)*.18*f:0;
  p.setXYZ(i,x*(1+(width-1)*f)+side*f+gather,y+(1.57-y)*(1-length)*rear*(.65+.35*t)+lift*f,z+(id===11?.045:0)*f);
  count++;
 }
 if(count<1000){geo.dispose();throw Error("Hair region not established");}
 p.needsUpdate=true;geo.computeVertexNormals();geo.computeBoundingBox();geo.computeBoundingSphere();return geo;
}
function catalogueAccessories(body:THREE.SkinnedMesh,ids:AccessoryId[],parts:THREE.SkinnedMesh[]){
 const add=(g:THREE.BufferGeometry,color:string,bone:string,x=0,y=0,z=0)=>{
  const index=body.skeleton.bones.findIndex(b=>b.name===bone);if(index<0){g.dispose();throw Error("Accessory rig joint unavailable");}
  g.translate(x,y,z);const n=g.attributes.position.count,j=new Uint16Array(n*4),w=new Float32Array(n*4);
  for(let i=0;i<n;i++){j[i*4]=index;w[i*4]=1;}g.setAttribute("skinIndex",new THREE.BufferAttribute(j,4));g.setAttribute("skinWeight",new THREE.BufferAttribute(w,4));
  parts.push(personalSkin(body,g,color,"accessory-"+parts.length));
 };
 const torus=(radius:number,tube:number,scaleX=1,scaleY=1)=>{const g=new THREE.TorusGeometry(radius,tube,8,32);g.scale(scaleX,scaleY,1);return g;};
 const bead=(r:number)=>new THREE.SphereGeometry(r,10,8);
 for(const id of ids){const a=getAccessory(id);if(!a)continue;const n=Number(id.slice(-2)),silver="#b8c1ca",gold="#bd9858",teal="#288b8b";
  if(a.slot==="earrings"){for(const sign of [-1,1]){add(torus(.017,.0026,.7,1),silver,"headfront",sign*.082,1.50,.025);if(n!==1){const g=bead(.009);g.scale(.68,1.45,.65);add(g,n===2?"#e1e5ec":teal,"headfront",sign*.082,1.468,.029);}}}
  else if(a.slot==="necklace"){for(let i=0;i<31;i++){const t=i/30*Math.PI*2;add(bead(.0045),"#eee1c9","spine.004",.074*Math.cos(t),1.425-.016*Math.sin(t),.034+.061*Math.sin(t));}}
  else if(a.slot==="wrist"){const c=n===5?[silver]:n===6?["#19cedc","#db3ca3"]:[teal,"#6f2e80",gold];for(let k=0;k<c.length;k++){const g=torus(.026,n===5?.007:.0045);g.rotateY(Math.PI/2);add(g,c[k],"hand.L",.536+k*.008,1.444,.006);}}
  else if(a.slot==="hair"){for(let k=0;k<(n===8?5:3);k++){const g=bead(.009);g.scale(.65,1.4,.5);add(g,n===8?gold:silver,"headfront",.078+k*.009,1.60+k*.009,-.031);}}
  else if(a.slot==="bag"){const color=n===10?"#25262c":n===11?silver:teal;const g=new THREE.BoxGeometry(n===11?.12:.17,n===11?.07:.13,.055);add(g,color,"spine",-.18,1.015,.07);if(n!==11){const strap=torus(.21,.009,.6,1);strap.rotateZ(-.23);add(strap,n===10?silver:color,"spine.002",-.12,1.22,.055);}}
  else if(a.slot==="eyewear"){personalEyewear(body).forEach(g=>parts.push(personalSkin(body,g,"#24262e","sunglasses")));for(const x of [-.038,.038]){const g=new THREE.CircleGeometry(.029,24);g.scale(1,.73,1);add(g,"#23252b","headfront",x,1.585,.118);}}
  else if(a.slot==="hat"){const brim=new THREE.CylinderGeometry(.165,.17,.013,48);brim.scale(1,1,.83);add(brim,"#ab895c","headfront",0,1.655,-.025);const crown=new THREE.CylinderGeometry(.085,.105,.095,32);crown.scale(1,1,.9);add(crown,"#ab895c","headfront",0,1.704,-.025);const band=torus(.107,.008);band.rotateX(Math.PI/2);add(band,"#68402c","headfront",0,1.666,-.025);}
  else if(a.slot==="belt"){const g=torus(.124,.014,1,.75);g.rotateX(Math.PI/2);add(g,"#654027","spine",0,1.096,.048);add(new THREE.BoxGeometry(.035,.026,.014),silver,"spine",0,1.096,.15);}
  else if(a.slot==="gloves"){for(const sign of [-1,1]){const g=bead(.04);g.scale(1.2,.48,.74);add(g,"#27252b",sign===1?"hand.L":"hand.R",sign*.587,1.447,.004);}}
 }
}
type PersonalMotionState={phase:PersonalObserved;blend:number;time:number};
type RoomPoint=[number,number];
type DomesticState={fridge:boolean;cabinet:boolean;ingredients:boolean;heat:boolean;window:boolean;plant:number;tv:boolean;meal:boolean;recipe:"vegetable soup"|"pasta";lights:boolean};
const initialDomestic:DomesticState={fridge:false,cabinet:false,ingredients:false,heat:false,window:false,plant:0,tv:false,meal:false,recipe:"vegetable soup",lights:true};
// Observe the actual renderer camera independently from the avatar eye camera.
function SpatialWitnessReader({surface,embodied}:{surface:SpatialWitness["surface"];embodied:boolean}){
 const witness=useRef<SpatialWitness|null>(null),last=useRef(-Infinity);
 const camera=useThree(s=>s.camera),scene=useThree(s=>s.scene);
 const tmp=useMemo(()=>({camera:new THREE.Vector3(),direction:new THREE.Vector3(),eye:new THREE.Vector3(),forward:new THREE.Vector3(),target:new THREE.Vector3(),q:new THREE.Quaternion()}),[]);
 useEffect(()=>{witness.current=null;return registerSpatialWitness(()=>witness.current);},[surface,embodied]);
 useFrame(()=>{
  if(document.hidden){witness.current=null;return;}const now=performance.now();if(now-last.current<500)return;last.current=now;
  const avatar=scene.getObjectByName("sarah-primary-avatar");if(!avatar||!avatar.visible){witness.current=null;return;}
  avatar.getWorldQuaternion(tmp.q);tmp.forward.set(0,0,1).applyQuaternion(tmp.q);tmp.forward.y=0;if(tmp.forward.lengthSq()<.01){witness.current=null;return;}tmp.forward.normalize();
  const yaw=Math.atan2(tmp.forward.x,tmp.forward.z),height=surface==="world"?WORLD_HUMAN_HEIGHT:2.87;
  if(!resolveAvatarEye(avatar,yaw,height,tmp.eye)){witness.current=null;return;}
  camera.getWorldPosition(tmp.camera);camera.getWorldDirection(tmp.direction).normalize();
  let target:SpatialWitness["target"]="elsewhere",best=.94;
  if(!embodied){tmp.target.copy(tmp.eye).sub(tmp.camera);if(tmp.target.lengthSq()>.001){const dot=tmp.target.normalize().dot(tmp.direction);if(dot>best){best=dot;target="avatar";}}}
  // A target is geometric direction only, never a claim of unobstructed vision.
  if(surface==="home"){const tv=scene.getObjectByName("home-cinema-tv-frame");if(tv){tv.getWorldPosition(tmp.target);tmp.target.sub(tmp.camera);if(tmp.target.lengthSq()>.001&&tmp.target.normalize().dot(tmp.direction)>best)target="television";}}
  witness.current={capturedAtMs:Date.now(),surface,mode:embodied?"embodied":"observer",camera:tmp.camera.toArray(),direction:tmp.direction.toArray(),eye:tmp.eye.toArray(),bodyForward:tmp.forward.toArray(),target};
 });
 return null;
}
// A physical-looking virtual clock in the rendered scene, no network or media acquisition.
function HomeWallClock(){
 const clock=useMemo(()=>{const c=document.createElement("canvas");c.width=512;c.height=256;const ctx=c.getContext("2d")!;const texture=new THREE.CanvasTexture(c);texture.colorSpace=THREE.SRGBColorSpace;return {ctx,texture};},[]);
 useEffect(()=>{const paint=()=>{const d=new Date(),ctx=clock.ctx;ctx.fillStyle="#14252d";ctx.fillRect(0,0,512,256);ctx.fillStyle="#dceef0";ctx.textAlign="center";ctx.font="bold 76px sans-serif";ctx.fillText(d.toLocaleTimeString(undefined,{hour:"2-digit",minute:"2-digit"}),256,105);ctx.font="30px sans-serif";ctx.fillText(d.toLocaleDateString(undefined,{weekday:"short",month:"short",day:"numeric",year:"numeric"}),256,158);const holiday:Record<string,string>={"1-1":"New Year's Day","7-4":"US Independence Day","10-31":"Halloween","12-25":"Christmas Day","12-31":"New Year's Eve"};ctx.fillStyle="#9fd8ca";ctx.font="26px sans-serif";const study=readHomeMediaStudy();ctx.fillText(holiday[(d.getMonth()+1)+"-"+d.getDate()]??(study?"Media catalog: "+study.reviewed+"/"+study.total+" reviewed":""),256,210);clock.texture.needsUpdate=true;};paint();const timer=window.setInterval(paint,30000);return()=>window.clearInterval(timer);},[clock]);
 useEffect(()=>()=>clock.texture.dispose(),[clock]);
 return <group position={[.3,3.13,-3.12]}><mesh><boxGeometry args={[1.50,.77,.10]}/><meshStandardMaterial color="#594a40"/></mesh><mesh position={[0,0,.056]}><planeGeometry args={[1.38,.69]}/><meshBasicMaterial map={clock.texture} toneMapped={false}/></mesh></group>;
}
function PersonalRoom({scene,floor,active,firstPerson,videoTexture,screenTexture,selfTexture,steam,spoon,domestic}:{scene:HomeRoom;floor:number;active:boolean;firstPerson:boolean;videoTexture:THREE.Texture|null;screenTexture:THREE.Texture|null;selfTexture:THREE.Texture|null;steam:React.RefObject<THREE.Group>;spoon:React.RefObject<THREE.Group>;domestic:DomesticState}){
 const rb=(p:[number,number,number],size:[number,number,number],color:string,key:string,r=.035,metal=0)=> <RoundedBox key={key} position={p} args={size} radius={Math.min(r,...size.map(v=>v*.45))} smoothness={2} castShadow receiveShadow><meshStandardMaterial color={color} roughness={metal?.35:.78} metalness={metal}/></RoundedBox>;
 const box=(p:[number,number,number],size:[number,number,number],color:string,key:string)=> <mesh key={key} position={p} receiveShadow><boxGeometry args={size}/><meshStandardMaterial color={color} roughness={.83}/></mesh>;
 const cyl=(p:[number,number,number],r:number,h:number,color:string,key:string,b=r,metal=0)=><mesh key={key} position={p} castShadow receiveShadow><cylinderGeometry args={[r,b,h,20]}/><meshStandardMaterial color={color} roughness={metal?.32:.82} metalness={metal}/></mesh>;
 const plant=(x:number,z:number,y=0)=> <group position={[x,y,z]}>{cyl([0,.22,0],.25,.44,"#af7958","pot",.18)}{cyl([0,.44,0],.22,.04,"#40372b","soil")}{Array.from({length:9},(_,i)=><group key={i} rotation={[0,i*2.4,0]}><mesh position={[.17,.65+(i%3)*.15,0]} rotation={[0,0,-.6]} castShadow><sphereGeometry args={[.19,12,8]}/><meshStandardMaterial color={i%3===0?"#7c9a49":"#37634c"}/></mesh></group>)}</group>;
 const indoor=true,living=scene==="home"||scene==="cinema",kitchen=scene==="kitchen";
 const wall=scene==="cinema"?"#343d4b":scene==="office"?"#d2d9dc":"#d9c9b4";
 return <>

   <group position={[0,floor,0]}>
    {(scene==="home"||scene==="office"||scene==="bedroom")&&<HomeWallClock/>}
    {domestic.lights&&<pointLight position={[0,3.35,0]} intensity={12} distance={9} decay={2} color="#ffe9c3"/>}
    {box([0,-.075,0],[11.88,.14,6.68],"#98795c","floor")}
    {indoor?<>{Array.from({length:20},(_,i)=>box([-5.7+i*.59,-.006,0],[.012,.012,6.68],"#72543d","plank"+i))}
     {box([0,(firstPerson||active)?2.1:.34,-3.25],[12,(firstPerson||active)?4.2:.68,.15],wall,"wall")}
     {[-1,1].map(side=>box([side*5.93,firstPerson?2.1:.34,0],[.13,firstPerson?4.2:.68,6.7],wall,"side wall"+side))}
     {[-1,1].map(side=>box([side*3.58,firstPerson?2.1:.34,3.28],[4.72,firstPerson?4.2:.68,.14],wall,"door wall"+side))}
     {firstPerson&&box([0,3.88,3.28],[2.45,.64,.14],wall,"lintel")}{[-1,1].map(side=>box([side*1.22,1.78,3.28],[.09,3.56,.2],"#73533d","jamb"+side))}
     {box([1.24,1.69,3.88],[.10,3.38,1.18],"#876344","open door")}
     {box([0,.14,-3.1],[12,.25,.1],"#f0e1ce","skirting")}
     {rb([-2.6,2.5,-3.12],[3.7,1.88,.16],"#594a40","window")}
     <group position={[-4.34,2.5,-3.021]} rotation={[0,scene==="home"&&domestic.window?-.85:0,0]}><mesh position={[1.74,0,0]}><planeGeometry args={[3.48,1.66]}/><meshBasicMaterial color={scene==="cinema"?"#42566f":"#b8dbea"} side={THREE.DoubleSide}/></mesh></group>
     {[0,1,2,3,4,5,6].map(i=>box([-4.18+i*.49,1.85+(i%3)*.12,-3.0],[.44,.36+(i%3)*.22,.015],scene==="office"?"#748c9b":"#819e86","outside"+i))}
     {box([-2.6,2.5,-2.96],[.065,1.66,.1],"#e4ddd1","mullion")}{box([-2.6,2.53,-2.96],[3.47,.06,.1],"#e4ddd1","cross")}{rb([-2.6,1.58,-2.98],[3.86,.13,.35],"#efe8d9","sill")}
     {plant(-4.4+(scene==="home"?domestic.plant*.55:0),-2.1)}{plant(4.15,-2.25)}
     {scene==="bathroom"||scene==="bedroom"?<group scale={1.45}><SharedInteriorFixtures kind={scene} mirror={scene==="bathroom"&&active}/></group>:living?<>
       {rb([-1.78,.47,-1.61],[3.1,.6,1.03],"#566c6b","base",.12)}
       {rb([-1.78,1.07,-2.02],[3.1,.88,.27],"#526965","back",.13)}
       {[-3.24,-.32].map((x,i)=>rb([x,.86,-1.58],[.28,.57,1.03],"#647e78","arm"+i,.13))}
       {[-2.67,-1.78,-.89].map((x,i)=>rb([x,.815,-1.53],[.82,.21,.94],"#79918a","cushion"+i,.09))}
       {[-2.73,-.83].map((x,i)=><group key={i} position={[x,1.21,-1.83]} rotation={[0,0,i?-.14:.14]}>{rb([0,0,0],[.47,.46,.20],i?"#ceab73":"#b36c66","pillow",.09)}</group>)}
       {[-3.1,-.46].flatMap((x,i)=>[-1.98,-1.19].map((z,j)=>cyl([x,.13,z],.055,.24,"#624a37","leg"+i+j,.08)))}
       {rb([-1.9,.014,.14],[4.1,.025,2.12],"#c8bca5","rug",.008)}
       {rb([-3.45,.58,.36],[1.34,.11,.76],"#754d32","table",.09)}
       {[-3.94,-2.96].flatMap((x,i)=>[.11,.61].map((z,j)=>cyl([x,.28,z],.045,.53,"#49372d","tableleg"+i+j)))}
       {rb([-3.25,.66,.36],[.40,.055,.28],"#315772","book",.015)}
       {cyl([-3.7,.74,.36],.10,.21,"#f0e5c9","cup",.08)}{scene==="cinema"&&<group>
       {cyl([-3.15,.76,.12],.16,.25,"#bc4f46","popcorn tub",.12)}
       {Array.from({length:22},(_,i)=><mesh key={"popcorn"+i} position={[-3.15+Math.sin(i*2.4)*(.025+.1*(i%4)/4),.89+(i%3)*.016,.12+Math.cos(i*2.4)*(.025+.1*(i%4)/4)]}><sphereGeometry args={[.042,6,5]}/><meshStandardMaterial color={i%3?"#f5e6af":"#e4bd78"}/></mesh>)}
       {rb([-3.02,.71,.61],[.24,.12,.34],"#d9a642","chips packet",.035)}
       {rb([-3.55,.69,.60],[.26,.045,.13],"#93586a","candy bar",.016)}
       </group>}
       {cyl([-.05,.14,-2.35],.28,.10,"#734e32","lampbase")}{cyl([-.05,1.1,-2.35],.025,2.05,"#977848","lamppost")}{cyl([-.05,2.17,-2.35],.22,.44,"#ead6a5","shade",.40)}
       {scene==="cinema"?<><group name="home-cinema-tv-frame" position={[-3.1,2.28,2.768]}/>{rb([-3.1,2.28,2.85],[3.65,2.16,.13],"#141a22","tv",.025)}<mesh name="home-cinema-media" position={[-3.1,2.28,2.768]} rotation={[0,Math.PI,0]}><planeGeometry args={[3.43,2.0]}/><meshBasicMaterial color={domestic.tv?(videoTexture?"white":"#233b53"):"#11171b"} map={domestic.tv?videoTexture:null} toneMapped={false}/></mesh>{rb([-3.1,.47,2.7],[3.5,.68,.60],"#75523a","console")}</>:<>
       {rb([2.6,2.38,-3.09],[2.7,1.45,.11],"#73543c","art frame")}<mesh position={[2.6,2.38,-3.02]}><planeGeometry args={[2.48,1.23]}/><meshBasicMaterial color="#c6aa86"/></mesh>
       {[0,1,2,3].map(i=><mesh key={i} position={[1.78+i*.51,2.31+(i%2)*.14,-3.0]}><circleGeometry args={[.43,20]}/><meshBasicMaterial color={["#967a54","#647c6c","#a67b6b","#546f75"][i]}/></mesh>)}
       {rb([2.6,.54,-2.63],[2.8,.96,.65],"#76533a","sideboard",.055)}
       {rb([2.75,1.23,.22],[2.12,.12,1.24],"#825a43","dining table",.055)}
       {[1.88,3.62].flatMap((x,i)=>[-.25,.69].map((z,j)=>cyl([x,.57,z],.055,1.15,"#60432f","dining leg"+i+j)))}
       {rb([2.75,.84,1.53],[.83,.16,.82],"#72857d","dining chair",.05)}
       {rb([2.75,1.25,1.88],[.83,.68,.12],"#72857d","dining chair back",.05)}
       {cyl([2.75,1.32,.61],.29,.05,"#eee6d2","dinner plate")}
       {domestic.meal&&cyl([2.75,1.36,.61],.21,.055,domestic.recipe==="pasta"?"#e5c16e":"#bd8c44","served meal")}
       {cyl([3.12,1.44,.49],.09,.25,"#98bdc0","water glass",.08)}
       </>}
     </>:<>
       {kitchen?rb([1.55,.79,-2.15],[4.4,1.52,1.36],"#415e57","base cabinets",.04):<>{rb([-.36,.79,-2.15],[.58,1.52,1.30],"#72533b","desk drawers",.05)}{rb([3.52,.79,-2.15],[.15,1.52,1.30],"#72533b","desk leg",.04)}</>}
       {rb([1.55,1.59,-2.15],[4.53,.13,1.43],"#e0d8c9","worktop",.035)}
       {kitchen&&Array.from({length:5},(_,i)=><group key={i}>{<group position={[-.52+i*.84,0,-1.447]} rotation={[0,kitchen&&domestic.cabinet&&i===0?-1.2:0,0]}>{rb([.39,.83,0],[.78,1.23,.07],kitchen?"#718b7e":"#946d4a","door",.025)}{rb([.64,1.23,.052],[.18,.035,.045],"#c5a162","handle",.01,.5)}</group>}</group>)}
       {kitchen?<>
          {box([1.55,2.14,-3.11],[4.5,1.0,.09],"#a4a99b","backsplash")}{Array.from({length:11},(_,i)=>box([-.65+i*.44,2.14,-3.047],[.012,1.0,.03],"#d7d2c6","tile seam"+i))}
          {Array.from({length:4},(_,i)=><group key={i}>{rb([-.3+i*1.12,3.23,-2.87],[1.05,1.02,.62],"#eee4cf","upper",.03)}{rb([.08+i*1.12,2.91,-2.53],[.04,.23,.04],"#ad9066","pull",.012,.4)}</group>)}
          {rb([-3.86,1.44,-2.77],[1.21,2.81,.62],"#a7afb2","fridge",.065,.45)}
          {domestic.fridge&&[.65,1.25,1.86,2.42].map((y,i)=><group key={i}>{box([-3.86,y,-2.34],[1.04,.07,.43],"#e7efec","shelf")}{rb([-4.04,y+.2,-2.35],[.25,.33,.23],"#789c79","container")}</group>)}
          <group position={[-4.46,0,-2.36]} rotation={[0,domestic.fridge?-1.22:0,0]}>{rb([.60,1.44,.18],[1.21,2.81,.34],"#a7afb2","fridge door",.065,.45)}{box([.60,1.92,.36],[1.1,.025,.03],"#3b4448","fridge seam")}{rb([1.01,1.48,.39],[.065,.65,.075],"#5d6666","fridge pull",.02,.5)}</group>
          {rb([1.55,1.678,-1.95],[1.02,.04,.66],"#1d282b","cooktop",.02)}
          {[1.28,1.83].flatMap((x,i)=>[-2.14,-1.75].map((z,j)=>cyl([x,1.71,z],.17,.022,domestic.heat&&i===0&&j===1?"#d76f34":"#4b5357","burner"+i+j)))}
          {cyl([1.55,1.80,-1.72],.25,.17,"#59686a","pan",.22,.55)}{cyl([1.55,1.89,-1.72],.206,.025,domestic.ingredients||domestic.meal?"#c68b44":"#54666b","food")}
          {(domestic.ingredients||domestic.meal)&&[0,1,2,3,4].map(i=>rb([1.43+(i%3)*.1,1.92,-1.78+Math.floor(i/3)*.12],[.065,.035,.065],i%2?"#7d973d":"#d88742","vegetable"+i,.012))}
          {active&&domestic.heat&&<Html position={[1.55,2.55,-1.66]} center style={{pointerEvents:"none",whiteSpace:"nowrap",background:"#153b35",color:"white",padding:"3px"}}>{domestic.recipe} · heating</Html>}{rb([1.91,1.86,-1.72],[.41,.06,.07],"#493e35","handle")}
          <group ref={spoon} position={[1.55,1.94,-1.72]}>{cyl([0,.20,0],.026,.42,"#b18a5b","spoon")}</group>
          <group ref={steam} position={[1.55,1.91,-1.72]}>{[0,1,2,3].map(i=><mesh key={i} position={[(i%2-.5)*.12,i*.12,0]}><sphereGeometry args={[.10,8,6]}/><meshBasicMaterial color="#ece9de" transparent opacity={.16} depthWrite={false}/></mesh>)}</group>
          {rb([3.15,1.665,-2.12],[.86,.055,.56],"#777f80","sink",.04,.55)}{cyl([3.14,1.9,-2.43],.035,.43,"#c9cecd","tap",.035,.6)}{rb([3.14,2.12,-2.30],[.065,.06,.31],"#c9cecd","spout",.025,.6)}
          {cyl([-.13,1.73,-1.82],.32,.15,"#b69569","fruit bowl",.19)}
          {[0,1,2].map(i=><mesh key={i} position={[-.33+i*.17,1.89,-1.82]}><sphereGeometry args={[.12,16,10]}/><meshStandardMaterial color={i===1?"#d9b443":"#933b39"}/></mesh>)}
       </>:<>{rb([1.55,2.18,-2.30],[1.68,1.03,.12],"#17252c","monitor",.025)}<mesh name="home-private-screen" position={[1.55,2.18,-2.23]}><planeGeometry args={[1.54,.88]}/><meshBasicMaterial color={screenTexture?"white":"#32596a"} map={screenTexture} toneMapped={false}/></mesh>
          
          {rb([1.55,.77,-.55],[.88,.16,.87],"#40565a","desk chair seat",.07)}
          {rb([1.55,1.25,-.13],[.86,.83,.12],"#40565a","desk chair back",.06)}
          {cyl([1.55,.38,-.55],.085,.62,"#596267","chair post",.085,.6)}
          {[0,1,2,3,4].map(i=><group key={i} position={[1.55,.12,-.55]} rotation={[0,i*Math.PI*2/5,0]}>{rb([0,0,.28],[.11,.09,.60],"#5c6567","chair foot",.02)}{cyl([0,-.035,.54],.07,.07,"#282e35","wheel")}</group>)}
          {rb([1.55,1.7,-1.83],[.74,.065,.27],"#343b40","keyboard",.02)}
          {Array.from({length:48},(_,i)=>rb([1.24+(i%12)*.055,1.743,-1.91+Math.floor(i/12)*.055],[.045,.025,.045],"#677b83","key"+i,.008))}{rb([2.12,1.7,-1.83],[.14,.06,.24],"#343b40","mouse",.03)}
          {selfTexture?<mesh name="home-self-preview" position={[2.03,1.88,-2.212]}><planeGeometry args={[.53,.30]}/><meshBasicMaterial map={selfTexture} toneMapped={false}/></mesh>:null}
          {rb([3.25,2.65,-3.09],[1.15,1.0,.1],"#a98a5f","shelf art")}
       </>}
       {[-.1,2.4].map((x,i)=><group key={i}>{cyl([x,3.78,-1.85],.018,.57,"#594d40","wire")}{cyl([x,3.40,-1.85],.18,.25,"#af8e62","pendant",.34)}</group>)}
     </>}
    </>:null}
   </group>
 </>;
}
type HomePos = {x:number;z:number;yaw:number};
function CitizenCognitionPanel({compact=false}:{compact?:boolean}){
 const [snapshot,setSnapshot]=useState(()=>getCitizenCognitionSnapshot());
 const [citizen,setCitizen]=useState(""),[kind,setKind]=useState("all");
 useEffect(()=>{const update=()=>setSnapshot(getCitizenCognitionSnapshot());update();const timer=window.setInterval(update,1200);return()=>window.clearInterval(timer);},[]);
 if(!snapshot)return <p>Waiting for the local World simulation owner.</p>;
 const q=citizen.trim(),rows=snapshot.packets.filter(p=>(!q||String(p.from+1)===q||String(p.to+1)===q)&&(kind==="all"||String(p.kind)===kind));
 return <section aria-label={compact?"R10 census reconciliation":"Citizen ChatThread"} className="space-y-2 rounded border border-slate-700 p-2">
  <div className="flex flex-wrap items-center gap-3 text-xs">
   <strong className="text-cyan-100">{snapshot.participants}/{snapshot.population} citizens have taken a cognitive turn</strong>
   <span>{snapshot.sequence.toLocaleString()} messages</span><span>{snapshot.studies.toLocaleString()} arithmetic exercises</span>
   <span>{snapshot.marriages.toLocaleString()} new partnerships</span><span>{snapshot.weddings.toLocaleString()} weddings</span><span>{snapshot.leisure.toLocaleString()} venue activities</span><span>{snapshot.projects.toLocaleString()} legacy projects/sketches</span> <span>Generation {snapshot.maxGeneration}</span>
  </div>
  <div className="flex flex-wrap gap-x-3 text-xs text-slate-300"><span>Births from families (lifetime): {snapshot.familyBirths}</span><span>Partnered residents: {snapshot.pressure.householdPartners}</span><span>Food need: {snapshot.pressure.hungry}</span><span>Health below 70: {snapshot.pressure.healthLimited}</span><span>Crowded districts: {snapshot.pressure.crowdedDistricts}</span><span>Utility-limited factions: {snapshot.pressure.utilityLimited}</span></div>
  <div className="flex flex-wrap gap-x-3 text-xs"><span>Since R10 checkpoint tick {snapshot.anchor.toLocaleString()}: +{snapshot.births} additions / −{snapshot.deaths} deaths</span><span>Net {snapshot.net>=0?"+":""}{snapshot.net} · accounting residual {snapshot.residual}</span></div>
  <div className="flex flex-wrap gap-3 text-xs text-cyan-100"><span>Hypotheses tested: {snapshot.researchAttempts}</span><span>Unique publications: {snapshot.researchAccepted}</span><span>Knowledge holders: {snapshot.knowledgeHolders}</span><span>Library study: {snapshot.teachings}</span><span>Inherited references: {snapshot.inherited}</span></div>
  {!compact&&<details className="rounded border border-slate-700 p-2"><summary>World Intranet · Research Library ({snapshot.publications.length})</summary><div className="max-h-60 overflow-auto space-y-1">{snapshot.publications.slice().reverse().filter(p=>!q||String(p.author+1)===q||String(p.reviewer+1)===q).map(p=><article key={p.seq} className="border-b border-slate-700 p-1"><strong>{WORLD_ZONES[p.zone-1]?.name} · normalized policy #{p.policy+1}</strong><p>C{p.author+1}/G{p.generation} · reviewer C{p.reviewer+1}/G{p.reviewerGeneration} · tick {p.tick}</p><p>Training {p.train}/12 | held-out baseline {p.baseline}/12 → {p.test}/12</p></article>)}{!snapshot.publications.length&&<p>Awaiting a qualifying held-out result.</p>}</div><p className="text-[10px] text-slate-400">Bounded internal research publications, no network access or automatic adoption. Citizens read and inherit references.</p></details>}
  {compact?<p className="text-[10px] text-slate-400">The complete census and cognitive turns are independent of the visual cohort. Historical losses before R10 are listed in the existing death ledger; no earlier checkpoint is inferred.</p>:<>
   <div className="flex flex-wrap items-center gap-2"><label>Citizen # <input inputMode="numeric" value={citizen} onChange={e=>setCitizen(e.target.value.replace(/[^0-9]/g,"").slice(0,10))} placeholder="All" className="w-24 rounded bg-slate-900 p-1 border border-slate-700"/></label><label>Topic <select value={kind} onChange={e=>setKind(e.target.value)} className="rounded bg-slate-900 p-1"><option value="all">All exchanges</option><option value="0">Requests</option><option value="1">Resource reports</option><option value="2">Study questions</option><option value="3">Study answers</option><option value="4">Relationships</option><option value="5">Partnerships</option><option value="6">District sketches</option><option value="7">Weddings</option><option value="8">Births</option><option value="9">Venue activities</option><option value="10">Research trials</option><option value="11">Legacy peer replay</option><option value="12">New hypotheses</option><option value="13">Held-out evaluations</option></select></label></div>
   <div className="max-h-72 overflow-auto space-y-1">{rows.length?rows.map(p=><article key={p.seq} className="rounded border border-slate-800 px-2 py-1"><div className="text-[10px] text-cyan-200">#{p.seq} · tick {p.tick} · {societyIdentityName(p.from,p.fg)} → {societyIdentityName(p.to,p.tg)} · {WORLD_ZONES[p.zone-1]?.name}</div><p>{decodeCitizenPacket(p)}</p><details className="text-[10px] text-slate-400"><summary>Local semantic packet</summary><code>{JSON.stringify(p)}</code></details></article>):<p>No matching recent messages.</p>}</div>
   <p className="text-[10px] text-slate-400">Latest 192 typed simulation messages; decoded from actual decisions and resource observations. Not private model thoughts, free-form LLM speech, or external SML/QMath execution.</p>
  </>}
 </section>;
}
function WorldContactTablet({webcam}:{webcam:boolean}){
 const chat=useSarahStore(s=>s.messages[s.messages.length-1]?.content??"");
 const [video,setVideo]=useState<HTMLVideoElement|null>(null);
 useEffect(()=>{const check=()=>setVideo(webcam?readAvatarWebcam():null);check();const id=window.setInterval(check,350);return()=>window.clearInterval(id);},[webcam]);
 const tex=useMemo(()=>{const canvas=document.createElement("canvas");canvas.width=512;canvas.height=288;const ctx=canvas.getContext("2d")!;const t=new THREE.CanvasTexture(canvas);t.colorSpace=THREE.SRGBColorSpace;return {ctx,t};},[]);
 const vt=useMemo(()=>{if(!video)return null;const t=new THREE.VideoTexture(video);t.colorSpace=THREE.SRGBColorSpace;return t;},[video]);
 useEffect(()=>{const {ctx,t}=tex;ctx.fillStyle="#102431";ctx.fillRect(0,0,512,288);ctx.fillStyle="#76e6de";ctx.font="bold 22px sans-serif";ctx.fillText("SarahMemory · local conversation",20,36);ctx.fillStyle="#e2f1f4";ctx.font="20px sans-serif";let line="",y=75;for(const word of chat.slice(0,270).split(/\s+/)){if(ctx.measureText(line+" "+word).width>470){ctx.fillText(line,20,y,470);line=word;y+=26;if(y>259)break;}else line+=(line?" ":"")+word;}if(y<=259)ctx.fillText(line||"Chat Panel stays connected.",20,y,470);t.needsUpdate=true;},[chat,tex]);
 useEffect(()=>()=>tex.t.dispose(),[tex]);useEffect(()=>()=>vt?.dispose(),[vt]);
 return <group name="world-private-contact" position={[0,.40,.31]} rotation={[-.45,Math.PI,0]}><mesh><boxGeometry args={[.38,.235,.025]}/><meshStandardMaterial color="#152d3e"/></mesh><mesh position={[0,0,.014]}><planeGeometry args={[.35,.205]}/><meshBasicMaterial map={vt??tex.t} toneMapped={false}/></mesh></group>;
}
function PersonalStage({observerSeatRequest,scene,floor,children,activity,ambient,request,motion,setPhase,mirror,webcam,firstPerson,exitRequest,onExit,position,onRoom,paused,scanRequest,onScan,remSleep,studyActive,onSurvey,manualKeys,selfPreviewCanvas,onSelfPreview,onDomestic}:{observerSeatRequest:number;scene:PersonalScene;floor:number;children:React.ReactNode;activity:PersonalActivity;ambient:boolean;request:number;motion:React.MutableRefObject<PersonalMotionState>;setPhase:(p:PersonalObserved)=>void;mirror:boolean;webcam:boolean;firstPerson:boolean;exitRequest:number;onExit?:()=>void;position:React.MutableRefObject<HomePos>;onRoom:(room:HomeRoom|null)=>void;paused:boolean;scanRequest:number;onScan:(id:number,capture:WorldVisionCapture|null)=>void;remSleep:boolean;studyActive:boolean;onSurvey:(v:NonNullable<WorldVisionCapture["viewpoint"]>,mediaFrame?:boolean)=>void;manualKeys:React.MutableRefObject<Set<string>>;selfPreviewCanvas:React.RefObject<HTMLCanvasElement>;onSelfPreview:(active:boolean)=>void;onDomestic:(state:DomesticState)=>void}){
 const actor=useRef<THREE.Group>(null),avatarVisual=useRef<THREE.Group>(null),steam=useRef<THREE.Group>(null),spoon=useRef<THREE.Group>(null),readingBook=useRef<THREE.Group>(null);
 const [domestic,setDomestic]=useState<DomesticState>(initialDomestic),domesticRef=useRef(initialDomestic);
 const updateDomestic=(patch:Partial<DomesticState>)=>{domesticRef.current={...domesticRef.current,...patch};setDomestic(domesticRef.current);onDomestic(domesticRef.current);};
 useEffect(()=>{onDomestic(domesticRef.current);},[onDomestic]);
 const witness=useRef<HomeWitness|null>(null);useEffect(()=>registerHomeWitness(()=>witness.current),[]);
 const [room,setRoom]=useState<HomeRoom|null>(()=>homeRoomAt(position.current.x,position.current.z));
 const roomRef=useRef(room),phase=useRef<PersonalObserved>("idle"),target=useRef<PersonalActivity>(activity);
 const queue=useRef<RoomPoint[]>([]),yaw=useRef(position.current.yaw),pitch=useRef(0),elapsed=useRef(0),exit=useRef(false),lastExit=useRef(exitRequest);
 const [video,setVideo]=useState<HTMLVideoElement|null>(null),[display,setDisplay]=useState<HTMLVideoElement|HTMLCanvasElement|null>(null),[call,setCall]=useState<HTMLVideoElement|null>(null);
 const camera=useThree(s=>s.camera),gl=useThree(s=>s.gl),renderScene=useThree(s=>s.scene),lastScan=useRef(scanRequest),controls=useThree(s=>s.controls) as unknown as {target:THREE.Vector3;update:()=>void}|null;
 const chat=useSarahStore(s=>s.messages[s.messages.length-1]?.content??"");
 const chatTexture=useMemo(()=>{const c=document.createElement("canvas");c.width=512;c.height=288;const ctx=c.getContext("2d")!;const t=new THREE.CanvasTexture(c);t.colorSpace=THREE.SRGBColorSpace;return {c,ctx,t};},[]);
 useEffect(()=>{const {ctx,t}=chatTexture;ctx.fillStyle="#102631";ctx.fillRect(0,0,512,288);ctx.fillStyle="#63d9d5";ctx.font="bold 22px sans-serif";ctx.fillText("SarahMemory · Local chat",22,36);ctx.fillStyle="#e1eff0";ctx.font="18px sans-serif";const words=chat.slice(0,320).split(/\s+/);let line="",y=75;for(const w of words){if(ctx.measureText(line+" "+w).width>464){ctx.fillText(line,22,y,464);y+=24;line=w;if(y>262)break;}else line+=(line?" ":"")+w;}if(y<=262)ctx.fillText(line||"Ready for your conversation.",22,y,464);t.needsUpdate=true;},[chat,chatTexture]);
 useEffect(()=>()=>chatTexture.t.dispose(),[chatTexture]);
 useEffect(()=>{const refresh=()=>{setVideo(mirror?readPersonalLocalVideo():null);setDisplay(mirror&&roomRef.current==="cinema"?readPersonalDisplaySurface():null);setCall(webcam?readAvatarWebcam():null);};refresh();const id=window.setInterval(refresh,350);return()=>window.clearInterval(id);},[mirror,webcam]);
 const selfTarget=useMemo(()=>new THREE.WebGLRenderTarget(320,180,{depthBuffer:true}),[]);
 const selfCamera=useMemo(()=>new THREE.PerspectiveCamera(52,320/180,.08,12),[]);
 const lastSelf=useRef(0),selfPreviewActive=useRef(false),selfPixels=useMemo(()=>new Uint8Array(320*180*4),[]);
 useEffect(()=>()=>onSelfPreview(false),[onSelfPreview]);

 useEffect(()=>()=>selfTarget.dispose(),[selfTarget]);
 // Reuse the already playing, authorized local element. CanvasTexture is
 // rebuilt only when the element changes and uploaded at a bounded rate.
 const movieSurface=useMemo(()=>{const canvas=document.createElement("canvas");canvas.width=512;canvas.height=288;const ctx=canvas.getContext("2d")!;ctx.fillStyle="#11171b";ctx.fillRect(0,0,512,288);const texture=new THREE.CanvasTexture(canvas);texture.colorSpace=THREE.SRGBColorSpace;return {canvas,ctx,texture};},[]);
 const movieTexture=(display||video)?movieSurface.texture:null, movieSurvey=useRef({src:"",time:-1,at:0}), movieTime=useRef(-1),lastMovie=useRef(0),tvManuallyOff=useRef(false),movieFrame=useRef<{element:HTMLVideoElement;src:string}|null>(null);
 useEffect(()=>()=>movieSurface.texture.dispose(),[movieSurface]);
 useEffect(()=>{movieTime.current=-1;movieFrame.current=null;movieSurface.ctx.fillStyle="#11171b";movieSurface.ctx.fillRect(0,0,512,288);movieSurface.texture.needsUpdate=true;if((video||display)&&!tvManuallyOff.current)updateDomestic({tv:true});},[video,display,movieSurface]);
 const callTexture=useMemo(()=>{if(!call)return null;const tex=new THREE.VideoTexture(call);tex.colorSpace=THREE.SRGBColorSpace;return tex;},[call]);
 useEffect(()=>()=>callTexture?.dispose(),[callTexture]);
 const local=(r:HomeRoom,x:number,z:number):RoomPoint=>{const c=HOME_CENTERS[r],sign=c[1]<0?1:-1;return [c[0]+x*sign,c[1]+z*sign];};
 const outingAt=useRef(240);const activeRoom=useRef(homeRoom(scene));const committed=useRef(false),routineKey=useRef(""),lastRoutine=useRef(0),heatTime=useRef(0),explicitHold=useRef(false),cookStep=useRef(0),sleepSeen=useRef(false),studySeen=useRef(false);const pose=useRef<{p:RoomPoint;yaw:number;status:PersonalObserved}>({p:[...HOME_CENTERS[activeRoom.current]],yaw:0,status:"idle"});
 const plan=(a:PersonalActivity,r:HomeRoom)=>{if((a==="light_on"||a==="light_off")&&homeRoomAt(position.current.x,position.current.z)){updateDomestic({lights:a==="light_on"});return;}target.current=a;activeRoom.current=r;elapsed.current=0;exit.current=false;committed.current=false;cookStep.current=0;
   const sign=HOME_CENTERS[r][1]<0?1:-1,turn=sign===1?0:Math.PI;
   pose.current=a==="eat"&&r==="home"?{p:local(r,2.75,1.53),yaw:turn+Math.PI,status:"eating"}:(a==="sit"||a==="read"||a==="watch")&&(r==="home"||r==="cinema")?{p:local(r,-1.78,-1.36),yaw:turn,status:a==="read"?"reading":a==="watch"?"watching":"sitting"}:(a==="cook"||a==="stove")&&r==="kitchen"?{p:local(r,1.55,-.70),yaw:turn+Math.PI,status:a==="stove"?"checking_stove":"cooking"}:a==="work"&&r==="office"?{p:local(r,1.55,-.55),yaw:turn+Math.PI,status:"working"}:
   (a==="fridge"||a==="close_fridge")&&r==="kitchen"?{p:local(r,-3.86,-.68),yaw:turn+Math.PI,status:a==="close_fridge"?"closing_refrigerator":"refrigerator"}:
   a==="nap"&&r==="bedroom"?{p:local(r,-1.88,.42),yaw:turn,status:"resting"}:
   (a==="window"||a==="close_window"||a==="plants")&&r==="home"?{p:local(r,-4.35,-.75),yaw:turn+Math.PI,status:a==="window"?"opening_window":a==="close_window"?"closing_window":"arranging_plants"}:
   (a==="light_on"||a==="light_off")?{p:[...HOME_CENTERS[r]],yaw:turn,status:"adjusting_lighting"}:a==="tv_off"?{p:local(r,-1.78,-1.36),yaw:turn,status:"watching"}:a==="walk"?{p:local(r,2.6,1.9),yaw:turn,status:"idle"}:{p:[...HOME_CENTERS[r]],yaw:turn,status:"idle"};
   if((a==="cook"||a==="pasta")&&r==="kitchen"){target.current="cook";updateDomestic({recipe:a==="pasta"?"pasta":"vegetable soup",meal:false});cookStep.current=1;pose.current={p:local(r,-3.86,-.68),yaw:turn+Math.PI,status:"gathering_ingredients"};}
   if(a==="idle"&&homeRoomAt(position.current.x,position.current.z)===r){
    pose.current={p:[position.current.x,position.current.z],yaw:position.current.yaw,status:"idle"};queue.current=[];
   }else {const route=homeNavigationRoute([position.current.x,position.current.z],r,pose.current.p);queue.current=route??[];if(!route){target.current="idle";pose.current={p:[position.current.x,position.current.z],yaw:position.current.yaw,status:"idle"};}}
   if(a!=="cook"&&a!=="pasta"&&a!=="stove"&&domesticRef.current.heat)updateDomestic({heat:false,meal:false});
   if(a!=="fridge"&&a!=="close_fridge"&&domesticRef.current.fridge)updateDomestic({fridge:false});
   if(domesticRef.current.cabinet)updateDomestic({cabinet:false});
 };
 useEffect(()=>{explicitHold.current=request>0;plan(activity,homeRoom(scene));},[scene,activity,request]);
 useEffect(()=>{if(ambient){explicitHold.current=false;lastRoutine.current=0;}},[ambient]);
 useEffect(()=>{if(remSleep&&!sleepSeen.current){sleepSeen.current=true;plan("nap","bedroom");}else if(!remSleep&&sleepSeen.current){sleepSeen.current=false;if(target.current==="nap")plan("idle","bedroom");}},[remSleep]);
 useEffect(()=>{if(studyActive&&!studySeen.current){studySeen.current=true;if(ambient&&!explicitHold.current&&!remSleep)plan("read","home");}else if(!studyActive)studySeen.current=false;},[studyActive,ambient,remSleep]);
 useEffect(()=>{if(exitRequest===lastExit.current)return;lastExit.current=exitRequest;exit.current=true;target.current="idle";const route=homeNavigationRoute([position.current.x,position.current.z],"outside");queue.current=route??[];if(!route){exit.current=false;pose.current={p:[position.current.x,position.current.z],yaw:position.current.yaw,status:"idle"};}},[exitRequest]);
 useEffect(()=>{onRoom(roomRef.current);},[onRoom]);
 useEffect(()=>{motion.current={phase:"idle",blend:0,time:0};return()=>{motion.current={phase:"idle",blend:0,time:0};};},[motion]);
 useEffect(()=>{if(!firstPerson)return;let pointer:number|undefined,lx=0,ly=0;const canvas=gl.domElement;
  const down=(e:PointerEvent)=>{if(e.button!==0)return;pointer=e.pointerId;lx=e.clientX;ly=e.clientY;};
  const move=(e:PointerEvent)=>{if(pointer!==e.pointerId)return;const next=embodiedLook(yaw.current,pitch.current,e.clientX-lx,e.clientY-ly);yaw.current=constrainEmbodiedYaw(next.yaw,position.current.yaw);pitch.current=next.pitch;lx=e.clientX;ly=e.clientY;};
  const up=()=>{pointer=undefined;};const oldTouch=canvas.style.touchAction;canvas.style.touchAction="none";canvas.addEventListener("pointerdown",down);canvas.addEventListener("pointermove",move);canvas.addEventListener("pointerleave",up);window.addEventListener("pointerup",up);window.addEventListener("pointercancel",up);window.addEventListener("blur",up);return()=>{canvas.style.touchAction=oldTouch;canvas.removeEventListener("pointerdown",down);canvas.removeEventListener("pointermove",move);canvas.removeEventListener("pointerleave",up);window.removeEventListener("pointerup",up);window.removeEventListener("pointercancel",up);window.removeEventListener("blur",up);};
 },[firstPerson,gl]);
 const eyeCamera=useMemo(()=>new THREE.PerspectiveCamera(EMBODIED_VISION.fov,480/270,.03,100),[]);
 const scanTarget=useMemo(()=>new THREE.WebGLRenderTarget(480,270,{depthBuffer:true}),[]);
 useEffect(()=>()=>scanTarget.dispose(),[scanTarget]);
 const scanPixels=useMemo(()=>new Uint8Array(480*270*4),[]);
 const lastSeatRequest=useRef(observerSeatRequest),recline=useRef(0),spoonVelocity=useRef(0);
 const bedContact=useRef<{mesh:THREE.Object3D|null;offset:number;zShift:number;sampled:boolean;settled:number;velocity:number}>({mesh:null,offset:0,zShift:0,sampled:false,settled:0,velocity:0});
 const view=useRef({first:false,initialized:false}),followOrigin=useRef(new THREE.Vector3()),lastSurvey=useRef(0),eyeHeight=useRef(2.64),savedCamera=useRef<{near:number;fov:number}|null>(null);
 useEffect(()=>()=>{if(savedCamera.current&&camera instanceof THREE.PerspectiveCamera){camera.near=savedCamera.current.near;camera.fov=savedCamera.current.fov;camera.updateProjectionMatrix();}},[camera]);

 useEffect(()=>{if(!firstPerson)return;const keys=manualKeys.current;const canvas=gl.domElement;canvas.tabIndex=0;
 const down=(e:KeyboardEvent)=>{const k=e.key.toLowerCase();if(!["w","a","s","d","arrowup","arrowdown","arrowleft","arrowright"].includes(k)||document.activeElement!==canvas)return;e.preventDefault();e.stopPropagation();keys.add(k);};
 const up=(e:KeyboardEvent)=>keys.delete(e.key.toLowerCase());const clear=()=>keys.clear();const focus=()=>canvas.focus({preventScroll:true});
 canvas.addEventListener("pointerdown",focus);canvas.addEventListener("keydown",down);window.addEventListener("keyup",up);canvas.addEventListener("blur",clear);window.addEventListener("blur",clear);
 return()=>{keys.clear();canvas.removeEventListener("pointerdown",focus);canvas.removeEventListener("keydown",down);window.removeEventListener("keyup",up);canvas.removeEventListener("blur",clear);window.removeEventListener("blur",clear);};
 },[firstPerson,gl]);
 useFrame((_,delta)=>{
   const g=actor.current;if(!g)return;const state=position.current,dt=Math.min(.08,Math.max(0,delta)),m=motion.current;
   const report=(p:PersonalObserved)=>{m.phase=p;if(phase.current!==p){phase.current=p;setPhase(p);}};
   const stop=paused||document.hidden||window.matchMedia("(prefers-reduced-motion: reduce)").matches;
   m.time+=stop?0:dt;
   if(stop)report("paused");
   else if(firstPerson&&manualKeys.current.size&&recline.current>.01){target.current="idle";queue.current=[];exit.current=false;m.blend=Math.max(0,m.blend-dt*2);report("idle");}
   else if(firstPerson&&manualKeys.current.size){
     explicitHold.current=true;queue.current=[];exit.current=false;target.current="idle";m.blend=Math.max(0,m.blend-dt*3);
     const k=manualKeys.current,f=(k.has("w")||k.has("arrowup")?1:0)-(k.has("s")||k.has("arrowdown")?1:0),side=(k.has("d")||k.has("arrowright")?1:0)-(k.has("a")||k.has("arrowleft")?1:0);
     const scale=dt*1.55/Math.max(1,Math.hypot(f,side)),x=state.x+(Math.sin(yaw.current)*f-Math.cos(yaw.current)*side)*scale,z=state.z+(Math.cos(yaw.current)*f+Math.sin(yaw.current)*side)*scale;
     if(x>HOME_FRONT[0]&&state.x>HOME_FRONT[0]-.48&&Math.abs(z)<1.1){manualKeys.current.clear();report("idle");onExit?.();}
     else if(homeWalkable(x,z,[state.x,state.z])){state.x=x;state.z=z;state.yaw=yaw.current;report("walking");}else report("idle");
     pose.current={p:[state.x,state.z],yaw:state.yaw,status:"idle"};
   }else if(queue.current.length){
    if(recline.current>.01){m.blend=Math.max(0,m.blend-dt*2);report("idle");}
    else if(m.blend>.01)m.blend=Math.max(0,m.blend-dt*2);
    else{const p=queue.current[0],dx=p[0]-state.x,dz=p[1]-state.z,dist=Math.hypot(dx,dz);if(dist<.035){state.x=p[0];state.z=p[1];queue.current.shift();}else{report("walking");const a=Math.atan2(dx,dz),turn=Math.atan2(Math.sin(a-state.yaw),Math.cos(a-state.yaw));state.yaw+=THREE.MathUtils.clamp(turn,-dt*5,dt*5);if(Math.abs(turn)<.3){const step=Math.min(dist,dt*1.75);state.x+=dx/dist*step;state.z+=dz/dist*step;}}}
   }else if(exit.current){if(recline.current>.01)report("idle");else{exit.current=false;report("idle");onExit?.();}}
   else {const p=pose.current,d=Math.atan2(Math.sin(p.yaw-state.yaw),Math.cos(p.yaw-state.yaw));state.yaw+=THREE.MathUtils.clamp(d,-dt*4,dt*4);
     report(p.status);m.blend=p.status==="idle"?Math.max(0,m.blend-dt*2):Math.min(1,m.blend+dt*1.4);
     elapsed.current+=dt;
     if(!committed.current&&m.blend>.75){committed.current=true;switch(target.current){
       case "cook":if(cookStep.current===1)updateDomestic({fridge:true,meal:false});else if(cookStep.current===2)updateDomestic({cabinet:true,ingredients:true});else{updateDomestic({heat:true,meal:false,ingredients:true});heatTime.current=0;}break;
       case "stove":if(domesticRef.current.heat)updateDomestic({heat:false,meal:heatTime.current>=50});break;
       case "fridge":updateDomestic({fridge:true});break;
       case "window":updateDomestic({window:true});break;
       case "close_window":updateDomestic({window:false});break;
       case "close_fridge":updateDomestic({fridge:false});break;
       case "light_on":updateDomestic({lights:true});break;
       case "light_off":updateDomestic({lights:false});break;
       case "tv_off":tvManuallyOff.current=true;updateDomestic({tv:false});break;
       case "plants":updateDomestic({plant:(domesticRef.current.plant+1)%3});break;
       case "watch":tvManuallyOff.current=false;updateDomestic({tv:true});break;
       case "nap":updateDomestic({lights:false});break;
       case "eat":break; // cannot invent prepared food
     }}
     if(target.current==="cook"&&cookStep.current<3&&elapsed.current>4&&committed.current){
       const r="kitchen",turn=Math.PI;cookStep.current++;elapsed.current=0;committed.current=false;
       updateDomestic({fridge:false,cabinet:false});
       pose.current=cookStep.current===2?{p:local(r,-.13,-.68),yaw:turn,status:"gathering_ingredients"}:{p:local(r,1.55,-.70),yaw:turn,status:"cooking"};
       {const route=homeNavigationRoute([state.x,state.z],r,pose.current.p);queue.current=route??[];if(!route){target.current="idle";pose.current={p:[state.x,state.z],yaw:state.yaw,status:"idle"};}}
     }
     if(target.current==="eat"&&elapsed.current>(domesticRef.current.meal?35:2)){updateDomestic({meal:false});target.current="sit";pose.current.status="sitting";}
     if(target.current==="nap"&&remSleep&&elapsed.current>2)pose.current.status="sleeping";
     if(["fridge","close_fridge","stove","window","close_window","plants","light_on","light_off","tv_off"].includes(target.current)&&elapsed.current>5){target.current="idle";pose.current={p:[state.x,state.z],yaw:state.yaw,status:"idle"};}
     // An awake ambient home routine can choose a real routed outing. Manual
     // embodiment, explicit user tasks, active cooking and study keep priority.
     if(onExit&&ambient&&!firstPerson&&!remSleep&&!studyActive&&!explicitHold.current&&!domesticRef.current.heat&&
        !domesticRef.current.fridge&&!domesticRef.current.cabinet&&m.time>=outingAt.current&&elapsed.current>30&&
        ["idle","sitting","reading","working"].includes(m.phase)){
       outingAt.current=m.time+240;
       const route=homeNavigationRoute([state.x,state.z],"outside");
       if(route){exit.current=true;target.current="idle";queue.current=route;return;}
     }
     if(ambient&&!remSleep&&!explicitHold.current&&elapsed.current>45&&m.time-lastRoutine.current>=60){
       lastRoutine.current=m.time;const goal=readHomeRoutineWitness()??homeRoutine(new Date().getHours(),(()=>{try{return restorePersonal(localStorage.getItem(PERSONAL_KEY)).wakeHour??6;}catch{return 6;}})()),key=goal.room+":"+goal.activity;
       if(key!==routineKey.current){routineKey.current=key;if(goal.room!==activeRoom.current||goal.activity!==target.current)plan(goal.activity,goal.room);}
     }
   }
   if(!stop&&domesticRef.current.heat){heatTime.current+=dt;if(heatTime.current>=50){updateDomestic({heat:false,meal:true});if(target.current==="cook"){target.current="idle";pose.current={p:[state.x,state.z],yaw:state.yaw,status:"idle"};}}}
   g.position.set(state.x,0,state.z);g.rotation.y=state.yaw;
   const lying=["resting","sleeping"].includes(m.phase)&&queue.current.length===0&&target.current==="nap";
   if(!stop)recline.current=THREE.MathUtils.clamp(recline.current+(lying?1:-1)*dt*.85,0,1);
   if(avatarVisual.current){
     const q=avatarVisual.current,t=homeRestTransform(recline.current,floor),contact=bedContact.current;
     q.rotation.x=t.rotation;q.position.y=t.y;q.position.z=t.z;
     if(recline.current<.98){contact.sampled=false;contact.mesh=null;contact.settled=0;contact.zShift=0;contact.velocity=0;}
     else if(lying&&!stop&&recline.current>=1){
       // Measure the current posed skinned avatar, excluding the book, utensils and all furniture.
       // Exact vertex bounds are sampled once per docking/model, not every frame.
       let body=g.getObjectByName("sarah-primary-avatar");
       if(!body)g.traverse(o=>{if(!body&&(o as THREE.SkinnedMesh).isSkinnedMesh)body=o;});
       if(body&&(!contact.sampled||contact.mesh!==body)){
         g.updateWorldMatrix(true,true);
         body.traverse(o=>{if((o as THREE.SkinnedMesh).isSkinnedMesh)(o as THREE.SkinnedMesh).skeleton.update();});
         const bounds=new THREE.Box3().setFromObject(body,true);
         const support=floor+(.68+.09)*1.45+.015; // fixture group has its own floor origin
         if(Number.isFinite(bounds.min.y)&&Number.isFinite(bounds.max.y)&&bounds.max.y-bounds.min.y<1.8){
           contact.offset=THREE.MathUtils.clamp(support-bounds.min.y,-.75,.75);
           const bed=local("bedroom",-1.885,-1.45),center=bounds.getCenter(new THREE.Vector3());
           contact.zShift=THREE.MathUtils.clamp((bed[0]-center.x)*Math.sin(state.yaw)+(bed[1]-center.z)*Math.cos(state.yaw),-.55,.55);
           // Start at measured nonpenetrating support, let positive clearance settle under gravity.
           contact.settled=Math.max(0,contact.offset);contact.velocity=0;
           contact.mesh=body;contact.sampled=true;
         }
       }
       if(contact.sampled){const step=virtualSupportStep(contact.settled,contact.velocity,contact.offset,dt,1.69);contact.settled=step.y;contact.velocity=step.velocity;q.position.y=t.y+step.y;q.position.z=t.z+contact.zShift;}
     }else if(contact.sampled)q.position.y=t.y+contact.settled;
   }
   const actual=homeRoomAt(state.x,state.z);
   if(roomRef.current!==actual){roomRef.current=actual;setRoom(actual);onRoom(actual);}
   if(readingBook.current)readingBook.current.visible=m.phase==="reading"&&m.blend>.75;
   if(spoon.current&&!stop){
     const utensil=spoon.current,hand=g.getObjectByName("hand.R")??g.getObjectByName("handR");
     const handPosition=hand?.getWorldPosition(new THREE.Vector3()),utensilPosition=utensil.getWorldPosition(new THREE.Vector3());
     const grip=virtualGrip(.075,.45,3),contact=!!handPosition&&handPosition.distanceTo(utensilPosition)<.38;
     if(m.phase==="cooking"&&contact&&grip.stable&&utensil.parent){const local=utensil.parent.worldToLocal(handPosition!);utensil.position.y=THREE.MathUtils.clamp(local.y-.12,1.94,2.13);utensil.rotation.z=.18*Math.sin(m.time*4)*m.blend;spoonVelocity.current=0;}
     else{const step=virtualSupportStep(utensil.position.y,spoonVelocity.current,1.94,dt,1.69);utensil.position.y=step.y;spoonVelocity.current=step.velocity;utensil.rotation.z=THREE.MathUtils.lerp(utensil.rotation.z,0,Math.min(1,dt*6));}
   }
   if(steam.current)steam.current.children.forEach((p,i)=>{p.position.y=.04+((m.time*.48+i*.12)%.65);p.visible=domesticRef.current.heat&&m.phase==="cooking"&&m.blend>.5;});
   // Observe the same moving actor. The orbit camera follows rather than cutting through the floor.
   const homeHeight=2.87;
   const eye=homeHeight*WORLD_EYE_HEIGHT_RATIO-m.blend*(["resting","sleeping"].includes(m.phase)?1.48:["reading","watching","sitting","eating","working"].includes(m.phase)?.65:0);
   eyeHeight.current=eye;
   const viewpoint=()=>({zone:actual?HOME_ROOMS.indexOf(actual)+1:7,eye:{x:eyeCamera.position.x,y:eyeCamera.position.y,z:eyeCamera.position.z},yaw:yaw.current,pitch:pitch.current});
   if(!firstPerson){yaw.current=state.yaw;pitch.current=0;}
   else if(!view.current.first){yaw.current=state.yaw;pitch.current=0;}
   if(m.phase==="walking"&&!manualKeys.current.size)yaw.current=state.yaw;
   yaw.current=constrainEmbodiedYaw(yaw.current,state.yaw);
   const forward=homeHeight*EMBODIED_VISION.eyeForwardRatio;
   eyeCamera.position.set(state.x+Math.sin(state.yaw)*forward,floor+eye,state.z+Math.cos(state.yaw)*forward);
   resolveAvatarEye(g,state.yaw,homeHeight,eyeCamera.position);
   if(!firstPerson&&actual==="cinema"&&["watching","sitting"].includes(m.phase)){
    const [tx,tz]=local("cinema",-3.1,2.768),dx=tx-eyeCamera.position.x,dz=tz-eyeCamera.position.z;
    yaw.current=constrainEmbodiedYaw(Math.atan2(dx,dz),state.yaw);
    pitch.current=THREE.MathUtils.clamp(Math.atan2(floor+2.28-eyeCamera.position.y,Math.hypot(dx,dz)),EMBODIED_VISION.minPitch,EMBODIED_VISION.maxPitch);
   }
   eyeCamera.lookAt(eyeCamera.position.x+Math.sin(yaw.current)*Math.cos(pitch.current),eyeCamera.position.y+Math.sin(pitch.current),eyeCamera.position.z+Math.cos(yaw.current)*Math.cos(pitch.current));
   eyeCamera.updateMatrixWorld(true);
   const hints=()=>{if(!actual)return [];const fixtures:Record<HomeRoom,[string,number,number,number][]>={
       home:[["sofa",-1.78,1.3,-1.61],["dining table",2.75,1.23,.22],["window",-4.35,2.5,-3.1],["cup",-3.7,.74,.36],["plant",-4.4,.65,-2.1]],
       kitchen:[["refrigerator",-3.86,1.44,-2.50],["cooktop",1.55,1.71,-1.95],["sink",3.15,1.67,-2.12],["cabinet",.0,.83,-1.447]],
       office:[["desk",1.55,1.59,-2.15],["desk chair",1.55,.77,-.55],["keyboard",1.55,1.74,-1.83],["monitor",1.55,2.18,-2.30]],
       bedroom:[["bed",-1.885,.8,-1.45],["wardrobe",2.61,1.6,-2.32]],bathroom:[["sink",-2.25,1.45,-2.32],["shower",2.39,1.3,-2.03],["mirror",-2.25,2.32,-2.92]],cinema:[["sofa",-1.78,1.3,-1.61],["television frame",-3.1,2.28,2.768],["window",-2.6,2.5,-3.12],["popcorn tub",-3.15,.89,.12],["snack packet",-3.02,.71,.61],["cup",-3.7,.74,.36]]};
       return fixtures[actual].flatMap(([label,x,y,z])=>{const p=local(actual,x,z),v=new THREE.Vector3(p[0],floor+y,p[1]).project(eyeCamera);return Math.abs(v.x)<=1&&Math.abs(v.y)<=1&&v.z>=-1&&v.z<=1?[{u:(v.x+1)/2,v:(1-v.y)/2,label,source:"scene_geometry_candidate" as const}]:[];});};
   if(!stop&&!lying&&performance.now()-lastSurvey.current>=1000){
     lastSurvey.current=performance.now();const r=domesticRef.current;witness.current={capturedAtMs:Date.now(),room:actual,window:r.window,fridge:r.fridge,heat:r.heat,meal:r.meal,recipe:r.recipe,lights:r.lights,tv:r.tv,objects:hints().map(h=>h.label),...(actual==="cinema"&&r.tv&&mirror&&video&&movieFrame.current?.element===video&&movieFrame.current.src===video.currentSrc?{media:readPersonalCinemaMedia(video)}:{})};const visibleMedia=actual==="cinema"&&r.tv&&mirror&&video&&!video.paused&&movieFrame.current?.element===video&&movieFrame.current.src===video.currentSrc&&hints().some(h=>h.label==="television frame");
     const t=movieSurvey.current,now=performance.now(),refreshMedia=!!visibleMedia&&now-t.at>=30000&&(t.src!==video!.currentSrc||Math.abs(video!.currentTime-t.time)>=20);
     if(refreshMedia){t.src=video!.currentSrc;t.time=video!.currentTime;t.at=now;}
     onSurvey(viewpoint(),refreshMedia);
   }
   const screen=display||video;
   if(screen&&domesticRef.current.tv&&!stop&&performance.now()-lastMovie.current>=80){
      lastMovie.current=performance.now();
      try{const c=movieSurface.ctx,w=screen instanceof HTMLVideoElement?screen.videoWidth:screen.width,h=screen instanceof HTMLVideoElement?screen.videoHeight:screen.height;
      if(w>0&&h>0){const scale=Math.min(512/w,288/h);c.fillStyle="#11171b";c.fillRect(0,0,512,288);c.drawImage(screen,(512-w*scale)/2,(288-h*scale)/2,w*scale,h*scale);movieSurface.texture.needsUpdate=true;
      // Only local, verified video is eligible for existing observation/retention.
      if(screen===video&&video){movieTime.current=video.currentTime;movieFrame.current={element:video,src:video.currentSrc};}else movieFrame.current=null;}}
      catch{movieFrame.current=null;movieSurface.ctx.fillStyle="#11171b";movieSurface.ctx.fillRect(0,0,512,288);movieSurface.texture.needsUpdate=true;}
   }
   if(firstPerson){
    if(!view.current.first){yaw.current=state.yaw;pitch.current=0;if(camera instanceof THREE.PerspectiveCamera){savedCamera.current={near:camera.near,fov:camera.fov};camera.near=EMBODIED_VISION.near*homeHeight/WORLD_HUMAN_HEIGHT;camera.fov=EMBODIED_VISION.fov;camera.updateProjectionMatrix();}}
    camera.position.copy(eyeCamera.position);camera.quaternion.copy(eyeCamera.quaternion);
   }else if(controls){const dest=new THREE.Vector3(state.x,floor+1.55,state.z);if(!view.current.initialized||view.current.first){if(savedCamera.current&&camera instanceof THREE.PerspectiveCamera){camera.near=savedCamera.current.near;camera.fov=savedCamera.current.fov;camera.updateProjectionMatrix();savedCamera.current=null;}camera.position.copy(dest).add(new THREE.Vector3(actual==="cinema"?3.6:0,1.8,state.z>1.65?-5.8:5.8));controls.target.copy(dest);}else{const offset=dest.clone().sub(followOrigin.current);camera.position.add(offset);controls.target.add(offset);camera.position.y=Math.max(floor+.2,camera.position.y);}followOrigin.current.copy(dest);controls.update();}
   if(observerSeatRequest!==lastSeatRequest.current){
    lastSeatRequest.current=observerSeatRequest;
    if(!firstPerson&&controls&&actual==="cinema"&&["sitting","watching"].includes(m.phase)&&m.blend>.7){
      const seat=local("cinema",-.89,-1.36),tv=local("cinema",-3.1,2.768);
      camera.position.set(seat[0],floor+2.02,seat[1]);
      controls.target.set(tv[0],floor+2.28,tv[1]);camera.lookAt(controls.target);controls.update();
    }
   }
   view.current={first:firstPerson,initialized:true};
   const showSelf=actual==="office"&&!!call&&m.phase==="working"&&!stop;
   if(selfPreviewActive.current!==showSelf){selfPreviewActive.current=showSelf;onSelfPreview(showSelf);}
   if(showSelf&&performance.now()-lastSelf.current>450&&gl.getRenderTarget()===null){
     lastSelf.current=performance.now();const hidden:THREE.Object3D[]=[];
     const previousClipping=gl.localClippingEnabled;
     try{renderScene.traverse(o=>{if((o.name==="home-self-preview"||o.name==="home-private-screen")&&o.visible){o.visible=false;hidden.push(o);}});
       const [cx,cz]=local("office",1.55,-2.12);selfCamera.position.set(cx,floor+2.30,cz);selfCamera.lookAt(state.x,floor+eye-.20,state.z);
       gl.localClippingEnabled=false;gl.setRenderTarget(selfTarget);gl.render(renderScene,selfCamera);
       const canvas=selfPreviewCanvas.current,ctx=canvas?.getContext("2d");
       if(canvas&&ctx){gl.readRenderTargetPixels(selfTarget,0,0,320,180,selfPixels);const img=ctx.createImageData(320,180);for(let row=0;row<180;row++)img.data.set(selfPixels.subarray((179-row)*1280,(180-row)*1280),row*1280);ctx.putImageData(img,0,0);}
     
     }catch{onSelfPreview(false);selfPreviewActive.current=false;}finally{gl.setRenderTarget(null);gl.localClippingEnabled=previousClipping;hidden.forEach(o=>o.visible=true);}
   }
   if(scanRequest!==lastScan.current){lastScan.current=scanRequest;let capture:WorldVisionCapture|null=null;const hidden:THREE.Object3D[]=[];
    const oldTarget=gl.getRenderTarget(),oldViewport=gl.getViewport(new THREE.Vector4()),oldScissor=gl.getScissor(new THREE.Vector4()),oldScissorTest=gl.getScissorTest();
    try{if(stop||lying||gl.getContext().isContextLost()||oldTarget!==null)throw Error("Private or unavailable view");
      renderScene.traverse(o=>{const mediaAllowed=actual==="cinema"&&domesticRef.current.tv&&mirror&&!!video&&movieFrame.current?.element===video&&movieFrame.current.src===video.currentSrc&&hints().some(h=>h.label==="television frame");if((o.name==="home-private-screen"||o.name==="home-self-preview"||o.name==="home-cinema-media"&&!mediaAllowed)&&o.visible){o.visible=false;hidden.push(o);}});
      if(g.visible){g.visible=false;hidden.push(g);}
      scanTarget.viewport.set(0,0,480,270);scanTarget.scissorTest=false;gl.setRenderTarget(scanTarget);gl.clear();gl.render(renderScene,eyeCamera);
      gl.readRenderTargetPixels(scanTarget,0,0,480,270,scanPixels);
      const c=document.createElement("canvas");c.width=480;c.height=270;const ctx=c.getContext("2d");if(!ctx)throw Error("Capture unavailable");
      const img=ctx.createImageData(480,270);for(let row=0;row<270;row++)img.data.set(scanPixels.subarray((269-row)*1920,(270-row)*1920),row*1920);ctx.putImageData(img,0,0);
      const dataUrl=c.toDataURL("image/jpeg",.65);if(!dataUrl.startsWith("data:image/jpeg;base64,")||dataUrl.length>200000)throw Error("Invalid frame");
      capture={request:scanRequest,dataUrl,width:480,height:270,capturedAtMs:Date.now(),tick:0,surface:"home",sceneHints:hints(),viewpoint:viewpoint()};
    }catch{/* no physical sensor fallback */}finally{gl.setRenderTarget(oldTarget);gl.setViewport(oldViewport);gl.setScissor(oldScissor);gl.setScissorTest(oldScissorTest);hidden.forEach(o=>o.visible=true);}onScan(scanRequest,capture);
   }
 },-1);
 return <><color attach="background" args={["#b8c3cc"]}/>
 <group position={[0,floor-.07,0]}><mesh receiveShadow><boxGeometry args={[37,.13,3.35]}/><meshStandardMaterial color="#a78b6c"/></mesh></group>
 {HOME_ROOMS.map(r=>{const [x,z]=HOME_CENTERS[r];return <group key={r} position={[x,0,z]} rotation={[0,z<0?0:Math.PI,0]}><PersonalRoom scene={r} floor={floor} active={room===r} firstPerson={firstPerson} videoTexture={movieTexture} screenTexture={callTexture??chatTexture.t} selfTexture={room==="office"&&call&&phase.current==="working"?selfTarget.texture:null} steam={steam} spoon={spoon} domestic={domestic}/></group>;})}
 <group position={[HOME_FRONT[0],floor,0]} rotation={[0,Math.PI/2,0]}><mesh position={[0,1.4,0]}><boxGeometry args={[2.5,2.8,.12]}/><meshStandardMaterial color="#624732"/></mesh><mesh position={[1,1.4,-.10]}><sphereGeometry args={[.07,12,8]}/><meshStandardMaterial color="#d8b974"/></mesh><Html position={[0,3.2,0]} center style={{pointerEvents:"none",whiteSpace:"nowrap",color:"white",background:"#263e48",padding:"3px"}}>FRONT DOOR · WORLD MATRIX</Html></group>
 <group ref={actor} position={[position.current.x,0,position.current.z]}><group ref={avatarVisual}><EmbodiedAvatar active={firstPerson} clipHeight={()=>eyeCamera.position.y-.30-(avatarVisual.current?.position.y??0)}>{children}</EmbodiedAvatar><group ref={readingBook} visible={false} position={[0,1.10,.55]} rotation={[-.47,0,0]}><mesh><boxGeometry args={[.50,.06,.34]}/><meshStandardMaterial color="#274950"/></mesh><mesh name="home-private-screen" position={[0,.035,0]} rotation={[-Math.PI/2,0,Math.PI]}><planeGeometry args={[.46,.30]}/><meshBasicMaterial map={callTexture??chatTexture.t} toneMapped={false}/></mesh></group></group></group>
 </>;
}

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
  personalMotion,personalPhase,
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
  personalMotion?: React.MutableRefObject<PersonalMotionState>;
  personalPhase?:PersonalObserved;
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
        bones[obj.name.toLowerCase().replace(/[._-]/g,"")] = obj;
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
  const studioEnabled = (selfStudio?.enabled === true || !!appearance?.hair || !!appearance?.skin) && !localAtlasUrl && !texturePreview && !(selfStudio?.personal&&(isNanoStyle(selfStudio.personal.outfit)||selfStudio.personal.catalogue));
  const studioContext = selfStudio?.context;
  const studioRequest = selfStudio?.request ?? -1;
  const studioPreference = selfStudio?.preference ?? 0;
  useEffect(()=>{
    if(!selfStudio||!/(?:\/high\/SarahMemory_AvatarBootstrap\.glb)(?:[?#]|$)/i.test(url)||!selfMaterials.bodyMesh||selfMaterials.bodyMesh.geometry.attributes.position.count!==148419||selfMaterials.bodyMesh.skeleton.bones.length!==68||!prepared.scene.getObjectByName("headfront"))return;
    return registerSelfPortraitReader(()=>{
      if(!groupRef.current||gl.getContext().isContextLost()||gl.xr.isPresenting||gl.getRenderTarget()!==null)return null;
      const resolution=768,target=new THREE.WebGLRenderTarget(resolution,resolution,{depthBuffer:true});
      const oldViewport=gl.getViewport(new THREE.Vector4()),oldScissor=gl.getScissor(new THREE.Vector4()),oldScissorTest=gl.getScissorTest(),clip=gl.localClippingEnabled;
      try{
        const clone=SkeletonUtils.clone(prepared.scene);clone.position.set(0,0,0);clone.rotation.set(0,0,0);clone.scale.set(1,1,1);
        const scene=new THREE.Scene();scene.background=new THREE.Color("#26353e");scene.add(clone,new THREE.AmbientLight(0xffffff,2.5));const light=new THREE.DirectionalLight(0xffffff,2);light.position.set(2,4,4);scene.add(light);
        // Evaluate a neutral authored pose on the isolated clone, not the live body.
        const neutral=prepared.clipsByName.get("r32_breathe");
        if(neutral){const mixer=new THREE.AnimationMixer(clone);mixer.clipAction(neutral).play();mixer.update(0);}
        scene.updateMatrixWorld(true);clone.traverse(o=>{if(o instanceof THREE.SkinnedMesh)o.skeleton.update();});
        const bounds=new THREE.Box3().setFromObject(clone,true),center=bounds.getCenter(new THREE.Vector3()),size=bounds.getSize(new THREE.Vector3());if(size.y<.2||size.y>4)return null;
        const half=Math.max(size.y*.62,size.x*.62),cam=new THREE.OrthographicCamera(-half,half,half,-half,.02,20);
        cam.position.set(center.x,center.y,center.z+Math.max(size.y,1)*3);cam.lookAt(center);cam.updateMatrixWorld(true);
        gl.localClippingEnabled=false;target.viewport.set(0,0,resolution,resolution);target.scissorTest=false;gl.setRenderTarget(target);gl.clear();gl.render(scene,cam);
        const data=new Uint8Array(resolution*resolution*4);gl.readRenderTargetPixels(target,0,0,resolution,resolution,data);
        // Reject empty, clipped or leg-only reference frames before using diffusion.
        let minX=resolution,minY=resolution,maxX=-1,maxY=-1,count=0;
        for(let y=0;y<resolution;y++)for(let x=0;x<resolution;x++){const i=(y*resolution+x)*4;
          if(Math.abs(data[i]-data[0])+Math.abs(data[i+1]-data[1])+Math.abs(data[i+2]-data[2])>45){minX=Math.min(minX,x);minY=Math.min(minY,y);maxX=Math.max(maxX,x);maxY=Math.max(maxY,y);count++;}}
        if(count<resolution*resolution*.025||minX<8||minY<8||maxX>resolution-9||maxY>resolution-9||maxY-minY<resolution*.56)return null;
        const c=document.createElement("canvas");c.width=resolution;c.height=resolution;const ctx=c.getContext("2d");if(!ctx)return null;const img=ctx.createImageData(resolution,resolution);
        const stride=resolution*4;for(let row=0;row<resolution;row++)img.data.set(data.subarray((resolution-1-row)*stride,(resolution-row)*stride),row*stride);ctx.putImageData(img,0,0);
        const uri=c.toDataURL("image/png"),bytes=atob(uri.split(",")[1]);if(bytes.length>4_000_000)return null;return new File([Uint8Array.from(bytes,x=>x.charCodeAt(0))],"Sarah-avatar-self-reference.png",{type:"image/png"});
      }catch{return null;}finally{gl.setRenderTarget(null);gl.setViewport(oldViewport);gl.setScissor(oldScissor);gl.setScissorTest(oldScissorTest);gl.localClippingEnabled=clip;target.dispose();}
    });
  },[selfStudio,prepared,gl,url]);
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
    if (!studioEnabled || !studioContext) {studioReport({status:selfStudio?.personal?.catalogue?"Approved catalogue preview controls the garment atlas.":selfStudio?.personal&&isNanoStyle(selfStudio.personal.outfit)?"Personal nano-material preview controls the garment atlas.":"Automatic wardrobe paused; authored texture restored.",body,reportedHair:appearance?.hair?undefined:"#632740"});return;}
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
          studioReport({status:manualAppearance?'Saved user appearance applied to the active 3D avatar.':'Original hair and skin restored.',body,reportedHair:appearance?.hair??"#632740"});
          if(appearanceOnly){lastReview.current={time:performance.now(),context:studioKey,request:studioRequest,preference:studioPreference};return;}
        }
        const clone=SkeletonUtils.clone(prepared.scene) as THREE.Group;clone.position.set(0,0,0);clone.rotation.set(0,0,0);clone.scale.set(1,1,1);
        const layers:THREE.Object3D[]=[];clone.traverse(o=>{if(o.name.startsWith("Sarah_Personal_"))layers.push(o);});layers.forEach(o=>o.removeFromParent());
        clone.traverse(obj=>{const m=obj as THREE.Mesh;if(!m.isMesh)return;const mat=new THREE.MeshBasicMaterial({map:original,side:THREE.DoubleSide,toneMapped:false});inspectionMaterials.push(mat);m.material=mat;m.castShadow=false;m.receiveShadow=false;m.frustumCulled=false;});
        scene.add(clone);scene.updateMatrixWorld(true);
        const box=new THREE.Box3().setFromObject(clone,true);const center=box.getCenter(new THREE.Vector3()), extent=box.getSize(new THREE.Vector3());
        if(!Number.isFinite(extent.y)||extent.y<.2||extent.y>4)throw Error("Body bounds invalid");
        const half=Math.max(extent.y*.58,extent.x*.90);const camera=new THREE.OrthographicCamera(-half*2/3,half*2/3,half,-half,.01,20);
        const frame=(angle:number, map:THREE.Texture)=>{
          for(const mat of inspectionMaterials){mat.map=map;mat.needsUpdate=true;}
          camera.position.set(center.x+Math.sin(angle)*4,center.y,center.z+Math.cos(angle)*4);camera.lookAt(center);camera.updateProjectionMatrix();
          const previous=gl.getRenderTarget(),viewport=gl.getViewport(new THREE.Vector4()),scissor=gl.getScissor(new THREE.Vector4()),scissorTest=gl.getScissorTest();
          try{gl.shadowMap.enabled=false;target.viewport.set(0,0,256,384);target.scissorTest=false;gl.setRenderTarget(target);gl.clear();gl.render(scene,camera);const out=new Uint8Array(256*384*4);gl.readRenderTargetPixels(target,0,0,256,384,out);return out;}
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
        studioReport({reportedHair:!appearance?.hair||appliedAppearance.current===appearanceKey?(appearance?.hair??"#632740"):undefined,reportedGarment:winner&&!appearanceOnly?"#"+winner.recipe.rgb.map(v=>Math.round(v).toString(16).padStart(2,"0")).join(""):undefined,atlasUrl:generatedDownload.current,learnedPreference,status:winner?(manualAppearance?"User appearance applied with conservative atlas masks.":manual?"User garment and line glow applied.":"Contextual wardrobe self-review passed."):manualAppearance&&appliedAppearance.current===appearanceKey?"User appearance applied; no automatic textile passed review.":"No design passed both self-view checks; current clothing preserved.",body,image,design:winner?.id,recipe:appearanceOnly?undefined:winner?.recipe,reason:winner?`Selected ${studioContext} textile after evaluating front and back renders. Original UVs and mesh remain unchanged; appearance changes are local presentation only.`:"Candidate appearance changes did not meet bounded visual criteria.",candidates});
      } catch (error) {if(!cancelled)studioReport({status:`${manualAppearance&&appliedAppearance.current===appearanceKey?"User appearance applied; optional self-review unavailable":"Self-review unavailable"}: ${error instanceof Error?error.message:"unknown error"}`,body});}
      finally {for(const t of created)t.dispose();for(const m of inspectionMaterials)m.dispose();target.dispose();}
    };
    timer=window.setTimeout(()=>void run(),delay);
    return()=>{cancelled=true;if(timer!==undefined)window.clearTimeout(timer);};
  },[prepared,selfMaterials,gl,gltf.parser,studioEnabled,studioContext,studioRequest,studioPreference,studioReport,localAtlasUrl,restoreStyle,studioProfile,studioSaved,studioKey,appearanceKey,selfStudio?.enabled]);

  const personal=selfStudio?.personal,reportPersonal=selfStudio?.onPersonalInspection;
  const soleIndices=useMemo(()=>{const p=selfMaterials.bodyMesh?.geometry.attributes.position;if(!p)return [];const ids:number[]=[];for(let i=0;i<p.count;i+=3)if(p.getY(i)<.035)ids.push(i);return ids.filter((_,i)=>i%Math.max(1,Math.ceil(ids.length/96))===0);},[selfMaterials]);
  useEffect(()=>{
    if(!personal||!reportPersonal||localAtlasUrl)return;
    const body=selfMaterials.bodyMesh,marker=selfMaterials.marker;
    const report=(status:string,ready:boolean,dimensions?:ReturnType<typeof measurePersonalBody>)=>reportPersonal({outfit:personal.outfit,glasses:personal.glasses,shoes:personal.shoes,status,ready,dimensions,catalogue:ready?personal.catalogue:undefined,hairstyle:ready?personal.hairstyle:undefined,accessories:ready?personal.accessories:undefined});
    if(!body?.parent||!/\/high\/SarahMemory_AvatarBootstrap\.glb(?:[?#]|$)/i.test(url)||marker?.schema!=="SarahMemory.avatar.body.v1"||marker.sourceSha256!=="bfa25561ba79bb10d809bf8b7952833d520bca70747ef37f5a873a64e7466f18"||marker.maskTexture!==3||marker.atlasWidth!==2048||marker.atlasHeight!==2048||body.skeleton.bones.length!==68){
      report("Select the installed high-detail Sarah body for fitted garment previews.",false);return;
    }
    let active=true;const parts:THREE.SkinnedMesh[]=[];
    let nanoTexture:THREE.CanvasTexture|undefined;let hairGeometry:THREE.BufferGeometry|undefined;const originalGeometry=body.geometry;
    const previous=new Map<THREE.MeshStandardMaterial,{map:THREE.Texture|null;normal:THREE.Texture|null;rough:THREE.Texture|null;metal:THREE.Texture|null;emission:THREE.Texture|null;color:THREE.Color;roughness:number;metalness:number;intensity:number}>();
    const clear=()=>{if(hairGeometry){body.geometry=originalGeometry;hairGeometry.dispose();hairGeometry=undefined;}for(const [mat,old] of previous){mat.map=old.map;mat.normalMap=old.normal;mat.roughnessMap=old.rough;mat.metalnessMap=old.metal;mat.emissiveMap=old.emission;mat.emissive?.copy(old.color);mat.roughness=old.roughness;mat.metalness=old.metalness;mat.emissiveIntensity=old.intensity;mat.needsUpdate=true;}previous.clear();nanoTexture?.dispose();nanoTexture=undefined;for(const part of parts.splice(0)){part.removeFromParent();part.geometry.dispose();(part.material as THREE.Material).dispose();}};
    const run=async()=>{try{
      const dimensions=measurePersonalBody(body.geometry.attributes.position);
      const look=getLook(personal.catalogue);
      const read=(tex:THREE.Texture)=>{const image=tex.image as CanvasImageSource&{width:number;height:number};if(image.width!==2048||image.height!==2048)throw Error("Texture dimensions mismatch");const c=document.createElement("canvas");c.width=2048;c.height=2048;const ctx=c.getContext("2d",{willReadFrequently:true});if(!ctx)throw Error("Atlas unavailable");ctx.drawImage(image,0,0);return ctx.getImageData(0,0,2048,2048).data;};
      if(look||isNanoStyle(personal.outfit)){
        const mask=await gltf.parser.getDependency("texture",3) as THREE.Texture;if(!active)return;
        const original=[...selfMaterials.maps.values()][0];if(!original||!mask)throw Error("Nano material atlas missing");
        const garmentColor=selfStudio?.savedRecipe?"#"+selfStudio.savedRecipe.rgb.map(v=>Math.round(THREE.MathUtils.clamp(v,0,255)).toString(16).padStart(2,"0")).join(""):undefined;
        const base=read(original),mapped=read(mask),colored=look?catalogueWardrobePixels(base,mapped,look,selfStudio?.appearance??{}):nanoSuitPixels(base,mapped,personal.outfit as Parameters<typeof nanoSuitPixels>[2],selfStudio?.appearance??{},garmentColor);
        const pixels=makeAvatarAppearancePixels(base,mapped,colored,selfStudio?.appearance??{}).pixels;
        const c=document.createElement("canvas");c.width=2048;c.height=2048;c.getContext("2d")!.putImageData(new ImageData(new Uint8ClampedArray(pixels),2048,2048),0,0);
        nanoTexture=new THREE.CanvasTexture(c);nanoTexture.colorSpace=original.colorSpace;nanoTexture.flipY=original.flipY;nanoTexture.wrapS=original.wrapS;nanoTexture.wrapT=original.wrapT;
        for(const [mat] of selfMaterials.maps){previous.set(mat,{map:mat.map,normal:mat.normalMap,rough:mat.roughnessMap,metal:mat.metalnessMap,emission:mat.emissiveMap,color:mat.emissive?.clone()??new THREE.Color(0),roughness:mat.roughness,metalness:mat.metalness,intensity:mat.emissiveIntensity});mat.map=nanoTexture;mat.normalMap=null;mat.roughnessMap=null;mat.metalnessMap=null;mat.emissiveMap=null;mat.emissive?.set("#000000");mat.emissiveIntensity=0;mat.roughness=.84;mat.metalness=0;mat.needsUpdate=true;}
        if(look?.hem){const skirt=personalSkin(body,personalSkirtGeometry(body,"dress",look),"#ffffff","catalogue-skirt");(skirt.material as THREE.MeshStandardMaterial).vertexColors=true;parts.push(skirt);}
        if(look&&(["coat","jumpsuit"].includes(look.cut)||look.cut==="trousers"&&!["look-14","look-21","look-22","look-39"].includes(look.id)||["look-06","look-10","look-18"].includes(look.id))){parts.push(personalSkin(body,personalUpperGeometry(body,mapped,"business",mask.flipY,true),look.primary,"catalogue-upper"));}
      }else if(personal.outfit!=="default"){
        const color=personal.outfit==="dress"?"#854c79":personal.outfit==="business"?"#23384f":"#3d9794";
        if(personal.outfit==="dress"||personal.outfit==="business"){
          const mask=await gltf.parser.getDependency("texture",3) as THREE.Texture;
          if(!active)return;
          const image=mask.image as CanvasImageSource & {width:number;height:number};
          if(image.width!==2048||image.height!==2048)throw Error("Mask size mismatch");
          const canvas=document.createElement("canvas");canvas.width=2048;canvas.height=2048;
          const ctx=canvas.getContext("2d",{willReadFrequently:true});if(!ctx)throw Error("Garment mask unavailable");
          ctx.drawImage(image,0,0);parts.push(personalSkin(body,personalUpperGeometry(body,ctx.getImageData(0,0,2048,2048).data,personal.outfit,mask.flipY),color,"upper"));
        }
        if(personal.outfit!=="business")parts.push(personalSkin(body,personalSkirtGeometry(body,personal.outfit),color,"skirt"));
      }
      if(personal.hairstyle&&getHair(personal.hairstyle)){
        const mask=await gltf.parser.getDependency("texture",3) as THREE.Texture;if(!active)return;
        const original=[...selfMaterials.maps.values()][0];if(!original)throw Error("Hair source atlas unavailable");
        hairGeometry=catalogueHairGeometry(body,read(original),read(mask),personal.hairstyle,original.flipY);body.geometry=hairGeometry;
      }
      catalogueAccessories(body,personal.accessories??[],parts);
      if(personal.glasses&&!personal.accessories?.includes("accessory-13"))personalEyewear(body).forEach((g,i)=>parts.push(personalSkin(body,g,"#322b30","glasses"+i)));
      if(personal.shoes==="contrast"){const shoes=personalSkin(body,personalFootwear(body),"#ffffff","footwear");(shoes.material as THREE.MeshStandardMaterial).vertexColors=true;parts.push(shoes);}
      if(active)report(look||personal.hairstyle||personal.accessories?.length?"Approved reference-based 3D preview applied; live motion fit not independently verified.":isNanoStyle(personal.outfit)?"Reversible opaque nano-material preview applied; baked geometry retained.":personal.outfit==="default"&&!personal.glasses&&personal.shoes!=="contrast"?"Original installed body measured.":"Removable fitted preview attached; original suit retained underneath. Animation fit not independently verified.",true,dimensions);
    }catch(e){clear();if(active)report("Personal preview unavailable: "+(e instanceof Error?e.message:"fit check failed"),false);}};
    void run();return()=>{active=false;clear();};
  },[prepared,selfMaterials,gltf.parser,url,worldHeight,localAtlasUrl,personal?.outfit,personal?.catalogue,personal?.hairstyle,JSON.stringify(personal?.accessories??[]),personal?.glasses,personal?.shoes,reportPersonal,selfStudio?.appearance,selfStudio?.savedRecipe]);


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
  const waveClip=selfStudio?.gestureRequest&&personalPhase!=="walking"&&personalPhase!=="sleeping"&&personalPhase!=="paused"&&pose!=="walk"&&gesture!=="walk"&&embodiment?.motion?.context!=="paused"&&!riding&&!document.hidden&&!window.matchMedia("(prefers-reduced-motion: reduce)").matches
    ?clipNames.find(n=>n==="Wave_One_Hand")??clipNames.find(n=>n==="Big_Wave_Hello"):undefined;
  const selectedClip = waveClip || (personalMotion&&personalPhase==="walking"?clipNames.find(n=>n==="Walking"):undefined) || rideClip || manualMotion || (personalMotion?clipNames.find(n=>n==="R32_Breathe"):undefined) || hintedClip || selectAvatarClip(clipNames, coreBase ? {} : {pose, gesture, speaking, listening, thinking, expression, currentAction});
  const activeAction = useRef<THREE.AnimationAction | null>(null);
  const [activeClipName, setActiveClipName] = useState("");
  const hintedPlanId=!waveClip&&!manualMotion&&hintedClip?embodiment?.motion?.id:undefined;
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
      if(waveClip&&selfStudio?.gestureRequest)selfStudio.onGestureComplete?.(selfStudio.gestureRequest);
      const idle = selectAvatarClip((gltf.animations || []).map(c => c.name), {});
      const next = idle && prepared.clipsByName.get(idle.toLowerCase());
      if (next && next !== clip) play(next, false);
      else if (next && manualMotion) play(next, false);
    };
    mixer.addEventListener("finished", finished);
    return () => { mixer.removeEventListener("finished", finished); };
  }, [prepared, selectedClip, gltf.animations, hintedPlanId, waveClip?undefined:manualMotion, rideClip, waveClip?undefined:selfStudio?.motionRequest,waveClip,selfStudio?.gestureRequest]);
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
  useLayoutEffect(()=>{portraitManual.current=false;},[url,worldHeight,Boolean(personalMotion)]);
  useEffect(()=>{if(worldHeight||!portraitControls)return;const mark=()=>{portraitManual.current=true;};portraitControls.addEventListener("start",mark);return()=>portraitControls.removeEventListener("start",mark);},[portraitControls,worldHeight]);
  useLayoutEffect(()=>{
    if(worldHeight||portraitManual.current||!(portraitCamera instanceof THREE.PerspectiveCamera)||!portraitControls||!portraitSize.width||!portraitSize.height)return;
    const frame=avatarPortraitFrame(fit.height*fit.scale,fit.width*fit.scale,fit.depth*fit.scale,avatarOffsetY,portraitSize.width/portraitSize.height,portraitCamera.fov);
    if(personalMotion)return;/* home camera owns follow */
    portraitCamera.position.set(0,frame.target,frame.distance);portraitControls.target.set(0,frame.target,0);portraitCamera.lookAt(portraitControls.target);portraitCamera.updateProjectionMatrix();portraitControls.update();portraitControls.saveState?.();
  },[url,worldHeight,portraitCamera,portraitControls,portraitSize.width,portraitSize.height,fit,avatarOffsetY,personalMotion]);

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
      const found = prepared.bones[name] || prepared.bones[name.toLowerCase()] || prepared.bones[name.toLowerCase().replace(/[._-]/g,"")];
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
    const dance=(!live?.motion||live.motion.context==="idle"||live.motion.context==="rest")&&mediaDance&&mediaState.mediaMusicPlaying&&!mediaState.isTyping&&!speaking&&!listening&&!thinking&&!riding&&(pose==="stand"||pose==="idle")&&gesture==="none"&&!waveClip&&!manualMotion&&!rideClip&&!document.hidden&&!reducedMusicMotion.current;
    const rhythm=getMediaMusicRhythm();
    const bpm=rhythm&&rhythm.bpm>=50&&rhythm.bpm<=200&&performance.now()-rhythm.beatAt<5000?rhythm.bpm:0;
    const phase=bpm&&rhythm?.beatAt ? (performance.now()-rhythm.beatAt)/1000*bpm/60*Math.PI*2 : t*2.4;
    const danceStrength=dance?(bpm?Math.min(1,.35+(rhythm?.energy||0)):0.45):0;
    const danceOffsets = () => {
      if(!danceStrength||personalMotion)return;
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
    setMorphAny(["Blink_L", "blinkLeft", "Blink.Left"], ["sleeping","resting"].includes(personalMotion?.current.phase??"")?1:blinkLeft);
    setMorphAny(["Blink_R", "blinkRight", "Blink.Right"], ["sleeping","resting"].includes(personalMotion?.current.phase??"")?1:blinkRight);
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
      const pm=personalMotion?.current, group=groupRef.current;
      if(pm&&group){
        // Presentation-only pose correction, reapplied after the authored mixer.
        // Direction targets are in avatar space and transformed into each parent frame.
        const blend=pm.blend, seated=["sitting","reading","watching","eating","working"].includes(pm.phase);
        if(blend>0&&seated)group.position.y=avatarOffsetY-.30*blend;
        group.updateWorldMatrix(true,true);
        const aim=(name:string,end:string,dir:THREE.Vector3)=>{
          const j=bone(name),tip=bone(end);if(!j?.parent||!tip)return;
          group.updateWorldMatrix(true,true);
          const from=tip.getWorldPosition(new THREE.Vector3()).sub(j.getWorldPosition(new THREE.Vector3())).normalize();
          const parentQ=j.parent.getWorldQuaternion(new THREE.Quaternion());
          const to=dir.clone().applyQuaternion(group.getWorldQuaternion(new THREE.Quaternion())).normalize();
          const rot=new THREE.Quaternion().setFromUnitVectors(from,to);
          if(!additive.has(j))additive.set(j,j.quaternion.clone());
          const local=parentQ.clone().invert().multiply(rot).multiply(parentQ);
          j.quaternion.premultiply(new THREE.Quaternion().slerp(local,blend)).normalize();
        };
        if(blend>.001&&["sleeping","resting"].includes(pm.phase)){for(const side of ["L","R"]){const x=side==="L"?1:-1;aim("upper_arm"+side,"forearm"+side,new THREE.Vector3(x*.12,-1,.05));aim("forearm"+side,"hand"+side,new THREE.Vector3(x*.07,-1,.08));aim("thigh"+side,"shin"+side,new THREE.Vector3(x*.08,-1,0));aim("shin"+side,"foot"+side,new THREE.Vector3(0,-1,0));}}else if(blend>.001&&seated){for(const side of ["L","R"]){const x=side==="L"?1:-1;
          const watching=pm.phase==="watching",shift=watching?Math.sin(pm.time*.13)*.09:0;
          aim("thigh"+side,"shin"+side,new THREE.Vector3(x*.13+shift,-.12,1));
          aim("shin"+side,"foot"+side,new THREE.Vector3(0,-1,.05));
          if(!waveClip){const relax=watching?.5+.5*Math.sin(pm.time*.19+ (side==="R"?1.5:0)):0;
          aim("upper_arm"+side,"forearm"+side,new THREE.Vector3(x*(.24+.15*relax),-1,.36-.20*relax));
          aim("forearm"+side,"hand"+side,new THREE.Vector3(-x*.12,-.2-.64*relax,1-.57*relax));}}
        }else if(!waveClip&&blend>.001&&(["cooking","working","refrigerator","closing_refrigerator","checking_stove","opening_window","closing_window","adjusting_lighting","arranging_plants","gathering_ingredients"].includes(pm.phase))){
          for(const side of ["L","R"]){const x=side==="L"?1:-1,stir=pm.phase==="cooking"&&side==="R"?Math.sin(pm.time*4)*.20:0;
            aim("upper_arm"+side,"forearm"+side,new THREE.Vector3(x*.10,-1,.6));
            aim("forearm"+side,"hand"+side,new THREE.Vector3(-x*.32+stir,-.15,1));}
        }
        const grip=pm.phase==="cooking"?Math.min(.65,virtualGrip(.075,.45,3).force/3):pm.phase==="working"?.18:pm.phase==="reading"?.35:["cooking","opening_window","closing_window","refrigerator","closing_refrigerator","gathering_ingredients","eating"].includes(pm.phase)?.48:0;
        if(!waveClip&&grip>0&&blend>.01)for(const side of ["L","R"])for(const finger of ["f_index","f_middle","f_ring","f_pinky","thumb"])for(const segment of ["01","02","03"]){
          const joint=bone(finger+"."+segment+"."+side);if(!joint)continue;
          if(!additive.has(joint))additive.set(joint,joint.quaternion.clone());
          const typing=pm.phase==="working"?.45+.55*Math.abs(Math.sin(pm.time*7+Number(segment)*.7+(side==="L"?0:1))):1;
          joint.quaternion.multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1,0,0),grip*blend*typing*(side==="L"?1:-1))).normalize();
        }
        if(seated&&blend>.01){group.updateWorldMatrix(true,true);const hip=bone("thighL");if(hip){const y=hip.getWorldPosition(new THREE.Vector3()).y;group.position.y+=THREE.MathUtils.clamp(avatarOffsetY+1.04-y,-.9,.5)*blend;}}
        return;
      }
      const motion = live?.motion;
      if (!rideClip && !manualMotion && !waveClip && motion && pose === "stand" && gesture === "none" && motion.context !== "paused") {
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
      <group ref={groupRef} name={selfStudio?"sarah-primary-avatar":undefined} position={[0, avatarOffsetY, 0]} scale={selfStudio&&selfMaterials.marker?.schema==="SarahMemory.avatar.body.v1"&&selfMaterials.bodyMesh?.geometry.attributes.position.count===148419&&selfMaterials.bodyMesh.skeleton.bones.length===68?[fit.scale*(selfStudio.appearance?.figureWidth??1),fit.scale,fit.scale*(selfStudio.appearance?.figureDepth??1)]:fit.scale}>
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
function ViewportOrbitControls({world=false,mesh,pan,focusRequest,focusPoint}:{world?:boolean;mesh:boolean;pan:boolean;focusRequest?:number;focusPoint?:()=>{target:THREE.Vector3;yaw:number}}) {
  const gl=useThree(state=>state.gl),camera=useThree(state=>state.camera),invalidate=useThree(state=>state.invalidate);
  const controls=useThree(state=>state.controls) as unknown as ViewportZoomControls|null;
  const target=useMemo<[number,number,number]|undefined>(()=>world?[0,0,0]:mesh?undefined:[0,-.22,0],[world,mesh]);
  const lastFocus=useRef(0);
  useEffect(()=>{if(!controls||!focusRequest||focusRequest===lastFocus.current||!focusPoint)return;
    lastFocus.current=focusRequest;const p=focusPoint();controls.dispatchEvent({type:"start"});controls.target.copy(p.target);
    camera.position.copy(p.target).add(new THREE.Vector3(Math.sin(p.yaw)*1.7,.10,Math.cos(p.yaw)*1.7));controls.update();controls.dispatchEvent({type:"end"});invalidate();
  },[focusRequest,controls,camera,invalidate,focusPoint]);
  useLayoutEffect(()=>{
    if(!controls)return;
    return bindViewportWheel(gl.domElement,camera,controls,invalidate);
  },[gl,camera,controls,invalidate]);
  return <OrbitControls
    makeDefault
    domElement={gl.domElement}
    enablePan={pan}
    enableZoom={true}
    minDistance={world?2:mesh?.30:2.45}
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
    <button type="button" className="min-h-11 shrink-0 rounded border border-cyan-500/50 px-2 disabled:opacity-50" disabled={busy||!localScan} onClick={onScan}>{busy?"Scanning…":"Scan now"}</button>
    <button type="button" className="min-h-11 shrink-0 rounded border border-cyan-500/50 px-2" aria-expanded={showSystem} onClick={()=>setShowSystem(v=>!v)}>World telemetry</button>
   </div>
   {localScan&&<p className="mt-1 text-cyan-100/65">Automatic local SOBJE survey of new viewpoints; manual scanning remains available.</p>}
   {showSystem&&<div className="grid grid-cols-2 gap-x-3 gap-y-1 pt-1">
    {metric("Census / scene",`${obs?.citizens??"—"} / ${obs?.observed??"—"}`)}{metric("Travel / wait",`${obs?.traveling??"—"} / ${obs?.waiting??"—"}`)}
    {metric("Food / ore",`${obs?.ecosystem?.food??"—"} / ${obs?.ecosystem?.ore??"—"}`)}{metric("World status",obs?(obs.worldPaused?"Paused":"Scene active"):"Not observed")}
    {metric("Owned civilian cars",stats?.embodiment?.cars??"—")}{metric("Live goal",stats?.primaryGoal??"Not observed")}{metric("Weather",obs?.weather??"Not observed")}
    <div className="col-span-2 space-y-1 border-t border-cyan-500/30 pt-1">
     {env&&<><p>District {WORLD_ZONES[env.zone-1]?.name} · food {env.food} · unmet rations {env.shortages}</p>
      <p>Road traffic: {env.traffic.moving}/{env.traffic.drivers} moving · {env.traffic.longWait} prolonged waits · {env.traffic.reroutes} detours</p>
      <p>Leviathan: zone {env.patrol.zone} → {env.patrol.target||"next"} · {env.patrol.visited.length}/49 reached · {env.patrol.rounds} circuits</p></>}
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
     {scan.result.targets.length?scan.result.targets.map(t=>{const hints=scan.result!.method==="pixel_regions"?sceneHintsForRegion(t.bbox,scan.capture?.sceneHints??[]):[];return <p key={t.id}>{t.id} · {t.label} · {t.color}{t.confidence!==null?` · ${Math.round(t.confidence*100)}%`:""}{hints.length>0&&<span className="block text-cyan-200">Scene geometry candidates: {hints.join(", ")}</span>}</p>}):<p>No qualifying regions found in this frame.</p>}
     {Boolean(scan.capture.sceneHints?.length)&&<p className="text-cyan-100/65">Geometry candidates come from the captured virtual viewpoint and approximate scene bounds, not pixel-model recognition. Unmatched regions remain unclassified.</p>}
     <p className="break-all text-cyan-100/60">Ledger {scan.result.audit_id} · no learning or physical authority.</p>
    </>}
   </section>}
  </aside>}
 </div>;
}

export function Avatar3D({ speaking = false, listening = false, expression = "neutral", spec, selfStudio, clientGraphics, onGraphicsLost, onUse2D, onHomeExit, onHomeEnter }: Avatar3DProps) {
  const { avatarSpeaking, speechCues, speechStartTime, avatarPose, setAvatarPose, triggerWave } = useSarahStore();
  const [worldResolution,setWorldResolution]=useState<WorldResolutionMode>(()=>clientGraphics?.resolution??"quality");
  const [worldAdaptive,setWorldAdaptive]=useState(true);
  const [worldProfiling,setWorldProfiling]=useState(false);
  const [worldMetrics,setWorldMetrics]=useState<FrameMetrics|null>(null);
  const [worldRiding,setWorldRiding]=useState(false);
  const [worldMenu,setWorldMenu]=useState(false),[worldLabels,setWorldLabels]=useState(false);
  const [worldTransferTarget,setWorldTransferTarget]=useState("");
  const [randomTronDrills,setRandomTronDrills]=useState(false);
  const [worldTab,setWorldTab]=useState<"controls"|"travel"|"graphics"|"population"|"stats"|"economy"|"utilities"|"learning"|"social"|"computer"|"audio"|"quests"|"government"|"architecture"|"retirement"|"inspect"|"help"|"conversation">("controls");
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
  const surveyTracker=useRef(new WorldSurveyTracker()),homeSurveyTracker=useRef(new WorldSurveyTracker()),surveyPending=useRef<string|null>(null),surveySurface=useRef<"home"|"world">("world");
  const cancelVisionScan=useCallback(()=>{
    if(surveyPending.current){(surveySurface.current==="home"?homeSurveyTracker:surveyTracker).current.finish(surveyPending.current,false);surveyPending.current=null;}
    worldObservationChannel.clearVisionReceipt();visionPending.current=0;visionAbort.current?.abort();visionAbort.current=null;
    if(visionTimer.current!==undefined)window.clearTimeout(visionTimer.current);
    visionTimer.current=undefined;setVisionBusy(false);setVisionScan({status:""});
  },[]);
  let localVisionScan=false;try{localVisionScan=typeof window!=="undefined"&&isLocalWorldHardwareOrigin(getApiBase(),window.location.href);}catch{/* no local authorization inferred */}
  const requestVisionScan=useCallback((surveyKey?:string,surface:"world"|"home"="world")=>{
    if(!localVisionScan||visionPending.current||document.hidden){
      if(surveyKey)(surface==="home"?homeSurveyTracker:surveyTracker).current.finish(surveyKey,false);
      return;
    }
    surveyPending.current=surveyKey??null;surveySurface.current=surface;
    const id=++visionCounter.current;visionPending.current=id;setVisionBusy(true);setVisionScan({status:"Capturing synthetic viewpoint…"});
    visionTimer.current=window.setTimeout(()=>{if(visionPending.current===id){cancelVisionScan();setVisionScan({status:"Scan timed out; no result released."});}},22000);
    setVisionScanRequest(id);
  },[localVisionScan,cancelVisionScan]);
  const receiveVisionCapture=useCallback(async(id:number,capture:WorldVisionCapture|null)=>{
    if(visionPending.current!==id||document.hidden)return;
    if(!capture){cancelVisionScan();setVisionScan({status:"Synthetic viewport capture unavailable."});return;}
    const tracker=capture.surface==="home"?homeSurveyTracker:surveyTracker;const pose=capture.viewpoint,actualView=pose?WorldSurveyTracker.viewKey(pose.zone,pose.eye,pose.yaw,pose.pitch):null;
    // Manual scans remain available. Automatic survey never transmits a second
    // capture of an already verified view, including camera motion after scheduling.
    if(surveyPending.current&&(!actualView||tracker.current.has(actualView))){cancelVisionScan();setVisionScan({status:"View already surveyed or viewpoint unavailable."});return;}
    const controller=new AbortController();visionAbort.current=controller;
    setVisionScan({status:"Local SOBJE analysis in progress…"});
    try{
      if(!isLocalWorldHardwareOrigin(getApiBase(),window.location.href))throw new Error("Local Bridge required");
      const raw=await apiFetch<unknown>("/api/vision/analyze",{method:"POST",body:JSON.stringify({source:"world_virtual_view",imageBase64:capture.dataUrl,width:capture.width,height:capture.height,mime:"image/jpeg",ts:capture.capturedAtMs}),signal:controller.signal,timeoutMs:20000,cache:"no-store",redirect:"error",allowStatuses:[400,401,403,409,429,503]});
      if(visionPending.current!==id||controller.signal.aborted)return;
      const result=readWorldVisionScan(raw,capture);
      if(!result){const err=raw&&typeof raw==="object"?(raw as Record<string,unknown>).error:undefined;throw new Error(typeof err==="string"&&/^[a-z0-9_]{1,100}$/.test(err)?err:"Unverified scan response");}
      if(capture.surface!=="home")worldObservationChannel.offerVisionReceipt(result.audit_id,capture);
      if(surveyPending.current){tracker.current.finish(surveyPending.current,true,actualView);surveyPending.current=null;}
      else if(actualView)tracker.current.record(actualView);
      setVisionScan({status:"Observation recorded",capture,result});
    }catch(e){if(visionPending.current===id&&!controller.signal.aborted)setVisionScan({status:e instanceof Error?e.message:"Scan unavailable"});}
    finally{if(visionPending.current===id){if(surveyPending.current){(surveySurface.current==="home"?homeSurveyTracker:surveyTracker).current.finish(surveyPending.current,false);surveyPending.current=null;}visionPending.current=0;visionAbort.current=null;if(visionTimer.current!==undefined)window.clearTimeout(visionTimer.current);visionTimer.current=undefined;setVisionBusy(false);}}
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
  const [worldRenderCeiling,setWorldRenderCeiling]=useState(256);
  const [worldRenderBudget,setWorldRenderBudget]=useState(()=>typeof navigator!=="undefined"&&((navigator.hardwareConcurrency||4)<=4||((navigator as Navigator&{deviceMemory?:number}).deviceMemory??4)<=4)?64:128);
  const renderHeadroom=useRef({fast:0,slow:0,at:0});
  const [capacityAssessment,setCapacityAssessment]=useState<WorldCapacityAssessment|null>(null),[populationWitness,setPopulationWitness]=useState<WorldPopulationWitness|null>(null);
  const observePopulation=useCallback((next:WorldPopulationWitness)=>setPopulationWitness(current=>current?.roster===next.roster&&current.observed===next.observed?current:next),[]);
  const worldRemember=useSarahStore(s=>s.settings.themeSceneRememberLearning!==false);
  const [worldMoving,setWorldMoving]=useState(false),[worldStatus,setWorldStatus]=useState("Select terrain or a destination.");
  const [worldGreeting,setWorldGreeting]=useState(false),greetTimer=useRef<number|undefined>(undefined);
  const greetWorld=useCallback(()=>{if(greetTimer.current!==undefined)window.clearTimeout(greetTimer.current);setWorldGreeting(true);greetTimer.current=window.setTimeout(()=>setWorldGreeting(false),2500);},[]);
  useEffect(()=>()=>{if(greetTimer.current!==undefined)window.clearTimeout(greetTimer.current);},[]);
  const [worldLocate,setWorldLocate]=useState(0),[citizenActivity,setCitizenActivity]=useState("Waiting for citizen positions"),[worldAuto,setWorldAuto]=useState(true),[worldFollow,setWorldFollow]=useState(true),[worldDestination,setWorldDestination]=useState("home");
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
  useEffect(()=>{cancelVisionScan();},[worldMode,worldFirstPerson,cancelVisionScan]);
  useEffect(()=>{if(!worldMode){setWorldCutaway("");setWorldStereoEnabled(false);setWorldStereoTest(false);setWorldStereoSignal(null);setWorldStereoEvidence(null);setWorldStereoError("");}},[worldMode]);
  const lightRunning=useSarahStore(s=>s.settings.lightWorldRunning!==false);
  const sharedPaused=!lightRunning;
  const worldPause=resolveWorldPause(sharedPaused,effective.currentAction,effective.embodiment?.motion?.context);
  const [autoWorldRealism,setAutoWorldRealism]=useState(()=>{try{return localStorage.getItem("sarah-world-material-generation-v1")!=="off";}catch{return true;}});
  const [showWorldMaterials,setShowWorldMaterials]=useState(true);
  const [worldShadowEnabled,setWorldShadowEnabled]=useState(()=>{try{return localStorage.getItem("sarah-world-shadows")!=="off";}catch{return true;}});
  const [worldShadowAdaptive,setWorldShadowAdaptive]=useState(1024);
  const shadowHeadroom=useRef({slow:0,fast:0,changed:0});
  useEffect(()=>{
    if(!worldMode||!worldAdaptive||!worldMetrics||sharedPaused)return;
    const h=shadowHeadroom.current;
    if(worldMetrics.p95>45){h.slow++;h.fast=0;}
    else if(worldMetrics.p95<23){h.fast++;h.slow=0;}
    else{h.slow=0;h.fast=0;}
    const now=performance.now();
    if(now-h.changed<15000)return;
    if(h.slow>=3){h.changed=now;h.slow=0;setWorldShadowAdaptive(v=>Math.max(512,v/2));}
    else if(h.fast>=5){h.changed=now;h.fast=0;setWorldShadowAdaptive(v=>Math.min(2048,v*2));}
  },[worldMode,worldAdaptive,worldMetrics,sharedPaused]);
  const worldShadowSize=worldShadowEnabled&&effective.shadowQuality!=="off"?
    Math.min(worldAdaptive?worldShadowAdaptive:2048,worldResources.level==="conservative"?1024:2048,worldResolution==="performance"?512:2048):0;

  const worldRealism=useWorldRealism(worldMode,sharedPaused,autoWorldRealism);
  // The bounded view index survives closing and reopening World within this mounted session.
  // It is never written to the user database.
  useEffect(()=>{if((sharedPaused||worldStereoTest)&&surveyPending.current)cancelVisionScan();},[sharedPaused,worldStereoTest,cancelVisionScan]);
  useEffect(()=>{
    if(!worldMode||!worldFirstPerson||worldMenu||worldStereoTest||sharedPaused||!localVisionScan||document.hidden||visionPending.current)return;
    if(worldRealism.status.startsWith("Studying and generating")||worldRealism.status.includes("world_material_workload_busy"))return;
    const observation=worldObservationChannel.read(),view=worldStats?.vision;
    if(!observation||observation.cameraMode!=="first_person"||observation.worldPaused||!observation.avatarZone||!view)return;
    const key=surveyTracker.current.consider(observation.avatarZone,view.eye,view.yaw,view.pitch,performance.now());
    if(key)requestVisionScan(key);
  },[worldMode,worldFirstPerson,worldMenu,worldStereoTest,sharedPaused,localVisionScan,worldStats,visionBusy,requestVisionScan,worldRealism.status]);
  
  const considerOrbitSurvey=useCallback((view:NonNullable<WorldVisionCapture["viewpoint"]>)=>{
    if(!worldMode||worldFirstPerson||sharedPaused||worldStereoTest||worldStereoEnabled||!localVisionScan||document.hidden||visionPending.current)return;
    if(worldRealism.status.startsWith("Studying and generating")||worldRealism.status.includes("world_material_workload_busy"))return;
    const key=surveyTracker.current.consider(view.zone,view.eye,view.yaw,view.pitch,performance.now());
    if(key)requestVisionScan(key);
  },[worldMode,worldFirstPerson,worldAuto,autoWorldRealism,sharedPaused,worldStereoTest,worldStereoEnabled,localVisionScan,requestVisionScan,worldRealism.status]);
  const liveDiagnostics=useSarahStore(s=>s.settings.themeSceneLiveActivity===true);
  const musicVolume=useSarahStore(s=>s.settings.worldMusicVolume??65),effectsVolume=useSarahStore(s=>s.settings.worldEffectsVolume??45),desktopEffects=useSarahStore(s=>s.settings.themeSceneVolume??35),updateAudioSettings=useSarahStore(s=>s.updateSettings);
  const audioViewOwner=useRef(Symbol('World viewport'));
  useEffect(()=>{const id=audioViewOwner.current;return()=>publishWorldView(id,undefined);},[]);
  useEffect(()=>{publishWorldView(audioViewOwner.current,{active:worldMode,paused:worldPause.worldPaused,moving:worldMoving&&!worldRiding&&!worldPause.avatarPaused});},[worldMode,worldPause.worldPaused,worldMoving,worldRiding,worldPause.avatarPaused]);
  useEffect(()=>{if(!worldMode||!worldMoving||worldRiding||worldPause.worldPaused||worldPause.avatarPaused)return;const id=window.setInterval(()=>worldAudioCommand('step'),420);return()=>window.clearInterval(id);},[worldMode,worldMoving,worldRiding,worldPause.worldPaused,worldPause.avatarPaused]);

  useEffect(()=>{worldManual.current=null;worldKey.current="";worldSprint.current=false;setWorldStats(null);if(!worldMode)setPopulationWitness(null);if(worldMode){setWorldAuto(true);}else{setWorldTravel(null);setWorldGreeting(false);setWorldRiding(false);setWorldMenu(false);setWorldFirstPerson(false);setWorldInspection(null);setFollowCitizen(null);}},[worldMode]);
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
  useEffect(()=>{
    if(!worldMode||sharedPaused||!worldMetrics||document.hidden)return;
    const h=renderHeadroom.current,now=performance.now(),hw=worldHardware;
    const fresh=!!hw?.inventory_available&&now-hardwareObservedAt.current>=0&&now-hardwareObservedAt.current<45000&&!!hw.compute_timestamp&&Math.abs(Date.now()-Date.parse(hw.compute_timestamp))<45000;
    const localHeadroom=!!(fresh&&hw?.resource_policy.level==="normal"&&hw.cpu.load_percent!==null&&hw.cpu.load_percent<60&&hw.ram.load_percent!==null&&hw.ram.load_percent<65&&hw.ram.available_mb!==null&&hw.ram.available_mb>=2048);
    if(worldMetrics.fps>=55&&worldMetrics.p95<=20&&worldMetrics.p99<=25){h.fast++;h.slow=0;}
    else if(worldMetrics.p95>38||worldMetrics.fps<28){h.slow++;h.fast=0;}
    else{h.fast=0;h.slow=0;}
    if(now-h.at<15000)return;
    const next=chooseWorldRenderBudget(worldRenderBudget,worldRenderCeiling,populationWitness?.roster??0,h.fast,h.slow,localHeadroom&&worldAdaptive);
    if(next!==worldRenderBudget){h.at=now;h.fast=0;h.slow=0;setWorldRenderBudget(next);capacityMonitor.current?.reset();setCapacityAssessment(null);}
  },[worldMode,sharedPaused,worldMetrics,worldHardware,worldAdaptive,worldRenderBudget,worldRenderCeiling,populationWitness?.roster]);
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

  const personalScene=!worldMode&&/\/high\/SarahMemory_AvatarBootstrap\.glb(?:[?#]|$)/i.test(activeModelUrl??"")?selfStudio?.personal?.scene:undefined;
  const [personalPhase,setPersonalPhase]=useState<PersonalObserved>("idle");
  const personalMotion=useRef<PersonalMotionState>({phase:"idle",blend:0,time:0});
  const [personalOverride,setPersonalOverride]=useState<{activity:PersonalActivity;request:number}|null>(null);
  const [personalMedia,setPersonalMedia]=useState("");
  const [worldTablet,setWorldTablet]=useState(false);
  const [domesticUI,setDomesticUI]=useState<DomesticState>(initialDomestic);
  const [observerSeatRequest,setObserverSeatRequest]=useState(0);
  const [mirror,setMirror]=useState(true),[homeWebcam,setHomeWebcam]=useState(true),[homeVR,setHomeVR]=useState(false),[homeExitRequest,setHomeExitRequest]=useState(0);
  const [faceFocusRequest,setFaceFocusRequest]=useState(0);
  const homePos=useRef<HomePos>({x:HOME_CENTERS.home[0],z:HOME_CENTERS.home[1],yaw:0});
  const [actualRoom,setActualRoom]=useState<HomeRoom|null>("home");
  const [homeRoomOverride,setHomeRoomOverride]=useState<HomeRoom|null>(null);
  const homeKeys=useRef(new Set<string>()),selfPreviewCanvas=useRef<HTMLCanvasElement>(null);
  const [selfPreviewActive,setSelfPreviewActive]=useState(false);
  useEffect(()=>{if(worldMode||!homeVR)homeKeys.current.clear();if(worldMode)setSelfPreviewActive(false);},[worldMode,homeVR]);
  const [homeEye,setHomeEye]=useState<NonNullable<WorldVisionCapture["viewpoint"]>|null>(null);
  const considerHomeSurvey=useCallback((v:NonNullable<WorldVisionCapture["viewpoint"]>,mediaFrame=false)=>{
    setHomeEye(v);
    if(worldMode||sharedPaused||!localVisionScan||visionPending.current||document.hidden)return;
    if(mediaFrame){requestVisionScan(undefined,"home");return;}
    const key=homeSurveyTracker.current.consider(v.zone,v.eye,v.yaw,v.pitch,performance.now());
    if(key)requestVisionScan(key,"home");
  },[worldMode,sharedPaused,localVisionScan,requestVisionScan]);
  useEffect(()=>{cancelVisionScan();},[homeVR,cancelVisionScan]);
  const goOutside=()=>{setWorldTablet(true);if(homeVR)setWorldFirstPerson(true);const old=getRegionalPresence();publishRegionalPresence({...old,cell:{...HOME_WORLD_CELL},mode:"manual",last:"Exited Sarah’s front door"});onHomeExit?.();};
  const goInside=()=>{setHomeVR(worldFirstPerson);setActualRoom(null);homePos.current={x:HOME_FRONT[0]-.35,z:0,yaw:-Math.PI/2};setHomeRoomOverride("home");onHomeEnter?.();};
  const personalRequest=selfStudio?.personal?.motionRequest??0;
  useEffect(()=>{setPersonalOverride(null);setHomeRoomOverride(null);},[personalScene,personalRequest]);
  useEffect(()=>{selfStudio?.onPersonalRoom?.(personalScene&&personalScene!=="portrait"?actualRoom:null);},[actualRoom,personalScene,selfStudio?.onPersonalRoom]);
  useEffect(()=>{selfStudio?.onPersonalActivity?.(personalScene&&personalScene!=="portrait"?personalPhase:"idle");},[personalPhase,personalScene,selfStudio?.onPersonalActivity]);
  const publisherAnchor=useRef<HTMLDivElement|null>(null);
  const mediaMinimized=useWindowStore(s=>s.windows.find(w=>w.id==="media")?.isMinimized===true);
  const [publisherActive,setPublisherActive]=useState(false);
  useEffect(()=>{if(actualRoom!=="cinema"||!mirror||!mediaMinimized){setPublisherActive(false);return;}const refresh=()=>setPublisherActive(readPersonalPublisherActive());refresh();const t=setInterval(refresh,500);return()=>clearInterval(t);},[actualRoom,mirror,mediaMinimized]);
  useLayoutEffect(()=>{const el=publisherAnchor.current;if(el)return registerHomePublisherAnchor(el);},[publisherActive,actualRoom,mirror,domesticUI.tv,homeVR,mediaMinimized]);
  useEffect(()=>{if(actualRoom!=="cinema"&&actualRoom!=="office")return;
    const refresh=()=>setPersonalMedia(readPersonalMediaStatus());refresh();const timer=window.setInterval(refresh,2500);return()=>window.clearInterval(timer);
  },[actualRoom]);
  const primaryMesh = activeModelUrl ? (
            <GltfAvatar
              url={activeModelUrl}
              mediaDance={!worldMode}
              personalMotion={!worldMode&&personalScene&&personalScene!=="portrait"?personalMotion:undefined}
              personalPhase={worldMode?"idle":personalPhase}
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
              worldHeight={worldMode?WORLD_HUMAN_HEIGHT:personalScene&&personalScene!=="portrait"?2.87:undefined}
              stageOffsetY={effective.stageOffsetY}
              useRuntimeStage={!worldMode&&(!personalScene||personalScene==="portrait")&&effective.useRuntimeStage}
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
      {!worldMode&&personalScene&&personalScene!=="portrait"&&safeRenderMode==="gltf_model"&&<div className="flex flex-wrap gap-1 items-center shrink-0 text-xs bg-slate-950 text-cyan-100 p-1">
        <span className="font-medium">{actualRoom??"Hall"} · {personalPhase}</span>
        <select aria-label="Walk to room" className="border rounded bg-slate-950" value={homeRoomOverride??homeRoom(personalScene)} onChange={e=>{setHomeRoomOverride(e.target.value as HomeRoom);setPersonalOverride({activity:"idle",request:Date.now()});}}>{HOME_ROOMS.map(r=><option key={r} value={r}>{r}</option>)}</select>
        <button type="button" className="border rounded px-2 py-1" aria-pressed={homeVR} onClick={()=>setHomeVR(v=>!v)}>{homeVR?"Exit VR":"VR Vision"}</button>
        <button type="button" className="border rounded px-2 py-1" disabled={!localVisionScan||visionBusy} onClick={()=>requestVisionScan(undefined,"home")}>SOBJE scan</button><span role="status">{visionScan?.status|| (localVisionScan?"Local eye survey enabled":"Local eye survey unavailable")}</span>{homeVR&&<span>Click view · WASD / arrows · drag to look</span>}
        <button type="button" className="border rounded px-2 py-1" onClick={()=>setHomeExitRequest(v=>v+1)}>Walk out front door</button>
        <label className="flex gap-1 items-center"><input type="checkbox" checked={homeWebcam} onChange={e=>setHomeWebcam(e.target.checked)}/> Show active webcam on home screen</label>
        {(["walk","idle",...(actualRoom==="kitchen"?["cook","pasta",domesticUI.fridge?"close_fridge":"fridge","stove"]:actualRoom==="office"?["work"]:actualRoom==="cinema"?[domesticUI.tv?"tv_off":"watch","sit"]:actualRoom==="home"?["sit","read",domesticUI.window?"close_window":"window","plants","eat"]:actualRoom==="bedroom"?["nap"]:[])] as PersonalActivity[]).map(a=><button type="button" key={a} className="border border-cyan-500/40 rounded px-2 py-1" onClick={()=>{if(actualRoom)setHomeRoomOverride(actualRoom);setPersonalOverride({activity:a,request:Date.now()});}}>{a==="idle"?"Stop":a==="walk"?"Walk":a==="sit"?"Sit":a==="cook"?"Cook":a==="read"?"Read":a==="watch"?"Watch":a==="work"?"Work":a==="fridge"?"Fridge":a==="stove"?"Check stove":a==="window"?"Open window":a==="close_window"?"Close window":a==="close_fridge"?"Close fridge":a==="pasta"?"Cook pasta":a==="tv_off"?"Turn off TV":a==="plants"?"Arrange plants":a==="nap"?"Rest":"Eat"}</button>)}
        {actualRoom&&<button type="button" className="border rounded px-2 py-1" onClick={()=>{setHomeRoomOverride(actualRoom);setPersonalOverride({activity:domesticUI.lights?"light_off":"light_on",request:Date.now()});}}>{domesticUI.lights?"Dim lights":"Brighten lights"}</button>}
        {actualRoom==="cinema"&&!homeVR&&<button type="button" className="border rounded px-2 py-1" disabled={!["sitting","watching"].includes(personalPhase)} onClick={()=>setObserverSeatRequest(n=>n+1)}>View from adjacent couch seat</button>}
        {actualRoom==="cinema"&&<label className="flex gap-1 items-center"><input type="checkbox" checked={mirror} onChange={e=>setMirror(e.target.checked)}/> Mirror active video</label>}
        {(actualRoom==="office"||actualRoom==="cinema")&&<><span className="truncate max-w-[18rem]">{personalMedia}</span><button className="border rounded px-2 py-1" onClick={()=>useWindowStore.getState().openWindow("media")}>Open Media Player</button></>}
        {actualRoom==="office"&&<button className="border rounded px-2 py-1" onClick={()=>useWindowStore.getState().openWindow("nailde")}>Open NAILDE</button>}
      </div>}
      {!worldMode&&actualRoom==="cinema"&&publisherActive&&mirror&&domesticUI.tv&&!homeVR&&mediaMinimized&&<div className="shrink-0 bg-black text-xs text-white"><div className="px-2 py-1">Official publisher player · shared session (not a captured 3D texture)</div><div ref={publisherAnchor} className="mx-auto aspect-video w-full max-w-[420px] max-h-[32vh]"/></div>}
      {worldMode&&<nav aria-label="SarahMemory World menu" className="z-30 shrink-0 border-b border-cyan-500/25 bg-slate-950 text-xs text-cyan-100" onPointerDown={e=>e.stopPropagation()}>
        <div className="flex h-9 min-w-0 items-center gap-2 overflow-x-auto whitespace-nowrap px-2">
          <button type="button" aria-expanded={worldMenu} aria-controls="world-menu-controls" className="shrink-0 rounded border border-cyan-500/40 px-2 py-1 font-medium" onClick={()=>{clearWorldKeys();setWorldMenu(v=>!v);if(worldMenu)containerRef.current?.focus({preventScroll:true});}}>{worldMenu?"Close menu":"Menu (Esc)"}</button>
          <span className="min-w-0 flex-1 truncate font-semibold tracking-wide">SarahMemory World</span>
          <button type="button" className="shrink-0 border rounded px-2 py-1" onClick={()=>travelTo("home")}>Travel home</button><button type="button" className="shrink-0 border rounded px-2 py-1" onClick={()=>travelTo("home-door")}>Enter home</button><button type="button" className="shrink-0 border rounded px-2 py-1" onClick={()=>travelTo("coast-beach")}>Coastal beach</button><button type="button" className="shrink-0 border rounded px-2 py-1" onClick={()=>travelTo("zone-lightcycle_stadium")}>Lightcycle Stadium</button><button type="button" aria-pressed={worldTablet} className="shrink-0 border rounded px-2 py-1" onClick={()=>setWorldTablet(v=>!v)}>{worldTablet?"Hide tablet":"Local chat tablet"}</button><button type="button" aria-pressed={worldFirstPerson} title="First-person virtual world vision" className="shrink-0 rounded border border-cyan-500/40 px-2 py-1" onClick={toggleWorldVision}>{worldFirstPerson?"Exit VR Vision":"VR Vision"}</button>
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
            {([['controls','Control'],['travel','Travel'],['graphics','Graphics'],['audio','Audio'],['population','Population'],['stats','World stats'],['economy','Economy'],['utilities','Utilities'],['learning','Learning'],['social','Society'],['conversation','ChatThread'],['quests','Quests'],['government','Government'],['architecture','Buildings'],['retirement','TRON Retirement'],['inspect','Inspect'],['computer','Computer'],['help','Help']] as const).map(([id,label])=><button key={id} type="button" aria-pressed={worldTab===id} className={`shrink-0 rounded px-2 py-1 ${worldTab===id?'bg-cyan-900 text-white':'hover:bg-slate-800'}`} onClick={()=>setWorldTab(id)}>{label}</button>)}
          </div>
          <div className="overflow-auto border-t border-slate-800 px-2 py-2" style={{maxHeight:worldTab==='conversation'?'min(54vh, 460px)':'min(30vh, 230px)'}}>
            {worldMenu&&<>
            {worldTab==='controls'&&<div className="space-y-1">        <div className="flex flex-wrap items-center gap-2">
          <button type="button" className="rounded border border-cyan-500/40 px-2 py-1" aria-pressed={worldAuto} onClick={()=>{clearWorldKeys();setWorldAuto(v=>!v);}}>{worldAuto?"Autonomous: on":"Manual control"}</button>
          <button type="button" className="rounded border border-cyan-500/40 px-2 py-1" disabled={worldFirstPerson} aria-pressed={worldFollow||!!followCitizen} onClick={()=>{if(followCitizen){setFollowCitizen(null);setWorldFollow(false);}else setWorldFollow(v=>!v);}}>{followCitizen?`Following C${followCitizen.id+1} G${followCitizen.generation} · release`:worldFollow?"Follow Sarah":"Free camera"}</button>
          <button type="button" className="rounded border border-cyan-500/40 px-2 py-1" onClick={()=>{setWorldFirstPerson(false);setFollowCitizen(null);setWorldFollow(true);setWorldLocate(v=>v+1);}}>Find Sarah</button>
          <button type="button" className="rounded border border-cyan-500/40 px-2 py-1" aria-pressed={sharedPaused} onClick={()=>{clearWorldKeys();updateAudioSettings({lightWorldRunning:sharedPaused});}}>{sharedPaused?"Resume world":"Pause world"}</button>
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
            {worldTab==='travel'&&<section className="rounded border border-slate-700 p-2 space-y-2" aria-label="Forty-nine-zone World map"><h4 className="font-medium">World Matrix · north at top</h4>{worldStats&&<p>World day {worldStats.environment.clock.day} · {worldStats.environment.clock.text} · 5 active real minutes per simulation day · {worldVisitorWindow(worldStats.tick).active?"Local visitor permits active":"No local visitor permits"}</p>}<p className="text-[11px] text-slate-400">Select a region to request travel. Select any of the 49 contiguous regions. Resource types and discoveries are synthetic; measured reserve counts appear under Stats.</p><div className="grid grid-cols-7 gap-1">{[...WORLD_ZONES].sort((a,b)=>a.cell.z-b.cell.z||a.cell.x-b.cell.x).map(zone=><button key={zone.id} type="button" className="min-h-12 min-w-0 rounded border border-slate-500 px-1 py-2 text-xs break-words text-white bg-slate-800" onClick={()=>{const id=zone.id===5?'home':`zone-${zone.key}`;setWorldDestination(id);travelTo(id);}} title={`${zone.resources.join(', ')}; ${zone.discoveries.join(', ')}`}><span className="block font-semibold">{zone.id} · {zone.name}</span><span className="block text-[10px] text-slate-300">{zone.resources[0]}</span>{worldStats&&(()=>{const w=sampleZoneWeather(worldStats.tick,zone.id);return <span className="block text-[10px] text-cyan-200">{w.condition} · {w.temperature}°C</span>;})()}</button>)}</div><details><summary>Regional resource and discovery catalogue</summary>{WORLD_ZONES.map(z=><p className="mt-1 text-xs" key={z.id}><strong>{z.name}:</strong> {z.resources.join(', ')} · {z.discoveries.join(', ')}</p>)}</details></section>}
            {worldTab==='travel'&&<section className="space-y-2 rounded border border-slate-700 p-2" aria-label="Simulated traffic controls"><h4 className="font-medium">Road traffic &amp; Pathfinder flight</h4><p>Bounded simulated vehicles and flight path. No real vehicle control. Dedicated road drivers are separate from the existing passenger shuttle.</p><div className="flex flex-wrap items-center gap-2"><label>Traffic signal policy <select className="min-h-10 rounded border border-border bg-background text-foreground" value={worldTrafficPolicy} onChange={e=>setWorldTrafficPolicy(Number(e.target.value))}><option value={0}>Round robin</option><option value={1}>Longest queue / wait</option><option value={2}>Weighted queue</option></select></label></div><p role="status">{worldStats?.traffic?`${worldStats.traffic.drivers} drivers · ${worldStats.traffic.moving} moving · ${worldStats.traffic.waiting} waiting · ${worldStats.traffic.signals} signals · ${worldStats.traffic.pedestrianStops} pedestrian yields · ${worldStats.traffic.cellTransitions} road cells traversed · ${worldStats.traffic.longWait} prolonged waits · ${worldStats.traffic.reroutes} detours · ${worldStats.traffic.observedZones.length} zones traversed` : "Waiting for live road observations…"}</p><div className="flex flex-wrap gap-1"><button type="button" className="rounded border border-cyan-500/50 px-2 py-2" onClick={()=>askWorldQuestion("What is the traffic situation?")}>Analyze traffic</button><button type="button" className="rounded border border-cyan-500/50 px-2 py-2" disabled={worldPause.worldPaused||worldPause.avatarPaused||worldStats?.environmentEvidence?.trial?.status==="running"} onClick={runTrafficTrial}>Test alternate signals</button><button type="button" className="rounded border border-cyan-500/50 px-2 py-2" onClick={()=>askWorldQuestion("What did the traffic trial find?")}>Review trial</button><button type="button" className="rounded border border-cyan-500/50 px-2 py-2" onClick={()=>askWorldQuestion("Where is the dinosaur?")}>Locate Leviathan</button></div></section>}
            {worldTab==='travel'&&worldStats&&<details className="rounded border border-slate-700 p-2"><summary>Regional facility activity</summary><div className="grid grid-cols-2 gap-1 text-[11px]">{worldStats.siteActivity.sites.filter(s=>s.visits>0).map(s=><div key={s.id}>{s.name}: {s.visits} visits · {s.work} occupational tasks</div>)}</div><div className="text-[10px] text-slate-400">Observed completed local activity this World session, not additional production or real transactions.</div>{worldStats.siteActivity.recent.slice(-4).reverse().map((receipt,i)=><div key={i} className="text-[11px]">Citizen {receipt.citizen+1} · {receipt.activity} · tick {receipt.tick}</div>)}</details>}
            {worldTab==='graphics'&&<div className="space-y-2"><section aria-label="Local World material enhancement" className="space-y-1 rounded border border-cyan-500/40 p-2">
          <strong>Local material enhancement</strong>
          <p role="status">{worldRealism.rows.filter(r=>r.status==="ready").length}/{worldRealism.rows.length||12} materials ready · {worldRealism.status}</p>
          <div className="flex flex-wrap items-center gap-3"><label><input type="checkbox" checked={autoWorldRealism} onChange={e=>{const v=e.target.checked;setAutoWorldRealism(v);try{localStorage.setItem("sarah-world-material-generation-v1",v?"on":"off");}catch{}}}/> Automatically study and refine materials</label><label><input type="checkbox" checked={showWorldMaterials} onChange={e=>setShowWorldMaterials(e.target.checked)}/> Use generated surfaces</label><button type="button" className="rounded border border-cyan-500/40 px-2 py-1" onClick={worldRealism.refresh}>Refresh material status</button></div>
          <p className="text-[10px] text-slate-400">One local job at a time. Up to eight recorded candidates per material; accepted surfaces survive later proposals. Pixel scores measure detail and seams, not semantic realism.</p>
          <label className="flex items-center gap-2"><input type="checkbox" checked={worldShadowEnabled} onChange={e=>{setWorldShadowEnabled(e.target.checked);try{localStorage.setItem("sarah-world-shadows",e.target.checked?"on":"off");}catch{}}}/> Dynamic sunlight shadows · {worldShadowSize?String(worldShadowSize)+" px":"off"}</label>
          <details><summary className="cursor-pointer">Material study and revision evidence</summary><div className="text-[10px]">Synthetic scene survey: {visionScan.status||"Waiting for new viewpoints"}</div><div className="grid grid-cols-2 gap-1 text-[10px]">{worldRealism.rows.map(r=><div key={r.key} className="rounded border border-slate-700 p-1"><b>{r.key}</b> · {r.revision_state??r.status}<div>{r.accepted_attempt?"Accepted "+r.accepted_attempt+"; pixel score "+(r.score?.toFixed(3)??"unknown"):"Authored fallback"} · {r.attempts??0}/{r.capacity??8} reviewed</div>{r.knowledge?.status&&<div>Research: {r.knowledge.status.replace(/_/g," ")}{r.knowledge.recognized_concepts?.length?" · "+r.knowledge.recognized_concepts.join(", "):""}</div>}{r.knowledge?.scene_observation?.knowledge_gap&&<div>Scene gap: {r.knowledge.scene_observation.knowledge_gap.replace(/_/g," ")}</div>}{r.reason&&<div className="text-amber-200">{r.reason}</div>}</div>)}</div></details>

        </section><div className="flex flex-wrap items-center gap-x-4 gap-y-2">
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
              <label className="flex flex-wrap gap-2 items-center">Visual cohort ceiling <select value={worldRenderCeiling} onChange={e=>{const n=Number(e.target.value);setWorldRenderCeiling(n);setWorldRenderBudget(v=>Math.min(v,n));renderHeadroom.current={fast:0,slow:0,at:performance.now()};}} className="rounded bg-slate-900 p-1"><option value={64}>64</option><option value={128}>128</option><option value={256}>Adaptive up to 256</option></select><strong>Current render budget: {worldRenderBudget}</strong></label>
              <p className="text-[10px] text-slate-400">Adaptive mode tests in increments of 32 only after measured stable frame windows and fresh local CPU/RAM headroom; backs down under pressure. GPU headroom and the full unrendered census are not inferred.</p>
              <CitizenCognitionPanel compact/>
              <section className="rounded border border-slate-700 p-2" aria-label="Population capacity assessment"><h4 className="font-medium text-cyan-100">Live population headroom</h4><p className="mt-1 text-xs">{capacityAssessment?.reason??'Waiting for live frame and local CORE evidence.'}</p><div className="mt-1 grid grid-cols-2 gap-1 text-xs"><span>Current-generation scene evidence: {populationWitness?`${populationWitness.observed}/${populationWitness.roster}`:"Waiting for scene activity"}</span><span>Observed stable population: {capacityAssessment?.observedPopulation??'Not established'}</span><span>Population ceiling: {worldPolicy.active_population_ceiling??"None configured"}</span><span>Stable windows: {capacityAssessment?.stableWindows??0}/5</span><span>Next test candidate: {capacityAssessment?.nextCandidate??'Hold'}</span></div><p className="mt-1 text-[10px] text-slate-400">No maximum hardware population has been measured. Live GPU/VRAM headroom is not verified. Rendering and checkpoint budgets are independent of the census. This assessment is advisory, not a birth authorization. No crash probing or automatic deletion.</p></section>
              {worldStats?.civicLife&&<section className="rounded border border-slate-700 p-2 space-y-1"><h4 className="font-medium text-cyan-100">Individual lifecycles</h4><p>{worldStats.civicLife.deathCount} deaths · {worldStats.civicLife.people.filter(p=>p.phase==='Childhood'||p.phase==='Education').length} children and students · {worldStats.civicLife.people.filter(p=>p.illness>0||p.injury>0).length} ill or injured · {worldStats.civicLife.people.filter(p=>p.phase==='Retired').length} retired</p><p>{worldStats.civicLife.professionCount} occupational specializations across 12 functional work families. Simulated aging, health and careers; no real medical model.</p><details><summary>Recent historical identities</summary>{worldStats.civicLife.deaths.slice().reverse().map(d=><p key={d.id}>{societyIdentityName(d.id,d.generation)} · age {d.age} · {d.causeName} · {WORLD_ZONES[d.zone-1].name} · estate {d.estate}</p>)}</details></section>}
              {worldProfile&&<details><summary className="cursor-pointer text-slate-400">Initial population objective · {worldProfile.population_target.toLocaleString()} agents (not a permanent cap)</summary><div className="mt-1 grid grid-cols-2 gap-1 sm:grid-cols-3">{worldProfile.embodiments.map(row=><div key={row.id} className="rounded border border-slate-800 p-1"><span className="block text-[10px] text-slate-400">{row.id} · {row.classification}</span>{row.count.toLocaleString()}</div>)}</div></details>}
            </div>}
            {worldTab==='stats'&&<div className="space-y-2">
              {worldStats?.ecosystem&&<section className="rounded border border-slate-700 p-2 text-xs space-y-2"><h4 className="font-medium text-cyan-100">Civilization resource ledger</h4><p>{worldStats.ecosystem.growthHold}</p><p>Resource-qualified births: {worldStats.ecosystem.births} · construction projects: {worldStats.ecosystem.building} · research units: {worldStats.ecosystem.research} · retained family lineages: {worldStats.ecosystem.families.length}</p><p>Recent utility trials: {worldStats.ecosystem.experiments.length} · adopted: {worldStats.ecosystem.experiments.filter(e=>e.adopted).length}</p>{worldStats.ecosystem.experiments.slice(-3).map(e=><p key={`${e.tick}:${e.faction}:${e.kind}`}>Faction {e.faction+1} · {e.kind}: {e.baseline} → {e.candidate} · {e.adopted?'implemented':e.balanced?'not adopted':'rejected: imbalance'}</p>)}<div className="grid gap-1 grid-cols-1 sm:grid-cols-3">{worldStats.ecosystem.zones.map(z=><div key={z.id} className="rounded border border-slate-700 p-1">{WORLD_ZONES[z.id-1]?.name??`Zone ${z.id}`} · food {z.food} · timber {z.wood} · ore {z.ore}</div>)}</div><p className="text-slate-400">Synthetic reserve units; no real-world evidence or execution authority.</p></section>}
              {!worldStats?<div className="text-slate-400">Waiting for the live World projection…</div>:<>
              <div className="flex flex-wrap items-center gap-2 text-slate-300"><span className="font-semibold text-cyan-100">{worldStats.era}</span><span>World day {worldStats.environment.clock.day} · {worldStats.environment.clock.text}</span><span>Simulation tick {worldStats.tick.toLocaleString()}</span><span>· {worldStats.policySource}</span><span className="capitalize">· {(["spring","summer","autumn","winter"] as const)[worldStats.environment.season]} · daylight {Math.round(worldStats.environment.daylight*100)}%</span><span>· {"zone" in worldStats.environment.weather&&"temperature" in worldStats.environment.weather?`Zone ${worldStats.environment.weather.zone} · ${worldStats.environment.weather.temperature}°C · `:""}{worldStats.environment.weather.condition} · wind {worldStats.environment.weather.wind} km/h (modeled) · synthetic cloud {Math.round(worldStats.environment.weather.cover*100)}%</span></div>
              <div className="grid grid-cols-2 gap-1.5 sm:grid-cols-4 lg:grid-cols-6">{[
                ['Citizens',worldStats.citizenCount],['Outside central town',worldStats.remoteCitizens],['Research guest jobs',worldStats.researchComputer.completed],['Regional visits',worldStats.siteActivity.sites.reduce((n,s)=>n+s.visits,0)],['Regional occupational tasks',worldStats.siteActivity.sites.reduce((n,s)=>n+s.work,0)],['Moving',worldStats.moving],['Traveling',worldStats.traveling],['Avoiding / waiting',worldStats.blocked],['Encounters',worldStats.meetings],['Central homes',worldStats.homes],['Food stock',worldStats.food],['Goods stock',worldStats.goods],['Treasury credits',worldStats.wealth],['Knowledge stock',worldStats.knowledge],['Trade events',worldStats.trade],['Disputes',worldStats.disputes],['Choices',worldStats.decisionCount],['Goals completed',worldStats.completedGoals],['Goals failed',worldStats.failedGoals],['Exploration choices',worldStats.explorationChoices],['Avoidance steps',worldStats.avoidanceSteps],['Reroutes',worldStats.reroutes]
              ].map(([name,value])=><div key={String(name)} className="rounded border border-slate-700/80 bg-slate-900/50 px-2 py-1"><span className="block text-[10px] text-slate-400">{name}</span><strong className="text-sm tabular-nums">{Number(value).toLocaleString()}</strong></div>)}</div>
              <div className="flex flex-wrap gap-x-3 gap-y-1 text-[11px] text-slate-300">{Object.entries(worldStats.goalCounts).map(([k,v])=><span key={k}>{k}: {v}</span>)}</div>
              <p className="text-[10px] text-slate-400">Local simulated economy and observed session activity. Not real financial, physical or GPU metrics.</p></>}
            </div>}
            {worldTab==='economy'&&<div className="space-y-2">
              {worldStats?.civicLife&&<section className="space-y-2 rounded border border-slate-700 p-2"><h4 className="font-medium text-cyan-100">49 regional accounts</h4><p>Economic conservation and settlement checks: {worldStats.civicLife.checks} checked · {worldStats.civicLife.failures} residual failures · Recorded thefts {worldStats.civicLife.crimeCount}</p><div className="grid grid-cols-1 gap-1 sm:grid-cols-2 lg:grid-cols-3">{worldStats.civicLife.districts.map(d=><article key={d.id} className="rounded border border-slate-700 p-2"><strong>{WORLD_ZONES[d.id-1].name} · {d.community}</strong><p>{d.residents} residents · {d.homes} homes · {d.businesses} businesses</p><p>Food {d.food} · estimated unit price {d.foodPrice} · goods {d.goods} · unmet rations {d.shortages}</p><p>Treasury {d.treasury} cr · wage tax {d.taxRate}% · collected {d.taxes} · spent {d.spending}</p><p>Health service {d.service}% · thefts {d.crimes} · restitutions {d.cases}</p></article>)}</div><details><summary>Commercial enterprises ({worldStats.civicLife.businesses.filter(b=>!b.closed).length} operating)</summary><div className="max-h-48 overflow-y-auto">{worldStats.civicLife.businesses.slice(-80).reverse().map(b=><p key={b.id} className="border-b border-slate-800 p-1">{b.name} #{b.id+1} · {WORLD_ZONES[b.zone-1].name} · Citizen {b.owner+1} · capital {b.capital} · stock {b.stock} · sales {b.sales} · {b.closed?'Closed':'Operating'}</p>)}</div></details><details><summary>Regional transportation services ({worldStats.civicLife.routes.length})</summary><div className="max-h-48 overflow-y-auto">{worldStats.civicLife.routes.map(r=><p key={r.from+':'+r.to+':'+r.mode}>{r.name} · {WORLD_ZONES[r.from-1].name} → {WORLD_ZONES[r.to-1].name} · {r.trips} service trips · {r.cargo} cargo units · level {r.level}</p>)}</div><p>Economic transit accounts are synthetic service settlements, not observed vehicle or passenger journeys.</p></details></section>}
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
              {worldInspection?.kind==='citizen'&&(()=>{const a=worldStats?.society.profiles.find(p=>p.id===worldInspection.id&&p.generation===worldInspection.generation);const profile=a?worldObservationChannel.readCitizen(a.id,a.generation):undefined;return a?<article className="rounded border border-slate-700 p-2"><strong>{a.name}</strong><div className="flex flex-wrap gap-2 py-1"><button type="button" className="rounded border border-cyan-500/40 px-2 py-1" onClick={()=>askCitizen(a.name)}>Ask Sarah in Chat</button></div>{profile?<div className="space-y-1 border-y border-slate-700 py-1"><p>Academy rank {profile.rank} · {profile.xp} XP · {profile.council?"Elected faction council member":"No elected council office"}</p>{profile.selfModel&&<div className="space-y-1 py-1"><p className="font-medium text-cyan-200">Individual cognitive self-model</p><p>Current objective: {["Awaiting turn","Food","Recovery","Education","Family and relationships","Recreation","Community planning","Research","Knowledge study"][profile.selfModel.goal]} · {profile.selfModel.turns} turns</p><p>Reflective reviews {profile.selfModel.reviews} · Positive outcomes {profile.selfModel.progress}</p><p>Simulated wellbeing {profile.selfModel.wellbeing}% · Stress {profile.selfModel.stress}% · Preference {["Not established","Food","Recovery","Education","Family and relationships","Recreation","Community planning","Research","Knowledge study"][profile.selfModel.preferredGoal]}</p><p className="text-[10px] text-slate-400">Generation-bound simulation at tick {profile.selfModel.observedTick}; not subjective emotion.</p></div>}{profile.scene?<><p>Observed: {profile.scene.motion} · {profile.scene.kind} · {WORLD_ZONES[profile.scene.zone-1].name}</p><p>Grid X {profile.scene.cellX} / Z {profile.scene.cellZ}{profile.scene.destinationZone!==undefined?` · Destination zone ${profile.scene.destinationZone}`:""}{profile.scene.destinationSite?` · ${REGION_SITES.find(site=>site.id===profile.scene?.destinationSite)?.name??"Named site"}`:""}</p></>:<p>Off-screen: current model profile available; live scene activity is not observed.</p>}</div>:<p className="text-amber-200">Waiting for a fresh generation-matched profile.</p>}<p>Faction {a.faction+1} · {WORLD_WORK_LABELS[a.occupation]} · Skill {a.skill??0} · {a.wallet??0} local credits</p>{(()=>{const p=worldStats?.civicLife?.people.find(p=>p.id===a.id&&p.generation===a.generation);return p?<div className="space-y-1 border-y border-slate-700 py-1"><p>{p.phase} · age {p.ageYears} · {p.profession}</p><p>Purpose: {p.aspiration} · motivation {p.motivation}%</p><p>Residence: {WORLD_ZONES[p.zone-1].name} · education {p.education}% · career experience {p.experience}</p><p>Health {p.health}% · hunger {p.hunger}% · illness {p.illness}% · injury {p.injury}%</p><p>Lifetime wage income {p.income} cr · tax {p.tax} · business employer {p.employer<0?'None':p.employer+1} · outstanding regional loan {p.loan} · partner {p.partner<0?'None':`Citizen ${p.partner+1}`}</p></div>:null;})()}<p className="text-cyan-200">Personal quest level {1+Math.floor(Math.sqrt(a.completed))} · {a.completed} completed chains</p><p>Next: {['Discover a different regional site','Complete qualifying work or guest research','Meet another citizen'][a.phase]}</p><p>Observed visits {a.visits} · Qualified work {a.work} · Research {a.research} · Contacts {a.contacts}</p>{a.metric!==255&&<p>Last retained guest result: {['food','water','power'][a.metric]} = {a.result} simulated units</p>}<p className="text-[10px] text-slate-400">Generation-bound local evidence; quest level is separate from existing academy XP and money.</p></article>:<p>Current identity is no longer available. Select again.</p>;})()}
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
            {worldTab==='conversation'&&<CitizenCognitionPanel/>}
            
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
        shadows={worldMode?worldShadowSize>0:effective.shadowQuality !== "off"}
        camera={viewportCamera}
        dpr={worldMode?Math.max(.5,worldDpr(worldStereoEnabled?"native":worldResolution, typeof window === "undefined" ? 1 : window.devicePixelRatio)*(!worldStereoEnabled&&worldAdaptive&&worldResolution!=="native"?worldResources.resolution_scale_ceiling:1)):qualityDpr(effective.quality)}
        gl={{ antialias: effective.quality !== "preview" && !(worldMode&&clientGraphics?.resolution==="performance"), alpha: true, powerPreference: "high-performance", precision: "highp" }}
        onCreated={({ gl }) => {
          gl.outputColorSpace = THREE.SRGBColorSpace;
          gl.toneMapping = THREE.ACESFilmicToneMapping;
          gl.toneMappingExposure = qualityToneExposure(effective.quality);
          gl.shadowMap.enabled = worldMode?worldShadowSize>0:effective.shadowQuality !== "off";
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
        {!worldMode&&(!personalScene||personalScene==="portrait")&&<SceneBackground url={effective.backgroundUrl} type={effective.backgroundType} />}

        {/* High-end local production lighting rig.  Body/skin/suit readability takes priority over VFX glow. */}
        {!worldMode&&<><hemisphereLight args={["#f7fcff", "#04060a", cinematicViewport ? 1.58 : highViewport ? 1.42 : 1.18]} />
        <ambientLight intensity={cinematicViewport ? 1.06 : highViewport ? 0.96 : 0.72} color="#dffbff" />
        <directionalLight
          castShadow
          position={[1.15, 3.6, 4.8]}
          intensity={personalScene&&personalScene!=="portrait"?2.1:cinematicViewport ? 3.65 : highViewport ? 3.1 : 2.3}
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
            {worldMode ? <AvatarWorld renderBudget={worldRenderBudget} contactScreen={worldTablet?<WorldContactTablet webcam={homeWebcam}/>:undefined} onHomeEnter={goInside} shadowSize={worldShadowSize} materialURLs={showWorldMaterials?worldRealism.urls:undefined} firstPerson={worldFirstPerson} visionYaw={worldVisionYaw} visionSelection={worldInspection} visionInspectTerrain={visionInspectTerrain&&!worldMenu} visionScanRequest={visionScanRequest} onVisionCapture={receiveVisionCapture} onSurveyView={considerOrbitSurvey} inspectedCitizen={worldInspection?.kind==="citizen"?worldInspection:undefined} followCitizen={followCitizen} onFollowCitizen={setFollowCitizen} randomTronDrills={randomTronDrills} trafficPolicy={worldTrafficPolicy} inspectionOnly={inspectionOnly} onInspect={inspectWorld} sprint={worldSprint} cutaway={worldCutaway||undefined} showLabels={worldLabels&&!worldStereoTest} environment={worldProfile?.environment??undefined} construction={worldProfile?.construction??undefined} policy={worldPolicy} policySource={worldProfile?.autonomy?"CORE policy":"local policy"} onStats={worldMenu||worldFirstPerson?setWorldStats:undefined} onPopulation={observePopulation} riderSupported={Boolean(rigStatus?.riderSupported && rigStatus.assetUrl===activeModelUrl)} proxyCount={effective.quarantineProxyCount} paused={worldPause.worldPaused} avatarPaused={worldPause.avatarPaused} onMount={setWorldRiding} locate={worldLocate} onActivity={setCitizenActivity} autonomous={worldAuto} follow={worldFollow} manual={worldManual} travel={worldTravel} onMoving={setWorldMoving} onStatus={setWorldStatus} onEncounter={greetWorld}
              guest={effective.guestModelUrl ? <React.Suspense fallback={null}><GltfAvatar url={effective.guestModelUrl} expression="neutral" pose="stand" useRuntimeStage={false} avatarOffsetY={0} worldHeight={WORLD_HUMAN_HEIGHT} materialMode="balanced"/></React.Suspense>:undefined}>
              <React.Suspense fallback={<Html center><span className="whitespace-nowrap rounded bg-slate-950/90 px-2 py-1 text-xs text-cyan-100">Loading AgentX mesh…</span></Html>}>{primaryMesh}</React.Suspense>
            </AvatarWorld> : personalScene&&personalScene!=="portrait"?<PersonalStage observerSeatRequest={observerSeatRequest} scene={homeRoomOverride??personalScene} scanRequest={visionScanRequest} onScan={receiveVisionCapture} onSurvey={considerHomeSurvey} manualKeys={homeKeys} selfPreviewCanvas={selfPreviewCanvas} onSelfPreview={setSelfPreviewActive} onDomestic={setDomesticUI} firstPerson={homeVR} webcam={homeWebcam} exitRequest={homeExitRequest} onExit={goOutside} position={homePos} onRoom={setActualRoom} remSleep={effective.currentAction==="rem_sleep"} studyActive={/^(research|researching|studying|learning|deep_learning)$/.test(effective.currentAction??"")} paused={worldPause.worldPaused||effective.embodiment?.motion?.context==="paused"} floor={effective.avatarOffsetY??-.08} activity={personalOverride?.activity??selfStudio?.personal?.activity??"idle"} ambient={!personalOverride&&selfStudio?.personal?.ambient===true} request={personalOverride?.request??personalRequest} motion={personalMotion} setPhase={setPersonalPhase} mirror={mirror}>{primaryMesh}</PersonalStage>:primaryMesh}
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

        {!worldMode && (!personalScene||personalScene==="portrait") && effective.shadowQuality !== "off" && (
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
        {(!worldMode?!(personalScene&&personalScene!=="portrait"&&homeVR):!worldFirstPerson)&&<ViewportOrbitControls world={worldMode} mesh={safeRenderMode==="gltf_model"} pan={safeRenderMode==="gltf_model"&&(!worldMode||(!worldFollow&&!followCitizen))} focusRequest={worldMode?undefined:faceFocusRequest} focusPoint={()=>{const p=homePos.current,home=!!personalScene&&personalScene!=="portrait",seated=["reading","watching","sitting","eating","working"].includes(personalPhase);return {target:new THREE.Vector3(home?p.x:0,(effective.avatarOffsetY??-.08)+(home?(seated?2.03:2.65):2.65),home?p.z:0),yaw:home?p.yaw:0};}} />}
        {safeRenderMode==="gltf_model"&&activeModelUrl&&selfStudio&&<SpatialWitnessReader surface={worldMode?"world":personalScene&&personalScene!=="portrait"?"home":"portrait"} embodied={worldMode?worldFirstPerson:!!personalScene&&personalScene!=="portrait"&&homeVR}/>}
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
      <div hidden={worldMode||!selfPreviewActive} className="pointer-events-none absolute bottom-12 left-2 z-20 max-w-[38%] overflow-hidden rounded border border-cyan-400/50 bg-slate-950/90 shadow-lg">
        <canvas ref={selfPreviewCanvas} width={320} height={180} className="block w-full" aria-label="Live virtual desk camera showing Sarah"/>
        <div className="px-2 py-1 text-[10px] text-cyan-100">Sarah · Virtual camera</div>
      </div>
      {!worldMode&&!homeVR&&safeRenderMode==="gltf_model"&&<button title="Zoom to face; right-drag or Shift-drag to pan vertically" className="absolute right-2 top-2 z-20 rounded border border-cyan-500/50 bg-slate-950/85 px-2 py-1 text-xs text-cyan-100" onClick={()=>setFaceFocusRequest(v=>v+1)}>Face focus</button>}
      {!worldMode&&homeVR&&personalScene&&personalScene!=="portrait"&&<div className="pointer-events-none absolute inset-0 z-20 overflow-hidden text-[11px] leading-snug text-cyan-100">
        <div className="absolute left-1/2 top-1/2 h-6 w-6 -translate-x-1/2 -translate-y-1/2 rounded-full border border-cyan-300/60"><span className="absolute left-1/2 top-1/2 h-1 w-1 -translate-x-1/2 -translate-y-1/2 rounded-full bg-cyan-200"/></div>
        <div className="absolute left-2 top-2 max-w-[min(22rem,90%)] rounded-md border border-cyan-400/40 bg-slate-950/90 px-2 py-1.5 shadow-lg">
          <div className="font-semibold tracking-wide text-cyan-200">SARAH · HOME VISION</div>
          <p>{actualRoom??"Hall"} · {personalPhase}</p><p className="tabular-nums">{homeEye?worldVisionHeading(homeEye.yaw)+" · X "+homeEye.eye.x.toFixed(1)+" / Y "+homeEye.eye.y.toFixed(1)+" / Z "+homeEye.eye.z.toFixed(1):"Waiting for eye telemetry"}</p>
          <button className="pointer-events-auto rounded border border-cyan-500/50 px-2 py-1" disabled={!localVisionScan||visionBusy} onClick={()=>requestVisionScan(undefined,"home")}>{visionBusy?"Scanning…":"Scan now"}</button>
          <p>{visionScan?.status||"Automatic local survey of new viewpoints"}</p>
        </div>
        <div className="pointer-events-auto absolute bottom-12 right-2 grid grid-cols-3 gap-1 rounded bg-slate-950/85 p-1" aria-label="Home first-person movement">
          {(["","w","","a","s","d"] as const).map((key,i)=>key?<button type="button" key={i} aria-label={key==="w"?"Walk forward":key==="s"?"Walk backward":key==="a"?"Walk left":"Walk right"} disabled={sharedPaused} className="min-h-9 min-w-9 touch-none rounded border border-cyan-500/40" onPointerDown={e=>{e.preventDefault();e.currentTarget.setPointerCapture(e.pointerId);homeKeys.current.add(key);}} onPointerUp={()=>homeKeys.current.delete(key)} onPointerCancel={()=>homeKeys.current.delete(key)} onLostPointerCapture={()=>homeKeys.current.delete(key)}>{({w:"↑",a:"←",s:"↓",d:"→"})[key]}</button>:<span key={i}/>)}
        </div>
        {visionScan?.capture?.surface==="home"&&visionScan.result&&<div className="absolute right-2 top-24 max-w-[48%] max-h-[60%] overflow-auto rounded border border-cyan-500/40 bg-slate-950/90 p-2"><b>Local SOBJE · {visionScan.result.method==="model"?"detector":"pixel regions"}</b><div className="relative"><img src={visionScan.capture.dataUrl} alt="Sanitized local synthetic observation" className="w-full"/>{visionScan.result.targets.slice(0,8).map(t=><span key={t.id} className="absolute border border-cyan-300 text-[9px] text-white" style={{left:`${t.bbox[0]*100}%`,top:`${t.bbox[1]*100}%`,width:`${(t.bbox[2]-t.bbox[0])*100}%`,height:`${(t.bbox[3]-t.bbox[1])*100}%`}}>{t.id}</span>)}</div>{visionScan.result.targets.slice(0,8).map(t=><p key={t.id}>{t.id} · {t.label} · {t.color}{visionScan.result?.method==="pixel_regions"&&<span className="block text-cyan-200">{sceneHintsForRegion(t.bbox,visionScan.capture?.sceneHints??[]).join(", ")}</span>}</p>)}<button className="pointer-events-auto rounded border px-2 py-1" onClick={()=>setVisionScan({status:""})}>Dismiss</button></div>}
      </div>}
      {worldMode&&worldFirstPerson&&!worldMenu&&!worldStereoTest&&<WorldVisionCockpit stats={worldStats} selection={worldInspection} inspectTerrain={visionInspectTerrain} onMode={()=>setVisionInspectTerrain(v=>!v)} onClear={()=>setWorldInspection(null)} onAsk={askCitizen} onQuestion={askWorldQuestion} onTravel={travelTo} onTrial={runTrafficTrial} scan={visionScan} onScan={()=>requestVisionScan()} onDismiss={cancelVisionScan} busy={visionBusy} localScan={localVisionScan}/>}
      {worldMode&&worldFirstPerson&&!worldMenu&&!worldStereoTest&&<div className="pointer-events-none absolute inset-x-0 bottom-0 z-20 flex flex-wrap items-end justify-between gap-2 p-2 text-xs text-cyan-100">
        <div className="rounded bg-slate-950/85 px-2 py-1">{worldStats?.embodiment?.mode==="vehicle"?"Driving · WASD / arrows · "+(worldStats.embodiment.reason??""):worldStats?.embodiment?.mode==="interior"?"Inside · "+(worldStats.embodiment.floor===-1?"Basement / parking":"Floor "+((worldStats.embodiment.floor??0)+1)):"Embodied eye view · Drag down to see your body · WASD / arrows"}</div>
        <div className="pointer-events-auto flex gap-1 flex-wrap rounded bg-slate-950/85 p-1" aria-label="Physical interactions">
          {([["drive-board","Enter car"],["drive-exit","Park / exit"],["interior-enter","Enter building"],["interior-exit","Exit building"],["interior-up","Stairs up"],["interior-down","Stairs down"],["garage-open","Open garage"],["garage-close","Close garage"],["garage-take-compact","Take compact"],["garage-take-utility","Take utility"],["garage-take-van","Take van"]] as const).filter(([key])=>worldStats?.embodiment?.mode==="vehicle"?key==="drive-exit":worldStats?.embodiment?.mode==="interior"?(key.startsWith("interior-")&&key!=="interior-enter"||worldStats.embodiment.floor===-1&&key.startsWith("garage-")):key==="drive-board"||key==="interior-enter").map(([key,label])=><button key={key} type="button" disabled={sharedPaused||inspectionOnly} className="rounded border border-cyan-500/40 px-2 py-1" onClick={()=>{clearWorldKeys();setWorldAuto(false);travelTo(key);containerRef.current?.focus({preventScroll:true});}}>{label}</button>)}
        </div>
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
