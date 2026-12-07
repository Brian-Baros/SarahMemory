// SarahMemory WebUI Type Definitions

export interface Message {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  timestamp: Date;
  attachments?: Attachment[];
  response_type?: string;
  chips?: any[];
  actions?: any[];
  pending_action_id?: string | null;
  mission_id?: string | null;
  task_id?: string;
  task?: Record<string, any>;
  tasks?: Record<string, any>[];
  pending_actions?: Record<string, any>[];
  capability?: Record<string, any>;
  images?: any[];
  meta?: Record<string, any>;
}

export interface Attachment {
  id: string;
  name: string;
  type: string;
  url?: string;
  size?: number;
}

export interface ChatThread {
  id: string;
  title: string;
  preview: string;
  timestamp: Date;
  messageCount: number;
}

export interface Contact {
  id: string;
  name: string;
  address?: string;
  phone?: string;
  email?: string;
  notes?: string;
  avatar?: string;
  status?: 'online' | 'offline' | 'busy' | 'away';
}

export interface Reminder {
  id: string;
  title: string;
  description?: string;
  dueDate: Date;
  completed: boolean;
  repeat?: 'none' | 'daily' | 'weekly' | 'monthly';
  priority?: 'low' | 'medium' | 'high';
}

export interface VoiceOption {
  id: string;
  name: string;
  language?: string;
  gender?: 'male' | 'female' | 'neutral';
}

export interface ThemeOption {
  id: string;
  name: string;
  filename: string;
}

export interface MediaState {
  webcamEnabled: boolean;
  microphoneEnabled: boolean;
  voiceEnabled: boolean;
  screenMode: 'avatar_2d' | 'avatar_3d' | 'desktop_mirror' | 'media' | 'idle';
}

export interface SystemStatus {
  local: boolean;
  web: boolean;
  api: boolean;
  network: boolean;
  mode: string;
}

export type DesktopShortcutKind = 'app' | 'trash' | 'url' | 'custom';

export interface DesktopShortcut {
  id: string;
  label: string;
  kind: DesktopShortcutKind;
  windowId?: string;
  url?: string;
  icon?: string;
}

export interface DesktopShortcutPosition {
  x: number;
  y: number;
}

export interface Settings {
  selectedVoice: string;
  selectedTheme: string;
  autoSpeak: boolean;
  soundEffects: boolean;
  notifications: boolean;
  mode?: string;
  advancedStudioMode?: boolean;
  uiMode?: 'simple' | 'operator' | 'engineer';
  localOnlyMode?: boolean;
  wallpaperUrl?: string;
  themeWallpaperOverride?: boolean;
  themeSceneAnimated?: boolean;
  themeSceneLiveActivity?: boolean;
  themeSceneSound?: boolean;
  themeSceneLearning?: boolean;
  themeSceneRememberLearning?: boolean;
  themeSceneVolume?: number;
  themeSceneSeed?: number;
  themeSceneIntensity?: 'low' | 'medium' | 'high';
  themeSceneReduceMotion?: boolean;
  themeScenePauseOnBattery?: boolean;
  themeScenePauseCovered?: boolean;
  avatarModelQuality?: "auto" | "low" | "high";
  avatarBackgroundMode?: "light" | "matrix" | "tron" | "dark" | "skynet" | "hal2000" | "vibrant" | "wargames" | "hacktheplanet" | "none" | "custom" | "media";
  wallpaperMode?: 'cover' | 'contain' | 'stretch' | 'tile' | 'center';
  panelTransparency?: 'solid' | 'glass' | 'translucent';
  backgroundBrightness?: number;
  backgroundOverlay?: number;
  backgroundBlur?: number;
  panelOpacity?: number;
  shellDensity?: 'compact' | 'comfortable' | 'operator';
  activeWorkspace?: 'chat' | 'research' | 'operator' | 'engineer' | 'media';
  desktopShortcuts?: DesktopShortcut[];
  desktopShortcutPositions?: Record<string, DesktopShortcutPosition>;
  worldMusicEnabled?: boolean;
  worldAmbientEnabled?: boolean;
  lightThemeMusicEnabled?: boolean;
  worldEffectsEnabled?: boolean;
  worldMusicStyle?: "adaptive"|"ambient"|"energetic"|"cinematic"|"electronic"|"retro"|"gothic"|"industrial"|"percussive"|"orchestral"|"hybrid"|"random";
  worldMusicPace?: "auto"|"slow"|"medium"|"fast";
  lightWorldRunning?: boolean;
  worldMusicVolume?: number;
  worldEffectsVolume?: number;
  masterVolume?: number;
  outputVolume?: number;
  inputVolume?: number;
  bassLevel?: number;
  trebleLevel?: number;
  balance?: number;
  spatialAudio?: boolean;
  noiseSuppression?: boolean;
  manualClockDate?: string;
  manualClockTime?: string;
  manualClockTimezone?: string;
}
