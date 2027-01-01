import type { ThemeOption } from '@/types/sarah';
import { resolveThemeScene, type ThemeSceneId } from './themeScenes';
import { getApiBase } from './config';

const files: Record<ThemeSceneId, string> = {
  dark: 'Dark_Theme.css', light: 'Light_Theme.css', matrix: 'Matrix_Theme.css', tron: 'Tron.css',
  hal2000: 'HAL2000_Theme.css', skynet: 'Skynet_Theme.css', vibrant: 'Vibrant_Theme.css', wargames: 'WarGames_Theme.css', hacktheplanet: 'HackThePlanet_Theme.css',
};

let requestGeneration = 0;
let pending: HTMLLinkElement | undefined;

/** A failed or superseded stylesheet must not remove the working theme. */
export function applyThemeStyles(themeId: string, themes: readonly ThemeOption[]) {
  const scene = resolveThemeScene(themeId);
  const theme = themes.find(t => t.id === themeId);
  const filename = scene ? files[scene] : theme?.filename;
  if (!filename || !/^[A-Za-z0-9][A-Za-z0-9_. -]{0,127}\.css$/i.test(filename) || filename.includes('..')) return;
  const href = scene ? `/themes/${encodeURIComponent(filename)}` : `${getApiBase()}/api/data/mods/themes/${encodeURIComponent(filename)}`;
  const old = document.getElementById('sarah-theme-css') as HTMLLinkElement | null;
  const generation = ++requestGeneration;
  pending?.remove(); pending = undefined;
  if (old?.getAttribute('href') === href) { document.documentElement.setAttribute('data-theme', themeId); return; }
  const link = document.createElement('link');
  link.rel = 'stylesheet'; link.setAttribute('href', href); link.media = 'not all';
  pending = link;
  link.onload = () => {
    if (generation !== requestGeneration) { link.remove(); return; }
    old?.remove(); link.id = 'sarah-theme-css'; link.media = 'all'; pending = undefined;
    document.documentElement.setAttribute('data-theme', themeId);
  };
  link.onerror = () => { link.remove(); if (generation === requestGeneration) pending = undefined; };
  document.head.appendChild(link);
}
