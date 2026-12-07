import type { ThemeOption } from '@/types/sarah';
import { resolveThemeScene, type ThemeSceneId } from './themeScenes';

const files: Record<ThemeSceneId, string> = {
  dark: 'Dark_Theme.css', light: 'Light_Theme.css', matrix: 'Matrix_Theme.css', tron: 'Tron.css',
  hal2000: 'HAL2000_Theme.css', skynet: 'Skynet_Theme.css', vibrant: 'Vibrant_Theme.css', wargames: 'WarGames_Theme.css', hacktheplanet: 'HackThePlanet_Theme.css',
};

/** Existing theme CSS contract, including backend-provided filenames and built-in aliases. */
export function applyThemeStyles(themeId: string, themes: readonly ThemeOption[]) {
  const scene = resolveThemeScene(themeId);
  const theme = themes.find(t => t.id === themeId);
  const filename = scene ? files[scene] : theme?.filename;
  if (!filename) return;
  const base = import.meta.env.VITE_API_BASE_URL || '';
  const href = !scene && base ? `${base}/api/data/mods/themes/${filename}` : `/themes/${filename}`;
  const old = document.getElementById('sarah-theme-css') as HTMLLinkElement | null;
  document.documentElement.setAttribute('data-theme', themeId);
  if (old?.getAttribute('href') === href) return;
  const link = document.createElement('link');
  link.id = 'sarah-theme-css'; link.rel = 'stylesheet'; link.href = href;
  if (old) old.replaceWith(link); else document.head.appendChild(link);
}
