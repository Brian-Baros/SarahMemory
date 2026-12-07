import type { WindowId } from '@/stores/useWindowStore';

// Display text only. Never use these strings to route requests or grant authority.
export const FEATURE_GUIDANCE: Record<WindowId, {title: string; description: string}> = {
  chat: {title:'Talk to Sarah',description:'Type or speak a question, attach a file, or ask for help.'},
  history: {title:'Chat history',description:'Find and reopen previous conversations. Use the date search to narrow results.'},
  files: {title:'My files',description:'Browse folders and select a file to see available actions. Review changes before deleting anything.'},
  research: {title:'Search & research',description:'Enter a web address. Read the extracted page or use Live Browser to open the original site.'},
  studio: {title:'Create something',description:'Choose an image, music, video or other creative tool, then describe what you want.'},
  avatar: {title:'See Sarah',description:'Choose the avatar or desktop view. Camera, microphone and voice controls show their requested state.'},
  sarahnet: {title:'Connections',description:'Use Messages, Calls or Files for communication. Worlds, Nodes and Fabric show network information.'},
  media: {title:'Media player',description:'Select a saved creative output to play or view it. Supported media appears in the library.'},
  dlengine: {title:'AI models',description:'Review model availability, learning and jobs. Model and training changes require the existing permissions.'},
  'device-manager': {title:'Devices',description:'Choose a device category, then select a device. Some detected devices are read-only or not ready to control.'},
  smugcc: {title:'Task permissions',description:'Review and validate task contracts. A valid contract does not grant execution permission.'},
  nailde: {title:'Build an app',description:'Describe an idea, create a draft, test it and review any required approval.'},
  terminal: {title:'Command center',description:'Review terminal or AI task requests. Commands remain backend-gated; do not run commands you do not understand.'},
  addons: {title:'Apps & add-ons',description:'Choose an installed app to open it, or review its permissions and available actions.'},
  settings: {title:'Settings',description:'Choose Look for themes and wallpaper, Voice for speech, or Devices for hardware settings.'},
};
export function featurePresentation(id: string, fallback: string, mode?: string): string {
  return (!mode || mode === 'simple') && Object.prototype.hasOwnProperty.call(FEATURE_GUIDANCE,id) ? FEATURE_GUIDANCE[id as WindowId].title : fallback;
}
