import { create } from 'zustand';
import { getApiBase } from '@/lib/config';

// Session-based cache - cleared on tab/browser close (no persist)

export type CachedItemType = 'image' | 'music' | 'voice' | 'video';

export type UiAction = { type: string; payload?: any };

export interface CachedItem {
  id: string;
  type: CachedItemType;
  prompt: string;
  url?: string;
  blob?: Blob;
  preview?: string;
  createdAt: Date;
  metadata?: Record<string, any>;
}

export type ChatImageRequest = {
  id: string;
  prompt: string;
  status: 'running' | 'cancel_requested' | 'complete' | 'error' | 'unconfirmed';
  detail?: string;
};

interface CreativeCacheState {
  // Only a transient view of the canonical Chat-owned image job.
  chatImageRequest: ChatImageRequest | null;
  beginChatImage: (request: ChatImageRequest) => void;
  updateChatImage: (id: string, changes: Partial<Omit<ChatImageRequest, 'id' | 'prompt'>>) => void;
  // Cached items by module
  items: {
    image: CachedItem[];
    music: CachedItem[];
    voice: CachedItem[];
    video: CachedItem[];
  };
  
  // Add item to cache
  addItem: (type: CachedItemType, item: Omit<CachedItem, 'id' | 'createdAt'>) => string;
  
  // Remove single item
  removeItem: (type: CachedItemType, id: string) => void;
  
  // Clear items for a specific module
  clearModule: (type: CachedItemType) => void;
  
  // Reset entire stack (all modules)
  resetStack: () => void;
  
  // Get items for a module
  getItems: (type: CachedItemType) => CachedItem[];
  
  // Download item
  downloadItem: (type: CachedItemType, id: string) => void;

  // UI Control Bus hook
  applyUiAction: (action: UiAction) => boolean;
}


const generateId = () => Math.random().toString(36).slice(2, 11);

export const useCreativeCacheStore = create<CreativeCacheState>((set, get) => ({
  chatImageRequest: null,
  beginChatImage: request => set({chatImageRequest:request}),
  updateChatImage: (id,changes) => set(state => state.chatImageRequest?.id===id
    ? {chatImageRequest:{...state.chatImageRequest,...changes}} : {}),
  items: {
    image: [],
    music: [],
    voice: [],
    video: [],
  },
  
  addItem: (type, item) => {
    const id = generateId();
    const newItem: CachedItem = {
      ...item,
      id,
      type,
      createdAt: new Date(),
    };
    
    set((state) => ({
      items: {
        ...state.items,
        [type]: [newItem, ...state.items[type]],
      },
    }));
    
    return id;
  },
  
  removeItem: (type, id) => {
    set((state) => ({
      items: {
        ...state.items,
        [type]: state.items[type].filter((item) => item.id !== id),
      },
    }));
  },
  
  clearModule: (type) => {
    set((state) => ({
      items: {
        ...state.items,
        [type]: [],
      },
    }));
  },
  
  resetStack: () => {
    set({
      items: {
        image: [],
        music: [],
        voice: [],
        video: [],
      },
    });
  },
  
  getItems: (type) => get().items[type],
  
  applyUiAction: (action) => {
    const type = String(action?.type || "");
    const p = action?.payload || {};

    if (type === "creative.cache.add") {
      if (!p?.itemType) return false;
      const t = String(p.itemType) as CachedItemType;
      const item = { ...(p.item || {}) };
      if (t === 'image') {
        for (const key of ['url','preview'] as const) {
          if (typeof item[key] === 'string' && item[key].startsWith('/api/media/job/download?')) {
            item[key] = new URL(item[key], getApiBase() || window.location.origin).href;
          }
        }
      }
      get().addItem(t, item);
      return true;
    }

    if (type === "creative.cache.remove") {
      const t = String(p?.itemType || "") as CachedItemType;
      const id = String(p?.id || "");
      if (!t || !id) return false;
      get().removeItem(t, id);
      return true;
    }

    if (type === "creative.cache.clear") {
      const t = String(p?.itemType || "") as CachedItemType;
      if (!t) return false;
      get().clearModule(t);
      return true;
    }

    if (type === "creative.cache.reset") {
      get().resetStack();
      return true;
    }

    if (type === "creative.cache.download") {
      const t = String(p?.itemType || "") as CachedItemType;
      const id = String(p?.id || "");
      if (!t || !id) return false;
      get().downloadItem(t, id);
      return true;
    }

    return false;
  },

  downloadItem: (type, id) => {
    const item = get().items[type].find((i) => i.id === id);
    if (!item) return;
    
    const downloadUrl = item.url || (item.blob ? URL.createObjectURL(item.blob) : null);
    if (!downloadUrl) return;
    
    const extension = type === 'image' ? 'png' : type === 'music' ? 'mp3' : type === 'voice' ? 'mp3' : 'mp4';
    const filename = `${type}-${item.id}.${extension}`;
    
    const link = document.createElement('a');
    link.href = downloadUrl;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    
    // Cleanup blob URL if we created one
    if (item.blob && !item.url) {
      URL.revokeObjectURL(downloadUrl);
    }
  },
}));
