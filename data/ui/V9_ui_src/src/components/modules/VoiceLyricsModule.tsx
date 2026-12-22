import { useRef, useState } from 'react';
import { Mic, Loader2, Sparkles, Download, Trash2, X, Play, Pause, Square } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Textarea } from '@/components/ui/textarea';
import { Progress } from '@/components/ui/progress';
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select';
import { api } from '@/lib/api';
import { toast } from 'sonner';
import { useSarahStore } from '@/stores/useSarahStore';
import { useCreativeCacheStore } from '@/stores/useCreativeCacheStore';
import { usePreviewStore } from '@/stores/usePreviewStore';

type VoiceMode = 'tts' | 'lyrics';

export function VoiceLyricsModule() {
  const [mode, setMode] = useState<VoiceMode>('tts');
  const [text, setText] = useState('');
  const [isGenerating, setIsGenerating] = useState(false);
  const [progress, setProgress] = useState(0);
  const [playingId, setPlayingId] = useState<string | null>(null);
  const generationAbortRef = useRef<AbortController | null>(null);
  const currentJobIdRef = useRef<string | null>(null);
  const currentModeRef = useRef<VoiceMode>('tts');
  
  const addMessage = useSarahStore((s) => s.addMessage);
  const voices = useSarahStore((s) => s.voices);
  const settings = useSarahStore((s) => s.settings);
  const { items, addItem, removeItem, clearModule, downloadItem } = useCreativeCacheStore();
  const { showAudio } = usePreviewStore();
  const voiceItems = items.voice;

  const handleGenerate = async () => {
    if (!text.trim()) {
      toast.error('Please enter text');
      return;
    }

    setIsGenerating(true);
    setProgress(0);
    const controller = new AbortController();
    const jobId = mode === 'lyrics' ? api.media.createJobId('lyrics') : null;
    generationAbortRef.current = controller;
    currentJobIdRef.current = jobId;
    currentModeRef.current = mode;

    const label = mode === 'tts' ? 'Voice TTS' : 'Lyrics to Song';

    // Log to chat
    addMessage({
      role: 'user',
      content: `[${label}] ${text.slice(0, 100)}${text.length > 100 ? '...' : ''}`,
    });

    const progressInterval = setInterval(() => {
      setProgress((prev) => Math.min(prev + 8, 90));
    }, 600);

    try {
      const endpoint = mode === 'tts' ? '/api/tts/speak' : '/api/media/job/render';
      const response = await api.proxy.call(endpoint, {
        method: 'POST',
        signal: controller.signal,
        timeoutMs: 180000,
        body: mode === 'tts'
          ? { text: text.trim(), voice: settings.selectedVoice }
          : { job_id: jobId, kind: 'music', prompt: text.trim(), lyrics: text.trim(), voice: settings.selectedVoice, output: { format: 'wav', filename: 'lyrics_song.wav' } },
      });

      clearInterval(progressInterval);

      if ((response as any)?.ok === false || (response as any)?.fallback) {
        throw new Error((response as any)?.error || 'voice_backend_unavailable');
      }
      const artifact = (response as any)?.result?.artifacts?.[0] || (response as any)?.artifact;
      const returnedJobId = (response as any)?.result?.job_id || (response as any)?.job_id;
      const audioUrl = (response as any)?.audio_url || (response as any)?.url ||
        (returnedJobId && artifact?.filename ? `/api/media/job/download?job_id=${encodeURIComponent(returnedJobId)}&filename=${encodeURIComponent(artifact.filename)}` : undefined);
      if (!audioUrl) {
        throw new Error('voice_generation_returned_no_artifact');
      }
      setProgress(100);

      const itemId = addItem('voice', {
        type: 'voice',
        prompt: text.trim(),
        url: audioUrl,
        metadata: { mode },
      });

      // Show in preview surface
      if (audioUrl) {
        showAudio(itemId, audioUrl);
      }

      addMessage({
        role: 'assistant',
        content: `[${label} Generated] Created audio from: "${text.slice(0, 50)}..."`,
      });

      toast.success(`${label} generated!`);
      setText('');
    } catch (error) {
      clearInterval(progressInterval);
      if (controller.signal.aborted) {
        addMessage({
          role: 'assistant',
          content: `[${label} Stopped] Generation was stopped before an artifact was created.`,
        });
        toast.info(`${label} stopped.`);
        return;
      }
      console.error('[VoiceLyricsModule] Generation failed:', error);

      addMessage({
        role: 'assistant',
        content: `[${label} Unavailable] Generation failed or backend capability is unavailable for: "${text.slice(0, 50)}..."`,
      });

      toast.error(`${label} unavailable or failed. No demo placeholder was created.`);
    } finally {
      if (generationAbortRef.current === controller) generationAbortRef.current = null;
      if (currentJobIdRef.current === jobId) currentJobIdRef.current = null;
      setIsGenerating(false);
      setProgress(0);
    }
  };

  const handleStop = () => {
    const jobId = currentJobIdRef.current;
    if (currentModeRef.current === 'tts') {
      void api.media.stopVoice(true).catch(() => undefined);
    } else if (jobId) {
      void api.media.cancelJob(jobId, 'music', 'ui_stop_requested').catch(() => undefined);
    }
    generationAbortRef.current?.abort(new Error('Voice generation stopped by user'));
  };

  const togglePlay = (id: string, url?: string) => {
    if (!url) {
      toast.info('Audio not available');
      return;
    }
    
    if (playingId === id) {
      setPlayingId(null);
    } else {
      setPlayingId(id);
      const audio = new Audio(url);
      audio.play();
      audio.onended = () => setPlayingId(null);
    }
  };

  return (
    <div className="p-3 space-y-3">
      {/* Mode Selector */}
      <Select value={mode} onValueChange={(v) => setMode(v as VoiceMode)}>
        <SelectTrigger className="h-8 text-xs bg-sidebar-accent border-sidebar-border">
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          <SelectItem value="tts" className="text-xs">Text to Speech (TTS)</SelectItem>
          <SelectItem value="lyrics" className="text-xs">Lyrics to Song</SelectItem>
        </SelectContent>
      </Select>

      {/* Text Input */}
      <Textarea
        value={text}
        onChange={(e) => setText(e.target.value)}
        placeholder={mode === 'tts' ? 'Enter text to speak...' : 'Enter song lyrics...'}
        className="min-h-[80px] text-sm bg-sidebar-accent border-sidebar-border resize-none"
      />

      {/* Generate Button */}
      <Button
        onClick={isGenerating ? handleStop : handleGenerate}
        disabled={!isGenerating && !text.trim()}
        className="w-full h-8 text-sm"
      >
        {isGenerating ? (
          <>
            <Square className="h-3 w-3 mr-1.5" />
            Stop {mode === 'tts' ? 'Speech' : 'Song'}
          </>
        ) : (
          <>
            <Sparkles className="h-3 w-3 mr-1.5" />
            Generate {mode === 'tts' ? 'Speech' : 'Song'}
          </>
        )}
      </Button>

      {/* Progress */}
      {isGenerating && (
        <div className="space-y-1">
          <Progress value={progress} className="h-1" />
          <p className="text-xs text-muted-foreground text-center">{progress}%</p>
        </div>
      )}

      {/* Cached Items */}
      {voiceItems.length > 0 && (
        <div className="space-y-2">
          <div className="flex items-center justify-between">
            <span className="text-xs text-muted-foreground">Session Cache</span>
            <Button
              variant="ghost"
              size="sm"
              className="h-6 text-xs text-destructive"
              onClick={() => clearModule('voice')}
            >
              <Trash2 className="h-3 w-3 mr-1" />
              Clear
            </Button>
          </div>
          <div className="space-y-1.5 max-h-32 overflow-y-auto">
            {voiceItems.slice(0, 5).map((item) => (
              <div
                key={item.id}
                className="flex items-center gap-2 p-2 rounded bg-sidebar-accent/50 group"
              >
                <Button
                  variant="ghost"
                  size="icon"
                  className="h-7 w-7 shrink-0"
                  onClick={() => togglePlay(item.id, item.url)}
                >
                  {playingId === item.id ? (
                    <Pause className="h-3 w-3" />
                  ) : (
                    <Play className="h-3 w-3" />
                  )}
                </Button>
                <div className="flex-1 min-w-0">
                  <p className="text-xs truncate">{item.prompt}</p>
                  <p className="text-[10px] text-muted-foreground capitalize">
                    {(item.metadata as any)?.mode || 'voice'}
                  </p>
                </div>
                <div className="flex gap-1 opacity-0 group-hover:opacity-100 transition-opacity">
                  <Button
                    variant="ghost"
                    size="icon"
                    className="h-6 w-6"
                    onClick={() => downloadItem('voice', item.id)}
                  >
                    <Download className="h-3 w-3" />
                  </Button>
                  <Button
                    variant="ghost"
                    size="icon"
                    className="h-6 w-6 text-destructive"
                    onClick={() => removeItem('voice', item.id)}
                  >
                    <X className="h-3 w-3" />
                  </Button>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
