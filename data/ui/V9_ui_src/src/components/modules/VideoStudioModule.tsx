import { useRef, useState } from 'react';
import { Video, Loader2, Sparkles, Download, Trash2, X, Play, Plus, Image, Music, Mic, Square } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Textarea } from '@/components/ui/textarea';
import { Progress } from '@/components/ui/progress';
import { api } from '@/lib/api';
import { toast } from 'sonner';
import { useSarahStore } from '@/stores/useSarahStore';
import { useCreativeCacheStore, type CachedItem } from '@/stores/useCreativeCacheStore';
import { usePreviewStore } from '@/stores/usePreviewStore';
import { cn } from '@/lib/utils';

export function VideoStudioModule() {
  const [prompt, setPrompt] = useState('');
  const [engine,setEngine]=useState<'compose'|'wan_vace'>('compose');
  const [quality,setQuality]=useState<'preview'|'standard'>('preview');
  const [isGenerating, setIsGenerating] = useState(false);
  const [progress, setProgress] = useState(0);
  const [selectedItems, setSelectedItems] = useState<string[]>([]);
  const generationAbortRef = useRef<AbortController | null>(null);
  const currentJobIdRef = useRef<string | null>(null);
  
  const addMessage = useSarahStore((s) => s.addMessage);
  const { items, addItem, removeItem, clearModule, downloadItem } = useCreativeCacheStore();
  const { showVideo } = usePreviewStore();
  const videoItems = items.video;
  
  // Available items from other modules for stacking
  const imageItems = items.image;
  const musicItems = items.music;
  const voiceItems = items.voice;
  const allSourceItems = [...imageItems, ...musicItems, ...voiceItems];

  const toggleSelectItem = (id: string) => {
    setSelectedItems((prev) =>
      prev.includes(id) ? prev.filter((i) => i !== id) : [...prev, id]
    );
  };

  const getItemIcon = (type: string) => {
    switch (type) {
      case 'image': return Image;
      case 'music': return Music;
      case 'voice': return Mic;
      default: return Video;
    }
  };

  const handleGenerate = async () => {
    if (!prompt.trim() && selectedItems.length === 0) {
      toast.error('Please enter a prompt or select items to combine');
      return;
    }

    if(engine==="wan_vace" && (!prompt.trim() || selectedItems.length>1 || selectedItems.some(id=>allSourceItems.find(i=>i.id===id)?.type!=="image"))){
      toast.error("Wan requires a prompt and at most one reference image.");return;
    }
    setIsGenerating(true);
    setProgress(0);
    const controller = new AbortController();
    const jobId = api.media.createJobId('video');
    generationAbortRef.current = controller;
    currentJobIdRef.current = jobId;

    // Log to chat
    const stackInfo = selectedItems.length > 0 ? ` (stacking ${selectedItems.length} items)` : '';
    addMessage({
      role: 'user',
      content: `[Video Generation] ${prompt || 'Combining selected items'}${stackInfo}`,
    });

    const progressInterval = setInterval(() => {
      setProgress((prev) => Math.min(prev + 3, 90));
    }, 1000);

    try {
      const parts=new FormData();
      const sourceItems = await Promise.all(selectedItems.map(async (id,index) => {
        const item = allSourceItems.find(source => source.id === id);
        if (!item) throw new Error("Selected source is no longer available");
        if (item.url?.startsWith("/api/media/job/download?")) {
          const params = new URLSearchParams(item.url.split("?")[1]);
          const srcJob = params.get("job_id"), filename = params.get("filename");
          if (srcJob && filename) return { type: item.type, job_id: srcJob, filename };
        }
        if (!(item.blob instanceof Blob) || item.blob.size < 1) throw new Error("Selected item needs a verified local artifact or nonempty cached file");
        const suffixes: Record<string, string> = { "image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp", "audio/wav": ".wav", "audio/x-wav": ".wav", "audio/mpeg": ".mp3", "audio/ogg": ".ogg", "audio/flac": ".flac", "audio/mp4": ".m4a" };
        const suffix = suffixes[item.blob.type];
        if (!suffix) throw new Error("Selected item format is not supported by the local compositor");
        if (controller.signal.aborted) throw controller.signal.reason;
        const field="source_"+index;
        parts.append(field,item.blob,field+suffix);
        return {type:item.type,upload_field:field,suffix};
      }));
      const body={job_id:jobId,kind:"video",prompt:prompt.trim(),source_items:sourceItems,...(engine==="wan_vace"?{video:{engine,quality}}:{})};
      const response = sourceItems.some(row=>"upload_field" in row)
        ? await api.media.renderFileVideo(body,parts,controller.signal)
        : engine==="wan_vace" ? await api.media.renderWanVideo(body,controller.signal) : await api.proxy.call('/api/media/job/render',{method:'POST',signal:controller.signal,timeoutMs:240000,body});

      clearInterval(progressInterval);

      if ((response as any)?.ok === false || (response as any)?.fallback) {
        throw new Error((response as any)?.error || 'video_backend_unavailable');
      }
      const artifact = (response as any)?.result?.artifacts?.[0] || (response as any)?.artifact;
      const returnedJobId = (response as any)?.result?.job_id || (response as any)?.job_id;
      const resultUrl = (response as any)?.url || (response as any)?.video_url ||
        (returnedJobId && artifact?.filename ? `/api/media/job/download?job_id=${encodeURIComponent(returnedJobId)}&filename=${encodeURIComponent(artifact.filename)}` : undefined);
      if (!resultUrl) {
        throw new Error('video_generation_returned_no_artifact');
      }
      setProgress(100);

      const itemId = addItem('video', {
        type: 'video',
        prompt: prompt.trim() || 'Stacked composition',
        url: resultUrl,
        metadata: { sourceItems: selectedItems },
      });

      // Show in preview surface
      if (resultUrl) {
        showVideo(itemId, resultUrl);
      }

      addMessage({
        role: 'assistant',
        content: `[Video Generated] Created video${stackInfo}`,
      });

      toast.success('Video composition exported!');
      setPrompt('');
      setSelectedItems([]);
    } catch (error) {
      clearInterval(progressInterval);
      if (controller.signal.aborted) {
        addMessage({
          role: 'assistant',
          content: `[Video Stopped] Video generation was stopped before an artifact was created.`,
        });
        toast.info('Video generation stopped.');
        return;
      }
      console.error('[VideoStudioModule] Generation failed:', error);

      addMessage({
        role: 'assistant',
        content: `[Video Unavailable] Video generation failed or backend capability is unavailable${stackInfo}`,
      });

      toast.error(error instanceof Error ? error.message : 'Video generation unavailable or failed.');
    } finally {
      if (generationAbortRef.current === controller) generationAbortRef.current = null;
      if (currentJobIdRef.current === jobId) currentJobIdRef.current = null;
      setIsGenerating(false);
      setProgress(0);
    }
  };

  const handleStop = () => {
    const jobId = currentJobIdRef.current;
    if (jobId) {
      void api.media.cancelJob(jobId, 'video', 'ui_stop_requested').catch(() => undefined);
    }
    generationAbortRef.current?.abort(new Error('Video generation stopped by user'));
  };

  return (
    <div className="p-3 space-y-3">
      <div className="flex gap-2">
        <Button size="sm" disabled={isGenerating} variant={engine==="compose"?"default":"outline"} onClick={()=>{setEngine("compose");setSelectedItems([]);}}>Timeline editor</Button>
        <Button size="sm" disabled={isGenerating} variant={engine==="wan_vace"?"default":"outline"} onClick={()=>{setEngine("wan_vace");setSelectedItems([]);}}>Wan AI video</Button>
      </div>
      {engine==="wan_vace" && <div className="text-xs space-y-1"><label>Quality <select className="bg-background border rounded p-1" disabled={isGenerating} value={quality} onChange={e=>setQuality(e.target.value==="standard"?"standard":"preview")}><option value="preview">Preview · 17 frames</option><option value="standard">Standard · 33 frames</option></select></label><p className="text-muted-foreground">Local video diffusion. Optional single reference image. Generation can take several minutes.</p></div>}
      {/* Source Items Selector */}
      {allSourceItems.length > 0 && (
        <div className="space-y-1.5">
          <span className="text-xs text-muted-foreground">Stack items (optional)</span>
          <div className="flex flex-wrap gap-1.5 max-h-20 overflow-y-auto">
            {allSourceItems.filter(item=>engine==="compose"||item.type==="image").slice(0, 8).map((item) => {
              const Icon = getItemIcon(item.type);
              const isSelected = selectedItems.includes(item.id);
              return (
                <button
                  key={item.id}
                  onClick={() => toggleSelectItem(item.id)}
                  className={cn(
                    "flex items-center gap-1 px-2 py-1 rounded text-xs transition-colors",
                    isSelected
                      ? "bg-primary text-primary-foreground"
                      : "bg-sidebar-accent hover:bg-sidebar-accent/80"
                  )}
                >
                  <Icon className="h-3 w-3" />
                  <span className="truncate max-w-[60px]">{item.prompt.slice(0, 15)}</span>
                </button>
              );
            })}
          </div>
        </div>
      )}

      {/* Prompt */}
      <Textarea
        value={prompt}
        onChange={(e) => setPrompt(e.target.value)}
        placeholder="Describe the video or leave empty to combine selected items..."
        className="min-h-[60px] text-sm bg-sidebar-accent border-sidebar-border resize-none"
      />

      {/* Generate Button */}
      <Button
        onClick={isGenerating ? handleStop : handleGenerate}
        disabled={!isGenerating && !prompt.trim() && selectedItems.length === 0}
        className="w-full h-8 text-sm"
      >
        {isGenerating ? (
          <>
            <Square className="h-3 w-3 mr-1.5" />
            Stop Video
          </>
        ) : (
          <>
            <Sparkles className="h-3 w-3 mr-1.5" />
            Generate Video
          </>
        )}
      </Button>

      {/* Progress */}
      {isGenerating && (
        <div className="space-y-1">
          <Progress value={engine==="wan_vace"?undefined:progress} className="h-1" />
          <p className="text-xs text-muted-foreground text-center">{engine==="wan_vace"?"Rendering locally…":progress+"%"}</p>
        </div>
      )}

      {/* Render Jobs / Cached Videos */}
      {videoItems.length > 0 && (
        <div className="space-y-2">
          <div className="flex items-center justify-between">
            <span className="text-xs text-muted-foreground">Render Jobs</span>
            <Button
              variant="ghost"
              size="sm"
              className="h-6 text-xs text-destructive"
              onClick={() => clearModule('video')}
            >
              <Trash2 className="h-3 w-3 mr-1" />
              Clear
            </Button>
          </div>
          <div className="space-y-1.5 max-h-32 overflow-y-auto">
            {videoItems.map((item) => (
              <div
                key={item.id}
                className="flex items-center gap-2 p-2 rounded bg-sidebar-accent/50 group"
              >
                <div className="w-8 h-8 rounded bg-secondary flex items-center justify-center shrink-0">
                  <Video className="h-4 w-4 text-muted-foreground" />
                </div>
                <div className="flex-1 min-w-0">
                  <p className="text-xs truncate">{item.prompt}</p>
                  <p className="text-[10px] text-muted-foreground">
                    {item.url ? 'Ready' : 'Unavailable'}
                  </p>
                </div>
                <div className="flex gap-1 opacity-0 group-hover:opacity-100 transition-opacity">
                  <Button
                    variant="ghost"
                    size="icon"
                    className="h-6 w-6"
                    onClick={() => downloadItem('video', item.id)}
                  >
                    <Download className="h-3 w-3" />
                  </Button>
                  <Button
                    variant="ghost"
                    size="icon"
                    className="h-6 w-6 text-destructive"
                    onClick={() => removeItem('video', item.id)}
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
