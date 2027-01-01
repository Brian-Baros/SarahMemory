import { useState, useRef, useEffect, useCallback, useMemo, Suspense, Component, type ReactNode } from 'react';
import { Image, Upload, Loader2, Sparkles, Download, Trash2, X, Square, Maximize2, RefreshCw, FolderOpen, ScanEye, Copy } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Textarea } from '@/components/ui/textarea';
import { Progress } from '@/components/ui/progress';
import { api, generateCreativeImageJob, readCreativeReferenceFile, type ModelManagerStatus, type CreativeImageReference, type CreativeImageOutput } from '@/lib/api';
import { getApiBase } from '@/lib/config';
import { toast } from 'sonner';
import { useSarahStore } from '@/stores/useSarahStore';
import { useCreativeCacheStore } from '@/stores/useCreativeCacheStore';
import { usePreviewStore } from '@/stores/usePreviewStore';
import { Canvas } from '@react-three/fiber';
import { Bounds, OrbitControls, useGLTF } from '@react-three/drei';
import { cn } from '@/lib/utils';

type StudioOutput = {id:string;url:string;preview:string;thumbnail:string;prompt:string;filename:string;job_id?:string;relative_path?:string;created_at?:string;generation?:Record<string,any>;artifact_type?:string};
function localOutputUrl(value?: string): string {
  try {
    if (!value) return '';
    const base=new URL(getApiBase()||window.location.origin,window.location.origin);
    const u=new URL(value,base);
    if(u.origin!==base.origin||u.pathname!=='/api/media/job/download'||!u.searchParams.get('job_id')||!u.searchParams.get('filename'))return '';
    return u.href;
  } catch {return '';}
}


export function mergeStudioImageOutputs(library:CreativeImageOutput[],imageItems:ReturnType<typeof useCreativeCacheStore.getState>["items"]["image"]): StudioOutput[] {
    const byId=new Map<string,StudioOutput>();
    for(const item of library){
      const url=localOutputUrl(item.url),preview=localOutputUrl(item.preview);
      if(url&&preview){
        const thumb=new URL(preview);thumb.searchParams.set("thumbnail","1");
        byId.set(item.job_id,{...item,id:item.job_id,url,preview,thumbnail:thumb.href});
      }
    }
    const recent:StudioOutput[]=[];
    for(const item of imageItems){
      const url=localOutputUrl(item.url),preview=localOutputUrl(item.preview||item.url);
      if(!url||!preview)continue;
      const parsed=new URL(url),id=parsed.searchParams.get('job_id')!,filename=parsed.searchParams.get('filename')!;
      if(parsed.pathname!==new URL(preview).pathname||new URL(preview).searchParams.get('job_id')!==id||new URL(preview).searchParams.get('filename')!==filename)continue;
      if(!byId.has(id)){
        const thumb=new URL(preview);thumb.searchParams.set("thumbnail","1");
        const row={id,job_id:id,filename,url,preview,thumbnail:thumb.href,prompt:item.prompt,artifact_type:item.metadata?.artifact_type,
          created_at:item.createdAt?.toISOString(),generation:item.metadata};
        byId.set(id,row);recent.push(row);
      }
    }
    return [...recent,...Array.from(byId.values()).filter(x=>!recent.some(r=>r.id===x.id))];
}

class StudioMeshBoundary extends Component<{children:ReactNode},{failed:boolean}> {
  state={failed:false};
  static getDerivedStateFromError(){return {failed:true};}
  render(){return this.state.failed?<div role="alert" className="p-3 text-xs">3D preview could not render; the verified download remains available.</div>:this.props.children;}
}
function StudioMeshScene({url}:{url:string}){
  const {scene}=useGLTF(url);
  return <Bounds fit clip observe margin={1.25}><primitive object={scene}/></Bounds>;
}
export function ImageGenerationModule() {
  const [prompt, setPrompt] = useState('');
  const [seedImage, setSeedImage] = useState<File | null>(null);
  const [seedPreview,setSeedPreview]=useState<string>();
  useEffect(()=>{
    if(!seedImage){setSeedPreview(undefined);return;}
    const url=URL.createObjectURL(seedImage);
    setSeedPreview(url);
    return ()=>URL.revokeObjectURL(url);
  },[seedImage]);
  const [processed,setProcessed]=useState(0);
  const [studyFailures,setStudyFailures]=useState(0);
  const [sourceReference,setSourceReference]=useState<{ref:CreativeImageReference;preview:string}|null>(null);
  const [referenceStudy,setReferenceStudy]=useState<any>(null);
  const [studyBusy,setStudyBusy]=useState(false);
  const [view,setView]=useState<'create'|'output'|'references'|'models'>('create');
  const [storedReference,setStoredReference]=useState<{sha:string;preview:string}|null>(null);
  const [references,setReferences]=useState<any[]>([]);
  const [referenceOffset,setReferenceOffset]=useState<number|null>(null);
  const [referenceError,setReferenceError]=useState('');
  const [studyRoot,setStudyRoot]=useState('');
  const [studySemantic,setStudySemantic]=useState(true);
  const [studyConsent,setStudyConsent]=useState(false);
  const [directoryStatus,setDirectoryStatus]=useState<any>(null);
  const [directoryError,setDirectoryError]=useState('');
  const [directoryBusy,setDirectoryBusy]=useState(false);
  const refreshDirectory=useCallback(async()=>{try{const value=await api.media.directoryStudyStatus();if(value.ok!==true)throw Error(value.error||"Directory status unavailable");setDirectoryStatus(value);setDirectoryError("");}catch(e){setDirectoryError(e instanceof Error?e.message:"Directory status unavailable");}},[]);
  useEffect(()=>{if(view!=="references")return;void refreshDirectory();const timer=window.setInterval(()=>{if(!document.hidden)void refreshDirectory();},6000);return()=>window.clearInterval(timer);},[view,refreshDirectory]);
  const directoryAction=async(action:"start"|"rescan"|"pause")=>{setDirectoryBusy(true);try{const result=await api.media.directoryStudyAction(action==="pause"?{library_action:action}:{library_action:action,root:studyRoot,consent:true,semantic:studySemantic});if(result.ok!==true)throw Error(result.detail||result.error||"Directory action failed");await refreshDirectory();}catch(e){setDirectoryError(e instanceof Error?e.message:"Directory action failed");}finally{setDirectoryBusy(false);}};

  const [assetRows,setAssetRows]=useState<any[]>([]);
  const [assetOffset,setAssetOffset]=useState<number|null>(null);
  const [assetError,setAssetError]=useState("");
  const [assetBusy,setAssetBusy]=useState(false);
  const refreshAssets=async(offset=0)=>{setAssetBusy(true);try{const value=await api.media.assetObservationPage(offset);if(value.ok!==true)throw Error(value.error||"Asset catalog unavailable");setAssetRows(old=>offset?[...old,...(value.items||[])]:value.items||[]);setAssetOffset(value.next_offset??null);setAssetError("");}catch(e){setAssetError(e instanceof Error?e.message:"Asset catalog unavailable");}finally{setAssetBusy(false);}};
  const browseDirectory=async()=>{setDirectoryBusy(true);setDirectoryError("");try{const result=await api.media.directoryStudyAction({library_action:"browse"});if(!result.ok)throw Error(result.detail||result.error||"Native folder picker unavailable");if(result.root){setStudyRoot(result.root);setStudyConsent(false);}}catch(e){setDirectoryError(e instanceof Error?e.message:"Directory picker unavailable");}finally{setDirectoryBusy(false);}};
  const [meshStatus,setMeshStatus]=useState<any>(null);
  const [meshKind,setMeshKind]=useState("traffic_light");
  const [meshBusy,setMeshBusy]=useState(false);
  const [meshError,setMeshError]=useState("");
  const [meshSelection,setMeshSelection]=useState("");
  const [meshPreview,setMeshPreview]=useState<{id:string;url:string}|null>(null);
  const refreshMesh=useCallback(async()=>{try{const value=await api.media.studioMeshStatus();if(!value.ok)throw Error(value.error||"3D status unavailable");setMeshStatus(value);}catch(e){setMeshError(e instanceof Error?e.message:"3D status unavailable");}},[]);
  useEffect(()=>{if(view!=="models")return;void refreshMesh();const timer=window.setInterval(()=>{if(!document.hidden)void refreshMesh();},4000);return()=>window.clearInterval(timer);},[view,refreshMesh]);
  useEffect(()=>()=>{if(meshPreview){useGLTF.clear(meshPreview.url);URL.revokeObjectURL(meshPreview.url);}},[meshPreview]);
  const meshRequest=async(mode:"procedural"|"neural",source?:CreativeImageReference)=>{
    setMeshBusy(true);setMeshError("");
    try{const value=await api.media.studioMeshAction(mode==="procedural"?{mesh_action:"start",consent:true,mode,kind:meshKind}:{mesh_action:"start",consent:true,mode,source_image:source!});
      if(!value.ok)throw Error(value.detail||value.error||"3D job failed");setMeshSelection(value.job_id);setView("models");await refreshMesh();
    }catch(e){setMeshError(e instanceof Error?e.message:"3D job failed");}finally{setMeshBusy(false);}
  };
  const cancelMesh=async()=>{setMeshBusy(true);try{const value=await api.media.studioMeshAction({mesh_action:"cancel",job_id:meshStatus.active_job});if(!value.ok)throw Error(value.error);await refreshMesh();}catch(e){setMeshError(e instanceof Error?e.message:"Cancellation unavailable");}finally{setMeshBusy(false);}};
  const viewMesh=async(job:any)=>{
    setMeshBusy(true);setMeshError("");
    try{const r=await fetch(api.media.studioMeshArtifactUrl(job.job_id),{credentials:"include",redirect:"error",cache:"no-store"});
      if(!r.ok)throw Error("Mesh download unavailable");
      const b=await r.arrayBuffer();
      const hash=Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256",b))).map(x=>x.toString(16).padStart(2,"0")).join("");
      if(hash!==job.artifact.sha256||b.byteLength!==job.artifact.size_bytes)throw Error("Mesh integrity check failed");
      setMeshSelection(job.job_id);setMeshPreview({id:job.job_id,url:URL.createObjectURL(new Blob([b],{type:"model/gltf-binary"}))});
    }catch(e){setMeshError(e instanceof Error?e.message:"3D preview unavailable");}finally{setMeshBusy(false);}
  };
  const [referenceLoading,setReferenceLoading]=useState(false);
  const [batchFiles,setBatchFiles]=useState<File[]>([]);
  const [batchResults,setBatchResults]=useState<{name:string;status:string}[]>([]);
  const batchStop=useRef(false);
  const batchLock=useRef(false);
  const referenceEpoch=useRef(0);
  const [batchRunning,setBatchRunning]=useState(false);
  const [activeRef,setActiveRef]=useState<any>(null);
  const [library,setLibrary]=useState<CreativeImageOutput[]>([]);
  const [libraryRoot,setLibraryRoot]=useState('');
  const [libraryError,setLibraryError]=useState('');
  const [libraryBusy,setLibraryBusy]=useState(false);
  const [nextOffset,setNextOffset]=useState<number|null>(null);
  const [skipped,setSkipped]=useState(0);
  const [selectedId,setSelectedId]=useState<string|null>(null);
  const [fullPreview,setFullPreview]=useState<StudioOutput|null>(null);
  const libraryEpoch=useRef(0);
  const [isGenerating, setIsGenerating] = useState(false);
  const [progress, setProgress] = useState<number | null>(null);
  const [phase, setPhase] = useState('');
  const [ready, setReady] = useState<any>(null);
  const [modelInfo, setModelInfo] = useState<ModelManagerStatus | null>(null);
  const [modelBusy, setModelBusy] = useState(false);
  const [errorText, setErrorText] = useState('');
  const [width, setWidth] = useState(0);
  const [height, setHeight] = useState(0);
  const [quality, setQuality] = useState('standard');
  const [style, setStyle] = useState('default');
  const [negativePrompt,setNegativePrompt] = useState('');
  const nativeSize=Array.isArray(ready?.recommended_dimensions) ? Number(ready.recommended_dimensions[0]) : 512;
  const fluxSelected=String(ready?.pipeline||'').startsWith('Flux');
  const [seed, setSeed] = useState('');
  const [strength, setStrength] = useState(.65);
  const [stopRequested, setStopRequested] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const generationAbortRef = useRef<AbortController | null>(null);
  const currentJobIdRef = useRef<string | null>(null);
  const addMessage = useSarahStore((s) => s.addMessage);
  const openSettings = useSarahStore(s=>s.setSettingsOpen);
  const { items, addItem, removeItem, clearModule, downloadItem } = useCreativeCacheStore();
  const { showImage } = usePreviewStore();
  const imageItems = items.image;
  const chatImage = useCreativeCacheStore(s=>s.chatImageRequest);
  const chatRunning = chatImage?.status==="running" || chatImage?.status==="cancel_requested";
  const refreshLibrary=useCallback(async(offset=0)=>{
    const epoch=++libraryEpoch.current;
    setLibraryBusy(true);setLibraryError('');
    try {
      const page=await api.media.listImageOutputs(offset);
      if(epoch!==libraryEpoch.current)return;
      if(page.export_root)setLibraryRoot(page.export_root);
      if(!page.ok||!Array.isArray(page.items))throw new Error(page.error||'Saved image index unavailable');
      setLibrary(old=>offset===0?page.items!:Array.from(new Map([...old,...page.items!].map(item=>[item.job_id,item])).values()));
      setLibraryRoot(page.export_root||'');setNextOffset(page.next_offset??null);
      setSkipped(old=>offset===0?Number(page.skipped||0):old+Number(page.skipped||0));
    }catch(e){if(epoch===libraryEpoch.current){setLibraryError(e instanceof Error?e.message:'Saved images unavailable');setNextOffset(null);}}
    finally{if(epoch===libraryEpoch.current)setLibraryBusy(false);}
  },[]);
  useEffect(()=>{void refreshLibrary();return()=>{++libraryEpoch.current;};},[refreshLibrary]);
  useEffect(()=>{
    if(chatImage?.status==='complete'){
      setSelectedId(chatImage.id);setView('output');void refreshLibrary();
    } else if(chatImage?.status==='running')setView('create');
  },[chatImage?.id,chatImage?.status,refreshLibrary]);
  const outputs=useMemo(()=>mergeStudioImageOutputs(library,imageItems),[library,imageItems]);
  const selected=outputs.find(item=>item.id===selectedId)||outputs[0];
  const referenceBusy=isGenerating||chatRunning||studyBusy||batchRunning;
  const refreshReferences=useCallback(async(offset=0)=>{
    const epoch=++referenceEpoch.current;
    setReferenceLoading(true);setReferenceError('');
    try{
      const result=await api.media.listVisualReferences(offset);
      if(epoch!==referenceEpoch.current)return;
      if(!result?.ok||!Array.isArray(result.items))throw Error(result?.error||'Reference catalog unavailable');
      setReferences(old=>offset===0?result.items:Array.from(new Map([...old,...result.items].map(r=>[r.source_sha256,r])).values()));
      setReferenceOffset(result.next_offset??null);
    }catch(e:any){if(epoch===referenceEpoch.current)setReferenceError(String(e?.message||e));}
    finally{if(epoch===referenceEpoch.current)setReferenceLoading(false);}
  },[]);
  useEffect(()=>()=>{batchStop.current=true;++referenceEpoch.current;},[]);
  const studyBatch=async()=>{
    if(referenceBusy||batchLock.current||!batchFiles.length)return;
    batchLock.current=true;batchStop.current=false;setBatchRunning(true);setBatchResults([]);setProcessed(0);setStudyFailures(0);
    try{
      for(const file of batchFiles){
        if(batchStop.current)break;
        try{
          const data=await readCreativeReferenceFile(file,"multipart");
          if(batchStop.current)break;
          const res=await api.media.studyImageReference({prompt:'Study explicitly selected library image',seed_image:data});
          if(!res?.ok)throw Error(res?.reason||res?.error||'Study failed');
          setBatchResults(old=>[...old.slice(-99),{name:file.name,status:res.duplicate?'Already studied':'Observation saved'}]);
        }catch(e:any){
          setStudyFailures(n=>n+1);
          setBatchResults(old=>[...old.slice(-99),{name:file.name,status:String(e?.message||e)}]);
        }
        setProcessed(n=>n+1);
      }
    }finally{batchLock.current=false;setBatchRunning(false);void refreshReferences();}
  };
  const studyCamera=async()=>{
    if(referenceBusy||batchLock.current)return;
    batchLock.current=true;setStudyBusy(true);setReferenceError('');
    try{
      const res=await api.media.studyImageReference({prompt:'Study explicitly requested current camera snapshot',capture_current_view:true});
      if(!res?.ok)throw Error(res?.reason||res?.error||'No fresh approved camera frame');
      setActiveRef({...res.reference,preview:'/api/creative/image/reference?sha256='+res.reference.source_sha256});
      void refreshReferences();toast.success(res.duplicate?'Snapshot already studied':'Camera observation saved');
    }catch(e:any){setReferenceError(String(e?.message||e));}
    finally{batchLock.current=false;setStudyBusy(false);}
  };
  const useStoredReference=(ref:any)=>{
    if(referenceBusy||!(/^[a-f0-9]{64}$/).test(ref?.source_sha256||''))return;
    const url=new URL('/api/creative/image/reference',getApiBase()||window.location.origin);url.searchParams.set('sha256',ref.source_sha256);
    setStoredReference({sha:ref.source_sha256,preview:url.href});setSeedImage(null);setSourceReference(null);setReferenceStudy(null);
    setStrength(.45);setPrompt('');setView('create');
  };
  const clearSeed=()=>{setSeedImage(null);setSourceReference(null);setStoredReference(null);setReferenceStudy(null);};
  const selectReference=(item:StudioOutput)=>{
    if(referenceBusy||!item.job_id)return;
    setSourceReference({ref:{job_id:item.job_id,filename:item.filename},preview:item.preview});
    setSeedImage(null);setStoredReference(null);setReferenceStudy(null);setPrompt(item.prompt||'');setView('create');
  };
  const study=async(item?:StudioOutput)=>{
    if(referenceBusy)return;
    const ref=item?.job_id?{job_id:item.job_id,filename:item.filename}:sourceReference?.ref;
    if(!ref&&!seedImage)return;
    setStudyBusy(true);setReferenceStudy(null);
    try{
      const out=await api.media.studyImageReference({prompt:'Analyze selected visual reference',...(ref?{source_image:ref}:{seed_image:seedImage!})});
      if(!out?.ok)throw Error(String(out?.error||'Reference study unavailable'));
      setReferenceStudy({...out,selection:item?.id||sourceReference?.ref.job_id||'upload'});
      toast.success(out.duplicate?'Reference observation already stored':'Reference observation saved');
    }catch(e){toast.error(e instanceof Error?e.message:'Reference study failed');}
    finally{setStudyBusy(false);}
  };
  const copyPath=async(value:string)=>{
    try{await navigator.clipboard.writeText(value);toast.success('Output path copied');}
    catch{toast.error('Clipboard unavailable. Select and copy the path manually.');}
  };
  const referenceDetails=referenceStudy&&<div className="rounded border border-border p-2 space-y-1 text-xs">
    <strong>Reference observation saved</strong>
    <div>Subjects: {referenceStudy.reference?.observations?.subjects?.join(', ')||'No verified subjects detected'}</div>
    <div>{referenceStudy.reference?.dimensions?.join(' × ')} · OCR {referenceStudy.reference?.observations?.ocr_available?'available':'unavailable'}</div>
    <div className="flex gap-1 flex-wrap">{referenceStudy.reference?.observations?.color?.dominant_palette?.map((c:any,i:number)=><span key={i} title={c.rgb?.join(', ')} className="w-6 h-6 rounded border border-border" style={{backgroundColor:`rgb(${c.rgb?.join(',')})`}}/>)}</div>
    <div className="break-all text-muted-foreground">{referenceStudy.relative_path}</div>
    <div className="text-muted-foreground">Saved visual evidence; no model-weight training or automatic knowledge promotion.</div>
  </div>;
  const [generationMode,setGenerationMode] = useState("cooperative");
  const [chatPhase,setChatPhase] = useState("");
  const [chatProgress,setChatProgress] = useState<number|null>(null);
  useEffect(()=>{
    if(!chatRunning || !chatImage?.id) return;
    setChatPhase("Submitting Chat image job");setChatProgress(null);
    let disposed=false,timer:ReturnType<typeof setTimeout>|undefined;
    const poll=async()=>{
      try {
        const status:any=await api.media.getJobStatus(chatImage.id);
        const p=status?.job?.manifest?.progress;
        if(!disposed && p) {
          setChatPhase(String(p.phase||"working").replace(/_/g," "));
          setChatProgress(String(p.phase).endsWith("denoising") && p.total_steps>0 ? Math.min(99,Math.round(p.completed_steps/p.total_steps*100)):null);
        }
      }catch{/* status may be absent before submission */}
      if(!disposed)timer=setTimeout(poll,2500);
    };
    timer=setTimeout(poll,1000);
    return()=>{disposed=true;if(timer!==undefined)clearTimeout(timer);};
  },[chatImage?.id,chatRunning]);
  const stopChatImage=async()=>{
    if(!chatImage || chatImage.status!=="running")return;
    const cache=useCreativeCacheStore.getState();
    cache.updateChatImage(chatImage.id,{status:"cancel_requested"});
    try{ await api.media.cancelJob(chatImage.id,"image","studio_chat_stop_requested"); }
    catch {
      const current=useCreativeCacheStore.getState().chatImageRequest;
      if(current?.id===chatImage.id && current.status==="cancel_requested") cache.updateChatImage(chatImage.id,{status:"running"});
      toast.error("Stop request not confirmed; awaiting the image job.");
    }
  };
  const applyModelInfo = (info: ModelManagerStatus) => {
    setModelInfo(info);
    setReady(info.generation_preflight?.image_generation ?? {status:"image_registry_unavailable"});
  };
  const refresh = async (scan = false) => {
    setModelBusy(true);
    try {
      const info=scan ? await api.models.scan() : await api.models.status(false);
      if (!info?.ok) throw Error(String(info?.error || "image_registry_unavailable"));
      applyModelInfo(info);
    } catch { setReady({status:"image_registry_unavailable"}); }
    finally { setModelBusy(false); }
  };
  useEffect(()=>{void refresh(true);},[]);
  const selectImageModel = async (id: string) => {
    if (!id || modelBusy || isGenerating || chatRunning) return;
    setModelBusy(true);setErrorText('');
    try {
      const result=await api.models.select('image_generation',id);
      if (result?.ok !== true) throw Error(String(result?.error||'model_selection_failed'));
      const info=result.status ?? await api.models.status(false);
      applyModelInfo(info);
      toast.success('Image model selected');
    } catch (err) { setErrorText(err instanceof Error ? err.message : 'Image model selection failed'); }
    finally { setModelBusy(false); }
  };
  const imageModels = (modelInfo?.models || []).filter(m=>m.installed && !m.missing && m.can_activate !== false
    && (m.adapter_type === 'diffusers' || m.detected_category === 'image_generation'));
  const explain = (code:string, diagnostic?:any) => {
    const hints:Record<string,string> = {
      no_active_selection:"No eligible image model found. Scan and select an installed SD 1.5, SSD-1B, FLUX or SDXL model.",
      local_image_model_not_selected:"No active local image model. Open AI Models, scan, then select an Image Creation model.",
      unsupported_generation_adapter:"The selected model is not a local Diffusers image pipeline. Scan and select an installed FLUX, SD or SDXL model.",
      activation_not_allowed:"This model is not authorized for activation by the registry.",
      model_missing:"The selected local model directory is missing. Scan the local model folders.",
      missing_or_invalid_model_index:"The selected folder has no valid root model_index.json. Check the actual Diffusers model directory.",
      metadata_present:"Model components and runtime metadata present. Neural inference is not yet verified.",
      incomplete_diffusion_model:"The model folder is incomplete. Review the missing components and repair it through AI Models.",
      diffusion_artifacts_invalid:"The selected model has missing or invalid configuration files. Verify it in AI Models.",
      local_image_runtime_missing:"The Python environment running the Bridge lacks required diffusion packages. See the patch setup guide.",
      runtime_missing:"The Bridge Python environment is missing one or more diffusion packages.",
      local_image_host_memory_insufficient:"Not enough available system RAM to offload this model. Free memory or select a smaller image model.",
      local_image_gpu_memory_insufficient:"Not enough free GPU memory. Release unused GPU workloads or select a smaller model.",
      local_image_memory_exhausted:"Inference ran out of memory. Use 512 × 512 or a smaller model.",
      local_image_model_failed:"Local pipeline failed. Check the reported stage and Bridge log.",
      acquisition_incomplete_or_changed:"The model acquisition or integrity record is incomplete or changed.",
      runtime_unknown:"Unable to inspect the Bridge Python dependencies.",
      local_image_pipeline_runtime_unsupported:"The installed Diffusers runtime does not expose the required pipeline.",
      image_registry_unavailable:"The local Bridge model registry is unavailable.",
      local_image_model_busy:"Another image job is running. Wait for it to finish.",
      creative_seed_firewall_denied:"The seed image was refused by the local AgentFirewall. Use the local Bridge and a valid, single-frame JPEG, PNG or WebP.",
      job_cancelled:"The image job was cancelled.",
    };
    const missing=Array.isArray(diagnostic?.missing)? ' Missing: '+diagnostic.missing.join(', '):'';
    const detail=typeof diagnostic?.detail==='string' ? ' ('+diagnostic.detail+')' : '';
    const stage=diagnostic?.phase ? ' Stage: '+String(diagnostic.phase).replace(/_/g,' ')+'.' : '';
    const exception=diagnostic?.exception ? ' '+String(diagnostic.exception)+'.' : '';
    return (hints[code]||code.replace(/_/g,' '))+missing+detail+stage+exception;
  };
  const acceptFile = (file?: File) => {
    if (!file || referenceBusy || batchLock.current) return;
    if (!['image/png','image/jpeg','image/webp'].includes(file.type) || file.size<1) {
      toast.error('Choose a nonempty PNG, JPEG or WebP image.');return;
    }
    setSeedImage(file);setSourceReference(null);setStoredReference(null);setReferenceStudy(null);
  };
  const handleFileUpload = (e:React.ChangeEvent<HTMLInputElement>)=>{acceptFile(e.target.files?.[0]);e.target.value='';};
  const handleDrop = (e:React.DragEvent)=>{e.preventDefault();if(!referenceBusy)acceptFile(e.dataTransfer.files[0]);};

  const handleGenerate = async () => {
    if (generationAbortRef.current || chatRunning || studyBusy || batchRunning || batchLock.current || !prompt.trim()) return;
    if (prompt.trim().length>4000 || (seed!=='' && (!/^\d+$/.test(seed)||Number(seed)>0xffffffff))) {
      toast.error('Use a prompt under 4,000 characters and a seed from 0 to 4294967295.');return;
    }
    const requestedPrompt=prompt.trim();
    setIsGenerating(true);setStopRequested(false);setErrorText('');setProgress(null);setPhase('Submitting local diffusion job');
    const controller=new AbortController(), jobId=api.media.createJobId('image');
    generationAbortRef.current=controller;currentJobIdRef.current=jobId;
    addMessage({role:'user',content:`[Image Generation] ${requestedPrompt}${seedImage||sourceReference||storedReference?' (with seed image)':''}`});
    const threadId=useSarahStore.getState().activeThreadId;
    let finished=false,timer:ReturnType<typeof setTimeout>|undefined;
    const poll=async()=>{
      if(finished)return;
      try {
        const status:any=await api.media.getJobStatus(jobId);
        const p=status?.job?.manifest?.progress;
        if(!finished&&p){
          setPhase(String(p.phase||'working').replace(/_/g,' '));
          setProgress(String(p.phase).endsWith('denoising')&&p.total_steps>0?Math.min(99,Math.round(p.completed_steps/p.total_steps*100)):null);
        }
      }catch{/* job may not have been created yet; never invent progress */}
      if(!finished)timer=setTimeout(poll,2500);
    };
    timer=setTimeout(poll,1000);
    try {
      if (fluxSelected && negativePrompt.trim()) throw Error('Clear the negative prompt or select an SD/SDXL model; FLUX profile does not use negative prompts.');
      const response=await generateCreativeImageJob({job_id:jobId,prompt:requestedPrompt,quality,style,generation_mode:generationMode,
        ...(width||height?{width:width||nativeSize,height:height||nativeSize}:{}),
        ...(negativePrompt.trim()?{negative_prompt:negativePrompt.trim()}:{}),
        seed:seed===''?null:Number(seed),strength,thread_id:threadId||'', ...(seedImage?{seed_image:seedImage}:sourceReference?{source_image:sourceReference.ref}:storedReference?{reference_sha256:storedReference.sha}:{})},controller.signal);
      if(response?.ok!==true){
        const code=String(response?.error||'image_generation_failed');
        if(code==='job_cancelled'){addMessage({role:'assistant',content:'[Image Stopped] Local job cancelled.'},threadId);toast.info('Image generation stopped.');return;}
        throw Error(explain(code,response?.diagnostics));
      }
      const art=response.artifact, kind=response.artifact_type;
      if(!['generated_unverified','verified_generated_image'].includes(kind)||response.job_id!==jobId
          || !art || art.role!=='image'||!['image/png','image/jpeg','image/webp'].includes(art.mime)
          || !Number.isSafeInteger(art.size_bytes)||art.size_bytes<=0||!/^[a-f0-9]{64}$/i.test(art.sha256||'')
          || typeof response.url!=='string'||!response.url.startsWith('/api/media/job/download?')){
        throw Error('The backend did not return a verified artifact descriptor.');
      }
      const url=new URL(response.url,getApiBase()||window.location.origin);
      if(url.searchParams.get('job_id')!==jobId||url.searchParams.get('filename')!==art.filename)throw Error('Image artifact identity mismatch.');
      const preview=new URL(response.preview || response.url,getApiBase()||window.location.origin);
      if(preview.origin!==url.origin||preview.pathname!==url.pathname||preview.searchParams.get('job_id')!==jobId
          ||preview.searchParams.get('filename')!==art.filename)throw Error('Image preview identity mismatch.');
      const resultUrl=url.href, previewUrl=preview.href;
      setProgress(100);setPhase('Complete');
      const itemId=addItem('image',{type:'image',prompt:requestedPrompt,url:resultUrl,preview:previewUrl,
        metadata:{job_id:jobId,filename:art.filename,artifact_type:kind,sha256:art.sha256,model:response.generation?.model,seed:response.generation?.seed,
          pipeline:response.generation?.pipeline,strategy:response.generation?.strategy,selection_mode:response.generation?.selection_mode,
          width:response.generation?.width,height:response.generation?.height,quality:response.generation?.quality,steps:response.generation?.steps,cooperation:response.generation?.cooperation}});
      showImage(itemId,previewUrl);setSelectedId(jobId);setView('output');void refreshLibrary();
      addMessage({role:'assistant',content:`[Image Generated] ${kind==='generated_unverified'?'Local artwork; semantic match not independently verified.':'Local artwork passed semantic checks.'}`,
        images:[{id:jobId,type:'image',status:'complete',url:resultUrl,preview:previewUrl,title:requestedPrompt}]},threadId);
      const collaboration=response.generation?.cooperation;
      if(collaboration?.requested==='cooperative'&&collaboration?.executed!=='cooperative'&&collaboration.reason!=='user_seed_preserved')
        toast.info('Single-model output: '+String(collaboration.reason||'no eligible peer').replace(/_/g,' '));
      toast.success('Local image generated.');setPrompt('');clearSeed();
    }catch(error){
      const message=error instanceof Error?error.message:'Image generation failed';
      setErrorText(message);
      addMessage({role:'assistant',content:`[Image Unavailable] ${message} (job ${jobId}). No substitute artwork was reported as a result.`},threadId);
      toast.error(message);
    }finally{
      finished=true;if(timer!==undefined)clearTimeout(timer);
      generationAbortRef.current=null;currentJobIdRef.current=null;setIsGenerating(false);setStopRequested(false);setProgress(null);
    }
  };
  const handleStop=async()=>{
    if(!currentJobIdRef.current||stopRequested)return;
    setStopRequested(true);setPhase('Cancellation requested; waiting for the engine');
    try{await api.media.cancelJob(currentJobIdRef.current,'image','ui_stop_requested');}
    catch{setStopRequested(false);toast.error('Stop request not confirmed.');}
  };

  return (
    <div className="p-3 space-y-3">
      <div className="flex items-center gap-2" aria-label="Art workspace">
        <Button variant={view==='create'?'default':'outline'} size="sm" className="flex-1" onClick={()=>setView('create')}><Sparkles className="mr-1 h-4 w-4"/>Create</Button>
        <Button variant={view==='output'?'default':'outline'} size="sm" className="flex-1" onClick={()=>{setView('output');void refreshLibrary();}}><Image className="mr-1 h-4 w-4"/>Output {outputs.length>0?`(${outputs.length})`:''}</Button>
        <Button variant={view==='references'?'default':'outline'} size="sm" className="flex-1" onClick={()=>{setView('references');void refreshReferences();void refreshAssets();}}><ScanEye className="mr-1 h-4 w-4"/>References</Button>
        <Button variant={view==='models'?'default':'outline'} size="sm" className="flex-1" onClick={()=>setView('models')}>3D Models</Button>
      </div>
      {(chatRunning||isGenerating)&&view==='output'&&<div className="text-xs rounded border border-border p-2">Generating · {chatRunning?chatPhase:phase}<Button size="sm" variant="ghost" onClick={()=>setView('create')}>View progress / Stop</Button></div>}
      {view==="models"&&<section className="space-y-3" aria-label="3D Models">
        <div className="rounded border border-border p-3 space-y-2">
          <strong className="text-sm">Create original 3D geometry</strong>
          <div className="flex gap-2"><select className="flex-1 rounded border bg-background p-2 text-xs" value={meshKind} onChange={e=>setMeshKind(e.target.value)}>
            {(meshStatus?.procedural_kinds??["traffic_light","street_lamp","tree","bench","chair","building","car","crate"]).map((kind:string)=><option key={kind} value={kind}>{kind.replace(/_/g," ")}</option>)}
          </select><Button size="sm" disabled={meshBusy||!!meshStatus?.active_job} onClick={()=>void meshRequest("procedural")}>Generate GLB</Button></div>
          <p className="text-xs text-muted-foreground">Original parametric 3D draft with separate geometric parts and PBR materials. Not neural reconstruction.</p>
          <div className="border-t border-border pt-2 space-y-2"><strong className="text-sm">Image to 3D · TripoSR</strong>
            <p className="text-xs">Local provider: {String(meshStatus?.neural?.status||"checking").replace(/_/g," ")}. Select a generated object image with an isolated gray background from Output.</p>
            {selected?.job_id&&<p className="text-xs truncate">Selected: {selected.prompt}</p>}
            <Button size="sm" variant="outline" disabled={meshBusy||!!meshStatus?.active_job||meshStatus?.neural?.status!=="configured_not_inference_verified"||!selected?.job_id} onClick={()=>{if(selected?.job_id)void meshRequest("neural",{job_id:selected.job_id,filename:selected.filename});}}>Reconstruct selected image</Button>
          </div>
          {meshStatus?.active_job&&<div className="flex items-center gap-2 text-xs">Generating {meshStatus.active_job}<Button size="sm" variant="outline" disabled={meshBusy} onClick={()=>void cancelMesh()}>Stop</Button></div>}
          {meshError&&<p role="alert" className="text-xs text-destructive">{meshError.replace(/_/g," ")}</p>}
        </div>
        <div className="flex justify-between text-sm"><strong>Saved models</strong><Button variant="outline" size="sm" onClick={()=>void refreshMesh()}>Refresh</Button></div>
        {meshStatus?.export_root&&<p className="break-all text-xs text-muted-foreground">{meshStatus.export_root}</p>}
        {meshPreview&&<div className="h-72 rounded border border-border overflow-hidden"><StudioMeshBoundary key={meshPreview.id}><Canvas camera={{position:[5,4,7],fov:45}}><color attach="background" args={["#151c28"]}/><ambientLight intensity={1.2}/><directionalLight position={[5,8,4]} intensity={3}/><directionalLight position={[-4,3,-5]} intensity={1.3}/><OrbitControls makeDefault/><Suspense fallback={null}><StudioMeshScene url={meshPreview.url}/></Suspense></Canvas></StudioMeshBoundary></div>}
        {(meshStatus?.jobs??[]).map((job:any)=><div key={job.job_id} className={cn("rounded border border-border p-2 space-y-1 text-xs",meshSelection===job.job_id&&"border-primary")}>
          <div>{String(job.kind||job.mode).replace(/_/g," ")} · {job.status} {job.error&&String(job.error).replace(/_/g," ")}</div>
          {job.metrics&&<div>{job.metrics.triangles?.toLocaleString()} triangles · {job.metrics.materials} materials</div>}
          {job.status==="completed"&&<div className="flex gap-2"><Button size="sm" variant="outline" disabled={meshBusy} onClick={()=>void viewMesh(job)}>Inspect 3D</Button><a className="self-center underline" href={api.media.studioMeshArtifactUrl(job.job_id)} download>Download GLB</a>{job.blueprints&&<><a className="self-center underline" href={api.media.studioMeshArtifactUrl(job.job_id,"blueprint.svg")} download>Blueprint</a><a className="self-center underline" href={api.media.studioMeshArtifactUrl(job.job_id,"blueprint.json")} download>Dimensions</a></>}</div>}
        </div>)}
      </section>}
      {view==='references'&&<section className="space-y-3" aria-label="Visual reference library">
        <div className="rounded border border-border p-3 space-y-2">
          <strong className="text-sm">Background graphics and 3D library</strong>
          <div className="flex gap-2 items-center">
          <input className="w-full rounded border bg-background px-2 py-2 text-xs" value={studyRoot} onChange={e=>{setStudyRoot(e.target.value);setStudyConsent(false);}} placeholder="D:\Photos" aria-label="Approved local photo directory"/>
          <Button size="sm" variant="outline" disabled={directoryBusy} onClick={()=>void browseDirectory()}><FolderOpen className="mr-1 h-4 w-4"/>Browse</Button></div>
          <label className="flex gap-2 items-start text-xs"><input type="checkbox" checked={studyConsent} onChange={e=>setStudyConsent(e.target.checked)}/>I authorize local read-only study of this folder and its subfolders.</label>
          <label className="flex gap-2 items-start text-xs"><input type="checkbox" checked={studySemantic} onChange={e=>setStudySemantic(e.target.checked)}/>Use approved SOBJE and installed local image-caption models when resources are available.</label>
          <div className="flex flex-wrap gap-2"><Button size="sm" disabled={!studyRoot.trim()||!studyConsent||directoryBusy||directoryStatus?.status==="running"} onClick={()=>void directoryAction("start")}>Start / resume</Button><Button size="sm" variant="outline" disabled={!studyRoot.trim()||!studyConsent||directoryBusy||directoryStatus?.status==="running"} onClick={()=>void directoryAction("rescan")}>Rescan changes</Button><Button size="sm" variant="outline" disabled={directoryBusy||directoryStatus?.status!=="running"} onClick={()=>void directoryAction("pause")}>Pause</Button></div>
          <p className="text-xs text-muted-foreground">Runs in Bridge while this window is closed. Resume after a restart. Stores observations, not copied photos or diffuser weights.</p>
          {directoryStatus&&<div className="text-xs" role="status">Status: {directoryStatus.status} · Unique images: {directoryStatus.unique_images??0} · Unique assets: {directoryStatus.unique_assets??directoryStatus.unique_images??0}
           {(directoryStatus.roots??[]).map((r:any)=><button key={r.root} type="button" className="block w-full text-left break-all rounded border border-border p-1 mt-1" onClick={()=>{setStudyRoot(r.root);setStudyConsent(false);}}>{r.root} · {r.observed} studied · {r.inventory??0} inventory only · {r.unclassified??0} images unclassified · {r.failed} failed · {r.skipped} skipped · {r.directories_done}/{r.directories} folders</button>)}
           {directoryStatus.diagnostics?.captioner&&<div className="mt-2">Caption model: {String(directoryStatus.diagnostics.captioner.state).replace(/_/g," ")}</div>}
           {(directoryStatus.diagnostics?.detector?.models??[]).map((m:any)=><div key={m.model}>{m.model}: {String(m.state).replace(/_/g," ")}</div>)}
          </div>}{directoryError&&<p className="text-xs text-destructive" role="alert">{directoryError}</p>}
        </div>

        <div className="space-y-2 rounded border border-border p-2">
          <div className="flex justify-between"><strong className="text-sm">Asset observations</strong><Button size="sm" variant="outline" disabled={assetBusy} onClick={()=>void refreshAssets()}>Refresh</Button></div>
          <p className="text-xs text-muted-foreground">Geometry, CAD and package metadata are separated from decoded images. Inventory-only means no content reader is available; nothing is extracted or executed.</p>
          {assetError&&<p role="alert" className="text-xs text-destructive">{assetError}</p>}
          <div className="max-h-64 overflow-auto space-y-1">{assetRows.map(row=><details key={row.sha256} className="rounded border border-border p-2 text-xs"><summary className="break-all">{row.name} · {String(row.observation?.asset_kind||"image").replace(/_/g," ")} · {String(row.observation?.analysis_level||"legacy observation").replace(/_/g," ")}</summary>
            {row.observation?.caption&&<p>Model caption (unverified): {row.observation.caption}</p>}
            <pre className="whitespace-pre-wrap break-all">{JSON.stringify(row.observation,null,2)}</pre></details>)}</div>
          {assetOffset!==null&&<Button size="sm" variant="outline" disabled={assetBusy} onClick={()=>void refreshAssets(assetOffset)}>Load more</Button>}
        </div>
        <div className="space-y-2 rounded border border-border p-2">
          <strong className="text-sm">Study selected images</strong>
          <p className="text-xs text-muted-foreground">Choose PNG, JPEG or WebP images. Sarah saves the originals locally and studies one working copy at a time, up to 2048 pixels per side. No automatic training.</p>
          <input type="file" multiple accept="image/png,image/jpeg,image/webp" disabled={referenceBusy} onChange={e=>{
            const files=Array.from(e.currentTarget.files||[]);e.currentTarget.value='';
            setBatchFiles(files);setBatchResults([]);setProcessed(0);setStudyFailures(0);setReferenceError('');
          }} className="block w-full text-xs"/>
          <div className="text-xs">{batchFiles.length} selected · {processed} processed · {studyFailures} failed{processed>100?' · Recent 100 shown':''}</div>
          <div className="flex gap-2 flex-wrap">
            <Button size="sm" disabled={referenceBusy||!batchFiles.length} onClick={()=>void studyBatch()}>Study selected files</Button>
            {batchRunning&&<Button size="sm" variant="outline" onClick={()=>{batchStop.current=true;toast.info('Stopping after current image');}}>Stop after current</Button>}
            <Button variant="outline" size="sm" disabled={referenceBusy} onClick={()=>void studyCamera()}>Study current camera view</Button>
          </div>
          <div className="text-xs text-muted-foreground">Camera study saves one fresh, already approved camera/theme frame; it does not open the webcam or record video.</div>
          {batchResults.length>0&&<ul className="max-h-36 overflow-auto text-xs space-y-1">{batchResults.map((row,i)=><li key={i} className="break-all">{row.name} — {row.status}</li>)}</ul>}
        </div>
        {referenceError&&<div role="alert" className="text-xs text-destructive">{referenceError}</div>}
        <div className="flex justify-between items-center"><strong className="text-sm">Saved observations</strong><Button size="sm" variant="outline" disabled={referenceLoading} onClick={()=>void refreshReferences()}>Refresh</Button></div>
        {activeRef&&<div className="rounded border border-border p-2 space-y-2 text-xs">
          <img src={new URL('/api/creative/image/reference?sha256='+activeRef.source_sha256,getApiBase()||window.location.origin).href} alt="Selected visual reference" className="w-full max-h-64 object-contain"/>
          <div>Subjects: {activeRef.observations?.subjects?.join(', ')||'No verified subjects detected'}</div>
          {activeRef.source?.original_dimensions&&<div>Original · {activeRef.source.original_dimensions.join(' × ')} · {(activeRef.bytes/1048576).toFixed(1)} MiB</div>}
          <div>Working image · {activeRef.dimensions?.join(' × ')} · {String(activeRef.source?.kind||'').replace(/_/g,' ')}</div>
          <div className="max-h-24 overflow-auto space-y-1">{activeRef.observations?.spatial_detections?.map((d:any,i:number)=><div key={i}>{d.label} · {Math.round(Number(d.confidence)*100)}% detector confidence · {d.models?.join(', ')}</div>)}</div>
          <div className="flex flex-wrap gap-1">{activeRef.observations?.color?.dominant_palette?.map((c:any,i:number)=><span key={i} className="h-6 w-6 rounded border" style={{backgroundColor:`rgb(${c.rgb?.join(',')})`}}/>)}</div>
          <Button size="sm" disabled={referenceBusy} onClick={()=>useStoredReference(activeRef)}>Use as seed</Button>
        </div>}
        <div className="max-h-72 overflow-auto space-y-1">{references.map(ref=><button key={ref.source_sha256} className="w-full border border-border rounded p-2 text-left text-xs hover:border-primary" onClick={()=>setActiveRef(ref)}>
          <div>{ref.observations?.subjects?.join(', ')||'Visual observation'} · {(ref.source?.original_dimensions||ref.dimensions)?.join(' × ')}</div>
          <div className="text-muted-foreground truncate">{ref.source_sha256} · {String(ref.source?.kind||'').replace(/_/g,' ')}</div>
        </button>)}</div>
        {referenceOffset!==null&&<Button size="sm" variant="outline" disabled={referenceLoading} onClick={()=>void refreshReferences(referenceOffset)}>Load more</Button>}
        {!references.length&&!referenceLoading&&!referenceError&&<div className="text-xs text-muted-foreground">No saved visual observations yet.</div>}
      </section>}
      {view==='output'&&<section className="space-y-3" aria-label="Saved image output">
        <div className="flex items-center justify-between gap-2">
          <strong className="text-sm">Saved images</strong>
          <Button variant="outline" size="sm" disabled={libraryBusy} onClick={()=>void refreshLibrary()}><RefreshCw className={cn("h-3 w-3 mr-1",libraryBusy&&"animate-spin")}/>Refresh</Button>
        </div>
        {libraryRoot&&<div className="rounded border border-border p-2 text-xs"><div className="flex items-center justify-between gap-2"><span className="flex gap-1 items-center"><FolderOpen className="h-3 w-3"/>Export directory</span><Button variant="ghost" size="sm" onClick={()=>void copyPath(libraryRoot)}><Copy className="h-3 w-3 mr-1"/>Copy path</Button></div><div className="select-text break-all text-muted-foreground">{libraryRoot}</div></div>}
        {libraryError&&<div role="alert" className="text-xs text-destructive">Saved gallery: {libraryError.replace(/_/g,' ')}. Session results remain available.</div>}
        {skipped>0&&<div className="text-xs text-muted-foreground">{skipped} indexed output(s) missing or invalid; not displayed.</div>}
        {selected?<div className="rounded-xl overflow-hidden border border-border bg-card">
          <button type="button" onClick={()=>setFullPreview(selected)} className="w-full bg-black/30 flex justify-center" aria-label="Open full-size image">
            <img src={selected.preview} alt={selected.prompt||'Generated image'} className="block w-full max-h-[55vh] object-contain" onError={e=>{e.currentTarget.alt='Image unavailable or failed integrity verification';}}/>
          </button>
          <div className="p-3 space-y-2">
            <div className="flex items-center justify-between"><span className="text-sm font-medium">{selected.filename}</span><span className="text-xs text-muted-foreground">{selected.generation?.width&&selected.generation?.height?`${selected.generation.width} × ${selected.generation.height}`:''}</span></div>
            <p className="text-xs break-words max-h-24 overflow-auto">{selected.prompt}</p>
            <div className="text-xs text-muted-foreground break-words">{selected.generation?.model||''}{selected.generation?.seed!=null?` · Seed ${selected.generation.seed}`:''}</div>
            {selected.relative_path&&<div className="text-xs text-muted-foreground break-all select-text">{selected.relative_path}</div>}
            <div className="flex flex-wrap gap-1">
              <Button variant="outline" size="sm" onClick={()=>setFullPreview(selected)}><Maximize2 className="h-3 w-3 mr-1"/>View</Button>
              <Button variant="outline" size="sm" asChild><a href={selected.url} download={selected.filename}><Download className="h-3 w-3 mr-1"/>Download</a></Button>
              <Button variant="outline" size="sm" disabled={referenceBusy||!selected.job_id} onClick={()=>selectReference(selected)}>Use as seed</Button>
              <Button variant="outline" size="sm" disabled={referenceBusy||!selected.job_id} onClick={()=>void study(selected)}><ScanEye className="h-3 w-3 mr-1"/>{studyBusy?'Studying…':'Study image'}</Button>
              {imageItems.some(item=>localOutputUrl(item.url)===selected.url)&&<Button variant="ghost" size="sm" onClick={()=>{
                const cached=imageItems.find(item=>localOutputUrl(item.url)===selected.url);
                if(cached)removeItem('image',cached.id);
                toast.info('Session entry removed; exported file retained.');
              }}><X className="h-3 w-3 mr-1"/>Remove session entry</Button>}
            </div>
          </div>
        </div>:<div className="rounded border border-dashed border-border p-8 text-center text-muted-foreground text-sm">{libraryBusy?'Loading exported images…':'No completed image outputs found.'}</div>}
        {referenceStudy?.selection===selected?.id&&referenceDetails}
        {outputs.length>0&&<div className="grid grid-cols-2 sm:grid-cols-3 xl:grid-cols-4 gap-2">
          {outputs.map(item=><button type="button" key={item.id} aria-label={item.prompt||item.filename} aria-pressed={selected?.id===item.id} onClick={()=>{setSelectedId(item.id);}} className={cn("min-w-0 rounded-lg border overflow-hidden text-left bg-card",selected?.id===item.id?'ring-2 ring-primary border-primary':'border-border hover:border-primary/60')}>
            <img src={item.thumbnail} alt={item.prompt||item.filename} className="w-full aspect-square object-contain bg-black/20" loading="lazy" onError={e=>{e.currentTarget.alt="Thumbnail unavailable";}}/>
            <div className="p-1.5 text-xs truncate">{item.prompt||item.filename}</div>
            <div className="px-1.5 pb-1 text-[10px] text-muted-foreground truncate">{item.generation?.width&&item.generation?.height?`${item.generation.width}×${item.generation.height}`:item.filename}</div>
          </button>)}
        </div>}
        <div className="flex justify-between gap-2">
          {nextOffset!==null&&<Button variant="outline" size="sm" disabled={libraryBusy} onClick={()=>void refreshLibrary(nextOffset)}>Load more</Button>}
          {imageItems.length>0&&<Button variant="ghost" size="sm" onClick={()=>{clearModule('image');toast.info('Session cache cleared; exported files retained.');}}><Trash2 className="h-3 w-3 mr-1"/>Clear session cache</Button>}
        </div>
      </section>}
      {view==='create'&&<>
      <div className="rounded border border-border p-2 space-y-1 text-xs">
        <div className="flex items-center justify-between gap-2"><strong>Defusior · Local image engine</strong><Button variant="outline" size="sm" className="h-6" disabled={modelBusy||isGenerating||chatRunning} onClick={()=>void refresh(true)}>Scan models</Button></div>
        <label className="block">Image model
          <select className="w-full bg-background border border-border rounded p-1" disabled={modelBusy||isGenerating||chatRunning}
            value={ready?.selection_mode==="automatic_local_default" ? "" : modelInfo?.active_models?.image_generation || ""}
            onChange={e=>void selectImageModel(e.target.value)}>
            <option value="">{ready?.selection_mode==='automatic_local_default'&&ready?.model ? 'Automatic · '+ready.model : 'Select installed local model'}</option>
            {modelInfo?.active_models?.image_generation && !imageModels.some(m=>m.id===modelInfo.active_models?.image_generation) &&
              <option value={modelInfo.active_models.image_generation}>Current selection (requires review)</option>}
            {imageModels.map(m=><option key={m.id} value={m.id}>{m.display_name || m.simple_label || m.repo || m.id}</option>)}
          </select>
        </label>
        {ready?.ignored_incompatible_selection && <div className="text-muted-foreground">Saved {ready.ignored_incompatible_selection.model} is not an image pipeline. Using the eligible local image model without changing other model roles.</div>}
        <div className="text-muted-foreground">{ready?.model && <div>{ready.selection_mode==='automatic_local_default'?'Automatic: ':'Selected: '}{ready.model}{ready.pipeline?' · '+ready.pipeline:''}</div>}{ready?explain(String(ready.status),ready):'Checking model registry…'}</div>
        {Array.isArray(ready?.candidates) && ready.candidates.map((candidate:any,i:number)=><div key={i} className="text-muted-foreground">{candidate.model}: {explain(String(candidate.status),candidate)}</div>)}
        <Button variant="outline" size="sm" className="h-6" onClick={()=>openSettings(true)}>AI Models / Settings</Button>
      </div>
      {chatImage && <div className="rounded border border-border p-2 space-y-2 text-xs" aria-label="Chat image job">
        <strong>Chat image request</strong>
        <div>{chatImage.prompt}</div>
        <div>{chatImage.status==="complete"?"Image generated":chatImage.status==="error"?"Image job failed":chatImage.status==="unconfirmed"?"Image result not confirmed":chatImage.status==="cancel_requested"?"Cancellation requested":chatPhase || "Submitting Chat image job"}</div>
        {chatRunning && chatProgress!==null && <Progress value={chatProgress} className="h-1"/>}
        {!chatRunning && chatImage.detail && <div className="text-muted-foreground">{chatImage.detail}</div>}
        {chatRunning && <Button variant="outline" size="sm" disabled={chatImage.status==="cancel_requested"} onClick={()=>void stopChatImage()}>Stop Chat Image</Button>}
      </div>}
      {errorText&&<div role="alert" className="rounded border border-destructive p-2 text-xs text-destructive">{errorText}</div>}

      {/* Upload Zone */}
      <div
        onDrop={handleDrop}
        onDragOver={(e) => e.preventDefault()}
        className={cn(
          "border-2 border-dashed rounded-lg p-3 text-center transition-colors",
          "border-sidebar-border hover:border-primary/50 cursor-pointer"
        )}
        onClick={() => !referenceBusy && fileInputRef.current?.click()}
      >
        <input
          ref={fileInputRef}
          type="file"
          accept="image/png,image/jpeg,image/webp"
          disabled={referenceBusy}
          className="hidden"
          onChange={handleFileUpload}
        />
        {seedImage||sourceReference||storedReference ? (
          <div className="relative inline-block">
            <img src={seedImage?seedPreview:sourceReference?.preview||storedReference?.preview} alt="Seed" className="max-h-20 rounded" />
            {seedImage&&<p className="text-xs text-muted-foreground break-all">{seedImage.name} · {(seedImage.size/1048576).toFixed(1)} MiB · Working copy up to 2048 px</p>}
            <Button
              variant="destructive"
              size="icon"
              className="absolute -top-2 -right-2 h-5 w-5"
              onClick={(e) => {
                e.stopPropagation();
                clearSeed();
              }}
            >
              <X className="h-3 w-3" />
            </Button>
          </div>
        ) : (
          <div className="flex flex-col items-center gap-1 text-muted-foreground">
            <Upload className="h-5 w-5" />
            <span className="text-xs">Drop seed image or click</span>
          </div>
        )}
      </div>

      {(seedImage||sourceReference)&&<div className="space-y-2"><Button variant="outline" size="sm" disabled={referenceBusy} onClick={()=>void study()}><ScanEye className="h-4 w-4 mr-1"/>{studyBusy?'Studying reference…':'Study selected reference'}</Button>{referenceDetails}</div>}
      {/* Prompt */}
      <Textarea
        value={prompt}
        onChange={(e) => setPrompt(e.target.value)}
        placeholder="Describe the image you want to create..."
        className="min-h-[60px] text-sm bg-sidebar-accent border-sidebar-border resize-none"
      />

      <div className="grid grid-cols-2 gap-2 text-xs">
        <label>Width<select disabled={isGenerating||chatRunning} value={width} onChange={e=>setWidth(Number(e.target.value))} className="w-full bg-background border border-border rounded p-1"><option value={0}>Auto ({nativeSize})</option>{[256,384,512,640,768,896,1024].map(x=><option key={x}>{x}</option>)}</select></label>
        <label>Height<select disabled={isGenerating||chatRunning} value={height} onChange={e=>setHeight(Number(e.target.value))} className="w-full bg-background border border-border rounded p-1"><option value={0}>Auto ({nativeSize})</option>{[256,384,512,640,768,896,1024].map(x=><option key={x}>{x}</option>)}</select></label>
        <label>Quality<select disabled={isGenerating} value={quality} onChange={e=>setQuality(e.target.value)} className="w-full bg-background border border-border rounded p-1">{['draft','standard','high'].map(x=><option key={x}>{x}</option>)}</select></label>
        <label>Seed<input disabled={isGenerating} value={seed} onChange={e=>setSeed(e.target.value)} placeholder="Random" inputMode="numeric" className="w-full bg-background border border-border rounded p-1"/></label>
      </div>
      <label className="block text-xs">Model workflow<select disabled={isGenerating||chatRunning} value={generationMode} onChange={e=>setGenerationMode(e.target.value)} className="w-full bg-background border border-border rounded p-1">
        <option value="cooperative">Cooperative · draft + refine</option>
        <option value="single">Single model</option>
      </select></label>
      <label className="block text-xs">Style<select disabled={isGenerating||chatRunning} value={style} onChange={e=>setStyle(e.target.value)} className="w-full bg-background border border-border rounded p-1">
        <option value="default">Prompt only</option>
        <option value="photorealistic photography, natural lighting, realistic textures, sharp focus">Photorealistic</option>
        <option value="cinematic realism, dramatic lighting, detailed composition, film still">Cinematic</option>
        <option value="detailed digital illustration, deliberate composition, rich color and texture">Digital illustration</option>
        <option value="professional product photography, clean studio lighting, neutral background">Product photography</option>
      </select></label>
      <label className="block text-xs">Negative prompt (optional, SD / SDXL)
        <Textarea value={negativePrompt} maxLength={1000} disabled={isGenerating||chatRunning||fluxSelected} onChange={e=>setNegativePrompt(e.target.value)} placeholder="e.g. blurry, duplicate subject, distorted anatomy" className="min-h-[42px] text-xs resize-none"/>
      </label>
      {fluxSelected&&negativePrompt.trim()&&<Button variant="outline" size="sm" onClick={()=>setNegativePrompt('')}>Clear negative prompt for FLUX</Button>}
      {(seedImage||sourceReference||storedReference)&&<label className="block text-xs">Image variation strength: {strength.toFixed(2)}<input type="range" min={.25} max={1} step={.05} value={strength} disabled={isGenerating} onChange={e=>setStrength(Number(e.target.value))} className="w-full"/></label>}
      {/* Generate Button */}
      <Button
        onClick={isGenerating ? handleStop : handleGenerate}
        disabled={chatRunning || studyBusy || (isGenerating ? stopRequested : !prompt.trim())}
        className="w-full h-8 text-sm"
      >
        {isGenerating ? (
          <>
            <Square className="h-3 w-3 mr-1.5" />
            {stopRequested?"Stopping…":"Stop Image"}
          </>
        ) : (
          <>
            <Sparkles className="h-3 w-3 mr-1.5" />
            Generate Image
          </>
        )}
      </Button>

      {/* Progress */}
      {isGenerating && (
        <div className="space-y-1">
          {progress!==null&&<Progress value={progress} className="h-1" />}
          <p className="text-xs text-muted-foreground text-center">{phase}{progress!==null?` · ${progress}%`:""}</p>
        </div>
      )}


      </>}
      {fullPreview&&<div role="dialog" aria-label="Full image preview" className="fixed inset-0 z-[100] bg-black/85 flex flex-col items-center justify-center p-4" onClick={()=>setFullPreview(null)}>
        <div className="w-full flex justify-end gap-2 mb-2" onClick={e=>e.stopPropagation()}>
          <Button asChild variant="secondary" size="sm"><a href={fullPreview.url} download={fullPreview.filename}><Download className="h-4 w-4 mr-1"/>Download</a></Button>
          <Button variant="secondary" size="sm" onClick={()=>setFullPreview(null)}><X className="h-4 w-4 mr-1"/>Close</Button>
        </div>
        <img src={fullPreview.preview} alt={fullPreview.prompt||'Full image'} className="max-w-full max-h-[82vh] object-contain" onClick={e=>e.stopPropagation()}/>
      </div>}

    </div>
  );
}
