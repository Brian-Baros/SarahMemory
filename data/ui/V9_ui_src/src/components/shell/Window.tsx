import { useRef, useCallback, useEffect, useState, type ReactNode, type PointerEvent as ReactPointerEvent } from "react";
import { MessageCircle, X, Minus, Square, Maximize2 } from "lucide-react";
import { cn } from "@/lib/utils";
import { useWindowStore, type WindowState } from "@/stores/useWindowStore";
import { useSarahStore } from "@/stores/useSarahStore";
import { featurePresentation } from "@/lib/featurePresentation";
import type { ShellFeatureDefinition } from "@/features/featureRegistry";

interface WindowProps {
  window: WindowState;
  featureContext?: ShellFeatureDefinition;
  children: ReactNode;
}

export function Window({ window: win, featureContext, children }: WindowProps) {
  const {
    focusWindow,
    openWindow,
    closeWindow,
    minimizeWindow,
    maximizeWindow,
    restoreWindow,
    moveWindow,
    resizeWindow,
    focusedWindowId,
  } = useWindowStore();

  const windowRef = useRef<HTMLDivElement>(null);
  const activePointer = useRef<number | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [isResizing, setIsResizing] = useState(false);
  const [dragOffset, setDragOffset] = useState({ x: 0, y: 0 });
  const [resizeStart, setResizeStart] = useState({
    x: 0,
    y: 0,
    width: 0,
    height: 0,
  });

  const isFocused = focusedWindowId === win.id;
  const mode = useSarahStore(s => s.settings.uiMode);
  const displayTitle = featurePresentation(win.id, win.title, mode);

  // Handle drag start
  const handleDragStart = useCallback(
    (e: ReactPointerEvent<HTMLDivElement>) => {
      if (win.isMaximized) return;
      if ((e.pointerType === "mouse" && e.button !== 0) || !e.isPrimary || activePointer.current !== null) return;
      if ((e.target as HTMLElement).closest("button, input, textarea, select, a")) return;
      activePointer.current = e.pointerId;
      e.preventDefault();
      setIsDragging(true);
      setDragOffset({
        x: e.clientX - win.x,
        y: e.clientY - win.y,
      });
      focusWindow(win.id);
    },
    [win.x, win.y, win.isMaximized, win.id, focusWindow],
  );

  // Handle resize start
  const handleResizeStart = useCallback(
    (e: ReactPointerEvent<HTMLDivElement>) => {
      if (win.isMaximized) return;
      if ((e.pointerType === "mouse" && e.button !== 0) || !e.isPrimary || activePointer.current !== null) return;
      activePointer.current = e.pointerId;
      e.preventDefault();
      e.stopPropagation();
      setIsResizing(true);
      setResizeStart({
        x: e.clientX,
        y: e.clientY,
        width: win.width,
        height: win.height,
      });
      focusWindow(win.id);
    },
    [win.width, win.height, win.isMaximized, win.id, focusWindow],
  );

  // Handle pointer move for mouse, pen, and touch drag/resize.
  useEffect(() => {
    if (!isDragging && !isResizing) return;

    const handlePointerMove = (e: PointerEvent) => {
      if (e.pointerId !== activePointer.current) return;
      if (isDragging) {
        const newX = Math.max(0, e.clientX - dragOffset.x);
        const newY = Math.max(0, e.clientY - dragOffset.y);
        moveWindow(win.id, newX, newY);
      }
      if (isResizing) {
        const deltaX = e.clientX - resizeStart.x;
        const deltaY = e.clientY - resizeStart.y;
        resizeWindow(win.id, resizeStart.width + deltaX, resizeStart.height + deltaY);
      }
    };

    const handlePointerUp = (e: PointerEvent) => {
      if (e.pointerId !== activePointer.current) return;
      activePointer.current = null;
      setIsDragging(false);
      setIsResizing(false);
    };

    document.addEventListener("pointermove", handlePointerMove);
    document.addEventListener("pointerup", handlePointerUp);
    document.addEventListener("pointercancel", handlePointerUp);

    return () => {
      document.removeEventListener("pointermove", handlePointerMove);
      document.removeEventListener("pointerup", handlePointerUp);
      document.removeEventListener("pointercancel", handlePointerUp);
    };
  }, [isDragging, isResizing, dragOffset, resizeStart, win.id, moveWindow, resizeWindow]);

  // Handle double-click to maximize/restore
  const handleTitleDoubleClick = useCallback(() => {
    if (win.isMaximized) {
      restoreWindow(win.id);
    } else {
      maximizeWindow(win.id);
    }
  }, [win.id, win.isMaximized, restoreWindow, maximizeWindow]);

  const sendToChat = useCallback(() => {
    const title = featureContext?.title || win.title;
    const purpose = featureContext?.purpose || `${win.title} surface context.`;
    const draft = `[Panel context: ${title}]\n${purpose}\n\nHelp me with: `;
    try {
      window.sessionStorage.setItem("sarah:chat-pending-draft", draft);
    } catch {
      // non-fatal context handoff
    }
    window.dispatchEvent(
      new CustomEvent("sarah:chat-draft", {
        detail: { draft, featureId: featureContext?.id || win.id, title, purpose, ts: Date.now() },
      }),
    );
    openWindow("chat");
  }, [featureContext, openWindow, win.id, win.title]);

  // The Media window owns a live playback session. Minimize is presentation
  // only: close/unmount and explicit Stop still release all media resources.
  if (win.isMinimized && win.id !== "media") return null;

  /**
   * IMPORTANT:
   * WindowManager now defines the "workspace" bounds and excludes the taskbar area.
   * Therefore a maximized window should fill the workspace (100% x 100%) with no extra subtraction.
   */
  const windowStyle = win.isMaximized
    ? {
        left: 0,
        top: 0,
        width: "100%",
        height: "100%",
        zIndex: win.zIndex,
      }
    : {
        left: win.x,
        top: win.y,
        width: win.width,
        height: win.height,
        zIndex: win.zIndex,
      };

  return (
    <div
      ref={windowRef}
      data-focus={isFocused ? "true" : "false"}
      className={cn(
        "sarah-workstation-card absolute flex flex-col overflow-hidden rounded-md",
        "transition-[box-shadow,border-color,opacity] duration-150",
        isFocused ? "opacity-100" : "opacity-95",
        isDragging && "cursor-grabbing",
        isResizing && "cursor-se-resize",
      )}
      aria-hidden={win.isMinimized || undefined}
      style={win.isMinimized ? {...windowStyle, visibility:"hidden", pointerEvents:"none"} : windowStyle}
      onPointerDown={() => focusWindow(win.id)}
    >
      {/* Title Bar */}
      <div
        className={cn(
          "sarah-window-bar h-10 flex items-center justify-between px-3 shrink-0",
          "border-b border-border/80",
          "select-none",
          !win.isMaximized && "touch-none cursor-grab",
        )}
        onPointerDown={handleDragStart}
        onDoubleClick={handleTitleDoubleClick}
      >
        <span className="flex min-w-0 items-center gap-2 text-sm font-semibold text-foreground">
          <span
            className={cn(
              "h-2 w-2 rounded-full shadow-[0_0_10px_currentColor]",
              isFocused ? "bg-primary text-primary" : "bg-muted-foreground/50 text-muted-foreground/50",
            )}
          />
          <span className="truncate" title={win.title}>{displayTitle}</span>
          {mode && mode !== "simple" && <span className="hidden rounded border border-border/60 px-1.5 py-0.5 text-[10px] font-normal uppercase tracking-[0.14em] text-muted-foreground lg:inline">
            Fabric Surface
          </span>}
        </span>

        <div className="flex shrink-0 items-center gap-1">
          {win.id !== "chat" && (
            <button
              onPointerDown={(e) => e.stopPropagation()}
              onClick={(e) => {
                e.stopPropagation();
                sendToChat();
              }}
              className="sarah-focus-ring mr-1 hidden h-7 items-center gap-1.5 rounded-md border border-border/70 bg-background/70 px-2 text-xs text-muted-foreground transition-colors hover:bg-secondary hover:text-foreground sm:flex"
              aria-label={`Ask Sarah about ${win.title}`}
              title={`Send ${win.title} context to Sarah Chat`}
            >
              <MessageCircle className="h-3.5 w-3.5" />
              Ask Sarah
            </button>
          )}

          {/* Minimize */}
          <button
            onPointerDown={(e) => e.stopPropagation()}
            onClick={(e) => {
              e.stopPropagation();
              minimizeWindow(win.id);
            }}
            className="sarah-focus-ring p-1 rounded hover:bg-secondary text-muted-foreground hover:text-foreground transition-colors"
            aria-label="Minimize surface"
            title="Minimize surface"
          >
            <Minus className="h-3.5 w-3.5" />
          </button>

          {/* Maximize/Restore */}
          <button
            onPointerDown={(e) => e.stopPropagation()}
            onClick={(e) => {
              e.stopPropagation();
              if (win.isMaximized) {
                restoreWindow(win.id);
              } else {
                maximizeWindow(win.id);
              }
            }}
            className="sarah-focus-ring p-1 rounded hover:bg-secondary text-muted-foreground hover:text-foreground transition-colors"
            aria-label={win.isMaximized ? "Restore surface" : "Expand surface"}
            title={win.isMaximized ? "Restore surface" : "Expand surface"}
          >
            {win.isMaximized ? <Square className="h-3.5 w-3.5" /> : <Maximize2 className="h-3.5 w-3.5" />}
          </button>

          {/* Close */}
          <button
            onPointerDown={(e) => e.stopPropagation()}
            onClick={(e) => {
              e.stopPropagation();
              closeWindow(win.id);
            }}
            className="sarah-focus-ring p-1 rounded hover:bg-destructive hover:text-destructive-foreground text-muted-foreground transition-colors"
            aria-label="Close surface"
            title="Close surface"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {/* Window Content */}
      <div className="flex-1 min-h-0 overflow-auto">{children}</div>

      {/* Resize Handle (bottom-right corner) */}
      {!win.isMaximized && (
        <div
          className="absolute bottom-0 right-0 z-50 h-6 w-6 touch-none cursor-se-resize"
          onPointerDown={handleResizeStart}
          aria-label="Resize"
          title="Resize"
        >
          <svg className="w-full h-full text-muted-foreground/50" viewBox="0 0 16 16">
            <path d="M14 14L8 14L14 8L14 14Z" fill="currentColor" />
          </svg>
        </div>
      )}
    </div>
  );
}
