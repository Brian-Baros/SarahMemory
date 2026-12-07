import { Sheet, SheetContent, SheetHeader, SheetTitle } from '@/components/ui/sheet';
import { useSarahStore } from '@/stores/useSarahStore';
import { LeftSidebarContent } from './LeftSidebarContent';
import { RightSidebarContent } from './RightSidebarContent';
import { useSwipeGesture } from '@/hooks/useSwipeGesture';
import { useIsMobile } from '@/hooks/use-mobile';

/**
 * Mobile off-canvas drawers for left (chat history) and right (tools) panels.
 * These replace the sidebars on vertical mobile/tablet posture.
 * Supports swipe gestures: swipe left to close left drawer, swipe right to close right drawer.
 */
export function MobileDrawers() {
  const isMobile = useIsMobile();

  const {
    leftDrawerOpen,
    setLeftDrawerOpen,
    rightDrawerOpen,
    setRightDrawerOpen,
  } = useSarahStore();

  // Swipe left to close the left drawer
  const leftSwipeHandlers = useSwipeGesture({
    onSwipeLeft: () => setLeftDrawerOpen(false),
    threshold: 50,
  });

  // Swipe right to close the right drawer
  const rightSwipeHandlers = useSwipeGesture({
    onSwipeRight: () => setRightDrawerOpen(false),
    threshold: 50,
  });

  if (!isMobile) return null; // never render drawers in desktop shell

  return (
    <>
      {/* Left Drawer - Chat History */}
      <Sheet open={leftDrawerOpen} onOpenChange={setLeftDrawerOpen}>
        <SheetContent
          side="left"
          className="sarah-mobile-drawer flex flex-col min-h-0 w-[min(86vw,22rem)] p-0 bg-sidebar border-sidebar-border"
          {...leftSwipeHandlers}
        >
          <SheetHeader className="shrink-0 p-4 pr-14 border-b border-sidebar-border">
            <SheetTitle className="text-sidebar-foreground">Chat History</SheetTitle>
          </SheetHeader>
          <div className="sarah-mobile-drawer-body flex-1 min-h-0 overflow-y-auto" tabIndex={0} role="region" aria-label="Scrollable drawer content">
            <LeftSidebarContent />
          </div>
        </SheetContent>
      </Sheet>

      {/* Right Drawer - Tools & Utilities */}
      <Sheet open={rightDrawerOpen} onOpenChange={setRightDrawerOpen}>
        <SheetContent
          side="right"
          className="sarah-mobile-drawer flex flex-col min-h-0 w-[min(92vw,24rem)] p-0 bg-sidebar border-sidebar-border"
          {...rightSwipeHandlers}
        >
          <SheetHeader className="shrink-0 p-4 pr-14 border-b border-sidebar-border">
            <SheetTitle className="text-sidebar-foreground">Tools & Settings</SheetTitle>
          </SheetHeader>
          <div className="sarah-mobile-drawer-body flex-1 min-h-0 overflow-y-auto" tabIndex={0} role="region" aria-label="Scrollable drawer content">
            <RightSidebarContent />
          </div>
        </SheetContent>
      </Sheet>
    </>
  );
}
