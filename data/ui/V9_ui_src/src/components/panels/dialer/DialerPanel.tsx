import { useEffect, useState } from 'react';
import { Phone, PhoneOff, User, Hash, Globe } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from '@/components/ui/collapsible';
import { ChevronDown } from 'lucide-react';
import { api } from '@/lib/api';
import { toast } from 'sonner';
import { cn } from '@/lib/utils';

export function DialerPanel() {
  const [isExpanded, setIsExpanded] = useState(false);
  const [dialInput, setDialInput] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [isVoipAvailable, setIsVoipAvailable] = useState<boolean | null>(null);
  const [callId, setCallId] = useState<string | null>(null);
  const isInCall = callId !== null;

  const dialPad = [
    ['1', '2', '3'],
    ['4', '5', '6'],
    ['7', '8', '9'],
    ['*', '0', '#'],
  ];

  const handleDialPress = (digit: string) => {
    setDialInput(prev => prev + digit);
  };

  const handleBackspace = () => {
    setDialInput(prev => prev.slice(0, -1));
  };

  const handleCall = async () => {
    if (!dialInput.trim()) {
      toast.error('Please enter a number or address');
      return;
    }

    setIsLoading(true);
    
    try {
      // Check availability first
      if (isVoipAvailable === null) {
        const availability = await api.dialer.checkAvailability();
        setIsVoipAvailable(availability.available || false);
        
        if (!availability.available) {
          toast.info(availability.message || 'VoIP feature coming soon!');
          setIsLoading(false);
          return;
        }
      }

      // Determine call type
      const isIP = /^\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}(:\d+)?$/.test(dialInput);
      const isRoomId = dialInput.startsWith('#');
      
      const response = await api.dialer.initiateCall({
        number: !isIP && !isRoomId ? dialInput : undefined,
        ip_address: isIP ? dialInput : undefined,
        room_id: isRoomId ? dialInput.slice(1) : undefined,
      });

      if (response.success && response.call_id) {
        setCallId(response.call_id);
        toast.success(response.status === "queued" ? "Call request queued; no media connection established" : "Call record created");
      } else {
        toast.info(response.message || 'Feature coming soon');
      }
    } catch (error) {
      console.error('Dialer error:', error);
      toast.error('Failed to initiate call');
    } finally {
      setIsLoading(false);
    }
  };

  const handleEndCall = async () => {
    setIsLoading(true);
    
    try {
      if (!callId) return;
      const response = await api.dialer.endCall(callId);
      if (!response.success) throw new Error(response.message || "Call end not acknowledged");
      setCallId(null);
      toast.info('Call record ended');
    } catch (error) {
      console.error('End call error:', error);
      toast.error('Failed to end the call record');
    } finally {
      setIsLoading(false);
    }
  };

  const handleSaveAsContact = async () => {
    if (!dialInput.trim()) {
      toast.error('Please enter a number first');
      return;
    }
    
    try {
      const value = dialInput.trim();
      const result = await api.contacts.create({ name: value, phone: value });
      if (!result.contact.id) throw new Error("Contact not acknowledged");
      toast.success("Contact saved");
      window.dispatchEvent(new Event("sarah:contacts-updated"));
    } catch {
      toast.error("Contact save failed");
    }
  };

  // ---------------------------------------------------------------------------
  // SarahMemory UI Control Bus listener (Chat-driven automation)
  // ---------------------------------------------------------------------------
  useEffect(() => {
    const handler = (ev: any) => {
      const actions = ev?.detail?.actions || [];
      if (!Array.isArray(actions) || actions.length === 0) return;

      for (const a of actions) {
        if (!a?.type) continue;

        if (a.type === "dialer.open" || (a.type === "panel.open" && a.payload?.panel === "dialer")) {
          setIsExpanded(true);
        }

        if (a.type === "dialer.close" || (a.type === "panel.close" && a.payload?.panel === "dialer")) {
          setIsExpanded(false);
        }

        if (a.type === "dialer.set_input") {
          const v = a.payload?.value ?? a.payload?.dial ?? "";
          setDialInput(String(v));
        }

        if (a.type === "dialer.append") {
          const digit = String(a.payload?.digit ?? a.payload?.value ?? "");
          if (digit) setDialInput((prev) => prev + digit);
        }

        if (a.type === "dialer.backspace") {
          setDialInput((prev) => prev.slice(0, -1));
        }

        if (a.type === "dialer.call") {
          void handleCall();
        }

        if (a.type === "dialer.end_call" || a.type === "dialer.hangup") {
          void handleEndCall();
        }
      }
    };

    window.addEventListener("sarah:ui", handler);
    return () => window.removeEventListener("sarah:ui", handler);
  }, [handleCall, handleEndCall]);
  // [SM_UIBUS_DIALER]


  return (
    <div className="border-b border-sidebar-border">
      <button
        onClick={() => setIsExpanded(!isExpanded)}
        className="w-full flex items-center justify-between p-3 hover:bg-sidebar-accent transition-colors"
      >
        <span className="flex items-center gap-2 text-sm font-medium text-sidebar-foreground">
          <Phone className="h-4 w-4" />
          Phone Dialer
        </span>
        <ChevronDown className={cn(
          "h-4 w-4 text-muted-foreground transition-transform",
          isExpanded && "rotate-180"
        )} />
      </button>
      
      {isExpanded && (
        <div className="p-3 pt-0 space-y-3 animate-fade-in">
          {/* Input Field */}
          <div className="relative">
            <Input
              value={dialInput}
              onChange={(e) => setDialInput(e.target.value)}
              placeholder="Phone, IP, or #room-id"
              className="text-center text-lg font-mono bg-sidebar-accent border-sidebar-border pr-10"
            />
            {dialInput && (
              <button
                onClick={handleBackspace}
                className="absolute right-3 top-1/2 -translate-y-1/2 text-muted-foreground hover:text-foreground"
              >
                ←
              </button>
            )}
          </div>

          {/* Input Type Hints */}
          <div className="flex justify-center gap-4 text-xs text-muted-foreground">
            <div className="flex items-center gap-1">
              <Hash className="h-3 w-3" />
              <span>Phone</span>
            </div>
            <div className="flex items-center gap-1">
              <Globe className="h-3 w-3" />
              <span>IP/Room</span>
            </div>
          </div>

          {/* Dial Pad */}
          <div className="grid grid-cols-3 gap-2">
            {dialPad.flat().map((digit) => (
              <Button
                key={digit}
                variant="outline"
                size="sm"
                onClick={() => handleDialPress(digit)}
                className="h-10 text-lg font-medium hover:bg-primary/20"
              >
                {digit}
              </Button>
            ))}
          </div>

          {/* Action Buttons */}
          <div className="grid grid-cols-3 gap-2">
            <Button
              variant="outline"
              size="sm"
              onClick={handleSaveAsContact}
              disabled={!dialInput.trim()}
              className="h-10"
            >
              <User className="h-4 w-4" />
            </Button>
            
            {isInCall ? (
              <Button
                variant="destructive"
                size="sm"
                onClick={handleEndCall}
                disabled={isLoading}
                className="h-10 col-span-2"
              >
                <PhoneOff className="h-4 w-4 mr-2" />
                End Call
              </Button>
            ) : (
              <Button
                variant="default"
                size="sm"
                onClick={handleCall}
                disabled={isLoading || !dialInput.trim()}
                className="h-10 col-span-2"
              >
                <Phone className="h-4 w-4 mr-2" />
                {isLoading ? 'Calling...' : 'Call'}
              </Button>
            )}
          </div>

          {/* VoIP Status */}
          <p className="text-xs text-center text-muted-foreground">
            {isVoipAvailable === false 
              ? 'Local call service unavailable'
              : isInCall ? 'Call record queued; media connection not established' : 'Enter a phone number or IP address'}
          </p>
        </div>
      )}
    </div>
  );
}
