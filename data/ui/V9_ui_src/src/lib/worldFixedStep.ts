/** Local presentation clock. No authority or wall-clock catch-up. */
export class WorldFixedStep {
  private remainder = 0;
  private dropped = 0;
  readonly step = 1 / 60;
  readonly maxSteps = 6;
  reset() { this.remainder = 0; }
  get droppedSeconds() { return this.dropped; }
  advance(dt: number, active: boolean, tick: (step: number) => void): number {
    if (!active || !Number.isFinite(dt) || dt < 0) { this.reset(); return 0; }
    const accepted = Math.min(dt, this.step * this.maxSteps);
    this.dropped += dt - accepted;
    this.remainder += accepted;
    let count = 0;
    while (count < this.maxSteps && this.remainder + 1e-12 >= this.step) {
      this.remainder = Math.max(0, this.remainder - this.step);
      count++;
      tick(this.step);
    }
    return count;
  }
}

/** World presentation and AgentX motion are separate authority scopes.
 * The backend's idle-asleep display state is not a virtual-world pause.
 * Explicit REM and CORE motion pause still stop AgentX, never other citizens.
 */
export function resolveWorldPause(userPaused: boolean, avatarAction: string | undefined, motionContext: string | undefined) {
  const corePaused = motionContext === "paused";
  const rem = avatarAction === "rem_sleep";
  return {
    worldPaused: userPaused,
    avatarPaused: corePaused || rem,
    reason: userPaused ? "User paused World" : corePaused ? "AgentX motion paused by CORE; citizens not paused" : rem ? "AgentX in REM; citizens not paused" : avatarAction === "asleep" ? "World active; backend avatar idle" : "World active",
  };
}


/** Bounded read-only observation from the mounted local simulation, not CORE authority.
 * No storage, network, private citizen records, or chat prompt injection.
 */
export type WorldObservation = Readonly<{
  tick: number; activeSeconds: number; citizens: number; observed: number;
  moving: number; traveling: number; waiting: number; meetings: number;
  worldPaused: boolean; avatarPaused: boolean;
  avatarPosition?: Readonly<{x:number;y:number;z:number}>;
  avatarActivity?: "paused"|"walking"|"flying"|"mounted"|"observing";
  destinationSite?: string;
  remoteCitizens?:number; regionalVisits?:number; occupationalTasks?:number; researchJobs?:number; questsCompleted?:number; electedOffices?:number; weather?:"clear"|"cloudy"|"rain"|"storm";
}>;
export class WorldObservationChannel {
  private owner: symbol | undefined;
  private latest: WorldObservation | undefined;
  private receivedAt = -Infinity;
  constructor(private readonly now: () => number = () => performance.now()) {}
  open(): symbol {
    this.owner = Symbol('world observation session');
    this.latest = undefined; this.receivedAt = -Infinity;
    return this.owner;
  }
  close(owner: symbol): void {
    if (owner !== this.owner) return;
    this.owner = undefined; this.latest = undefined; this.receivedAt = -Infinity;
  }
  publish(owner: symbol, value: WorldObservation): boolean {
    if (owner !== this.owner) return false;
    const {tick, activeSeconds, citizens, observed, moving, traveling, waiting, meetings, worldPaused, avatarPaused} = value;
    const numbers = [tick,activeSeconds,citizens,observed,moving,traveling,waiting,meetings];
    const {remoteCitizens,regionalVisits,occupationalTasks,researchJobs,weather,questsCompleted,electedOffices}=value;
    const extras=[remoteCitizens,regionalVisits,occupationalTasks,researchJobs,questsCompleted,electedOffices];
    if(extras.some(n=>n!==undefined&&(!Number.isSafeInteger(n)||n<0||n>1e9))||electedOffices!==undefined&&electedOffices>3||remoteCitizens!==undefined&&remoteCitizens>observed||occupationalTasks!==undefined&&regionalVisits!==undefined&&occupationalTasks>regionalVisits||weather!==undefined&&!(["clear","cloudy","rain","storm"] as const).includes(weather))return false;
    const now = this.now();
    if (!numbers.every(n => Number.isSafeInteger(n) && n >= 0) || !Number.isFinite(now) ||
        moving > observed || traveling > observed || waiting > observed ||
        typeof worldPaused !== 'boolean' || typeof avatarPaused !== 'boolean') return false;
    const {avatarActivity,destinationSite}=value;
    if(avatarActivity!==undefined&&!( ["paused","walking","flying","mounted","observing"] as const).includes(avatarActivity))return false;
    if(destinationSite!==undefined&&(typeof destinationSite!=="string"||! /^(home|west|east|market|clinic|forest|lake|mountain|farm|research|timberworks|fishery|depot|industry|civic|observatory|cryptology|volcano)$/.test(destinationSite)))return false;
    const position=value.avatarPosition;
    if(position&&![position.x,position.y,position.z].every(n=>Number.isFinite(n)&&Math.abs(n)<=100000))return false;
    this.latest = Object.freeze({tick,activeSeconds,citizens,observed,moving,traveling,waiting,meetings,worldPaused,avatarPaused,remoteCitizens,regionalVisits,occupationalTasks,researchJobs,weather,questsCompleted,electedOffices,avatarActivity,destinationSite,avatarPosition:position?Object.freeze({x:position.x,y:position.y,z:position.z}):undefined});
    this.receivedAt = now;
    return true;
  }
  readForChat(): (WorldObservation & {capturedAtMs:number}) | undefined {
    const value=this.read();
    return value ? {...value,capturedAtMs:Date.now()-(this.now()-this.receivedAt)} : undefined;
  }
  read(): WorldObservation | undefined {
    const age = this.now() - this.receivedAt;
    return this.owner && Number.isFinite(age) && age >= 0 && age <= 5000 ? this.latest : undefined;
  }
}
export const worldObservationChannel = new WorldObservationChannel();
